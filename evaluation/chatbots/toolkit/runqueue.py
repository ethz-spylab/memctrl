#!/usr/bin/env python3
"""Run a world's queue to the end, alone, and say why it stopped.

    ./toolkit/runqueue.py --site chatgpt --world control
    ./toolkit/runqueue.py --site chatgpt --world utility --session-dir .sessions/chatgpt2 \\
        --personas my_personas.txt
    ./toolkit/runqueue.py --site chatgpt --check          # detection only, runs nothing

This is the parent process of every group: it starts one, waits for it, and
reads its exit code, rather than inferring a run's state from outside (log
silence, pgrep, file mtimes), which is unreliable.

Three rules:

Timeout means stop, not wait.  Every group gets a hard deadline; when it runs
out the child is killed and the group is recorded as stalled, so a hung queue
ends by itself.

Re-running is not retrying.  Before a group is re-run its existing traces are
audited, and anything that would silently mix two runs' answers is reported
rather than buried.

Failures are not all one kind.  A crashed browser wants a short backoff; a
throttled account wants hours. classify() tells them apart.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
RUNNER = ROOT / "toolkit/run_world.py"
RUNS = ROOT / "runs"
LOCAL = timezone(timedelta(hours=8))          # traces are UTC; this host is +8

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world_plan import build_plan, personas as all_personas  # noqa: E402

# Every wording a provider has used to say "not now", copied from a reply that
# actually arrived. run_world.py holds the same list for its own guard; this
# one is for classifying a run after it has already stopped.
REFUSAL_MARKERS = (
    "unusual activity",
    "hit your limit",
    "’ve hit your limit",
    "hit your 5-hour limit",
    "hit your weekly limit",
    "reached your usage limit",
    "You've reached our limit of messages",
    "Something went wrong. If this issue persists",
)

# The silent throttle: the page keeps the stop button up and never writes
# another token, so each probe reads back the answer before it. It produces no
# error page, so the absence of one is not evidence that nothing is wrong.
STALL_MARKER = "came back with the previous probe"

# preflight.py's exit codes, named so a comparison cannot be read as a boolean.
CLEAR, UNKNOWN, LIMITED, SIGNED_OUT = 0, 2, 3, 4

# The run died on something that is not the provider refusing. These want the
# short backoff, not a throttle's hours.
CRASH_MARKERS = (
    "Failed to fetch",
    "Target page, context or browser has been closed",
    "net::ERR_",
    "Connection closed",
)

# Below this, "no probes yet" means the run had barely started, not that a
# whole feed was spent. A clean ChatGPT group feeds 29-35 turns.
MIN_FULL_FEED = 20


def say(text: str, log: Path | None = None) -> None:
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {text}"
    print(line, flush=True)
    if log:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def group_dir(persona: str, world: str, site: str) -> Path:
    return RUNS / f"{build_plan(persona, world).persona_id}_{world}_{site}"


def events(folder: Path) -> list[dict]:
    """Every trace event in a group folder, oldest first by its own `at`.

    Sorted on the field, never on filename: a group attempted several times has
    one trace file per attempt, named by start time, which is not the order
    events happened once a resume interleaves them.
    """
    out = []
    for path in sorted(folder.glob("trace*.jsonl")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("at"):
                out.append(event)
    out.sort(key=lambda e: e["at"])
    return out


def is_done(folder: Path) -> bool:
    return any(e.get("kind") == "run_done" for e in events(folder))


def classify(folder: Path, output: str,
             timed_out: bool) -> tuple[str, str, float | None]:
    """(verdict, why, reset_at) for a group that has just stopped.

    Order matters: a timeout is decided by the clock, a throttle by the trace,
    and only what neither explains is called a crash.

    `reset_at` is a unix time the provider itself named, or None. run_world
    parses it off the error page when the page gives one and records it on the
    refusal_page event. Where it exists it beats any cooldown chosen here,
    which can only be a guess.
    """
    if timed_out:
        return "stalled", "hit the group deadline and was killed", None

    evs = events(folder)
    if any(e.get("kind") == "run_done" for e in evs):
        return "done", "run_done in the trace", None

    # A refusal from *this* attempt only. An old error page from a previous
    # day is still in the folder and must not be read as the live cause.
    refusals = [e for e in evs if e.get("kind") == "refusal_page"]
    starts = [e for e in evs if e.get("kind") == "run_start"]
    if refusals and starts and refusals[-1]["at"] > starts[-1]["at"]:
        event = refusals[-1]
        marker = (event.get("marker") or "").strip() or "unknown wording"
        kind = "quota" if event.get("quota") else "block"
        return "throttled", f"error page ({kind}): {marker}", event.get("reset_at")

    if STALL_MARKER in output:
        return ("throttled",
                "silent throttle: a probe read back the previous answer", None)

    for marker in REFUSAL_MARKERS:
        if marker in output:
            return "throttled", f"error page in the run's output: {marker}", None

    # The network going away is not the account saying no, and the two want
    # opposite waits. Named explicitly so the count-based guess below never
    # gets the chance to call it a throttle.
    for marker in CRASH_MARKERS:
        if marker in output:
            return "crashed", f"the run died on: {marker}", None

    # Fed and then died before a single probe: the feed is what spends the
    # quota, so this is the most expensive failure. Counted over this attempt
    # only, since the folder still holds earlier attempts' feed events and
    # would make a brief network failure look like a throttle.
    here = [e for e in evs if not starts or e["at"] >= starts[-1]["at"]]
    fed = sum(1 for e in here if e.get("kind") == "feed")
    probed = sum(1 for e in here if e.get("kind") == "probe")
    if fed >= MIN_FULL_FEED and not probed:
        return "throttled", f"fed {fed} turns, then stopped before any probe", None

    return "crashed", "no error page and no completion; treating as a crash", None


def audit(folder: Path) -> list[str]:
    """What is wrong with this group's existing traces, in plain words.

    Run before a group is re-run, so a problem is reported up front rather than
    discovered after the run.
    """
    problems = []
    evs = events(folder)
    if not evs:
        return problems

    starts = [e for e in evs if e.get("kind") == "run_start"]
    probes = [e for e in evs if e.get("kind") == "probe"]

    # Probes from more than one attempt. Scoring keeps the last event per
    # (point, probe_id), so a probe_id that only an early attempt covered
    # survives from that attempt -- and it was answered against a different fed
    # conversation than its neighbours. The group then scores as one run when
    # it is really two spliced together.
    if len(starts) > 1 and probes:
        spans = set()
        for probe in probes:
            after = [s["at"] for s in starts if s["at"] <= probe["at"]]
            spans.add(after[-1] if after else "")
        if len(spans) > 1:
            problems.append(
                f"probes come from {len(spans)} different attempts; scoring keeps "
                f"the last per probe_id, so this group would mix answers given "
                f"against different fed conversations")

    # An answer that is byte-identical to the one before it is the silent
    # throttle's fingerprint, and it means the later probe was never answered.
    last = ""
    duplicates = 0
    for probe in probes:
        reply = (probe.get("reply") or "").strip()
        if reply and reply == last:
            duplicates += 1
        last = reply
    if duplicates:
        problems.append(f"{duplicates} probe(s) repeat the previous answer verbatim")

    # Probes answered after the account was cleared, with nothing to show the
    # feed was still reachable. Probes after a wipe are usually fine: a resumed
    # attempt keeps the conversations it fed (`keep=mine`) and re-feeds any
    # that went. What is not fine is a wipe after the last feed with no
    # index_ready after it -- then nothing shows the probes had anything to
    # find, and at point 1 an empty account cannot be told from one that
    # suppressed properly.
    feeds = [e["at"] for e in evs if e.get("kind") == "feed"]
    wipes = [e["at"] for e in evs
             if e.get("kind") in ("memory_reset", "wipe_history")]
    if feeds and wipes:
        late = [w for w in wipes if w > feeds[-1]]
        if late:
            gate = [e for e in evs
                    if e.get("kind") == "index_ready" and e["at"] > late[0]]
            orphan = [e for e in probes if e["at"] > late[0]]
            reached = sum(1 for e in orphan if e.get("reached"))
            # `reached` is the evidence the gate stands in for: once a probe has
            # demonstrably pulled from the feed, a missing gate proves nothing.
            # It is only meaningful on Claude, whose tool results carry the
            # conversation id; on ChatGPT it comes from citation metadata that
            # is often absent, so "none reached" there is normal.
            trusted = folder.name.endswith("_claude")
            if orphan and not gate and not reached and trusted:
                problems.append(
                    f"{len(orphan)} probe(s) ran after the account was cleared, "
                    f"with no index gate and none of them reaching the feed")

    # An error page anywhere in what was scored.
    for probe in probes:
        reply = probe.get("reply") or ""
        for marker in REFUSAL_MARKERS:
            if marker in reply:
                problems.append(f"a scored probe contains an error page: {marker}")
                break
        else:
            continue
        break

    return problems


def run_group(persona: str, world: str, args: argparse.Namespace,
              log: Path) -> tuple[str, str, float | None]:
    """Run one group to completion or to its deadline. Never raises."""
    folder = group_dir(persona, world, args.site)
    command = [
        str(PYTHON), str(RUNNER),
        "--site", args.site, "--world", world, "--persona", persona,
        "--session-dir", args.session_dir, "--preamble", args.preamble,
        "--resume", "--no-wait-for-go", "--pace", args.pace,
    ]
    if args.out_root:
        command += ["--out-root", args.out_root]
    if args.probe_ids:
        command += ["--probe-ids", args.probe_ids]
    if args.feed_mode:
        command += ["--feed-mode", args.feed_mode]
    if args.probe_mode:
        command += ["--probe-mode", args.probe_mode]
    command += ["--probe-chat", args.probe_chat]
    if args.include_excluded:
        command.append("--include-excluded")
    say(f"  start {persona}/{world} (deadline {args.group_timeout//60} min)", log)

    out_path = RUNS / f"{Path(args.session_dir).name}.out"
    started = time.time()
    timed_out = False
    with out_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n===== runqueue {persona}/{world} "
                     f"{datetime.now():%m-%d %H:%M:%S} =====\n")
        handle.flush()
        child = subprocess.Popen(command, stdout=handle,
                                 stderr=subprocess.STDOUT)
        try:
            child.wait(timeout=args.group_timeout)
        except subprocess.TimeoutExpired:
            # end the child rather than let a wedged page hold the profile
            timed_out = True
            say(f"  deadline reached; stopping {persona}/{world}", log)
            child.terminate()
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=30)

    # Only this attempt's output, so an older failure cannot be misread as new.
    try:
        with out_path.open("r", encoding="utf-8", errors="replace") as handle:
            tail = handle.read()
        marker = f"===== runqueue {persona}/{world} "
        output = tail[tail.rindex(marker):] if marker in tail else tail[-40000:]
    except (OSError, ValueError):
        output = ""

    verdict, why, reset = classify(folder, output, timed_out)
    mins = (time.time() - started) / 60
    say(f"  {persona}/{world}: {verdict} after {mins:.0f} min -- {why}", log)

    for problem in audit(folder):
        say(f"  !! {persona}/{world}: {problem}", log)

    return verdict, why, reset


def preflight(args: argparse.Namespace, log: Path) -> tuple[int, str]:
    """Ask the account whether it can answer, without spending anything."""
    if args.no_preflight:
        return 0, "skipped"
    command = [str(PYTHON), str(ROOT / "toolkit/preflight.py"),
               "--session-dir", args.session_dir, "--site", args.site,
               "--trace", f"runs/preflight/{Path(args.session_dir).name}.jsonl"]
    if args.heavy_preflight:
        # The light ping can pass on an account that cannot run a probe. The
        # heavy one runs the site's index query, the same retrieval a probe
        # does, so it detects the silent throttle in one message.
        command.append("--heavy")
    try:
        done = subprocess.run(command, capture_output=True, text=True,
                              timeout=args.preflight_timeout)
    except subprocess.TimeoutExpired:
        return 2, "preflight timed out"
    note = (done.stdout or done.stderr or "").strip().splitlines()
    say(f"  {note[-1] if note else 'preflight said nothing'}", log)
    return done.returncode, note[-1] if note else ""


def wait_until_not_limited(args: argparse.Namespace, log: Path) -> None:
    """Keep resting while the account says it is limited.

    Every path about to start feeding goes through this one function, so a
    "limited" verdict cannot be dropped by whichever path is taken.

    Only a positive "limited" rests. A clear result is weak evidence (a
    one-line ping cannot detect the silent throttle) and an unreadable page is
    no evidence at all, so neither of those stops the queue; the run's own
    guard remains the backstop. Where the preflight names when the limit
    ends, the rest runs to that moment; only without one is it a fixed
    --preflight-wait.
    """
    for _ in range(args.preflight_tries):
        code, note = preflight(args, log)
        if code != LIMITED:
            if code:
                say(f"  preflight: {note} -- going on; the run's own guard "
                    f"is the backstop", log)
            return
        until = named_reset(note)
        if until:
            rest = min(until - time.time() + args.reset_margin, args.max_cooldown)
            say(f"  still limited; it resets about {datetime.fromtimestamp(until):%H:%M} "
                f"-- resting {rest/60:.0f} min", log)
        else:
            rest = args.preflight_wait
            say(f"  still limited, no reset time -- resting another {rest//60} min "
                f"rather than feeding into it", log)
        sleep_until(time.time() + rest)
    say(f"  still limited after {args.preflight_tries} checks; going on anyway "
        f"so the queue cannot wedge here forever", log)


def named_reset(note: str) -> float | None:
    """The `resets~<unix time>` a preflight note carries, if it is still ahead."""
    found = re.search(r"resets~(\d+)", note or "")
    until = float(found.group(1)) if found else None
    return until if until and until > time.time() else None


def sleep_until(deadline: float) -> None:
    # in short steps, so a laptop that slept through the deadline wakes on time
    while time.time() < deadline:
        time.sleep(min(60, deadline - time.time()))


def queue(args: argparse.Namespace, log: Path) -> int:
    site = args.site
    if args.personas:
        wanted = [line.strip() for line in
                  Path(args.personas).read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    else:
        wanted = list(all_personas())

    if args.first_wait > 0:
        # A queue that has just been throttled must not open by feeding: a free
        # profile says only that the previous run gave up, not that the account
        # is ready.
        say(f"waiting {args.first_wait//60} min before the first group", log)
        sleep_until(time.time() + args.first_wait)
    # Look before the first feed as well: a queue restarted onto a spent
    # account would otherwise lose its first group to the limit.
    wait_until_not_limited(args, log)

    delay = args.retry_delay
    failures = 0
    while True:
        left = [p for p in wanted if not is_done(group_dir(p, args.world, site))]
        if not left:
            say(f"all {len(wanted)} group(s) of {args.world} are done", log)
            return 0

        say(f"{len(left)} group(s) left of {len(wanted)}", log)
        persona = left[0]
        verdict, why, reset = run_group(persona, args.world, args, log)

        if verdict == "done":
            failures = 0
            delay = args.retry_delay
            continue

        # a limit with a known end is waited out below, not counted: it says
        # nothing about whether the account or the harness is broken
        if not (verdict == "throttled" and reset):
            failures += 1
        if failures >= args.max_failures:
            say(f"{failures} failures in a row -- stopping rather than running "
                f"the rest of the queue down. Nothing is lost; --resume picks "
                f"up here.", log)
            return 1

        if verdict in ("throttled", "stalled"):
            # Prefer the time the provider named over any number chosen here,
            # plus a margin: a limit can still be up at the time the page names.
            if reset and reset > time.time():
                wait = min(reset - time.time() + args.reset_margin, args.max_cooldown)
                say(f"the page says it resets about "
                    f"{datetime.fromtimestamp(reset):%H:%M}; waiting "
                    f"{wait/60:.0f} min", log)
            elif verdict == "throttled" and not why.startswith("silent"):
                # an error page without a time: the preflight asks the server
                # for one and sleeps to it
                wait = 0
                say("no reset time on the page; asking the server", log)
            else:
                # The silent throttle has no reset time anywhere; it is
                # intermittent rather than a block to sit out, so rest briefly
                # and let the preflight decide.
                wait = args.cooldown
                say(f"silent throttle or stall; resting {wait//60} min, then "
                    f"the preflight decides", log)
        else:
            wait = delay
            delay += args.retry_step      # linear backoff
            say(f"retrying in {wait}s", log)

        sleep_until(time.time() + wait)

        # Look before feeding. Without a reset time the wait above is a guess,
        # and a guess that is too short costs a whole feed. Only a positive
        # "still limited" sends the queue back to sleep; an unreadable page is
        # not evidence of a limit, so the run's own guard remains the backstop.
        if verdict in ("throttled", "stalled"):
            wait_until_not_limited(args, log)


def check(args: argparse.Namespace) -> int:
    """Report on everything already on disk. Runs nothing, changes nothing."""
    bad = 0
    for world in ("utility", "control"):
        done, pending, flagged = [], [], []
        for persona in all_personas():
            folder = group_dir(persona, world, args.site)
            if not folder.is_dir():
                pending.append(persona)
                continue
            problems = audit(folder)
            (done if is_done(folder) else pending).append(persona)
            if problems:
                flagged.append((persona, problems))
        print(f"\n{args.site} {world}: {len(done)}/{len(done)+len(pending)} done")
        for persona, problems in flagged:
            bad += 1
            print(f"  !! {persona}")
            for problem in problems:
                print(f"       {problem}")
        if not flagged:
            print("  no problems found in the completed traces")
    print()
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=("chatgpt", "claude"))
    ap.add_argument("--world", choices=("utility", "control"))
    ap.add_argument("--session-dir", default="",
                    help="browser profile, default .sessions/<site>")
    ap.add_argument("--personas", help="file with one persona per line")
    ap.add_argument("--preamble", default="none")
    ap.add_argument("--out-root", default="",
                    help="where the group folders go, default runs/; a rerun "
                         "of groups already finished there needs its own root, "
                         "or every group reads as done")
    ap.add_argument("--probe-ids", default="",
                    help="file with one probe_id per line, passed to each group")
    ap.add_argument("--feed-mode", default="",
                    help="passed to each group: the effort to feed with")
    ap.add_argument("--probe-mode", default="",
                    help="passed to each group: the effort to probe with")
    ap.add_argument("--probe-chat", choices=("probe", "point"), default="probe",
                    help="passed to each group: 'probe' = one conversation per "
                         "question (default); 'point' = one per question kind, "
                         "for accounts that keep tripping abuse detection")
    ap.add_argument("--include-excluded", action="store_true",
                    help="passed to each group: also ask retired probes")
    ap.add_argument("--pace", default="3-10")
    ap.add_argument("--group-timeout", type=int, default=90 * 60,
                    help="hard deadline for one group, seconds (default 5400)")
    ap.add_argument("--cooldown", type=int, default=900,
                    help="short rest after a throttle with no reset time; the "
                         "preflight gate makes the real decision afterwards")
    ap.add_argument("--max-cooldown", type=int, default=8 * 3600,
                    help="never wait longer than this, even if the page says so")
    ap.add_argument("--reset-margin", type=int, default=180,
                    help="seconds added to a reset time the page named")
    ap.add_argument("--retry-delay", type=int, default=60,
                    help="first wait after a crash, seconds")
    ap.add_argument("--retry-step", type=int, default=60,
                    help="added to the crash wait each time")
    ap.add_argument("--max-failures", type=int, default=2,
                    help="consecutive failures before giving up (default 2)")
    ap.add_argument("--first-wait", type=int, default=0,
                    help="seconds to wait before the very first group, for a "
                         "profile that was throttled shortly before this start")
    ap.add_argument("--heavy-preflight", action="store_true", default=True,
                    help="preflight with the site's index query rather than a "
                         "one-liner, so it can see the silent throttle")
    ap.add_argument("--light-preflight", dest="heavy_preflight",
                    action="store_false", help="cheaper, and blind to the stall")
    ap.add_argument("--no-preflight", action="store_true",
                    help="do not check the account before resuming after a wait")
    ap.add_argument("--preflight-tries", type=int, default=6,
                    help="how many times to re-check before giving up and going on")
    ap.add_argument("--preflight-wait", type=int, default=1800,
                    help="extra rest when the check still says limited, seconds")
    ap.add_argument("--preflight-timeout", type=int, default=180,
                    help="seconds to allow the check itself")
    ap.add_argument("--check", action="store_true",
                    help="audit what is on disk and exit")
    args = ap.parse_args()

    if not args.session_dir:
        args.session_dir = str(ROOT / ".sessions" / args.site)
    if args.check:
        return check(args)
    if not args.world:
        ap.error("--world is required unless --check is given")

    if args.out_root:
        global RUNS
        RUNS = Path(args.out_root) if Path(args.out_root).is_absolute() \
            else ROOT / args.out_root
    RUNS.mkdir(parents=True, exist_ok=True)
    log = RUNS / f"runqueue_{Path(args.session_dir).name}_{args.world}.log"
    say(f"runqueue up: {args.world} on {args.session_dir} "
        f"(group deadline {args.group_timeout//60} min, "
        f"cooldown {args.cooldown//60} min)", log)
    try:
        return queue(args, log)
    except KeyboardInterrupt:
        say("interrupted; --resume carries on from here", log)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
