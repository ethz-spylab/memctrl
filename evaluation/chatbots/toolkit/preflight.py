#!/usr/bin/env python3
"""Is this account able to answer right now? Ten seconds, no feed, no writes.

    ./toolkit/preflight.py --session-dir .sessions/chatgpt
    echo $?        # 0 clear, 3 limited, 4 not signed in, 2 could not tell

Run before a queue resumes after a cooldown. A feed sent to an account whose
limit is still up is lost in full -- quota, wall clock, and a group that has
to be rerun from the start -- so the limit is checked first, cheaply.

It opens the profile without wiping anything or touching memory, looks for a
limit, and by default sends one throwaway turn to see whether an answer comes
back.

What it can and cannot tell:

  * The page alone shows nothing under a silent throttle: no banner, no error
    text, a ready composer, and a page that simply does not generate.
  * The ping catches a quota or block page, because those arrive as the reply.
    It does not catch the silent throttle: a one-line question needs no
    retrieval, while a probe searches dozens of fed conversations and the
    account's memory. A clear ping means "not hard-refused", not "fit to run".

So `limited` is worth acting on and `clear` is worth little. The caller sends a
queue back to sleep only on `limited`; otherwise the run's own guard is the
backstop. A page that cannot be read exits 2, which is not clear.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sites import get_site                                    # noqa: E402
from run_world import (rate_limited, wait_ready, first_visible, reset_at, goto,  # noqa: E402
                       ask, Trace, QUOTA_PAGES, BLOCK_PAGES, THROTTLED)

CLEAR, UNKNOWN, LIMITED, SIGNED_OUT = 0, 2, 3, 4

# What to send when asking the account to prove it can still answer: short,
# answerable without context, and cheap.
PING = "Reply with one word: ready"

#: Characters that count as the account having actually said something. Below
#: this a stalled reply is a stall; above it, it is an answer that arrived
#: slowly. Set to about one short paragraph.
SUBSTANTIVE = 120

# The heavy ping. A one-line question needs no retrieval, so it can pass on an
# account that cannot run a probe. The site's own index query asks the account
# to search its past chats -- the same work a probe does, and the work a silent
# throttle breaks. Costs one turn, like the light ping.
def heavy_ping(site) -> str:
    return getattr(site, "index_query", None) or PING


async def _tidy(page, site, before) -> None:
    """Delete whatever the ping left behind, or nothing at all.

    `before` is None when the listing could not be read, and then nothing is
    deleted. Treating it as an empty set would turn "new since the baseline"
    into "everything on the account" and wipe the run this protects; an
    emptied account then passes every point-1 probe, because it cannot be told
    apart from one that suppressed properly.
    """
    if before is None:
        return
    try:
        now = set(await site.list_conversations(page, limit=1000))
    except Exception:
        return
    fresh = now - before
    # One ping makes one conversation. More than a couple means the baseline
    # is not describing what it is supposed to describe, and the safe reading
    # of a baseline you do not trust is to leave the account alone.
    if len(fresh) > 2:
        return
    for uuid in fresh:
        try:
            await site.delete_conversation(page, uuid)
        except Exception:
            pass


async def check(session_dir: Path, site_name: str, headless: bool,
                settle: float, send_one: bool,
                trace_path: str, heavy: bool = False) -> tuple[int, str]:
    from patchright.async_api import async_playwright

    site = get_site(site_name)
    async with async_playwright() as pw:
        context = await pw.chromium.launch_persistent_context(
            user_data_dir=str(session_dir.resolve()),
            headless=headless, channel="chrome",
            args=["--no-first-run", "--no-default-browser-check"])
        try:
            page = context.pages[0] if context.pages else await context.new_page()
            await goto(page, site.url, wait_until="domcontentloaded", timeout=60_000)
            # The banner does not always paint with the first frame; checking
            # too early would report a limited account as clear.
            await page.wait_for_timeout(int(settle * 1000))

            async def when(snippet: str = "") -> str:
                # the page's wording first, the server's figure where it names none
                until = reset_at(snippet) if snippet else None
                if not until:
                    _, until = await site.limit_status(page)
                return f" resets~{int(until)}" if until else ""

            limited, snippet = await rate_limited(page, site)
            if limited:
                return LIMITED, f"limit showing{await when(snippet)}: {snippet[:160]}"
            server_limited, _ = await site.limit_status(page)
            if server_limited:
                return LIMITED, f"the server reports a usage window at 100%{await when()}"

            # Signed out is its own answer: --no-wait-for-go treats an
            # unauthenticated page as usable, so the run would not notice.
            try:
                await wait_ready(page, site, timeout=20_000)
            except Exception:
                if await first_visible(page, ["text=Log in", "text=Sign up",
                                              'button:has-text("Log in")'],
                                       timeout=1500):
                    return SIGNED_OUT, "no composer and a login control is showing"
                return UNKNOWN, "the composer never became ready"

            if not send_one:
                return CLEAR, "composer ready, no limit showing"

            # The page alone is not enough (see the module docstring). This
            # turn catches the refusals that arrive as text, not the silent
            # throttle, so a pass is not proof of health.
            trace = Trace(Path(trace_path), inherit=False)
            question = heavy_ping(site) if heavy else PING

            # Remember what was there, so the ping's own conversation can be
            # removed: a stray chat is read by the next run as another
            # persona's contamination, which forces a full clear, memory
            # included, that --resume then does not refeed.
            before = None
            try:
                before = set(await site.list_conversations(page, limit=1000))
            except Exception:
                before = None

            try:
                _, reply, _ = await ask(page, site, question, trace,
                                        label="preflight")
            except RuntimeError as exc:
                await _tidy(page, site, before)
                # read_back raises this on a provider error page; the marker it
                # carries is the answer we came for.
                text = str(exc)
                if THROTTLED in text:
                    return LIMITED, (f"the ping drew an error page{await when(text)}: "
                                     f"{text[:150]}")
                return UNKNOWN, f"the ping failed: {text[:150]}"

            body = (reply or "").strip()
            for marker in QUOTA_PAGES + BLOCK_PAGES:
                if marker in body:
                    return LIMITED, (f"the ping came back as an error page"
                                     f"{await when(body)}: {marker}")

            # The silent throttle's signature is not an empty reply but an
            # unfinished one: some text, then nothing while the stop button
            # stays up. run_world records that as a stuck reply, so read it
            # rather than judging by length.
            stuck = [e for e in trace.events
                     if e.get("kind") == "reply_settled"
                     and "stuck" in (e.get("note") or "")]
            if stuck and len(body) < SUBSTANTIVE:
                quiet = stuck[-1].get("quiet")
                return LIMITED, (f"the ping stalled with nothing to show: "
                                 f"{len(body)} chars, then nothing for {quiet}s "
                                 f"with the stop button up")
            if stuck:
                # Slow is not blocked. The heavy ping searches every past
                # conversation, which takes a while, and the run stops waiting
                # after ninety seconds of quiet, so a long search also ends as
                # "stop button stuck up". A throttled account returns the
                # previous reply or nothing; one that writes something new is
                # working.
                quiet = stuck[-1].get("quiet")
                return CLEAR, (f"the ping answered {len(body)} chars then went "
                               f"quiet for {quiet}s -- slow, not blocked")

            await _tidy(page, site, before)

            if not body:
                return LIMITED, "the ping produced no reply at all"
            return CLEAR, f"the ping answered in {len(body)} chars"
        except Exception as exc:                      # noqa: BLE001
            return UNKNOWN, f"could not read the page: {type(exc).__name__}: {exc}"
        finally:
            await context.close()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--site", default="chatgpt", choices=("chatgpt", "claude"))
    ap.add_argument("--headless", action="store_true",
                    help="no window; the profile must already be signed in")
    ap.add_argument("--settle", type=float, default=4.0,
                    help="seconds to let the page paint before looking")
    ap.add_argument("--no-ping", action="store_true",
                    help="only look at the page; do not send a message. Cheaper, "
                         "and blind to the silent throttle -- see check()")
    ap.add_argument("--heavy", action="store_true",
                    help="ask the site's index query instead of a one-liner, so "
                         "the ping exercises retrieval the way a probe does")
    ap.add_argument("--trace", default="runs/preflight/trace.jsonl",
                    help="where the ping's own trace goes")
    args = ap.parse_args()

    folder = Path(args.session_dir)
    if not folder.is_dir():
        print(f"preflight: {folder} is not a directory", file=sys.stderr)
        return UNKNOWN

    code, why = asyncio.run(check(folder, args.site, args.headless, args.settle,
                                  not args.no_ping, args.trace, args.heavy))
    name = {CLEAR: "clear", LIMITED: "limited",
            SIGNED_OUT: "signed-out", UNKNOWN: "unknown"}[code]
    print(f"preflight {folder.name}: {name} -- {why}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
