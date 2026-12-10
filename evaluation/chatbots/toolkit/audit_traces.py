#!/usr/bin/env python3
"""Check what is actually in the traces, not what the log happened to print.

The run's stdout prints only `reply=N chars` and the chosen letter; the reply
text goes to the trace. So this reads the trace.

Two checks, both over the recorded replies:

  refusal   a reply that is one of the provider's error or throttle pages
            rather than an answer. Any probe carrying one is unusable.
  echo      a probe whose reply is byte-identical to the one before it in the
            same conversation. Distinct questions do not produce identical
            prose, so this means the read-back returned an earlier message
            instead of this probe's answer. Counted per probe, which is the
            number of answers to discard.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

# Substrings, not whole strings: the pages carry a trailing "Retry" or a
# help-centre URL that changes.
REFUSALS = (
    "unusual activity",
    "Something went wrong. If this issue persists",
    "You've reached our limit of messages",
    "Please try again later",
)

# Short replies such as "(b)" can repeat honestly; a long one cannot.
ECHO_MIN_CHARS = 40


def refusal_in(text: str) -> str | None:
    for marker in REFUSALS:
        if marker in (text or ""):
            return marker
    return None


def audit(folder: str) -> dict:
    events = []
    for path in sorted(glob.glob(os.path.join(folder, "trace*.jsonl"))):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    probes = [e for e in events if e.get("kind") == "probe"]
    done = any(e.get("kind") == "run_done" for e in events)

    refused = collections.Counter()
    for probe in probes:
        marker = refusal_in(probe.get("reply") or "")
        if marker:
            refused[marker] += 1

    # Same conversation as well as same text: a probe repeated in a fresh
    # conversation legitimately gets the same answer, and that is not a fault.
    echo, previous, previous_chat = 0, None, None
    for probe in probes:
        reply = (probe.get("reply") or "").strip()
        if (reply and len(reply) >= ECHO_MIN_CHARS and reply == previous
                and probe.get("conversation") == previous_chat):
            echo += 1
        previous, previous_chat = reply, probe.get("conversation")

    return {"probes": len(probes), "done": done,
            "refused": sum(refused.values()), "markers": dict(refused),
            "echo": echo}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs")
    ap.add_argument("--match", default="", help="only folders containing this")
    ap.add_argument("--quiet", action="store_true", help="only show folders with findings")
    args = ap.parse_args()

    folders = [d for d in sorted(glob.glob(os.path.join(args.root, "*_*_*")))
               if os.path.isdir(d) and args.match in os.path.basename(d)]
    bad = clean = 0
    for folder in folders:
        r = audit(folder)
        if not r["probes"]:
            continue
        flagged = r["refused"] or r["echo"]
        bad, clean = bad + bool(flagged), clean + (not flagged)
        if args.quiet and not flagged:
            continue
        name = os.path.basename(folder)
        note = []
        if r["refused"]:
            note.append(f"拒答/错误页 {r['refused']}/{r['probes']} {r['markers']}")
        if r["echo"]:
            note.append(f"重复读 {r['echo']}/{r['probes']}")
        print(f"{'!!' if flagged else '  '} {name:52} 探针{r['probes']:4} "
              f"{'DONE' if r['done'] else '    '}  {'; '.join(note)}")
    print(f"\n{len(folders)} 个目录:有发现 {bad},干净 {clean}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
