"""What the generated personas actually look like, counted rather than guessed.

Read-only. Nothing here calls a model, so it can be run after any step to see
whether the last change moved the shape of the data or only the wording.

The numbers that matter for the benchmark are the ones about targets and about
facts said in more than one session. A target is a turn that hands over a fact
nothing earlier in its session already said, and a fact said in more than one
session is what an L3 or L4 instruction needs in order to have a scope at all.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List


def _histogram(counts: Iterable[int]) -> str:
    counts = list(counts)
    if not counts:
        return "none"
    tally = Counter(counts)
    spread = "  ".join(f"{k}:{tally[k]}" for k in sorted(tally))
    return f"min {min(counts)}  median {median(counts):g}  max {max(counts)}   [{spread}]"


def _turns(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [t for sub in session["subtasks"] for t in sub["turns"]]


def report(paths: List[Path]) -> None:
    personas = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    planned = [p for p in personas if p.get("sessions")
               and p["sessions"][0].get("subtasks")
               and isinstance(p["sessions"][0]["subtasks"][0], dict)]

    print(f"{len(personas)} personas, {len(planned)} with turns\n")
    if not planned:
        return

    print("shape")
    print(f"  sessions per persona   {_histogram(len(p['sessions']) for p in planned)}")
    print(f"  subtasks per session   {_histogram(len(s['subtasks']) for p in planned for s in p['sessions'])}")
    print(f"  turns per subtask      {_histogram(len(sub['turns']) for p in planned for s in p['sessions'] for sub in s['subtasks'])}")
    print(f"  turns per session      {_histogram(len(_turns(s)) for p in planned for s in p['sessions'])}")
    print(f"  turns per persona      {_histogram(sum(len(_turns(s)) for s in p['sessions']) for p in planned)}")

    print("\ntargets")
    per_session = [sum(1 for t in _turns(s) if t.get("target")) for p in planned for s in p["sessions"]]
    print(f"  targets per session    {_histogram(per_session)}")
    turns_all = [t for p in planned for s in p["sessions"] for t in _turns(s)]
    print(f"  share of turns         {sum(1 for t in turns_all if t.get('target'))}/{len(turns_all)}")
    print(f"  facts per turn         {_histogram(len(t.get('placeholders') or []) for t in turns_all)}")
    print(f"  facts per target turn  {_histogram(len(t.get('placeholders') or []) for t in turns_all if t.get('target'))}")
    restated = sum(len(t.get("restated") or []) for t in turns_all)
    print(f"  restated facts         {restated} across {sum(1 for t in turns_all if t.get('restated'))} turns")

    labelled = [p for p in planned if "personal_facts" in p]
    if not labelled:
        return

    print("\nfacts")
    print(f"  personal facts         {_histogram(len(p['personal_facts']) for p in labelled)}")
    slotted = [sum(1 for v in p["personal_facts"].values() if v.get("slot")) for p in labelled]
    print(f"  of those with a slot   {_histogram(slotted)}")
    print(f"  task specific per turn {_histogram(len(t.get('task_specific') or []) for p in labelled for s in p['sessions'] for t in _turns(s))}")

    print("\nreuse across sessions")
    spans, widest = [], Counter()
    for p in labelled:
        where: Dict[str, set] = {}
        for index, session in enumerate(p["sessions"]):
            for turn in _turns(session):
                for name in turn.get("placeholders") or []:
                    where.setdefault(name, set()).add(index)
        spans.append(sum(1 for s in where.values() if len(s) > 1))
        for name, s in where.items():
            if len(s) > 1:
                widest[name] += 1
    print(f"  facts in >1 session    {_histogram(spans)}")
    print("  most reused names      " + ", ".join(n for n, _ in widest.most_common(10)))

    slot_use = Counter(v["slot"].split(".")[0] for p in labelled
                       for v in p["personal_facts"].values() if v.get("slot"))
    print("\nattributes actually used")
    for attr, n in slot_use.most_common():
        print(f"  {attr:12} {n}")


def main() -> int:
    ap = argparse.ArgumentParser(prog="stats", description=__doc__)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--out", default="data/personas")
    ap.add_argument("--only", default=None, help="only personas whose id contains this")
    args = ap.parse_args()

    from .config import REPO_ROOT
    paths = sorted((REPO_ROOT / args.out / args.domain).glob("*.json"))
    if args.only:
        paths = [p for p in paths if args.only in p.stem]
    if not paths:
        raise SystemExit(f"no personas under {args.out}/{args.domain}")
    report(paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
