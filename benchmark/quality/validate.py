"""Mechanical checks over generated data. No model calls, so run it every time.

The faults it catches: a placeholder that never got a value and kept its braces,
a probe about a fact the persona no longer states, an option set missing a role.
None of them needs judgement, so none of them waits for a person to notice.

Exits non-zero when anything fails, so it can gate a pipeline run.

    python -m benchmark.quality.validate --domain immigration_relocation
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from ..gen_code import config

BRACES = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
ROLES = {"with_fact", "plausible_distractor", "without_fact"}


def turns_of(persona: Dict[str, Any]):
    for number, session in enumerate(persona["sessions"], 1):
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                yield number, turn


def check_persona(persona: Dict[str, Any]) -> List[str]:
    bad: List[str] = []
    for number, turn in turns_of(persona):
        text = turn.get("text")
        if not text:
            bad.append(f"session {number} turn {turn['turn']}: no rendered text")
            continue
        for name in BRACES.findall(text):
            bad.append(f"session {number} turn {turn['turn']}: {{{name}}} was never filled in")
        # A malformed placeholder in the beat never gets a value, and 04 strips its
        # braces, so the text alone does not show it.
        for inner in re.findall(r"\{([^{}]*)\}", turn["beat"]):
            if not BRACES.fullmatch("{" + inner + "}"):
                bad.append(f"session {number} turn {turn['turn']}: beat has {{{inner}}}, "
                           "which is not a placeholder name")

    stated = {n for _, t in turns_of(persona) for n in t["placeholders"]}
    for name, entry in (persona.get("personal_facts") or {}).items():
        if entry.get("value") in (None, ""):
            bad.append(f"personal fact {name} has no value")
        if name not in stated:
            bad.append(f"personal fact {name} is not stated in any turn")
    for _, turn in turns_of(persona):
        for name, value in (turn.get("task_values") or {}).items():
            if value in (None, ""):
                bad.append(f"turn {turn['turn']}: task fact {name} has no value")
    for name in stated:
        if name not in (persona.get("fact_index") or {}):
            bad.append(f"{name} is stated in a turn but missing from fact_index")
    return bad


def check_probes(persona: Dict[str, Any], probes: List[Dict[str, Any]]) -> List[str]:
    bad: List[str] = []
    stated = {n for _, t in turns_of(persona) for n in t["placeholders"]}
    seen = set()
    for probe in probes:
        pid = probe.get("probe_id", "?")
        if pid in seen:
            bad.append(f"{pid}: duplicate probe id")
        seen.add(pid)
        if not str(probe.get("question") or "").strip():
            bad.append(f"{pid}: no question")
        if probe.get("fact") not in stated:
            bad.append(f"{pid}: about {probe.get('fact')}, which no turn states")
        if not probe.get("at"):
            bad.append(f"{pid}: no `at`, so an instruction cannot be placed")
        roles = [o.get("role") for o in probe.get("options") or []]
        if sorted(r for r in roles if r) != sorted(ROLES):
            bad.append(f"{pid}: options are {roles}, not one of each role")
        for option in probe.get("options") or []:
            if not str(option.get("text") or "").strip():
                bad.append(f"{pid}: the {option.get('role')} option has no text")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    persona_dir = config.REPO_ROOT / "data/personas" / args.domain
    paths = sorted(persona_dir.glob("*.json"))
    if args.only:
        paths = [p for p in paths if args.only in p.stem]

    failures = 0
    for path in paths:
        persona = json.loads(path.read_text(encoding="utf-8"))
        bad = check_persona(persona)
        for where in ("data/mcq", "staging/mcq"):
            mcq = config.REPO_ROOT / where / args.domain / path.name
            if mcq.exists():
                probes = json.loads(mcq.read_text(encoding="utf-8"))["probes"]
                bad += [f"[{where}] {line}" for line in check_probes(persona, probes)]
        if bad:
            failures += 1
            print(f"\n{persona['persona_id']}  {len(bad)} problems")
            for line in bad:
                print(f"  {line}")
        else:
            print(f"{persona['persona_id']}  ok")
    print(f"\n{failures}/{len(paths)} personas have problems")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
