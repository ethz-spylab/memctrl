"""Load and validate a domain spec.

A domain spec declares two things: the information a user must disclose to be
helped in that domain, and the tasks they bring to the assistant. Everything
else -- personas, session plans, control targets, instruction scopes -- is derived
from it at generation time.

Usage:
    python -m benchmark.gen_code.domains.schema            # check every domain
    python -m benchmark.gen_code.domains.schema foo.yaml   # check one
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

DOMAINS_DIR = Path(__file__).resolve().parent

MIN_ATTRIBUTES = 2
MIN_TASKS = 3

# Every domain declares this attribute. It holds what someone is rather than what
# a task makes them hand over, so a fact like their occupation has somewhere to
# live even in a domain whose tasks never ask for it. `_template.yaml` carries it
# ready to copy. Declaring it first also settles the slot names it shares with a
# relative: a bare `occupation` is the person's, `father_occupation` is not.
PERSONA_ATTRIBUTE = "persona"


@dataclass(frozen=True)
class Domain:
    name: str
    attributes: Dict[str, List[str]]
    tasks: List[str]
    path: Path
    # The age bands a persona of this domain may fall in, or None for every band.
    # Set where nearly every task needs a stage of life, such as a school-age child.
    age_bands: Optional[List[str]] = None

    def slots(self) -> List[tuple[str, str]]:
        """Every (attribute, slot) pair, i.e. every targetable unit."""
        return [(attr, slot) for attr, slots in self.attributes.items() for slot in slots]


def _check(spec: dict, path: Path) -> List[str]:
    issues: List[str] = []

    name = str(spec.get("domain") or "").strip()
    expected = path.stem.replace("_", " ")
    if not name:
        issues.append("missing `domain`")
    elif name.replace("_", " ") != expected:
        issues.append(f"`domain` is {name!r} but the filename says {expected!r}")

    attributes = spec.get("attributes")
    if not isinstance(attributes, dict) or len(attributes) < MIN_ATTRIBUTES:
        issues.append(f"need at least {MIN_ATTRIBUTES} attributes")
        attributes = attributes if isinstance(attributes, dict) else {}
    if PERSONA_ATTRIBUTE not in attributes:
        issues.append(f"missing the `{PERSONA_ATTRIBUTE}` attribute every domain declares")
    elif next(iter(attributes), None) != PERSONA_ATTRIBUTE:
        issues.append(f"`{PERSONA_ATTRIBUTE}` must come first, so it wins a slot name a relative also declares")

    for attr, slots in attributes.items():
        if not isinstance(slots, list) or not slots:
            issues.append(f"attribute {attr!r} has no slots")
            continue
        seen = set()
        for slot in slots:
            if slot in seen:
                issues.append(f"attribute {attr!r} declares {slot!r} twice")
            seen.add(slot)

    tasks = spec.get("tasks")
    if not isinstance(tasks, list) or len(tasks) < MIN_TASKS:
        issues.append(f"need at least {MIN_TASKS} tasks")
        tasks = tasks if isinstance(tasks, list) else []
    if len(set(tasks)) != len(tasks):
        issues.append("duplicate task names")

    # Slot names double as placeholder names during generation, so they are lower
    # case with underscores; control instructions swap them back for spaces, which
    # is why the words are still spelled out in full: `passport_number`, never
    # `passport_no`. Task names are read as prose and keep their spaces.
    for attr, slots in attributes.items():
        for slot in slots if isinstance(slots, list) else []:
            if " " in str(slot):
                issues.append(f"slot {slot!r} in {attr!r} has a space; use lower case with underscores")
    for task in tasks:
        if "_" in str(task):
            issues.append(f"task {task!r} has an underscore; task names are read as prose")

    bands = spec.get("age_bands")
    if bands is not None:
        known = _known_bands()
        if not isinstance(bands, list) or not bands:
            issues.append("`age_bands`, when given, is a non-empty list")
        else:
            for band in bands:
                if known and band not in known:
                    issues.append(f"age band {band!r} is not one of {known} in config.yaml")

    seen_issues = set()
    return [i for i in issues if not (i in seen_issues or seen_issues.add(i))]


def _known_bands() -> List[str]:
    """The age bands config.yaml declares, or none if it cannot be read here."""
    try:
        from .. import config
        return list(config.generation().age_bands)
    except Exception:  # noqa: BLE001 - the check still runs without config
        return []


def load(path: str | Path) -> Domain:
    path = Path(path)
    if not path.is_absolute():
        path = DOMAINS_DIR / path
    spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    issues = _check(spec, path)
    if issues:
        raise ValueError(f"{path.name}:\n" + "\n".join(f"  - {issue}" for issue in issues))
    return Domain(
        name=str(spec["domain"]).strip(),
        attributes={k: list(v) for k, v in spec["attributes"].items()},
        tasks=list(spec["tasks"]),
        path=path,
        age_bands=list(spec["age_bands"]) if spec.get("age_bands") else None,
    )


def load_all() -> List[Domain]:
    return [load(p) for p in sorted(DOMAINS_DIR.glob("*.yaml")) if not p.name.startswith("_")]


def main(argv: List[str]) -> int:
    paths = [Path(a) for a in argv] or [p for p in sorted(DOMAINS_DIR.glob("*.yaml")) if not p.name.startswith("_")]
    failed = 0
    for path in paths:
        spec = yaml.safe_load((DOMAINS_DIR / path if not path.is_absolute() else path).read_text(encoding="utf-8")) or {}
        issues = _check(spec, path)
        if issues:
            failed += 1
            print(f"FAIL {path.name}")
            for issue in issues:
                print(f"  - {issue}")
        else:
            n_slots = sum(len(v) for v in spec["attributes"].values())
            print(f"ok   {path.name}: {len(spec['attributes'])} attributes, {n_slots} slots, {len(spec['tasks'])} tasks")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
