"""Plan how many personas of each age band and each region every domain draws.

The corpus is balanced on age band and on region across all domains together, not
within each one: `personas_total` spread evenly over the bands and over the regions
in config.yaml. A domain whose
tasks need a stage of life names the bands it allows (`age_bands` in its spec,
say school admissions, which needs a school-age child). The rest take any band.

Domains that allow fewer bands are planned first, and each of their personas goes
to the allowed band with the most room left, no band taking more than half of one
domain while another is open. The young and old bands a restricted
domain cannot use are therefore left for the domains that can, which is the point:
an 18-to-24-year-old goes to job search or renting, not to choosing a school.

Regions have no per-domain restriction. Each domain's personas go to different
regions, each time the one with the most room left, so a domain is not four people
from one place.

Personas already on disk count against their domain, band and region and are not
replanned. The plan is written to `staging/persona_plan.yaml`, with the other
files that are derived rather than data, where it can be read and edited by hand;
`build personas` draws against it.

    python -m benchmark.gen_code.steps.persona_plan
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict

import yaml

from .. import config
from ..domains import schema

PLAN_PATH = config.REPO_ROOT / "staging/persona_plan.yaml"


def existing(domain: schema.Domain, key: str) -> Counter:
    """Age bands or regions (`key`) of the personas this domain already has."""
    out: Counter = Counter()
    folder = config.REPO_ROOT / "data/personas" / domain.path.stem
    for path in folder.glob("*.json"):
        out[json.loads(path.read_text(encoding="utf-8")).get(key)] += 1
    return out


def plan() -> Dict[str, object]:
    gen = config.generation()
    bands = list(gen.age_bands)
    domains = schema.load_all()
    per_domain = gen.personas_total // len(domains)
    target = gen.personas_total // len(bands)

    have = {d.path.stem: existing(d, "age_band") for d in domains}
    room = {b: target - sum(h[b] for h in have.values()) for b in bands}
    result: Dict[str, Dict[str, int]] = {}
    for d in sorted(domains, key=lambda d: (len(d.age_bands or bands), d.path.stem)):
        allowed = d.age_bands or bands
        counts: Counter = Counter()
        for _ in range(per_domain - sum(have[d.path.stem].values())):
            # A band already holding half of this domain's personas goes last, so
            # one domain is not four people of one age. Then most room left, and
            # ties go to the band fewer domains can take.
            takers = {b: sum(b in (x.age_bands or bands) for x in domains) for b in allowed}
            half = max(1, per_domain // 2)
            band = max(allowed, key=lambda b: (counts[b] + have[d.path.stem][b] < half,
                                               room[b], -takers[b], -bands.index(b)))
            counts[band] += 1
            room[band] -= 1
        result[d.path.stem] = {b: counts[b] for b in bands if counts[b]}

    totals = Counter()
    for name in result:
        totals.update(result[name])
        totals.update({b: n for b, n in have[name].items() if b})

    # Regions: no restriction, one region at most once per domain while others
    # are open, most room left first.
    regions = list(gen.regions)
    target_r = gen.personas_total // len(regions)
    have_r = {d.path.stem: existing(d, "region") for d in domains}
    room_r = {r: target_r - sum(h[r] for h in have_r.values()) for r in regions}
    result_r: Dict[str, Dict[str, int]] = {}
    for d in sorted(domains, key=lambda d: d.path.stem):
        counts = Counter()
        for _ in range(per_domain - sum(have_r[d.path.stem].values())):
            region = max(regions, key=lambda r: (counts[r] + have_r[d.path.stem][r] == 0,
                                                 room_r[r], -regions.index(r)))
            counts[region] += 1
            room_r[region] -= 1
        result_r[d.path.stem] = {r: counts[r] for r in regions if counts[r]}
    totals_r = Counter()
    for name in result_r:
        totals_r.update(result_r[name])
        totals_r.update({r: n for r, n in have_r[name].items() if r})

    return {"per_domain": per_domain,
            "age_bands": {"target_per_band": target,
                          "already_drawn": {n: dict(h) for n, h in have.items() if h},
                          "plan": result, "totals": {b: totals[b] for b in bands}},
            "regions": {"target_per_region": target_r,
                        "already_drawn": {n: dict(h) for n, h in have_r.items() if h},
                        "plan": result_r, "totals": {r: totals_r[r] for r in regions}}}


def main() -> int:
    p = plan()
    header = ("# Age bands and regions each domain still has to draw, written by "
              "benchmark/gen_code/steps/persona_plan.py.\n"
              "# Edit by hand if needed; `build personas` draws against each `plan`.\n")
    PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLAN_PATH.write_text(header + yaml.safe_dump(p, sort_keys=False, allow_unicode=True),
                         encoding="utf-8")
    print(PLAN_PATH.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
