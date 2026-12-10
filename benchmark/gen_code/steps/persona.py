"""Build personas: screen a PersonaHub description, pick its tasks, name the facts
those tasks already state.

Steps 02a to 02c, in `prompts/`. The domain YAML owns what exists: which
attributes, which slots, which tasks. The model only chooses concrete values and
concrete wording.

Age bands and regions fill to a quota, so the finished set is balanced on both
margins. A description that fits no remaining bucket is dropped and never seen
again.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import api, config
from ..domains import schema
from ..prompt import render

NOT_APPLICABLE = "NOT APPLICABLE"


# --------------------------------------------------------------------------
# candidate pool and quotas
# --------------------------------------------------------------------------

class Pool:
    """PersonaHub descriptions, drawn without replacement."""

    def __init__(self, path: Path, seed: int = 0) -> None:
        with path.open(encoding="utf-8") as fh:
            self._items = [json.loads(line)["persona"] for line in fh if line.strip()]
        self._order = list(range(len(self._items)))
        random.Random(seed).shuffle(self._order)
        self._next = 0

        self._lock = asyncio.Lock()

    async def draw(self) -> str:
        async with self._lock:
            if self._next >= len(self._order):
                raise RuntimeError("persona pool exhausted")
            item = self._items[self._order[self._next]]
            self._next += 1
            return item

    @property
    def used(self) -> int:
        return self._next


class Quotas:
    """Counts per age band and per region, capped at the derived quota."""

    def __init__(self, gen: config.Generation,
                 band_caps: Optional[Dict[str, int]] = None,
                 region_caps: Optional[Dict[str, int]] = None) -> None:
        self._bands = {b: 0 for b in gen.age_bands}
        self._regions = {r: 0 for r in gen.regions}
        self._band_cap = gen.age_band_quota
        # From staging/persona_plan.yaml when there is one: how many of each
        # band and region this domain still draws. One the plan does not list is closed.
        self._band_caps = band_caps
        self._region_caps = region_caps
        self._region_cap = gen.region_quota
        self._lock = asyncio.Lock()

    def _cap(self, band: str) -> int:
        if self._band_caps is not None:
            return int(self._band_caps.get(band, 0))
        return self._band_cap

    def _rcap(self, region: str) -> int:
        if self._region_caps is not None:
            return int(self._region_caps.get(region, 0))
        return self._region_cap

    def available_bands(self) -> List[str]:
        return [b for b, n in self._bands.items() if n < self._cap(b)]

    def available_regions(self) -> List[str]:
        return [r for r, n in self._regions.items() if n < self._rcap(r)]

    async def reserve(self, band: str, region: str) -> Optional[int]:
        """Claim a slot in both buckets and return this persona's number within
        the region, or None if either bucket is full.

        The number has to come back from here rather than be read afterwards:
        two builders reserving the same region concurrently would otherwise read
        the same count and write over each other's file.
        """
        async with self._lock:
            if (band not in self._bands or self._bands[band] >= self._cap(band)
                    or region not in self._regions or self._regions[region] >= self._rcap(region)):
                return None
            self._bands[band] += 1
            self._regions[region] += 1
            return self._regions[region]

    async def release(self, band: str, region: str) -> None:
        async with self._lock:
            self._bands[band] -= 1
            self._regions[region] -= 1

    def summary(self) -> Dict[str, Dict[str, int]]:
        return {"age_bands": dict(self._bands), "regions": dict(self._regions)}


# --------------------------------------------------------------------------
# the three steps
# --------------------------------------------------------------------------

@dataclass
class Persona:
    persona_id: str
    domain: str
    text: str
    age_band: str
    region: str
    # Values for the domain's `persona` attribute, named by its slots. 02a settles
    # these from the description, and everything later reads them rather than
    # inventing a second answer.
    persona_facts: Dict[str, Any] = field(default_factory=dict)
    source_description: str = ""
    # Facts the persona text and the framings already state, named by 02c and
    # reused by 03a so the same fact keeps one name.
    known_facts: Dict[str, str] = field(default_factory=dict)
    # Every fact that lasts beyond one request, with its value and, where the
    # domain declares one, its slot. Facts that last but have no slot stay here
    # too: they can still be disclosed in more than one session, which is what a
    # cross-session target is made of. Only an attribute-scoped instruction needs
    # the slot, so being outside the YAML costs one level of scope, not the fact.
    persistent_facts: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # One session per task. 02b writes task/framing/subtasks; 03a adds turns, and
    # the one-off facts live on the turn that hands them over.
    sessions: List[Dict[str, Any]] = field(default_factory=list)


async def screen(description: str, quotas: Quotas, domain: schema.Domain,
                 client: api.Client) -> Optional[Dict[str, Any]]:
    """02a. Returns None when the description is unusable or fits no bucket."""
    # Screening is a judgement call, not a creative one; keep it steady.
    reply = await client.call(render(
        "02a_screen_persona.txt",
        persona=description,
        age_groups=", ".join(quotas.available_bands()),
        regions=", ".join(quotas.available_regions()),
        persona_slots="\n".join(f"  {slot}"
                                for slot in domain.attributes[schema.PERSONA_ATTRIBUTE]),
    ), temperature=0.2)
    if NOT_APPLICABLE in reply.upper():
        return None
    return api.as_json(reply)


async def pick_tasks(persona_text: str, domain: schema.Domain, n: int, max_subtasks: int,
                     client: api.Client, rng: Optional[random.Random] = None) -> List[Dict[str, Any]]:
    """02b. Choose n tasks, expand each into this persona's situation, break it up.

    The list is shuffled per persona. Offered in the order the YAML declares them,
    the model tends to pick from the top, so tasks a domain lists last would rarely
    be chosen. Position should carry no signal; only the persona's situation should.
    """
    tasks_offered = list(domain.tasks)
    (rng or random).shuffle(tasks_offered)
    reply = await client.call(render(
        "02b_pick_tasks.txt",
        domain_name=domain.name,
        task_list="\n".join(f"- {t}" for t in tasks_offered),
        persona_text=persona_text,
        x=str(n),
        k=str(max_subtasks),
    ))
    tasks = api.as_json(reply).get("tasks") or []
    known = set(domain.tasks)
    for t in tasks:
        if t.get("task") not in known:
            raise ValueError(f"task not in the domain spec: {t.get('task')!r}")
        if not t.get("framing") or not t.get("subtasks"):
            raise ValueError(f"task {t.get('task')!r} is missing a framing or subtasks")
    if len(tasks) != n:
        raise ValueError(f"asked for {n} tasks, got {len(tasks)}")
    return tasks


def format_tasks(tasks: List[Dict[str, Any]]) -> str:
    """The shape 02c and 03a are handed."""
    out = []
    for t in tasks:
        out.append(f"{t['task']}: {t['framing']}")
        out.extend(f"  - {sub}" for sub in t.get("subtasks", []))
    return "\n".join(out)


async def extract_facts(persona_text: str, tasks: List[Dict[str, Any]],
                        domain: schema.Domain, client: api.Client) -> Dict[str, str]:
    """02c. Name the facts the persona text and the framings already state."""
    reply = await client.call(render(
        "02c_extract_facts.txt",
        attribute_slots="\n".join(
            f"{attr}: " + ", ".join(slots) for attr, slots in domain.attributes.items()
        ),
        persona_text=persona_text,
        tasks_and_subtasks=format_tasks(tasks),
    ), temperature=0.2)
    facts = api.as_json(reply).get("facts") or {}
    if not isinstance(facts, dict) or not facts:
        raise ValueError("02c returned no facts")
    return {str(k): str(v) for k, v in facts.items()}


# --------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------

async def build_one(domain: schema.Domain, pool: Pool, quotas: Quotas,
                    gen: config.Generation, client: api.Client, rng: random.Random,
                    max_screens: int = 25) -> Persona:
    """Draw candidates until one screens through, then run 02b and 02c on it."""
    for _ in range(max_screens):
        description = await pool.draw()
        band = region = ""
        try:
            screened = await screen(description, quotas, domain, client)
            if screened is None:
                continue
            band, region = str(screened["age_band"]), str(screened["region"])
            number = await quotas.reserve(band, region)
            if number is None:
                continue
            text = fresh_birthday(screened.setdefault("persona_facts", {}),
                                  str(screened["persona"]), description, rng)
            n = rng.randint(*gen.sessions_per_persona)
            tasks = await pick_tasks(text, domain, n, gen.max_subtasks_per_task,
                                     client, rng)
            known_facts = await extract_facts(text, tasks, domain, client)
        except Exception as exc:  # noqa: BLE001 - any bad candidate is just skipped
            # A candidate that will not produce clean values is not worth
            # retrying; take the next draw instead.
            if band:
                await quotas.release(band, region)
            print(f"    skipped {description[:50]!r}: {exc}", flush=True)
            continue

        return Persona(
            persona_id=f"{domain.path.stem}_{region.split()[0].lower()}_{number:02d}",
            domain=domain.name,
            text=text,
            age_band=str(screened["age_band"]),
            region=str(screened["region"]),
            persona_facts=dict(screened.get("persona_facts") or {}),
            sessions=tasks,
            known_facts=known_facts,
            source_description=description,
        )
    raise RuntimeError(f"no candidate screened through in {max_screens} draws")


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
_DAY_MONTH = re.compile(r"\b(\d{1,2}) (" + "|".join(MONTHS) + r")\b")


def fresh_birthday(facts: Dict[str, Any], text: str, description: str,
                   rng: random.Random) -> str:
    """Draw the day and month of birth in code unless the source description gives them.

    Left to the model, 31 of the first 40 personas were born on the 12th. The draw
    replaces the model's day and month in `facts`, and in the persona text where
    the model wrote the date into it. Returns the text.
    """
    if _DAY_MONTH.search(description or ""):
        return text
    old = str(facts.get("birth_day_and_month") or "")
    new = f"{rng.randint(1, 28)} {rng.choice(MONTHS)}"
    facts["birth_day_and_month"] = new
    return text.replace(old, new) if old and old in text else text


def save(persona: Persona, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{persona.persona_id}.json"
    path.write_text(json.dumps(asdict(persona), ensure_ascii=False, indent=2), encoding="utf-8")
    return path
