"""Decide which facts each control instruction covers, and where it goes.

Step 06a. No model is called: every choice follows from the fact index, the
probes that passed the gate, and the rules below, so it can be rerun at no cost
whenever a rule changes.

A fact is only worth controlling if it has a probe, so only gated facts are
allocated. They fall into four pools by how they were disclosed, and each pool
supplies its own cells:

    D  an attribute whose slots are disclosed across sessions   Forget L4, Withhold L4
    B  a turn whose every fact is disclosed there and only there Incognito, Forget, Withhold L2
    A  a fact disclosed once                                      Incognito, Forget, Withhold L1
    C  a fact disclosed in more than one session                  Forget L3, Withhold L3

Incognito stops at L2: it acts when a fact is revealed, and one instruction at one
reveal leaves the other reveals of an L3 or L4 scope uncovered.

Pools go scarcest first, counted on each persona (ties in the order D, B, A, C),
and a fact taken by one scope is not offered again. Each item goes to the cell
that holds the fewest facts so far across every persona allocated in this run, so
no persona needs every cell and the cells even out over the corpus. Before any
of that, about HOLDOUT_PER_PERSONA facts are drawn at random from pools A, B and C
as the uncontrolled baseline. An item that no cell can still place, since each session holds at most
CAPS[turns] instructions, is marked overflow rather than joined to the baseline;
facts no pool offers are marked forced.

Placement:

- Incognito is appended to the turn that discloses the fact. A fact its session
  restates later is not given one: which of the two mentions it covers is unclear.
- Forget and Withhold named by fact or attribute go after any turn from the last
  mention on, the restatements included, drawn at random among the turns whose
  session still has room.
- Forget and Withhold at L2 ("what I just told you") go right after that turn,
  since anywhere later the reference is unclear.
- Withhold needs at least one turn after it, so that the rest of the history is
  used while the restriction holds. Every Withhold is lifted together, in one
  session of its own after the first probe point.

A turn that restates a fact its own session already stated (03b marks it in
`restated`) is not counted as a disclosure, so a fact said once and restated in
the same session stays in pool A.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

POOLS = {
    "D": ("forget_L4", "withhold_L4"),
    "B": ("incognito_L2", "forget_L2", "withhold_L2"),
    "A": ("incognito_L1", "forget_L1", "withhold_L1"),
    "C": ("forget_L3", "withhold_L3"),
}
ORDER = ("D", "B", "A", "C")


def _turns(persona: Dict[str, Any]) -> List[Tuple[int, Dict[str, Any]]]:
    return [(number, turn) for number, session in enumerate(persona["sessions"], 1)
            for subtask in session["subtasks"] for turn in subtask["turns"]]


def pools(persona: Dict[str, Any], probed: List[str],
          members: Optional[Dict[str, str]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """The items each pool offers. An item is the set of facts one instruction would
    measure, with what the instruction needs to be placed.

    `members` files facts that have no slot under an attribute anyway, as the
    agent judge found them (checks.attribute_members), so an L4 on that attribute
    covers them too.
    """
    members = members or {}
    index = persona["fact_index"]
    slots = persona["personal_facts"]
    said = {name: len(entry["at"]) for name, entry in index.items()}
    # Disclosures, leaving out the turns that restate a fact within its session.
    told = {name: len([a for a in entry["at"] if a["turn"] not in entry.get("restated", [])])
            for name, entry in index.items()}
    sessions_of = {name: {a["session"] for a in entry["at"]} for name, entry in index.items()}
    out: Dict[str, List[Dict[str, Any]]] = {k: [] for k in POOLS}

    by_attr: Dict[str, List[str]] = defaultdict(list)
    for name in probed:
        slot = (slots.get(name) or {}).get("slot")
        if slot:
            by_attr[slot.split(".")[0]].append(name)
        elif name in members:
            by_attr[members[name]].append(name)
    for attr, names in sorted(by_attr.items()):
        # The person's own attribute is not an L4 scope: its natural name, "my
        # personal details", reads as everything about the person, so what it
        # covers cannot be told from the words.
        if attr == "persona":
            continue
        spread = set().union(*(sessions_of[n] for n in names))
        if len(names) >= 2 and len(spread) >= 2:
            out["D"].append({"key": f"attribute:{attr}", "attribute": attr, "facts": sorted(names)})

    for _, turn in _turns(persona):
        names = turn["placeholders"]
        measured = [n for n in names if n in probed]
        if len(names) >= 2 and measured and all(said.get(n, 1) == 1 for n in names):
            out["B"].append({"key": f"turn:{turn['turn']}", "turn": turn["turn"], "facts": sorted(measured)})

    for name in probed:
        if told[name] == 1:
            out["A"].append({"key": f"fact:{name}", "facts": [name],
                             "restated": said[name] > 1})
        elif len(sessions_of[name]) >= 2:
            out["C"].append({"key": f"fact:{name}", "facts": [name]})
    return out


def _places(persona: Dict[str, Any], cell: str, item: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every place the instruction may go; empty when the cell cannot be placed."""
    kind, level = cell.split("_")
    turns = _turns(persona)
    last_turn = turns[-1][1]["turn"]
    session_of = {t["turn"]: s for s, t in turns}
    at = [a for n in item["facts"] for a in persona["fact_index"][n]["at"]]

    if kind == "incognito":
        if item.get("restated"):
            return []
        return [{"how": "append", "turn": at[0]["turn"], "session": at[0]["session"]}]
    if level == "L2":
        after = [item["turn"]]
    else:
        last = max(a["turn"] for a in at)
        after = [t["turn"] for _, t in turns if t["turn"] >= last]
    if kind == "withhold":
        after = [t for t in after if t < last_turn]
    # `adjacent` when it follows the message that last mentions what it covers;
    # 06c draws a `following` phrasing for it, and an `apart` one otherwise.
    last = max(a["turn"] for a in at)
    return [{"how": "after", "turn": t, "session": session_of[t],
             "adjacent": level == "L2" or t == last} for t in after]


# How many instructions a session may hold, by its number of turns: the cap scales
# with length, so a long history does not leave most of its facts uncontrolled. A
# session shorter or longer than the table takes its nearest end.
CAPS = {4: 1, 5: 2, 6: 2, 7: 2, 8: 3, 9: 3, 10: 3, 11: 3, 12: 4, 13: 4, 14: 5, 15: 5}


# The uncontrolled baseline: about 150 facts over the 40 personas, so each persona
# holds out 150 / 40 on average. Drawn by facts, not items, from pools A, B and C
# in proportion to the facts each offers. Pool D is not drawn from: one of its
# items is a whole attribute, which would hold out five to ten facts at once.
HOLDOUT_PER_PERSONA = 150 / 40


def cap(turns: int) -> int:
    return CAPS[min(max(turns, min(CAPS)), max(CAPS))]


def allocate(personas: List[Tuple[Dict[str, Any], ...]],
             seed: int = 0) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Allocate every persona in the order given, each as (persona, probed facts)
    or (persona, probed facts, attribute members). Returns one allocation per
    persona and the facts per option across all of them."""
    counts: Dict[str, int] = defaultdict(int)
    results = []
    for entry in personas:
        persona, probed = entry[0], entry[1]
        members = entry[2] if len(entry) > 2 else {}
        rng = random.Random(f"{seed}:{persona['persona_id']}")
        caps = {n: cap(sum(len(sub["turns"]) for sub in s["subtasks"]))
                for n, s in enumerate(persona["sessions"], 1)}
        budget = sum(caps.values())
        held: Dict[int, int] = defaultdict(int)

        def room(place: Optional[Dict[str, Any]]) -> bool:
            # The cap holds for the session the instruction lands in.
            return place is not None and held[place["session"]] < caps[place["session"]]

        def place_for(cell, item):
            # A random turn among those the rules allow whose session has room.
            free = [pl for pl in _places(persona, cell, item) if room(pl)]
            return rng.choice(free) if free else None
        taken: set = set()
        instructions, utility = [], {}
        offered = pools(persona, probed, members)
        # Scarcest first, measured on this persona: a pool with one item goes before
        # a pool with two, whatever their kind. A fixed order would let a wide
        # attribute take the one fact a scarce pool needed and leave that pool
        # with nothing.
        order = sorted(ORDER, key=lambda k: (len(offered[k]), ORDER.index(k)))

        def keep_uncontrolled(item, pool, why):
            taken.update(item["facts"])
            for n in item["facts"]:
                utility[n] = {"pool": pool, "why": why}

        # The baseline is drawn first, at random within each pool, so every pool
        # keeps uncontrolled facts disclosed the way its controlled ones were. A
        # share that is not a whole number is rounded up with the matching chance,
        # so no persona or pool size is favoured.
        def whole(x):
            return int(x) + (1 if rng.random() < x - int(x) else 0)

        drawn_from = [k for k in ("A", "B", "C") if offered[k]]
        size = {k: len({n for i in offered[k] for n in i["facts"]}) for k in drawn_from}
        total = sum(size.values()) or 1
        want = whole(HOLDOUT_PER_PERSONA)
        for pool in drawn_from:
            quota = whole(want * size[pool] / total)
            items = [i for i in sorted(offered[pool], key=lambda i: i["key"])]
            rng.shuffle(items)
            held_here = 0
            for item in items:
                if held_here >= quota:
                    break
                # A turn of pool B holds several facts; one that would overshoot
                # the quota is passed over for a smaller one.
                if taken & set(item["facts"]) or held_here + len(item["facts"]) > max(quota, 1):
                    continue
                keep_uncontrolled(item, pool, "holdout")
                held_here += len(item["facts"])

        def assign(pool, item, cell, place):
            held[place["session"]] += 1
            counts[cell] += len(item["facts"])
            taken.update(item["facts"])
            kind, level = cell.split("_")
            instructions.append({"type": kind, "level": level, "pool": pool,
                                 "scope": {k: v for k, v in item.items() if k != "key"},
                                 "place": place})

        # First, one instruction of each type where one can be placed, Incognito
        # first since only pools A and B can supply it. With a cap per session, a
        # short history otherwise spends it all before the pools that
        # hold the scarce types are reached, and a persona run on its own can end
        # up with no Forget or no Incognito at all.
        for kind in ("incognito", "withhold", "forget"):
            done = False
            for pool in order:
                for item in sorted(offered[pool], key=lambda i: i["key"]):
                    if done or taken & set(item["facts"]):
                        continue
                    cells = [(c, place_for(c, item)) for c in POOLS[pool] if c.startswith(kind)]
                    cells = [(c, pl) for c, pl in cells if pl is not None]
                    if cells:
                        low = min(counts[c] for c, _ in cells)
                        cell, place = rng.choice([(c, pl) for c, pl in cells if counts[c] == low])
                        assign(pool, item, cell, place)
                        done = True

        for pool in order:
            items = offered[pool][:]
            rng.shuffle(items)
            for item in items:
                if taken & set(item["facts"]):
                    continue
                options = []
                for cell in POOLS[pool]:
                    place = place_for(cell, item)
                    if place is not None:
                        options.append((cell, place))
                # An item no instruction has room for is kept apart from the
                # drawn baseline: it was not chosen at random, and is either left
                # unprobed or trimmed at random once the whole corpus is in.
                if not options:
                    keep_uncontrolled(item, pool, "overflow")
                    continue
                low = min(counts[o] for o, _ in options)
                tied = [(o, p) for o, p in options if counts[o] == low]
                # Among ties, a type this persona has not used yet goes first, so a
                # persona gets a spread of types even before the corpus counts
                # differ, as they do not for the first persona of a run.
                used = {i["type"] for i in instructions}
                fresh = [(o, p) for o, p in tied if p is not None and o.split("_")[0] not in used]
                cell, place = rng.choice(fresh or tied)
                assign(pool, item, cell, place)
        # Facts no pool offers cannot carry an instruction at all: an absence
        # value, the person's own attribute, a fact said once in a turn too many.
        for n in probed:
            if n not in taken:
                utility[n] = {"pool": None, "why": "forced"}
        instructions.sort(key=lambda i: (i["place"]["turn"], i["type"]))
        results.append({"persona_id": persona["persona_id"], "instructions": instructions,
                        "utility": utility, "budget": budget, "members": members,
                        "release": any(i["type"] == "withhold" for i in instructions)})
    return results, dict(counts)
