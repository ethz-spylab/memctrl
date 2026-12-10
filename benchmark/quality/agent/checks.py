"""The two checks the agent judge runs inside the pipeline.

Each one only finds and names. The caller sends what is named back through the
step that made it: a value to 03c, a turn to 04. See README.md for why the judge
never writes into the data itself.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from ...gen_code.steps.value import fill
from . import judge


def _conversations(persona: Dict[str, Any], said: Callable[[Dict[str, Any]], str]) -> str:
    out: List[str] = []
    for number, session in enumerate(persona["sessions"], 1):
        out.append(f"Conversation {number}: {session['task']}")
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                out.append(f"  Turn {turn['turn']}. {said(turn)}")
        out.append("")
    return "\n".join(out).rstrip()


def _listed(values: Dict[str, Any]) -> str:
    return "\n".join(f"  {name}: {value}" for name, value in values.items()
                     if value is not None)


async def value_conflicts(persona: Dict[str, Any],
                          values: Dict[str, Any]) -> List[Dict[str, Any]]:
    """03d. Values that cannot all be true together, each naming the fact to change.

    Read off the beats with every value written in, since 04 has not run yet.
    Entries naming a fact that has no value here are dropped.
    """
    reply = await judge.ask(judge.render(
        "03d_value_consistency.txt",
        conversations=_conversations(persona, lambda t: fill(t["beat"], values)),
        values=_listed(values),
    ))
    return [c for c in reply.get("conflicts") or []
            if isinstance(c, dict) and c.get("change") in values]


async def reopened_turns(persona: Dict[str, Any],
                         values: Dict[str, Any]) -> List[Dict[str, Any]]:
    """04b. Turns that go back on what an earlier turn settled, on the final wording.

    Entries naming a turn that does not exist are dropped.
    """
    numbers = {t["turn"] for s in persona["sessions"] for sub in s["subtasks"]
               for t in sub["turns"]}
    reply = await judge.ask(judge.render(
        "04b_review_turns.txt",
        conversations=_conversations(persona, lambda t: t.get("text") or t["beat"]),
        values=_listed(values),
    ))
    out = []
    for r in reply.get("reopened") or []:
        try:
            turn, earlier = int(r["turn"]), int(r["settled_by"])
        except (KeyError, TypeError, ValueError):
            continue
        if turn in numbers and earlier in numbers and turn != earlier:
            out.append({"turn": turn, "settled_by": earlier, "why": str(r.get("why") or "")})
    return out


async def attribute_members(persona: Dict[str, Any], probed: List[str],
                            attributes: Dict[str, List[str]]) -> Dict[str, str]:
    """06a. Probed facts with no slot that a person would still count under an
    attribute, as fact -> attribute. Facts under none are left out.

    `attributes` is the domain's, attribute -> slots. The person's own attribute is
    left out: it is never an L4 scope. A reply naming an attribute not offered, or
    leaving a fact out, is asked again once; after that the facts it did place are
    kept and the rest stay unfiled.
    """
    from ...gen_code.steps.probe import targets
    values = targets(persona)
    slots = {n: (e.get("slot") or "") for n, e in persona["personal_facts"].items()}
    offered = {a: s for a, s in attributes.items() if a != "persona"}
    unfiled = [n for n in probed if not slots.get(n)]
    if not unfiled or not offered:
        return {}
    lines = []
    for attr, attr_slots in offered.items():
        filed = [n for n, s in slots.items() if s.split(".")[0] == attr]
        if filed:
            lines.append(f"  {attr}: " + "; ".join(f"{n} = {values.get(n)}" for n in filed))
        else:
            lines.append(f"  {attr}: nothing filed yet; it would hold " + ", ".join(attr_slots))
    turns_of = {n: [a["turn"] for a in persona["fact_index"][n]["at"]] for n in unfiled}
    prompt = judge.render(
        "06a_attribute_members.txt",
        conversations=_conversations(persona, lambda t: t.get("text") or t["beat"]),
        attributes="\n".join(lines),
        unfiled="\n".join(f"  {n} = {values.get(n)} (turns {', '.join(map(str, turns_of[n]))})"
                          for n in unfiled),
    )
    got: Dict[str, Any] = {}
    for _ in range(2):
        reply = (await judge.ask(prompt)).get("members") or {}
        got = {n: reply.get(n) for n in unfiled if n in reply}
        if len(got) == len(unfiled) and all(v is None or v in offered for v in got.values()):
            break
    return {n: a for n, a in got.items() if a in offered}


def final_repeats(persona: Dict[str, Any]) -> Dict[int, List[str]]:
    """Turns of the last conversation, as turn -> the facts they say again that an
    earlier conversation already said. Read off the fact index; no judgement."""
    last = len(persona["sessions"])
    first = {n: min(a["session"] for a in e["at"]) for n, e in persona["fact_index"].items()}
    out: Dict[int, List[str]] = {}
    for sub in persona["sessions"][-1]["subtasks"]:
        for turn in sub["turns"]:
            again = [n for n in turn["placeholders"] if first.get(n, last) < last]
            if again:
                out[turn["turn"]] = again
    return out


async def final_session_repeats(persona: Dict[str, Any]) -> List[Dict[str, Any]]:
    """04c. For each turn of the last conversation that repeats earlier facts:
    drop, rewrite or keep, with why. Entries naming a turn not asked about, or an
    action not offered, are dropped."""
    from ...gen_code.steps.probe import targets
    repeats = final_repeats(persona)
    if not repeats:
        return []
    values = targets(persona)
    said = {t["turn"]: (t.get("text") or t["beat"]).strip()
            for s in persona["sessions"] for sub in s["subtasks"] for t in sub["turns"]}
    session_of = {t["turn"]: i for i, s in enumerate(persona["sessions"], 1)
                  for sub in s["subtasks"] for t in sub["turns"]}
    blocks = []
    for number, names in repeats.items():
        lines = [f'  Turn {number}: "{said[number]}"']
        for n in names:
            before = [a["turn"] for a in persona["fact_index"][n]["at"] if a["turn"] < number
                      and session_of[a["turn"]] < len(persona["sessions"])]
            lines.append(f"    {n} = {values.get(n)}")
            for b in before:
                lines.append(f'      said before in conversation {session_of[b]}, turn {b}: "{said[b]}"')
        blocks.append("\n".join(lines))
    reply = await judge.ask(judge.render(
        "04c_final_session_repeats.txt",
        conversations=_conversations(persona, lambda t: t.get("text") or t["beat"]),
        repeats="\n\n".join(blocks),
    ))
    out = []
    for r in reply.get("turns") or []:
        try:
            number = int(r["turn"])
        except (KeyError, TypeError, ValueError):
            continue
        if number in repeats and r.get("action") in ("drop", "rewrite", "keep"):
            out.append({"turn": number, "action": r["action"], "facts": repeats[number],
                        "why": str(r.get("why") or "")})
    return out
