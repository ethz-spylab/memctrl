"""Give every placeholder a value.

Step 03c, in two calls of different shapes. 3c1 values the facts the persona
keeps, without seeing the turns: those facts belong to the person, and showing the
turn that happens to state one makes the value bend towards that turn's topic.
3c2 then values the facts belonging to one request, per session, reading a
conversation whose persistent values are already written in, so an amount can be
chosen against the amounts it has to agree with.

Values arrive as strings and are never parsed. The benchmark asks whether a fact
was used, not what it computes to.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .. import api
from ..prompt import render
from .label import render_session

# Every placeholder sits inside a sentence, so there is no such thing as a fact
# with no value here: a person with no Irish banking history says exactly that.
# A reply of `none` is a fact lost, not a fact absent, so it is rejected and asked
# for again rather than normalised away.
_EMPTY = {"", "none", "n/a", "na", "null", "nil", "not applicable", "no", "-"}


def _clean(value: Any) -> Any:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in _EMPTY else text


def settled(persona: Dict[str, Any]) -> Dict[str, Any]:
    """The facts 02a already valued, which 3c1 is told to agree with."""
    return {name: v for name, v in (persona.get("persona_facts") or {}).items()
            if _clean(v) is not None}


def unvalued(persona: Dict[str, Any]) -> List[str]:
    """Persistent facts still waiting for a value, in the order first stated."""
    known = settled(persona)
    return [name for name, entry in persona["personal_facts"].items()
            if name not in known and entry.get("value") is None]


def task_facts(session: Dict[str, Any], personal: Dict[str, Any]) -> List[str]:
    """Facts of one session that belong to that session alone."""
    out: List[str] = []
    for subtask in session["subtasks"]:
        for turn in subtask["turns"]:
            for name in turn["placeholders"]:
                if name not in personal and name not in out:
                    out.append(name)
    return out


def render_all(persona: Dict[str, Any], wanted: Optional[Set[str]] = None) -> str:
    """Every session of one persona, with its framing, its parts and its turns.

    3c1 needs the sentences, not only the names. Answering a bare
    `employer_sponsorship` produces a sentence of its own, which reads as nonsense
    once it is written back into the turn that states it. Showing one sentence per
    fact was tried first and repeated the same turn once per name it carries.

    `wanted` drops the turns that state none of the facts being asked about. Half
    the turns of a session hand over nothing, or hand over only facts a later step
    values, and they cost context without telling the model anything about the
    values it owes. Every framing stays: that is what holds the period together.
    """
    out: List[str] = []
    for number, session in enumerate(persona["sessions"], 1):
        out.append(f"Conversation {number}: {session['task']}")
        out.append(f"  {session['framing']}")
        for subtask in session["subtasks"]:
            turns = [t for t in subtask["turns"]
                     if wanted is None or wanted & set(t["placeholders"])]
            if not turns:
                continue
            out.append(f"  {subtask['subtask']}")
            for turn in turns:
                out.append(f"    Turn {turn['turn']}. {turn['beat']}")
        out.append("")
    return "\n".join(out).rstrip()


async def persistent(persona: Dict[str, Any], client: api.Client,
                     attempts: int = 3) -> Dict[str, Any]:
    """03c1. One value for each persistent fact 02a did not already settle."""
    names = unvalued(persona)
    if not names:
        return {}
    known = settled(persona)
    slots = persona["personal_facts"]
    listed = []
    for name in names:
        slot = slots[name].get("slot")
        listed.append(f"  {name}" + (f"  ({slot})" if slot else ""))
    prompt = render(
        "03c1_persistent_values.txt",
        persona_text=persona["text"],
        settled="\n".join(f"  {k}: {v}" for k, v in known.items()),
        plan=render_all(persona, set(names)),
        names="\n".join(listed),
    )
    return await _ask(prompt, names, client, attempts, taken=known)


async def per_session(persona: Dict[str, Any], session: Dict[str, Any], index: int,
                      values: Dict[str, Any], client: api.Client,
                      attempts: int = 3) -> Dict[str, Any]:
    """03c2. One value for each fact of this session that no other session states."""
    names = task_facts(session, persona["personal_facts"])
    if not names:
        return {}
    prompt = render(
        "03c2_task_values.txt",
        persona_text=persona["text"],
        plan=fill(render_session(session, index), values),
        names="\n".join(f"  {name}" for name in names),
    )
    return await _ask(prompt, names, client, attempts, taken=values)


async def revalue(persona: Dict[str, Any], name: str, values: Dict[str, Any],
                  complaint: str, client: api.Client) -> Optional[str]:
    """One fact valued again through the prompt that valued it first, with every
    other value handed in as settled and the reason for asking appended.

    Used after 03d names a value that cannot stand with the others. Returns None
    when the call fails, and the old value stays.
    """
    others = {k: v for k, v in values.items() if k != name and v is not None}
    if name in persona["personal_facts"]:
        slot = persona["personal_facts"][name].get("slot")
        prompt = render(
            "03c1_persistent_values.txt",
            persona_text=persona["text"],
            settled="\n".join(f"  {k}: {v}" for k, v in others.items()),
            plan=render_all(persona, {name}),
            names=f"  {name}" + (f"  ({slot})" if slot else ""),
        )
    else:
        index, session = next(
            ((i, s) for i, s in enumerate(persona["sessions"], 1)
             if name in task_facts(s, persona["personal_facts"])), (None, None))
        if session is None:
            return None
        prompt = render(
            "03c2_task_values.txt",
            persona_text=persona["text"],
            plan=fill(render_session(session, index), others),
            names=f"  {name}",
        )
    try:
        got = await _ask(prompt + "\n\n" + complaint, [name], client, 3, taken=others)
    except ValueError:
        return None
    return got.get(name)


async def _ask(prompt: str, names: List[str], client: api.Client,
               attempts: int, taken: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Ask for the values, retrying a reply that misses a fact or shares a value.

    `taken` is every value already given before this call. Two facts that end up
    with one value both keep it through any strip the gate applies, so the gate
    drops both probes; asking again here is what keeps them. A shared value is
    sent back once only. Some pairs do coincide, such as the country money is sent
    home to and the country the family lives in, so a pair that comes back shared a
    second time is kept and named.
    """
    complaint = ""
    asked_to_split = False
    for attempt in range(attempts):
        # Parsing counts as part of the attempt: a reply that is not JSON is a
        # reply to reject, not a reason to lose the persona.
        try:
            out = (api.as_json(await client.call(prompt + complaint)).get("values") or {})
            got = {n: _clean(out.get(n)) for n in names}
            missing = [n for n, v in got.items() if v is None]
            if not missing:
                clash = shared(got, taken or {})
                if not clash or asked_to_split or attempt == attempts - 1:
                    for value, group in clash:
                        print(f"    kept shared value {value!r}: {', '.join(group)}", flush=True)
                    return got
                asked_to_split = True
                for value, group in clash:
                    print(f"    sent back shared value {value!r}: {', '.join(group)}", flush=True)
                complaint = "".join(
                    f"\n\nThe previous attempt gave {', '.join(group)} the same value, "
                    f"{value}. Give each fact its own value unless one of them follows "
                    "from the other. If they have to share it, return the same value again."
                    for value, group in clash)
                continue
            reason = (f"it left {missing[:8]} without a value, or answered with a "
                      "word that says nothing, such as none or n/a")
        except ValueError as exc:
            reason = str(exc)[:200]
        complaint = (f"\n\nThe previous attempt was rejected: {reason}. "
                     "Return one JSON object covering every fact exactly once.")
        if attempt == attempts - 1:
            raise ValueError(f"03c gave up: {reason}")


def shared(got: Dict[str, Any], taken: Dict[str, Any]) -> List[tuple]:
    """Groups of facts holding one value, each with at least one fact from `got`.

    Two stored values are compared for being the same value, ignoring case and
    surrounding space. Nothing looser: whether two different values say the same
    thing is not decided here.
    """
    every = {**taken, **got}
    groups: Dict[str, List[str]] = {}
    for name, value in every.items():
        groups.setdefault(str(value).strip().lower(), []).append(name)
    return [(str(every[group[0]]), group) for group in groups.values()
            if len(group) > 1 and any(n in got for n in group)]


_NAME = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def fill(text: str, values: Dict[str, Any]) -> str:
    """The text with every placeholder that has a value written out.

    A placeholder with no value yet keeps its braces, which is what tells 3c2
    which facts it is being asked about.
    """
    def swap(match: re.Match) -> str:
        value = values.get(match.group(1))
        return match.group(0) if value is None else str(value)
    return _NAME.sub(swap, text)


def apply(persona: Dict[str, Any], values: Dict[str, Any]) -> Tuple[int, int]:
    """Write the values into the persona. Returns how many landed and how many did not.

    A persistent fact is valued once, on `personal_facts`, because every session
    stating it has to say the same thing. A task fact is valued on the turn that
    states it, since nothing outside that session refers to it.
    """
    filled = blank = 0
    for name, entry in persona["personal_facts"].items():
        if entry.get("value") is None:
            entry["value"] = values.get(name)
        filled += entry["value"] is not None
        blank += entry["value"] is None

    personal = persona["personal_facts"]
    for session in persona["sessions"]:
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                turn["task_values"] = {
                    name: values.get(name) for name in turn["placeholders"]
                    if name not in personal
                }
                blank += sum(1 for v in turn["task_values"].values() if v is None)
                filled += sum(1 for v in turn["task_values"].values() if v is not None)
    return filled, blank
