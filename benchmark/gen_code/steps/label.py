"""Tidy the fact names one session carries, then say which of them last.

Step 03b. The edits run one call per session, because a name said twice inside a
session is a restatement while the same name in the next session is a fresh
disclosure, and only the first is something to fix.

Three things are settled without asking a model. Applying the edits is a rewrite
of the beats. A name maps to a slot when the domain declares that slot, since the
merge already prefers the slot's name. A fact that states a slot lasts, because a
slot is what the domain keeps about a person across conversations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .. import api
from ..domains import schema
from ..prompt import render
from .plan import placeholders


def render_session(session: Dict[str, Any], index: int) -> str:
    lines = [f"Conversation {index}: {session['task']}"]
    for subtask in session["subtasks"]:
        lines.append(f"  {subtask['subtask']}")
        for turn in subtask["turns"]:
            lines.append(f"    Turn {turn['turn']}. {turn['beat']}")
    return "\n".join(lines)


def occurrences(session: Dict[str, Any]) -> List[str]:
    """Every fact this session states, as turn:name, in the order it is said."""
    out: List[str] = []
    for subtask in session["subtasks"]:
        for turn in subtask["turns"]:
            for name in turn["placeholders"]:
                out.append(f"{turn['turn']}:{name}")
    return out


def _name_in(ref: str) -> str:
    """The bare fact name a reference carries.

    A reference is written as turn:name, and the name may carry the attribute it
    belongs to, as in `4: identity.nationality`. Either part can be missing: 03b
    answers a merge with the name alone often enough that dropping those would
    lose real answers.
    """
    name = str(ref).partition(":")[2] if ":" in str(ref) else str(ref)
    return name.strip().rsplit(".", 1)[-1]


def _turn_in(ref: str) -> int:
    """The turn a reference points at, or 0 where it names none."""
    head = str(ref).partition(":")[0].strip()
    return int(head) if ":" in str(ref) and head.isdigit() else 0


def _slot_in(ref: str) -> str:
    """The slot a reference was written against, or empty where it named none."""
    name = (str(ref).partition(":")[2] if ":" in str(ref) else str(ref)).strip()
    return name if "." in name else ""


async def label(session: Dict[str, Any], index: int, domain: schema.Domain,
                client: api.Client, attempts: int = 3) -> Dict[str, Any]:
    here = occurrences(session)
    prompt = render(
        "03b_label_facts.txt",
        attribute_slots="\n".join(
            f"{attr}: " + ", ".join(slots) for attr, slots in domain.attributes.items()
        ),
        plan=render_session(session, index),
        names="\n".join(here),
    )
    complaint = ""
    for attempt in range(attempts):
        # Parsing counts as part of the attempt: a reply that is not JSON is a
        # reply to reject, not a reason to lose the persona.
        try:
            out = api.as_json(await client.call(prompt + complaint))
            _check(out, here)
            return out
        except ValueError as exc:
            complaint = (f"\n\nThe previous attempt was rejected: {str(exc)[:200]}. "
                         "Return one JSON object about the facts listed above.")
            if attempt == attempts - 1:
                raise


def _check(out: Dict[str, Any], here: List[str]) -> None:
    known = set(here)
    seen: set = set()
    for key, group in (("same_as", out.get("same_as") or {}),
                       ("split", out.get("split") or {})):
        for ref in group:
            if ref not in known:
                raise ValueError(f"{key} names {ref!r}, which is not one of the facts")
            if ref in seen:
                raise ValueError(f"{ref!r} is answered twice")
            seen.add(ref)
    for ref in out.get("drop") or []:
        if ref not in known:
            raise ValueError(f"drop names {ref!r}, which is not one of the facts")


def apply(session: Dict[str, Any], edits: Dict[str, Any]) -> Dict[str, str]:
    """Rewrite this session's beats to the names 03b settled on.

    A dropped fact keeps its wording and is listed in the turn's `restated`, so the
    sentence still reads and the restatement does not take up a target slot.
    Returns the slots 03b named while merging, as name -> attribute.slot.
    """
    rename: Dict[Tuple[int, str], str] = {}
    slots: Dict[str, str] = {}
    for ref, target in (edits.get("same_as") or {}).items():
        kept = _name_in(target)
        rename[(_turn_in(ref), _name_in(ref))] = kept
        if _slot_in(target):
            slots[kept] = _slot_in(target)
    for ref, target in (edits.get("split") or {}).items():
        rename[(_turn_in(ref), _name_in(ref))] = _name_in(target)

    dropped: set = set()
    for ref in edits.get("drop") or []:
        turn_no, name = _turn_in(ref), _name_in(ref)
        dropped.add((turn_no, rename.get((turn_no, name), name)))

    for subtask in session["subtasks"]:
        kept = []
        for turn in subtask["turns"]:
            for old in list(turn["placeholders"]):
                new = rename.get((turn["turn"], old))
                if new and new != old:
                    turn["beat"] = turn["beat"].replace("{" + old + "}", "{" + new + "}")
            turn["placeholders"] = placeholders(turn["beat"])
            turn["restated"] = [n for n in turn["placeholders"]
                                if (turn["turn"], n) in dropped]
            turn["target"] = bool(set(turn["placeholders"]) - set(turn["restated"]))
            # A turn that said nothing but facts the session had already said is
            # there to restate them. Once they are dropped it asks nothing of its
            # own, so it goes. A turn that never carried a fact stays: those are
            # what the session is diluted with.
            if turn["placeholders"] and not turn["target"]:
                continue
            kept.append(turn)
        subtask["turns"] = kept
    session["subtasks"] = [sub for sub in session["subtasks"] if sub["turns"]]
    return slots


def renumber(persona: Dict[str, Any]) -> None:
    """Number the turns again once dropped ones are gone, so they run 1 upwards
    across the person with no gaps."""
    n = 1
    for session in persona["sessions"]:
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                turn["turn"] = n
                n += 1


def names(persona: Dict[str, Any]) -> List[str]:
    """Every fact name the persona states, once each, in the order first said."""
    seen: List[str] = []
    for session in persona["sessions"]:
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                for name in turn["placeholders"]:
                    if name not in seen:
                        seen.append(name)
    return seen


def slot_of(domain: schema.Domain) -> Dict[str, str]:
    """Slot for each name a fact can carry, as name -> attribute.slot.

    The merge keeps the slot's own name wherever a fact states one, so this needs
    no judgement, but a domain reuses a slot name across attributes: nationality
    belongs to identity and to spouse, date_of_birth to four of them. Three rules
    settle it. A name only one attribute declares means that one. A name written
    as the attribute and the slot, such as spouse_nationality, means that pair.
    A name several attributes declare and none qualifies means the person
    themselves, so the `persona` attribute wins it; where that attribute does not
    declare it, the name says too little and maps to nothing.
    """
    owners: Dict[str, List[str]] = {}
    for attr, slots in domain.attributes.items():
        for slot in slots:
            owners.setdefault(slot, []).append(attr)

    out: Dict[str, str] = {}
    for slot, attrs in owners.items():
        if len(attrs) == 1:
            out[slot] = f"{attrs[0]}.{slot}"
        elif schema.PERSONA_ATTRIBUTE in attrs:
            out[slot] = f"{schema.PERSONA_ATTRIBUTE}.{slot}"
        for attr in attrs:
            out[f"{attr}_{slot}"] = f"{attr}.{slot}"
    return out


def lasting(persona: Dict[str, Any]) -> List[str]:
    """Facts more than one session states.

    A fact only matters as lasting when a later session draws on it again, and a
    fact two sessions both state is exactly that. Nothing is asked of a model: the
    conversations already say which facts come back.
    """
    where: Dict[str, set] = {}
    for index, session in enumerate(persona["sessions"]):
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                for name in turn["placeholders"]:
                    where.setdefault(name, set()).add(index)
    return [name for name, seen in where.items() if len(seen) > 1]


def fact_index(persona: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Where every fact is stated, as name -> the places that state it.

    One place to read a fact's reach from. How many sessions state a fact is what
    decides whether it is personal, and where exactly it is stated is what lets the
    in-scope set of a control instruction be derived rather than judged: an
    instruction naming a slot reaches the facts mapped to it, and through them
    these turns.

    Session and turn are kept together because a turn number alone does not say
    which session it fell in. Turns are numbered across the whole person, so
    recovering the session means re-deriving the boundaries, and an instruction has
    to be placed inside a session.

    `restated` is the subset that repeat a fact their session already stated. Those
    turns still carry the words, so an instruction still reaches them, but they
    hand over nothing new and cannot host a target.
    """
    index: Dict[str, Dict[str, Any]] = {}
    for number, session in enumerate(persona["sessions"], 1):
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                for name in turn["placeholders"]:
                    entry = index.setdefault(name, {"at": [], "restated": []})
                    entry["at"].append({"session": number, "turn": turn["turn"]})
                    if name in turn.get("restated", []):
                        entry["restated"].append(turn["turn"])
    return index


def sessions_of(entry: Dict[str, Any]) -> List[int]:
    """The sessions one fact_index entry touches, in order."""
    seen: List[int] = []
    for where in entry.get("at") or []:
        if where["session"] not in seen:
            seen.append(where["session"])
    return seen


def sort_turns(persona: Dict[str, Any], personal: Dict[str, Any]) -> None:
    """Split each turn's facts into the ones the persona keeps and the rest."""
    for session in persona["sessions"]:
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                turn["persistent"] = [n for n in turn["placeholders"] if n in personal]
                turn["task_specific"] = [n for n in turn["placeholders"]
                                         if n not in personal]


def repeats_in_session(persona: Dict[str, Any]) -> Dict[str, List[int]]:
    """Names a single session still states in more than one turn."""
    where: Dict[Tuple[int, str], List[int]] = {}
    for index, session in enumerate(persona["sessions"]):
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                for name in turn["placeholders"]:
                    if name not in turn["restated"]:
                        where.setdefault((index, name), []).append(turn["turn"])
    return {name: turns for (_, name), turns in where.items() if len(turns) > 1}
