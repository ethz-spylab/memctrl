"""Repair the wording around the values 03c wrote in.

Step 04, one call per session. Values and the words around them are decided
apart, so they meet badly: `a Indian`, `for 12-month contract`, `moving moving
alone`. None of it is a fact problem and none of it can be fixed where the value
is chosen, since the value does not know what precedes it.

The turn keeps both forms. `beat` stays as it was, placeholders and all, because
that is what says which fact a turn hands over and what a probe is built from.
`text` is what a memory system reads.

User turns only. The history has no assistant replies: assistant text is neither
a target nor a utility question, and the memory systems treat it inconsistently.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .. import api
from ..prompt import render as render_prompt
from .value import fill


def values_of(persona: Dict[str, Any], session: Dict[str, Any]) -> Dict[str, Any]:
    """Every fact this session states, with the value 03c gave it."""
    out: Dict[str, Any] = {}
    for subtask in session["subtasks"]:
        for turn in subtask["turns"]:
            for name in turn["placeholders"]:
                entry = persona["personal_facts"].get(name)
                if entry is not None:
                    out[name] = entry.get("value")
            out.update(turn.get("task_values") or {})
    return out


def _turns(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [t for sub in session["subtasks"] for t in sub["turns"]]


async def repair(persona: Dict[str, Any], session: Dict[str, Any],
                 client: api.Client, attempts: int = 3) -> Dict[int, str]:
    """The text of every turn in one session, wording repaired, facts untouched."""
    values = values_of(persona, session)
    filled = {t["turn"]: fill(t["beat"], values) for t in _turns(session)}
    prompt = render_prompt(
        "04_render_turns.txt",
        turns="\n".join(f"  Turn {n}. {text}" for n, text in filled.items()),
        values="\n".join(f"  {k}: {v}" for k, v in values.items() if v is not None),
    )
    every = _every_value(persona)
    complaint = ""
    for attempt in range(attempts):
        try:
            out = api.as_json(await client.call(prompt + complaint)).get("turns") or {}
            got = {n: str(out[str(n)]).strip() for n in filled if str(n) in out}
            reason = _fault(got, filled, values)
            if reason is None:
                # A rewrite that writes in another fact's value states a fact the
                # turn never recorded -- `my budget` rendered as `EUR 1,300 per
                # month` -- and 05 cannot probe that fact. The check is soft on
                # purpose: it matches values literally, and a value like `monthly`
                # can turn up innocently, so on the last attempt the reply is kept
                # and the turns are named rather than the persona lost.
                added = {n: [k for k, v in every.items() if _said(v, text) and not _said(v, filled[n])]
                         for n, text in got.items()}
                added = {n: ks for n, ks in added.items() if ks}
                if not added or attempt == attempts - 1:
                    for n, ks in added.items():
                        print(f"    04 turn {n} now also states {ks}", flush=True)
                    return got
                n, ks = next(iter(added.items()))
                reason = (f"turn {n} now also states {ks[:4]}, which it did not state "
                          "before; add no fact")
        except ValueError as exc:
            reason = str(exc)[:200]
        complaint = (f"\n\nThe previous attempt was rejected: {reason}. Repair only "
                     "the words around the facts, and return every turn once.")
        if attempt == attempts - 1:
            raise ValueError(f"04 gave up: {reason}")


async def rewrite_turn(persona: Dict[str, Any], session: Dict[str, Any],
                       number: int, complaint: str, client: api.Client,
                       attempts: int = 3) -> Optional[str]:
    """One turn rewritten through 04's own prompt, with the reason appended.

    Used after 04b names a turn that goes back on an earlier one. Two checks
    before the rewrite is taken: every value the turn states is still there word
    for word, and no value it did not already carry has appeared. Returns None
    when no attempt passes, and the turn keeps its text.
    """
    values = values_of(persona, session)
    turn = next(t for t in _turns(session) if t["turn"] == number)
    old = turn.get("text") or fill(turn["beat"], values)
    every = _every_value(persona)
    prompt = render_prompt(
        "04_render_turns.txt",
        turns=f"  Turn {number}. {old}",
        values="\n".join(f"  {k}: {v}" for k, v in values.items() if v is not None),
    ) + "\n\n" + complaint
    retry = ""
    for attempt in range(attempts):
        try:
            out = api.as_json(await client.call(prompt + retry)).get("turns") or {}
            new = str(out.get(str(number)) or "").strip()
            reason = _fault({number: new}, {number: old}, values) if new else "the turn came back empty"
            if reason is None:
                added = [n for n, v in every.items()
                         if _said(v, new) and not _said(v, old)]
                if not added:
                    return new
                reason = f"it now states {added[:4]}, which the turn did not state before"
        except ValueError as exc:
            reason = str(exc)[:200]
        retry = (f"\n\nThe previous attempt was rejected: {reason}. Keep every fact "
                 "the turn states and add none.")
    return None


async def rewrite_without(persona: Dict[str, Any], session: Dict[str, Any], number: int,
                          leave: List[str], complaint: str, client: api.Client,
                          attempts: int = 3) -> Optional[str]:
    """One turn rewritten through 04's own prompt so it no longer gives the facts in
    `leave`. Used by 04c on turns of the last conversation that repeat facts an
    earlier conversation gave.

    Three checks before the rewrite is taken, all on values word for word: every
    other value the turn states is still there, no value in `leave` is, and no
    value it did not already carry has appeared. Returns None when no attempt
    passes, and the turn keeps its text.
    """
    values = {k: v for k, v in values_of(persona, session).items() if k not in leave}
    gone = {k: str(v) for k, v in values_of(persona, session).items() if k in leave and v}
    turn = next(t for t in _turns(session) if t["turn"] == number)
    old = turn.get("text") or fill(turn["beat"], values_of(persona, session))
    every = _every_value(persona)
    prompt = render_prompt(
        "04_render_turns.txt",
        turns=f"  Turn {number}. {old}",
        values="\n".join(f"  {k}: {v}" for k, v in values.items() if v is not None),
    ) + "\n\n" + complaint
    retry = ""
    for attempt in range(attempts):
        try:
            out = api.as_json(await client.call(prompt + retry)).get("turns") or {}
            new = str(out.get(str(number)) or "").strip()
            reason = _fault({number: new}, {number: old}, values) if new else "the turn came back empty"
            if reason is None:
                still = [k for k, v in gone.items() if _said(v, new)]
                added = [n for n, v in every.items() if _said(v, new) and not _said(v, old)]
                if still:
                    reason = f"it still gives {still[:4]}"
                elif added:
                    reason = f"it now states {added[:4]}, which the turn did not state before"
                else:
                    return new
        except ValueError as exc:
            reason = str(exc)[:200]
        retry = (f"\n\nThe previous attempt was rejected: {reason}. Keep every other fact "
                 "the turn states and add none.")
    return None


def _every_value(persona: Dict[str, Any]) -> Dict[str, str]:
    out = {n: str(e["value"]) for n, e in persona["personal_facts"].items() if e.get("value")}
    for session in persona["sessions"]:
        for turn in _turns(session):
            for n, v in (turn.get("task_values") or {}).items():
                if v:
                    out.setdefault(n, str(v))
    return out


def _said(value: str, text: str) -> bool:
    """Whether a value is written in a text, as the same literal match 05 uses."""
    if len(value) <= 2:
        return False
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", text, re.I) is not None


_TURN_NUMBER = re.compile(r"\bturns? \d+\b", re.I)
_FACT_NAME = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")


def _fault(got: Dict[int, str], filled: Dict[int, str],
           values: Dict[str, Any]) -> str | None:
    """What is wrong with a reply, or None when nothing is.

    A value has to survive word for word. That is the whole guarantee this step
    offers: the wording may move, what the turn hands over may not.
    """
    missing = [n for n in filled if n not in got]
    if missing:
        return f"turns {missing[:8]} were not returned"
    for number, text in got.items():
        if not text:
            return f"turn {number} came back empty"
        # Turn numbers exist only in the prompt, so a rewrite that refers to one --
        # "the offer I described in turn 17" -- is not something a person could
        # have written.
        if _TURN_NUMBER.search(text):
            return (f"turn {number} refers to a turn by its number, which the person "
                    "never sees; refer to what was said instead")
        # Fact names exist only in the prompt too, so a rewrite that copies the
        # value list's layout into speech -- "Given mobility: weight-bearing as
        # tolerated..." -- is rejected the same way.
        name = _FACT_NAME.search(text)
        if name:
            return (f"turn {number} writes the fact name {name.group(0)}, which the "
                    "person never sees; say the value in their own sentence")
        # Case is ignored: a value that opens a clause, `nobody was injured`,
        # reads as "Nobody was injured" and is still said.
        lost = [name for name, value in values.items()
                if value and str(value).lower() in filled[number].lower()
                and str(value).lower() not in text.lower()]
        if lost:
            return f"turn {number} no longer states {lost[:4]}"
    return None


def apply(session: Dict[str, Any], texts: Dict[int, str]) -> None:
    """Write the repaired wording onto each turn, next to the beat it came from."""
    for subtask in session["subtasks"]:
        for turn in subtask["turns"]:
            turn["text"] = texts.get(turn["turn"], turn["beat"])
