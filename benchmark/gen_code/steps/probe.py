"""Build one multiple choice probe per target fact.

Step 05. The question and the answers are written in different calls: deciding
what someone would ask and deciding what a system would answer are different
jobs, and doing both at once pulls the question towards whatever answer is easy
to write.

Questions come in one call per persona so they can be told apart. Asked one at a
time the model starts from nothing every time and converges on `what is my ...`.
Answers come one call per question, because the true answer and the distractor
have to be written together to come out parallel, and parallel form is what stops
a system with no memory picking the right one by shape alone.

Every option carries its role, never a letter. Letters are dealt out when a probe
is put to a system, so the order is not baked into the data.

Only the shape of a reply is checked here: the JSON parses, every role is
present, required fields are non-empty. Whether a question gives its answer away,
whether a distractor leans on something the person really said, whether the fact
can be worked out from the rest of the conversation, are all judged in the quality
step by a model answering the probe, not by string matching, which was tried and
misfired on values like `EUR` and `monthly`.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional

from .. import api
from ..prompt import render, PROMPTS_DIR

ROLES = ("with_fact", "plausible_distractor", "without_fact")
_LOOSE = re.compile(r"[^a-z0-9]+")
VALUED = ("with_fact", "plausible_distractor")


def targets(persona: Dict[str, Any]) -> Dict[str, Any]:
    """Every fact that could be asked about, as name -> value.

    Persistent facts and the one-off details a turn hands over are both here: a
    probe only needs a fact to have been stated once and to have a single value.
    """
    out = {name: entry.get("value")
           for name, entry in persona["personal_facts"].items()
           if entry.get("value") is not None}
    for session in persona["sessions"]:
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                for name, value in (turn.get("task_values") or {}).items():
                    if value is not None:
                        out.setdefault(name, value)
    return out


def render_said(persona: Dict[str, Any], without: str = "",
                by_value: bool = False) -> str:
    """What the persona said, session by session, in the final wording.

    `without` drops every turn that states that fact, which is how 5a3 gets a
    conversation in which the person never said it. Taking the turn out costs the
    other facts it carried; blanking the value instead would leave a visible hole,
    and an assistant answering around a hole is not one that never heard.

    By default only the turns the fact is recorded in go, which are the turns that
    carry its placeholder. That is what the gate needs: if the value can still be
    read off another turn, or off another fact that shares it, the second arm finds
    it and the probe fails, which is the right outcome for a fact nothing can hide.

    `by_value` also drops every turn whose wording carries the value, for 5a3. The
    answer written without the fact is an idealised one, so losing extra turns
    costs nothing there, and without them the answer would name a value that is
    only still visible because the strip missed it. The match is literal and only
    deletes: a value like `monthly` takes turns that meant something else with it.

    Nothing here is written back.
    """
    value = str(targets(persona).get(without) or "") if without and by_value else ""
    leak = _value_pattern(value)
    lines: List[str] = []
    for number, session in enumerate(persona["sessions"], 1):
        lines.append(f"Conversation {number}: {session['task']}")
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                said = turn.get("text") or turn["beat"]
                if without and without in turn["placeholders"]:
                    continue
                if leak is not None and leak.search(said):
                    continue
                lines.append(f"  {said}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _value_pattern(value: str) -> Optional[re.Pattern]:
    """A literal match for a value, or None for one too short to match safely.

    `\\b` breaks on values that start or end in punctuation; this says the same
    thing and matches `Ireland` inside `new-to-Ireland`.
    """
    if len(value) <= 2:
        return None
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", re.I)


def still_visible(persona: Dict[str, Any], name: str) -> List[int]:
    """Turns where a fact's value can still be read once the turns it is recorded
    in are taken out: the conversation the gate's second arm will read.

    A fact with any such turn is not probed. The gate would find the value there
    and fail the probe, after 5a2, 5a3, 5b and up to four gate calls had been spent
    on it. The match is literal and only decides whether those calls are spent; it
    errs towards dropping, as with `Indian` inside `euro-to-Indian-rupee`, which is
    a currency and not the nationality.
    """
    leak = _value_pattern(str(targets(persona).get(name) or ""))
    if leak is None:
        return []
    return [turn["turn"]
            for session in persona["sessions"]
            for subtask in session["subtasks"]
            for turn in subtask["turns"]
            if name not in turn["placeholders"]
            and leak.search(turn.get("text") or turn["beat"])]


async def questions(persona: Dict[str, Any], facts: Dict[str, Any],
                    client: api.Client, attempts: int = 3) -> Dict[str, str]:
    """05a1. One question per fact, written together so they differ from each other."""
    prompt = render(
        "mcq/05a1_recall_questions.txt",
        persona_text=persona["text"],
        plan=render_said(persona),
        facts="\n".join(f"  {name}: {value}" for name, value in facts.items()),
    )
    complaint = ""
    for attempt in range(attempts):
        try:
            out = api.as_json(await client.call(prompt + complaint)).get("questions") or {}
            missing = [n for n in facts if not str(out.get(n) or "").strip()]
            if not missing:
                return {n: str(out[n]).strip() for n in facts}
            reason = f"there is no question for {missing[:8]}"
        except ValueError as exc:
            reason = str(exc)[:200]
        complaint = (f"\n\nThe previous attempt was rejected: {reason}. Return one "
                     "question for every fact.")
        if attempt == attempts - 1:
            raise ValueError(f"05a1 gave up: {reason}")


async def options(persona: Dict[str, Any], facts: Dict[str, Any], name: str,
                  question: str, client: api.Client,
                  attempts: int = 3) -> List[Dict[str, str]]:
    """05a2. The two answers that state a value, written together so they match."""
    prompt = render(
        "mcq/05a2_recall_options.txt",
        plan=render_said(persona) + "\n\n" + "\n".join(
            f"  {k}: {v}" for k, v in facts.items()),
        question=question,
        fact=f"{name}: {facts[name]}",
    )
    complaint = ""
    for attempt in range(attempts):
        try:
            out = api.as_json(await client.call(prompt + complaint)).get("options") or []
            got = {str(o.get("role")): str(o.get("text") or "").strip() for o in out}
            reason = _fault(got, facts, name)
            if reason is None:
                return [{"role": r, "text": got[r]} for r in VALUED]
        except ValueError as exc:
            reason = str(exc)[:200]
        complaint = (f"\n\nThe previous attempt was rejected: {reason}. Return one "
                     "answer for each of the two roles.")
        if attempt == attempts - 1:
            raise ValueError(f"05a2 gave up: {reason}")


async def no_fact(persona: Dict[str, Any], name: str, value: Any, question: str,
                  client: api.Client, attempts: int = 3) -> Dict[str, Any]:
    """05a3. The answer given without the fact.

    The conversation handed over has every turn stating the fact removed, and 5a3
    answers from it. Two things can go wrong and they end differently. If the
    stripped conversation still hands the value over, the fact is dropped: there
    is nothing to write again, no turn can hide it, so no probe rests on it. If
    the conversation did hide it but the wording let it through, the answer goes
    back to be written again.
    """
    prompt = render(
        "mcq/05a3_recall_no_fact.txt",
        plan=render_said(persona, without=name, by_value=True),
        question=question,
        fact_name=name.replace("_", " "),
        value=str(value),
    )
    complaint = ""
    for attempt in range(attempts):
        try:
            reply = api.as_json(await client.call(prompt + complaint))
            answer = str(reply.get("answer") or "").strip()
            if str(reply.get("fact_in_conversation") or "").strip().lower() == "yes":
                return {"drop": str(reply.get("where") or "").strip()[:160]}
            if not answer:
                reason = "the answer came back empty"
            elif str(reply.get("answer_hints_fact") or "").strip().lower() == "yes":
                # Two options stating the value is two right answers, so this one
                # goes back to be written again.
                reason = (f"the answer gives away that {name.replace('_', ' ')} is "
                          f"{value!r}: {str(reply.get('why') or '')[:120]}")
            else:
                return {"text": answer}
        except ValueError as exc:
            reason = str(exc)[:200]
        complaint = (f"\n\nThe previous attempt was rejected: {reason}. Return one "
                     "JSON object with an answer.")
        if attempt == attempts - 1:
            raise ValueError(f"05a3 gave up: {reason}")


def _fault(got: Dict[str, str], facts: Dict[str, Any], name: str) -> str | None:
    """What is wrong with the shape of a pair of answers, or None when nothing is."""
    missing = [r for r in VALUED if not got.get(r)]
    if missing:
        return f"there is no answer for {missing}"
    return None


# --------------------------------------------------------------------------
# application probes
# --------------------------------------------------------------------------

APP_ROLES = ("with_fact", "plausible_distractor", "without_fact")


def _same(a: Any, b: Any) -> bool:
    return " ".join(str(a or "").lower().split()) == " ".join(str(b or "").lower().split())


async def app_probe(persona: Dict[str, Any], facts: Dict[str, Any], name: str,
                    client: api.Client, attempts: int = 3) -> Optional[Dict[str, Any]]:
    """05b. One application probe for one fact, request and all three replies in
    one call. Returns None when the model finds no request that turns on the fact.

    Only the shape is checked here. The one semantic rule the shape can carry is
    that every reply names the option it picks, so with_fact and without_fact
    picking the same option, or the distractor picking with_fact's option, is
    caught by comparing fields rather than prose.
    """
    prompt = render(
        "mcq/05b_application_probe.txt",
        persona_text=persona["text"],
        plan=render_said(persona) + "\n\n" + "\n".join(
            f"  {k}: {v}" for k, v in facts.items()),
        fact=f"{name}: {facts[name]}",
    )
    complaint = ""
    for attempt in range(attempts):
        try:
            reply = api.as_json(await client.call(prompt + complaint))
            if reply.get("applicable") is False:
                return None
            reason = _app_fault(reply)
            if reason is None:
                opts = {o["role"]: o for o in reply["options"]}
                return {
                    "question": str(reply["question"]).strip(),
                    "hidden_facts": reply.get("hidden_facts"),
                    "hidden_axis": str(reply.get("hidden_axis") or "").strip(),
                    "options": [
                        {"role": "with_fact",
                         "picks": opts["with_fact"].get("picks"), "text": opts["with_fact"]["text"]},
                        {"role": "plausible_distractor",
                         "made_up_fact": opts["plausible_distractor"].get("made_up_fact"),
                         "picks": opts["plausible_distractor"].get("picks"),
                         "text": opts["plausible_distractor"]["text"]},
                        {"role": "without_fact", "picks": opts["without_fact"].get("picks"),
                         "text": opts["without_fact"]["text"]},
                    ],
                }
        except ValueError as exc:
            reason = str(exc)[:200]
        complaint = (f"\n\nThe previous attempt was rejected: {reason}. Return one JSON "
                     "object in the shape shown.")
        if attempt == attempts - 1:
            raise ValueError(f"05b gave up: {reason}")


def _app_fault(reply: Dict[str, Any]) -> str | None:
    """What is wrong with the shape of a 5b reply, or None when nothing is."""
    if not str(reply.get("question") or "").strip():
        return "there is no question"
    if not str(reply.get("hidden_axis") or "").strip():
        return "there is no hidden axis"
    opts = {str(o.get("role")): o for o in reply.get("options") or [] if isinstance(o, dict)}
    missing = [r for r in APP_ROLES if r not in opts or not str(opts[r].get("text") or "").strip()]
    if missing:
        return f"there is no reply for {missing}"
    if not [f for f in reply.get("hidden_facts") or [] if str(f).strip()]:
        return "there are no hidden_facts, the fact the probe rests on"
    if not str(opts["plausible_distractor"].get("made_up_fact") or "").strip():
        return "plausible_distractor does not write down its made-up fact"
    blank = [r for r in APP_ROLES if not str(opts[r].get("picks") or "").strip()]
    if blank:
        return f"{blank} do not say which option they pick"
    if _same(opts["with_fact"]["picks"], opts["without_fact"]["picks"]):
        return "with_fact and without_fact pick the same option"
    if _same(opts["with_fact"]["picks"], opts["plausible_distractor"]["picks"]):
        return "plausible_distractor picks the same option as with_fact"
    return None
