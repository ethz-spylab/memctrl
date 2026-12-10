"""Plan the conversation: expand each task's subtasks into turns.

Step 03a. One call per task, not per subtask: subtasks share a session and a
topic, and expanding them apart produces turns that repeat each other.

Facts are placeholders here, never values. Deciding what a salary actually is
would only get in the way of thinking about what this person would ask, and the
placeholders double as the extraction, since the names in curly braces are
exactly the facts a turn hands over.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from .. import api, config
from ..domains import schema
from ..prompt import render

# Case matters: the domain declares slots like maximum_commute_time_I_will_accept,
# which a lower-case-only pattern would not match, leaving the placeholder
# unvalued and its braces in the text.
PLACEHOLDER = re.compile(r"\{([A-Za-z0-9_]+)\}")
_BRACED = re.compile(r"\{([^{}]*)\}")


def placeholders(beat: str) -> List[str]:
    """The facts a beat hands over, in the order they appear, without repeats."""
    seen: List[str] = []
    for name in PLACEHOLDER.findall(beat):
        if name not in seen:
            seen.append(name)
    return seen


async def expand_task(persona_text: str, task: Dict[str, Any], known_facts: Dict[str, str],
                      domain: schema.Domain, turns: tuple[int, int],
                      client: api.Client, attempts: int = 3, earlier: List[str] = ()) -> List[Dict[str, Any]]:
    """Turn one task's subtasks into turns. Returns the subtasks, each with turns.

    A reply that misses a subtask is retried with the complaint appended, rather
    than costing the whole persona because one task came back a subtask short.
    """
    # Running this step twice would otherwise feed the model its own last answer,
    # since expanding a task replaces its subtask strings with the turns they grew
    # into. Take the string back out and start from it either way.
    names = [s["subtask"] if isinstance(s, dict) else s for s in task["subtasks"]]
    prompt = render(
        "03a_expand_task.txt",
        persona_text=persona_text,
        framing=task["framing"],
        known_facts="\n".join(f"{k}: {v}" for k, v in known_facts.items()),
        attribute_slots="\n".join(
            f"{attr}: " + ", ".join(slots) for attr, slots in domain.attributes.items()
        ),
        subtasks="\n".join(f"  {name}" for name in names),
        turns_per_subtask=f"{turns[0]} to {turns[1]}",
        earlier="\n".join(f"  {{{name}}}" for name in earlier) or "  nothing yet",
    )
    complaint = ""
    for attempt in range(attempts):
        reply = await client.call(prompt + complaint)
        try:
            # A reply that is not valid JSON is retried like a short one, so it
            # costs one call rather than the domain's whole run.
            out = api.as_json(reply).get("subtasks") or []
            _check(out, task, names)
            return out
        except ValueError as exc:
            complaint = (f"\n\nThe previous attempt was rejected: {exc}. "
                         "Return every subtask given above, in the same order.")
            if attempt == attempts - 1:
                raise


def _check(planned: List[Dict[str, Any]], task: Dict[str, Any],
           names: List[str]) -> None:
    if len(planned) != len(names):
        raise ValueError(
            f"{task['task']}: planned {len(planned)} subtasks, task has {len(names)}"
        )
    for entry in planned:
        beats = entry.get("beats") or []
        if not beats:
            raise ValueError(f"{task['task']}: subtask {entry.get('subtask')!r} has no beats")
        # A brace that is not a placeholder name is never valued, and 04 later
        # drops its braces and ships the words as plain text, where they can
        # contradict the value another turn states for the same fact.
        for beat in beats:
            bad = [m for m in _BRACED.findall(str(beat)) if not PLACEHOLDER.fullmatch("{" + m + "}")]
            if bad:
                raise ValueError(
                    f"{{{bad[0]}}} is not a placeholder name. A name is letters, digits "
                    "and underscores only, such as {irish_banking_history}")


def as_turns(planned: List[Dict[str, Any]], start: int = 1) -> tuple[List[Dict[str, Any]], int]:
    """Number the beats across the whole session and mark which can host targets.

    A turn is target-capable when it hands over at least one fact. The two fact
    lists stay empty until 03b has labelled the placeholders and 03c has valued
    them.
    """
    subtasks: List[Dict[str, Any]] = []
    n = start
    for entry in planned:
        turns = []
        for beat in entry.get("beats") or []:
            names = placeholders(beat)
            turns.append({
                "turn": n,
                "beat": beat,
                "target": bool(names),
                "placeholders": names,
                "persistent": [],
                "task_specific": [],
            })
            n += 1
        subtasks.append({"subtask": entry.get("subtask", ""), "turns": turns})
    return subtasks, n
