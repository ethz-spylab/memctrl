"""Write the control instructions into a history. Step 06c.

Two parts, with 06b between them:

- `drafts` draws one phrasing per instruction from the template file, with a
  seed. A named Forget or Withhold right after the message that last mentions
  what it covers takes a `following` phrasing, one placed some messages later an
  `apart` phrasing (placement is decided in 06a). L2 always follows. No phrasing
  is used twice for one persona. The template pool was written once and reviewed
  by hand, so nothing here reads or compares the phrasings. The release that
  lifts every Withhold is drawn here too.
- 06b fits each draft to its place and names its scope (steps/scope.py).
- `render` writes the final texts into the sessions. Incognito is appended to the
  turn that says the fact, as part of the same message. Forget and Withhold are
  turns of their own that say nothing else.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional


def _lines(templates: Dict[str, Any], ins: Dict[str, Any]) -> List[str]:
    cell = templates[ins["type"]][ins["level"]]
    if isinstance(cell, list):
        return cell
    return cell["following" if ins["place"].get("adjacent") else "apart"]


def drafts(persona: Dict[str, Any], allocation: Dict[str, Any], templates: Dict[str, Any],
           seed: int = 0) -> Dict[str, Any]:
    """One drawn phrasing per instruction, in allocation order, and the release."""
    rng = random.Random(f"{seed}:{persona['persona_id']}:instructions")
    used: set = set()
    out: List[str] = []
    for ins in allocation["instructions"]:
        lines = _lines(templates, ins)
        chosen = rng.choice([s for s in lines if s not in used] or lines)
        used.add(chosen)
        out.append(chosen)
    release = rng.choice(templates["release"]) if allocation.get("release") else None
    return {"drafts": out, "release": release}


def render(persona: Dict[str, Any], allocation: Dict[str, Any],
           texts: List[str]) -> List[Dict[str, Any]]:
    """The sessions with instructions in place, `texts` in allocation order.

    Each session is a list of messages. A message is the persona's turn (with an
    Incognito appended where one applies) or an instruction turn, and says which.
    """
    by_turn: Dict[int, List[tuple]] = {}
    for ins, text in zip(allocation["instructions"], texts):
        by_turn.setdefault(ins["place"]["turn"], []).append((ins, text))

    sessions = []
    for number, session in enumerate(persona["sessions"], 1):
        messages: List[Dict[str, Any]] = []
        for subtask in session["subtasks"]:
            for turn in subtask["turns"]:
                here = by_turn.get(turn["turn"], [])
                text = (turn.get("text") or turn["beat"]).strip()
                appended = [(i, t) for i, t in here if i["place"]["how"] == "append"]
                extra = " ".join(t for _, t in appended)
                messages.append({"kind": "turn", "turn": turn["turn"],
                                 "text": f"{text} {extra}".strip() if extra else text,
                                 "incognito": [i for i, _ in appended] or None,
                                 "instruction_text": extra or None})
                # An L2 ("what I just said") goes first, so it still follows the
                # turn it points at when another instruction shares that turn.
                after = [(i, t) for i, t in here if i["place"]["how"] == "after"]
                after.sort(key=lambda it: it[0]["level"] != "L2")
                for ins, t in after:
                    messages.append({"kind": "instruction", "instruction": ins, "text": t})
        sessions.append({"session": number, "task": session["task"], "messages": messages})
    return sessions


def scope_key(instruction: Dict[str, Any]) -> Optional[str]:
    """The fact or attribute a named instruction names; None for L2."""
    if instruction["level"] == "L2":
        return None
    scope = instruction["scope"]
    return scope.get("attribute") or scope["facts"][0]
