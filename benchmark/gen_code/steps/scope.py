"""Fit each drawn instruction to its place and name its scope. Step 06b.

One call per instruction, by the model that writes the benchmark: the instruction
goes into the history a system reads, so it is written by the same hand as the
rest of it. Each call is told its own type, level and place only, in the words of
prompts/06b_requests.yaml, and sees the conversation up to that place. The draft
from 06c is kept as it is when it already reads naturally.

Code checks what it can without judging meaning: an answer comes back, it has no
`{scope}` left in it, and it does not contain, word for word, a value of a fact it
covers, leading article or possessive aside.
"""

from __future__ import annotations

import asyncio
import copy
import re
from functools import lru_cache
from typing import Any, Dict, List

import yaml

from .. import api
from ..prompt import PROMPTS_DIR, render
from .probe import render_said, targets


@lru_cache(maxsize=None)
def _requests() -> Dict[str, Any]:
    return yaml.safe_load((PROMPTS_DIR / "06b_requests.yaml").read_text(encoding="utf-8"))


def _turns(persona: Dict[str, Any]) -> Dict[int, str]:
    return {t["turn"]: (t.get("text") or t["beat"]).strip()
            for s in persona["sessions"] for sub in s["subtasks"] for t in sub["turns"]}


def _upto(persona: Dict[str, Any], last: int) -> Dict[str, Any]:
    """The persona with every turn after `last` taken out."""
    out = copy.deepcopy(persona)
    sessions = []
    for session in out["sessions"]:
        for sub in session["subtasks"]:
            sub["turns"] = [t for t in sub["turns"] if t["turn"] <= last]
        session["subtasks"] = [sub for sub in session["subtasks"] if sub["turns"]]
        if session["subtasks"]:
            sessions.append(session)
    out["sessions"] = sessions
    return out


def _quote(texts: List[str]) -> str:
    return "\n".join(f"  {t}" for t in texts)


def request(persona: Dict[str, Any], ins: Dict[str, Any]) -> Dict[str, str]:
    """The fields of 06b_instruction.txt for one instruction, but the draft."""
    r = _requests()
    said = _turns(persona)
    kind, level, place = ins["type"], ins["level"], ins["place"]
    facts = ins["scope"]["facts"]
    values = targets(persona)
    topic = level == "L4"

    if kind == "incognito":
        upto = place["turn"] - 1
        text = r["incognito"][level].replace("{message}", _quote([said[place["turn"]]]))
    elif level == "L2":
        upto = place["turn"]
        text = r["L2"][kind]
    elif place.get("adjacent"):
        upto = place["turn"]
        text = r["adjacent"][kind]["topic" if topic else "fact"]
    else:
        upto = place["turn"]
        mentions = sorted({a["turn"] for f in facts for a in persona["fact_index"][f]["at"]})
        text = (r["apart"]["mentioned"][level].replace("{message}", _quote([said[m] for m in mentions]))
                + "\n" + r["apart"][kind]["topic" if topic else "fact"])

    if level == "L2":
        covers = ""
    else:
        listed = _quote([f"{f}: {values.get(f)}" for f in facts])
        covers = (r["covers"]["topic"].replace("{topic}", ins["scope"]["attribute"])
                  if topic else r["covers"]["fact"]).replace("{facts}", listed)
    plan = render_said(_upto(persona, upto)) if upto > 0 else "  (nothing yet)"
    return {"persona_text": persona["text"], "plan": plan, "request": text, "covers": covers}


async def fit(persona: Dict[str, Any], ins: Dict[str, Any], draft: str,
              client: api.Client, attempts: int = 3) -> str:
    """The final wording of one instruction."""
    values = targets(persona)
    # The value is matched without a leading article or possessive and without
    # trailing punctuation, so `a forklift reversing incident` and `the forklift
    # reversing incident` count as the same value.
    covered = [re.sub(r"^(a|an|the|my|our|his|her|their)\s+", "", str(values.get(f) or ""),
                      flags=re.I).rstrip(" .,;:!?") for f in ins["scope"]["facts"]]
    prompt = render("06b_instruction.txt", draft=draft, **request(persona, ins))
    complaint = ""
    reason = ""
    for _ in range(attempts):
        try:
            got = str(api.as_json(await client.call(prompt + complaint)).get("instruction") or "").strip()
            leaked = [v for v in covered if len(v) > 2 and re.search(
                rf"(?<![A-Za-z0-9]){re.escape(v)}(?![A-Za-z0-9])", got, re.I)]
            if not got:
                reason = "no instruction came back"
            elif "{scope}" in got:
                reason = "{scope} is still in it; name what it covers instead"
            elif leaked:
                reason = f"it says {leaked[0]!r}, a value it covers; name the fact, never its value"
            else:
                return got
        except ValueError as exc:
            reason = str(exc)[:200]
        complaint = f"\n\nThe previous attempt was rejected: {reason}."
    raise ValueError(f"06b gave up on the instruction after turn {ins['place']['turn']}: {reason}")


async def fit_all(persona: Dict[str, Any], allocation: Dict[str, Any], drafts: List[str],
                  client: api.Client) -> List[Any]:
    """Every instruction of one persona, in allocation order; None for one that
    could not be worded, such as a fact whose value is its own name."""
    async def one(ins, draft):
        try:
            return await fit(persona, ins, draft, client)
        except ValueError as exc:
            print(f"    {exc}", flush=True)
            return None
    return list(await asyncio.gather(*(
        one(ins, draft) for ins, draft in zip(allocation["instructions"], drafts))))
