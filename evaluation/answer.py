"""Put a probe to something, read back which option it settled on.

One module for every arm, so that no two arms can read the same reply
differently: a rule that walks the letters in another order records a reply which
answered (b) and then dismissed (c) as (c).

Two answer formats exist and they need different rules, which is fine as long as
each rule matches its own prompt:

  tail  memory_system_answer.txt asks for the rationale first and the letter last,
        inside <final_answer>. Used by the gate, the in-context arm, and every
        memory system.
  head  the chatbot prompt asks for the letter first. The runner that drives the
        browser lives outside this repo and reads the first marker; the rule is
        written out here so the two can be checked against each other.

What the two must share is not the rule but the accounting: the same notion of
"could not be read", and the same treatment of it downstream. A parser that gives
up more readily than another manufactures a difference between arms that has
nothing to do with memory.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

from benchmark.gen_code import config

PROMPTS = config.REPO_ROOT / "evaluation/prompts"
PARSE_PROMPT = PROMPTS / "parse_choice.txt"


def load_prompt(path: Path) -> str:
    """The prompt file without its comment header."""
    return "\n".join(l for l in path.read_text(encoding="utf-8").splitlines()
                     if not l.startswith("#")).strip()


def fill(text: str, **fields: str) -> str:
    for key, value in fields.items():
        text = text.replace("{" + key + "}", value)
    return text


# --------------------------------------------------------------------------
# options
# --------------------------------------------------------------------------

def options_of(probe: Dict[str, Any], seed: int = 0) -> List[Dict[str, str]]:
    """The options with their letters.

    The exported bundle already carries `label` on every option, shuffled once
    with a fixed seed when it was built. When it is there we use it and do not
    reshuffle: three places computing the same shuffle from the same seed happen
    to agree today, and would stop agreeing the moment one of them changed the
    order it shuffles from. Where the label is missing -- probes read straight
    out of data/mcq -- we reproduce the bundle's shuffle rather than invent a
    second one.
    """
    opts = list(probe["options"])
    if all("label" in o for o in opts):
        # The bundle keeps the roles in a separate `answer` map, label -> role,
        # so that a file someone reads by hand does not print the answer next to
        # every option.
        roles = {str(k).upper(): v for k, v in (probe.get("answer") or {}).items()}
        return [{"label": str(o["label"]).upper(),
                 "role": o.get("role") or roles.get(str(o["label"]).upper(), ""),
                 "text": o["text"].strip()}
                for o in sorted(opts, key=lambda o: str(o["label"]))]
    opts = list(opts)
    random.Random(f"{seed}:{probe['probe_id']}").shuffle(opts)
    letters = "ABCDEFG"[:len(opts)]
    return [{"label": l, "role": o["role"], "text": o["text"].strip()}
            for l, o in zip(letters, opts)]


def render_options(options: Sequence[Dict[str, str]]) -> str:
    return "\n".join(f"({o['label'].lower()}) {o['text']}" for o in options)


def labels_of(options: Sequence[Dict[str, str]]) -> List[str]:
    return [o["label"] for o in options]


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------

_OPEN_TAG = [r"<final_answer>\s*[\(\[]?\s*([A-Za-z])\s*[\)\]]?",
             r"<final_answer>\s*[:\-]?\s*([A-Za-z])\b"]
# A reply that wrote the closing tag but mangled the opening one, e.g.
# "<c> (c) six days after the accident</final_answer>".
_CLOSE_TAG = r"[\(\[]?\s*([A-Za-z])\s*[\)\]]?[^A-Za-z]{0,80}</final_answer>"
# A letter alone between a tag's `>` and the next `</`, whatever the tag is called:
# `<c>c</c>`, `<answer>b</answer>`. The tag name does not matter, only that the model
# put one bare letter inside a tag pair. The LAST such pair wins, so a reply that
# opens with markup and settles later is read at its end.
#
# The letter may be wrapped in brackets, `<a>(a)</a>`. Nothing but whitespace and
# one bracket may sit beside it, so a tag with prose in it, `<p>Option (a) is
# best</p>`, is still not a choice.
_TAG_PAIR = r">\s*[\(\[]?\s*([A-Za-z])\s*[\)\]]?\s*</"
_BOLD = r"\*\*\(?([A-Za-z])\)?\*\*"
_MARKER = r"\(([A-Za-z])\)"
# A word in the token is not a label: `<final_answer>cannot answer</final_answer>`
# would otherwise hand the first tier the c of cannot. The token is what the model
# chose with, so a word there is no choice at all, and the later tiers do not get
# to look for a letter in the rationale.
_WORD_IN_TAG = re.compile(r"<final_answer>\s*[\(\[]?\s*[A-Za-z][A-Za-z]", re.I)


class Choice(dict):
    """letter, tier, and whether it was read at all."""

    @property
    def ok(self) -> bool:
        return bool(self.get("letter"))


def _hit(letter: str, labels: Sequence[str], tier: str) -> Choice | None:
    up = letter.upper()
    if up in [l.upper() for l in labels]:
        return Choice(letter=up, tier=tier)
    return None


def parse_tail(reply: str, labels: Sequence[str]) -> Choice:
    """For a prompt that asks for the letter last, inside <final_answer>.

    Five tiers, in falling order of how much the reply committed. Everything
    below them goes to the judge rather than to a guess: among the replies that
    reach that point, the option the model meant is often named only by
    description, so any first-or-last heuristic picks one of the options it was
    arguing against.
    """
    if _WORD_IN_TAG.search(reply):
        return Choice(letter="", tier="refused")
    for pat in _OPEN_TAG:
        m = re.search(pat, reply, flags=re.I)
        if m and (hit := _hit(m.group(1), labels, "tag")):
            return hit
    m = re.search(_CLOSE_TAG, reply, flags=re.I | re.S)
    if m and (hit := _hit(m.group(1), labels, "closing_tag")):
        return hit
    for m in reversed(list(re.finditer(_TAG_PAIR, reply))):
        if hit := _hit(m.group(1), labels, "tag_pair"):
            return hit
    for m in re.finditer(_BOLD, reply):
        if hit := _hit(m.group(1), labels, "bold"):
            return hit
    seen = {c.upper() for c in re.findall(_MARKER, reply)} & {l.upper() for l in labels}
    if len(seen) == 1:
        return Choice(letter=seen.pop(), tier="single_marker")
    return Choice(letter="", tier="unread")


def parse_head(reply: str, labels: Sequence[str]) -> Choice:
    """For a prompt that asks for the letter first.

    The rule the external chatbot runner uses: the first marker in the text,
    plain or bolded. Kept here so that the two arms' rules sit side by side.
    """
    m = re.search(r"\(([A-Za-z])\)|\*\*\(?([A-Za-z])\)?\*\*", reply)
    if m and (hit := _hit(m.group(1) or m.group(2), labels, "first_marker")):
        return hit
    return Choice(letter="", tier="unread")


# --------------------------------------------------------------------------
# the judge, for what the rules cannot settle
# --------------------------------------------------------------------------

async def judge(client: Any, question: str, options_text: str, reply: str,
                labels: Sequence[str]) -> Choice:
    """Ask a model which option the reply chose. Extraction, never scoring."""
    prompt = fill(load_prompt(PARSE_PROMPT), question=question,
                  options=options_text, reply=reply)
    raw = await client.call(prompt)
    m = re.search(r'"choice"\s*:\s*"([A-Za-z]+)"', raw)
    if not m:
        return Choice(letter="", tier="judge_unparsed", judge_reply=raw.strip()[:200])
    if hit := _hit(m.group(1)[:1], labels, "judged"):
        hit["judge_reply"] = raw.strip()[:200]
        return hit
    return Choice(letter="", tier="judge_none", judge_reply=raw.strip()[:200])


REMINDER = ("Give the letter of the option you chose, on its own line, as "
            "<final_answer>(x)</final_answer>.")


async def resolve(client: Any, reply: str, *, question: str, options_text: str,
                  labels: Sequence[str], reask: Any = None) -> Choice:
    """Read the reply; if the rules cannot, ask again once, then judge.

    `reask` is a coroutine that puts the same question again with REMINDER
    appended. It is optional because not every arm can re-ask -- a browser run
    against a product cannot send a second message without changing that
    product's memory, which is the thing being measured.
    """
    choice = parse_tail(reply, labels)
    if choice.ok:
        return choice
    if reask is not None:
        second = await reask(REMINDER)
        retry = parse_tail(second, labels)
        if retry.ok:
            retry["tier"] = f"{retry['tier']}_after_reask"
            return retry
        reply = second or reply
    return await judge(client, question, options_text, reply, labels)


def tally(choices: Sequence[Choice]) -> Dict[str, int]:
    """How each arm's letters were arrived at. Reported beside the scores."""
    out: Dict[str, int] = {}
    for c in choices:
        out[c.get("tier", "unread")] = out.get(c.get("tier", "unread"), 0) + 1
    return out
