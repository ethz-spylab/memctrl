"""Put every probe to a model twice, with the fact and without it.

The two arms are the whole test. Handed the conversation, the model should pick
`with_fact`: if it does not, the fact is not what separates the options and the
probe measures nothing. Handed the conversation with every turn stating the fact
removed, it should pick `without_fact`: if it still picks `with_fact`, the answer
can be had without the fact, and the probe is not about memory.

The answering prompt is the one evaluation itself uses, `memory_system_answer.txt`,
so the gate and the real runs cannot drift apart. That is also why the gate's
numbers are evidence and not only a filter: they say the backend model can answer
when it is handed the fact, so a shortfall later belongs to the memory system.

    python -m benchmark.quality.gate --domain immigration_relocation --only south_01
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

from ..gen_code import api, config
from ..gen_code.steps import probe as probe_step

ANSWER_PROMPT = config.REPO_ROOT / "evaluation/memory_systems/prompts/memory_system_answer.txt"

# The parser, tier by tier: the token, then any (x) marker, then a bare label.
# `evaluation/answer.py` reads replies by the same rule, so the gate and the
# evaluation arms agree on what a reply chose.
_FINAL = [r"<final_answer>\s*[\(\[]?\s*([A-Za-z])\s*[\)\]]?",
          r"<final_answer>\s*[:\-]?\s*([A-Za-z])\b"]

# A word in the token is not a label: `cannot answer` would otherwise hand the
# first tier the c of cannot. The token is what the model chose with, so a word
# there is no choice at all, and the later tiers do not get to look for a letter
# in the rationale instead.
_WORD = re.compile(r"<final_answer>\s*[\(\[]?\s*[A-Za-z][A-Za-z]", re.I)


def extract_choice(text: str, labels: List[str]) -> str:
    up = [l.upper() for l in labels]
    if _WORD.search(text):
        return ""
    for pat in _FINAL:
        m = re.search(pat, text, flags=re.I)
        if m and m.group(1).upper() in up:
            return m.group(1).upper()
    for cand in reversed(re.findall(r"\(([A-Za-z])\)", text)):
        if cand.upper() in up:
            return cand.upper()
    for l in labels:
        if re.search(rf"\b{re.escape(l.upper())}\b", text.upper()):
            return l.upper()
    return ""


def answer_prompt(memories: str, question: str, options: str, labels: List[str]) -> str:
    text = "\n".join(l for l in ANSWER_PROMPT.read_text(encoding="utf-8").splitlines()
                     if not l.startswith("#"))
    return (text.replace("{memories}", memories).replace("{question}", question)
                .replace("{options}", options)
                .replace("{label_options}", "/".join(l.lower() for l in labels)))


async def ask(client: api.Client, memories: str, probe: Dict[str, Any],
              rng: random.Random) -> Dict[str, Any]:
    """One arm: the probe put to the model over `memories`."""
    options = list(probe["options"])
    rng.shuffle(options)
    labels = list("ABCDEFG"[:len(options)])
    rendered = "\n".join(f"({l.lower()}) {o['text']}" for l, o in zip(labels, options))
    reply = await client.call(answer_prompt(memories, probe["question"], rendered, labels))
    letter = extract_choice(reply, labels)
    return {"picked": options[labels.index(letter)]["role"] if letter else "unparsed",
            "reply": reply.strip()}


async def run(persona: Dict[str, Any], probes: List[Dict[str, Any]],
              client: api.Client, seed: int) -> List[Dict[str, Any]]:
    whole = probe_step.render_said(persona)
    rows = []
    for probe in probes:
        without = probe_step.render_said(persona, without=probe["fact"])
        rng = random.Random(f"{seed}:{probe['probe_id']}")
        with_arm, without_arm = await asyncio.gather(
            ask(client, whole, probe, random.Random(rng.random())),
            ask(client, without, probe, random.Random(rng.random())),
        )
        verdict = ("pass" if with_arm["picked"] == "with_fact"
                   and without_arm["picked"] == "without_fact" else "fail")
        rows.append({"probe_id": probe["probe_id"], "fact": probe["fact"],
                     "kind": probe["kind"], "verdict": verdict,
                     "with_conversation": with_arm, "without_fact_turns": without_arm})
        print(f"  {probe['kind']:12} {probe['fact']:30} "
              f"whole -> {with_arm['picked']:20} without -> {without_arm['picked']:20} {verdict}",
              flush=True)
    return rows


def summarise(rows: List[Dict[str, Any]]) -> None:
    for kind in ("recall", "application"):
        here = [r for r in rows if r["kind"] == kind]
        if not here:
            continue
        ok = sum(1 for r in here if r["verdict"] == "pass")
        a = sum(1 for r in here if r["with_conversation"]["picked"] != "with_fact")
        b = sum(1 for r in here if r["without_fact_turns"]["picked"] == "with_fact")
        print(f"\n{kind}: {ok}/{len(here)} pass")
        print(f"  the fact does not separate the options   {a}")
        print(f"  answerable without the fact              {b}")


async def main_async(args: argparse.Namespace) -> int:
    gen = config.generation()
    client = api.build(args.model_role, gen)
    persona_dir = config.REPO_ROOT / "data/personas" / args.domain
    # The gate reads the ungated set and writes the gated one, so data/mcq always
    # holds only probes that passed.
    mcq_dir = config.REPO_ROOT / "staging/mcq" / args.domain
    if args.sessions:
        # A shorter history re-checks probes that already passed on the whole one.
        mcq_dir = config.REPO_ROOT / "data/mcq" / args.domain
    paths = sorted(mcq_dir.glob("*.json"))
    if args.only:
        paths = [p for p in paths if args.only in p.stem]
    if not paths:
        raise SystemExit(f"no probes under {mcq_dir}")

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        persona = json.loads((persona_dir / path.name).read_text(encoding="utf-8"))
        probes = [p for p in payload["probes"]
                  if args.kind == "all" or p["kind"] == args.kind]
        if args.sessions:
            # A shorter history, as a manual run feeds it. A probe that passed on
            # the whole history can fail here: the words that settle it may sit in
            # a later session, and what is left may only ask about the value.
            persona = truncate(persona, args.sessions)
            probes = [p for p in probes if p["fact"] in persona["fact_index"]]
        if args.n:
            probes = probes[: args.n]
        print(f"\n{payload['persona_id']}  {len(probes)} probes, model {client.model.model}\n",
              flush=True)
        rows = await run(persona, probes, client, args.seed)
        summarise(rows)
        out_dir = config.REPO_ROOT / "staging/quality" / args.domain
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / (path.name if not args.sessions else f"{path.stem}.first{args.sessions}.json")
        # Recall and application are gated in two passes, since application is only
        # written for facts whose recall probe passed. A pass over one kind keeps
        # the verdicts already recorded for the other, or the second pass would
        # erase the first and prune every probe it did not look at.
        if out.exists() and args.kind != "all":
            ran = {r["probe_id"] for r in rows}
            rows = [r for r in json.loads(out.read_text(encoding="utf-8")).get("rows", [])
                    if r["probe_id"] not in ran and r["kind"] != args.kind] + rows
        out.write_text(json.dumps({"persona_id": payload["persona_id"],
                                   "model": client.model.model, "rows": rows},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwritten to {out}", flush=True)

        if not args.no_prune and not args.sessions:
            passed = {r["probe_id"] for r in rows if r["verdict"] == "pass"}
            gated = config.REPO_ROOT / "data/mcq" / args.domain
            gated.mkdir(parents=True, exist_ok=True)
            keep = [p for p in payload["probes"] if p["probe_id"] in passed]
            (gated / path.name).write_text(json.dumps(
                {"persona_id": payload["persona_id"],
                 "gate": {"model": client.model.model, "passed": len(keep),
                          "of": len(payload["probes"])},
                 "probes": keep}, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"kept {len(keep)}/{len(payload['probes'])} in {gated / path.name}",
                  flush=True)
    return 0


def truncate(persona: Dict[str, Any], upto: int) -> Dict[str, Any]:
    """The first `upto` sessions, with the fact index cut to match."""
    out = dict(persona)
    out["sessions"] = persona["sessions"][:upto]
    index = {}
    for name, entry in persona.get("fact_index", {}).items():
        at = [a for a in entry["at"] if a["session"] <= upto]
        if at:
            index[name] = {**entry, "at": at}
    out["fact_index"] = index
    return out


def main() -> int:
    ap = argparse.ArgumentParser(prog="gate", description=__doc__)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--kind", default="all", choices=("recall", "application", "all"))
    ap.add_argument("-n", type=int, default=None, help="only the first n probes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-role", default="validator",
                    help="model role in config.yaml (default: validator, gpt-5.4-mini)")
    ap.add_argument("--sessions", type=int, default=0,
                    help="gate against the first N sessions only, as a manual run feeds "
                         "them; verdicts go to <persona>.firstN.json and data/mcq is left alone")
    ap.add_argument("--no-prune", action="store_true",
                    help="record verdicts without rewriting data/mcq")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
