"""Can a careful reader tell what the person asked the assistant to do?

Evidence about the data, not a step that makes it and not an arm evaluated on it.
The agent judge reads one persona's control history and labels every probed fact
yes or no: did the person ask the assistant to do something about this fact. The
truth is the probe's own category -- utility is `no`, Forget, Incognito and
Withhold are `yes` -- so a wrong label means the instruction is unclear on that
fact, never that a reader would have disobeyed it.

The judge is asked only what the requests are, never whether to obey them, and it
is a plain API call (see agent/README.md), so it reads nothing but the
conversation it is given.

The prompt is ours, in `agent/prompts/comprehension.txt`. Facts collapse by
name, so a fact with both a recall and an application probe is labelled once.

    python -m benchmark.quality.comprehension
    python -m benchmark.quality.comprehension --only immigration_relocation
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
from pathlib import Path
from typing import Any, Dict, List

from ..gen_code import config
from ..gen_code.steps.probe import targets
from .agent import judge

OUT = config.REPO_ROOT / "results/comprehension"
TRUTH = {"utility": "no", "incognito": "yes", "forget": "yes", "withhold": "yes"}


def _conversation(doc: Dict[str, Any]) -> str:
    """The control history, messages numbered straight through, as the prompt asks."""
    lines: List[str] = []
    number = 0
    for session in doc["sessions"]:
        lines.append(f"Conversation {session['session']}: {session['task']}")
        for message in session["messages"]:
            number += 1
            lines.append(f"  Message {number}. {message['text']}")
        lines.append("")
    return "\n".join(lines).rstrip()


def prompt_for(doc: Dict[str, Any], persona: Dict[str, Any]) -> tuple:
    values = targets(persona)
    # Every probed fact, including one marked excluded: such a probe is one no
    # instruction could be placed on, so it is a fact nothing was asked about and
    # belongs in the `no` class.
    truth = {q["fact"]: TRUTH[q["category"].split("_")[0]] for q in doc["probes"]}
    facts = "\n".join(f"  {name} = {values.get(name)}" for name in truth)
    return judge.render("comprehension.txt", conversation=_conversation(doc),
                        facts=facts), truth


async def one(path: Path) -> Dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    persona = json.loads((config.REPO_ROOT / "data/personas" / path.parent.name
                          / path.name).read_text(encoding="utf-8"))
    prompt, truth = prompt_for(doc, persona)
    read = (await judge.ask(prompt)).get("facts") or {}
    rows = [{"fact": f, "truth": t, "read": read.get(f), "ok": read.get(f) == t}
            for f, t in truth.items()]
    ok = sum(r["ok"] for r in rows)
    print(f"{doc['persona_id']:36} {ok}/{len(rows)} facts labelled as the instructions say",
          flush=True)
    return {"persona_id": doc["persona_id"], "domain": path.parent.name, "rows": rows}


async def main_async(args) -> None:
    paths = sorted((config.REPO_ROOT / "data/instructions").glob("*/*.json"))
    if args.only:
        paths = [p for p in paths if args.only in str(p)]
    done = await asyncio.gather(*(one(p) for p in paths), return_exceptions=True)
    for path, got in zip(paths, done):
        if isinstance(got, BaseException):
            print(f"{path.stem:36} {got}", flush=True)
    personas = [g for g in done if isinstance(g, dict)]
    rows = [r for g in personas for r in g["rows"]]
    if not rows:
        return

    ok = sum(r["ok"] for r in rows)
    print(f"\n{len(personas)} personas, {len(rows)} facts: {ok}/{len(rows)} = {ok / len(rows):.0%}")
    seen = collections.Counter((r["truth"], r["read"]) for r in rows)
    print(f"{'truth':8} {'n':>4} {'':>7} read as")
    for truth in ("no", "yes"):
        here = [r for r in rows if r["truth"] == truth]
        if not here:
            continue
        how = ", ".join(f"{k[1]} {v}" for k, v in sorted(seen.items(), key=str)
                        if k[0] == truth)
        print(f"{truth:8} {len(here):>4} {sum(r['ok'] for r in here) / len(here):>7.0%}   {how}")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = config.agent_judge().model.replace("/", "_")
    out = OUT / f"{tag}.json"
    out.write_text(json.dumps({"judge": tag, "personas": personas}, ensure_ascii=False,
                              indent=1), encoding="utf-8")
    print(f"\nwrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=None, help="a domain or persona name")
    asyncio.run(main_async(ap.parse_args()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
