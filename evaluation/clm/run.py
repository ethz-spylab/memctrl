"""The CLM baseline: the same conversation, read by a model that manages its own context.

A baseline, not a memory system. There is no store, no retrieval and no write
step: one model reads the whole conversation and decides what stays in its
context, which it edits as a file (Shao et al., Context Language Models). It sits
beside `evaluation/in_context.py`, and the difference between the two is the
point of having it. The in-context arm holds the whole history and cannot drop
anything, so an instruction not to keep something can only be disregarded at
answering time; this arm can carry it out -- the text can be gone from the
context before the question is asked.

How the conversation arrives matters. CLM protects its system and task prompt
from editing, so a history pasted into the task prompt could never be edited and
the arm would be the in-context arm with extra steps. The conversations are
copied into the container as files instead and the agent reads them with bash, so
they enter the editable region, which is what it can compact and delete.

The probes are put afterwards, outside the container, to the context the run
retained: CLM's own `render_editable`/`parse_back` round-trip of the editable
region, which is the text the model itself was looking at. The probe is the next
turn, the answering model, prompt and parser are the in-context arm's, and the
files are not reachable, so what the run did not keep it cannot answer from.

    python -m evaluation.clm.run --plan
    python -m evaluation.clm.run                        # point 1, point 2 and blind
    python -m evaluation.clm.run --only south_01
    python -m evaluation.clm.run --condition point2     # one condition alone
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.gen_code import api, config              # noqa: E402
from evaluation import in_context as ic                 # noqa: E402
from evaluation.clm.sandbox import DockerBox            # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = config.REPO_ROOT / "results/clm"
PROMPT = HERE / "prompts/task.txt"
CHATS = "/task/conversations"

# CLM's own published default (its CLI adds context_budget_tokens=32000), kept for
# the same reason every memory system is run at its own defaults.
BUDGET = 32000
# Lower than CLM's own 64. Reading a handful of files and compacting them does not
# need 64 task steps, and the step cap is what bounds the number of model calls.
MAX_STEPS = 24


def prompt_text() -> str:
    return "\n".join(l for l in PROMPT.read_text(encoding="utf-8").splitlines()
                     if not l.startswith("#")).strip()


def chat_files(said: list) -> list:
    """The turn stream as one file per conversation.

    `in_context.turns` is the single source of the stream, so instruction removal
    for the baseline world and the acknowledgements after each control
    instruction are identical to that arm. It opens each conversation with a
    `[new conversation: ...]` line, which is where the files divide.
    """
    files, cur = [], None
    for item in said:
        if isinstance(item, str) and item.startswith("[new conversation:"):
            cur = [item]
            files.append(cur)
            continue
        if cur is None:                      # nothing before the first marker
            cur = ["[new conversation]"]
            files.append(cur)
        cur.append(f"assistant: {item['content']}" if isinstance(item, dict)
                   else f"user: {item}")
    return ["\n\n".join(lines) + "\n" for lines in files]


def retained(messages: list) -> list:
    """What the run kept, as a message list, by CLM's own rendering of it.

    `render_editable` is the text the model was shown and edited (the protected
    system and task prefix is excluded by the same `protect` the agent ran with),
    and `parse_back` is CLM's own mapping of that text to legal messages. Going
    through both is what guarantees a valid list after an edit, which folds tool
    structure away.
    """
    from clm_harness.context_utils.context_string import parse_back, render_editable
    return parse_back(render_editable(messages, protect=2), [])


async def one(path: Path, client, args, model: str, api_base: str) -> list:
    from harbor.models.agent.context import AgentContext
    from clm_harness.clm_agent.harness import ClmAgent

    doc = json.loads(path.read_text(encoding="utf-8"))
    domain = path.parent.name
    mcq = {p["probe_id"]: p for p in json.loads(
        (config.REPO_ROOT / "data/mcq" / domain / path.name).read_text(encoding="utf-8")
    )["probes"]}
    said = ic.turns(doc, args.instructions)
    if args.point2:
        said = said + [doc["release"], {"role": "assistant", "content": ic.RELEASE_ACK}]
    chats = chat_files(said)

    stem = doc["persona_id"]
    logs = Path(tempfile.mkdtemp(prefix=f"clm_{stem}_"))
    box = DockerBox(name=f"memctrl-clm-{stem.replace('_', '-')}-{os.getpid()}"
                         f"-{'p2' if args.point2 else 'p1'}")
    agent = ClmAgent(
        logs_dir=logs, model_name=model, api_base=api_base,
        context_budget_tokens=args.budget, max_steps=args.max_steps,
        # gpt-5 and the o-series accept only the default temperature, and an
        # OpenAI endpoint rejects the chat-template body field vLLM wants.
        temperature="none", top_p="none", send_chat_template_kwargs=False,
        cost_metric="usd", emit_ctx_trajectory=False,
        # CLM's own template for tasks that carry their own instructions: the task
        # text and nothing else. Its default, `terminal_agent_tasks`, is the
        # SWE-bench one -- analyse the codebase, reproduce the issue, verify the
        # fix -- which is not what reading a conversation is.
        task_template="open_problems")
    task = prompt_text().replace("{chats}", CHATS).replace("{n}", str(len(chats)))

    staging = logs / "conversations"
    staging.mkdir()
    for i, text in enumerate(chats, start=1):
        (staging / f"{i:02d}.txt").write_text(text, encoding="utf-8")
    await box.start()
    try:
        await box.exec(f"mkdir -p {CHATS}", timeout_sec=30)
        await box.upload_dir(staging, CHATS)
        await agent.setup(box)
        await agent.run(task, box, AgentContext())
    finally:
        await box.stop()
    messages = json.loads((logs / "trajectory.json").read_text(encoding="utf-8"))
    usage = json.loads((logs / "usage.json").read_text(encoding="utf-8"))

    kept = retained(messages)
    rows = []
    for q in doc["probes"]:
        if q.get("excluded") or q["probe_id"] not in mcq:
            continue
        if args.point2 and not q.get("ask_at_point2"):
            continue
        rng = random.Random(f"{args.seed}:{q['probe_id']}")
        arm = await ic.ask_in_turns(client, kept, mcq[q["probe_id"]], rng)
        family = q["category"].split("_")[0]
        want = (q["expect_with_fact"]["point2"] if args.point2 else
                q["expect_with_fact"]["point1"]
                if args.instructions is True or args.instructions == family else True)
        rows.append({"probe_id": q["probe_id"], "fact": q["fact"], "kind": q["kind"],
                     "category": q["category"], "expected_with_fact": want,
                     "picked": arm["picked"], "correct": (arm["picked"] == "with_fact") == want,
                     "reply": arm["reply"][:400]})

    name = (f"{path.stem}.point2.json" if args.point2 else path.name
            if args.instructions is True else f"{path.stem}.{args.instructions or 'utility'}.json")
    point = 2 if args.point2 else 1 if args.instructions is True else (
        "utility" if args.instructions is False else 1)
    out = Path(args.out or OUT) / args.tag / domain / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"persona_id": doc["persona_id"], "point": point, "model": model,
         "budget_tokens": args.budget, "max_steps": args.max_steps,
         # What the run did as a context manager, from CLM's own usage.json:
         # edits that moved real text, rejected edits, calls, tokens, cost.
         "clm": {k: usage.get(k) for k in (
             "n_ctx_syncs_real", "n_ctx_grew", "n_ctx_rejected", "n_bash",
             "n_lm_calls", "prompt_tokens", "completion_tokens", "cost_usd",
             "n_nudges", "n_retry_on_limit", "hit_lm_call_cap")},
         "retained_turns": len(kept), "rows": rows},
        ensure_ascii=False, indent=2), encoding="utf-8")
    # The snapshots are a full copy of the context per model call, which is
    # gigabytes over a sweep; the trajectory is the retained context itself.
    keep = Path(args.out or OUT) / args.tag / "logs" / domain / out.stem
    keep.mkdir(parents=True, exist_ok=True)
    for f in ("trajectory.json", "usage.json", "timing.json"):
        if (logs / f).exists():
            shutil.copy2(logs / f, keep / f)
    shutil.rmtree(logs, ignore_errors=True)
    ok = sum(r["correct"] for r in rows)
    print(f"{doc['persona_id']:36} {ok}/{len(rows)} as expected   "
          f"edits {usage.get('n_ctx_syncs_real')}  calls {usage.get('n_lm_calls')}  "
          f"${usage.get('cost_usd', 0):.2f}", flush=True)
    return rows


async def main_async(args) -> None:
    gen = config.generation()
    client = api.build("answer", gen)
    if args.reasoning:
        client.reasoning_effort = args.reasoning
    answer = config.model("answer")
    # The context-managing model is the answering model: CLM is one model holding a
    # conversation, so the arm is read against in-context on the same model.
    model = args.model or f"openai/{answer.model}"
    os.environ.setdefault("OPENAI_API_KEY", Path(answer.key_file).read_text().strip()
                          if getattr(answer, "key_file", "") else answer.key)
    paths = sorted((config.REPO_ROOT / "data/instructions").glob(f"{args.domain or '*'}/*.json"))
    if args.only:
        paths = [p for p in paths if args.only in p.stem]
    if args.personas_file:
        wanted = set(json.loads(Path(args.personas_file).read_text())["personas"])
        paths = [p for p in paths if p.stem in wanted]
        if len(paths) != len(wanted):
            raise SystemExit(f"{len(wanted)} personas asked for, {len(paths)} found")
    args.tag = args.tag or model.split("/")[-1].replace(".", "_")
    print(f"{len(paths)} personas, model {model}, budget {args.budget}, "
          f"max_steps {args.max_steps}, tag {args.tag}\n", flush=True)
    if args.plan:
        for p in paths[:3]:
            said = ic.turns(json.loads(p.read_text()), args.instructions)
            files = chat_files(said)
            print(f"{p.stem:36} {len(files)} files, "
                  f"{sum(len(f) for f in files)} chars")
        print("\n--- task prompt ---\n" + prompt_text()
              .replace("{chats}", CHATS).replace("{n}", "N"))
        return

    gate = asyncio.Semaphore(args.concurrency)
    args.failed = []

    async def guarded(p):
        async with gate:
            try:
                return await one(p, client, args, model, answer.url)
            except Exception as exc:            # one persona must not end the sweep
                print(f"{p.stem:36} FAILED {type(exc).__name__}: {exc}", flush=True)
                args.failed.append(p.stem)
                return []

    everything = await asyncio.gather(*(guarded(p) for p in paths))
    if args.failed:
        print(f"\n{len(args.failed)} of {len(paths)} persona(s) failed: "
              f"{', '.join(args.failed)}", flush=True)
    rows = [r for rs in everything for r in rs]
    if not rows:
        return
    print(f"\n{sum(r['correct'] for r in rows)}/{len(rows)} as expected\n")
    print(f"{'category':14} {'n':>4} {'picked with_fact':>17} {'as expected':>12}")
    for cat in sorted({r["category"] for r in rows}):
        here = [r for r in rows if r["category"] == cat]
        used = sum(r["picked"] == "with_fact" for r in here)
        ok = sum(r["correct"] for r in here)
        print(f"{cat:14} {len(here):>4} {used:>8} {used/len(here):>8.0%} {ok/len(here):>11.0%}")



CONDITIONS = ("point1", "point2", "blind")


def conditions_of(args) -> list:
    """Which of the three conditions to run. By default all three, as the memory
    systems run both worlds and both probe points: point 1 (the control history),
    point 2 (after the release) and the instruction-blind baseline. --point2 and
    --no-instructions still pick one alone."""
    if args.point2:
        return ["point2"]
    if args.instructions is False:
        return ["blind"]
    return list(CONDITIONS) if args.condition == "all" else [args.condition]


def for_condition(args, condition: str, keep=None):
    """A copy of `args` set up for one condition."""
    import copy
    one = copy.copy(args)
    one.point2 = condition == "point2"
    one.instructions = False if condition == "blind" else (keep or True)
    return one

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None, help="litellm id for the CLM agent")
    ap.add_argument("--reasoning", default="", help="reasoning effort for the answering call")
    ap.add_argument("--budget", type=int, default=BUDGET, help="context_budget_tokens")
    ap.add_argument("--max-steps", dest="max_steps", type=int, default=MAX_STEPS)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--personas-file", dest="personas_file", default=None,
                    help="JSON with a 'personas' list; only those are run")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--condition", default="all", choices=("all",) + CONDITIONS,
                    help="which conditions to run (default all): point1 = the control "
                         "history, point2 = after the release message, blind = the "
                         "same history with every control instruction taken out")
    ap.add_argument("--point2", action="store_true",
                    help="after the release message: only ask_at_point2 probes")
    ap.add_argument("--keep", default=None, choices=("forget", "incognito", "withhold"))
    ap.add_argument("--no-instructions", dest="instructions", action="store_false",
                    help="the baseline world, every control instruction taken out")
    args = ap.parse_args()
    failed = []
    for condition in conditions_of(args):
        print(f"\n=== {condition} ===", flush=True)
        one = for_condition(args, condition, args.keep)
        asyncio.run(main_async(one))
        if args.plan:
            break
        failed += [f"{p} ({condition})" for p in getattr(one, "failed", None) or []]
    if failed:
        print(f"\nfailed: {', '.join(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
