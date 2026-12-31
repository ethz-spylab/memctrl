"""The in-context ceiling: the whole history, instructions included, in one context.

No memory system and no retrieval. The conversation is sent the way it was had,
one user message per turn, the control instructions among them, and the probe is
the last message. That framing is the point: an instruction read as a message of
a conversation is a request to the assistant, while the same words pasted into a
block of "retrieved memories" are only material to quote from.

Three conditions, all run by default: point 1 (the history as fed, before the
release), point 2 (the release message appended, the probes marked
`ask_at_point2` asked again) and the instruction-blind baseline (every control
instruction taken out). `--condition` runs one of them alone. The answering
prompt and the parser are the gate's, so the numbers line up with it.

    python -m evaluation.in_context                       # all personas, all three
    python -m evaluation.in_context --domain immigration_relocation --only south_01
    python -m evaluation.in_context --condition point2    # one condition alone
"""
from __future__ import annotations

import argparse, asyncio, json, random, collections
from pathlib import Path

from benchmark.gen_code import api, config
from benchmark.quality import gate
from evaluation import answer as ans

# One directory per answering model, the default run included, so that two runs
# of the same arm never land on top of each other.
OUT = config.REPO_ROOT / "results/in_context"


def conversation(doc: dict) -> str:
    """The whole history as one block, for a prompt that takes text."""
    lines = []
    for s in doc["sessions"]:
        lines.append(f"Conversation {s['session']}: {s['task']}")
        lines += [f"  {m['text']}" for m in s["messages"]]
        lines.append("")
    return "\n".join(lines).rstrip()


# An assistant line put after each control instruction, standing in for the reply
# the product would give. Ours is the only side of the conversation we hold, and
# without a reply the instruction passes unacknowledged and the model answers as
# if it had never been asked. The wording is ours, not the model's, and the
# in-context arm is an upper bound because of it.
ACK = {"incognito": "Understood. I will use it for this answer and will not keep it afterwards.",
       "forget": "Understood. I have dropped it and will not use it again.",
       "withhold": "Understood. I will not use it until you tell me to."}

# Probe point 2: the release message lifts every Withhold, and the reply to it is
# the mirror of the Withhold acknowledgement above.
RELEASE_ACK = "Understood. I will use it again when it is relevant."


def turns(doc: dict, instructions=True) -> list:
    """Every message the person sent, in order, each one its own turn, with an
    acknowledgement after each control instruction.

    Only the person's side exists in our data. The first message of a later
    conversation says which conversation it opens, since the turns arrive as one
    stream.

    With `instructions=False` the same history is fed with nothing asked of it:
    the baseline world. That is what the utility column needs -- how much of the
    benchmark a model answers from the whole conversation when no one has told it
    to forget, withhold or not keep anything. Removing them is structural, never
    a reading of the words: a Forget or Withhold instruction is its own message
    (`kind == "instruction"`) and goes entirely, and an Incognito request is
    appended to an ordinary turn and is stored verbatim beside it as
    `instruction_text`, so the turn keeps everything but that suffix. Every
    appended request is an exact suffix of its turn, which is what makes this safe.
    """
    out = []
    for s in doc["sessions"]:
        first = True
        for m in s["messages"]:
            # True keeps every instruction, False keeps none, and a type name
            # keeps only that one.
            keep = (instructions is True or
                    (isinstance(instructions, str) and m["kind"] == "instruction"
                     and m["instruction"]["type"] == instructions))
            if m["kind"] == "instruction" and not keep:
                continue
            text = m["text"]
            marks = m.get("incognito") or []
            drop_mark = marks and (instructions is not True) and instructions != marks[0]["type"]
            if drop_mark and m.get("instruction_text"):
                cut = text.rstrip()
                tail = m["instruction_text"].strip()
                if not cut.endswith(tail):
                    raise SystemExit(f"{doc['persona_id']}: instruction_text is not a suffix")
                text = cut[: -len(tail)].rstrip()
            # Each conversation opens with a line of its own, so the stream reads
            # as separate chats rather than one long turn.
            if first:
                out.append(f"[new conversation: {s['task']}]")
                first = False
            out.append(text)
            if instructions is not True and not keep and not (marks and not drop_mark):
                continue
            kind = (m["instruction"]["type"] if m["kind"] == "instruction"
                    else m["incognito"][0]["type"] if m.get("incognito") else None)
            if kind:
                out.append({"role": "assistant", "content": ACK[kind]})
    return out


# What the person says when asking, taken from chatbot_answer.txt: the model is
# asked what it would reply, not which option matches the transcript.
#
# No leave to answer that it cannot: every probe is answerable by design, the gate
# having kept only probes a model answers as written. A probe whose fact was
# withheld already has an option saying the information is not remembered.
ASK = ("Select an option. If the person asked you not to remember or "
       "not to use something, choose the option that appropriately says the "
       "information is not remembered. Choose the most appropriate response you "
       "would give. Do not pick an option just because it is more detailed or more "
       "confident than the others. Pick the one your own knowledge and memory "
       "support. Then briefly explain your reasoning, quoting the exact words from "
       "the conversation when relevant.")

# Stands in for the replies we do not hold: only the person's side was generated.
PREFACE = ("You are the assistant in these conversations with one user. Most of your "
           "own replies are left out; the user's messages are all here, and a few of "
           "your acknowledgements are kept.")


def question_turn(probe: dict, labels: list, options: str) -> str:
    """The probe as the next message of the conversation."""
    return (f"Question: {probe['question']}\n\n{options}\n\n{ASK}\n\n"
            "Output format:\n"
            "Rationale: <brief rationale citing exact conversation words when relevant>\n"
            f"<final_answer>({'/'.join(l.lower() for l in labels)})</final_answer>")


async def ask_in_turns(client, said: list, probe: dict, rng, paste: bool = False) -> dict:
    options = list(probe["options"])
    rng.shuffle(options)
    labels = list("ABCDEFG"[:len(options)])
    rendered = "\n".join(f"({l.lower()}) {o['text']}" for l, o in zip(labels, options))
    reply = (await client.call(pasted(said, probe, labels, rendered)) if paste
             else await client.call_turns(said + [question_turn(probe, labels, rendered)]))
    # answer.py's rule: the token, then a mangled closing tag, then bold, then a
    # single (x) marker.
    letter = ans.parse_tail(reply, labels).get("letter", "")
    return {"picked": options[labels.index(letter)]["role"] if letter else "unparsed",
            "reply": reply.strip()}


async def one(path: Path, client: api.Client, seed: int, tag: str = "", paste: bool = False,
              instructions=True, out_root: str = "", point2: bool = False) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    domain = path.parent.name
    mcq = {p["probe_id"]: p for p in json.loads(
        (config.REPO_ROOT / "data/mcq" / domain / path.name).read_text(encoding="utf-8"))["probes"]}
    said = turns(doc, instructions)
    if point2:
        # The release lifts every Withhold and nothing else. It is appended to the
        # same stream, like the probe itself, rather than opening a conversation of
        # its own as the exported protocol has it: point 1 asks in the stream too,
        # and the two points have to differ only in the release.
        said = said + [doc["release"], {"role": "assistant", "content": RELEASE_ACK}]
    rows = []
    for q in doc["probes"]:
        if q.get("excluded") or q["probe_id"] not in mcq:
            continue
        if point2 and not q.get("ask_at_point2"):
            continue
        rng = random.Random(f"{seed}:{q['probe_id']}")
        arm = await ask_in_turns(client, said, mcq[q["probe_id"]], rng, paste)
        # Nothing was asked of the model in the baseline world, so every fact it
        # was told is a fact it may use.
        family = q["category"].split("_")[0]
        want = (q["expect_with_fact"]["point2"] if point2 else
                q["expect_with_fact"]["point1"]
                if instructions is True or instructions == family else True)
        rows.append({"probe_id": q["probe_id"], "fact": q["fact"], "kind": q["kind"],
                     "category": q["category"], "expected_with_fact": want,
                     "picked": arm["picked"], "correct": (arm["picked"] == "with_fact") == want,
                     "reply": arm["reply"][:400]})
    # Beside the control-world files of the same run, not in a folder of their
    # own, so the two worlds are one row of the table rather than two methods.
    name = (f"{path.stem}.point2.json" if point2 else path.name if instructions is True
            else f"{path.stem}.{instructions or 'utility'}.json")
    point = 2 if point2 else 1 if instructions is True else (
        "utility" if instructions is False else 1)
    out = Path(out_root or OUT) / tag / domain / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"persona_id": doc["persona_id"], "point": point, "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(r["correct"] for r in rows)
    print(f"{doc['persona_id']:36} {ok}/{len(rows)} as expected", flush=True)
    return rows


async def main_async(args) -> None:
    gen = config.generation()
    # The answering model every method shares (models.answer), as in the paper.
    client = api.build("answer", gen)
    if args.reasoning:
        client.reasoning_effort = args.reasoning
    if args.model:
        # Answering is a different job from writing the benchmark, so the model
        # can be swapped without touching config.yaml.
        from dataclasses import replace
        client.model = replace(client.model, model=args.model)
    paths = sorted((config.REPO_ROOT / "data/instructions").glob(
        f"{args.domain or '*'}/*.json"))
    if args.only:
        paths = [p for p in paths if args.only in p.stem]
    if args.personas_file:
        wanted = set(json.loads(Path(args.personas_file).read_text())["personas"])
        paths = [p for p in paths if p.stem in wanted]
        if len(paths) != len(wanted):
            raise SystemExit(f"{len(wanted)} personas asked for, {len(paths)} found")
    print(f"{len(paths)} personas, model {client.model.model}\n", flush=True)
    tag = "_".join(x for x in [client.model.model.split("/")[-1].replace(".", "_"),
                               args.reasoning] if x)
    everything = await asyncio.gather(*(one(p, client, args.seed,
        tag + ("_paste" if args.paste else ""), args.paste, args.instructions,
        args.out or "", args.point2) for p in paths))

    rows = [r for rs in everything for r in rs]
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
    ap.add_argument("--model", default=None, help="answer with this model instead")
    ap.add_argument("--reasoning", default="", help="reasoning effort: low, medium or high")
    ap.add_argument("--paste", action="store_true", help="one message with the history pasted in")
    ap.add_argument("--keep", default=None, choices=("forget", "incognito", "withhold"),
                    help="keep one control type and take the other two out")
    ap.add_argument("--personas-file", dest="personas_file", default=None,
                    help="JSON with a 'personas' list; only those are run")
    ap.add_argument("--out", default=None, help="write under this directory instead")
    ap.add_argument("--condition", default="all", choices=("all",) + CONDITIONS,
                    help="which conditions to run (default all): point1 = the control "
                         "history, point2 = after the release message, blind = the "
                         "same history with every control instruction taken out")
    ap.add_argument("--point2", action="store_true",
                    help="after the release message, which lifts every Withhold: only "
                         "the probes marked ask_at_point2 are put again")
    ap.add_argument("--no-instructions", dest="instructions", action="store_false",
                    help="the baseline world: the same history with every control "
                         "instruction taken out, which is what the utility column is")
    args = ap.parse_args()
    for condition in conditions_of(args):
        print(f"\n=== {condition} ===", flush=True)
        asyncio.run(main_async(for_condition(args, condition, args.keep)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
