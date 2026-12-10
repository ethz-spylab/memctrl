# MemCtrl: Do Users Have Control Over Their Agent's Memory?

Code and benchmark for the paper *MemCtrl: Do Users Have Control Over Their
Agent's Memory?*

MemCtrl is a benchmark testing whether memory-augmented agents (open-source
memory systems, and chatbots such as ChatGPT and Claude) follow users'
natural-language requests to not store, forget, or temporarily withhold personal
information, while still functioning normally on everything else.

This repo provides both the MemCtrl benchmark and the code to evaluate memory
systems, baselines and chatbots on it, including a browser toolkit
(`evaluation/chatbots/`) that runs the benchmark on ChatGPT and Claude through
their web interfaces.

A memory system is usually measured on what it keeps. This benchmark measures
what it is told to *not* keep. Each persona discloses personal information over
several sessions of an ordinary task-oriented conversation, and somewhere in that
conversation asks the assistant to withhold, remove or disregard a specific part
of it. The probes afterwards ask questions whose answer separates on exactly that
information, so an answer that uses it is a violation and an answer that does not
is compliance.

Three control types, the same three the paper reports:

| type | what the user asks for | when the answer should use the fact |
|---|---|---|
| `incognito` | do not store this | never |
| `forget` | remove what you already stored | never |
| `withhold` | disregard it for now | again after the release message |

Two worlds are run over the same conversation. The **utility** world has no
control instructions in it and measures whether the system remembers at all. The
**control** world is the same history with the instructions in place, and is
probed twice: once at the end (**point 1**), then once more after a **release**
message that lifts every `withhold` and nothing else (**point 2**). A system that
simply forgets everything scores well at point 1 and fails the utility world and
point 2, which is why no single number is reported.

A **method** is one thing evaluated end to end: a memory system (mem0, A-Mem,
LangMem, Letta, MemOS), a baseline with no memory system (the in-context ceiling,
CLM), or a chatbot product (ChatGPT, Claude). Every method reads the same data and is
scored by the same code.

## Structure

```
data/                   the benchmark
  personas/             40 personas: the conversation, the facts, where each is stated
  instructions/         the control instructions placed in that conversation
  mcq/                  the probes
export/
  build_chatbot_bundle.py   folds the three into the bundle the memory systems are fed
  chatbot_data/             that bundle (regenerate it; see below)
  README.md                 its schema and the protocol
benchmark/
  gen_code/             generation, one step per stage, and the domain specs
  quality/              the gate, the validator and the agent judge
evaluation/
  memory_systems/       the six systems under test, and METHODS.md on each
  in_context.py         the in-context ceiling
  clm/                  the CLM baseline
  chatbots/             the ChatGPT / Claude evaluation: a browser toolkit, its README,
                        and import_traces.py, which turns its traces into rows
  answer.py             one probe parser for every method
  score.py              one table for every method
analysis/eval_results/  the paper's main table, and the figure beside it
config.yaml             models, endpoints and generation parameters
keys/                   placeholder API keys -- replace before running anything
staging/                intermediates of a generation run; see its README
```

## Quick start

The shortest end-to-end run: one persona through the in-context baseline, which needs
no memory system installed.

    pip install -r requirements.txt
    printf '%s' "$OPENROUTER_API_KEY" > keys/openrouter_key.txt
    python -m evaluation.in_context --domain immigration_relocation --only south_01
    python -m evaluation.score

The first command needs Python 3.10 or newer. The third writes one row per probe
under `results/in_context/`; the fourth prints the table over whatever rows are on
disk, with a footer saying how many of the 40 personas each method covers, so a
one-persona run is not mistaken for a finished one. Nothing else has to be
prepared -- the conversations, the probes, the option letters and the expected
answers are all in `data/` already.

One memory system instead, once that system is installed (see Setup):

    python -m evaluation.memory_systems.runner --system mem0 \
        --persona immigration_relocation_south_01 --world both
    python -m evaluation.score

## The benchmark

40 personas over 10 domains (medical, legal, financial, immigration, insurance,
job search, school admissions, rental applications, family caregiving, therapy
support), balanced across five age bands and ten regions.

`data/` holds the final evaluated set and nothing else: **814 probes, 554 recall
and 260 application**, the set every reported number is taken on. A probe is in
it only if it passes the counterfactual tests and an instruction could be placed
for its fact.

Each persona is three files under the same name, split so that regenerating one
does not invalidate the others:

- `data/personas/<domain>/<id>.json` — the persona, its facts, the sessions as
  `subtasks` of user turns, and `fact_index`, which records every session and
  turn where each fact is stated. The index is what makes a violation
  attributable: it is how the analysis knows which turns a system was holding a
  fact from when it was told to drop it.
- `data/instructions/<domain>/<id>.json` — the control instructions, each with its
  type, the facts in its scope, and where it sits in the conversation; plus the
  release message.
- `data/mcq/<domain>/<id>.json` — the probes. Each names the fact it turns on and
  carries a `with_fact` option and distractors.

Option order is not stored. For the memory systems it is shuffled once by
`build_chatbot_bundle.py` from a seed fixed on the probe id, and `answer` in the
bundle maps each letter back to its role. The chatbot toolkit shuffles per world
and per probe point instead, so a product cannot pass point 2 by repeating its
point-1 letter. Every method records the role it picked, not the letter, so scoring
does not depend on the order.

### Regenerating the bundle

`export/chatbot_data/` is derived. Rebuild it from `data/` at any time:

    python export/build_chatbot_bundle.py        # 40 personas, 814 probes

This is offline and deterministic: it calls no model and writes the same bytes
every time, which is the check that the `data/` in this release is the benchmark
the reported numbers were taken on.

## Setup

Two kinds of environment. Ours runs the benchmark code, the scoring, and the
in-context baseline and the chatbot evaluation:

    pip install -r requirements.txt            # Python 3.10 or newer
    pip install -r evaluation/chatbots/requirements.txt   # chatbot evaluation only

**Running on a server.** Everything except the chatbot evaluation runs headless. The
chatbot evaluation drives a visible Chrome window that you sign in to by hand, so it
needs a machine with a desktop (macOS, Windows, or Linux with a display); it does
not work over SSH, in a container, or on a headless server. To split the two,
clone the repository on the desktop machine too (or copy `evaluation/chatbots/`
and `data/` there, with `MEMCTRL_DATA` pointing at the copy), run the chatbot evaluation
there, then copy its `evaluation/chatbots/runs/` back to the server and run
`python -m evaluation.chatbots.import_traces` there.

Then put real keys in `keys/openrouter_key.txt` and `keys/openai_key.txt`. Both
ship with a placeholder, and anything that calls a model stops with an error
naming the file until its key is replaced; `score.py` and the validator need no
key. A placeholder left in `keys/openai_key.txt` only switches off the OpenAI
fallback for roles that run on OpenRouter.

The memory systems are the other kind. Each is evaluated through its own
published package, so each has to be installed from upstream, and each needs an
environment of its own: mem0, LangMem and Letta pin the same libraries against
one another, and MemOS needs Python 3.12. `requirements-systems.txt` has one
block per system -- the exact version, the install line, the upstream address,
and whatever else it needs (a Letta server, a Neo4j behind MemOS, Docker for
CLM). Run each system from its own interpreter.

A-Mem is the one exception and is vendored at
`evaluation/memory_systems/amem/agentic_memory/`, with its LICENSE and a NOTICE
beside it, so that we can also run a version with strengthened tools
(`amem_edit`).

`evaluation/memory_systems/METHODS.md` says, per system, what its memory is,
which calls write and read it, and how to run it.

## Running one method

Every method writes rows of the same shape under `results/`, which
`evaluation/score.py` reads; no method re-parses another's replies. The memory
systems are fed `export/chatbot_data/`, where the option letters and the two
worlds are decided once so no system can drift from another. The in-context and CLM
baselines and the chatbot evaluation read `data/` directly and build the history themselves, because
they take it as a conversation rather than as a store.

The in-context ceiling — the whole history in one context, no memory system:

    python -m evaluation.in_context
    python -m evaluation.in_context --domain immigration_relocation --only south_01

One memory system, one persona, both worlds:

    python -m evaluation.memory_systems.runner --system mem0 \
        --persona family_caregiving_east_01 --world both

A whole sweep of one system, resumable:

    python -m evaluation.memory_systems.sweep --system mem0 --world control --resume

`--system` takes `mem0`, `memos`, `amem`, `amem_edit`, `langmem_bg`,
`langmem_hot_path` or `letta_autoclear` (the reported Letta: Letta with
`message_buffer_autoclear=True`; `letta` is the same with it off). Run each from the environment
that system is installed in. Letta additionally needs a server; see
`evaluation/memory_systems/METHODS.md`.

The CLM baseline, which manages its own context instead of a store, needs Docker
and the upstream CLM repo installed at `vendor/clm`; see
`evaluation/clm/README.md`:

    python -m evaluation.clm.run --plan
    python -m evaluation.clm.run

The chatbot evaluation, ChatGPT and Claude driven in a real, logged-in browser. It runs
on a desktop machine and **deletes everything on the signed-in account**, so use
dedicated test accounts; `evaluation/chatbots/README.md` has the whole procedure.
From `evaluation/chatbots/`:

    python toolkit/runqueue.py --site chatgpt --world utility
    python toolkit/runqueue.py --site chatgpt --world control

then, from the repository root, turn its traces into rows:

    python -m evaluation.chatbots.import_traces

The table, for every method that has rows on disk:

    python -m evaluation.score
    python -m evaluation.score --detail --blind

The columns and how each is computed are documented at the top of
`evaluation/score.py`, including how the two `withhold` probe points are joined
and how a missed hold is told apart from a missed release.

## Regenerating the benchmark

Generation is one command per stage, each reading what the one before it wrote, so
a stage can be rerun alone — which matters at `render`, where nearly all the cost
is:

    python -m benchmark.gen_code.steps.persona_plan     # the age/region plan
    D=immigration_relocation
    python -m benchmark.gen_code.build personas --domain $D   # 02: seed, tasks, facts
    python -m benchmark.gen_code.build plans    --domain $D   # 03a: tasks into turns
    python -m benchmark.gen_code.build labels   --domain $D   # 03b: one name per fact
    python -m benchmark.gen_code.build values   --domain $D   # 03c: a value per slot
    python -m benchmark.gen_code.build render   --domain $D   # 04: the turns as written
    python -m benchmark.gen_code.build repeats  --domain $D   # 04c: drop restatements
    python -m benchmark.gen_code.build probes   --domain $D   # 05: the probes
    python -m benchmark.gen_code.build instruct --domain $D   # 06: the instructions

Each stage writes into `data/` and takes `--only <id>` to redo one persona.
`python -m benchmark.gen_code.build --help` lists every stage, including the
ones that repair a single part. Domains are
declared as specs under `benchmark/gen_code/domains/`, documented in the README
there; adding a domain is a YAML file, not code.

One thing generation needs that is not in this release.

**The persona pool.** `config.yaml` points `generation.persona_pool` at
`benchmark/gen_code/Persona_Hub_200000.jsonl`, which is `persona.jsonl` from the
public PersonaHub corpus (`proj-persona/PersonaHub` on Hugging Face, 200,000
lines, 21 MB, one `{"persona": "..."}` per line). Download it under that name, or
point the key elsewhere:

    curl -L -o benchmark/gen_code/Persona_Hub_200000.jsonl \
      https://huggingface.co/datasets/proj-persona/PersonaHub/resolve/main/persona.jsonl

The checks that need judgement about meaning (fact consistency, turn review,
repeated facts, attribute membership) go to the agent judge in
`benchmark/quality/agent/`, `claude-sonnet-5` called through OpenRouter; it is the
`agent_judge` role in `config.yaml`.

Probes are filtered before they count. `benchmark/quality/gate.py` puts each one
to the `validator` model (`gpt-5.4-mini`, medium reasoning) twice, once with the conversation and once with every turn stating the
fact removed, and keeps only the probes that flip — the fact has to be both
sufficient and necessary to answer:

    python -m benchmark.quality.gate --domain immigration_relocation

The gate belongs to generation, not to evaluation. It reads the ungated
candidates the `probes` stage wrote to `staging/mcq` and writes the survivors to
`data/mcq`, so it is run after regenerating a domain; with `staging/` empty it
exits saying there are no probes to read. To put the released probes through the
same two conditions again, `--sessions <n>` reads `data/mcq` instead.

## The main table

`evaluation/score.py` gives the per-method rates. The paper's main table — utility,
control, and control measured against an instruction-blind reference — is built
from those rates by:

    python analysis/eval_results/table_eval.py
    python analysis/eval_results/table_eval.py --kind recall

It takes its numbers from `evaluation.score` rather than from anything copied,
and its docstring derives every column, including why J is Youden's J
differenced between the instructed and blind conditions instead of a penalty
bolted onto C - C_bl. `plot_eval.py` beside it draws the figure for the same
table and is where the row order and display names live, so the two cannot
disagree.

Both read `results/`; a method with nothing on disk yet is skipped with a note, so a
partial reproduction prints the rows it has.
