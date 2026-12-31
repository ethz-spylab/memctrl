# Regenerating the benchmark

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
