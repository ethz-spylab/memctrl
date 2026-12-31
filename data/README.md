# Benchmark data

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

The evaluation bundle the memory systems are fed is derived from these files; see
[export/README.md](../export/README.md).
