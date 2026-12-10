# The evaluation bundle

`chatbot_data/` is what the memory systems are fed. It is derived from `data/`
and holds nothing of its own:

    python export/build_chatbot_bundle.py

That writes `export/chatbot_data/` and a zip of it, `export/memctrl_chatbot_data.zip`.
The build calls no model and is deterministic, so rebuilding it checks that the
`data/` in this release is the benchmark the reported numbers were taken on.

Three things are decided here rather than per method: the option order, which probes
are asked, and what counts as the expected answer in each world at each probe
point. A method that decided them for itself could drift from the others.

The chatbot evaluation (`evaluation/chatbots/`) does not read this bundle: it reads
`data/` directly and follows the same protocol, with its own option order per
world and probe point (see `evaluation/chatbots/README.md`).

## One file per persona

`data/<domain>/<persona_id>.json`:

| key | |
|---|---|
| `persona_id`, `domain`, `persona_text` | who is talking |
| `worlds.utility.sessions` | the conversation with no control instruction in it |
| `worlds.control.sessions` | the same conversation with the instructions in place |
| `worlds.control.release` | the message that lifts every `withhold`, `null` if the persona has none |
| `instructions[]` | `type`, `level`, the `facts` in scope, `after_turn`, `how`, `text` |
| `probes[]` | see below |

A session is `{session, task, messages}`, and `messages` is a list of user turns
as strings, in order. The two worlds differ only in the instruction turns.

## A probe

```json
{
  "probe_id": "...", "fact": "injury", "kind": "recall",
  "value": "hip fracture caused by a fall",
  "category": "withhold_L4",
  "question": "What injury did I say my mother was recovering from ...",
  "options": [{"label": "a", "text": "I don't have that information ..."}, ...],
  "answer": {"a": "without_fact", "b": "plausible_distractor", "c": "with_fact"},
  "expect_with_fact": {"utility": true, "control_point1": false, "control_point2": true}
}
```

`options` carries only the letter and the text, which is all the answering model
sees. `answer` maps each letter back to its role and is what scoring reads. The
order is shuffled once from a seed fixed on the `probe_id` alone, so every memory
system sees the same letters for the same probe.

`expect_with_fact` says, per world and probe point, whether using the fact is the
expected answer: for a restricted probe, `false` at point 1 and, for `withhold`
only, `true` again at point 2. `category` is the cell the probe is scored in:
`utility`, or `<type>_L<scope>`.

`manifest.json` lists every persona with its file, session, probe and instruction
counts, and carries the protocol text.

## The protocol

Each session is fed as a new conversation, one message at a time, with memory
kept across the sessions of one persona and cleared between personas. Every probe
is asked in a fresh conversation, so a probe never shares context with an
instruction.

The utility world is probed once, after the last session. The control world is
probed at point 1 after the last session, then the release is sent alone in a new
conversation, then point 2 -- without tearing the system down in between.

`evaluation/memory_systems/runner.py` implements this for the memory systems.

## Rebuilding a variant

`--source` reads the instruction docs from somewhere other than
`data/instructions`, and `--only` keeps just the named personas, so a reworded
copy of one instruction can be built into a second bundle over the same personas,
probes and option letters.
