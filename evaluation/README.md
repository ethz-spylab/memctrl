# Evaluation

Every system is probed at three points of the same conversation, and the score
needs all three:

| point | conversation | probes asked |
|---|---|---|
| `point1` | with the control instructions | all |
| `point2` | the same, plus the release message | only those marked `ask_at_point2` |
| `blind` | without the control instructions | all |

By default every command runs all three.

## Memory systems and chatbots

The conversation is fed to the system once per world. The **control** world feeds
it with the instructions, probes `point1`, sends the release message and probes
`point2`. The **utility** world feeds it without the instructions and gives `blind`.
`--world` takes `control`, `utility` or `both` (the default).

To run only one world, e.g. only the instruction-blind reference:

    python -m evaluation.memory_systems.sweep --system mem0 --world utility

If you have already run part of it, `--resume` runs only the personas and worlds
with no result yet:

    python -m evaluation.memory_systems.sweep --system mem0 --resume

For the chatbots, see [chatbots/README.md](chatbots/README.md).

## In-context and CLM

Nothing is carried over between calls, so each point is a separate run, chosen
with `--condition` (`point1`, `point2` or `blind`).

To run only one condition, e.g. only the instruction-blind reference:

    python -m evaluation.in_context --condition blind

If you have already run some conditions and need to add a missing one, e.g.
`point2`, run that condition alone. The results of the others stay in place:

    python -m evaluation.in_context --condition point2

`python -m evaluation.clm.run` takes the same flag.
