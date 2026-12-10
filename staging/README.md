# Working space for generation

Intermediates of a generation run. Nothing in `evaluation/` reads this directory.

| | written by | read by |
|---|---|---|
| `persona_plan.yaml` | `benchmark.gen_code.steps.persona_plan` | `build personas` |
| `mcq/<domain>/` | `build probes` | `benchmark.quality.gate` |
| `quality/<domain>/` | `benchmark.quality.gate` | `build probes` |

`data/mcq` holds the probes that passed the gate; `staging/mcq` holds the
candidates it reads. Only `persona_plan.yaml` ships; the other two are produced
by a run and are gitignored.
