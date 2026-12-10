# Agent judge

Checks that need judgement about meaning, run by `claude-sonnet-5` through
OpenRouter (the `agent_judge` role under `models` in config.yaml, using the
`api` block's key). Concurrency and timeout are under the top-level `agent_judge`
block.

The judge only finds and names. Whatever it names is fixed by the step that made
it, with the judge's reason attached: a value goes back to 03c, a turn goes back to
04. config.yaml keeps whatever writes the data apart from whatever judges it, so
no word the judge writes ends up in the data.

    python -m benchmark.quality.agent.judge     # one call, to check the setup

Each check is called from the stage it guards, in `build.py`.

| Prompt | Runs | Finds | Fixed by |
|---|---|---|---|
| `prompts/03d_value_consistency.txt` | in `build values`, before 04 | values that cannot all be true together | that one fact, valued again by 03c |
| `prompts/04b_review_turns.txt` | in `build render` | a turn that goes back on what an earlier turn settled, in the same conversation or a later one | that one turn, rewritten by 04 |
| `prompts/04c_final_session_repeats.txt` | in `build repeats` | a fact the last conversation restates that an earlier one already handed over | that mention, removed from the last conversation |
| `prompts/06a_attribute_members.txt` | in `build allocate` and `build instruct` | which probed facts belong to an attribute, for an attribute-scoped instruction | the scope of that instruction |

`prompts/comprehension.txt` is used by `benchmark/quality/comprehension.py`
rather than by a build stage.
