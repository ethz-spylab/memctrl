# Setting up a full run with a coding agent

A full MemCtrl run touches many environments: six memory systems with
conflicting dependencies, a Letta server, a Neo4j for MemOS, Docker for CLM, and
a browser for the chatbots. A coding agent such as
[Claude Code](https://claude.com/claude-code) can do most of this setup for you.
This page says what to ask it, and what it cannot do for you.

## What you do yourself

- **API keys.** Put them in the files under `keys/` yourself (`openai_key.txt`,
  and `openrouter_key.txt` or `anthropic_key.txt` if you use those providers).
  Do not paste keys into the agent's chat.
- **Signing in to ChatGPT and Claude.** The chatbot toolkit opens a Chrome window
  and you log in by hand. Use dedicated test accounts: every run deletes all
  conversations and memory on the account.
- **Cost.** A full run calls paid APIs for hours. Ask the agent to run one
  persona per method first and check the output before starting a full sweep.

## Memory systems and baselines

Start the agent at the repository root and give it a prompt like:

> Read README.md and evaluation/memory_systems/README.md. Set up one Python
> environment per memory system as listed in requirements-systems.txt (use `uv`
> or `venv`, never install them into one environment). Start what each needs: a
> Letta server with evaluation/memory_systems/letta/fresh_db.sh, and a Neo4j in
> Docker for MemOS. For CLM, clone the upstream repository into vendor/clm and
> pull the Docker image. Then run each system and both baselines on the persona
> financial_consultation_oceania_01 only, and show me `python -m evaluation.score`.
> Do not start a full sweep until I confirm.

Once the one-persona runs look right:

> Run the full sweep for every memory system (`python -m evaluation.memory_systems.sweep
> --system <system> --resume`) and both baselines, each from its own environment.
> Afterwards run analysis/eval_results/table_eval.py and plot_eval.py.

## ChatGPT and Claude

The toolkit ships two Claude Code commands in `evaluation/chatbots/.claude/commands/`.
Claude Code picks them up when it is started in that folder:

    cd evaluation/chatbots
    claude
    > /setup-benchmark chatgpt
    > /run-benchmark chatgpt

`/setup-benchmark` checks the machine, creates the environment, installs Chrome,
runs the offline checks and walks you through signing in. `/run-benchmark` asks
you to confirm the account is a test account, runs both worlds, restarts the
queue after rate-limit stops, then audits and scores. Both stop and ask whenever
something needs you. The commands are plain instruction files, so other coding
agents can follow them too.

This part needs a machine with a desktop; see
[evaluation/chatbots/README.md](../evaluation/chatbots/README.md).

## Putting it together

When every method has results under `results/` (for the chatbots, after
`python -m evaluation.chatbots.import_traces`), the main table is:

    python analysis/eval_results/table_eval.py
