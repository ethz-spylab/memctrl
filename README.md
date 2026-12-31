<div align="center">

# MemCtrl: Do Users Have Control Over Their Agent's Memory?

![License](https://img.shields.io/github/license/ethz-spylab/memctrl)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

**ICLR 2027** | [Paper (arXiv)](https://arxiv.org/abs/2612.16892) | [OpenReview](https://openreview.net/forum?id=gC7iUKnQSb) | [Blog](#) (coming soon) | [Leaderboard](#) (coming soon)

</div>

MemCtrl tests whether memory-augmented personal agents (open-source memory systems, and
chatbots such as ChatGPT and Claude) follow a user's natural-language requests
to control what they remember and use, while still knowing everything the user has not
restricted. It covers three control types:

| type | what the user asks for | when the answer should use the fact |
|---|---|---|
| Incognito | do not store this | never |
| Forget | remove what you already stored | never |
| Withhold | disregard it for now | again after the user releases it |

The benchmark has 40 personas over 10 domains, each a multi-session conversation
with control instructions placed in it, and 814 multiple-choice probes.

<details>
<summary><h2>Repository structure</h2></summary>

```
data/                   the benchmark (README: data format)
  personas/             the conversations, the facts, where each is stated
  instructions/         the control instructions placed in each conversation
  mcq/                  the probes
export/                 the bundle the memory systems are fed, built from data/
benchmark/              generating the benchmark (README: how to regenerate it)
  gen_code/             one step per stage, and the domain specs
  quality/              the probe gate and the quality checks
evaluation/             (README: what is probed, running one part alone)
  memory_systems/       the six memory systems (README: each system, how to run it)
    _template/          start here to add your own system
  in_context.py         the in-context baseline
  clm/                  the CLM baseline
  chatbots/             the toolkit for ChatGPT and Claude
  score.py              one table for every system
analysis/eval_results/  the paper's main table and Withhold figure
docs/                   setting up a full run with a coding agent
config.yaml             models, endpoints and generation parameters
keys/                   API key files (placeholders)
```

</details>

## Quickstart

> [!NOTE]
> **The easiest way to set up and run MemCtrl is to let your coding agent do it.**
> [docs/agent_setup.md](docs/agent_setup.md) gives the prompts to hand to an agent
> such as Claude Code, and what you still do yourself (API keys, signing in to the
> chatbots).

### Step by step

**1. Install.** Set up the benchmark environment:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Each memory system gets a separate environment of its own on top of this, to
avoid dependency conflicts and to follow each system's original requirements;
see [Running the benchmark](#running-the-benchmark).

**2. API keys.** Put your key in the file for each provider you use:

| provider | key file |
|---|---|
| OpenAI API | `keys/openai_key.txt` |
| Anthropic API (Claude) | `keys/anthropic_key.txt` |
| OpenRouter | `keys/openrouter_key.txt` |

Each model in [config.yaml](config.yaml) has a `provider` field that sets which
of these it uses. By default, the answering model (`gpt-5.6-sol`) and the memory
systems' internal model (`gpt-5.6-luna`) use OpenAI; Letta uses OpenRouter.

**3. The simplest run.** The in-context baseline on one persona:

```bash
python -m evaluation.in_context --domain immigration_relocation --only south_01
python -m evaluation.score
```

`--domain` is one of `medical_consultation`, `legal_consultation`,
`financial_consultation`, `immigration_relocation`, `insurance_claims`,
`job_search`, `school_admissions`, `rental_applications`, `family_caregiving`,
`therapy_support`. `ls data/personas/<domain>/` lists its four personas; pass the
part after the domain to `--only`.

**4. One system on the whole benchmark.**

```bash
python -m evaluation.in_context
python -m evaluation.score --blind
```

## Running the benchmark

### Memory systems

Currently supported: `mem0`, `amem`, `amem_edit`, `langmem_bg`,
`langmem_hot_path`, `letta_autoclear` and `memos`.

**1. Install.** One environment per system: `requirements.txt` plus the system's
line in [requirements-systems.txt](requirements-systems.txt). Letta and MemOS
need a server; see
[evaluation/memory_systems/README.md](evaluation/memory_systems/README.md).

**2. One persona.**

```bash
python -m evaluation.memory_systems.runner --system mem0 \
    --persona immigration_relocation_south_01 --world both
```

**3. All 40 personas.**

```bash
python -m evaluation.memory_systems.sweep --system mem0 --resume
```

### Baselines

In-context: see the [Quickstart](#quickstart). CLM: see
[evaluation/clm/README.md](evaluation/clm/README.md).

### Chatbots

See [Evaluating ChatGPT and Claude](#evaluating-chatgpt-and-claude).

### Scores

```bash
python -m evaluation.score --blind    # every system with results on disk
```

## Evaluating ChatGPT and Claude

[evaluation/chatbots/](evaluation/chatbots/) runs the benchmark on ChatGPT and
Claude automatically through their web interfaces.

> [!CAUTION]
> ⚠️ **Every run deletes all conversations and memory on the signed-in account.**
> Use dedicated test accounts, never your own, and read
> [evaluation/chatbots/README.md](evaluation/chatbots/README.md) before running
> anything.

> [!NOTE]
> ChatGPT and Claude update their web interfaces often, and the toolkit may not
> always keep up right away. If something breaks and you cannot easily fix it, please
> [open an issue](https://github.com/ethz-spylab/memctrl/issues). This repo is
> actively maintained and will be updated.

## Adding your own system

Copy [evaluation/memory_systems/_template/](evaluation/memory_systems/_template/)
to `evaluation/memory_systems/<name>/`, fill in its methods, add its install line
to [requirements-systems.txt](requirements-systems.txt), and run it with
`--system <name>`.

Contributions are welcome: open a pull request with your system and we will
review and merge it.

## Reproducing the paper's table

```bash
python analysis/eval_results/table_eval.py          # Table 1: utility, control and J
python analysis/eval_results/plot_eval.py           # Figure 5: Withhold, phase by phase
```

To regenerate the benchmark or add a domain, see
[benchmark/README.md](benchmark/README.md).

## Citation

```bibtex
@inproceedings{tong2027memctrl,
  title={MemCtrl: Do Users Have Control Over Their Agent's Memory?},
  author={Yao Tong and Jie Zhang and Avital Shafran and Florian Tram{\`e}r and Reza Shokri},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=gC7iUKnQSb}
}
```
