# CLM baseline

Implementation from Context Language Models (Shao et al.,
[facebookresearch/context-language-models](https://github.com/facebookresearch/context-language-models),
CC BY-NC 4.0). The model reads the whole conversation and can edit its own
context before the probe is asked. The answering model, prompt and parser are the
in-context baseline's.

## How to run

Python 3.12, Docker, and the upstream repository installed at `vendor/clm`:

    git clone https://github.com/facebookresearch/context-language-models vendor/clm
    pip install -r requirements.txt -e vendor/clm
    docker pull python:3.12-slim

Then, from the repository root:

    python -m evaluation.clm.run --plan                  # what would run
    python -m evaluation.clm.run                         # point 1, point 2 and blind
    python -m evaluation.clm.run --domain financial_consultation --only oceania_01
    python -m evaluation.clm.run --condition point2      # one condition alone

For the three conditions and how to run or re-run one, see
[../README.md](../README.md).

Each run uses its own container with no network. Results go to
`results/clm/<tag>/`, and `python -m evaluation.score` reads them as `clm <tag>`.
