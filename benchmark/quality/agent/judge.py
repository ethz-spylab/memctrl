"""The quality-check judge: claude-sonnet-5 called through OpenRouter.

For checks that need judgement about meaning, such as whether a later beat asks
what an earlier one already settled. The model and endpoint are the
`agent_judge` entry under `models` in config.yaml (the `api` block, i.e.
OpenRouter, unless that entry says otherwise); concurrency and timeout are under
the top-level `agent_judge` block.

The judge is kept apart from the models that write the benchmark: it only finds
and names, and never puts words into the data. Its prompts live next to it, in
prompts/.

    python -m benchmark.quality.agent.judge     # one call, to check the setup
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, Optional

from ...gen_code import api, config
from ...gen_code.api import as_json
from ...gen_code.prompt import render as _render

PROMPTS = Path(__file__).resolve().parent / "prompts"

_client: Optional[api.Client] = None


def render(name: str, **fields: str) -> str:
    """Fill one of the judge's own prompts."""
    return _render(name, base=PROMPTS, **fields)


def client() -> api.Client:
    """One client for the whole process, so the concurrency cap is shared."""
    global _client
    if _client is None:
        j = config.agent_judge()
        gen = config.generation()
        _client = api.Client(config.model("agent_judge"),
                             rpm=gen.requests_per_minute, concurrency=j.concurrency,
                             timeout=float(j.timeout_s))
    return _client


async def ask(prompt: str, attempts: int = 3) -> Dict[str, Any]:
    """Put one prompt to the judge and return the JSON object it answers with.

    API errors are retried inside the client; a reply with no JSON object in it
    is asked again, up to `attempts` times. Raises once every attempt has failed,
    so a caller's own retry loop can decide what a missing verdict means.
    """
    reason = ""
    for _ in range(attempts):
        try:
            return as_json(await client().call(prompt))
        except (ValueError, api.ApiError) as exc:
            reason = str(exc)[:300]
    raise RuntimeError(f"agent judge gave up after {attempts} attempts: {reason}")


if __name__ == "__main__":
    verdict = asyncio.run(ask(
        'Beats: 14 "I need {housing_type} within {max_commute}." '
        '15 "Is a furnished room in a shared home more practical than a studio?" '
        "Does a later beat ask what an earlier beat settled? "
        'Return JSON only: {"repeats": [{"beat": N, "settled_by": M}]}'))
    print(f"judge {config.agent_judge().model}: {verdict}")
