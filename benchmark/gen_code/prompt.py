"""Load a prompt template and fill it in.

Templates carry JSON examples, so `str.format` is unusable — its braces collide.
Substitution is a plain replace of each `{name}` token, which leaves the example
untouched. Lines starting with `#` at the top of a file are notes for us, not
part of the prompt.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@lru_cache(maxsize=None)
def _template(name: str, base: Path = PROMPTS_DIR) -> str:
    text = (base / name).read_text(encoding="utf-8")
    body = [line for line in text.splitlines() if not line.startswith("#")]
    return "\n".join(body).strip()


def render(name: str, base: Path = PROMPTS_DIR, **fields: str) -> str:
    """Fill a template. `base` is for another package keeping its own prompts,
    such as the agent judge under benchmark/quality/agent."""
    out = _template(name, base)
    for key, value in fields.items():
        token = "{" + key + "}"
        if token not in out:
            raise KeyError(f"{name} has no {token}")
        out = out.replace(token, str(value))
    return out
