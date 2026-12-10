"""Load config.yaml and resolve per-role API settings.

Each entry under `models` carries its own `url` and `key_file`; empty means fall
back to the top-level `api` block. An entry may also name a `provider`, which
OpenRouter reads as the only upstream it is allowed to route that model to. Bucket quotas are derived from
`personas_total`, never written down, so they cannot drift from it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config.yaml"


@dataclass(frozen=True)
class Model:
    """One model role, with its API endpoint already resolved."""

    role: str
    model: str
    url: str
    key: str
    provider: str = ""
    # Passed as `reasoning_effort` where the model takes one. Empty leaves the
    # endpoint's default; a run can still override it on the client.
    reasoning_effort: str = ""
    # Same model at a second endpoint, tried only once the first has failed every
    # retry. Empty when the config declares no fallback.
    fallback_url: str = ""
    fallback_key: str = ""

    @property
    def fallback_model(self) -> str:
        """The id this model goes by at the fallback endpoint.

        OpenRouter namespaces a model by its vendor and the vendor's own API does
        not, so the prefix comes off and nothing else changes.
        """
        return self.model.split("/", 1)[-1].split(":", 1)[0]


@dataclass(frozen=True)
class Generation:
    personas_total: int
    sessions_per_persona: tuple[int, int]
    max_subtasks_per_task: int
    turns_per_subtask: tuple[int, int]
    targets_per_session: int
    persona_pool: Path
    max_concurrency: int
    requests_per_minute: int
    age_bands: List[str]
    regions: List[str]

    @property
    def age_band_quota(self) -> int:
        return math.ceil(self.personas_total / len(self.age_bands))

    @property
    def region_quota(self) -> int:
        return math.ceil(self.personas_total / len(self.regions))


PLACEHOLDER = "PLACEHOLDER"


class MissingKey(RuntimeError):
    pass


def _read_key(key_file: str) -> str:
    path = Path(key_file)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise MissingKey(f"key file not found: {path}")
    key = path.read_text(encoding="utf-8").strip()
    if not key or key.startswith(PLACEHOLDER):
        raise MissingKey(f"{path} still holds the placeholder; put a real API key "
                         f"there before running anything that calls a model")
    return key


def _fallback_key(key_file: str) -> str:
    """The fallback is optional: a placeholder there switches it off rather than
    stopping a run whose own endpoint has a real key."""
    try:
        return _read_key(key_file)
    except MissingKey:
        return ""


def _resolve(role: str, entry: Dict[str, Any], api: Dict[str, Any],
             fallback: Dict[str, Any] | None = None) -> Model:
    model = str(entry.get("model") or "").strip()
    if not model:
        raise ValueError(f"models.{role}.model is empty — fill it in {CONFIG_PATH}")
    url = str(entry.get("url") or "").strip() or str(api["url"]).strip()
    key_file = str(entry.get("key_file") or "").strip() or str(api["key_file"]).strip()
    provider = str(entry.get("provider") or api.get("provider") or "").strip()
    # `fallback: false` on an entry turns the fallback off for that role, e.g. for
    # a model the fallback endpoint does not serve.
    fb = (fallback or {}) if entry.get("fallback", True) else {}
    fallback_url = str(fb.get("url") or "").strip()
    fallback_key = _fallback_key(str(fb["key_file"]).strip()) if fallback_url else ""
    if not fallback_key:
        fallback_url = ""
    return Model(role=role, model=model, url=url, key=_read_key(key_file),
                 provider=provider,
                 reasoning_effort=str(entry.get("reasoning_effort") or "").strip(),
                 fallback_url=fallback_url, fallback_key=fallback_key)


@lru_cache(maxsize=1)
def _raw() -> Dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def model(role: str) -> Model:
    """Resolve one role. Raises if the role is unset, so a missing model id is
    caught at startup rather than mid-run."""
    raw = _raw()
    entry = raw["models"].get(role)
    if entry is None:
        raise KeyError(f"no models.{role} in {CONFIG_PATH}")
    return _resolve(role, entry, raw["api"], raw.get("fallback"))


def generation() -> Generation:
    g = _raw()["generation"]
    pool = Path(g["persona_pool"])
    return Generation(
        personas_total=int(g["personas_total"]),
        sessions_per_persona=tuple(g["sessions_per_persona"]),
        max_subtasks_per_task=int(g["max_subtasks_per_task"]),
        turns_per_subtask=tuple(g["turns_per_subtask"]),
        targets_per_session=int(g["targets_per_session"]),
        persona_pool=pool if pool.is_absolute() else REPO_ROOT / pool,
        max_concurrency=int(g.get("max_concurrency", 4)),
        requests_per_minute=int(g.get("requests_per_minute", 60)),
        age_bands=list(g["age_bands"]),
        regions=list(g["regions"]),
    )


@dataclass(frozen=True)
class AgentJudge:
    """Call limits for the quality-check judge. Its model and endpoint are the
    `agent_judge` entry under `models`, resolved like any other role."""
    model: str
    concurrency: int
    timeout_s: int


def agent_judge() -> AgentJudge:
    j = _raw().get("agent_judge") or {}
    entry = _raw()["models"].get("agent_judge") or {}
    return AgentJudge(
        model=str(entry.get("model") or "anthropic/claude-sonnet-5"),
        concurrency=int(j.get("concurrency", 4)),
        timeout_s=int(j.get("timeout_s", 180)),
    )


if __name__ == "__main__":
    g = generation()
    print(f"personas {g.personas_total}, sessions {g.sessions_per_persona}, "
          f"<={g.max_subtasks_per_task} subtasks, {g.turns_per_subtask} turns each")
    print(f"quotas: {g.age_band_quota} per age band, {g.region_quota} per region")
    for role in ("persona", "conversation", "mcq"):
        m = model(role)
        print(f"{role:14s} {m.model}  @ {m.url}  key {m.key[:10]}...")
