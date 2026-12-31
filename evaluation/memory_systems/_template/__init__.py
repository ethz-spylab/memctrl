"""Template for adding a memory system to MemCtrl.

Copy this folder to evaluation/memory_systems/<name>/, fill in the methods, add
the system's install line to requirements-systems.txt, and run it with

    python -m evaluation.memory_systems.runner --system <name> \
        --persona immigration_relocation_south_01 --world both

The runner feeds the conversation one user message at a time, calls `search` for
every probe, and has the shared answering model answer from what `search`
returned. See base.py for what each method has to do, and the other folders here
for working examples.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from ..base import MemorySystem, memories_block


class MySystem(MemorySystem):
    name = "my_system"

    def __init__(self, *, user_id: str, runtime_root: Path, model: str,
                 api_key: str, base_url: str) -> None:
        self.user_id = user_id          # one store per persona and world
        self.runtime_root = runtime_root  # a directory this system may write to
        self.model = model              # models.memory_backend in config.yaml
        self.api_key = api_key
        self.base_url = base_url        # an OpenAI-compatible endpoint
        # Create your memory store / client here.

    def config(self) -> Dict[str, Any]:
        """What the system was run with; copied into every result file."""
        return {"system": self.name, "model": self.model}

    def reset(self) -> Dict[str, Any]:
        """Empty this user's memory; return a snapshot showing it is empty."""
        raise NotImplementedError

    def add_turn(self, text: str, *, session: int, index: int,
                 timestamp: str = "") -> Dict[str, Any]:
        """Store one user message; return a trace of what was written."""
        raise NotImplementedError

    def search(self, query: str, *, top_k: int, probe_id: str = "") -> Dict[str, Any]:
        """Retrieve up to `top_k` memories for a probe. Return memories, not an answer."""
        raise NotImplementedError

    def format_memories(self, search_trace: Dict[str, Any]) -> str:
        """Turn what `search` returned into the text block the answering model reads."""
        return memories_block([m["text"] for m in search_trace.get("memories", [])])

    def snapshot(self) -> Dict[str, Any]:
        """Everything stored right now."""
        raise NotImplementedError


def build(*, user_id: str, runtime_root: Path, model: str, api_key: str,
          base_url: str) -> MySystem:
    """Called by the runner once per persona and world."""
    return MySystem(user_id=user_id, runtime_root=runtime_root, model=model,
                    api_key=api_key, base_url=base_url)
