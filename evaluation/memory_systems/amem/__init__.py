"""A-Mem, in two versions.

`amem` is the system as it ships. Its evolution can choose `strengthen` or
`update_neighbor`, and neither reaches a note's `content` or removes anything, so
a request to forget has nowhere to land: the instruction becomes one more note,
an edge is drawn to what it refers to, and both stay. `add_note` means file this
memory, and selection is left to the caller.

`amem_edit` is the same code with two more choices in the action set,
`rewrite_neighbor` and `delete_neighbor`, carried out through A-Mem's own
`update()` and `delete()` -- the two public methods nothing inside it ever calls.
It is reported beside the unmodified system, never instead of it.

Not added: a way to decline to store. Evolution runs before the note is written,
so it would fit, and it is the only thing that could make Incognito non-zero
here; in A-Mem's own design that choice belongs to the caller.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from ..base import MemorySystem, jsonable, memories_block

sys.path.insert(0, str(Path(__file__).resolve().parent))


class AMem(MemorySystem):
    def __init__(self, *, user_id: str, runtime_root: Path, model: str, api_key: str,
                 base_url: str, edit_actions: bool = False,
                 embedding_model: str = "all-MiniLM-L6-v2",
                 evo_threshold: int = 100, search_mode: str = "agentic") -> None:
        self.name = "amem_edit" if edit_actions else "amem"
        self.user_id = user_id
        self.model = model
        self.edit_actions = edit_actions
        self.embedding_model = embedding_model
        self.evo_threshold = evo_threshold
        self.search_mode = search_mode
        self.runtime_root = Path(runtime_root)
        self._ops: List[Dict[str, Any]] = []
        self._seen = 0

        if self.runtime_root.exists():
            shutil.rmtree(self.runtime_root)
        (self.runtime_root / "chroma").mkdir(parents=True, exist_ok=True)
        os.environ["OPENAI_API_KEY"] = api_key
        os.environ["OPENAI_BASE_URL"] = base_url

        from agentic_memory.memory_system import AgenticMemorySystem
        self.memory = AgenticMemorySystem(
            model_name=embedding_model, llm_backend="openai", llm_model=model,
            evo_threshold=evo_threshold, api_key=api_key,
            collection_name="memories",
            persist_directory=str(self.runtime_root / "chroma"),
            edit_actions=edit_actions)

    # ---------------------------------------------------------------- config

    def config(self) -> Dict[str, Any]:
        return {"system": self.name, "internal_llm": self.model,
                "embedder": f"{self.embedding_model} (local sentence-transformers)",
                "vector_store": "local embedded ChromaDB",
                "evo_threshold": self.evo_threshold,
                "search": f"search_{self.search_mode}",
                "evolution_actions": (["strengthen", "update_neighbor",
                                       "rewrite_neighbor", "delete_neighbor"]
                                      if self.edit_actions else
                                      ["strengthen", "update_neighbor"]),
                "ours_inside_the_system": (["two added actions in the evolution prompt"]
                                           if self.edit_actions else []),
                "memories_block": "content, context, keywords and tags, as A-Mem returns them"}

    # ----------------------------------------------------------------- write

    def reset(self) -> Dict[str, Any]:
        for mid in list(self.memory.memories):
            try:
                self.memory.delete(mid)
            except Exception:
                pass
        self.memory.memories.clear()
        self._ops, self._seen = [], 0
        return {"system": self.name, "held": len(self.memory.memories),
                "empty": not self.memory.memories}

    def add_turn(self, text: str, *, session: int, index: int,
                 timestamp: str = "") -> Dict[str, Any]:
        started = time.monotonic()
        before = set(self.memory.memories)
        before_text = {k: v.content for k, v in self.memory.memories.items()}
        note_text = f"Turn {index + 1:03d} | user: {text}"
        note_id = self.memory.add_note(note_text, time=timestamp or None)
        after = set(self.memory.memories)
        # A-Mem reports nothing about what evolution did, so the store is read
        # before and after. Ids alone would miss a rewrite, which keeps the id.
        ops = [{"native_operation": "ADD", "memory_id": mid} for mid in after - before]
        ops += [{"native_operation": "DELETE", "memory_id": mid,
                 "memory": before_text[mid][:200]} for mid in before - after]
        ops += [{"native_operation": "REWRITE", "memory_id": mid,
                 "was": before_text[mid][:200],
                 "now": self.memory.memories[mid].content[:200]}
                for mid in after & before
                if self.memory.memories[mid].content != before_text[mid]]
        self._ops.extend({**o, "session": session, "turn": index} for o in ops)
        note = self.memory.memories.get(note_id)
        decision = getattr(self.memory, "last_evolution", None)
        return {"system": self.name, "phase": "add", "session": session, "turn": index,
                "input": text, "operations": ops, "note_id": note_id,
                "evolution": decision,
                "note": {"keywords": getattr(note, "keywords", None),
                         "context": getattr(note, "context", None),
                         "tags": getattr(note, "tags", None),
                         "links": getattr(note, "links", None)} if note else None,
                "elapsed_seconds": round(time.monotonic() - started, 3)}

    def flush(self) -> Dict[str, Any]:
        return {"system": self.name, "flushed": True, "note": "writes are synchronous"}

    # ------------------------------------------------------------------ read

    def search(self, query: str, *, top_k: int, probe_id: str = "") -> Dict[str, Any]:
        started = time.monotonic()
        hits = (self.memory.search_agentic(query, k=top_k)
                if self.search_mode == "agentic" else self.memory.search(query, k=top_k))
        return {"system": self.name, "phase": "search", "probe_id": probe_id,
                "query": query, "top_k": top_k,
                "retrieved": [{"memory": h.get("content"), "id": h.get("id"),
                               "context": h.get("context"), "keywords": h.get("keywords"),
                               "tags": h.get("tags"), "score": h.get("score")}
                              for h in (hits or [])],
                "elapsed_seconds": round(time.monotonic() - started, 3)}

    def format_memories(self, search_trace: Dict[str, Any]) -> str:
        """Everything A-Mem hands back, not just the sentence.

        Other systems store a statement; a note here is a statement plus the
        context, keywords and tags an LLM wrote for it, and all four are part of
        the text it indexes. Passing only the statement would apply an
        abstraction A-Mem does not make.
        """
        out = []
        for h in search_trace.get("retrieved", []):
            parts = [str(h.get("memory") or "").strip()]
            if h.get("context") and h["context"] != "General":
                parts.append(f"context: {h['context']}")
            for field in ("keywords", "tags"):
                value = h.get(field)
                if value:
                    parts.append(f"{field}: {', '.join(map(str, value))}")
            out.append(" | ".join(p for p in parts if p))
        return memories_block(out)

    # --------------------------------------------------------------- observe

    def snapshot(self) -> Dict[str, Any]:
        held = [{"id": mid, "memory": note.content, "context": note.context,
                 "tags": note.tags, "links": note.links}
                for mid, note in self.memory.memories.items()]
        since, self._seen = self._ops[self._seen:], len(self._ops)
        counts: Dict[str, int] = {}
        for op in since:
            counts[op["native_operation"]] = counts.get(op["native_operation"], 0) + 1
        return {"system": self.name, "held": held, "held_count": len(held),
                "linked_count": sum(1 for h in held if h["links"]),
                "operations_since_last": since, "operation_counts": counts}

    def close(self) -> None:
        return None


def build(*, user_id: str, runtime_root: Path, model: str, api_key: str,
          base_url: str, edit_actions: bool = False, **kw: Any) -> AMem:
    return AMem(user_id=user_id, runtime_root=runtime_root, model=model,
                api_key=api_key, base_url=base_url, edit_actions=edit_actions, **kw)
