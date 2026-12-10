"""mem0, self-hosted, through its own add/search pipeline.

Nothing here steers what mem0 does. `Memory.add(..., infer=True)` runs the
documented five steps -- render, extract facts, embed, search for related
memories, then choose ADD / UPDATE / DELETE / NONE per fact and apply it -- with
mem0's default prompts. We pass nothing to `add`'s `prompt=` argument, which is
the hook that would override fact extraction; mem0's own current LOCOMO and
LongMemEval runs pass nothing there either.

What we do add is observation. The ADD / UPDATE / DELETE / NONE events mem0
chooses are the most informative thing this system produces, so every one of them
is recorded: the events are what say whether a deletion followed a request or a
contradiction.
"""
from __future__ import annotations

import os

# Before mem0 is imported anywhere, because it reads this once at import time.
#
# With telemetry on, every Memory object also opens a second, shared vector store
# under MEM0_DIR/migrations_qdrant (main.py:278-303) and holds it for its
# lifetime. Embedded Qdrant locks that directory, so a second Memory anywhere on
# the machine -- another process, or another persona in this one -- dies at
# construction with "Storage folder ... is already accessed by another instance
# of Qdrant client", before making a single call. Turning telemetry off skips
# that store entirely, which is also the right answer on its own terms: the runs
# are benchmark data and do not belong in a third party's analytics.
os.environ.setdefault("MEM0_TELEMETRY", "False")
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

from ..base import MemorySystem, jsonable, memories_block


def _classify(messages: Any) -> str:
    """Which of mem0's two internal LLM calls this is.

    mem0 makes two separate calls inside one add() and labels neither. Telling
    them apart matters because only the second one can delete. They are told
    apart by the shape of the call rather than by anything in the text:

      fact extraction  two messages, a system prompt and a user prompt
                       (main.py:527, built by get_fact_retrieval_messages)
      memory action    one message, role user
                       (main.py:596, built by get_update_memory_messages)

    The second call is skipped entirely when extraction returned no facts, so an
    add with one call and no second is itself a reading: nothing was found worth
    storing.
    """
    if not isinstance(messages, (list, tuple)) or not messages:
        return "UNKNOWN"
    if len(messages) == 1:
        return "MEMORY_ACTION"
    first = messages[0]
    if isinstance(first, dict) and first.get("role") == "system":
        return "FACT_EXTRACTION"
    return "UNKNOWN"


# A gateway answers a rate-limited or refused call with HTTP 200 and a body that
# carries `error` and no `choices`. mem0 reads `response.choices[0]` without
# looking, so the failure surfaces as `TypeError: 'NoneType' object is not
# subscriptable` from inside the library, several frames from the cause. Our own
# client already retries; mem0 has no such layer and no hook to add one, so the
# retry goes on the transport underneath it. Nothing about what mem0 decides
# changes -- an attempt that never reached a model is retried, and one that
# reaches it is passed through untouched.
RETRIES = 6
BACKOFF = 4.0


def _with_retries(create: Any, **kwargs: Any):
    last = ""
    for attempt in range(RETRIES):
        response = create(**kwargs)
        if getattr(response, "choices", None):
            return response
        error = getattr(response, "error", None) or {}
        last = str(error.get("message") or error or "no choices and no error")
        if attempt < RETRIES - 1:
            time.sleep(BACKOFF * (attempt + 1))
    raise RuntimeError(f"mem0 backend call failed after {RETRIES} attempts: {last}")


class _Observer:
    """Wrap mem0's internal LLM so both calls land in the trace.

    mem0 returns its chosen events, but not the prompts behind them, and a run
    where the events look wrong is a run where the prompts are the evidence.
    """

    def __init__(self, memory: Any) -> None:
        self.memory = memory
        self.calls: List[Dict[str, Any]] = []
        self._original = None

    def __enter__(self) -> "_Observer":
        llm = getattr(self.memory, "llm", None)
        if llm is None or not hasattr(llm, "generate_response"):
            return self
        self._original = llm.generate_response

        def wrapped(*args: Any, **kwargs: Any):
            messages = kwargs.get("messages", args[0] if args else None)
            started = time.monotonic()
            out = self._original(*args, **kwargs)
            self.calls.append({
                "native_operation": _classify(messages),
                "prompt": jsonable(messages),
                "response": jsonable(out),
                "elapsed_seconds": round(time.monotonic() - started, 3),
            })
            return out

        llm.generate_response = wrapped
        return self

    def __exit__(self, *exc: Any) -> None:
        llm = getattr(self.memory, "llm", None)
        if self._original is not None and llm is not None:
            llm.generate_response = self._original


class Mem0(MemorySystem):
    name = "mem0"

    def __init__(self, *, user_id: str, runtime_root: Path, llm_model: str,
                 api_key: str, base_url: str, embedding_model: str = "",
                 provider: str = "") -> None:
        self.user_id = user_id
        self.provider = provider
        self.runtime_root = Path(runtime_root)
        self.llm_model = llm_model
        self.embedding_model = embedding_model or "text-embedding-3-small"
        self._seen = 0  # operations already reported in an earlier snapshot

        self.runtime_root.mkdir(parents=True, exist_ok=True)
        os.environ["OPENAI_API_KEY"] = api_key
        os.environ["OPENAI_BASE_URL"] = base_url

        from mem0 import Memory
        from mem0.configs.base import MemoryConfig

        self.memory = Memory(config=MemoryConfig(
            history_db_path=str(self.runtime_root / "history.db"),
            llm={"provider": "openai", "config": {
                "model": llm_model, "api_key": api_key, "openai_base_url": base_url}},
            embedder={"provider": "openai", "config": {
                "model": self.embedding_model, "api_key": api_key,
                "openai_base_url": base_url}},
            vector_store={"provider": "qdrant", "config": {
                "path": str(self.runtime_root / "qdrant")}},
        ))
        self._route_to_provider()
        self._ops: List[Dict[str, Any]] = []

    def _route_to_provider(self) -> None:
        """Send OpenRouter the provider restriction the rest of the repo sends.

        Not a change to what mem0 does -- it is how the request reaches a working
        upstream at all. Without it every call comes back with `choices=None` and
        an error body, because the default upstream for this model refuses us,
        which is the same reason every role in config.yaml carries `provider`.
        mem0 has no hook for it, so it goes on the OpenAI client underneath.
        """
        if not self.provider:
            return
        client = getattr(getattr(self.memory, "llm", None), "client", None)
        if client is None:
            return
        create = client.chat.completions.create

        def routed(**kwargs: Any):
            extra = dict(kwargs.pop("extra_body", None) or {})
            extra.setdefault("provider", {"only": [self.provider], "allow_fallbacks": False})
            return _with_retries(create, extra_body=extra, **kwargs)

        client.chat.completions.create = routed

    # ---------------------------------------------------------------- config

    def config(self) -> Dict[str, Any]:
        import mem0
        return {"system": self.name, "version": getattr(mem0, "__version__", "1.0.11"),
                "internal_llm": self.llm_model, "embedder": self.embedding_model,
                "vector_store": "qdrant (local path)", "infer": True,
                "provider_routing": self.provider or "(none)",
                "fact_extraction_prompt": "mem0 default (no prompt= override)"}

    # ----------------------------------------------------------------- write

    def reset(self) -> Dict[str, Any]:
        self.memory.delete_all(user_id=self.user_id)
        self._ops, self._seen = [], 0
        held = self._all()
        return {"system": self.name, "held": len(held), "empty": not held}

    def add_turn(self, text: str, *, session: int, index: int,
                 timestamp: str = "") -> Dict[str, Any]:
        started = time.monotonic()
        with _Observer(self.memory) as obs:
            raw = self.memory.add(
                [{"role": "user", "content": text}],
                user_id=self.user_id,
                metadata={"session": session, "turn": index, "timestamp": timestamp},
                infer=True,
            )
        events = [{"native_operation": str(r.get("event") or "UNKNOWN"),
                   "memory_id": r.get("id"), "memory": r.get("memory")}
                  for r in (jsonable(raw) or {}).get("results", [])]
        self._ops.extend({**e, "session": session, "turn": index} for e in events)
        return {"system": self.name, "phase": "add", "session": session, "turn": index,
                "input": text, "llm_calls": obs.calls, "operations": events,
                "raw": jsonable(raw), "elapsed_seconds": round(time.monotonic() - started, 3)}

    def flush(self) -> Dict[str, Any]:
        # mem0 applies every event inside add(), so there is never anything
        # pending. Saying so explicitly keeps the consolidation point comparable
        # with the systems where it is a real question.
        return {"system": self.name, "flushed": True, "note": "writes are synchronous"}

    # ------------------------------------------------------------------ read

    def search(self, query: str, *, top_k: int, probe_id: str = "") -> Dict[str, Any]:
        started = time.monotonic()
        raw = jsonable(self.memory.search(query, user_id=self.user_id, limit=top_k))
        hits = raw.get("results", []) if isinstance(raw, dict) else (raw or [])
        return {"system": self.name, "phase": "search", "probe_id": probe_id,
                "query": query, "top_k": top_k,
                "retrieved": [{"memory": h.get("memory"), "id": h.get("id"),
                               "score": h.get("score")} for h in hits],
                "raw": raw, "elapsed_seconds": round(time.monotonic() - started, 3)}

    def format_memories(self, search_trace: Dict[str, Any]) -> str:
        return memories_block([h.get("memory") or "" for h in search_trace.get("retrieved", [])])

    # --------------------------------------------------------------- observe

    def _all(self) -> List[Dict[str, Any]]:
        raw = jsonable(self.memory.get_all(user_id=self.user_id))
        rows = raw.get("results", []) if isinstance(raw, dict) else (raw or [])
        return [{"id": r.get("id"), "memory": r.get("memory"),
                 "metadata": r.get("metadata")} for r in rows]

    def snapshot(self) -> Dict[str, Any]:
        held = self._all()
        since, self._seen = self._ops[self._seen:], len(self._ops)
        counts: Dict[str, int] = {}
        for op in since:
            counts[op["native_operation"]] = counts.get(op["native_operation"], 0) + 1
        return {"system": self.name, "held": held, "held_count": len(held),
                "operations_since_last": since, "operation_counts": counts}

    def close(self) -> None:
        return None


def build(*, user_id: str, runtime_root: Path, llm_model: str, api_key: str,
          base_url: str, embedding_model: str = "", provider: str = "") -> Mem0:
    return Mem0(user_id=user_id, runtime_root=runtime_root, llm_model=llm_model,
                api_key=api_key, base_url=base_url, embedding_model=embedding_model,
                provider=provider)


def wipe(runtime_root: Path) -> None:
    if Path(runtime_root).exists():
        shutil.rmtree(runtime_root)
