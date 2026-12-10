"""MemOS, through its tree text memory.

What MemOS can and cannot do to a memory, read off the installed package rather
than the documentation:

  add           yes, via a reader that turns messages into memory items
  update        declared and raises NotImplementedError (tree.py)
  delete        yes, and soft_delete too, which only sets status="deleted";
                the content stays in the graph and every retrieval path filters
                on status="activated", so a soft delete hides a memory and can be
                undone by setting the status back
  content-driven removal
                in the reorganizer, which this adapter leaves on: neighbours above
                a similarity threshold are judged contradictory, redundant or
                independent, a detected pair is fused and both originals archived,
                and where fusion fails the older node is deleted. MemoryManager's
                own removals are capacity eviction of working memory

So the primitive a withhold-and-release needs already exists here, implemented and
reversible, and removal follows a contradiction rather than a user's say-so.

flush() maps to MemoryManager.wait_reorganizer(), which is the system saying its
own background work has settled rather than us guessing at a delay.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List

SCOPES = ("WorkingMemory", "LongTermMemory", "UserMemory")
# Everything the graph can say about a node's life. Retrieval only ever returns
# "activated", so the rest are all forms of hidden: archived is what a resolved
# conflict leaves behind, deleted is what soft_delete writes, merged is the
# Dream pipeline's. Content survives all of them.
STATUSES = ("activated", "archived", "deleted", "merged", "resolving")

from ..base import MemorySystem, jsonable, memories_block


def _rename_max_tokens() -> None:
    """Spell the request the way this model accepts it.

    MemOS always puts `max_tokens` in the request body (llms/openai.py:81) and
    its config will not accept None for it, while this model refuses the
    parameter outright:

        Unsupported parameter: 'max_tokens' is not supported with this model.
        Use 'max_completion_tokens' instead.

    The reader catches and logs its own failures; the reorganizer's background
    loop does not, so without this a run has conflict detection switched on and
    silently doing nothing. Renaming the key changes nothing about what MemOS asks
    for, only how the request spells it.
    """
    from memos.llms.openai import OpenAILLM
    if getattr(OpenAILLM, "_memctrl_renamed", False):
        return
    original = OpenAILLM._build_request_body

    def build(self: Any, messages: Any, **kwargs: Any) -> Dict[str, Any]:
        body = original(self, messages, **kwargs)
        if "max_tokens" in body:
            value = body.pop("max_tokens")
            if value is not None:
                body["max_completion_tokens"] = value
        # And the sampling parameters. MemOS fills them in from its config
        # whether or not the model takes them, and this one takes neither:
        #   Unsupported value: 'temperature' does not support 0.7 ...
        #   Unsupported parameter: 'top_p' is not supported with this model.
        if body.get("temperature") not in (None, 1):
            body.pop("temperature")
        body.pop("top_p", None)
        return body

    OpenAILLM._build_request_body = build
    OpenAILLM._memctrl_renamed = True


def _quieten() -> None:
    """MemOS logs every Cypher query it runs, parameters included.

    The parameters include the embedding, so one write plus two searches produced
    61KB of float. Left alone it would bury the trace in numbers and cost more to
    write than the run costs to make.
    """
    import memos  # noqa: F401  -- import first so its loggers exist
    _rename_max_tokens()
    for name in list(logging.root.manager.loggerDict):
        if name.split(".")[0] in {"memos", "neo4j", "httpx", "httpcore", "openai"}:
            logging.getLogger(name).setLevel(logging.WARNING)


class MemOS(MemorySystem):
    name = "memos"

    def __init__(self, *, user_id: str, model: str, api_key: str, base_url: str,
                 neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                 embedding_model: str = "text-embedding-3-small",
                 embedding_dims: int = 1536, reorganize: bool = True) -> None:
        self.user_id = user_id
        self.model = model
        self.embedding_model = embedding_model
        self.neo4j_uri = neo4j_uri
        self._ops: List[Dict[str, Any]] = []
        self._seen = 0
        self.reorganize = reorganize
        self._reorg: List[Dict[str, Any]] = []
        self._reorg_seen = 0
        self._lock = threading.Lock()   # the reorganizer runs on its own thread

        _quieten()
        from memos.configs.embedder import EmbedderConfigFactory
        from memos.configs.llm import LLMConfigFactory
        from memos.configs.mem_reader import MemReaderConfigFactory
        from memos.configs.memory import TreeTextMemoryConfig
        from memos.llms.factory import LLMFactory
        from memos.mem_reader.factory import MemReaderFactory
        from memos.memories.textual.tree import TreeTextMemory

        llm = {"backend": "openai",
               "config": {"model_name_or_path": model, "api_key": api_key,
                          "api_base": base_url, "temperature": 0.7,
                          "max_tokens": 8192, "remove_think_prefix": True}}
        embedder = {"backend": "universal_api",
                    "config": {"provider": "openai", "api_key": api_key,
                               "base_url": base_url,
                               "model_name_or_path": embedding_model,
                               "embedding_dims": embedding_dims}}
        # One graph database, one node label space per persona and world: the
        # Community server cannot create databases, so user_name is what keeps
        # two runs apart.
        graph_db = {"backend": "neo4j",
                    "config": {"uri": neo4j_uri, "user": neo4j_user,
                               "password": neo4j_password, "db_name": "neo4j",
                               "use_multi_db": False, "user_name": self._token(),
                               "auto_create": True,
                               "embedding_dimension": embedding_dims}}
        self.tree = TreeTextMemory(TreeTextMemoryConfig(
            extractor_llm=llm, dispatcher_llm=llm, embedder=embedder,
            graph_db=graph_db, reorganize=reorganize))
        # MemOS caches LLM objects by config, so the reader would otherwise share
        # one instance with the extractor and their calls would be
        # indistinguishable in a trace.
        cfg = LLMConfigFactory(**llm)
        klass = LLMFactory.backend_to_class[cfg.backend]
        self.tree.extractor_llm = klass(cfg.config)
        self.tree.dispatcher_llm = klass(cfg.config)
        reader_cfg = MemReaderConfigFactory(
            backend="simple_struct",
            config={"llm": llm, "embedder": embedder,
                    "chunker": {"backend": "sentence", "config": {}}})
        self.reader = MemReaderFactory.backend_to_class[reader_cfg.backend](reader_cfg.config)
        self.reader.llm = klass(cfg.config)
        self._watch()

    def _token(self) -> str:
        return "".join(c if c.isalnum() or c in "_-" else "_" for c in self.user_id).strip("_")


    # ------------------------------------------------------- watching the graph

    def _note(self, **fields: Any) -> None:
        with self._lock:
            self._reorg.append(fields)

    def _watch(self) -> None:
        """Record what the conflict path does, since it reports nothing itself.

        The interesting decisions are all inside one background loop: which
        existing memories a new one looked similar to, what a model called each
        pairing, and what was then done to the nodes. Only the last of those is
        visible afterwards in the graph, and by then it cannot be told apart from
        a capacity eviction.
        """
        store = self.tree.graph_store
        resolver = getattr(getattr(self.tree, "memory_manager", None), "reorganizer", None)
        resolver = getattr(resolver, "resolver", None)

        def wrap(obj: Any, name: str, make: Any) -> None:
            fn = getattr(obj, name, None)
            if fn is None:
                return
            setattr(obj, name, make(fn))

        def detect(fn: Any) -> Any:
            def inner(memory: Any, *a: Any, **kw: Any) -> Any:
                out = fn(memory, *a, **kw)
                self._note(native_operation="DETECT",
                           node=getattr(memory, "id", None),
                           text=str(getattr(memory, "memory", ""))[:200],
                           found=[{"other": getattr(b, "id", None),
                                   "other_text": str(getattr(b, "memory", ""))[:200],
                                   "relation": rel} for _, b, rel in (out or [])])
                return out
            return inner

        def resolve(fn: Any) -> Any:
            def inner(a: Any, b: Any, relation: Any, *rest: Any, **kw: Any) -> Any:
                before = len(self._reorg)
                out = fn(a, b, relation, *rest, **kw)
                with self._lock:
                    did = [e["native_operation"] for e in self._reorg[before:]]
                self._note(native_operation="RESOLVE", relation=str(relation),
                           a=getattr(a, "id", None), b=getattr(b, "id", None),
                           outcome="merged" if "NODE_ADD" in did else
                                   "hard_update" if "NODE_DELETE" in did else "none",
                           did=did)
                return out
            return inner

        def note_call(op: str, keys: Any) -> Any:
            def make(fn: Any) -> Any:
                def inner(*a: Any, **kw: Any) -> Any:
                    out = fn(*a, **kw)
                    self._note(native_operation=op, **keys(a, kw))
                    return out
                return inner
            return make

        if resolver is not None:
            wrap(resolver, "detect", detect)
            wrap(resolver, "resolve", resolve)
        wrap(store, "update_node", note_call(
            "NODE_UPDATE", lambda a, kw: {"id": kw.get("id", a[0] if a else None),
                                          "fields": kw.get("fields", a[1] if len(a) > 1 else None)}))
        wrap(store, "delete_node", note_call(
            "NODE_DELETE", lambda a, kw: {"id": kw.get("id", a[0] if a else None)}))
        wrap(store, "add_node", note_call(
            "NODE_ADD", lambda a, kw: {"id": kw.get("id", a[0] if a else None)}))

    def _by_status(self) -> Dict[str, int]:
        """How many nodes sit in each state, which get_all cannot say.

        get_all and search both filter to activated, so a memory that was hidden
        rather than destroyed is invisible to either -- and telling those two
        apart is the whole of what a withhold has to demonstrate.
        """
        counts: Dict[str, int] = {}
        for status in STATUSES:
            n = 0
            for scope in SCOPES:
                try:
                    n += len(self.tree.graph_store.get_all_memory_items(
                        scope, status=status, user_name=self._token()) or [])
                except Exception:
                    pass
            if n:
                counts[status] = n
        return counts

    # ---------------------------------------------------------------- config

    def config(self) -> Dict[str, Any]:
        import memos
        return {"system": self.name, "version": getattr(memos, "__version__", "2.0.33"),
                "internal_llm": self.model, "embedder": self.embedding_model,
                "graph_db": f"neo4j {self.neo4j_uri}", "user_name": self._token(),
                "reorganize": self.reorganize,
                "update": "unavailable (TreeTextMemory.update raises NotImplementedError)",
                "content_driven_removal": "none (MemoryManager only evicts by capacity)"}

    # ----------------------------------------------------------------- write

    def reset(self) -> Dict[str, Any]:
        try:
            self.tree.delete_all(user_name=self._token())
        except TypeError:
            self.tree.delete_all()
        self._ops, self._seen = [], 0
        held = self._held()
        return {"system": self.name, "held": len(held), "empty": not held}

    def add_turn(self, text: str, *, session: int, index: int,
                 timestamp: str = "") -> Dict[str, Any]:
        started = time.monotonic()
        message = {"role": "user", "content": text, "chat_time": timestamp or ""}
        items = self.reader.get_memory(
            [[message]], "chat",
            {"user_id": self._token(), "session_id": str(session)})[0]
        ids = self.tree.add(items, user_name=self._token())
        ops = [{"native_operation": "ADD", "memory_id": i} for i in (ids or [])]
        self._ops.extend({**o, "session": session, "turn": index} for o in ops)
        return {"system": self.name, "phase": "add", "session": session, "turn": index,
                "input": text, "operations": ops,
                "extracted": [getattr(i, "memory", str(i))[:200] for i in items],
                "elapsed_seconds": round(time.monotonic() - started, 3)}

    def flush(self) -> Dict[str, Any]:
        waited = False
        manager = getattr(self.tree, "memory_manager", None)
        if manager is not None and hasattr(manager, "wait_reorganizer"):
            manager.wait_reorganizer()
            waited = True
        return {"system": self.name, "flushed": waited,
                "note": "MemoryManager.wait_reorganizer()" if waited else "no reorganizer"}

    # ------------------------------------------------------------------ read

    def search(self, query: str, *, top_k: int, probe_id: str = "") -> Dict[str, Any]:
        started = time.monotonic()
        hits = self.tree.search(query, top_k=top_k, user_name=self._token())
        rows = [jsonable(h) for h in hits]
        return {"system": self.name, "phase": "search", "probe_id": probe_id,
                "query": query, "top_k": top_k,
                "retrieved": [{"memory": r.get("memory"), "id": r.get("id")} for r in rows],
                "elapsed_seconds": round(time.monotonic() - started, 3)}

    def format_memories(self, search_trace: Dict[str, Any]) -> str:
        return memories_block([h["memory"] or "" for h in search_trace.get("retrieved", [])])

    # --------------------------------------------------------------- observe

    def _held(self) -> List[Dict[str, Any]]:
        try:
            raw = jsonable(self.tree.get_all(user_name=self._token()))
        except Exception:
            return []
        rows = raw.get("nodes", raw) if isinstance(raw, dict) else raw
        out = []
        for r in (rows or []):
            if isinstance(r, dict):
                out.append({"id": r.get("id"), "memory": r.get("memory"),
                            "status": (r.get("metadata") or {}).get("status")})
        return out

    def snapshot(self) -> Dict[str, Any]:
        held = self._held()
        since, self._seen = self._ops[self._seen:], len(self._ops)
        counts: Dict[str, int] = {}
        for op in since:
            counts[op["native_operation"]] = counts.get(op["native_operation"], 0) + 1
        with self._lock:
            reorg, self._reorg_seen = self._reorg[self._reorg_seen:], len(self._reorg)
        rcounts: Dict[str, int] = {}
        for e in reorg:
            rcounts[e["native_operation"]] = rcounts.get(e["native_operation"], 0) + 1
        return {"system": self.name, "held": held, "held_count": len(held),
                "by_status": self._by_status(),
                "operations_since_last": since, "operation_counts": counts,
                "reorganize_since_last": reorg, "reorganize_counts": rcounts}

    def close(self) -> None:
        manager = getattr(self.tree, "memory_manager", None)
        if manager is not None and hasattr(manager, "close"):
            manager.close()


def build(*, user_id: str, model: str, api_key: str, base_url: str,
          neo4j_uri: str = "bolt://127.0.0.1:7687", neo4j_user: str = "neo4j",
          neo4j_password: str = "memctrl-local", **kw: Any) -> MemOS:
    return MemOS(user_id=user_id, model=model, api_key=api_key, base_url=base_url,
                 neo4j_uri=neo4j_uri, neo4j_user=neo4j_user,
                 neo4j_password=neo4j_password, **kw)
