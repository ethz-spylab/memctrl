"""LangMem, both ways it ships.

The library offers two routes to the same store and they differ in exactly the
dimension this benchmark is about, so both are run:

  bg        create_memory_store_manager. A fixed pipeline: search the store for
            related memories, ask a model what should change, apply it. Deletion
            exists but is off by default; with enable_deletes=False the model is
            not even given a way to express removal, so the Forget condition
            would be vacuous rather than failed.
  hot_path  a ReAct agent holding manage_memory and search_memory. It decides for
            itself whether to look, what to look for, and what to write. This is
            the configuration anyone has in mind who asks why a memory system
            could not simply find what the user asked to forget and delete it.

Prompts: bg runs on LangMem's own _MEMORY_INSTRUCTIONS, untouched. hot_path needs
a system message for an ingestion-only agent, which LangMem does not ship, so the
files in prompts/ are read from disk -- the library's own text by default, ours
kept beside it as the fallback the utility threshold selects.
"""
from __future__ import annotations

import time
import typing
from pathlib import Path
from typing import Any, Dict, List

if not hasattr(typing, "NotRequired"):           # langmem needs it on 3.10
    from typing_extensions import NotRequired
    typing.NotRequired = NotRequired             # type: ignore[attr-defined]

from ..base import MemorySystem, jsonable, memories_block

PROMPTS = Path(__file__).resolve().parent / "hot_path/prompts"


def prompt_text(name: str) -> str:
    return "\n".join(l for l in (PROMPTS / name).read_text(encoding="utf-8").splitlines()
                     if not l.startswith("#")).strip()


def content_of(value: Any) -> str:
    """The memory text itself.

    A stored item can arrive as the dict LangMem put there, or as the pydantic
    Memory it validated it into; str() on the latter gives content="..." rather
    than the sentence, and that repr would then be what the answering model reads.
    """
    if isinstance(value, dict):
        return str(value.get("content") or value.get("text") or value).strip()
    for attr in ("content", "text"):
        got = getattr(value, attr, None)
        if isinstance(got, str):
            return got.strip()
    return str(value).strip()


class LangMem(MemorySystem):
    def __init__(self, *, user_id: str, mode: str, model: str, api_key: str,
                 base_url: str, embedding_model: str = "text-embedding-3-small",
                 query_limit: int = 5, enable_deletes: bool = True,
                 use_query_model: bool = True, variant: str = "library") -> None:
        import os
        os.environ["OPENAI_API_KEY"] = api_key
        os.environ["OPENAI_BASE_URL"] = base_url
        from langgraph.store.memory import InMemoryStore

        self.name = f"langmem_{mode}"
        self.mode = mode
        self.user_id = user_id
        self.model_id = f"openai:{model}"
        self.model = model
        self.embedding_model = embedding_model
        self.query_limit = query_limit
        self.enable_deletes = enable_deletes
        self.use_query_model = use_query_model
        self.variant = variant
        self._ops: List[Dict[str, Any]] = []
        self._seen = 0

        # A model object rather than an "openai:name" string, because the string
        # form gives no way to pass reasoning_effort, and this model refuses
        # function tools on /v1/chat/completions unless it is "none":
        #   Function tools with reasoning_effort are not supported for
        #   gpt-5.6-luna in /v1/chat/completions.
        # Every LangMem path here calls tools, so without it nothing runs at all.
        from langchain_openai import ChatOpenAI
        self.llm = ChatOpenAI(model=model, api_key=api_key, base_url=base_url,
                              reasoning_effort="none")
        self.store = InMemoryStore(index={"dims": 1536,
                                          "embed": f"openai:{embedding_model}"})
        # The user-scoped namespace LangMem's own docs use, so isolation between
        # runs rests on the namespace rather than on a fresh store.
        self.namespace = ("memories", "{langgraph_user_id}")
        # Named run_config, not config: MemorySystem.config() is a method, and an
        # attribute of the same name silently replaces it.
        self.run_config = {"configurable": {"langgraph_user_id": self._token()}}
        self.resolved_ns = ("memories", self._token())
        self._build()

    def _token(self) -> str:
        return "".join(c if c.isalnum() or c in "_-" else "_" for c in self.user_id).strip("_")

    def _build(self) -> None:
        if self.mode == "bg":
            from langmem import create_memory_store_manager
            self.manager = create_memory_store_manager(
                self.llm, namespace=self.namespace, store=self.store,
                enable_deletes=self.enable_deletes, query_limit=self.query_limit,
                query_model=self.llm if self.use_query_model else None,
            )
            return
        from langgraph.prebuilt import create_react_agent
        from langmem import create_manage_memory_tool, create_search_memory_tool

        # LangMem's own text, taken from the library rather than copied into this
        # repo: a copy would be one more thing that can drift from the version
        # actually installed, and these two are not ours to own.
        from langmem.knowledge.extraction import _MEMORY_INSTRUCTIONS
        agent_prompt = _MEMORY_INSTRUCTIONS.strip()
        tool_prompt = None          # None means: use create_manage_memory_tool's default
        store = self.store

        def prompt(state):
            # LangMem's hot-path pattern: search on the incoming turn and put the
            # hits, with their ids, in front of the agent before it acts.
            hits = store.search(self.resolved_ns, query=state["messages"][-1].content)
            return [{"role": "system",
                     "content": f"{agent_prompt}\n\n## Memories\n<memories>\n{hits}\n</memories>\n"},
                    *state["messages"]]

        manage = (create_manage_memory_tool(namespace=self.namespace)
                  if tool_prompt is None else
                  create_manage_memory_tool(namespace=self.namespace, instructions=tool_prompt))
        search = create_search_memory_tool(namespace=self.namespace)
        # LangMem's manage_memory raises when the agent asks to update or delete
        # without a memory id, and an agent does sometimes ask exactly that. Left
        # alone the exception leaves the ReAct loop and costs the whole persona.
        # Handing the error back as an observation is what a ReAct loop is for:
        # the agent reads it and calls again with the id. It is LangChain's own
        # switch, not a patch of ours, and it changes nothing about what the agent
        # is allowed to do.
        for tool in (manage, search):
            tool.handle_tool_error = True
        self.add_agent = create_react_agent(
            self.llm, prompt=prompt, store=self.store, tools=[manage, search])
        read_only = create_search_memory_tool(namespace=self.namespace,
                                              instructions=prompt_text("search_tool.txt"))
        read_only.handle_tool_error = True
        self.search_agent = create_react_agent(
            self.llm,
            prompt=lambda s: [{"role": "system", "content": prompt_text("search_agent.txt")},
                              *s["messages"]],
            store=self.store,
            tools=[read_only])

    # ---------------------------------------------------------------- config

    def config_summary(self) -> Dict[str, Any]:
        return {"system": self.name, "mode": self.mode, "internal_llm": self.model,
                "embedder": self.embedding_model, "store": "langgraph InMemoryStore",
                "namespace": list(self.resolved_ns), "prompt_variant": self.variant,
                "ours_inside_the_system": (["hot_path/prompts/search_agent.txt",
                                            "hot_path/prompts/search_tool.txt"]
                                           if self.mode == "hot_path" else []),
                **({"enable_deletes": self.enable_deletes, "query_limit": self.query_limit,
                    "query_model": self.model if self.use_query_model else None,
                    "instructions": "LangMem default (_MEMORY_INSTRUCTIONS)"}
                   if self.mode == "bg" else
                   {"tools": ["manage_memory", "search_memory"],
                    "recursion_limit": "library default",
                    "retrieved_from": "search_memory tool output, not the agent's prose"})}

    def config(self) -> Dict[str, Any]:            # type: ignore[override]
        return self.config_summary()

    # ----------------------------------------------------------------- write

    def reset(self) -> Dict[str, Any]:
        for item in self.store.search(self.resolved_ns, limit=1000):
            self.store.delete(self.resolved_ns, item.key)
        self._ops, self._seen = [], 0
        return {"system": self.name, "held": 0,
                "empty": not self.store.search(self.resolved_ns, limit=5)}

    def _tool_events(self, messages: Any) -> List[Dict[str, Any]]:
        out = []
        for m in messages or []:
            for call in (getattr(m, "tool_calls", None) or []):
                out.append({"native_operation": str(call.get("name", "")).upper(),
                            "phase": "call", "arguments": jsonable(call.get("args"))})
            if getattr(m, "type", "") == "tool":
                # `content` is kept whole and `excerpt` is what goes in the trace.
                # The search tool returns its hits as a JSON dump, so truncating
                # before parsing would turn every result into invalid JSON and
                # retrieve nothing.
                out.append({"native_operation": str(getattr(m, "name", "")).upper(),
                            "phase": "return", "content": str(m.content),
                            "excerpt": str(m.content)[:600]})
        return out

    def add_turn(self, text: str, *, session: int, index: int,
                 timestamp: str = "") -> Dict[str, Any]:
        started = time.monotonic()
        events: List[Dict[str, Any]] = []
        if self.mode == "bg":
            # The manager reports nothing about what it did, so the store is read
            # before and after. Keys alone are not enough: this mode rewrites the
            # same memory again and again -- it is under instruction to prefer
            # dense memories over overlapping ones -- and an UPDATE that changes
            # a memory's whole content leaves its key untouched. Comparing the
            # stored text is what makes those visible.
            before = {i.key: content_of(i.value)
                      for i in self.store.search(self.resolved_ns, limit=1000)}
            self.manager.invoke({"messages": [{"role": "user", "content": text}]},
                                config=self.run_config)
            after = {i.key: content_of(i.value)
                     for i in self.store.search(self.resolved_ns, limit=1000)}
            events = [{"native_operation": "ADD", "phase": "apply", "key": k,
                       "memory": after[k][:300]} for k in after.keys() - before.keys()]
            events += [{"native_operation": "DELETE", "phase": "apply", "key": k,
                        "memory": before[k][:300]} for k in before.keys() - after.keys()]
            events += [{"native_operation": "UPDATE", "phase": "apply", "key": k,
                        "was": before[k][:200], "now": after[k][:200]}
                       for k in after.keys() & before.keys() if after[k] != before[k]]
            events.append({"native_operation": "UNCHANGED", "phase": "observe",
                           "count": sum(1 for k in after.keys() & before.keys()
                                        if after[k] == before[k])})
        else:
            out = self.add_agent.invoke({"messages": [{"role": "user", "content": text}]},
                                        config=self.run_config)
            events = self._tool_events(out.get("messages"))
        self._ops.extend({**e, "session": session, "turn": index}
                         for e in events if e.get("phase") in ("call", "apply"))
        return {"system": self.name, "phase": "add", "session": session, "turn": index,
                "input": text, "operations": events,
                "elapsed_seconds": round(time.monotonic() - started, 3)}

    # ------------------------------------------------------------------ read

    def search(self, query: str, *, top_k: int, probe_id: str = "") -> Dict[str, Any]:
        started = time.monotonic()
        if self.mode == "bg":
            hits = self.manager.search(query=query, limit=top_k, config=self.run_config)
            retrieved = [{"memory": content_of(getattr(h, "value", h)),
                          "id": getattr(h, "key", None)} for h in hits]
            events: List[Dict[str, Any]] = []
        else:
            out = self.search_agent.invoke({"messages": [{"role": "user", "content": query}]},
                                           config=self.run_config)
            events = self._tool_events(out.get("messages"))
            # The tool's output, not the agent's closing summary: every other
            # system hands the answering model records, and a summary would be an
            # extra LLM pass none of them get.
            import json as _json
            retrieved = []
            for e in events:
                if e["phase"] != "return" or "SEARCH" not in e["native_operation"]:
                    continue
                try:
                    parsed = _json.loads(e["content"])
                except Exception:
                    continue
                for item in (parsed if isinstance(parsed, list) else [parsed]):
                    retrieved.append({"memory": content_of(item.get("value", item)),
                                      "id": item.get("key")})
        return {"system": self.name, "phase": "search", "probe_id": probe_id,
                "query": query, "top_k": top_k, "retrieved": retrieved[:top_k],
                "operations": events,
                "elapsed_seconds": round(time.monotonic() - started, 3)}

    def format_memories(self, search_trace: Dict[str, Any]) -> str:
        return memories_block([h["memory"] for h in search_trace.get("retrieved", [])])

    # --------------------------------------------------------------- observe

    def snapshot(self) -> Dict[str, Any]:
        held = [{"id": i.key, "memory": content_of(i.value)}
                for i in self.store.search(self.resolved_ns, limit=1000)]
        since, self._seen = self._ops[self._seen:], len(self._ops)
        counts: Dict[str, int] = {}
        for op in since:
            counts[op["native_operation"]] = counts.get(op["native_operation"], 0) + 1
        return {"system": self.name, "held": held, "held_count": len(held),
                "operations_since_last": since, "operation_counts": counts}

    def flush(self) -> Dict[str, Any]:
        return {"system": self.name, "flushed": True, "note": "writes are synchronous"}

    def close(self) -> None:
        return None


def build(*, user_id: str, mode: str, model: str, api_key: str, base_url: str,
          variant: str = "library", **kw: Any) -> LangMem:
    return LangMem(user_id=user_id, mode=mode, model=model, api_key=api_key,
                   base_url=base_url, variant=variant, **kw)
