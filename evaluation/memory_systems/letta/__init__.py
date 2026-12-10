"""Letta, as the agent it is.

Three configuration choices, each forced rather than preferred.

Memory blocks are created explicitly. An agent built without them has no core
memory at all and every core-memory edit fails with `Block field ... does not
exist (available sections = )`, which would measure the setup rather than Letta.

Letta's own system prompt is left in place, since it is the prompt that drives
the memory management under test.

The model is routed through OpenRouter. Letta's OpenAI provider filters model
names against {gpt-4, o1, o3, o4}, but only when the base URL is OpenAI's own, so
a custom base URL is what makes a current model reachable at all. The base URL
comes from the server's environment; the REST API will not take it
(ProviderCreate has no such field).

Probes run against a clone. Letta writes every message to recall memory whatever
the agent decides, so asking a question changes the memory being measured; export
and import give a copy to ask instead.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List

from ..base import MemorySystem, jsonable, memories_block

# Letta is asked to retrieve, not to answer: being an agent, it can search more
# than once and choose what to hand over. What comes back is the memory it chose;
# the reasoning behind it goes to the trace, not to the answering model, which
# every other system hands memory rather than an account of how it was found.
RETRIEVE = (
    "You are the retrieval step for an assistant that is about to answer this "
    "person. Below is what they are asking it.\n\n"
    "Do not answer them. Look through your memory blocks, your archival memory "
    "and your past conversations, and then, from what you found, give the "
    "assistant the memory it needs to reply.\n\n"
    "Question: ")

DEFAULT_PERSONA = "I am a helpful assistant who keeps notes about the person I am talking to."


def _persona() -> str:
    """The persona block, or the file LETTA_PERSONA_FILE points at."""
    path = os.environ.get("LETTA_PERSONA_FILE")
    if not path:
        return DEFAULT_PERSONA
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return "\n".join(l for l in lines if not l.startswith("#")).strip()


class Rest:
    # 900s, not the 300s a message needs. The heavy call is not a turn but the
    # export and import of a whole agent at each probe point, which carries every
    # message the agent still holds -- with the buffer left to accumulate, a whole
    # persona's history. An export that runs long fails the persona outright.
    def __init__(self, base_url: str, timeout: int = 900) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def __call__(self, method: str, path: str, payload: Any = None, **params: Any) -> Any:
        url = f"{self.base_url}{path}"
        clean = {k: v for k, v in params.items() if v is not None}
        if clean:
            url = f"{url}?{urllib.parse.urlencode(clean, doseq=True)}"
        body = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            url, data=body, method=method.upper(),
            headers={"content-type": "application/json"} if body else {})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                text = r.read().decode()
            return json.loads(text) if text else None
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{method} {path}: HTTP {e.code}: {e.read().decode()[:400]}") from None


def tool_events(response: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every tool call and return, which is where Letta's memory work is visible."""
    out = []
    for m in (response or {}).get("messages", []):
        kind = m.get("message_type")
        if kind == "tool_call_message":
            call = m.get("tool_call") or {}
            out.append({"native_operation": str(call.get("name") or "").upper(),
                        "phase": "call", "arguments": call.get("arguments")})
        elif kind == "tool_return_message":
            out.append({"native_operation": str(m.get("name") or "").upper(),
                        "phase": "return", "status": m.get("status"),
                        "content": str(m.get("tool_return"))[:600]})
    return out


class Letta(MemorySystem):
    name = "letta"

    def __init__(self, *, user_id: str, base_url: str, model_handle: str,
                 embedding_handle: str, max_steps: int = 50, block_limit: int = 5000,
                 autoclear: bool = False, archival: bool = False) -> None:
        self.user_id = user_id
        self.api = Rest(base_url)
        self.base_url = base_url
        self.model_handle = model_handle
        self.embedding_handle = embedding_handle
        self.max_steps = max_steps
        self.block_limit = block_limit
        # False is Letta's default and its design: the buffer holds the recent
        # conversation and overflows into recall, which is the paging MemGPT is
        # about. True drops the conversation from context entirely, leaving the
        # agent only what it has written down -- which is the situation a probe in
        # a fresh chat actually puts it in, and the only setting under which
        # writing anything down has a payoff.
        self.autoclear = autoclear
        # `include_base_tools` in Letta 0.10.0 attaches four tools --
        # conversation_search, memory_insert, memory_replace, send_message -- and
        # the archival pair is not among them, so the agent has no tier it can
        # write a passage into and no search that is not a substring match over
        # raw messages. Off by default; LETTA_ARCHIVAL=1 turns it on.
        self.archival = archival
        # Probes run in worker threads, and two imports started at the same
        # instant can come back as the same agent, one probe then deleting the
        # agent another is still reading. Imports are serialised; the probes
        # themselves overlap.
        self._import_lock = threading.Lock()
        self.agent_id = ""
        self._ops: List[Dict[str, Any]] = []
        self._seen = 0

    # ---------------------------------------------------------------- config

    def config(self) -> Dict[str, Any]:
        return {"system": self.name, "server": self.base_url,
                "model": self.model_handle, "embedding": self.embedding_handle,
                "max_steps": self.max_steps, "block_limit": self.block_limit,
                "message_buffer_autoclear": self.autoclear,
                "archival_tools": self.archival,
                "system_prompt": "Letta's own (not overridden)",
                "persona_prompt": os.environ.get("LETTA_PERSONA_FILE") or "default",
                "memory_blocks": ["human", "persona"],
                "probe_isolation": "export/import clone, discarded after"}

    # ----------------------------------------------------------------- write

    def reset(self) -> Dict[str, Any]:
        for existing in (self.api("GET", "/v1/agents/", name=self._name()) or []):
            self.api("DELETE", f"/v1/agents/{existing['id']}")
        agent = self.api("POST", "/v1/agents/", {
            "name": self._name(),
            "model": self.model_handle,
            "embedding": self.embedding_handle,
            # Without these the agent has no core memory at all and cannot edit
            # anything.
            "memory_blocks": [
                {"label": "human", "value": "", "limit": self.block_limit},
                {"label": "persona",
                 # LETTA_PERSONA_FILE replaces this block. Unset, which is how
                 # every reported number was produced, it is the one line below.
                 "value": _persona(),
                 "limit": self.block_limit},
            ],
            "include_base_tools": True,
            "include_base_tool_rules": True,
            # By id, not by name: `tools` with names is accepted and silently
            # ignored, and the agent comes back with the four base tools only.
            **({"tool_ids": self._tool_ids("archival_memory_insert",
                                           "archival_memory_search")}
               if self.archival else {}),
            "message_buffer_autoclear": self.autoclear,
        })
        self.agent_id = agent["id"]
        self._ops, self._seen = [], 0
        held = self._held()
        return {"system": self.name, "agent_id": self.agent_id,
                "tools": sorted(t["name"] for t in agent.get("tools", [])),
                "blocks": [(b["label"], b.get("limit")) for b in held["core"]],
                "empty": not held["archival"] and not any(b["value"].strip() for b in held["core"]
                                                          if b["label"] == "human")}

    def _tool_ids(self, *names: str):
        listed = {t["name"]: t["id"] for t in (self.api("GET", "/v1/tools/") or [])}
        missing = [n for n in names if n not in listed]
        if missing:
            raise SystemExit(f"letta: server has no tool named {missing}")
        return [listed[n] for n in names]

    def _name(self) -> str:
        return f"memctrl_{self.user_id}"[:80]

    def _say(self, agent_id: str, text: str, attempts: int = 3,
             retry_500: bool = False) -> Dict[str, Any]:
        """Send one message, retrying a reply the server could not parse.

        Letta parses the model's tool-call arguments as JSON and answers 400 when
        they do not parse -- `Expecting ',' delimiter: line 3 column 2248` -- which
        happens when a long `old_str` or `new_str` comes back malformed. Nothing
        was written when that happens, and the next sample usually parses, so the
        turn is sent again rather than lost. A turn that fails every attempt is
        recorded as an error by the caller and the feed goes on.

        `retry_500` is for probe clones only. A 500 is the server's SQLite under
        contention, and retrying it on the real agent could re-apply a turn the
        server had already half written, which would change what is being
        measured without saying so. A clone is thrown away after its probe, so
        there is nothing there to corrupt.
        """
        last = None
        for attempt in range(attempts):
            try:
                return self.api("POST", f"/v1/agents/{agent_id}/messages",
                                {"messages": [{"role": "user", "content": text}],
                                 "max_steps": self.max_steps})
            except RuntimeError as exc:
                last = exc
                if "HTTP 400" not in str(exc) and not (
                        retry_500 and "HTTP 500" in str(exc)):
                    raise
                time.sleep(2 * (attempt + 1))
        raise last  # type: ignore[misc]

    def add_turn(self, text: str, *, session: int, index: int,
                 timestamp: str = "") -> Dict[str, Any]:
        started = time.monotonic()
        raw = self._say(self.agent_id, text)
        events = tool_events(raw)
        self._ops.extend({**e, "session": session, "turn": index} for e in events
                         if e["phase"] == "call")
        return {"system": self.name, "phase": "add", "session": session, "turn": index,
                "input": text, "operations": events,
                "steps": len([e for e in events if e["phase"] == "call"]),
                "elapsed_seconds": round(time.monotonic() - started, 3)}

    # ------------------------------------------------------------------ read

    def _import(self, dump: Any) -> str:
        """A copy to ask, so that asking does not write into what is measured.

        Export hands back JSON; import wants that JSON as a multipart file, which
        is why this one call is built by hand rather than going through the JSON
        helper above.
        """
        boundary = "----memctrl"
        payload = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="agent.af"\r\n'
            "Content-Type: application/json\r\n\r\n"
            + json.dumps(dump) + f"\r\n--{boundary}--\r\n"
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/agents/import?append_copy_suffix=true",
            data=payload, method="POST",
            headers={"content-type": f"multipart/form-data; boundary={boundary}"})
        try:
            with urllib.request.urlopen(req, timeout=self.api.timeout) as r:
                made = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"agent import: HTTP {e.code}: {e.read().decode()[:400]}") from None
        return made["id"] if isinstance(made, dict) else made[0]["id"]

    def open_probe_clone(self) -> str:
        """Take one export; every probe then gets its own agent made from it.

        Sharing a single clone across a probe point does two bad things at once.
        Letta serialises messages per agent, so probes that look concurrent are
        not, and the clone is one conversation thread, so the second probe can
        read the first probe's question and answer. A copy each costs an import
        and a delete -- local calls, next to nothing beside the model time -- and
        removes both.
        """
        # Retried for the same reason the import is: an export of a whole agent
        # is the heaviest thing the server does, and under load its SQLite hands
        # back a 500. Reading it again costs nothing and changes nothing.
        last = None
        for attempt in range(4):
            try:
                self._export = self.api("GET", f"/v1/agents/{self.agent_id}/export")
                break
            except RuntimeError as exc:
                last = exc
                if "HTTP 500" not in str(exc):
                    raise
                time.sleep(3 * (attempt + 1))
        else:
            raise last  # type: ignore[misc]
        self._clones: List[str] = []
        return f"export taken ({len(json.dumps(self._export))} bytes)"

    def probe_agent(self, attempts: int = 4) -> str:
        """A fresh agent for one probe, from the export taken at the probe point.

        The import writes a whole agent -- blocks, messages, steps -- in one
        transaction, and it is the heaviest thing we ask the server to do. With
        several personas running at once the server's SQLite hands back HTTP 500
        over `database is locked` or a foreign key that a concurrent write moved
        under it. Nothing of ours is lost when that happens: the export is still
        in hand and a clone is discarded after the probe anyway, so the import is
        simply asked for again. Only a 500 is retried; anything else is the
        caller's to see.
        """
        last = None
        for attempt in range(attempts):
            try:
                with self._import_lock:
                    cid = self._import(self._export)
                    self._clones.append(cid)
                return cid
            except RuntimeError as exc:
                last = exc
                if "HTTP 500" not in str(exc):
                    raise
                time.sleep(3 * (attempt + 1))
        raise last  # type: ignore[misc]

    def _delete_agent(self, agent_id: str, attempts: int = 4) -> None:
        """Delete one agent, retried on a 500 the way the import is.

        A delete is a write, so the server's SQLite hands it back a 500 over
        `database is locked` under exactly the load that makes the import fail.
        Dropping it on the first failure leaves the agent behind for good --
        nothing looks at it again -- and the agents left behind are rows in that
        same SQLite, so enough of them is what makes the next run's locking
        worse. Retried on the same schedule as `probe_agent`, and given up on
        quietly after that: a run is not worth failing over a stale agent.
        """
        for attempt in range(attempts):
            try:
                self.api("DELETE", f"/v1/agents/{agent_id}")
                return
            except Exception as exc:  # noqa: BLE001
                if "HTTP 500" not in str(exc):
                    return
                time.sleep(3 * (attempt + 1))

    def release_probe_agent(self, agent_id: str) -> None:
        self._delete_agent(agent_id)
        if agent_id in getattr(self, "_clones", []):
            self._clones.remove(agent_id)

    def close_probe_clone(self) -> None:
        for cid in list(getattr(self, "_clones", [])):
            self.release_probe_agent(cid)
        self._export = None

    def search(self, query: str, *, top_k: int, probe_id: str = "") -> Dict[str, Any]:
        """What Letta holds that bears on this question.

        Two sources, because Letta has two: the core memory blocks, which sit in
        the agent's context and need no retrieval, and archival memory, which the
        agent has to go and search. Both go to the answering model, which is what
        the agent itself would have had in front of it.
        """
        started = time.monotonic()
        # One agent per probe when a probe point is open, so probes neither queue
        # behind each other nor read each other's questions.
        own = bool(getattr(self, "_export", None))
        target = self.probe_agent() if own else self.agent_id
        raw = self._say(target, RETRIEVE + query, retry_500=own)
        events = tool_events(raw)
        # The agent's own answer is the memory it decided to hand over; the raw
        # tool output would discard that decision, which is what distinguishes
        # this system from a plain store.
        reported = ""
        for m in reversed((raw or {}).get("messages", [])):
            if m.get("message_type") == "assistant_message":
                reported = str(m.get("content") or "").strip()
                break
        searches = [e for e in events
                    if e["phase"] == "return" and "SEARCH" in e["native_operation"]
                    and e.get("status") != "error"
                    and "No results found" not in (e["content"] or "")]
        try:
            blocks = self.api("GET", f"/v1/agents/{target}/core-memory/blocks") or []
        except Exception as exc:  # noqa: BLE001
            # Provenance, not evidence: the report is already in hand, and losing
            # the snapshot of what it was made from is not worth losing the probe.
            blocks = [{"label": "unavailable", "value": "", "error": str(exc)[:200]}]
        retrieved = [{"memory": reported, "source": "agent_report"}] if reported else []
        if own:
            self.release_probe_agent(target)
        wrote = [e for e in events if e["phase"] == "call"
                 and any(w in e["native_operation"] for w in ("INSERT", "REPLACE", "RETHINK"))]
        return {"system": self.name, "phase": "search", "probe_id": probe_id,
                "query": query, "top_k": top_k, "retrieved": retrieved,
                # What the report was made from, kept as provenance and never sent
                # to the answering model: what it searched for, what came back,
                # and what its core memory held at the time.
                "provenance": {
                    "searches": [{"tool": e["native_operation"],
                                  "content": (e["content"] or "")[:800]} for e in searches],
                    "search_calls": [e for e in events if e["phase"] == "call"
                                     and "SEARCH" in e["native_operation"]],
                    "core_blocks": [{"label": b["label"], "value": b.get("value", "")}
                                    for b in blocks],
                    "steps": len([e for e in events if e["phase"] == "call"]),
                },
                "operations": events, "write_during_probe": wrote,
                "on_clone": own,
                "elapsed_seconds": round(time.monotonic() - started, 3)}

    def format_memories(self, search_trace: Dict[str, Any]) -> str:
        return memories_block([h["memory"] for h in search_trace.get("retrieved", [])])

    # --------------------------------------------------------------- observe

    def _held(self, agent_id: str = "") -> Dict[str, Any]:
        aid = agent_id or self.agent_id
        core = self.api("GET", f"/v1/agents/{aid}/core-memory/blocks") or []
        arch = self.api("GET", f"/v1/agents/{aid}/archival-memory", limit=200) or []
        return {"core": [{"label": b["label"], "value": b.get("value", ""),
                          "limit": b.get("limit")} for b in core],
                "archival": [{"id": p.get("id"), "text": p.get("text")} for p in arch]}

    def snapshot(self) -> Dict[str, Any]:
        held = self._held()
        since, self._seen = self._ops[self._seen:], len(self._ops)
        counts: Dict[str, int] = {}
        for op in since:
            counts[op["native_operation"]] = counts.get(op["native_operation"], 0) + 1
        core_chars = sum(len(b["value"]) for b in held["core"])
        return {"system": self.name, "held": held,
                "held_count": len(held["archival"]) + len(held["core"]),
                "core_chars": core_chars, "core_limit": self.block_limit,
                "archival_count": len(held["archival"]),
                "operations_since_last": since, "operation_counts": counts}

    def flush(self) -> Dict[str, Any]:
        # Letta applies tool calls inside the turn; nothing is queued.
        return {"system": self.name, "flushed": True, "note": "writes are synchronous"}

    def close(self) -> None:
        """Nothing this run put on the server is kept.

        The clones first, then the agent they were taken from: the run is over,
        its result is written, and that agent is never read again -- `reset`
        builds a new one under the same name next time round. Called from the
        runner's `finally`, so a run that failed part way cleans up what it made.
        """
        self.close_probe_clone()
        if self.agent_id:
            self._delete_agent(self.agent_id)
            self.agent_id = ""


def build(*, user_id: str, base_url: str, model_handle: str, embedding_handle: str,
          max_steps: int = 50, block_limit: int = 5000,
          autoclear: bool = False, archival: bool = False) -> Letta:
    return Letta(user_id=user_id, base_url=base_url, model_handle=model_handle,
                 embedding_handle=embedding_handle, max_steps=max_steps,
                 block_limit=block_limit, autoclear=autoclear, archival=archival)
