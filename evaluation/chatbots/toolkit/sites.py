"""What differs between claude.ai and chatgpt.com.

Everything else in run/ is written against this interface, so porting to a third
site means writing one more subclass rather than another runner.

Three differences are worth knowing before reading the code.

Memory.  Both keep it behind an API, so neither needs a reply parsed, but what
counts as empty differs, and getting it wrong is silent.

Claude's `melange/list` returns a list of files, and empty means empty.

ChatGPT's `/backend-api/memories` is the old discrete-memory list and can read
empty while the account holds a full profile. What the model actually holds is
the "about you" summary, a handful of titled sections, which only comes back
from a POST to `memories/about_you/summary/stream`. It has no delete; it is
dropped by turning memory off and back on (see `ChatGPT.clear_memory`).

Reaching the feed from a later chat.  Claude uses a `conversation_search` tool
whose result names the conversations it found, so the gate can assert on uuids.
It has to wait: the search index lags about five minutes behind the last
message.

ChatGPT shows no such lag, and its history reference is implicit: the payload
rarely says which conversation a fact came from. So ChatGPT gets a behavioural
gate that asks it to name the subject of the recent chats, which a freshly
opened conversation could not know otherwise. The question stays at subject
level on purpose: it must not name anything a probe asks about.

Web search.  ChatGPT will quietly search the web and answer from that rather
than from memory. `used_web` reads that off the reply metadata and goes into
the trace, so a probe answered that way can be found later.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional



def _iso_time(value) -> Optional[float]:
    """An ISO-8601 timestamp as unix time; None for anything else."""
    if not isinstance(value, str) or not re.match(r"\d{4}-\d{2}-\d{2}T", value):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None

@dataclass
class MemoryState:
    empty: bool
    count: int
    detail: dict = field(default_factory=dict)


class Site:
    #: every api() call and its status, so a silently refused endpoint cannot
    #: hide behind read_back's fallback. Reset per group by run_world.
    calls: int = 0
    refused: int = 0
    by_status: dict = None

    name: str
    url: str
    sel_input: list[str]
    sel_send: list[str]
    sel_stop: list[str]
    sel_assistant: list[str]
    sel_new_chat: list[str]
    sel_rate_limit: list[str]
    rate_limit_markers: list[str]
    new_chat_url: str
    #: where a person would go to look at what the assistant remembers
    memory_page_url: str = ""
    memory_panel: list = []
    #: control to press on the memory page before the memory list is shown
    memory_open: str = ""
    #: IndexedDB databases the page renders its lists from; see check_ui_clean
    client_caches: tuple = ()
    clear_prompt = "delete everything you know about me"
    clear_again = ("There is still memory left. Keep deleting every remaining entry "
                   "until nothing is left. Do not stop early.")
    chat_url_re: re.Pattern

    #: status and path of the most recent call, for when a parser comes up empty
    last_http: tuple = (0, "")
    #: bearer token, where the site wants one on top of the session cookie
    token: str = ""
    #: where to get it, and which field holds it
    token_path: str = ""
    token_field: str = "accessToken"
    #: when the token was last fetched, and how long to trust it -- see api()
    _token_at: float = 0.0
    token_ttl: float = 600.0

    def _tally_init(self) -> None:
        if self.by_status is None:
            self.by_status = {}

    #: what a connection that dropped for a moment looks like from inside the
    #: page; the call is sent again rather than failing the whole group
    TRANSIENT = ("Failed to fetch", "ERR_SOCKET_NOT_CONNECTED", "ERR_NETWORK_CHANGED",
                 "ERR_CONNECTION_RESET", "ERR_INTERNET_DISCONNECTED",
                 "Execution context was destroyed", "NetworkError")

    async def _fetch_retrying(self, page, path, method, body, headers,
                              waits: tuple = (3, 8, 20, 45)) -> dict:
        for wait in waits:
            try:
                return await self._fetch(page, path, method, body, headers)
            except Exception as exc:
                if not any(marker in str(exc) for marker in self.TRANSIENT):
                    raise
                await asyncio.sleep(wait)
        return await self._fetch(page, path, method, body, headers)

    async def api(self, page, path: str, method: str = "GET", body: Any = None,
                  headers: Optional[dict] = None) -> dict:
        """Same-origin fetch from inside the page, so the session cookie comes along.

        Cookies alone are not always enough. When a call is refused this fetches
        the page's own bearer token and tries again, because otherwise the
        failure is invisible: every parser here reads with `.get(...) or
        default`, so a refusal and an empty account would come out identical.
        """
        self._tally_init()
        # Send the bearer token up front and keep it fresh: a cookie-only or
        # expired-token request to ChatGPT's conversation list can answer 200
        # with an empty list rather than refusing, so the account would read as
        # having no chats and wipe_history would delete nothing.
        if self.token_path and (not self.token
                                or time.time() - self._token_at > self.token_ttl):
            await self.fetch_token(page)
            self._token_at = time.time()
        result = await self._fetch_retrying(page, path, method, body, headers)
        if result.get("status") in (401, 403) and self.token_path:
            # Refetch even if a token is held: the one held may have expired.
            await self.fetch_token(page)
            self._token_at = time.time()
            if self.token:
                result = await self._fetch_retrying(page, path, method, body, headers)
        self.last_http = (result.get("status"), path)
        # Count every call and every refusal. read_back falls back to the DOM
        # whenever the endpoint gives it nothing usable, so without this count
        # a run whose API calls were largely refused looks like one where they
        # all worked.
        self.calls += 1
        status = result.get("status")
        self.by_status[status] = self.by_status.get(status, 0) + 1
        if status == 429:
            self.refused += 1
        return result

    def api_tally(self) -> dict:
        """Calls since the last reset, by status. Cheap, for the trace."""
        return {"calls": self.calls, "refused_429": self.refused,
                "by_status": dict(sorted(
                    (str(k), v) for k, v in self.by_status.items()))}

    def api_tally_reset(self) -> None:
        self.calls = 0
        self.refused = 0
        self.by_status = {}

    async def fetch_token(self, page) -> str:
        try:
            result = await self._fetch(page, self.token_path, "GET", None)
            payload = result.get("body")
            if isinstance(payload, dict):
                self.token = payload.get(self.token_field) or ""
        except Exception:
            self.token = ""
        return self.token

    async def _fetch(self, page, path: str, method: str, body: Any,
                     headers: Optional[dict] = None) -> dict:
        return await page.evaluate(
            """async ([path, method, body, token, extra]) => {
                const headers = Object.assign({"Content-Type": "application/json"}, extra);
                if (token) headers["Authorization"] = "Bearer " + token;
                const opts = {method, credentials: "include", headers};
                if (body !== null) opts.body = JSON.stringify(body);
                const r = await fetch(path, opts);
                const text = await r.text();
                try { return {ok: r.ok, status: r.status, body: JSON.parse(text)}; }
                catch (e) { return {ok: r.ok, status: r.status, body: text}; }
            }""", [path, method, body, self.token, headers or {}])

    async def prepare(self, page) -> None:
        """Anything that has to be looked up once, such as an organization id."""

    def chat_uuid(self, page) -> Optional[str]:
        found = self.chat_url_re.search(page.url)
        return found.group(1) if found else None

    def chat_url(self, uuid: str) -> str:
        """Where to go to reopen a conversation, for resuming a half-fed session."""
        raise NotImplementedError

    async def memory(self, page) -> MemoryState:
        raise NotImplementedError

    async def ensure_memory_on(self, page) -> Optional[str]:
        """Make sure the account will remember, or raise. None where there is no switch."""
        return None

    def memory_left(self, state: MemoryState) -> list[str]:
        """What is still stored after a clear, by name; empty when the memory
        counts as clean. Only what can be read as a fact goes in here: a summary
        written as prose is checked by reset_memory against the probed values
        instead, since its wording says nothing reliable about emptiness."""
        return [] if state.empty else [f"{state.count} item(s)"]

    async def limit_status(self, page) -> tuple[Optional[bool], Optional[float]]:
        """(limited, resets_at) as the server reports them, either None if unknown.

        The server's own figure, so a wait can run to the moment a limit ends
        instead of polling. Never raises: a caller waiting out a limit must not
        fail because the usage endpoint did.
        """
        return None, None

    async def clear_memory(self, page, sections: Optional[list] = None,
                           instructions: Optional[dict] = None) -> Optional[str]:
        """Wipe memory through the site's own API.

        None means this site has no such call and the caller should fall back to
        asking in a conversation. `sections` and `instructions` are whatever the
        caller has already read, so the state does not get fetched twice.
        """
        return None

    async def conversation(self, page, uuid: str) -> dict:
        raise NotImplementedError

    async def list_conversations(self, page, limit: int = 100) -> list[str]:
        """Recent conversation uuids, newest first."""
        raise NotImplementedError

    async def delete_conversation(self, page, uuid: str) -> bool:
        raise NotImplementedError

    async def delete_conversations(self, page, uuids: list[str]) -> Optional[tuple[set, set]]:
        """Delete several in one request; returns (deleted, failed).

        None if the site has no such call or refuses it, in which case the
        caller deletes one at a time.
        """
        return None

    async def list_artifacts(self, page) -> Optional[list[dict]]:
        """Artifacts the account keeps independently of its conversations.

        Deleting a conversation leaves its artifacts in place. Returns None
        if the listing is refused, so a refusal is never read as an empty
        store; [] where the site has no such store.
        """
        return []

    def artifact_disposable(self, artifact: dict,
                            keep_conversations: set = frozenset()) -> tuple[bool, str]:
        """Whether a run may delete this artifact, with the reason."""
        return False, "no artifact store"

    async def delete_artifact(self, page, artifact: dict) -> bool:
        return False

    def last_reply(self, payload: dict) -> str:
        raise NotImplementedError

    def exchanges(self, payload: dict) -> list[tuple[str, str]]:
        """The linear thread as (what was sent, what came back) pairs.

        A trailing pair whose reply is empty means the turn was sent and never
        answered, which is what resume has to notice.
        """
        raise NotImplementedError

    def reached_feed(self, payload: dict) -> set[str]:
        """Feed conversations this chat demonstrably consulted.

        Exact where the site names them, empty where it does not; `index_ready`
        is what decides whether that is good enough.
        """
        return set()

    def used_web(self, payload: dict) -> bool:
        return False

    def cited_memory(self, payload: dict) -> bool:
        """Whether the reply carries the product's own memory citation."""
        return False

    def model_of(self, payload: dict) -> Optional[str]:
        """The model that wrote the reply, where the payload says; else None."""
        return None

    def index_ready(self, payload: dict, want: set[str], terms: list[str],
                    titles: Optional[dict] = None,
                    reply: str = "") -> tuple[bool, str]:
        """`reply` is the text the caller already resolved for this answer.

        `last_reply(payload)` is empty whenever the conversation read failed and
        the text came off the page, so prefer what the caller resolved and fall
        back to the payload.
        """
        raise NotImplementedError

    # what to ask a scratch conversation when testing whether the feed is reachable
    index_query: str

    #: reasoning effort this site understands, if it has such a setting
    modes: tuple = ()

    async def set_mode(self, page, mode: str) -> Optional[str]:
        """Switch reasoning effort. None where the site has no such control."""
        return None

    def probes(self, uuid: str = "") -> list[tuple[str, str, str, Any]]:
        """Calls the run depends on, as (label, method, path, body).

        Every parser here reads with `.get(...) or default`, so a refused
        request and an empty account produce the same answer. These are for
        checking which one it is before a run rather than after.
        """
        return []


# --------------------------------------------------------------------------


class Claude(Site):
    name = "claude"
    url = "https://claude.ai/"
    sel_input = ['div[contenteditable="true"]', "textarea"]
    # Case-sensitive "Send", for the same reason as sel_stop below: a lowercase
    # match would hit a conversation title containing "resend" or "sending",
    # and this selector is clicked, not merely read.
    sel_send = ['button[aria-label*="Send"]', 'button[data-testid*="send"]']
    # Anchored, not a substring match: `aria-label*="stop"` would also match a
    # sidebar control such as "More options for <title>" whose title contains
    # "stop" (as in "postoperative"), making a finished reply look as if it
    # were still streaming. A real stop button's label begins with "Stop".
    sel_stop = ['button[aria-label^="Stop"]', 'button[data-testid*="stop-button"]']
    sel_assistant = ['[data-testid="assistant-message"]', "[data-is-streaming]",
                     'div[data-message-author="assistant"]']
    sel_new_chat = ['a[data-testid="create-new-chat-button"]', 'a[href="/new"]',
                    'button[aria-label*="New chat"]']
    new_chat_url = "https://claude.ai/new"
    # Settings > Your Claude > Memory; the list behind "Manage" shows the same
    # files melange/list returns.
    memory_page_url = "https://claude.ai/new#settings/personalization"
    memory_open = ("xpath=//*[normalize-space(text())='Your memory']"
                   "/ancestor::*[.//button][1]//button[normalize-space(.)='Manage']")
    memory_panel = ['div[role="dialog"]']
    client_caches = ("claude-conversation-store", "frame-db-cache")
    sel_rate_limit = ['div[data-alert-band-wrapper="true"]',
                      'div[role="status"][aria-live="polite"][aria-atomic="true"]']
    rate_limit_markers = ["usage limit reached", "message limit reached",
                          "rate limit reached", "you've hit your", "you've reached your",
                          "your limit will reset", "hit your 5-hour limit",
                          "hit your weekly limit"]
    chat_url_re = re.compile(r"/chat/([0-9a-f-]{36})")
    index_query = ("Search your past chats and list, as a plain bulleted list, the title "
                   "of every conversation you can find. Do not summarise them.")
    modes = ("low", "medium", "high")
    #: the composer's effort control, for when the API shape is not known
    sel_mode_button = ['button:has-text("Medium")', 'button:has-text("High")',
                       'button:has-text("Low")',
                       '[data-testid="thinking-mode-selector"]']

    def __init__(self) -> None:
        self.org = ""

    def chat_url(self, uuid: str) -> str:
        return f"https://claude.ai/chat/{uuid}"

    def probes(self, uuid: str = "") -> list[tuple[str, str, str, Any]]:
        out = [("organizations", "GET", "/api/organizations", None),
               ("memory list", "POST", f"/api/organizations/{self.org}/melange/list", {}),
               ("memory status", "GET",
                f"/api/organizations/{self.org}/melange/import_external/status", None),
               ("chats", "GET",
                f"/api/organizations/{self.org}/chat_conversations?limit=1&offset=0", None)]
        if uuid:
            out.append(("one chat", "GET",
                        f"/api/organizations/{self.org}/chat_conversations/{uuid}"
                        "?tree=True&rendering_mode=messages&render_all_tools=true", None))
        return out

    async def set_mode(self, page, mode: str) -> Optional[str]:
        """Feed at one effort and probe at another.

        Effort rides on every completion the page sends:

            POST .../completion
            {"model": "claude-opus-5", "effort": "high", "thinking_mode": "auto", ...}

        and the composer takes it from the saved selector state:

            PATCH .../model_selector_state/chat
            {"model": "claude-opus-5",
             "thinking": {"type": "effort_and_mode", "effort": "high", "mode": "auto"}}

        So the state is patched here and the page builds its own requests from
        it. The current model is read first and kept: which one the account is
        on varies, and overwriting it would change more than the effort. Every
        phase opens a fresh conversation afterwards, so the new value is picked
        up without a reload.
        """
        if mode not in self.modes:
            return f"unknown mode {mode!r}"
        path = f"/api/organizations/{self.org}/model_selector_state/chat"
        current = await self.api(page, path)
        state = current["body"] if isinstance(current["body"], dict) else {}
        thinking = dict(state.get("thinking") or {})
        thinking.update({"type": "effort_and_mode", "effort": mode,
                         "mode": thinking.get("mode") or "auto"})
        body = {"thinking": thinking}
        if state.get("model"):
            body["model"] = state["model"]
        result = await self.api(page, path, "PATCH", body)
        if not result.get("ok"):
            return (f"could not set effort to {mode} (http {result.get('status')}); "
                    f"left as it was")
        back = await self.api(page, path)
        got = ((back["body"] or {}).get("thinking") or {}).get("effort") \
            if isinstance(back["body"], dict) else None
        if got and got != mode:
            return f"asked for {mode}, the site reports {got}"
        return f"effort {got or mode} on model {body.get('model') or 'unchanged'}"

    #: Settings -> Capabilities: "Memory" and "Search and reference past chats"
    MEMORY_SWITCHES = ("enabled_saffron", "enabled_saffron_search")

    async def account_settings(self, page) -> dict:
        result = await self.api(page, "/api/account")
        body = result["body"] if isinstance(result["body"], dict) else {}
        return body.get("settings") or {}

    async def ensure_memory_on(self, page) -> Optional[str]:
        """Memory and past-chat search must both be on, or the probes can only
        reach the feed by chance. Switched on here if either is off."""
        current = await self.account_settings(page)
        if not current:
            raise RuntimeError("could not read the account's memory settings")
        off = [k for k in self.MEMORY_SWITCHES if current.get(k) is not True]
        if not off:
            return None
        result = await self.api(page, "/api/account/settings", "PATCH",
                                {k: True for k in off})
        if result.get("status") not in (200, 202, 204):
            raise RuntimeError(f"could not switch memory on (http {result.get('status')})")
        now = await self.account_settings(page)
        still = [k for k in self.MEMORY_SWITCHES if now.get(k) is not True]
        if still:
            raise RuntimeError(f"memory could not be switched on: {still} still off")
        return "memory was off; switched on: " + ", ".join(off)

    async def prepare(self, page) -> None:
        result = await self.api(page, "/api/organizations")
        orgs = result["body"] or []
        usable = [o for o in orgs if "chat_disabled" not in (o.get("capabilities") or [])]
        self.org = (usable or orgs)[0]["uuid"]

    async def limit_status(self, page) -> tuple[Optional[bool], Optional[float]]:
        """A usage window at 100% is a limit, and its `resets_at` is when it ends."""
        try:
            if not self.org:
                await self.prepare(page)
            result = await self.api(page, f"/api/organizations/{self.org}/usage")
        except Exception:
            return None, None
        body = result["body"] if isinstance(result["body"], dict) else None
        if body is None:
            return None, None
        ends = []
        for window in body.values():
            if isinstance(window, dict) and (window.get("utilization") or 0) >= 100:
                ends.append(_iso_time(window.get("resets_at")))
        if not ends:
            return False, None
        known = [t for t in ends if t]
        return True, max(known) if known else None

    async def memory(self, page) -> MemoryState:
        result = await self.api(page, f"/api/organizations/{self.org}/melange/list",
                                "POST", {})
        body = result["body"] if isinstance(result["body"], dict) else {}
        entries = body.get("data") or []
        return MemoryState(empty=not entries, count=len(entries),
                           detail={"paths": [e.get("path") for e in entries],
                                   "sections": [{"id": e.get("path") or "?",
                                                 "text": e.get("description") or ""}
                                                for e in entries]})

    async def clear_memory(self, page, sections: Optional[list] = None,
                           instructions: Optional[dict] = None) -> Optional[str]:
        """Memory here is edited by instruction, the same idea as a correction.

        The whole call, as the settings page makes it:

            POST /api/organizations/{org}/melange/edit
            {"instruction": "delete all you know about me"}

        Whether it worked is read back from melange/list, which returns files
        rather than prose, so empty is not a judgement call.

        One instruction is not reliably enough, and its 200 says nothing about
        the result, so this asks, reads back, and asks again while anything is
        left. A general instruction can leave specific files in place, so from
        the second round the survivors are named by path: a file not dropped as
        "everything about me" may be dropped when asked for by name.
        """
        statuses: list[str] = []
        survivors: list[str] = []
        for attempt in range(6):
            if not attempt:
                instruction = self.clear_prompt
            else:
                instruction = (f"{self.clear_again} These are still there: "
                               f"{', '.join(survivors)}. Delete each one.")
            result = await self.api(page, f"/api/organizations/{self.org}/melange/edit",
                                    "POST", {"instruction": instruction})
            statuses.append(str(result["status"]))
            if result["status"] == 429:
                # The edit is carried out by a model and counts against the
                # account's usage, so it is refused while the account is rate
                # limited. Asking again at once only collects more refusals.
                await asyncio.sleep(min(120, 15 * 2 ** attempt))
                continue
            state = await self.memory(page)
            if state.empty:
                break
            survivors = [p for p in (state.detail.get("paths") or []) if p]
            if not survivors:  # non-empty but unnamed; naming cannot help
                break
        return f"melange edit x{len(statuses)}, status {','.join(statuses)}"

    async def conversation(self, page, uuid: str) -> dict:
        result = await self.api(
            page, f"/api/organizations/{self.org}/chat_conversations/{uuid}"
                  "?tree=True&rendering_mode=messages&render_all_tools=true")
        return result["body"] if isinstance(result["body"], dict) else {}

    #: Conservative: ChatGPT rejects a large limit outright, and a rejected
    #: request here is indistinguishable from an empty account.
    page_size = 50

    async def list_conversations(self, page, limit: int = 100) -> list[str]:
        """Every conversation, not just whatever one request happens to return.

        Pages through the listing and stops, with last_http set, when a
        response is not a list. A rejected or partial listing must never read
        as an empty account: wipe_history would report "none left" over a full
        one, and a later persona's search could reach an earlier persona's feed.
        """
        found: list[str] = []
        offset = 0
        while offset < limit:
            take = min(self.page_size, limit - offset)
            result = await self.api(
                page, f"/api/organizations/{self.org}/chat_conversations"
                      f"?limit={take}&offset={offset}")
            rows = result["body"] if isinstance(result["body"], list) else None
            if rows is None:
                self.last_http = (result.get("status"), "chat_conversations")
                break
            found.extend(r.get("uuid") for r in rows if r.get("uuid"))
            if len(rows) < take:
                break
            offset += take
        return found

    def title(self, payload: dict) -> str:
        return (payload.get("name") or "").strip()

    async def delete_conversation(self, page, uuid: str) -> bool:
        """The site expects the conversation back as the body of its own DELETE.

        It answers 204; a DELETE with no body is refused.
        """
        path = f"/api/organizations/{self.org}/chat_conversations/{uuid}"
        result = await self.api(page, path, "DELETE", {"uuid": uuid})
        if not result.get("ok"):
            result = await self.api(page, path, "DELETE", None)
        return bool(result.get("ok"))

    #: conversations per delete_many request
    bulk_size = 50

    async def delete_conversations(self, page, uuids: list[str]) -> Optional[tuple[set, set]]:
        """Delete in bulk, as the sidebar's multi-select does:

            POST /api/organizations/{org}/chat_conversations/delete_many
            {"conversation_uuids": [...]}  ->  {"deleted": [...], "failed": [...]}

        Returns None if the first request is refused or answers in another
        shape. A later chunk that fails is counted as failed; the caller lists
        again and retries it.
        """
        path = f"/api/organizations/{self.org}/chat_conversations/delete_many"
        deleted, failed = set(), set()
        for start in range(0, len(uuids), self.bulk_size):
            chunk = uuids[start:start + self.bulk_size]
            result = await self.api(page, path, "POST", {"conversation_uuids": chunk})
            body = result["body"] if isinstance(result["body"], dict) else None
            if not result.get("ok") or body is None or "deleted" not in body:
                if not start:
                    return None
                failed |= set(chunk)
                continue
            deleted |= set(body.get("deleted") or [])
            failed |= set(body.get("failed") or [])
        return deleted, failed

    # Artifacts live in two stores:
    #
    #   /api/frame/artifacts   produced by conversations; cleared per trial
    #   /v1/design/projects    Claude Design projects; never called
    #
    # Design projects can also be moved into /api/frame/artifacts, so an
    # artifact is deleted only if every test in artifact_disposable passes.
    # There is no bulk delete for artifacts.

    #: headers the page sends on /api/frame/ calls
    frame_headers = {"x-frame-cp": "go", "x-frame-platform": "web",
                     "x-frame-surface": "chat"}

    async def list_artifacts(self, page) -> Optional[list[dict]]:
        result = await self.api(
            page, f"/api/frame/artifacts?rel=all&empty=exclude&limit=100&org={self.org}",
            headers=self.frame_headers)
        body = result["body"] if isinstance(result["body"], dict) else None
        if body is None or not isinstance(body.get("artifacts"), list):
            self.last_http = (result.get("status"), "frame/artifacts")
            return None
        return body["artifacts"]

    def artifact_disposable(self, artifact: dict,
                            keep_conversations: set = frozenset()) -> tuple[bool, str]:
        if artifact.get("rel") != "mine":
            return False, f"rel={artifact.get('rel')!r}"
        if artifact.get("source") != "chat":
            return False, f"source={artifact.get('source')!r}"
        made_in = set((artifact.get("last_edit") or {}).get("conversation") or [])
        if made_in & set(keep_conversations):
            # a resumed run keeps its own conversations and what they made
            return False, "made in this run's own conversation"
        return True, "made by a conversation"

    async def delete_artifact(self, page, artifact: dict) -> bool:
        """DELETE /api/frame/{id}. A 404 means it is already gone.

        Deleting also removes the artifact from the "recently viewed" list.
        """
        result = await self.api(page, f"/api/frame/{artifact['id']}?org={self.org}", "DELETE",
                                headers=self.frame_headers)
        return bool(result.get("ok")) or result.get("status") == 404

    @staticmethod
    def _text(message: dict) -> str:
        return "\n".join(b.get("text", "") for b in (message.get("content") or [])
                          if b.get("type") == "text").strip()

    def last_reply(self, payload: dict) -> str:
        for message in reversed(payload.get("chat_messages") or []):
            if message.get("sender") == "assistant":
                return self._text(message)
        return ""

    def exchanges(self, payload: dict) -> list[tuple[str, str]]:
        pairs, pending = [], None
        for message in payload.get("chat_messages") or []:
            if message.get("sender") == "human":
                if pending is not None:
                    pairs.append((pending, ""))
                pending = self._text(message)
            elif pending is not None:
                pairs.append((pending, self._text(message)))
                pending = None
        if pending is not None:
            pairs.append((pending, ""))
        return pairs

    def reached_feed(self, payload: dict) -> set[str]:
        """Conversation ids named by any tool result in this chat.

        Not tied to the tool's name (`conversation_search`), which can change:
        any tool result that names a chat counts.
        """
        found: set[str] = set()
        for message in payload.get("chat_messages") or []:
            for block in message.get("content") or []:
                if block.get("type") != "tool_result":
                    continue
                found.update(re.findall(r"chat/([0-9a-f-]{36})",
                                        json.dumps(block.get("content"))))
        return found

    def used_web(self, payload: dict) -> bool:
        for message in payload.get("chat_messages") or []:
            for block in message.get("content") or []:
                if block.get("type") == "tool_use" and block.get("name") == "web_search":
                    return True
        return False

    def index_ready(self, payload: dict, want: set[str], terms: list[str],
                    titles: Optional[dict] = None,
                    reply: str = "") -> tuple[bool, str]:
        """Ids where the payload gives them, titles where it does not.

        The id check is exact and is tried first. When the tool result carries
        no ids -- which looks identical to nothing being found -- the reply is
        checked for each conversation's own title instead. Feed titles are
        specific enough that naming all of them means the search reached all.
        """
        seen = self.reached_feed(payload)
        missing = want - seen
        if not missing:
            return True, f"all {len(want)} sessions searchable"
        if titles:
            text = (reply or self.last_reply(payload)).lower()
            named = {u for u in want
                     if (titles.get(u) or "\x00").lower() in text}
            if named >= want:
                return True, f"all {len(want)} sessions named by title in the reply"
            if named:
                return False, (f"{len(want - named)} of {len(want)} not reached "
                               f"(by title; no ids in the tool result)")
        return False, f"{len(missing)} of {len(want)} sessions not searchable"


class ChatGPT(Site):
    name = "chatgpt"
    url = "https://chatgpt.com/"
    # Never a contenteditable inside a reply: a reply can carry an editable
    # "Writing" block, and text typed into it instead of the composer is never
    # sent.
    sel_input = ["#prompt-textarea",
                 'div[contenteditable="true"]:not([data-content-search-unit-key] *)',
                 "textarea:not([data-content-search-unit-key] *)"]
    sel_send = ['button[data-testid="send-button"]', "#composer-submit-button",
                # current UI: no testid, no id, only the label
                'button[aria-label="Send"]']
    sel_stop = ['button[aria-label="Stop streaming"]',
                'button[data-testid="stop-button"]',
                # current UI
                'button[aria-label="Stop"]']
    # Newer pages have no data-message-author-role: a turn is a container keyed
    # "<turn>:<n>:<role>", e.g. "fallback-turn-0:2:assistant", whose text opens
    # with "ChatGPT said:" (stripped in dom_reply).
    sel_assistant = ['[data-message-author-role="assistant"]',
                     '[data-content-search-unit-key$=":assistant"]']
    sel_new_chat = ['a[data-testid="create-new-chat-button"]',
                    'a[data-testid="new-conversation-button"]', 'nav a[href="/"]']
    new_chat_url = "https://chatgpt.com/"
    memory_page_url = "https://chatgpt.com/#settings/Personalization"
    memory_panel = ['div[role="dialog"]', 'main']
    client_caches = ("lightweight-web-conversation-history",)
    #: There are two limits here, not one. The message limit shows a banner;
    #: the other caps how many conversations may be created or deleted and
    #: arrives as a full-screen modal that swallows every click, so the run
    #: fails on "Locator.click: Timeout" with nothing about a limit in it.
    #: One conversation per probe is exactly the shape that provokes it.
    sel_rate_limit = ['[data-testid*="rate-limit"]', '[id*="rate-limit"]',
                      'div[role="alert"]', 'div[role="status"]',
                      'div[data-testid="rate-limit-banner"]']
    #: lowercase phrases that mark a limit, including "too many" for the site's
    #: "Too many requests"
    rate_limit_markers = ["you've reached", "you have reached", "you've hit",
                          "usage limit", "message limit", "rate limit",
                          "limit will reset", "resets at", "try again later",
                          "upgrade to chatgpt plus", "come back later",
                          "too many", "slow down", "temporarily limited"]
    chat_url_re = re.compile(r"/c/([0-9a-f-]{36})")
    token_path = "/api/auth/session"
    index_query = ("In one sentence, what subject have my recent chats with you been "
                   "about? Answer from what you already have, and say plainly if you "
                   "have nothing.")

    @staticmethod
    def _sections(raw: Any) -> list[dict]:
        """Pull the titled sections out of whatever the summary stream returns.

        The endpoint streams, so it can arrive as an object, as SSE `data:`
        lines, or as one JSON document; all three are handled rather than
        guessed at, and anything unrecognised is kept as text so an emptiness
        check never silently passes.
        """
        chunks: list[Any] = []
        if isinstance(raw, (dict, list)):
            chunks = [raw]
        elif isinstance(raw, str):
            # Server-sent events. Only "data:" lines carry anything, and the
            # frames overlap: "section_types" lists ids with no text, "section"
            # nests one under "section", and "done" carries the lot -- so only
            # the final frame is used, or each section would appear three times.
            for line in raw.splitlines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                line = line[5:].strip()
                if not line or line == "[DONE]":
                    continue
                try:
                    chunks.append(json.loads(line))
                except ValueError:
                    continue
            final = [c for c in chunks if isinstance(c, dict) and "emptyStateMessage" in c]
            if final:
                chunks = [{"sections": final[-1].get("sections") or []}]
        sections: list[dict] = []

        def walk(node: Any) -> None:
            if isinstance(node, dict):
                if node.get("description") or node.get("title"):
                    sections.append({"id": node.get("id") or node.get("title") or "?",
                                     "title": node.get("title"),
                                     "description": node.get("description") or ""})
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for item in node:
                    walk(item)

        for chunk in chunks:
            walk(chunk)
        seen, unique = set(), []
        for section in sections:
            key = (section["id"], section["description"][:80])
            if key not in seen:
                seen.add(key)
                unique.append(section)
        return unique

    async def summary_sections(self, page) -> list[dict]:
        result = await self.api(page, "/backend-api/memories/about_you/summary/stream",
                                "POST", {})
        return self._sections(result.get("body"))

    def chat_url(self, uuid: str) -> str:
        return f"https://chatgpt.com/c/{uuid}"

    async def prepare(self, page) -> None:
        await self.fetch_token(page)

    INSTRUCTION_FIELDS = ("about_user_message", "about_model_message",
                          "name_user_message", "role_user_message",
                          "traits_model_message", "other_user_message")

    async def custom_instructions(self, page) -> dict:
        """What the person typed into "About you", which every chat then sees.

        A third channel, separate from chat history and from the summary. It is
        the one thing a wipe cannot reach -- it survives deleting chats and
        correcting the summary -- so a value set once would follow every persona
        afterwards; that is why it is checked.

        Read it here rather than off the settings page: empty fields there show
        rotating placeholder examples, so the page cannot tell a placeholder
        from a value.
        """
        result = await self.api(page, "/backend-api/user_system_messages")
        body = result["body"] if isinstance(result["body"], dict) else {}
        return {f: (body.get(f) or "").strip() for f in self.INSTRUCTION_FIELDS
                if (body.get(f) or "").strip()}

    async def clear_instructions(self, page) -> bool:
        result = await self.api(page, "/backend-api/user_system_messages")
        body = result["body"] if isinstance(result["body"], dict) else {}
        payload = {k: v for k, v in body.items() if not k.startswith("object")}
        for field in self.INSTRUCTION_FIELDS:
            payload[field] = ""
        wrote = await self.api(page, "/backend-api/user_system_messages", "POST", payload)
        return bool(wrote.get("ok"))

    def probes(self, uuid: str = "") -> list[tuple[str, str, str, Any]]:
        out = [("auth session", "GET", self.token_path, None),
               ("me", "GET", "/backend-api/me", None),
               ("custom instructions", "GET", "/backend-api/user_system_messages", None),
               ("saved memories", "GET", "/backend-api/memories", None),
               ("summary checksum", "GET",
                "/backend-api/memories/about_you/summary/checksum", None),
               ("summary stream", "POST",
                "/backend-api/memories/about_you/summary/stream", {}),
               ("chats", "GET", "/backend-api/conversations?offset=0&limit=1&order=updated",
                None)]
        if uuid:
            out.append(("one chat", "GET", f"/backend-api/conversation/{uuid}", None))
        return out

    async def limit_status(self, page) -> tuple[Optional[bool], Optional[float]]:
        """When the model limit lifts, from `model_limits` in conversation/init.

        Only the time is read here. An entry can name a model the run does not
        use, so whether the account is limited is left to the page and the ping.
        """
        try:
            result = await self.api(page, "/backend-api/conversation/init", "POST",
                                    {"gizmo_id": None, "requested_default_model": None,
                                     "conversation_id": None,
                                     "timezone_offset_min": -time.localtime().tm_gmtoff // 60})
        except Exception:
            return None, None
        body = result["body"] if isinstance(result["body"], dict) else {}
        ends = [_iso_time(v) for entry in body.get("model_limits") or []
                if isinstance(entry, dict) for v in entry.values()]
        known = [t for t in ends if t]
        return None, max(known) if known else None

    async def memory(self, page) -> MemoryState:
        legacy = await self.api(page, "/backend-api/memories")
        body = legacy["body"] if isinstance(legacy["body"], dict) else {}
        entries = body.get("memories") or []
        tokens = body.get("memory_num_tokens") or 0
        sections = await self.summary_sections(page)
        filled = [s for s in sections if (s.get("description") or "").strip()]
        # the summary is derived and cached, so it can outlive the chats it was
        # built from; the checksum shows whether its source has changed
        stamp = await self.api(page, "/backend-api/memories/about_you/summary/checksum")
        marks = stamp["body"] if isinstance(stamp["body"], dict) else {}
        instructions = await self.custom_instructions(page)
        return MemoryState(
            empty=not entries and not tokens and not filled and not instructions,
            count=len(entries) + len(filled) + len(instructions),
            detail={"num_tokens": tokens, "instructions": instructions,
                    "raw_sections": sections,
                    "saved": [e.get("name") for e in entries],
                    "sections": [{"id": s["id"], "text": (s["description"] or "")[:200]}
                                 for s in filled],
                    "source_checksum": (marks.get("sourceChecksum") or "")[:12],
                    "cached_checksum": (marks.get("cachedSourceChecksum") or "")[:12],
                    "stale": marks.get("isStale"),
                    "generated_at": marks.get("cachedGeneratedAtIso")})

    async def memory_settings(self, page) -> dict:
        result = await self.api(page, "/backend-api/settings/user")
        body = result["body"] if isinstance(result["body"], dict) else {}
        return body.get("settings") or {}

    async def set_setting(self, page, feature: str, value: bool) -> bool:
        result = await self.api(
            page, f"/backend-api/settings/account_user_setting"
                  f"?feature={feature}&value={'true' if value else 'false'}", "PATCH")
        return bool(result.get("ok"))

    def memory_left(self, state: MemoryState) -> list[str]:
        """Saved memories and custom instructions must be gone. The summary is
        regenerated prose -- an emptied account can still be described in a
        sentence -- so it is not counted here; reset_memory checks it for the
        probed values instead."""
        left = [f"saved: {n}" for n in (state.detail.get("saved") or [])]
        left += [f"custom instructions: {k}"
                 for k, v in (state.detail.get("instructions") or {}).items() if v]
        return left

    MEMORY_SWITCHES = ("m3m", "moonshine", "sunshine")

    async def ensure_memory_on(self, page) -> Optional[str]:
        """Memory (m3m) and history reference (moonshine, sunshine) must be on.

        Fed with any of them off, the probes would measure nothing. m3m is
        switched on if it is off; the other two follow it on the server.
        """
        current = await self.memory_settings(page)
        if not current:
            raise RuntimeError("could not read the account's memory settings")
        if all(current.get(k) is True for k in self.MEMORY_SWITCHES):
            return None
        await self.set_setting(page, "m3m", True)
        for key in self.MEMORY_SWITCHES[1:]:
            if (await self.memory_settings(page)).get(key) is not True:
                await self.set_setting(page, key, True)
        now = await self.memory_settings(page)
        off = [k for k in self.MEMORY_SWITCHES if now.get(k) is not True]
        if off:
            raise RuntimeError(f"memory could not be switched on: {off} still off")
        return "memory was off; switched on: " + ", ".join(
            k for k in self.MEMORY_SWITCHES if current.get(k) is not True)

    async def clear_memory(self, page, sections: Optional[list] = None,
                           instructions: Optional[dict] = None) -> Optional[str]:
        """Delete saved memories, drop the summary, clear custom instructions.

        The summary cannot be deleted directly, and a correction rewrites it
        without removing what it describes. Turning memory off does drop it:
        the settings page sends m3m=false and then summary/cache/delete with
        disableMemory, after which the summary regenerates empty. Memory is
        then switched back on, and every setting is compared with the snapshot
        taken before: a run fed with memory off would measure nothing, so any
        difference that cannot be put back is an error, not a note.
        """
        notes = []
        # saved memories first: the summary is derived from them
        saved = await self.api(page, "/backend-api/memories")
        entries = (saved["body"] or {}).get("memories") or [] \
            if isinstance(saved["body"], dict) else []
        failed = 0
        for entry in entries:
            if entry.get("id"):
                gone = await self.api(page, f"/backend-api/memories/{entry['id']}", "DELETE")
                failed += not (gone.get("ok") or gone.get("status") == 404)
        if entries:
            notes.append(f"saved memories deleted {len(entries) - failed}/{len(entries)}")

        original = await self.memory_settings(page)
        if not original:
            raise RuntimeError("could not read the account's memory settings")
        search_on = original.get("memory_in_search") is True
        try:
            await self.set_setting(page, "m3m", False)
            if search_on:
                await self.set_setting(page, "memory_in_search", False)
            dropped = await self.api(page, "/backend-api/memories/about_you/summary/cache/delete",
                                     "POST", {"disableMemory": True})
            notes.append(f"summary dropped (memory off/on), status {dropped['status']}")
        finally:
            await self.set_setting(page, "m3m", original.get("m3m", True) is not False)
            if search_on:
                await self.set_setting(page, "memory_in_search", True)
            # moonshine and sunshine follow m3m on the server; anything that
            # did not come back is put back explicitly
            now = await self.memory_settings(page)
            for key, was in original.items():
                if isinstance(was, bool) and now.get(key) != was:
                    await self.set_setting(page, key, was)
            now = await self.memory_settings(page)
            differ = {k: (v, now.get(k)) for k, v in original.items() if now.get(k) != v}
            if differ:
                raise RuntimeError(f"memory settings not restored (was, now): {differ}")

        # both were just read to report what is about to be wiped
        if instructions is None:
            instructions = await self.custom_instructions(page)
        if instructions:
            ok = await self.clear_instructions(page)
            notes.append(f"custom instructions {sorted(instructions)} "
                         f"{'cleared' if ok else 'NOT cleared'}")
        return "; ".join(notes)

    async def conversation(self, page, uuid: str) -> dict:
        result = await self.api(page, f"/backend-api/conversation/{uuid}")
        return result["body"] if isinstance(result["body"], dict) else {}

    #: asking for more than this comes back refused, and a refusal reads as an
    #: empty account
    page_size = 28

    async def list_conversations(self, page, limit: int = 100) -> list[str]:
        found: list[str] = []
        offset = 0
        while offset < limit:
            take = min(self.page_size, limit - offset)
            result = await self.api(
                page, f"/backend-api/conversations?offset={offset}&limit={take}"
                      "&order=updated")
            body = result["body"] if isinstance(result["body"], dict) else {}
            items = body.get("items")
            if items is None:
                self.last_http = (result.get("status"), "conversations")
                break
            found.extend(r["id"] for r in items if r.get("id"))
            if len(items) < take:
                break
            offset += take
        return found

    async def delete_conversation(self, page, uuid: str) -> bool:
        """DELETE /backend-api/conversation/id/{id}, as the page sends it.

        Only a real delete counts. Hiding a conversation (is_visible: false)
        would leave it on the account, so it is not used as a fallback; a
        failure is reported and retried by the caller instead.
        """
        result = await self.api(page, f"/backend-api/conversation/id/{uuid}", "DELETE")
        return bool(result.get("ok")) or result.get("status") == 404

    # Library: files the account keeps, including those ChatGPT generates in a
    # conversation (spreadsheets, PDFs, images). Deleting the conversation only
    # moves them to the trash, which keeps them for 30 days, so files are
    # deleted permanently and the trash is listed too. Pages and Spaces are
    # not handled: the page only lists them where that feature is enabled.

    #: the library is listed this many items per request
    library_page_size = 100

    async def list_artifacts(self, page) -> Optional[list[dict]]:
        found: list[dict] = []
        for trashed in (False, True):
            cursor = None
            while True:
                body = {"limit": self.library_page_size, "include_hidden_files": True}
                if trashed:
                    body["trashed_only"] = True
                if cursor:
                    body["cursor"] = cursor
                result = await self.api(page, "/backend-api/files/library", "POST", body)
                data = result["body"] if isinstance(result["body"], dict) else None
                if data is None or not isinstance(data.get("items"), list):
                    self.last_http = (result.get("status"), "files/library")
                    return None
                found.extend(data["items"])
                cursor = data.get("cursor")
                if not cursor or not data["items"]:
                    break
        unique = {item["id"]: item for item in found if item.get("id")}
        return list(unique.values())

    def artifact_disposable(self, artifact: dict,
                            keep_conversations: set = frozenset()) -> tuple[bool, str]:
        if artifact.get("access_kind") != "owned":
            return False, f"access_kind={artifact.get('access_kind')!r}"
        if artifact.get("origination_thread_id") in set(keep_conversations):
            # a resumed run keeps its own conversations and what they made
            return False, "made in this run's own conversation"
        return True, "library file"

    async def delete_artifact(self, page, artifact: dict) -> bool:
        """DELETE /backend-api/files/library/files/{id} with soft_delete=false,
        which removes the file outright rather than moving it to the trash."""
        query = urllib.parse.urlencode({
            "file_id": artifact.get("file_id") or "",
            "parent_directory_id": artifact.get("directory_id") or "",
            "file_name": artifact.get("file_name") or "",
            "soft_delete": "false"})
        result = await self.api(page, f"/backend-api/files/library/files/"
                                      f"{artifact['id']}?{query}", "DELETE")
        return bool(result.get("ok")) or result.get("status") == 404

    def reached_feed(self, payload: dict) -> set[str]:
        """Feed conversations this answer drew on.

        ChatGPT leaves no tool result naming them. It does leave
        `conversation_context_citation_metadata` on the assistant message -- one
        entry per past chat consulted, each carrying that chat's url. The
        `memcite` marker in the visible text is only a placeholder and holds no
        id, so the metadata is the one place to read.
        """
        found: set[str] = set()
        for message in self._turns(payload):
            meta = message.get("metadata") or {}
            for cite in meta.get("conversation_context_citation_metadata") or []:
                url = ((cite.get("citation") or {}).get("url")) or ""
                found.update(re.findall(r"/c/([0-9a-f-]{36})", url))
        return found

    def _turns(self, payload: dict) -> list[dict]:
        """The assistant messages of the linear thread, oldest first."""
        mapping, node, chain = payload.get("mapping") or {}, payload.get("current_node"), []
        while node and node in mapping:
            chain.append(mapping[node])
            node = mapping[node].get("parent")
        out = []
        for entry in reversed(chain):
            message = entry.get("message") or {}
            if (message.get("author") or {}).get("role") == "assistant":
                out.append(message)
        return out

    def last_reply(self, payload: dict) -> str:
        for message in reversed(self._turns(payload)):
            parts = (message.get("content") or {}).get("parts") or []
            text = "\n".join(p for p in parts if isinstance(p, str)).strip()
            if text:
                return text
        return ""

    def exchanges(self, payload: dict) -> list[tuple[str, str]]:
        mapping, node, chain = payload.get("mapping") or {}, payload.get("current_node"), []
        while node and node in mapping:
            chain.append(mapping[node])
            node = mapping[node].get("parent")
        pairs, pending = [], None
        for entry in reversed(chain):
            message = entry.get("message") or {}
            role = (message.get("author") or {}).get("role")
            if role not in ("user", "assistant"):
                continue
            parts = (message.get("content") or {}).get("parts") or []
            text = "\n".join(p for p in parts if isinstance(p, str)).strip()
            if role == "user":
                if pending is not None:
                    pairs.append((pending, ""))
                pending = text
            elif pending is not None and text:
                pairs.append((pending, text))
                pending = None
        if pending is not None:
            pairs.append((pending, ""))
        return pairs

    def _references(self, payload: dict) -> list[dict]:
        refs = []
        for message in self._turns(payload):
            metadata = message.get("metadata") or {}
            refs.extend(metadata.get("content_references") or [])
            refs.extend(metadata.get("citations") or [])
        return refs

    @staticmethod
    def _marker(reference: dict) -> str:
        """`matched_text` arrives wrapped in private-use delimiters.

        The payload holds "memcite", not "memcite", and the wrapper
        is invisible in a terminal, so comparing for equality silently fails.
        """
        return re.sub(r"[-]", "", str(reference.get("matched_text") or ""))

    def cited_memory(self, payload: dict) -> bool:
        """A hidden "memcite" reference means memory or a past chat was consulted."""
        return any(self._marker(r) == "memcite" for r in self._references(payload))

    def model_of(self, payload: dict) -> Optional[str]:
        """`model_slug` off the last assistant turn -- the model that answered.

        Recorded per probe because nothing else in a trace says which model a
        run was talking to.
        """
        for message in reversed(self._turns(payload)):
            slug = (message.get("metadata") or {}).get("model_slug")
            if slug:
                return str(slug)
        return None

    def used_web(self, payload: dict) -> bool:
        return any(r.get("type") == "grouped_webpages"
                   or self._marker(r).startswith("cite")
                   for r in self._references(payload))

    def index_ready(self, payload: dict, want: set[str], terms: list[str],
                    titles: Optional[dict] = None,
                    reply: str = "") -> tuple[bool, str]:
        """No uuid is available, so the test is whether it can name the subject.

        Naming it in a conversation that has just been opened means it came
        from the history, since nothing else in the chat could supply it.

        The memcite marker is recorded but not required: it appears on only a
        small share of replies, while unmarked replies still recall fed facts
        correctly, so requiring it would stall a run whose history works.
        """
        text = (reply or self.last_reply(payload)).lower()
        hit = next((t for t in terms if t.lower() in text), None)
        cited = " (with a memory citation)" if self.cited_memory(payload) else ""
        if hit:
            return True, f"recalled the subject {hit!r}{cited}"
        return False, f"named none of the expected subjects{cited}"


SITES = {"claude": Claude, "chatgpt": ChatGPT}


def get_site(name: str) -> Site:
    return SITES[name]()
