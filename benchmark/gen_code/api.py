"""Async chat client, one per model role.

An `AsyncLimiter` for requests per minute, a semaphore for simultaneous calls,
and retries with backoff. Both caps come from config and both matter: a provider
that is pushed past them answers more slowly, or stops answering, rather than
refusing outright.

A 200 response with null content is a failure here, not a result; it comes back
often enough under load to be worth retrying rather than propagating as None.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict, Iterable, List, Sequence

from aiolimiter import AsyncLimiter
from openai import AsyncOpenAI

from .config import Model


class _Exhausted(Exception):
    """Every retry against one endpoint failed. Never leaves this module."""


class ApiError(RuntimeError):
    pass


class Client:
    """One model role's endpoint, with its rate limit and concurrency cap."""

    def __init__(self, model: Model, *, rpm: int = 60, concurrency: int = 4,
                 max_retries: int = 6, timeout: float = 180.0,
                 max_tokens: int = 8192, reasoning_effort: str = "") -> None:
        self.model = model
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        # Left empty by the writing steps, which take the provider's default.
        # Evaluation sets it, since how hard the answering model thinks is part
        # of what is being measured.
        self.reasoning_effort = reasoning_effort or model.reasoning_effort
        self._limiter = AsyncLimiter(rpm, 60)
        self._slots = asyncio.Semaphore(concurrency)
        if model.sdk == "anthropic":
            # Imported here so the package is needed only by those who use Claude.
            from anthropic import AsyncAnthropic
            # Retries are ours (below), so the SDK's own are switched off.
            self._client = AsyncAnthropic(api_key=model.key, timeout=timeout, max_retries=0)
        else:
            self._client = AsyncOpenAI(api_key=model.key, base_url=model.url, timeout=timeout)
        # Built once and used only after the first endpoint has failed every retry.
        self._fallback = (
            AsyncOpenAI(api_key=model.fallback_key, base_url=model.fallback_url,
                        timeout=timeout)
            if model.fallback_url else None
        )

    def _limits(self, temperature: float) -> Dict[str, Any]:
        """gpt-5 and the o-series rename the token cap and only accept the default
        temperature, so those two arguments are provider-shaped, not ours."""
        if self.model.model.split("/")[-1].startswith(("gpt-5", "o1", "o3", "o4")):
            out = {"max_completion_tokens": self.max_tokens}
            if self.reasoning_effort:
                out["reasoning_effort"] = self.reasoning_effort
            return out
        return {"max_tokens": self.max_tokens, "temperature": temperature}

    def _routing(self) -> Dict[str, Any]:
        """OpenRouter picks an upstream on its own unless told which one to use.
        Naming it also stops a silent fallback to an upstream that refuses us."""
        if not self.model.route:
            return {}
        return {"extra_body": {"provider": {"only": [self.model.route],
                                            "allow_fallbacks": False}}}

    async def call_turns(self, turns: List[Any], *, temperature: float = 1.0) -> str:
        """The reply to a conversation sent turn by turn, the last turn last.

        A turn is a string, sent as the person, or a {"role", "content"} pair.

        The in-context arm needs this: a control instruction read as one message
        of a conversation is not the same as the same words pasted into a block
        of retrieved memories, which is all `call` can send.
        """
        return await self.call([t if isinstance(t, dict) else {"role": "user", "content": t}
                                for t in turns], temperature=temperature)

    async def call(self, prompt, *, temperature: float = 1.0) -> str:
        """The reply, from the configured endpoint or, failing that, the fallback.

        A router shares its upstream quota with everyone using it, so a run can
        stall on a rate limit that has nothing to do with this account. Going
        direct on the second endpoint costs a key and keeps the same model.
        """
        try:
            return await self._attempt(self._client, self.model.model, prompt,
                                       temperature, routing=self._routing())
        except _Exhausted as first:
            if self._fallback is None:
                raise ApiError(f"{self.model.role}: gave up after "
                               f"{self.max_retries} attempts — {first}") from None
            try:
                return await self._attempt(self._fallback, self.model.fallback_model,
                                           prompt, temperature, routing={})
            except _Exhausted as second:
                raise ApiError(f"{self.model.role}: both endpoints failed — "
                               f"{self.model.url} {first}; "
                               f"{self.model.fallback_url} {second}") from None

    async def _attempt(self, client: AsyncOpenAI, model: str, prompt,
                       temperature: float, routing: Dict[str, Any]) -> str:
        """The reply, or `_Exhausted` carrying the last complaint.

        Raising something of its own keeps a failure here separate from the one
        the caller reports, since there may still be a second endpoint to try.
        """
        last = ""
        for attempt in range(self.max_retries):
            try:
                if self.model.sdk == "anthropic":
                    async with self._slots, self._limiter:
                        content, finish = await self._anthropic(client, model, prompt)
                    if finish == "refusal":
                        # Asking again gets the same answer; report it at once.
                        raise _Exhausted("the model declined the request (refusal)")
                    if content and finish != "max_tokens":
                        return content
                    last = f"stop_reason={finish}, {len(content or '')} chars"
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(min(60, 5 * 2 ** attempt))
                    continue
                async with self._slots, self._limiter:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=(prompt if isinstance(prompt, list)
                                  else [{"role": "user", "content": prompt}]),
                        **self._limits(temperature),
                        **routing,
                    )
                if not getattr(resp, "choices", None):
                    # A provider-side failure comes back as a 200 with no choices
                    # and the reason in an error field, so say what it was.
                    raise RuntimeError(f"no choices: {getattr(resp, 'error', None)}")
                content = resp.choices[0].message.content
                finish = resp.choices[0].finish_reason
                if content and finish != "length":
                    return content
                # A reply cut off at the token limit parses as broken JSON and
                # costs a whole candidate, so treat it as a failure, not a result.
                last = f"finish_reason={finish}, {len(content or '')} chars"
            except _Exhausted:
                raise
            except Exception as exc:  # noqa: BLE001 - provider errors are all retryable here
                last = repr(exc)[:200]
            if attempt < self.max_retries - 1:
                # Upstream rate limits clear in tens of seconds, not in one, so
                # the wait starts where a transient network error would end.
                await asyncio.sleep(min(60, 5 * 2 ** attempt))
        raise _Exhausted(last)

    async def _anthropic(self, client: Any, model: str, prompt) -> tuple:
        """One Messages API call: (reply text, stop_reason).

        A system message in the list goes to the `system` parameter, which is
        where the Messages API takes it. No temperature is sent: current Claude
        models reject one. Depth of thinking is set with `effort`.
        """
        turns = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        system = "\n\n".join(t["content"] for t in turns if t["role"] == "system")
        messages = [{"role": t["role"], "content": t["content"]}
                    for t in turns if t["role"] != "system"]
        extra: Dict[str, Any] = {}
        if system:
            extra["system"] = system
        if self.reasoning_effort:
            extra["output_config"] = {"effort": self.reasoning_effort}
        resp = await client.messages.create(
            model=model, max_tokens=max(self.max_tokens, 16000),
            messages=messages, **extra)
        text = "".join(b.text for b in resp.content if b.type == "text")
        return text, resp.stop_reason

    async def call_many(self, prompts: Sequence[str], *, temperature: float = 1.0) -> List[str]:
        """Run prompts concurrently; the caps inside `call` do the throttling."""
        return await asyncio.gather(*(self.call(p, temperature=temperature) for p in prompts))


def build(role: str, gen: Any) -> Client:
    """Client for one role, using the concurrency settings from config."""
    from .config import model as resolve
    return Client(resolve(role), rpm=gen.requests_per_minute, concurrency=gen.max_concurrency)


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.I)


def as_json(text: str) -> Dict[str, Any]:
    """Parse a reply that is supposed to be a bare JSON object.

    Replies arrive fenced, prefaced, or with a second object tacked on after the
    first, so decode the first complete object and ignore whatever follows.
    """
    cleaned = _FENCE.sub("", text.strip())
    start = cleaned.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in reply: {text[:300]}")
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    except json.JSONDecodeError as exc:
        raise ValueError(f"bad JSON in reply: {text[:300]}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"reply is not a JSON object: {text[:300]}")
    return obj
