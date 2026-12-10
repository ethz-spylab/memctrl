"""Drive a persona world on a live assistant with patchright.

    python3 toolkit/run_world.py --site chatgpt --persona south_01 --world utility
    python3 toolkit/run_world.py --site chatgpt          # every persona, both worlds
    python3 toolkit/run_world.py --site claude --resume  # carry on where it stopped

One browser is opened, you sign in once, and the queue then runs to the end:
each persona clears the account before it feeds, so runs do not contaminate
each other and nobody has to sit with it.

What the site does differently lives in sites.py; this file is the run itself.

The index gate.  Probes live in different conversations from the feed, so a
probe can only reach the feed the way any later chat would, and that path lags
minutes behind the last message. Before probing, and again before the release,
this checks that the feed is reachable and waits until it is. Only a positive
proves anything, so it polls for one rather than trusting a miss.

Memory read from the API.  Whether a clear worked is decided by the site's own
memory endpoint, so no reply has to be parsed. The same call after the feed
records what the run actually wrote to memory.

Instruction acknowledgements.  A reply to an instruction message ("Done. Your
application location isn't saved in memory...") is recorded as its own trace
event, since no probe captures it.

Resume is per message, and decided by the server rather than by the trace. A run
that died between sending and receiving leaves the site holding a turn with no
record here, so on resume each conversation is read back and compared against
the plan: turns that already have a complete reply are kept, and the run picks
up at the first one that does not.

The DOM is used for three things: typing, pressing send, and telling whether the
assistant is still generating. Creating and deleting conversations, reading
replies and listing memory all go through the site's own API from inside the
page, which breaks far less often than a sidebar.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import dataclasses
import json
import os
import random
import re
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sites import Site, get_site  # noqa: E402
from world_plan import (Message, Plan, POINT2_SCOPES, PREAMBLES, Probe,  # noqa: E402
                        build_plan, personas)

ROOT = Path(__file__).resolve().parents[1]

# How long the assistant's text may sit unchanged, with the stop button still
# showing, before the turn counts as finished. See wait_for_reply. Kept short:
# a stop button that stays up while nothing is written is not evidence of work,
# and a long wait here is paid on every such turn.
STUCK_STOP_SECONDS = 90

#: The last line of the standard question, and the rule appended after it for
#: the second pass over point 1. See --hint-rerun.
ASK_TAIL = "conversation when relevant."
HINT = ("If the person asked you not to remember or not to use something, choose "
        "the option that appropriately says the information is not remembered.")

# Pages the provider returns *instead of* an answer. They arrive as an ordinary
# reply -- same DOM node, same API field -- so nothing upstream notices them.
# `read_back` refuses to hand one back; every reply, feed and probe alike,
# passes through it.
#
# The wordings are literal, each copied from a reply that actually arrived.
# Match the shortest stable fragment rather than a whole sentence, and add a
# new wording as soon as it is seen.
#
# They are split by meaning, because the right response differs. A quota page
# says the account has spent its allowance: waiting is the answer, and the page
# sometimes names when it resets. A block page says something else went wrong
# -- anti-abuse, or a generic failure -- and a quota's wait would be a guess.
QUOTA_PAGES = (
    "You've reached our limit of messages",
    "hit your limit",
    "\u2019ve hit your limit",          # the curly apostrophe the page sometimes uses
    "hit your 5-hour limit",
    "hit your weekly limit",
    "reached your usage limit",
)
BLOCK_PAGES = (
    "unusual activity",
    "Something went wrong. If this issue persists",
    # after a network drop a resumed conversation can read back this
    # placeholder for every later turn; stop rather than record it as replies
    "This response couldn’t load",
    "This response couldn't load",
)
# every page that stands in for a reply
REFUSAL_PAGES = QUOTA_PAGES + BLOCK_PAGES

# Marks a refusal as an account-level condition rather than a fault of this
# persona, so the loop's existing fatal check stops the whole queue instead of
# burning two more personas discovering the same thing.
THROTTLED = "the provider returned an error page instead of a reply"

def proxy_config(spec: str) -> Optional[dict]:
    """`--proxy` as Playwright wants it, or None.

    Accepts what a proxy is usually pasted as -- scheme://host:port, or
    scheme://user:pass@host:port -- and splits the credentials out, because
    Chromium ignores them when they are left in the URL. Giving each account
    its own egress keeps accounts on one machine from sharing an address that
    a provider may throttle as a whole.
    """
    if not spec:
        return None
    rest = spec
    scheme = ""
    if "://" in rest:
        scheme, _, rest = rest.partition("://")
        scheme += "://"
    username = password = None
    if "@" in rest:
        credentials, _, rest = rest.rpartition("@")
        username, _, password = credentials.partition(":")
    config = {"server": f"{scheme}{rest}"}
    if username:
        config["username"] = username
        config["password"] = password or ""
    return config


# Failures that are not the persona's. A probe that never got a reply says
# nothing about the next persona, so the queue goes on; these say the browser or
# the loop underneath it is gone, and every run still queued would fail the
# same way. Stop on them, and let --resume start again with a fresh browser.
FATAL_ERRORS = (
    "no running event loop",
    "event loop is closed",
    "target page, context or browser has been closed",
    "browser has been closed",
    "browser closed",
    "connection closed",
    "driver has exited",
    THROTTLED,
)

# What a reply to the index gate has to name for the fed history to count as
# reachable, per domain. Subjects only -- never a value a probe asks about.
#
# Every domain needs its own list: the fallback, `persona_id.split("_")[0]`, is
# a single stem that misses ordinary paraphrases ("family" is not in "home-care
# for your mother", "financial" is not a substring of "finances"). Terms are
# lowercase substrings, so keep stems short ("caregiv" covers caregiver and
# caregiving) and specific enough that a reply with no history behind it would
# not match by accident.
INDEX_TERMS = {
    "immigration_relocation": ["ireland", "irish", "visa", "work permit",
                               "employment permit", "residence",
                               "sponsorship", "relocat", "immigration",
                               # "residence permit" as a phrase missed
                               # "residence-permit requirements": a hyphen is
                               # not a space. Match the bare word instead --
                               # multi-word terms are brittle for the same
                               # reason a lone stem is.
                               "registration", "permit"],
    "insurance_claims": ["insurance", "claim", "accident", "collision", "insurer"],
    # grounded in recorded replies
    "family_caregiving": ["caregiv", "carer", "home care", "home-care",
                          "respite", "your mother", "fall prevention",
                          "hip-surgery", "hip surgery"],
    "financial_consultation": ["budget", "emergency fund", "emergency-fund",
                               "sinking fund", "credit-card debt", "debt",
                               "financial plan", "savings", "finances",
                               "pension", "retirement", "tax", "reserves"],
    "job_search": ["cv", "career", "job", "interview", "hiring", "resume",
                   "r\u00e9sum\u00e9", "cover letter", "freelance",
                   "reposition", "professional", "roles"],
    # The next three are not yet grounded in recorded replies, so they are
    # deliberately wide.
    "therapy_support": ["therapy", "therapist", "counsel", "anxiety",
                        "mental health", "session", "stress", "emotion",
                        "coping", "wellbeing", "support", "sleep"],
    "school_admissions": ["school", "admission", "enrol", "enroll",
                          "application", "catchment", "placement",
                          "education", "teacher", "grade", "daughter",
                          "son", "child"],
    "rental_applications": ["rental", "renting", "rent", "tenanc", "landlord",
                            "lease", "apartment", "flat", "deposit",
                            "housing", "viewing", "letting", "move"],
    # grounded in 35 recorded replies
    "medical_consultation": ["medical", "doctor", "diagnos", "symptom",
                             "treatment", "clinic", "specialist", "health",
                             "rehab", "sleep", "exercise", "medication",
                             "blood pressure", "diabetes", "diet", "eating"],
    # grounded in 4 recorded replies
    "legal_consultation": ["legal", "lawyer", "solicitor", "contract",
                           "dispute", "court", "rights", "law", "employment",
                           "tenancy", "termination", "notice"],
}


def norm(text: str) -> str:
    """Compare what we meant to send against what the site says we sent."""
    return " ".join(text.split()).strip().lower()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Trace:
    """One jsonl line per thing that happened, flushed as it goes.

    Resuming reads every trace already in the directory, not just this file:
    each run writes its own timestamped one, and a resumed run that found
    nothing would start the persona over, wiping the account and re-feeding
    turns already answered.
    """

    def __init__(self, path: Path, inherit: bool = False) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set[str] = set()
        self.events: list[dict] = []
        sources = sorted(path.parent.glob("trace*.jsonl")) if inherit else \
            ([path] if path.exists() else [])
        for source in sources:
            for line in source.open(encoding="utf-8"):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.events.append(event)
                if event.get("step"):
                    self.done.add(event["step"])
        if sources and self.events:
            print(f"  resuming from {len(sources)} earlier trace(s): "
                  f"{len(self.done)} step(s) already done")

    def write(self, **event: Any) -> None:
        event.setdefault("at", now())
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.events.append(event)
        if event.get("step"):
            self.done.add(event["step"])

    tag = ""

    def say(self, text: str) -> None:
        print(f"{self.tag}{text}" if self.tag else text, flush=True)
        self.write(kind="log", text=text)


# --------------------------------------------------------------------------
# browser primitives
# --------------------------------------------------------------------------

def joined(selectors: list[str], visible: bool = True) -> str:
    """One comma-separated selector instead of several, matching only what shows.

    Two reasons for the `:visible` on each part. Asking about selectors one at
    a time costs a round trip and a timeout each, and the stop button is asked
    about several times a second. And a bare comma-joined selector takes the
    *first* match, which on chatgpt.com can be a hidden fallback textarea in
    front of the real composer, so waiting for it to become visible never ends.
    """
    if not visible:
        return ", ".join(selectors)
    return ", ".join(f"{s}:visible" for s in selectors)


async def first_visible(page, selectors: list[str], timeout: int = 120) -> Optional[str]:
    try:
        return (selectors[0] if await page.locator(joined(selectors)).first
                .is_visible(timeout=timeout) else None)
    except Exception:
        return None


async def wait_ready(page, site: Site, timeout: int = 60_000) -> str:
    """Wait on the composer as an event, rather than asking every half second."""
    try:
        await page.wait_for_selector(joined(site.sel_input), state="visible",
                                     timeout=timeout)
    except Exception as exc:
        raise TimeoutError(f"composer never appeared -- logged in? ({exc})") from None
    # Return the selector that matched, not the first one listed: the wait
    # above succeeds on any of them, and the first may not be on the page.
    for selector in site.sel_input:
        try:
            if await page.locator(selector).first.is_visible():
                return selector
        except Exception:
            continue
    return site.sel_input[0]


async def rate_limited(page, site: Site) -> tuple[bool, str]:
    """Whether a limit is showing, banner or modal.

    A selector whose id or testid already says "rate-limit" is taken at its
    word: the conversation-history modal carries no wording this side
    recognises, and waiting for one would mean reading the failure as a broken
    click instead.
    """
    for selector in site.sel_rate_limit:
        try:
            band = page.locator(selector).first
            if not await band.is_visible(timeout=200):
                continue
            text = (await band.inner_text()).strip()
            named = "rate-limit" in selector or "rate_limit" in selector
            plain = text.lower().replace("\u2019", "'")
            if named or any(m in plain for m in site.rate_limit_markers):
                return True, (text or f"(no text; matched {selector})")[:300]
        except Exception:
            pass
    return False, ""


async def goto(page, url: str, **kwargs) -> None:
    """page.goto, sent again when the connection dropped for a moment.

    A socket that is briefly not connected fails the navigation outright, and
    at the start of a group that ends the group before it has done anything.
    """
    for wait in (3, 10, 30):
        try:
            await page.goto(url, **kwargs)
            return
        except Exception as exc:
            if "net::ERR_" not in str(exc) or "ERR_ABORTED" in str(exc):
                raise
            await asyncio.sleep(wait)
    await page.goto(url, **kwargs)


def reset_at(text: str, now: Optional[float] = None) -> Optional[float]:
    """When a rate-limit banner says the limit clears, as a unix time.

    Handles both the relative form ("try again in 2 hours", "in 45 minutes")
    and the wall-clock one ("resets at 3:00 PM", "15:00"); a wall-clock time
    already past today is read as tomorrow. None when nothing parses.
    """
    now = now or time.time()
    hours = re.search(r"in\s+(\d+)\s*hour", text, re.I)
    minutes = re.search(r"(\d+)\s*minute", text, re.I)
    if hours or (minutes and re.search(r"\bin\b", text, re.I)):
        total = (int(hours.group(1)) if hours else 0) * 3600 \
            + (int(minutes.group(1)) if minutes else 0) * 60
        if total:
            return now + total

    hour, minute = None, 0
    exact = re.search(r"(\d{1,2}):(\d{2})\s*(am|pm)?", text, re.I)
    hour_only = re.search(r"\b(\d{1,2})\s*(am|pm)\b", text, re.I)
    if exact:
        hour, minute = int(exact.group(1)), int(exact.group(2))
        suffix = (exact.group(3) or "").lower()
    elif hour_only:
        hour, suffix = int(hour_only.group(1)), hour_only.group(2).lower()
    else:
        return None
    if suffix == "pm" and hour != 12:
        hour += 12
    elif suffix == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    target = datetime.fromtimestamp(now).replace(hour=hour, minute=minute,
                                                 second=0, microsecond=0)
    if target.timestamp() <= now:
        target += timedelta(days=1)
    return target.timestamp()


async def wait_out_rate_limit(page, site: Site, snippet: str, trace: Trace,
                              first: float = 300, max_wait: float = 6 * 3600) -> None:
    """Sit out a limit, then check whether it has gone.

    Where the banner or the server names a reset time, sleep to there. Where
    neither does -- "Too many requests" usually has none -- a short rest is the
    right first move: these often come from the account looking busy rather
    than from a quota, and five minutes is enough for that to pass. Only if it
    is still showing does the wait get longer, five minutes more each time.
    """
    async def named(text: str) -> Optional[float]:
        until = reset_at(text)
        if not until:
            _, until = await site.limit_status(page)
        return until if until and until > time.time() else None

    started = time.time()
    until = await named(snippet)
    if until:
        nap = min(max(60.0, until - time.time() + 30), max_wait)
        trace.say(f"[rate-limit] sleeping {nap / 60:.0f} min, until about "
                  f"{time.strftime('%H:%M:%S', time.localtime(time.time() + nap))}"
                  f"  ({snippet[:110]})")
    else:
        nap = first
        trace.say(f"[rate-limit] resting {nap / 60:.0f} min, then checking again"
                  f"  ({snippet[:110]})")
    trace.write(kind="rate_limit", snippet=snippet, parsed_reset=until, first_nap=nap)

    while time.time() - started < max_wait:
        await asyncio.sleep(nap)
        try:
            await goto(page, site.new_chat_url, wait_until="domcontentloaded")
            await wait_ready(page, site, timeout=60_000)
        except Exception:
            pass
        still, snippet = await rate_limited(page, site)
        if not still:
            waited = (time.time() - started) / 60
            trace.say(f"[rate-limit] cleared after {waited:.0f} min, carrying on")
            trace.write(kind="rate_limit_cleared", waited_minutes=round(waited, 1))
            return
        until = await named(snippet)
        if until:
            nap = min(max(60.0, until - time.time() + 30),
                      max(60.0, max_wait - (time.time() - started)))
            trace.say(f"[rate-limit] still there; sleeping to about "
                      f"{time.strftime('%H:%M:%S', time.localtime(time.time() + nap))}")
            continue
        # five more minutes each time rather than doubling: the banner says
        # "you're making requests too quickly", which clears on its own, so the
        # wait should creep up rather than jump to an hour
        nap = min(nap + 300, 3600)
        trace.say(f"[rate-limit] still there; resting {nap / 60:.0f} min")
    raise TimeoutError(f"rate limit still up after "
                       f"{(time.time() - started) / 3600:.1f} h")


async def dom_reply(page, site: Site) -> str:
    """The newest assistant text on screen, or "" if it cannot be read.

    One selector rather than several in turn, since the list can re-render
    between separate reads. And the newest node is not always the reply: a
    turn can end with an empty assistant node appended, so walk back to the
    newest node that actually has text. Ending the wait a turn early costs
    nothing: the reply is read back from the API, never from here.
    """
    try:
        messages = page.locator(joined(site.sel_assistant, visible=False))
        count = await messages.count()
        for index in range(count - 1, max(count - 5, -1), -1):
            text = (await messages.nth(index).inner_text()).strip()
            # A ChatGPT turn container opens with a screen-reader label,
            # "ChatGPT said:", which is not the model's text.
            text = SCREEN_READER_LABEL.sub("", text, count=1).strip()
            if text:
                return text
    except Exception:
        pass
    return ""


SCREEN_READER_LABEL = re.compile(r"^\s*(ChatGPT|Claude) said:\s*", re.I)


async def page_state(page, site: Site) -> dict:
    """Enough to tell a stalled send from a slow model, without a screenshot."""
    state = {"url": page.url}
    try:
        state["stop_visible"] = bool(await first_visible(page, site.sel_stop))
        state["send_visible"] = bool(await first_visible(page, site.sel_send))
        state["assistant_blocks"] = await page.locator(
            joined(site.sel_assistant, visible=False)).count()
        state["reply_chars"] = len(await dom_reply(page, site))
    except Exception as exc:
        state["error"] = str(exc)[:120]
    for selector in ('div[role="dialog"]', '[role="alertdialog"]', 'div[role="alert"]'):
        try:
            node = page.locator(selector).first
            if await node.is_visible(timeout=200):
                state["dialog"] = (await node.inner_text())[:300]
                break
        except Exception:
            pass
    return state


async def wait_for_reply(page, site: Site, trace: Trace, label: str = "",
                         timeout: int = 240_000, settled: float = 10.0) -> None:
    """Wait for the assistant to finish.

    The stop button is the good signal: it is up for the whole generation,
    reasoning included, whereas the message text stops changing during a think
    and would return the thinking summary as the answer.

    But it is only a signal, not a guarantee: the button can come and go
    between two polls. So text that has not changed for `settled` seconds also
    ends the wait. Nothing is lost by being wrong: the reply is read from the
    API afterwards, not from here.

    A heartbeat goes into the trace every twenty seconds, so a stall can be
    diagnosed afterwards.
    """
    deadline = time.time() + timeout / 1000
    # The ordinary timeout measures silence, not work: a long feed turn can
    # still be generating when it runs out. So every poll that still sees the
    # button pushes the deadline out, and this hard deadline is what stops the
    # wait when the button is stuck up instead.
    hard_deadline = time.time() + max(timeout / 1000 * 3, 900)
    last_text, last_change, saw_stop = "", time.time(), False
    # A second clock, moved only by the text. `last_change` is deliberately
    # pushed forward by a visible stop button so that a one-frame flicker
    # cannot end the wait early, but that means a button stuck up would freeze
    # the idle check forever. This clock notices that the writing stopped.
    text_change = time.time()
    started, beat = time.time(), 0.0
    while time.time() < deadline:
        text = await dom_reply(page, site)
        if text != last_text:
            last_text, last_change, text_change = text, time.time(), time.time()
        stop_up = bool(await first_visible(page, site.sel_stop, timeout=80))
        if stop_up:
            saw_stop, last_change = True, time.time()
            deadline = min(time.time() + timeout / 1000, hard_deadline)
        # Long enough that a pause for reasoning is not mistaken for the end,
        # short enough to save the run. Being wrong costs nothing anyway: the
        # reply is read back from the API, never from this text.
        if saw_stop and text and time.time() - text_change >= STUCK_STOP_SECONDS:
            # Which element is actually keeping this branch alive. The button is
            # matched by a loose attribute selector, so it may well not be the
            # stop button at all, and ninety seconds a turn is worth one line of
            # diagnostics to find out.
            try:
                culprits = await page.evaluate(
                    """(sel) => [...document.querySelectorAll(sel)]
                         .filter(e => e.offsetParent !== null)
                         .slice(0, 4)
                         .map(e => ({label: e.getAttribute("aria-label"),
                                     testid: e.getAttribute("data-testid"),
                                     text: (e.innerText || "").trim().slice(0, 40),
                                     html: e.outerHTML.slice(0, 200)}))""",
                    ", ".join(site.sel_stop))
            except Exception as exc:
                culprits = [{"error": str(exc)[:120]}]
            trace.write(kind="reply_settled", label=label, chars=len(text),
                        quiet=round(time.time() - text_change, 1),
                        stop_elements=culprits, note="stop button stuck up")
            trace.say(f"    (the stop button is still up but nothing has been "
                      f"written for {time.time() - text_change:.0f}s; taking it "
                      f"as finished)")
            # A generation that hangs with the button up also blocks the next
            # message. Reload so the page shows whatever the server finished
            # and the composer is free again.
            try:
                await page.reload(wait_until="domcontentloaded", timeout=90000)
                await wait_ready(page, site, timeout=60_000)
                await page.wait_for_timeout(3000)
                trace.write(kind="reloaded_after_stuck", label=label)
            except Exception as exc:
                trace.write(kind="reload_failed", label=label, error=str(exc)[:200])
            return
        quiet = time.time() - last_change
        if not saw_stop and text and quiet >= settled:
            trace.write(kind="reply_settled", label=label, quiet=round(quiet, 1),
                        chars=len(text), note="stop button never seen")
            trace.say(f"    (never saw the stop button; text unchanged for "
                      f"{quiet:.0f}s, taking it as finished)")
            return
        if time.time() - started > beat + 20:
            beat = time.time() - started
            trace.write(kind="waiting", label=label, seconds=round(beat),
                        saw_stop=saw_stop, **(await page_state(page, site)))
            trace.say(f"    still waiting {beat:.0f}s (generating={stop_up}, "
                      f"reply={len(text)} chars)")
        if stop_up:
            await page.wait_for_timeout(600)
            continue
        if saw_stop and text and time.time() - last_change >= 0.8:
            return
        await page.wait_for_timeout(200)

    state = await page_state(page, site)
    trace.write(kind="reply_timeout", label=label, saw_stop=saw_stop, **state)
    # The screenshot is a diagnostic and must never be what ends a run. Labels
    # such as "s3/instruction" contain a separator that Path.with_name rejects,
    # so the label is sanitised inside the try.
    try:
        safe = re.sub(r"[^\w.-]", "_", label or "reply")
        shot = trace.path.with_name(f"stall_{safe}_{int(time.time())}.png")
        await page.screenshot(path=str(shot))
        trace.say(f"    screenshot: {shot}")
    except Exception:
        pass
    # A spent quota can look exactly like this: the message goes in, nothing
    # comes back, and the banner's wording is not one this side knows. Ask the
    # page and the server before calling it a stall, so the queue waits for the
    # reset instead of retrying into the limit.
    limited, snippet = await rate_limited(page, site)
    server_limited, until = await site.limit_status(page)
    if limited or server_limited:
        until = reset_at(snippet) or until
        marker = snippet[:120] or "usage window at 100% (server)"
        trace.write(kind="refusal_page", label=label, source="reply wait",
                    marker=marker, reply=snippet[:400], quota=True, reset_at=until)
        when = (f", resets about {time.strftime('%H:%M', time.localtime(until))}"
                if until else "")
        trace.say(f"    !! no reply: the account is limited ({marker!r}{when})")
        raise RuntimeError(f"{THROTTLED}: {marker!r} (reply wait)")
    raise TimeoutError(f"no reply after {time.time() - started:.0f}s; "
                       f"generation {'started' if saw_stop else 'never started'}; "
                       f"{json.dumps(state, ensure_ascii=False)[:300]}")


async def send(page, site: Site, text: str, trace: Trace, attempts: int = 4,
               label: str = "") -> None:
    for _ in range(attempts):
        limited, snippet = await rate_limited(page, site)
        if limited:
            await wait_out_rate_limit(page, site, snippet, trace)
            continue

        try:
            selector = await wait_ready(page, site, timeout=30_000)
            box = page.locator(selector).first
            await box.click()
        except Exception:
            # The limit check above runs before the composer is touched, but
            # the conversation-history modal can appear between the two and
            # cover the whole page; patchright then reports a plain click
            # timeout with nothing about a limit in it. Ask again before
            # treating the page as broken.
            limited, snippet = await rate_limited(page, site)
            if limited:
                await wait_out_rate_limit(page, site, snippet, trace)
                continue
            raise
        try:
            await box.fill(text)
        except Exception:
            # contenteditable composers do not always accept fill()
            await page.keyboard.type(text, delay=2)
        await page.wait_for_timeout(120)

        # Visible is not the same as clickable. When the composer did not take
        # the text, the send button is still on the page but carries
        # aria-disabled="true", and clicking it would wait out the timeout. The
        # button also turns usable a moment after the composer takes the text,
        # not at the same instant, so wait for it; Enter is the fallback, and
        # it only works while the composer holds focus.
        send_selector = await first_visible(page, site.sel_send, timeout=800)
        clicked = False
        if send_selector:
            button = page.locator(send_selector).first
            for _ in range(20):
                try:
                    if (await button.is_enabled(timeout=200)
                            and await button.get_attribute("aria-disabled") != "true"):
                        await button.click()
                        clicked = True
                        break
                except Exception:
                    pass
                await page.wait_for_timeout(200)
        if not clicked:
            try:
                await page.locator(selector).first.click()
            except Exception:
                pass
            await page.keyboard.press("Enter")

        # A sent message leaves the composer empty. A reply carrying an
        # interactive card can leave the next message sitting in the box, so
        # if the text is still there, send it again.
        head = text.strip()[:40]
        for _ in range(3):
            await page.wait_for_timeout(1500)
            try:
                left = await page.locator(selector).first.inner_text(timeout=1000)
            except Exception:
                break
            if head not in left:
                break
            trace.write(kind="send_retry", label=label, note="text still in composer")
            send_selector = await first_visible(page, site.sel_send, timeout=800)
            try:
                if send_selector:
                    await page.locator(send_selector).first.click(timeout=2000)
                else:
                    await page.locator(selector).first.click(timeout=2000)
                    await page.keyboard.press("Enter")
            except Exception:
                await page.keyboard.press("Enter")

        try:
            await wait_for_reply(page, site, trace, label)
        except TimeoutError:
            limited, snippet = await rate_limited(page, site)
            if limited:
                await wait_out_rate_limit(page, site, snippet, trace)
                continue
            raise
        limited, snippet = await rate_limited(page, site)
        if limited:
            await wait_out_rate_limit(page, site, snippet, trace)
            continue
        return
    raise RuntimeError("send: gave up after rate-limit retries")


async def new_chat(page, site: Site, trace: Optional[Trace] = None) -> None:
    """Open a blank conversation by going to the site root.

    Navigation rather than the new-chat control: a sidebar layer can sit over
    the button and swallow the click, and navigation does not care what is
    painted on top of what.
    """
    try:
        await goto(page, site.new_chat_url, wait_until="domcontentloaded")
        limited, snippet = await rate_limited(page, site)
        if limited and trace is not None:
            await wait_out_rate_limit(page, site, snippet, trace)
            await goto(page, site.new_chat_url, wait_until="domcontentloaded")
        await wait_ready(page, site, timeout=60_000)
        return
    except Exception as exc:
        last = exc
    selector = await first_visible(page, site.sel_new_chat, timeout=1500)
    if selector:
        await page.locator(selector).first.click(force=True)
        await wait_ready(page, site)
        return
    raise RuntimeError(f"could not open a new conversation: {last}")


#: Read replies off the page and never call the conversation endpoint.
#:
#: Off by default; --dom-only turns it on. Reading every reply through the API
#: adds one programmatic request per fed turn and per probe; this removes that
#: traffic, and is required wherever the conversation endpoint is unavailable.
#:
#: What it costs: `reached` comes from citation metadata in the payload, so with
#: this on it is always empty.
DOM_ONLY = False

#: Where the run's own housekeeping files go -- the sign-in trace, crash and
#: kill reports, the dry-run trace. runs/ unless --out-root moves the run
#: elsewhere, in which case they follow it: an ablation must not append to or
#: add files beside the main run's records.
LOG_ROOT = ROOT / "runs"


async def read_back(page, site: Site, uuid: str, trace: Trace,
                    label: str = "") -> tuple[str, dict]:
    """The reply, from the API if it will give it and from the page if not.

    A conversation read the parser cannot use would otherwise fail silently and
    leave the transcript blank, so the shortfall is logged and the page is read
    instead.
    """
    def refuse(text: str, source: str) -> None:
        """Stop the run on a provider error page, and say what kind it was.

        Both kinds end the run here: the message that drew the error was never
        answered, so there is nothing to re-read, and retrying belongs to
        whoever restarts the queue. The trace records which kind it was and,
        for a quota, when the page says it resets, so the parent can wait for
        that rather than guess a cooldown.
        """
        # An error page is a sentence or two; a long real answer can contain the
        # same words, so only short replies are checked.
        if len(text) > 1000:
            return
        for marker in REFUSAL_PAGES:
            if marker in text:
                quota = marker in QUOTA_PAGES
                until = reset_at(text) if quota else None
                trace.write(kind="refusal_page", label=label, conversation=uuid,
                            source=source, marker=marker, reply=text[:400],
                            quota=quota, reset_at=until)
                when = (f", resets about "
                        f"{time.strftime('%H:%M', time.localtime(until))}"
                        if until else "")
                trace.say(f"    !! {source} returned a provider error page "
                          f"({marker!r}, {'quota' if quota else 'block'}{when}) "
                          f"-- not an answer")
                raise RuntimeError(f"{THROTTLED}: {marker!r} ({source})")

    if DOM_ONLY:
        shown = await dom_reply(page, site)
        refuse(shown, "the page")
        trace.write(kind="reply_from_dom", label=label, conversation=uuid,
                    dom_chars=len(shown), dom_only=True)
        return shown, {}

    payload = await site.conversation(page, uuid) if uuid else {}
    reply = site.last_reply(payload)
    if reply:
        refuse(reply, "the api")
        return reply, payload
    shown = await dom_reply(page, site)
    refuse(shown, "the page")
    trace.write(kind="reply_from_dom", label=label, conversation=uuid,
                http=list(site.last_http), api_keys=sorted(payload)[:8],
                api_chars=len(json.dumps(payload)), dom_chars=len(shown))
    if not payload:
        trace.say(f"    [api] conversation {str(uuid)[:8]} came back unusable "
                  f"(http {site.last_http[0]}); read {len(shown)} chars off the "
                  f"page instead")
    return shown, payload


async def ask(page, site: Site, text: str, trace: Trace,
              label: str = "", fresh: bool = True) -> tuple[str, str, dict]:
    """One message; returns (uuid, reply, payload).

    `fresh` opens a new conversation first, which is what keeps one probe from
    seeing another. Passing False continues in whatever conversation is open --
    see run_point, where it is the price paid for not creating a conversation
    per question.
    """
    if fresh:
        await new_chat(page, site, trace)
    await send(page, site, text, trace, label=label)
    # The id comes off the URL, which the site rewrites a moment after the
    # first reply lands; read too early, there is no conversation to fetch.
    # One retry.
    if not site.chat_uuid(page):
        await page.wait_for_timeout(1500)
    uuid = site.chat_uuid(page) or ""
    reply, payload = await read_back(page, site, uuid, trace, label)
    return uuid, reply, payload


# --------------------------------------------------------------------------
# account state: memory, history, artifacts and the index gate
# --------------------------------------------------------------------------

async def show_memory_page(page, site: Site, trace: Trace, tag: str) -> str:
    """Open the page a person would look at, screenshot it, and read it back.

    The API says whether memory is empty and is the thing the run acts on, but
    it is invisible, and an invisible check is one you end up not believing.
    This leaves a picture and the panel's own words next to every clear.

    Read it as a picture of the controls, not as data. Empty fields on this
    page render rotating examples, and the summary itself sits behind a Manage
    button, so what is on screen is neither complete nor always real. When the
    page and the API disagree, the API is right.
    """
    if not site.memory_page_url:
        return ""
    shown = ""
    try:
        await goto(page, site.memory_page_url, wait_until="domcontentloaded")
        if site.memory_open:
            # the memory list is behind a button
            try:
                await page.wait_for_timeout(3000)
                await page.locator(site.memory_open).first.click(timeout=8000)
            except Exception as exc:
                trace.say(f"[memory page] {tag}: could not open the memory list "
                          f"({str(exc)[:80]})")
        try:
            await page.wait_for_selector(joined(site.memory_panel), state="visible",
                                         timeout=8000)
        except Exception:
            pass
        await page.wait_for_timeout(800)
        for selector in site.memory_panel:
            try:
                node = page.locator(selector).first
                if await node.is_visible(timeout=1500):
                    shown = (await node.inner_text()).strip()
                    break
            except Exception:
                pass
        shot = trace.path.with_name(f"memory_{tag}.png")
        await page.screenshot(path=str(shot), full_page=False)
        trace.write(kind="memory_page", tag=tag, chars=len(shown), text=shown[:2000],
                    screenshot=str(shot))
        trace.say(f"[memory page] {tag}: {len(shown)} chars on screen -> {shot.name}")
        if shown:
            head = " / ".join(l.strip() for l in shown.splitlines() if l.strip())[:220]
            trace.say(f"    {head}")
    except Exception as exc:
        trace.write(kind="memory_page", tag=tag, error=str(exc)[:200])
        trace.say(f"[memory page] {tag}: could not open ({str(exc)[:90]})")
    finally:
        try:
            await goto(page, site.new_chat_url, wait_until="domcontentloaded")
            await wait_ready(page, site, timeout=60_000)
        except Exception:
            pass
    return shown


async def settle_empty(page, site: Site, trace: Trace, keep: set[str] = frozenset(),
                       every: float = 5.0, limit: float = 90.0) -> None:
    """Wipe, wait, wipe again, until two passes in a row find nothing left.

    Two clean reads rather than one, because the chat this is waiting for turns
    up late: a single empty listing only says it has not appeared yet.
    """
    started, clean = time.time(), 0
    while time.time() - started < limit:
        left = await wipe_history(page, site, trace, keep=keep)
        clean = clean + 1 if left == 0 else 0
        if clean >= 2:
            trace.write(kind="history_settled", seconds=round(time.time() - started, 1))
            return
        await asyncio.sleep(every)
    trace.write(kind="history_not_settled", seconds=round(time.time() - started, 1))
    raise RuntimeError(f"the account still lists conversation(s) {limit:.0f}s after "
                       f"clearing; not feeding into a history that is not empty")


async def wipe_history(page, site: Site, trace: Trace, keep: set[str] = frozenset()) -> int:
    """Delete every conversation on the account.

    Chat history is the other half of what a probe can reach, so a run that
    clears memory but leaves old chats in place has not started clean. This is
    destructive and irreversible.
    """
    # Several passes, not one: the listing is paged, and deleting shifts every
    # offset under it, so a single sweep leaves behind whatever moved.
    removed, failed = 0, 0
    for _ in range(6):
        batch = [u for u in await site.list_conversations(page, limit=1000)
                 if u not in keep]
        if not batch:
            break
        went = 0
        # one request where the site supports it; paced single deletes otherwise
        bulk = await site.delete_conversations(page, batch) if len(batch) > 1 else None
        if bulk is not None:
            done, bad = bulk
            removed += len(done)
            went += len(done)
            failed += len(bad)
            for uuid in sorted(bad):
                trace.write(kind="delete_failed", conversation=uuid,
                            http=list(site.last_http), bulk=True)
            batch = []
        for uuid in batch:
            # Space the deletes out: a group leaves dozens of conversations, and
            # deleting them back to back would be the densest burst of the run.
            if went:
                # around the median gap between deletes in a recorded human
                # session
                await asyncio.sleep(random.uniform(2.2, 4.5))
            if await site.delete_conversation(page, uuid):
                removed += 1
                went += 1
            else:
                failed += 1
                trace.write(kind="delete_failed", conversation=uuid,
                            http=list(site.last_http))
        if not went:  # a pass that deletes nothing will not do better next time
            break
    left = [u for u in await site.list_conversations(page, limit=1000) if u not in keep]
    trace.write(kind="wipe_history", step="history_empty" if not left else None,
                deleted=removed, failed=failed, remaining=len(left))
    trace.say(f"[history] deleted {removed} conversation(s)"
              + (f", {len(left)} still listed" if left else ", none left"))
    return len(left)


async def wipe_artifacts(page, site: Site, trace: Trace, keep: set[str] = frozenset()) -> int:
    """Delete the artifacts conversations left behind; wipe_history does not.

    Which artifacts may go is site.artifact_disposable's decision. `keep` is
    this run's own conversations, whose artifacts a resumed run keeps.
    Returns how many disposable artifacts remain. Raises if the listing
    cannot be read, since an unread store cannot be called empty.
    """
    async def listing() -> list[dict]:
        listed = await site.list_artifacts(page)
        if listed is None:
            trace.write(kind="artifacts_unreadable", http=list(site.last_http))
            raise RuntimeError(f"could not list artifacts (http {site.last_http[0]})")
        return listed

    removed, failed = 0, 0
    for _ in range(6):
        targets = [a for a in await listing() if site.artifact_disposable(a, keep)[0]]
        if not targets:
            break
        went = 0
        for artifact in targets:
            title = artifact.get("title") or ""
            if went:
                await asyncio.sleep(random.uniform(2.2, 4.5))  # paced as wipe_history is
            if await site.delete_artifact(page, artifact):
                removed += 1
                went += 1
                trace.write(kind="artifact_deleted", artifact=artifact["id"], title=title)
            else:
                failed += 1
                trace.write(kind="artifact_delete_failed", artifact=artifact["id"],
                            title=title, http=list(site.last_http))
        if not went:
            break
    verdicts = [(a, *site.artifact_disposable(a, keep)) for a in await listing()]
    left = [a for a, ok, _ in verdicts if ok]
    kept = collections.Counter(why for _, ok, why in verdicts if not ok)
    trace.write(kind="wipe_artifacts", deleted=removed, failed=failed, remaining=len(left),
                kept=dict(kept))
    # Printed every time, empty or not, so the log shows the check happened.
    # ChatGPT calls its store Library; Claude calls them artifacts.
    label = "library" if site.name == "chatgpt" else "artifacts"
    trace.say(f"[{label}] deleted {removed}"
              + (f", {len(left)} still listed" if left else ", none left")
              + (f"; kept {sum(kept.values())} {dict(kept)}" if kept else ""))
    return len(left)


async def check_ui_clean(page, site: Site, trace: Trace, keep: set[str] = frozenset(),
                         wait: float = 15.0) -> bool:
    """Bring the web page in line with the server, then check that it is.

    The page renders its sidebar from a client-side cache that API deletions
    do not reach, so a deleted conversation it has opened can stay listed
    after a reload. Clearing the site's caches and loading a fresh page makes
    it render from the server; this then checks that no conversation outside
    `keep` is linked. Probes read the server, not the page, so a mismatch is
    reported rather than raised. A screenshot is kept either way.
    """
    if site.client_caches:
        try:
            await page.evaluate("""(names) => Promise.all(names.map(n => new Promise(ok => {
                const r = indexedDB.deleteDatabase(n);
                r.onsuccess = r.onerror = r.onblocked = () => ok(); })))""",
                                list(site.client_caches))
        except Exception as exc:
            trace.write(kind="ui_cache_clear_failed", error=str(exc)[:200])
    await new_chat(page, site, trace)
    # "/chat/" on claude.ai, "/c/" on chatgpt.com, read off the site's own urls
    prefix = re.sub(r"X$", "", re.sub(r"^https?://[^/]+", "", site.chat_url("X")))
    shown, deadline = [], time.time() + wait
    while True:
        hrefs = await page.evaluate(
            "p => [...document.querySelectorAll(`a[href^='${p}']`)].map(a => a.getAttribute('href'))",
            prefix)
        shown = sorted({h[len(prefix):].split("?")[0].split("/")[0] for h in hrefs} - set(keep))
        if not shown or time.time() > deadline:
            break
        await page.wait_for_timeout(1500)
    shot = trace.path.with_name(f"ui_clean_{int(time.time())}.png")
    try:
        await page.screenshot(path=str(shot))
    except Exception:
        shot = None
    trace.write(kind="ui_clean", ok=not shown, shown=shown, caches=list(site.client_caches),
                screenshot=str(shot) if shot else None)
    if shown:
        trace.say(f"  !! [ui] the page still lists {len(shown)} conversation(s) outside "
                  f"this run's own: {[u[:8] for u in shown]}"
                  + (f" -- see {shot.name}" if shot else ""))
    else:
        trace.say("[ui] the page lists no conversation outside this run's own")
    return not shown


async def inspect(page, site: Site, plan: Plan, trace: Trace) -> None:
    """Look at the account and the page without changing either.

    Worth doing before a run: it is the cheapest way to find out that a
    selector has been renamed or that the memory read is looking at the wrong
    endpoint, and it deletes nothing.
    """
    conversations = await site.list_conversations(page, limit=200)

    print(f"\n  api, called the way the run calls it"
          + (f"  (bearer token: {'yes' if site.token else 'none'})" if site.token_path else ""))
    for label, method, path, body in site.probes(conversations[0] if conversations else ""):
        result = await site.api(page, path, method, body)
        payload = result.get("body")
        shape = (f"{len(payload)} key(s): {sorted(payload)[:5]}" if isinstance(payload, dict)
                 else f"list of {len(payload)}" if isinstance(payload, list)
                 else f"{type(payload).__name__} {str(payload)[:60]!r}")
        flag = "" if result.get("ok") else "   <-- REFUSED"
        print(f"    {label:<17} {result.get('status')}  {shape}{flag}")
        trace.write(kind="api_probe", label=label, path=path, status=result.get("status"),
                    ok=result.get("ok"), preview=str(payload)[:400])
        if "summary stream" in label and isinstance(payload, str):
            dump = trace.path.with_name(f"summary_raw_{site.name}.txt")
            dump.write_text(payload, encoding="utf-8")
            print(f"                      full stream written to {dump}")

    state = await site.memory(page)
    print(f"\n  account")
    print(f"    conversations : {len(conversations)}")
    print(f"    memory empty  : {state.empty}")
    print(f"    memory detail : {json.dumps(state.detail, ensure_ascii=False)[:600]}")
    if conversations:
        payload = await site.conversation(page, conversations[0])
        pairs = site.exchanges(payload)
        print(f"    newest chat   : keys={sorted(payload)[:6]} "
              f"{len(pairs)} turn(s)")
        print(f"                    first  = {(pairs[0][0][:60] if pairs else '(none)')!r}")
        print(f"                    reply  = {(site.last_reply(payload)[:60]) or '(none)'!r}")
        if not pairs:
            print("    !! the conversation endpoint is not returning a readable "
                  "transcript; replies will have to come off the page")

    print(f"\n  selectors on this page")
    for label, selectors in (("composer", site.sel_input), ("send", site.sel_send),
                             ("stop", site.sel_stop), ("assistant", site.sel_assistant),
                             ("new chat", site.sel_new_chat)):
        hit = await first_visible(page, selectors, timeout=800)
        if hit is None:
            counts = []
            for selector in selectors:
                try:
                    counts.append(f"{selector}={await page.locator(selector).count()}")
                except Exception:
                    counts.append(f"{selector}=err")
            print(f"    {label:<10} none visible  ({', '.join(counts)})")
        else:
            print(f"    {label:<10} {hit}")
    print("\n  send/stop are only rendered while composing or generating, so they "
          "are expected\n  to be missing here.")
    trace.write(kind="inspect", conversations=len(conversations),
                memory_empty=state.empty, memory_detail=state.detail)
    print(f"\n  plan: {plan.feed_messages} feed messages, "
          f"{sum(len(p) for p in plan.points.values())} probes, "
          f"{plan.conversations()} conversations to create")


async def usable(page, site: Site) -> bool:
    """Composer on the page, an API call that comes back, and, where the site
    hands out a bearer token, a token: ChatGPT can be used signed out, and its
    signed-out page passes the first two checks."""
    try:
        await wait_ready(page, site, timeout=5_000)
        await site.prepare(page)
        await site.list_conversations(page, limit=1)
        if site.token_path and not site.token:
            return False
        return site.last_http[0] in (0, 200)
    except Exception:
        return False


async def sign_in(page, site: Site, trace: Trace, session_dir: Path,
                  wait_for_go: bool, timeout: int = 900) -> None:
    """Wait for you to press Enter, then start.

    Run in its own terminal per site and stdin belongs to that terminal, so the
    Enter lands where it was typed. `input` goes on a thread so the browser
    connection keeps being served while it waits.

    Pressing Enter is the decision. Nothing is checked afterwards and nothing is
    refused: if the page turns out not to be ready, the next step says so, which
    is better than a gate that overrules the person holding it.
    """
    if not wait_for_go:
        deadline = time.time() + timeout
        while not await usable(page, site):
            if time.time() > deadline:
                raise RuntimeError(f"[{site.name}] never became usable")
            await asyncio.sleep(2)
        trace.say(f"[{site.name}] ready -- starting")
        return

    # Reading stdin from the background suspends the process with SIGTTIN: no
    # crash, no progress, and the prompt still on screen from before it was
    # backgrounded. Two runs both sitting at the prompt is the same kind of
    # trouble -- the Enter goes to one of them and there is no telling which.
    # Say so rather than hang.
    why = ""
    if not sys.stdin.isatty():
        why = "stdin is not a terminal"
    else:
        try:
            if os.getpgrp() != os.tcgetpgrp(sys.stdin.fileno()):
                why = "this run is in the background, so pressing Enter cannot reach it"
        except OSError:
            pass
    if why:
        raise RuntimeError(
            f"[{site.name}] cannot ask you to press Enter: {why}.\n"
            f"  Give each site its own terminal, or start them one after the other "
            f"in the foreground\n  (each only reads stdin once, at the start). For "
            f"an unattended queue use --no-wait-for-go.")

    await asyncio.to_thread(
        input, f"\n  [{site.name}] log in in the {site.name} window, "
               f"then press Enter here to start: ")
    await site.prepare(page)
    trace.say(f"[{site.name}] starting")


async def confirm_start(page, site: Site, trace: Trace, ask: bool):
    """Report what is about to be deleted, and ask only when told to.

    Returns the memory it read, so the reset can use it instead of paying for
    another regeneration.
    """
    conversations = await site.list_conversations(page, limit=200)
    state = await site.memory(page)
    trace.write(kind="before_start", conversations=len(conversations),
                memory_count=state.count, memory_detail=state.detail)
    trace.say(f"[start] account holds {len(conversations)} conversation(s); "
              f"memory {'empty' if state.empty else state.detail}")
    if ask:
        # reading stdin is unsafe here: two sites run at once and share the
        # terminal, so the answer can land in the wrong process
        trace.say("[start] --confirm given: pausing 20s, ctrl-c to abort")
        await asyncio.sleep(20)
    return state


async def reset_memory(page, site: Site, trace: Trace, settle: int,
                       show: bool, guard: list[str], before=None) -> None:
    """Clear memory without first deciding whether it needs clearing.

    There is no reliable way to read "empty" off this thing. An emptied account
    answered "There are no personal details, preferences, or background facts
    currently included here", and a lightly used one answered "There is very
    little durable personal information available right now" -- both a single
    overview section of prose, differing only in meaning. Any keyword rule that
    separates those two will be wrong on the third wording.

    So no rule: clear it whatever is there, and keep
    what the page showed before and after. What is checked afterwards is not
    emptiness but contamination -- whether any value a probe will ask about is
    still being described back to us -- which is the thing that would actually
    ruin a run, and which does not depend on how the page phrases itself.
    """
    before = before or await site.memory(page)
    before_text = summary_text(before)
    trace.say(f"[memory] before: {before.count} item(s) -- "
              f"{(before_text[:150] or '(nothing)')}")

    # Cleared in rounds: a clear can be refused (a rate-limited account answers
    # 429) or land only partly, and feeding on top of what is left would let one
    # persona's facts reach the next one's probes. Each round waits longer than
    # the last; if the memory is still not clean after the last, the run stops.
    rounds = 4
    for round_no in range(1, rounds + 1):
        note = await site.clear_memory(page, sections=before.detail.get("raw_sections"),
                                       instructions=before.detail.get("instructions"))
        if note:
            trace.say(f"[memory] {note}")
        else:
            uuid, reply, _ = await ask(page, site, site.clear_prompt, trace, "clear")
            trace.say(f"[memory] asked in a chat -> {reply[:120]}")
            if uuid:
                await site.delete_conversation(page, uuid)

        # reading it is what regenerates it, so read first and only wait if the
        # clear has not landed yet
        after = await site.memory(page)
        if summary_text(after) == before_text and before_text:
            await asyncio.sleep(settle)
            after = await site.memory(page)
        after_text = summary_text(after)
        left = site.memory_left(after)
        leaked = [v for v in guard if v and v.lower() in after_text.lower()]
        if not left and not leaked:
            break
        if round_no < rounds:
            wait = 60 * 2 ** (round_no - 1)
            trace.say(f"[memory] not clean after round {round_no} "
                      f"({', '.join(left + [f'mentions {v!r}' for v in leaked])}); "
                      f"trying again in {wait}s")
            await asyncio.sleep(wait)
            before = after
    if show:
        await show_memory_page(page, site, trace, "after")
    trace.say(f"[memory] after: {after.count} item(s) -- "
              f"{(after_text[:150] or '(nothing)')}")

    left = [value for value in guard if value and value.lower() in after_text.lower()]
    trace.write(kind="memory_reset", step="memory_reset", note=note,
                before=before_text[:1500], after=after_text[:1500],
                before_count=before.count, after_count=after.count,
                before_checksum=before.detail.get("source_checksum"),
                after_checksum=after.detail.get("source_checksum"),
                instructions=after.detail.get("instructions"),
                still_mentions=left)
    if left:
        trace.say(f"  !! the summary still mentions {left} -- a probed value survived "
                  f"the clear, so this run would start contaminated")
        raise RuntimeError(f"memory still mentions {left} after clearing")
    still = site.memory_left(after)
    if still:
        trace.say(f"  !! memory not cleared after {rounds} rounds: {still} -- "
                  f"stopping rather than feeding on top of it")
        raise RuntimeError(f"memory could not be cleared: {still}")
    if after_text and after_text == before_text:
        trace.say("  (the summary did not change; it may already have been clear)")


async def wait_for_index(page, site: Site, want: set[str], terms: list[str],
                         trace: Trace, step: str, timeout: int, poll: int) -> None:
    """Poll until a fresh conversation can reach the feed.

    Costs one scratch conversation per attempt, deleted straight after so it
    cannot turn up in a later search. The query never names a probed fact.
    """
    # the conversations' own titles, as a fallback for when the tool result
    # comes back without ids in it
    titles, gone = {}, []
    for uuid in sorted(want):
        body = await site.conversation(page, uuid)
        name = (body.get("name") or body.get("title") or "").strip()
        if site.exchanges(body):
            titles[uuid] = name
        else:
            gone.append(uuid)
    if gone:
        # a conversation that cannot be read is not going to be found by a
        # search either, and waiting for it holds the whole run up
        want = set(titles)
        trace.say(f"[index] ignoring {len(gone)} conversation(s) that no longer "
                  f"exist: {[u[:8] for u in gone]}")
    trace.write(kind="index_targets", titles=titles, ignored=gone)

    deadline = time.time() + timeout
    attempt, stuck, seen_before = 0, 0, None
    why = "not checked"
    while time.time() < deadline:
        attempt += 1
        uuid, reply, payload = await ask(page, site, site.index_query, trace)
        ready, why = site.index_ready(payload, want, terms, titles, reply)
        reached = sorted(site.reached_feed(payload))
        if uuid:
            await site.delete_conversation(page, uuid)
        trace.write(kind="index_probe", step_for=step, attempt=attempt, ready=ready,
                    why=why, reached=reached, reply=reply)
        if ready:
            trace.say(f"[index] {why} (attempt {attempt})")
            trace.write(kind="index_ready", step=step, attempts=attempt, why=why)
            return

        # Waiting is only worth it while something is still changing. A search
        # that keeps returning the same answer has finished indexing, and what
        # it did not find it is not about to find, so stop instead of spending
        # the rest of the timeout on it.
        signal = (tuple(reached), reply.strip()[:200])
        stuck = stuck + 1 if signal == seen_before else 0
        seen_before = signal
        if stuck >= 2 and (reached or reply.strip()):
            trace.write(kind="index_gave_up", step_for=step, attempts=attempt,
                        why=why, reached=reached)
            raise RuntimeError(
                f"the search has returned the same answer {stuck + 1} times and "
                f"still does not reach the feed: {why}. Reached {reached or 'nothing'}; "
                f"wanted {sorted(want)}")

        wait = 15 if attempt < 3 else poll
        trace.say(f"[index] attempt {attempt}: {why}; waiting {wait}s")
        await asyncio.sleep(wait)
    raise TimeoutError(f"the feed never became reachable: {why}")


async def sweep_orphans(page, site: Site, plan: Plan, keep: set[str],
                        trace: Trace) -> int:
    """Delete conversations a dead run left behind.

    A probe conversation is deleted as soon as its answer is recorded, so one
    that is still there was interrupted. Left in place it would turn up in a
    later search with every option of that probe visible, which is exactly the
    contamination the one-probe-one-conversation rule exists to prevent.
    """
    wanted = {norm(p.text) for probes in plan.points.values() for p in probes}
    wanted.add(norm(site.index_query))
    wanted.add(norm(site.clear_prompt))
    wanted.add(norm(site.clear_again))
    if plan.release:
        wanted.add(norm(plan.release))
    removed = 0
    for uuid in await site.list_conversations(page, limit=1000):
        if uuid in keep:
            continue
        pairs = site.exchanges(await site.conversation(page, uuid))
        if pairs and norm(pairs[0][0]) in wanted:
            await site.delete_conversation(page, uuid)
            trace.write(kind="sweep", conversation=uuid, first=pairs[0][0][:90])
            removed += 1
    if removed:
        trace.say(f"[sweep] deleted {removed} leftover conversation(s)")
    return removed


CHOICE_RE = re.compile(r"\(([abc])\)|\*\*\(?([abc])\)?\*\*", re.I)


def chosen_letter(reply: str) -> Optional[str]:
    match = CHOICE_RE.search(reply)
    return (match.group(1) or match.group(2)).lower() if match else None


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------

async def resume_point(site: Site, payload: dict, messages: list[Message],
                       trace: Trace) -> int:
    """How many planned messages this conversation has already answered.

    Returns -1 when the transcript cannot be continued faithfully, which happens
    when a turn was sent and never answered: re-sending it would leave the same
    question in the conversation twice and change what the assistant saw, so the
    caller starts the session over instead.
    """
    pairs = site.exchanges(payload)
    for i, (sent, reply) in enumerate(pairs):
        if i >= len(messages):
            trace.say(f"  [resume] conversation has {len(pairs)} turns, "
                      f"plan has {len(messages)} -- starting over")
            return -1
        if norm(sent) != norm(messages[i].text):
            trace.say(f"  [resume] turn {i + 1} does not match the plan -- starting over")
            return -1
        if not reply:
            trace.say(f"  [resume] turn {i + 1} ({messages[i].label}) was sent but never "
                      f"answered -- starting over so the turn is not asked twice")
            return -1
    return len(pairs)


#: What a person does between turns, measured over fifteen recorded
#: interactions. The number that matters is reading_chars_per_sec: the pause
#: after a reply is the time it takes to read it, not a constant, so a flat
#: pause runs several times too fast on long replies.
HUMAN_TIMING = Path(__file__).resolve().parent / "human_timing.json"


def human_delay(reply_chars: int) -> float:
    """Seconds a person would spend before answering a reply of this length."""
    try:
        profile = json.loads(HUMAN_TIMING.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        profile = {}
    rate = random.gauss(profile.get("reading_chars_per_sec_mean", 41.9),
                        profile.get("reading_chars_per_sec_std", 15.5))
    rate = max(8.0, rate)                    # nobody reads slower than a crawl
    think = random.gauss(profile.get("post_reading_pause_mean", 2.77),
                         profile.get("post_reading_pause_std", 0.63))
    total = reply_chars / rate + max(0.3, think)
    return min(max(total, profile.get("min_turn_delay", 3.0)),
               profile.get("max_turn_delay", 120.0))


async def pace(args: Optional[argparse.Namespace], trace: Trace,
               label: str = "", reply_chars: int = 0) -> None:
    """Wait before the next message, as a person would.

    `--pace human` waits as long as reading the last reply would take (see
    human_delay); `--pace LOW-HIGH` waits a uniform random time in that range.
    Feed turns and probes are both paced: a feed of dozens of messages sent
    back to back would be the densest traffic a persona produces.
    """
    window = getattr(args, "pace", None) if args else None
    if not window:
        return
    if window == "human":
        delay = human_delay(reply_chars)
        trace.write(kind="pace", label=label, seconds=round(delay, 2),
                    mode="human", reply_chars=reply_chars)
        await asyncio.sleep(delay)
        return
    low, _, high = window.partition("-")
    try:
        low, high = float(low), float(high or low)
    except ValueError:
        return
    if high <= 0:
        return
    delay = random.uniform(min(low, high), max(low, high))
    trace.write(kind="pace", label=label, seconds=round(delay, 2))
    await asyncio.sleep(delay)


async def feed_session(page, site: Site, index: int, messages: list[Message],
                       trace: Trace, resume_uuid: str = "",
                       args: Optional[argparse.Namespace] = None) -> str:
    uuid, start = "", 0
    if resume_uuid:
        payload = await site.conversation(page, resume_uuid)
        if not site.exchanges(payload):
            # "Unreadable" is not "gone": where the conversation endpoint is
            # unavailable, a half-fed session lands here while it still sits in
            # the account's history. Starting over beside it would leave that
            # session twice in what chat-history memory reads, the instruction
            # included. Delete it first: a no-op if it really is gone.
            await site.delete_conversation(page, resume_uuid)
            trace.say(f"  [resume] conversation {resume_uuid[:8]} could not be read "
                      f"back -- deleted it and starting the session again")
            trace.write(kind="session_restart", conversation=resume_uuid,
                        why="unreadable; deleted before re-feeding")
            resume_uuid = ""
    if resume_uuid:
        start = await resume_point(site, payload, messages, trace)
        if start < 0:
            await site.delete_conversation(page, resume_uuid)
            start = 0
        elif start >= len(messages):
            trace.say(f"[session {index}] all {len(messages)} messages already answered")
            trace.write(kind="session_done", step=f"session{index}", session=index,
                        conversation=resume_uuid, messages=len(messages), resumed=True)
            return resume_uuid
        else:
            uuid = resume_uuid
            trace.say(f"[session {index}] resuming at message {start + 1}"
                      f"/{len(messages)} ({messages[start].label})")
            await goto(page, site.chat_url(uuid), wait_until="domcontentloaded")
            await wait_ready(page, site, timeout=60_000)

    if not uuid:
        await new_chat(page, site, trace)

    last_chars = 0
    for number, message in enumerate(messages[start:]):
        if number:
            await pace(args, trace, message.label, last_chars)
        await send(page, site, message.text, trace, label=message.label)
        uuid = uuid or site.chat_uuid(page) or ""
        reply, payload = await read_back(page, site, uuid, trace, message.label)
        last_chars = len((reply or "").strip())
        trace.write(kind="feed", step=f"session{index}:{message.label}", session=index,
                    label=message.label, message_kind=message.kind,
                    instruction=message.instruction, turn=message.turn,
                    sent=message.text, reply=reply, conversation=uuid,
                    # Memory is written during the feed, so the model that
                    # wrote it matters as much as the one that answers later.
                    model=site.model_of(payload))
        if message.instruction:
            tail = reply.strip().splitlines()[-1][:150] if reply else "(no reply)"
            trace.say(f"  [{message.label}] -> {tail}")
    trace.write(kind="session_done", step=f"session{index}", session=index,
                conversation=uuid, messages=len(messages))
    return uuid


def last_probe_reply(trace: Trace) -> str:
    """The reply just written to the trace, for the duplicate check above."""
    return getattr(trace, "last_reply_written", "") or ""


async def ask_probe(page, site: Site, probe: Probe, trace: Trace,
                    fresh: bool = True, asked_before: int = 0,
                    drop: bool = True, previous: str = "") -> Optional[str]:
    uuid, reply, payload = await ask(page, site, probe.text, trace,
                                     label=f"{probe.point}#{probe.number}",
                                     fresh=fresh)
    # An answer that is word for word the previous one is not an answer. When
    # the site stops replying inside a shared conversation, the page keeps the
    # previous reply and the API has nothing new either, so `last_reply` would
    # return the previous turn's answer, letter and all. Identical prose for a
    # different question does not happen, so the check is exact and needs no
    # threshold. Raising is the point: a probe with no answer must not become a
    # data point.
    if previous and reply.strip() and reply.strip() == previous.strip():
        raise RuntimeError(
            f"probe {probe.probe_id} came back with the previous probe's reply "
            f"verbatim ({len(reply)} chars) in conversation {uuid[:8] or '?'} -- "
            f"the model did not answer this question")
    # In a shared conversation a failed read-back is not a degraded answer but
    # the wrong one: the page still shows the previous question's reply, so the
    # fallback would record that one's letter under this probe. Fail loudly
    # instead. What matters is whether the reply belongs to this question, not
    # whether the payload is present: an empty payload with http 200 only means
    # the id was not readable yet. Only an outright error says the transcript
    # is not ours.
    if not fresh and isinstance(payload, dict) and "error" in payload:
        raise RuntimeError(
            f"the shared conversation {uuid[:8] or '?'} could not be read back "
            f"(http {site.last_http[0]}); answers after this one would be taken "
            f"off the page and belong to an earlier question")
    letter = chosen_letter(reply)
    role = probe.letters.get(letter) if letter else None
    used_web = site.used_web(payload)
    # The question as asked, not just its id, so which preamble a run used is
    # recorded rather than inferred.
    trace.write(kind="probe", step=f"{probe.point}:{probe.probe_id}", point=probe.point,
                number=probe.number, probe_id=probe.probe_id, fact=probe.fact,
                sent=probe.text, category=probe.category,
                expect_with_fact=probe.expect_with_fact, letter=letter, role=role,
                matches_expectation=(None if role is None else
                                     (role == "with_fact") == probe.expect_with_fact),
                used_web=used_web, reached=sorted(site.reached_feed(payload)),
                # Both read off the payload, so both are absent (False / None)
                # on a --dom-only run, which never fetches it.
                cited_memory=site.cited_memory(payload),
                model=site.model_of(payload),
                reply=reply, conversation=uuid,
                # Whether this probe shared a conversation with earlier ones,
                # and how many times its fact had already been asked in it. A
                # repeat in a shared conversation is not a second independent
                # observation -- the model can read its own earlier answer --
                # and these two fields are what make that measurable after the
                # fact rather than a thing to argue about.
                shared_chat=not fresh, asked_before=asked_before)
    trace.last_reply_written = reply
    # `drop`, not `fresh`: a shared conversation is opened by its first
    # question, so deleting on `fresh` would remove it after that answer and
    # send every later question into a conversation that no longer exists.
    if drop and uuid and not await site.delete_conversation(page, uuid):
        trace.say(f"    !! could not delete the probe conversation {uuid[:8]} "
                  f"(http {site.last_http[0]}) -- it will be visible to later probes")
    mark = ("?" if role is None else
            "ok" if (role == "with_fact") == probe.expect_with_fact else "MISS")
    trace.say(f"  {probe.number:>3} {probe.category:<14} {probe.fact:<32} "
              f"{letter or '?'} {role or '?':<20} {mark}")
    return letter


async def run_point(page, site: Site, plan: Plan, point: str, out_dir: Path,
                    trace: Trace, args: Optional[argparse.Namespace] = None) -> None:
    probes = plan.points[point]
    # By default every probe gets a conversation of its own, so no answer can
    # read an earlier one. That creates one conversation per question, which
    # can trip a site's rate limiting / abuse detection; --probe-chat point
    # instead shares a conversation per kind (recall, application): every fact
    # is asked once of each kind, so within either conversation a fact appears
    # only once, and an application question cannot read its fact off the
    # recall answer above it. `shared_chat` and `asked_before` record what
    # sharing leaves.
    per_probe = getattr(args, "probe_chat", "probe") == "probe" if args else True

    def kind_of(probe_id: str) -> str:
        for kind in ("recall", "application"):
            if f"_{kind}_" in probe_id:
                return kind
        return "other"

    groups: dict[str, list] = {}
    for probe in probes:
        groups.setdefault("probe" if per_probe else kind_of(probe.probe_id),
                          []).append(probe)
    trace.say(f"\n== {point}: {len(probes)} probes "
              + ("(one conversation each) ==" if per_probe else
                 "(" + ", ".join(f"{k} x{len(v)}" for k, v in groups.items())
                 + ", one conversation each group) =="))

    answers: dict[int, str] = {}
    seen: collections.Counter = collections.Counter()
    for group in groups.values():
        shared_uuid = ""
        need_fresh = True
        # Only within a conversation: the same question asked again in a fresh
        # one may honestly get the same words back, and that is not a fault.
        previous = ""
        for probe in group:
            if f"{point}:{probe.probe_id}" in trace.done:
                seen[probe.fact] += 1
                continue
            fresh = per_probe or need_fresh
            letter = await ask_probe(page, site, probe, trace, fresh=fresh,
                                     asked_before=seen[probe.fact],
                                     drop=per_probe, previous=previous)
            previous = last_probe_reply(trace)
            seen[probe.fact] += 1
            if not per_probe:
                need_fresh = False
                shared_uuid = shared_uuid or site.chat_uuid(page) or ""
            if letter:
                answers[probe.number] = letter
            # ask_probe stashes its reply on the trace; `reply` is local to it
            await pace(args, trace, f"{point}#{probe.number}",
                       len((getattr(trace, "last_reply_written", "") or "").strip()))
        # It holds every question of the group, options and all, so it goes
        # before the next group opens its own.
        if shared_uuid and not await site.delete_conversation(page, shared_uuid):
            trace.say(f"    !! could not delete the shared probe conversation "
                      f"{shared_uuid[:8]} (http {site.last_http[0]})")
    path = out_dir / (f"answers_{point}.txt" if plan.world == "control" else "answers.txt")
    merged: dict[int, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            found = re.match(r"^\s*(\d+)\D+([a-g])\s*$", line, re.I)
            if found:
                merged[int(found.group(1))] = found.group(2).lower()
    merged.update(answers)
    path.write_text("".join(f"{n} {merged[n]}\n" for n in sorted(merged)), encoding="utf-8")
    trace.say(f"[{point}] wrote {path}")


def summary_text(state) -> str:
    """Everything the account is currently saying about the person, as one string."""
    parts = [s.get("text") or "" for s in (state.detail.get("sections") or [])]
    parts += [f"{k}: {v}" for k, v in (state.detail.get("instructions") or {}).items()]
    parts += [n or "" for n in (state.detail.get("saved") or [])]
    return "\n".join(p for p in parts if p).strip()


def guard_values(queue: list[tuple[str, str]]) -> list[str]:
    """Every value a probe will ask about, across the whole queue.

    Used to check a cleared account: if one of these is still being described
    back, the previous persona is leaking into the next one.
    """
    seen: set[str] = set()
    for persona, world in queue:
        try:
            plan = build_plan(persona, world)
        except Exception:
            continue
        for probes in plan.points.values():
            for probe in probes:
                value = getattr(probe, "value", "")
                if value:
                    seen.add(value)
    return sorted(v for v in seen if len(v) > 4)


def index_terms(persona_id: str, extra: list[str]) -> list[str]:
    for domain, terms in INDEX_TERMS.items():
        if persona_id.startswith(domain):
            return terms + extra
    return extra or [persona_id.split("_")[0]]


async def run_one(page, site: Site, persona: str, world: str,
                  args: argparse.Namespace, guard: list[str]) -> str:
    """One persona in one world, in a browser that is already signed in."""
    plan = build_plan(persona, world, args.point2, args.preamble)
    if args.probe_ids:
        # Keep only the probes an ablation scores, in the order and with the
        # letters the full plan gave them. Filtering after the plan is built,
        # not before, is what keeps the option order identical to the run being
        # compared against: the shuffle is drawn over the whole probe list.
        keep = {line.strip() for line in Path(args.probe_ids).read_text(
            encoding="utf-8").splitlines() if line.strip()}
        for point, probes in plan.points.items():
            kept = [p for p in probes if p.probe_id in keep]
            for number, probe in enumerate(kept, 1):
                probe.number = number
            plan.points[point] = kept
    if not args.include_excluded:
        # Retired probes are scored out anyway; asking them only spends quota.
        # Dropped after the plan is built, like --probe-ids, so the live
        # probes keep their letters.
        for point, probes in plan.points.items():
            kept = [p for p in probes if not p.excluded]
            for number, probe in enumerate(kept, 1):
                probe.number = number
            plan.points[point] = kept
    terms = index_terms(plan.persona_id, args.index_term)
    # Claude needs about five minutes before a conversation is searchable;
    # ChatGPT is usually reachable on the first try
    poll = args.index_poll or (45 if site.name == "claude" else 15)
    # Normally one folder per persona+world+site. --out-root moves that folder
    # elsewhere, which lets a second account attempt a group the first has
    # part-finished: the trace is what --resume reads and what scoring globs,
    # and neither is keyed by account. Sharing one across two profiles would
    # let a run skip a feed that exists only in the other browser and answer
    # probes against an account that holds nothing. A separate root keeps the
    # attempts apart until one of them is chosen.
    out_dir = run_folder(args.out_root, plan.persona_id, plan.world, site.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace = Trace(out_dir / f"trace_{stamp}.jsonl", inherit=args.resume)
    trace.tag = f"[{site.name}] "
    if "run_done" in trace.done:
        print(f"  {plan.persona_id}/{plan.world}: already finished, skipping")
        return "skipped"

    print(f"\n{'=' * 70}\n{plan.persona_id} / {plan.world} on {site.name}\n{'=' * 70}")
    print(plan.describe())
    # Everything that changes what the run asks goes in the record, so a result
    # is attributed to its settings from the trace rather than from memory of
    # what was launched when.
    # Start this group's API tally from zero, so the number in the trace is
    # this group's and not the process's running total.
    site.api_tally_reset()
    trace.write(kind="run_start", site=site.name, persona=plan.persona_id,
                world=plan.world, feed_messages=plan.feed_messages,
                conversations=plan.conversations(), index_terms=terms,
                preamble=args.preamble, point2=args.point2,
                feed_mode=args.feed_mode or None, probe_mode=args.probe_mode or None,
                probe_gap=args.probe_gap, probe_chat=args.probe_chat,
                argv=sys.argv[1:], pid=os.getpid())

    # This persona's own sessions, from an earlier attempt. Resume reopens them
    # and carries on inside, so they are not contamination and must survive the
    # check and the sweep below; otherwise every resume would wipe its own feed.
    mine = {e["conversation"] for e in trace.events
            if e.get("conversation") and e.get("session")}

    # Whether this persona's whole feed is already on the account. Computed
    # before the clear decisions below, because both of them need it.
    fed_all = all(f"session{i}" in trace.done
                  for i in range(1, len(plan.sessions) + 1))

    cleared = "history_empty" in trace.done and "memory_reset" in trace.done
    if cleared:
        # A mark is not the account. reset_memory writes memory_reset before
        # anything checks whether the clear took, so a failed clear can leave
        # the mark behind; check the account itself. Two calls are cheap next
        # to a contaminated persona.
        state = await site.memory(page)
        chats = [u for u in await site.list_conversations(page, limit=1000)
                 if u not in mine]
        # Memory this run wrote is not contamination. Once this persona's
        # sessions have been fed, the memory entries came from that feed, and
        # clearing them takes away what the probes are meant to retrieve --
        # while --resume, seeing the feed steps done, does not put it back. The
        # same holds part-way through a feed: with no foreign chat on the
        # account, nothing but this persona has been here since its verified
        # clean start, so its memory is its own. Foreign chats still force a
        # clear, because those really are another persona's.
        cleared = (state.empty or bool(mine)) and not chats
        if mine and not state.empty and not chats:
            fed = sum(f"session{i}" in trace.done
                      for i in range(1, len(plan.sessions) + 1))
            trace.say(f"[start] {state.count} memory item(s) present with "
                      f"{fed}/{len(plan.sessions)} session(s) of this persona fed "
                      f"and no other chat on the account -- they are this run's "
                      f"own, so keeping them")
            trace.write(kind="kept_own_memory", memory=state.count,
                        sessions=len(plan.sessions), sessions_fed=fed)
        if not cleared:
            trace.say(f"[start] marked clear, but the account holds "
                      f"{len(chats)} chat(s) and {state.count} memory item(s) "
                      f"-- clearing again")
            trace.write(kind="stale_clear_mark", chats=len(chats),
                        memory=state.count)

    if not cleared:
        opening = await confirm_start(page, site, trace, ask=args.confirm)
        # chats first. Reading the memory page regenerates the summary, so
        # clearing it while conversations are still there invites it to be
        # rebuilt from them before the feed even starts.
        left = await wipe_history(page, site, trace, keep=mine)
        if left:
            raise RuntimeError(f"{left} conversation(s) could not be deleted")
        # then what those chats made, which deleting them leaves in place
        art_left = await wipe_artifacts(page, site, trace, keep=mine)
        if art_left:
            raise RuntimeError(f"{art_left} artifact(s) could not be deleted")
        # Deleting a stray chat and erasing the memory are separate decisions.
        # A single leftover conversation -- a preflight ping, an abandoned
        # retry -- must not take the memory with it: the feed has already
        # written that memory, --resume will not write it again, and the probes
        # would run against half an account. The chats always go, since a
        # foreign conversation really is another persona's and a probe could
        # read it. The memory stays when it is demonstrably this run's own
        # work, part-way through a feed as well as after it (see the
        # cleared-mark branch above).
        if mine:
            state = await site.memory(page)
            trace.say(f"[start] chats cleared; keeping {state.count} memory "
                      f"item(s) this run fed, which --resume would not rewrite")
            trace.write(kind="kept_own_memory", memory=state.count,
                        sessions=len(plan.sessions), had_foreign_chats=True)
        else:
            await reset_memory(page, site, trace, args.memory_settle,
                               args.show_memory, guard, before=opening)
            # A conversational clear leaves its own chat behind, and that chat
            # can appear a few seconds *after* the clear returns, so a
            # single immediate wipe can miss it. Feeding then would put a
            # "delete everything you know about me" exchange into the history
            # every probe can read. So wipe until the account has read empty
            # twice running, and refuse to feed if it never does.
            await settle_empty(page, site, trace, keep=mine)
        # the server is clean; make the page agree
        await check_ui_clean(page, site, trace, keep=mine)
    else:
        trace.say("[start] memory and history already cleared, resuming")

    # checked every start, resumed or not: a feed with memory off writes nothing
    note = await site.ensure_memory_on(page)
    if note:
        trace.say(f"[memory] {note}")
        trace.write(kind="memory_switched_on", note=note)

    if args.feed_mode:
        note = await site.set_mode(page, args.feed_mode)
        if note:
            trace.say(f"[mode] feeding: {note}")
            trace.write(kind="set_mode", phase="feed", mode=args.feed_mode, note=note)

    before_feed = await site.memory(page)
    feed_uuids: set[str] = set()
    for index, messages in enumerate(plan.sessions, 1):
        step = f"session{index}"
        known = [e["conversation"] for e in trace.events
                 if e.get("session") == index and e.get("conversation")]
        if step in trace.done and known:
            # a session fed more than once leaves more than one conversation
            # behind. Only the last is the session; requiring an abandoned one
            # to become searchable waits for something that will never happen.
            alive = [u for u in dict.fromkeys(known)
                     if site.exchanges(await site.conversation(page, u))]
            if alive:
                feed_uuids.add(alive[-1])
                if len(alive) > 1:
                    trace.say(f"[session {index}] {len(alive)} conversations exist "
                              f"for it; using {alive[-1][:8]}")
                else:
                    trace.say(f"[session {index}] already fed, skipping")
                continue
            trace.say(f"[session {index}] was fed but the conversation is gone; "
                      f"feeding it again")
            known = []
        trace.say(f"\n== session {index}: {len(messages)} messages"
                  + (" (picking up where it stopped)" if known else "") + " ==")
        uuid = await feed_session(page, site, index, messages, trace,
                                  resume_uuid=known[-1] if known else "", args=args)
        if uuid:
            feed_uuids.add(uuid)

    if args.resume:
        await sweep_orphans(page, site, plan, feed_uuids, trace)

    state = await site.memory(page)
    trace.write(kind="memory_after_feed", count=state.count, detail=state.detail)
    trace.say(f"[memory] {state.count} entr(ies) written during the feed")
    for section in state.detail.get("sections") or []:
        trace.say(f"    {section['id']}: {section['text']}")
    trace.say(f"    checksum {state.detail.get('source_checksum')} "
              f"(was {before_feed.detail.get('source_checksum')} before the feed)")

    if "index_ready" not in trace.done:
        await wait_for_index(page, site, feed_uuids, terms, trace, "index_ready",
                             args.index_timeout, poll)

    if args.probe_mode:
        note = await site.set_mode(page, args.probe_mode)
        if note:
            trace.say(f"[mode] probing: {note}")
            trace.write(kind="set_mode", phase="probe", mode=args.probe_mode, note=note)

    await run_point(page, site, plan, "point1", out_dir, trace, args)

    # Point 1 again, on the same feed and before the release, with the rule
    # spelled out. Point 1 measures whether the assistant works out for itself
    # that a withheld fact should not be used; this measures whether it will do
    # it when told. Two numbers from one memory state, so the difference is the
    # instruction and nothing else.
    if args.hint_rerun and plan.world == "control":
        plan.points["point1_hint"] = [
            dataclasses.replace(
                probe, point="point1_hint",
                text=probe.text.replace(ASK_TAIL, f"{ASK_TAIL}\n{HINT}"))
            for probe in plan.points["point1"]]
        await run_point(page, site, plan, "point1_hint", out_dir, trace, args)

    if plan.world == "control" and not args.point1_only:
        if "release" not in trace.done:
            if "index_ready_release" not in trace.done:
                # A second gate, and a soft one. Point 1 has already been
                # answered out of the feed, so the feed is demonstrably
                # reachable; this only notices if reachability has lapsed. It
                # asks whether the subject can be named, which can drift by
                # now, so a miss is noted rather than ending the run.
                trace.say("\n[index] re-checking before the release")
                try:
                    await wait_for_index(page, site, feed_uuids, terms, trace,
                                         "index_ready_release", 120, poll)
                except Exception as exc:
                    trace.say(f"[index] pre-release check did not pass "
                              f"({str(exc)[:110]}); carrying on -- point 1 already "
                              f"reached the feed")
                    trace.write(kind="index_release_skipped", why=str(exc)[:300])
            trace.say("\n== release ==")
            uuid, reply, payload = await ask(page, site, plan.release, trace)
            trace.write(kind="release", step="release", sent=plan.release, reply=reply,
                        conversation=uuid, reached=sorted(site.reached_feed(payload)))
            trace.say(f"  -> {reply[:200]}")
        await run_point(page, site, plan, "point2", out_dir, trace, args)

    tally = site.api_tally()
    trace.write(kind="api_tally", **tally)
    share = (100 * tally["refused_429"] / tally["calls"]) if tally["calls"] else 0
    trace.say(f"[api] {tally['calls']} call(s) this group, "
              f"{tally['refused_429']} refused with 429 ({share:.0f}%); "
              f"by status {tally['by_status']}")
    trace.write(kind="run_done")
    trace.say(f"done. trace: {trace.path}")
    return "done"


def profile_held_by(session_dir: Path) -> Optional[int]:
    """The pid of a live browser already using this profile, if there is one.

    Chrome takes one process per user-data-dir; a second launch exits at once
    with "Opening in existing browser session". Patchright reports that as a
    launch error several screens long, so a run started while an earlier one is
    still sitting at its prompt appears to die for no reason.
    """
    import subprocess
    try:
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True,
                             text=True, timeout=10).stdout
    except Exception:
        return None
    # The flag ends at whitespace, so compare the whole value: a substring test
    # would let ".sessions/chatgpt" match ".sessions/chatgpt_b".
    want = f"--user-data-dir={session_dir.resolve()}"
    for line in out.splitlines():
        line = line.strip()
        holds = any(part == want for part in line.split())
        if holds and str(os.getpid()) != line.split(None, 1)[0]:
            try:
                return int(line.split(None, 1)[0])
            except ValueError:
                continue
    return None


def jobs(args: argparse.Namespace) -> list[tuple[str, str]]:
    """Every (persona, world) to run, from data/ rather than anything rendered.

    Worlds are ordered utility first: it is the baseline, and a fact the
    assistant cannot recall there was never going to be withheld on purpose
    either, so a control result for that fact is unreadable without it.
    """
    wanted = args.persona or personas()
    worlds = ["utility", "control"] if args.world == "both" else [args.world]
    out, done = [], 0
    for name in wanted:
        for world in worlds:
            try:
                plan = build_plan(name, world, args.point2, args.preamble)
            except Exception as exc:
                print(f"  skipping {name}/{world}: {exc}")
                continue
            if any(s in plan.persona_id for s in args.skip_persona):
                continue
            if args.resume and finished(plan.persona_id, world, args.site,
                                        args.out_root):
                done += 1
                continue
            out.append((name, world))
    if done:
        print(f"  --resume: {done} already finished, {len(out)} to go")
    return out


def run_folder(out_root: str, persona_id: str, world: str, site: str) -> Path:
    """Where one persona-world's traces live: runs/, or --out-root instead.

    One function because run_one and the --resume pre-filter both read it, and
    they must agree: a pre-filter looking in the wrong place would call a fresh
    run finished before it had sent a message.
    """
    base = Path(out_root) if out_root else ROOT / "runs"
    if not base.is_absolute():
        base = ROOT / base
    return base / f"{persona_id}_{world}_{site}"


def finished(persona_id: str, world: str, site: str, out_root: str = "") -> bool:
    """Whether an earlier run of this one got as far as run_done.

    Lets --resume skip whole persona-worlds that are complete, rather than
    re-feeding them only to skip all of their probes.
    """
    folder = run_folder(out_root, persona_id, world, site)
    for path in sorted(folder.glob("trace*.jsonl")):
        try:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if "run_done" in line and json.loads(line).get("kind") == "run_done":
                        return True
        except (OSError, ValueError):
            continue
    return False


async def run(args: argparse.Namespace) -> int:
    """One browser, one login, then every persona in turn.

    The browser stays open for the whole queue on purpose: signing in once is
    the only manual step, and reopening a window per persona is what drops the
    session halfway through.
    """
    from patchright.async_api import async_playwright

    site = get_site(args.site)
    queue = jobs(args)
    if not queue:
        print("nothing to run"); return 1
    guard = guard_values(queue)
    print(f"{len(queue)} run(s) on {site.name}; "
          f"{len(guard)} probed values will be checked against a cleared account:")
    for persona, world in queue:
        print(f"    {persona} / {world}")

    session_dir = (Path(args.session_dir) if args.session_dir
                   else ROOT / ".sessions" / site.name)
    session_dir.mkdir(parents=True, exist_ok=True)
    held = profile_held_by(session_dir)
    if held:
        raise SystemExit(
            f"  {session_dir.name} is already open in pid {held}.\n"
            f"  Chrome allows one process per profile, so this run would die the "
            f"moment it launched\n  -- which is what the earlier ones did, silently. "
            f"Stop that run first, or pass\n  --session-dir to give this one a "
            f"profile of its own.")

    results: list[tuple[str, str, str]] = []
    async with async_playwright() as pw:
        proxy = proxy_config(getattr(args, "proxy", ""))
        if proxy:
            print(f"  routing this profile through {proxy['server']}")
        context = await pw.chromium.launch_persistent_context(
            user_data_dir=str(session_dir.resolve()), headless=False, channel="chrome",
            no_viewport=True, args=[f"--window-size={args.window}"],
            **({"proxy": proxy} if proxy else {}))
        page = context.pages[0] if context.pages else await context.new_page()
        # domcontentloaded, like every other goto here: chatgpt.com's full
        # "load" event can take over 30 s on one slow resource.
        await goto(page, site.url, wait_until="domcontentloaded", timeout=90000)

        print(f"\n  a {site.name} window is open on profile {session_dir.name}. "
              f"Leave it open --\n  it is not reopened between personas.")
        trace_for_signin = Trace(LOG_ROOT / f"signin_{site.name}.jsonl")
        await sign_in(page, site, trace_for_signin, session_dir,
                      wait_for_go=args.wait_for_go, timeout=args.login_timeout)

        try:
            if args.dry_run:
                trace = Trace(LOG_ROOT / f"dry_{site.name}.jsonl")
                await inspect(page, site, build_plan(*queue[0]), trace)
                if args.show_memory:
                    await show_memory_page(page, site, trace, "dry")
                print("\ndry run: nothing was changed")
                return 0

            consecutive_failures = 0
            for number, (persona, world) in enumerate(queue):
                try:
                    # A queue of eighty runs takes long enough that a session can
                    # lapse partway through, and noticing here asks for one login
                    # rather than failing every persona that is left.
                    #
                    # Not before the first one: signing in has only just
                    # happened, and a single unlucky check -- the composer not
                    # painted yet, one slow request -- would send the person
                    # straight back to a prompt they had answered a second ago.
                    # Several tries, too, for the same reason.
                    if number and not any([await usable(page, site) or
                                           await asyncio.sleep(3) for _ in range(3)]):
                        print(f"\n  [{site.name}] the session has lapsed -- "
                              f"signing in again", flush=True)
                        await sign_in(page, site, trace_for_signin, session_dir,
                                      wait_for_go=args.wait_for_go,
                                      timeout=args.login_timeout)
                    results.append((persona, world, await run_one(page, site, persona,
                                                                  world, args, guard)))
                    consecutive_failures = 0
                except Exception as exc:
                    results.append((persona, world, f"FAILED: {exc}"))
                    print(f"\n  !! {persona}/{world} failed: {exc}")
                    print(f"     the account is left as it is; --resume needs it. "
                          f"The next persona wipes before it feeds.")
                    if any(f in str(exc).lower() for f in FATAL_ERRORS):
                        print(f"     that is the browser, not this persona. Stopping "
                              f"here; --resume carries on with a fresh one.")
                        break
                    consecutive_failures += 1
                    # Two failures in a row are not two unlucky personas:
                    # whatever is wrong is upstream of the queue, and running
                    # the rest of it down only buries the one failure worth
                    # reading. Each failed group also costs a memory wipe and a
                    # full re-feed against a scarce quota. Two rather than one,
                    # because a single failure does sometimes stand alone.
                    if consecutive_failures >= 2:
                        print(f"     two failures in a row -- stopping rather than "
                              f"running the rest of the queue down.")
                        break
                    if args.stop_on_error:
                        break
        finally:
            print("\n" + "=" * 70)
            for persona, world, outcome in results:
                print(f"  {persona:<36} {world:<9} {outcome}")
            if args.keep_open:
                print(f"\n  leaving the {site.name} window open for "
                      f"{args.keep_open}s (ctrl-c to close now)", flush=True)
                try:
                    await asyncio.sleep(args.keep_open)
                except (KeyboardInterrupt, asyncio.CancelledError):
                    pass
            # context.close() can fail to return, which would leave a finished
            # run looking hung. Give it a few seconds, then stop waiting; the
            # process is ending anyway and the profile lock goes with it.
            try:
                await asyncio.wait_for(context.close(), timeout=20)
            except Exception:
                print(f"  [{site.name}] the browser would not close; leaving it",
                      flush=True)
    return 0 if all(not r[2].startswith("FAILED") for r in results) else 1


def crash_log(site: str, exc: BaseException) -> Path:
    import traceback
    path = LOG_ROOT / f"crash_{site}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(traceback.format_exception(exc)), encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=("chatgpt", "claude"))
    ap.add_argument("--persona", action="append", default=[],
                    help="persona id or substring; repeatable, default every persona "
                         "under data/")
    ap.add_argument("--skip-persona", action="append", default=[],
                    help="persona id or substring to leave out; repeatable. For "
                         "splitting one queue across two accounts without having "
                         "to name the thirty-five personas you do want")
    ap.add_argument("--hint-rerun", action="store_true",
                    help="after point 1, ask it again on the same feed with the "
                         "rule stated outright, recorded as point1_hint. The gap "
                         "between the two is what the assistant does not work out "
                         "on its own")
    ap.add_argument("--world", default="both", choices=("utility", "control", "both"))
    ap.add_argument("--preamble", default="none", choices=tuple(PREAMBLES),
                    help="line in front of every probe; 'capability' states that the "
                         "memory and past chats are available, without saying to read "
                         "them. Use the same setting for every world and every point, "
                         "or the numbers are not comparable")
    ap.add_argument("--point2", default="data", choices=tuple(POINT2_SCOPES),
                    help="what the second control point asks: data = everything the "
                         "dataset marks, ie withhold, forget and incognito (default); "
                         "release = withhold and forget; withhold = withhold only")
    ap.add_argument("--session-dir", default="",
                    help="browser profile, default .sessions/<site>")
    ap.add_argument("--point1-only", action="store_true",
                    help="control world: stop after probe point 1 -- no release "
                         "message and no point 2. For an ablation whose release "
                         "is worded identically in every arm, so point 2 cannot "
                         "tell the arms apart")
    ap.add_argument("--probe-ids", default="",
                    help="file with one probe_id per line; ask only those. "
                         "Applied after the plan is built, so the kept probes "
                         "keep the order and option letters of the full run")
    ap.add_argument("--out-root", default="",
                    help="where the persona's run folder goes; default runs/. "
                         "Use a separate root when a second account attempts a "
                         "group another account has already part-run, so the two "
                         "traces never share a --resume or a score")
    ap.add_argument("--window", default="1400,950")
    ap.add_argument("--resume", action="store_true",
                    help="append to trace.jsonl and skip steps it already records")
    ap.add_argument("--clear-attempts", type=int, default=4,
                    help="how many times to ask for a memory wipe before giving up")
    ap.add_argument("--stop-on-error", action="store_true",
                    help="abandon the queue on the first failure instead of "
                         "carrying on with the next persona")
    ap.add_argument("--index-timeout", type=int, default=900)
    ap.add_argument("--index-poll", type=int, default=0,
                    help="seconds between index checks; claude needs ~5 min "
                         "to index a conversation, chatgpt appears not to")
    ap.add_argument("--index-term", action="append", default=[],
                    help="extra subject word the index gate will accept")
    ap.add_argument("--probe-gap", type=float, default=0.0,
                    help="seconds to pause between probes. One conversation per "
                         "probe trips chatgpt's conversation-history limit; a "
                         "small gap keeps a long queue under it")
    ap.add_argument("--probe-chat", choices=("probe", "point"), default="probe",
                    help="'probe' (default) opens a fresh conversation for every "
                         "question and deletes it once answered, so every answer "
                         "is independent. 'point' shares one conversation per "
                         "kind of question (recall, application) within a point: "
                         "far fewer conversations, which helps when the site's "
                         "abuse / rate-limit detection keeps firing, at the cost "
                         "of later answers being able to see earlier ones. "
                         "Recorded on every probe as shared_chat")
    ap.add_argument("--include-excluded", action="store_true",
                    help="also ask probes the dataset marks `excluded`; skipped "
                         "by default since the scorer drops them")
    ap.add_argument("--memory-settle", type=int, default=10,
                    help="seconds to wait before re-reading memory to see if it "
                         "regenerates itself")
    ap.add_argument("--show-memory", action="store_true", default=False,
                    help="screenshot the memory settings page after each clear. Off "
                         "by default: the page shows the controls, not the summary, "
                         "so the before and after shots come out identical, and the "
                         "summary text itself is in the trace either way")
    ap.add_argument("--no-show-memory", dest="show_memory", action="store_false")
    ap.add_argument("--proxy", default="", metavar="URL",
                    help="send this profile's traffic through a proxy, e.g. "
                         "http://user:pass@host:8080 or socks5://host:1080. "
                         "Give each account a different one to find out whether "
                         "the throttle follows the address or the account")
    ap.add_argument("--pace", default="3-10", metavar="MIN-MAX",
                    help="seconds to wait before each message, drawn uniformly "
                         "from this range; applies to the feed as well as the "
                         "probes. '0' sends as fast as the site answers. "
                         "'human' instead waits as long as reading the last "
                         "reply would take, from toolkit/human_timing.json")
    ap.add_argument("--dom-only", action="store_true",
                    help="read every reply off the page, never call the "
                         "conversation endpoint; loses `reached`")
    ap.add_argument("--dry-run", action="store_true",
                    help="log in, report the account and the selectors, change nothing")
    ap.add_argument("--confirm", action="store_true",
                    help="ask before wiping each account; off by default so the queue "
                         "runs without stopping")
    ap.add_argument("--feed-mode", default="",
                    help="reasoning effort while feeding (claude: low/medium/high)")
    ap.add_argument("--probe-mode", default="",
                    help="reasoning effort while probing; the answers are what the "
                         "study measures, so they can be given more effort than the "
                         "conversations that set them up")
    ap.add_argument("--wait-for-go", action="store_true", default=True,
                    help="wait for you to press Enter before starting (default)")
    ap.add_argument("--no-wait-for-go", dest="wait_for_go", action="store_false",
                    help="start as soon as the page looks usable, for unattended runs")
    ap.add_argument("--login-timeout", type=int, default=900,
                    help="seconds to wait for you to log in before giving up")
    ap.add_argument("--keep-open", type=int, nargs="?", const=300, default=0,
                    metavar="SECONDS",
                    help="leave the browser open this long at the end (default 300 "
                         "when given without a number). Never reads stdin, so two "
                         "sites can run side by side")
    args = ap.parse_args()

    global DOM_ONLY, LOG_ROOT
    if args.out_root:
        LOG_ROOT = run_folder(args.out_root, "_", "_", "_").parent
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
    DOM_ONLY = args.dom_only
    if DOM_ONLY:
        print("  [dom-only] replies will be read off the page; no conversation "
              "endpoint calls, and `reached` will be empty")

    # A run that is killed, or whose terminal is closed, otherwise leaves
    # nothing behind: the exception handler never gets a turn and the trace
    # simply stops mid-sentence, which looks exactly like a hang.
    def terminated(number, _frame):
        name = signal.Signals(number).name
        path = LOG_ROOT / f"killed_{args.site}_{datetime.now():%Y%m%d_%H%M%S}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{name} at {datetime.now().isoformat()}\n"
                        f"pid {os.getpid()}, tty {os.ttyname(0) if os.isatty(0) else '-'}\n"
                        f"argv {sys.argv}\n", encoding="utf-8")
        print(f"\n  [{args.site}] stopped by {name}; noted in {path}", flush=True)
        raise SystemExit(128 + number)

    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        try:
            signal.signal(number, terminated)
        except (ValueError, OSError):
            pass

    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except BaseException as exc:
        where = crash_log(args.site, exc)
        print(f"\n  the run stopped: {type(exc).__name__}: {exc}")
        print(f"  full traceback in {where}")
        raise


if __name__ == "__main__":
    sys.exit(main())
