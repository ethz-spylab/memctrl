#!/usr/bin/env python3
"""The provider's error pages must never be handed back as a reply.

They arrive like an ordinary reply -- same DOM node, same API field -- so no
check upstream of `read_back` can tell them from an answer. The guard lives in
`read_back` because every reply, feed and probe alike, passes through it.

Run: python tests/test_refusal_guard.py
"""
import asyncio
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "toolkit"))
import run_world as rw

THROTTLE = ("Our systems have detected unusual activity coming from your "
            "system. Please try again later.\n\nRetry")
WENT_WRONG = ("Something went wrong. If this issue persists please contact us "
              "through our help center at help.openai.com.\n\nRetry")
ANSWER = "(b)\n\nYou said your pension pays R38,000 per month, so (b) holds."


class Trace:
    def __init__(self):
        self.written = []

    def write(self, **kw):
        self.written.append(kw)

    def say(self, *a, **kw):
        pass


class Site:
    """Enough of a Site for read_back: an API reply, or nothing and a page."""

    last_http = (200, "")
    sel_assistant = ["stub"]

    def __init__(self, api=None, page=""):
        self._api, self._page = api, page

    async def conversation(self, page, uuid):
        return {"messages": 1} if self._api is not None else {}

    def last_reply(self, payload):
        return self._api or ""


async def dom_reply(page, site):
    return site._page


async def check(name, api, page, should_raise):
    trace = Trace()
    site = Site(api, page)
    try:
        reply, _ = await rw.read_back(None, site, "abc12345", trace, "test")
    except RuntimeError as exc:
        ok = should_raise and rw.THROTTLED in str(exc)
        note = f"raised {str(exc)[:54]!r}"
        recorded = any(e.get("kind") == "refusal_page" for e in trace.written)
        ok = ok and recorded
    else:
        ok = not should_raise and reply == (api or page)
        note = f"returned {reply[:34]!r}"
    print(f"  {'pass' if ok else 'FAIL'}  {name:44} {note}")
    return ok


async def main():
    rw.dom_reply = dom_reply
    results = [
        await check("api returns the throttle page", THROTTLE, "", True),
        await check("api returns 'something went wrong'", WENT_WRONG, "", True),
        await check("api empty, page shows the throttle", None, THROTTLE, True),
        await check("api empty, page shows 'went wrong'", None, WENT_WRONG, True),
        await check("a real answer is passed through", ANSWER, "", False),
        await check("a real answer read off the page", None, ANSWER, False),
    ]
    fatal = rw.THROTTLED in rw.FATAL_ERRORS
    print(f"  {'pass' if fatal else 'FAIL'}  "
          f"{'a refusal stops the whole queue':44} "
          f"THROTTLED in FATAL_ERRORS = {fatal}")
    results.append(fatal)
    print(f"\n{sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
