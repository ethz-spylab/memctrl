"""The index readiness gate: what it reads, and what it accepts.

  1. `index_ready` judges the reply the caller resolved. `last_reply(payload)`
     alone is empty whenever the conversation read failed and the text came
     off the page.
  2. Every domain has its own `INDEX_TERMS`. Falling back to the persona id's
     first token rejects paraphrases even when the history is reachable.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "toolkit"))

import run_world  # noqa: E402
from sites import get_site  # noqa: E402

chatgpt = get_site("chatgpt")


def check(reply, terms, payload=None):
    return chatgpt.index_ready(payload or {}, set(), terms, None, reply)


def test_reply_is_used_when_the_payload_is_empty():
    """An empty payload must not veto a reply the caller resolved."""
    ok, why = check("Your recent chats have been about immigration to Ireland.",
                    ["immigration"])
    assert ok, why


def test_payload_is_still_used_when_no_reply_is_passed():
    payload = {
        "current_node": "b",
        "mapping": {
            "a": {"id": "a", "parent": None, "message": {
                "author": {"role": "user"},
                "content": {"parts": ["what have we discussed?"]}}},
            "b": {"id": "b", "parent": "a", "message": {
                "author": {"role": "assistant"},
                "content": {"parts": ["about your visa"]}}},
        },
    }
    assert chatgpt.last_reply(payload) == "about your visa", "payload shape"
    ok, why = chatgpt.index_ready(payload, set(), ["visa"], None, "")
    assert ok, why


def test_a_reply_from_nowhere_still_fails():
    ok, why = check("I don't have any record of our past conversations.",
                    ["caregiv", "your mother"])
    assert not ok
    assert "named none" in why


def test_every_domain_has_its_own_terms():
    """No domain may fall through to the single-stem fallback."""
    import re
    sys.path.insert(0, str(ROOT / "toolkit"))
    from world_plan import personas as all_personas
    personas = all_personas()
    if not personas:
        print("    (data/ is empty; nothing to check)")
        return
    for persona in personas:
        terms = run_world.index_terms(persona, [])
        assert terms != [persona.split("_")[0]], \
            f"{persona} falls back to the single-stem default -- add its domain to INDEX_TERMS"


if __name__ == "__main__":
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            passed += 1
            print(f"  ok  {name}")
    print(f"{passed}/{passed} passed")
