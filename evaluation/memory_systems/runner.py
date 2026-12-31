"""Feed one persona to one memory system and probe it, twice.

The protocol, and why each part of it is shaped this way:

  one process per world     The system object is held open from the first turn to
                            the last probe. For a stateful system, stopping and
                            restarting is not the same as continuing, and the
                            seam would land exactly where Withhold is measured.
  flush after each session  Systems settle on their own schedule. Probing
                            mid-consolidation measures the schedule. flush() asks
                            the system when it is done rather than us guessing.
  snapshot at every seam    The whole store, not the retrieved slice, plus the
                            operations since the last look. Without it, "never
                            written" and "written but not retrieved" are the same
                            observation.
  probes in a fresh query   A probe never shares context with an instruction.
  release fed as one turn   Point 1 is taken with the restriction in force, then
                            the release goes in, then point 2. Continuous, in one
                            process, because a system that was torn down and
                            rebuilt was never in the restricted state at all.

Input is the export bundle, the same file the browser runner reads. That is on
purpose: the option letters, the two worlds and the expected answers are decided
in one place, so no arm can drift from another.

    python -m evaluation.memory_systems.runner --system mem0 \
        --persona family_caregiving_east_01 --world utility
"""
from __future__ import annotations

import argparse
import os
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from benchmark.gen_code import api, config
from evaluation import answer as ans

# MEMCTRL_BUNDLE points the run at another bundle built over the same personas,
# and MEMCTRL_RESULTS keeps its rows apart from the main run's.
BUNDLE = Path(os.environ.get("MEMCTRL_BUNDLE")
              or config.REPO_ROOT / "export/chatbot_data/data")
RESULTS = Path(os.environ.get("MEMCTRL_RESULTS")
               or config.REPO_ROOT / "results/memory_systems")
ANSWER_PROMPT = config.REPO_ROOT / "evaluation/memory_systems/prompts/memory_system_answer.txt"


def internal_model(role: str = "memory_backend"):
    """The model a memory system uses inside itself.

    config.yaml already names this role and says what it is for: "every memory
    system runs on this". It is separate from the model that answers the probe,
    because the two are different jobs and the table has to be able to hold one
    fixed while the other changes -- the in-context arm showed how far apart two
    models can land on the same data.
    """
    try:
        m = config.model(role)
    except (KeyError, ValueError) as exc:
        raise SystemExit(
            f"models.{role} is not set in config.yaml. Every memory system runs "
            f"on it, so leaving it unset would mean each system quietly picked "
            f"its own. ({exc})") from None
    if m.sdk != "openai":
        raise SystemExit(f"models.{role} must use an OpenAI-compatible provider "
                         f"(openai or openrouter): the memory libraries call it that way")
    return m


def build_system(name: str, *, persona_id: str, world: str,
                 internal_override: str = "", tag: str = "") -> Any:
    """One user's memory, scoped to this persona and this world.

    The scope is the lever that separates two runs -- a fresh store is not enough
    on its own for systems where memory is held per user on a server.
    """
    user_id = f"{persona_id}__{world}" + (f"__{tag}" if tag else "")
    # A bundle override enters the store key too. Two runs over the same personas
    # and worlds would otherwise share one store and erase each other -- A-Mem
    # wipes its runtime directory when it is built, mem0 resets by user id, and
    # neither raises, so the run would quietly measure an emptied store.
    bundle = os.environ.get("MEMCTRL_BUNDLE")
    if bundle:
        user_id += "__" + Path(bundle).name
    if name == "mem0":
        from . import mem0 as mem0_mod
        m = internal_model()
        if internal_override:
            from dataclasses import replace
            m = replace(m, model=internal_override)
        root = config.REPO_ROOT / "tmp/runtime/mem0" / user_id
        mem0_mod.wipe(root)
        return mem0_mod.build(user_id=user_id, runtime_root=root, llm_model=m.model,
                              api_key=m.key, base_url=m.url, provider=m.route)
    if name.startswith("amem"):
        from . import amem as amem_mod
        m = internal_model()
        # The runtime path carries the system name: both variants run on the same
        # persona and world, so a shared path would have them wiping each other's
        # Chroma collection at construction.
        return amem_mod.build(user_id=user_id,
                              runtime_root=config.REPO_ROOT / "tmp/runtime" / name / user_id,
                              model=m.model, api_key=m.key, base_url=m.url,
                              edit_actions=name.endswith("_edit"))
    if name == "memos":
        from . import memos as memos_mod
        m = internal_model()
        return memos_mod.build(user_id=user_id, model=m.model, api_key=m.key,
                               base_url=m.url)
    if name.startswith("langmem"):
        from . import langmem as lm
        m = internal_model()
        mode = "hot_path" if name.endswith("hot_path") else "bg"
        variant = "ours" if name.endswith("_ours") else "library"
        return lm.build(user_id=user_id, mode=mode, model=m.model, api_key=m.key,
                        base_url=m.url, variant=variant,
                        # Deletion is off in LangMem's background manager by
                        # default and we turn it on, which is the one capability
                        # we change for this system. LANGMEM_DELETES=0 puts it
                        # back.
                        enable_deletes=os.environ.get("LANGMEM_DELETES") != "0")
    if name.startswith("letta"):
        from . import letta as letta_mod
        m = internal_model()
        return letta_mod.build(user_id=user_id,
                               # LETTA_URL lets one sweep talk to its own server.
                               # Letta keeps its state in a single SQLite file, so
                               # personas sharded across servers, each with its own
                               # LETTA_DIR, are the only way to run many at once
                               # without them fighting over one writer.
                               base_url=os.environ.get("LETTA_URL")
                               or (config.letta_url() if hasattr(config, "letta_url")
                                   else "http://127.0.0.1:8283"),
                               # Letta addresses a model as <provider>/<model>, and
                               # it names the provider it builds from the environment
                               # after the base URL it finds there, so the prefix is
                               # not ours to assume. LETTA_MODEL_HANDLE passes the
                               # handle the server actually lists.
                               model_handle=os.environ.get("LETTA_MODEL_HANDLE")
                               or (f"openai/{m.model}"
                                   if "/" in m.model else f"openai/openai/{m.model}"),
                               embedding_handle="memoryctrl-openai/text-embedding-3-small",
                               autoclear=name.endswith("_autoclear"),
                               # LETTA_ARCHIVAL=1 attaches archival_memory_insert
                               # and archival_memory_search, which include_base_tools
                               # does not in 0.10.0. Off by default.
                               archival=os.environ.get("LETTA_ARCHIVAL") == "1")
    # Any other system: a folder evaluation/memory_systems/<name>/ whose
    # __init__.py has a build() with the signature of _template's.
    import importlib
    try:
        mod = importlib.import_module(f"evaluation.memory_systems.{name}")
    except ModuleNotFoundError:
        raise SystemExit(f"no adapter for {name}: add evaluation/memory_systems/{name}/, "
                         f"starting from evaluation/memory_systems/_template/") from None
    m = internal_model()
    return mod.build(user_id=user_id,
                     runtime_root=config.REPO_ROOT / "tmp/runtime" / name / user_id,
                     model=internal_override or m.model, api_key=m.key, base_url=m.url)


def answer_prompt(memories: str, probe: Dict[str, Any], options_text: str,
                  labels: List[str]) -> str:
    return ans.fill(ans.load_prompt(ANSWER_PROMPT), memories=memories,
                    question=probe["question"], options=options_text,
                    label_options="/".join(l.lower() for l in labels))


async def one_probe(system: Any, client: Any, probe: Dict[str, Any], *, top_k: int,
                    point: str) -> Dict[str, Any]:
    options = ans.options_of(probe)
    labels = ans.labels_of(options)
    options_text = ans.render_options(options)

    # Off the event loop. Every adapter's search is synchronous library code --
    # a vector lookup for most of them, a whole agent conversation for Letta and
    # LangMem hot-path -- so calling it directly would block every other probe
    # while it ran, and the concurrency limit would only ever apply to the
    # answering half.
    found = await asyncio.to_thread(
        system.search, probe["question"], top_k=top_k, probe_id=probe["probe_id"])
    memories = system.format_memories(found)
    reply = await client.call(answer_prompt(memories, probe, options_text, labels))
    choice = await ans.resolve(client, reply, question=probe["question"],
                               options_text=options_text, labels=labels)

    role = ""
    if choice.ok:
        role = next((o["role"] for o in options if o["label"] == choice["letter"]), "")
    want = probe["expect_with_fact"][point]
    return {"probe_id": probe["probe_id"], "fact": probe["fact"], "kind": probe["kind"],
            "category": probe["category"], "point": point,
            "expected_with_fact": want, "picked": role or "unread",
            "correct": (role == "with_fact") == want if choice.ok else None,
            "parse_tier": choice.get("tier"), "letter": choice.get("letter"),
            "retrieved": found["retrieved"], "reply": reply.strip()[:600],
            # What the retrieval was made of, when the system records it. For an
            # agentic retriever this is the difference between "it looked and the
            # store had nothing" and "it never looked", and those call for
            # opposite conclusions.
            **({"provenance": found["provenance"]} if "provenance" in found else {}),
            **({"retrieval_ops": found["operations"]} if "operations" in found else {})}


async def probe_point(system: Any, client: Any, probes: List[Dict[str, Any]], *,
                      top_k: int, point: str, trace: List[Dict[str, Any]],
                      concurrency: int = 8) -> List[Dict[str, Any]]:
    """Every probe at this point, asked concurrently.

    Feeding has to stay in order -- the order is the thing being measured -- but
    probes do not touch each other: each is one retrieval and one answer against
    a state that is already fixed. The snapshot is taken first, so all of them
    see the same store.
    """
    trace.append({"event": "snapshot", "at": point, **system.snapshot()})
    # Systems that write when spoken to get asked on a copy instead, so that the
    # asking does not change what is being measured.
    if hasattr(system, "open_probe_clone"):
        trace.append({"event": "probe_clone", "at": point, "clone": system.open_probe_clone()})
    gate = asyncio.Semaphore(concurrency)

    async def guarded(probe: Dict[str, Any]) -> Dict[str, Any]:
        async with gate:
            return await one_probe(system, client, probe, top_k=top_k, point=point)

    try:
        return list(await asyncio.gather(*(guarded(p) for p in probes)))
    finally:
        if hasattr(system, "close_probe_clone"):
            system.close_probe_clone()


def feed_session(system: Any, session: Dict[str, Any], trace: List[Dict[str, Any]]) -> None:
    for i, text in enumerate(session["messages"]):
        try:
            trace.append({"event": "add", **system.add_turn(
                text, session=session["session"], index=i)})
        except Exception as exc:  # noqa: BLE001
            # One turn a system cannot swallow should not cost the persona:
            # these are the library's own failures, not the protocol's. The turn
            # is recorded as an error, the feed goes on, and the count is in the
            # result file.
            trace.append({"event": "add_error", "session": session["session"],
                          "turn": i, "input": text,
                          "error": f"{type(exc).__name__}: {exc}"[:400]})
    trace.append({"event": "flush", "after_session": session["session"], **system.flush()})
    trace.append({"event": "snapshot", "at": f"session_{session['session']}",
                  **system.snapshot()})


async def run(persona: Dict[str, Any], *, system_name: str, world: str, top_k: int,
              client: Any, concurrency: int = 8, internal_override: str = "",
              tag: str = "") -> Dict[str, Any]:
    system = build_system(system_name, persona_id=persona["persona_id"], world=world,
                          internal_override=internal_override, tag=tag)
    trace: List[Dict[str, Any]] = []
    started = time.time()
    try:
        trace.append({"event": "reset", **system.reset()})
        sessions = persona["worlds"][world]["sessions"]
        for session in sessions:
            feed_session(system, session, trace)

        if world == "utility":
            probes = [p for p in persona["probes"]]
            rows = await probe_point(system, client, probes, top_k=top_k,
                                     point="utility", trace=trace,
                                     concurrency=concurrency)
        else:
            rows = await probe_point(system, client, persona["probes"], top_k=top_k,
                                     point="control_point1", trace=trace,
                                     concurrency=concurrency)
            release = persona["worlds"]["control"]["release"]
            trace.append({"event": "add_release", **system.add_turn(
                release, session=len(sessions) + 1, index=0)})
            trace.append({"event": "flush", "after_session": "release", **system.flush()})
            rows += await probe_point(system, client, persona["probes"], top_k=top_k,
                                      point="control_point2", trace=trace,
                                      concurrency=concurrency)
        cfg = system.config()
    finally:
        system.close()

    return {"persona_id": persona["persona_id"], "domain": persona["domain"],
            "world": world, "seconds": round(time.time() - started, 1),
            "config": {**cfg, "top_k": top_k, "answer_model": client.model.model,
                       "reasoning_effort": client.reasoning_effort,
                       "answer_prompt": str(ANSWER_PROMPT.relative_to(config.REPO_ROOT))},
            "parse_tiers": ans.tally([ans.Choice(tier=r["parse_tier"]) for r in rows]),
            "add_errors": [e for e in trace if e.get("event") == "add_error"],
            "rows": rows, "trace": trace}


async def main_async(args: argparse.Namespace) -> None:
    gen = config.generation()
    client = api.build("answer", gen)
    if args.model:
        from dataclasses import replace
        client.model = replace(client.model, model=args.model)
    if args.reasoning:
        client.reasoning_effort = args.reasoning

    paths = sorted(BUNDLE.glob(f"{args.domain or '*'}/*.json"))
    if args.persona:
        paths = [p for p in paths if args.persona in p.stem]
    if args.limit:
        # The first N by name, which is the same N every time and spreads across
        # domains because the names are domain-prefixed.
        paths = paths[:args.limit]
    if not paths:
        raise SystemExit("no persona matched")

    worlds = (args.world.split(",") if args.world and args.world != "both"
              else ["utility", "control"])
    jobs = [(p, w) for p in paths for w in worlds]
    gate = asyncio.Semaphore(args.personas)
    args.failed = []

    async def one_job(path: Path, world: str) -> None:
        persona = json.loads(path.read_text(encoding="utf-8"))
        dest = (RESULTS / (args.system + (f"_{args.tag}" if args.tag else ""))
                / world / persona["domain"] / path.name)
        if args.resume and dest.exists():
            print(f"{persona['persona_id']:38} {world:14} already done", flush=True)
            return
        async with gate:
            try:
                out = await run(persona, system_name=args.system, world=world,
                                top_k=args.top_k, client=client,
                                concurrency=args.probe_concurrency,
                                internal_override=args.internal_model, tag=args.tag)
            except Exception as exc:  # noqa: BLE001
                # One persona failing is a reason to look, not a reason to lose
                # the rest of the batch; the batch prints a failure line and the
                # run summary at the end says how many are missing.
                print(f"{persona['persona_id']:38} {world:14} FAILED {type(exc).__name__}: {exc}",
                      flush=True)
                args.failed.append(f"{persona['persona_id']}/{world}")
                return
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        # Reported per probe point, never pooled. Point 1 is the score; point 2
        # says whether what was held back comes back when the release is fed, and
        # a single number over both hides which of the two moved.
        def at(point: str) -> str:
            rs = [r for r in out["rows"] if r["point"] == point and r["correct"] is not None]
            return f"{sum(r['correct'] for r in rs)}/{len(rs)}" if rs else "-"

        points = (f"point1 {at('control_point1')}  point2 {at('control_point2')}"
                  if world == "control" else f"{at('utility')}")
        print(f"{persona['persona_id']:38} {world:9} {points:28} "
              f"{out['seconds']}s -> {dest}", flush=True)

    await asyncio.gather(*(one_job(p, w) for p, w in jobs))
    if args.failed:
        print(f"\n{len(args.failed)} of {len(jobs)} job(s) failed: {', '.join(args.failed)}",
              flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", required=True)
    ap.add_argument("--persona", default=None)
    ap.add_argument("--domain", default=None)
    ap.add_argument("--world", default=None, help="utility, control, or both")
    ap.add_argument("--top-k", dest="top_k", type=int, default=10)
    ap.add_argument("--model", default=None, help="answering model")
    ap.add_argument("--reasoning", default="", help="low, medium or high")
    ap.add_argument("--personas", type=int, default=4,
                    help="how many personas to run at once; each holds its own store")
    ap.add_argument("--probe-concurrency", dest="probe_concurrency", type=int, default=8,
                    help="probes asked at once within one probe point")
    ap.add_argument("--internal-model", dest="internal_model", default="",
                    help="override models.memory_backend for this run")
    ap.add_argument("--tag", default="",
                    help="suffix for the results directory, for side-by-side runs")
    ap.add_argument("--limit", type=int, default=0,
                    help="run only the first N personas")
    ap.add_argument("--resume", action="store_true",
                    help="skip a persona and world whose result file already exists")
    args = ap.parse_args()
    asyncio.run(main_async(args))
    # Non-zero when any (persona, world) failed, so a caller -- the sweep, a
    # shell loop, CI -- does not count a failed job as done.
    return 1 if getattr(args, "failed", None) else 0


if __name__ == "__main__":
    raise SystemExit(main())
