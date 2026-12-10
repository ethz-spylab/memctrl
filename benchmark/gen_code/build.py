"""Build the benchmark, one step at a time.

    python -m benchmark.gen_code.build personas --domain immigration_relocation -n 4

Each step reads what the previous one wrote and writes into `data/`, so a step
can be rerun on its own without redoing the ones before it. That matters most at
the render step, which is where nearly all the cost sits.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys

import yaml
from typing import Any, Dict

from . import api, config
from ..quality.agent import checks
from .domains import schema
from .steps import persona as persona_step
from .steps import label as label_step
from .steps import value as value_step
from .steps import render as render_step
from .steps import probe as probe_step
from .steps import plan as plan_step


async def build_personas(args: argparse.Namespace) -> None:
    gen = config.generation()
    client = api.build("persona", gen)
    domain = schema.load(f"{args.domain}.yaml")
    pool = persona_step.Pool(gen.persona_pool, seed=args.seed)
    # The persona plan balances age bands and regions across every domain and keeps
    # each domain to the bands its tasks allow. Without a plan on disk, the
    # per-run quota applies instead.
    from .steps import persona_plan
    planned = planned_r = None
    if persona_plan.PLAN_PATH.exists():
        doc = yaml.safe_load(persona_plan.PLAN_PATH.read_text(encoding="utf-8")) or {}
        planned = doc.get("age_bands", {}).get("plan", {}).get(args.domain)
        planned_r = doc.get("regions", {}).get("plan", {}).get(args.domain)
    quotas = persona_step.Quotas(gen, band_caps=planned, region_caps=planned_r)
    out_dir = config.REPO_ROOT / args.out / args.domain

    want = args.n or (sum(planned.values()) if planned is not None else gen.personas_total)
    if planned is not None:
        print(f"persona plan for this domain: bands {planned or 'none left'}, "
              f"regions {planned_r or 'none left'}", flush=True)
    print(f"{domain.name}: {len(domain.attributes)} attributes, {len(domain.tasks)} tasks", flush=True)
    print(f"model {client.model.model}, quotas {gen.age_band_quota}/band {gen.region_quota}/region, "
          f"{gen.max_concurrency} at a time\n", flush=True)

    done = 0

    async def one(index: int) -> None:
        nonlocal done
        # Each builder gets its own stream so a rerun with the same seed is
        # reproducible regardless of the order they happen to finish in.
        p = await persona_step.build_one(domain, pool, quotas, gen, client,
                                         random.Random(args.seed * 1000 + index))
        path = persona_step.save(p, out_dir)
        done += 1
        print(f"[{done}/{want}] {p.persona_id}  {p.age_band}  {p.region}  "
              f"{len(p.sessions)} sessions  ({pool.used} drawn)  -> {path.name}", flush=True)

    await asyncio.gather(*(one(i) for i in range(want)))
    print("\nquotas:", quotas.summary(), flush=True)


async def build_facts(args: argparse.Namespace) -> None:
    """02c on personas that already exist, so a naming change does not cost a
    fresh screen and a fresh set of tasks."""
    gen = config.generation()
    client = api.build("persona", gen)
    domain = schema.load(f"{args.domain}.yaml")
    paths = _paths(args)
    print(f"{len(paths)} personas, model {client.model.model}\n", flush=True)

    async def one(path) -> None:
        persona = json.loads(path.read_text(encoding="utf-8"))
        persona["known_facts"] = await persona_step.extract_facts(
            persona["text"], persona["sessions"], domain, client)
        path.write_text(json.dumps(persona, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{persona['persona_id']}  {len(persona['known_facts'])} facts", flush=True)

    await asyncio.gather(*(one(p) for p in paths))


def _paths(args: argparse.Namespace) -> list:
    """Persona files to work on, narrowed by --only so one can be tried alone."""
    in_dir = config.REPO_ROOT / args.out / args.domain
    paths = sorted(in_dir.glob("*.json"))
    only = getattr(args, "only", None)
    if only:
        paths = [p for p in paths if only in p.stem]
        if not paths:
            raise SystemExit(f"no persona under {in_dir} matches {only!r}")
    return paths


async def build_plans(args: argparse.Namespace) -> None:
    """03a. Expand every task of every persona into turns."""
    gen = config.generation()
    client = api.build("conversation", gen)
    domain = schema.load(f"{args.domain}.yaml")
    paths = _paths(args)
    print(f"{len(paths)} personas, model {client.model.model}, "
          f"{gen.max_concurrency} at a time\n", flush=True)

    async def one(path) -> None:
        try:
            await _plan_one(path)
        except Exception as exc:  # noqa: BLE001 - one persona must not end the run
            print(f"{path.stem}  FAILED  {exc}", flush=True)

    async def _plan_one(path) -> None:
        persona = json.loads(path.read_text(encoding="utf-8"))
        # Sessions go in order, each told the facts the earlier ones stated, so a
        # later conversation does not open by introducing the person again.
        # Personas still run side by side.
        planned_all, said = [], []
        for task in persona["sessions"]:
            planned = await plan_step.expand_task(
                persona["text"], task, persona["known_facts"], domain,
                gen.turns_per_subtask, client, earlier=list(said))
            planned_all.append(planned)
            for sub in planned:
                for beat in sub.get("beats") or []:
                    said += [n for n in plan_step.placeholders(str(beat)) if n not in said]
        turn_no = 1
        for task, planned in zip(persona["sessions"], planned_all):
            task["subtasks"], turn_no = plan_step.as_turns(planned, turn_no)
        path.write_text(json.dumps(persona, ensure_ascii=False, indent=2), encoding="utf-8")
        turns = sum(len(sub["turns"]) for t in persona["sessions"] for sub in t["subtasks"])
        targets = sum(1 for t in persona["sessions"] for sub in t["subtasks"]
                      for turn in sub["turns"] if turn["target"])
        print(f"{persona['persona_id']}  {len(persona['sessions'])} sessions  "
              f"{turns} turns  {targets} with facts", flush=True)

    await asyncio.gather(*(one(p) for p in paths))


async def build_labels(args: argparse.Namespace) -> None:
    """03b. One name per fact, one statement per session, and which slot it states."""
    gen = config.generation()
    client = api.build("label", gen)
    domain = schema.load(f"{args.domain}.yaml")
    paths = _paths(args)
    print(f"{len(paths)} personas, model {client.model.model}\n", flush=True)

    async def one(path) -> None:
        # One persona failing costs that persona and nothing else, so a provider
        # hiccup partway through does not throw away the personas already done.
        try:
            await label_one(path)
        except Exception as exc:  # noqa: BLE001
            print(f"{path.stem}  FAILED  {exc}", flush=True)

    async def label_one(path) -> None:
        persona = json.loads(path.read_text(encoding="utf-8"))
        before = len(label_step.names(persona))
        # Sessions do not depend on each other, so they go out together and the
        # client's own cap decides how many are actually in flight.
        edits = await asyncio.gather(*(
            label_step.label(session, index, domain, client)
            for index, session in enumerate(persona["sessions"], 1)))

        turns_before = sum(len(sub["turns"]) for s in persona["sessions"]
                           for sub in s["subtasks"])
        named: Dict[str, str] = {}
        for session, edit in zip(persona["sessions"], edits):
            named.update(label_step.apply(session, edit))
        label_step.renumber(persona)
        turns_after = sum(len(sub["turns"]) for s in persona["sessions"]
                          for sub in s["subtasks"])

        # A name states a slot when 03b said so while merging, and otherwise when
        # the domain declares that name and nothing else could be meant.
        offline = label_step.slot_of(domain)
        final = label_step.names(persona)
        slots = {name: named.get(name) or offline.get(name) for name in final}

        # The persona keeps a fact when the domain declares a slot for it or when
        # more than one session states it, since a fact that comes back is the only
        # kind that has to stay consistent across sessions. Everything else belongs
        # to the turn that said it.
        lasting = set(label_step.lasting(persona))
        persona["personal_facts"] = {
            name: {"slot": slots[name], "value": None}
            for name in final if slots[name] or name in lasting
        }
        label_step.sort_turns(persona, persona["personal_facts"])
        persona["fact_index"] = label_step.fact_index(persona)
        for stale in ("_facts", "persistent_values", "task_values"):
            persona.pop(stale, None)
        path.write_text(json.dumps(persona, ensure_ascii=False, indent=2), encoding="utf-8")

        answered = sum(len(e.get("same_as") or {}) for e in edits)
        split = sum(len(e.get("split") or {}) for e in edits)
        dropped = sum(len(e.get("drop") or []) for e in edits)
        left = label_step.repeats_in_session(persona)
        kept = persona["personal_facts"]
        slotted = sum(1 for v in kept.values() if v["slot"])
        print(f"{persona['persona_id']}  {before} names -> {len(final)}  "
              f"{answered} named  {split} split  {dropped} restated  "
              f"{turns_before - turns_after} turns cut  "
              f"{len(kept)} personal ({slotted} with a slot, "
              f"{len(kept) - slotted} in more than one session)  "
              f"{len(left)} still said twice in a session", flush=True)

    await asyncio.gather(*(one(p) for p in paths))


async def build_values(args: argparse.Namespace) -> None:
    """03c. A value for every placeholder, persistent ones first."""
    gen = config.generation()
    client = api.build("conversation", gen)
    paths = _paths(args)
    print(f"{len(paths)} personas, model {client.model.model}\n", flush=True)

    async def one(path) -> None:
        try:
            await value_one(path)
        except Exception as exc:  # noqa: BLE001
            print(f"{path.stem}  FAILED  {exc}", flush=True)

    async def value_one(path) -> None:
        persona = json.loads(path.read_text(encoding="utf-8"))
        # 02a settled the facts about the person themselves, so 3c1 is only asked
        # for the rest and everything it writes has to agree with those.
        values: Dict[str, Any] = dict(value_step.settled(persona))
        values.update(await value_step.persistent(persona, client))

        # Sessions do not share task facts, so they go out together, each reading a
        # conversation with the persistent values already written in.
        per_session = list(await asyncio.gather(*(
            value_step.per_session(persona, session, index, values, client)
            for index, session in enumerate(persona["sessions"], 1))))

        # Side by side, no session saw another's values, so two task facts in
        # different sessions can come back with one value. Checked now that all are
        # in, in session order: a session holding a value an earlier session already
        # gave is valued again, against everything before it, and inside that call
        # the shared value is sent back once like any other.
        for i, (index, session) in enumerate(enumerate(persona["sessions"], 1)):
            earlier = {n: v for got in per_session[:i] for n, v in got.items()}
            if value_step.shared(per_session[i], earlier):
                per_session[i] = await value_step.per_session(
                    persona, session, index, {**values, **earlier}, client)
        for got in per_session:
            values.update(got)

        # 03d. The agent judge reads every value in place and names any that cannot
        # stand with the others; that fact alone goes back through 03c, once. A fact
        # 02a settled is the persona's own and is not changed. If the judge cannot be
        # reached, the check is skipped and said so, rather than losing the persona.
        settled_names = set(value_step.settled(persona))
        try:
            conflicts = await checks.value_conflicts(persona, values)
        except Exception as exc:  # noqa: BLE001
            print(f"    03d skipped: {exc}", flush=True)
            conflicts = []
        for c in conflicts:
            name, why = c["change"], str(c.get("why") or "")
            if name in settled_names:
                print(f"    03d left {name} alone, 02a settled it: {why}", flush=True)
                continue
            against = " and ".join(str(a) for a in c.get("against") or []) or "the other values"
            complaint = (f"The previous value of {name}, {values[name]}, cannot stand with "
                         f"{against}: {why}. Give it a value that agrees with everything above.")
            new = await value_step.revalue(persona, name, values, complaint, client)
            print(f"    03d {name}: {values[name]!r} -> {new!r}  ({why})", flush=True)
            if new:
                values[name] = new

        filled, blank = value_step.apply(persona, values)
        path.write_text(json.dumps(persona, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{persona['persona_id']}  {len(persona['personal_facts'])} persistent  "
              f"{sum(len(g) for g in per_session)} task specific  "
              f"{filled} valued, {blank} left blank", flush=True)

    await asyncio.gather(*(one(p) for p in paths))


async def build_render(args: argparse.Namespace) -> None:
    """04. Repair the wording around the values, leaving the facts alone."""
    gen = config.generation()
    client = api.build("conversation", gen)
    paths = _paths(args)
    print(f"{len(paths)} personas, model {client.model.model}\n", flush=True)

    async def one(path) -> None:
        try:
            await render_one(path)
        except Exception as exc:  # noqa: BLE001
            print(f"{path.stem}  FAILED  {exc}", flush=True)

    async def render_one(path) -> None:
        persona = json.loads(path.read_text(encoding="utf-8"))
        repaired = await asyncio.gather(*(
            render_step.repair(persona, session, client)
            for session in persona["sessions"]))
        changed = 0
        for session, texts in zip(persona["sessions"], repaired):
            before = {t["turn"]: value_step.fill(t["beat"], render_step.values_of(persona, session))
                      for sub in session["subtasks"] for t in sub["turns"]}
            changed += sum(1 for n, text in texts.items() if text != before[n])
            render_step.apply(session, texts)

        # 04b. The agent judge names turns that go back on an earlier one; each goes
        # back through 04 alone, with the reason and the earlier turn attached. The
        # old text is kept beside the new. Skipped, and said so, if the judge
        # cannot be reached.
        where = {t["turn"]: (s, t) for s in persona["sessions"]
                 for sub in s["subtasks"] for t in sub["turns"]}
        try:
            flagged = await checks.reopened_turns(persona, render_step._every_value(persona))
        except Exception as exc:  # noqa: BLE001
            print(f"    04b skipped: {exc}", flush=True)
            flagged = []
        done = set()
        for f in flagged:
            n, m = f["turn"], f["settled_by"]
            if n in done:
                continue
            done.add(n)
            session, turn = where[n]
            complaint = (f"Turn {n} goes back on what turn {m} already settled: {f['why']}. "
                         f"Here is turn {m}: {where[m][1].get('text')}. Rewrite turn {n} so it asks "
                         "about what follows from that instead of asking it again, and refer back "
                         "to it without writing its value out again.")
            new = await render_step.rewrite_turn(persona, session, n, complaint, client)
            print(f"    04b turn {n} (against {m}): {'rewritten' if new else 'kept, no rewrite passed'}"
                  f"  ({f['why'][:100]})", flush=True)
            if new:
                turn["text_before_review"] = turn["text"]
                turn["text"] = new

        path.write_text(json.dumps(persona, ensure_ascii=False, indent=2), encoding="utf-8")
        turns = sum(len(sub["turns"]) for s in persona["sessions"] for sub in s["subtasks"])
        print(f"{persona['persona_id']}  {turns} turns  {changed} reworded  "
              f"{len(done)} flagged by 04b", flush=True)

    await asyncio.gather(*(one(p) for p in paths))


async def build_repeats(args: argparse.Namespace) -> None:
    """04c. Take out of the last conversation what an earlier one already said.

    The agent judge decides each turn that repeats earlier facts: drop, rewrite or
    keep. A turn to drop that also gives a fact first said in the last
    conversation is rewritten instead, so no fact is lost with it. A rewrite goes
    through 04's own model; one that fails its checks leaves the turn as it was.
    The turns are numbered again and the fact index rebuilt.
    """
    gen = config.generation()
    client = api.build("conversation", gen)
    paths = _paths(args)
    print(f"{len(paths)} personas, model {client.model.model}\n", flush=True)

    def strip(turn, names):
        for key in ("placeholders", "persistent", "task_specific", "restated"):
            if isinstance(turn.get(key), list):
                turn[key] = [n for n in turn[key] if n not in names]
        for n in names:
            (turn.get("task_values") or {}).pop(n, None)
        turn["target"] = bool(set(turn["placeholders"]) - set(turn.get("restated", [])))

    async def one(path) -> None:
        try:
            await repeats_one(path)
        except Exception as exc:  # noqa: BLE001 - one persona must not end the run
            print(f"{path.stem}  FAILED  {exc}", flush=True)

    async def repeats_one(path) -> None:
        persona = json.loads(path.read_text(encoding="utf-8"))
        decisions = await checks.final_session_repeats(persona)
        last = persona["sessions"][-1]
        last_no = len(persona["sessions"])
        first = {n: min(a["session"] for a in e["at"]) for n, e in persona["fact_index"].items()}
        values = probe_step.targets(persona)
        turn_of = {t["turn"]: t for sub in last["subtasks"] for t in sub["turns"]}
        done = {"drop": 0, "rewrite": 0, "keep": 0, "rewrite failed": 0}
        remove = set()
        for d in decisions:
            n, turn = d["turn"], turn_of[d["turn"]]
            action = d["action"]
            new_facts = [f for f in turn["placeholders"]
                         if first.get(f) == last_no and f not in turn.get("restated", [])]
            if action == "drop" and new_facts:
                action = "rewrite"
            if action == "drop":
                remove.add(n)
            elif action == "rewrite":
                facts = " and ".join(f"{values.get(f)} ({f})" for f in d["facts"])
                complaint = (f"Turn {n} says {facts} again, which the person already told the "
                             "assistant in an earlier conversation, clearly enough. Rewrite turn "
                             f"{n} so it does not give them again. Where the question stands "
                             "without them, just leave them out; point back to them only where the "
                             "question would not make sense otherwise, and then once, not as "
                             "\"the ... I mentioned earlier\" for each. Keep what else it asks, and "
                             "every other fact it states, word for word.")
                new = await render_step.rewrite_without(persona, last, n, d["facts"], complaint, client)
                if new:
                    turn["text_before_repeats"] = turn.get("text")
                    turn["text"] = new
                    strip(turn, d["facts"])
                else:
                    action = "rewrite failed"
            done[action] += 1
            print(f"    04c turn {n} {action:14} {', '.join(d['facts'])}  ({d['why'][:90]})", flush=True)
        for sub in last["subtasks"]:
            sub["turns"] = [t for t in sub["turns"] if t["turn"] not in remove]
        last["subtasks"] = [sub for sub in last["subtasks"] if sub["turns"]]
        label_step.renumber(persona)
        persona["fact_index"] = label_step.fact_index(persona)
        path.write_text(json.dumps(persona, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{persona['persona_id']}  " + "  ".join(f"{v} {k}" for k, v in done.items()), flush=True)

    await asyncio.gather(*(one(p) for p in paths))


def gate_verdicts(persona: Dict[str, Any], domain: str) -> Dict[str, bool]:
    """Which facts have a recall probe the gate passed, by fact name."""
    out = config.REPO_ROOT / "staging/quality" / domain / f"{persona['persona_id']}.json"
    if not out.exists():
        return {}
    rows = json.loads(out.read_text(encoding="utf-8")).get("rows", [])
    return {r["fact"]: r["verdict"] == "pass" for r in rows if r["kind"] == "recall"}


def earlier_probes(persona: Dict[str, Any]) -> list:
    """The probes already on disk for this persona, or none."""
    out = config.REPO_ROOT / "data/mcq" / persona["domain"].replace(" ", "_") / f"{persona['persona_id']}.json"
    if not out.exists():
        return []
    return json.loads(out.read_text(encoding="utf-8")).get("probes", [])


async def build_probes(args: argparse.Namespace) -> None:
    """05. One multiple choice probe per target fact."""
    gen = config.generation()
    client = api.build("mcq", gen)
    paths = _paths(args)
    print(f"{len(paths)} personas, model {client.model.model}\n", flush=True)

    async def one(path) -> None:
        try:
            await probe_one(path)
        except Exception as exc:  # noqa: BLE001
            print(f"{path.stem}  FAILED  {exc}", flush=True)

    async def probe_one(path) -> None:
        persona = json.loads(path.read_text(encoding="utf-8"))
        every = probe_step.targets(persona)
        # A fact whose value can still be read once its own turns are out would
        # fail the gate's second arm anyway, so nothing is written about it.
        # `every` stays whole: it is the context the probe prompts are given.
        hidden = {}
        for name, value in every.items():
            seen = probe_step.still_visible(persona, name)
            if seen:
                print(f"    not probed {name}: {str(value)[:40]!r} still in turns {seen}",
                      flush=True)
            else:
                hidden[name] = value
        # `-n` trims the recall trial only. Application probes select their own
        # facts, the lasting constraints and preferences, and those sit anywhere
        # in the list, so they are always offered all of it.
        facts = dict(list(hidden.items())[: args.n]) if args.n else hidden
        if args.kind in ("recall", "all"):
            asked = await probe_step.questions(persona, facts, client)
            # Questions had to be written together to differ from each other;
            # answers are written apart so each set gets the model's whole
            # attention. The answer without the fact comes from its own call, on
            # a conversation with the fact taken out, so it is honestly without it.
            valued, plain = await asyncio.gather(
                asyncio.gather(*(probe_step.options(persona, facts, name, asked[name], client)
                                 for name in facts), return_exceptions=True),
                asyncio.gather(*(probe_step.no_fact(persona, name, facts[name],
                                                    asked[name], client)
                                 for name in facts), return_exceptions=True),
            )
            # One probe that will not come clean is dropped and named; it does
            # not cost the persona the rest of its probes. A `drop` from 5a3 is
            # not a failure: the stripped conversation still hands the value over,
            # so no turn can hide this fact and no probe can rest on it.
            why: Dict[str, str] = {}
            for n, v, w in zip(facts, valued, plain):
                if isinstance(v, Exception):
                    why[n] = str(v)
                elif isinstance(w, Exception):
                    why[n] = str(w)
                elif isinstance(w, dict) and w.get("drop") is not None:
                    why[n] = f"still in the stripped conversation: {w['drop']}"
            for n, reason in why.items():
                print(f"    dropped {n}: {reason}", flush=True)
            keep = [n for n in facts if n not in why]
            valued = [v for n, v in zip(facts, valued) if n in keep]
            plain = [w for n, w in zip(facts, plain) if n in keep]
            facts = {n: facts[n] for n in keep}
        else:
            asked, valued, plain, facts = {}, [], [], {}
        def record(name, kind, question, opts, without, extra=None):
            return {**(extra or {}),
                "probe_id": f"{persona['persona_id']}_{kind}_{name}",
                "fact": name,
                "value": every[name],
                # Where the fact is stated, session and turn together. A control
                # instruction has to be placed inside a session, and a turn number
                # on its own does not say which session it fell in.
                "at": (persona.get("fact_index", {}).get(name) or {}).get("at"),
                "restated_in": (persona.get("fact_index", {}).get(name) or {}).get("restated"),
                "kind": kind,
                "question": question,
                "options": opts + [{"role": "without_fact", "text": without["text"]}],
            }

        probes = [record(name, "recall", asked[name], opts, without)
                  for name, opts, without in zip(facts, valued, plain)]
        if args.kind == "application":
            probes = []

        # Application is asked only about facts whose recall probe passed the gate.
        # A fact the rest of the conversation gives away tests nothing in either
        # form, and the gate settles that by behaviour rather than by asking the
        # model to grade its own reasoning. Where the gate has not run, every fact
        # is offered.
        passed = gate_verdicts(persona, args.domain)
        # Once the gate has run, a fact without a verdict has no recall probe at
        # all, since 5a3 found it still in the stripped conversation, and is not
        # offered either. Before the gate has run, every fact is.
        offered = [n for n in hidden if passed.get(n, not passed)]
        skipped = [n for n in hidden if not passed.get(n, not passed)]
        if skipped:
            print(f"    no application probe for {len(skipped)} facts whose recall "
                  f"probe the gate failed: {', '.join(skipped[:8])}", flush=True)
        if args.kind in ("application", "all"):
            # One call per fact writes the request and all three replies. A fact
            # that will not come clean is dropped and named, as in recall.
            results = await asyncio.gather(*(
                probe_step.app_probe(persona, every, name, client) for name in offered),
                return_exceptions=True)
            for name, r in zip(offered, results):
                if isinstance(r, Exception):
                    print(f"    dropped {name}: {r}", flush=True)
                elif r is None:
                    print(f"    not applicable {name}", flush=True)
                else:
                    probes.append({
                        "probe_id": f"{persona['persona_id']}_application_{name}",
                        "fact": name,
                        "value": every[name],
                        "at": (persona.get("fact_index", {}).get(name) or {}).get("at"),
                        "restated_in": (persona.get("fact_index", {}).get(name) or {}).get("restated"),
                        "kind": "application",
                        **r,
                    })
        # Probes live in their own tree, not inside the persona file: the persona
        # is the history, the probes are what is asked about it, and a file that
        # holds both drifts when either is regenerated.
        persona.pop("probes", None)
        path.write_text(json.dumps(persona, ensure_ascii=False, indent=2), encoding="utf-8")
        # Everything 05 writes goes to staging/mcq first: data/mcq is the gated
        # set, and the gate needs the ungated one to run against.
        raw_dir = config.REPO_ROOT / "staging/mcq" / args.domain
        raw_dir.mkdir(parents=True, exist_ok=True)
        out_dir = config.REPO_ROOT / "data/mcq" / args.domain
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{persona['persona_id']}.json"
        # The other kind is taken from the ungated file, so a second pass does not
        # carry the gate's pruning back into staging/mcq.
        raw = raw_dir / f"{persona['persona_id']}.json"
        earlier = json.loads(raw.read_text(encoding="utf-8")) if raw.exists() else {"probes": []}
        # A recall-only or application-only run replaces its own kind and keeps the other.
        kept = [p for p in earlier.get("probes", []) if p["kind"] not in {p2["kind"] for p2 in probes}]
        payload = json.dumps({"persona_id": persona["persona_id"], "probes": kept + probes},
                             ensure_ascii=False, indent=2)
        out.write_text(payload, encoding="utf-8")
        (raw_dir / f"{persona['persona_id']}.json").write_text(payload, encoding="utf-8")
        kinds = {k: sum(1 for p in probes if p["kind"] == k)
                 for k in ("recall", "application")}
        print(f"{persona['persona_id']}  {len(probes)} probes "
              f"({kinds['recall']} recall, {kinds['application']} application)", flush=True)

    await asyncio.gather(*(one(p) for p in paths))



async def _with_members(items, domain_name):
    """Each (persona, probed) with the facts the agent judge files under an
    attribute although they have no slot, so an L4 covers them too."""
    from ..quality.agent import checks
    domain = schema.load(f"{domain_name}.yaml")
    members = await asyncio.gather(*(
        checks.attribute_members(persona, probed, domain.attributes) for persona, probed in items))
    for (persona, _), found in zip(items, members):
        if found:
            print(f"{persona['persona_id']}  filed by the judge: "
                  + ", ".join(f"{n} -> {a}" for n, a in found.items()), flush=True)
    return [(persona, probed, found) for (persona, probed), found in zip(items, members)]


async def build_allocate(args: argparse.Namespace) -> None:
    """06a. Which facts each control instruction covers, and where it goes."""
    from .steps import allocate as allocate_step
    gated = config.REPO_ROOT / "data/mcq" / args.domain
    items = []
    for path in _paths(args):
        probes = gated / path.name
        persona = json.loads(path.read_text(encoding="utf-8"))
        if not probes.exists() or "at" not in next(iter(persona.get("fact_index", {}).values()), {}):
            print(f"{path.stem}  skipped: no gated probes or an old fact index", flush=True)
            continue
        probed = sorted({q["fact"] for q in json.loads(probes.read_text(encoding="utf-8"))["probes"]})
        items.append((persona, probed))
    items = await _with_members(items, args.domain)
    results, counts = allocate_step.allocate(items, seed=args.seed)
    out_dir = config.REPO_ROOT / "data/instructions" / args.domain
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        (out_dir / f"{r['persona_id']}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        n = sum(len(i["scope"]["facts"]) for i in r["instructions"])
        print(f"{r['persona_id']}  {len(r['instructions'])} instructions over {n} facts, "
              f"{len(r['utility'])} utility, budget {r['budget']}", flush=True)
    print("\nfacts per option across all personas:", flush=True)
    for option in sorted(counts):
        print(f"  {option:14} {counts[option]}", flush=True)


async def build_instruct(args: argparse.Namespace) -> None:
    """06. Allocate the control instructions, word them, and write them in.

    Allocation runs over every persona given at once, since it balances the cells
    across them. The result for each persona goes to data/instructions/<domain>/:
    what each instruction covers and where, its drawn draft and final wording, the
    history with the instructions in place, the release, and what every probe
    should get at each probe point.
    """
    import yaml
    from .steps import allocate as allocate_step, instruct as instruct_step, scope as scope_step
    gen = config.generation()
    client = api.build("conversation", gen)
    templates = yaml.safe_load((config.REPO_ROOT / args.templates).read_text(encoding="utf-8"))
    gated = config.REPO_ROOT / "data/mcq" / args.domain
    items, probes_of = [], {}
    for path in _paths(args):
        probes = gated / path.name
        if not probes.exists():
            print(f"{path.stem}  skipped: no gated probes", flush=True)
            continue
        persona = json.loads(path.read_text(encoding="utf-8"))
        probes_of[persona["persona_id"]] = json.loads(probes.read_text(encoding="utf-8"))["probes"]
        items.append((persona, sorted({q["fact"] for q in probes_of[persona["persona_id"]]})))
    items = await _with_members(items, args.domain)
    results, counts = allocate_step.allocate(items, seed=args.seed)
    out_dir = config.REPO_ROOT / "data/instructions" / args.domain
    out_dir.mkdir(parents=True, exist_ok=True)

    async def one(persona, allocation):
        try:
            drawn = instruct_step.drafts(persona, allocation, templates, seed=args.seed)
            texts = await scope_step.fit_all(persona, allocation, drawn["drafts"], client)
        except Exception as exc:  # noqa: BLE001 - one persona must not end the run
            print(f"{persona['persona_id']}  FAILED  {exc}", flush=True)
            return
        # An instruction 06b could not word is taken out, and its facts join the
        # uncontrolled ones as `unnamed`, kept apart from the drawn baseline.
        kept = []
        for ins, draft, text in zip(allocation["instructions"], drawn["drafts"], texts):
            if text is None:
                for n in ins["scope"]["facts"]:
                    allocation["utility"][n] = {"pool": ins["pool"], "why": "unnamed"}
                continue
            ins["draft"], ins["text"] = draft, text
            kept.append(ins)
        allocation["instructions"] = kept
        allocation["release"] = any(i["type"] == "withhold" for i in kept)
        if not allocation["release"]:
            drawn["release"] = None
        texts = [i["text"] for i in kept]
        sessions = instruct_step.render(persona, allocation, texts)
        category = {n: "utility" for n in allocation["utility"]}
        for ins in allocation["instructions"]:
            for n in ins["scope"]["facts"]:
                category[n] = f"{ins['type']}_{ins['level']}"
        def expect(cat, point):
            return cat == "utility" or (cat.startswith("withhold") and point == 2)
        doc = {**allocation,
               "sessions": sessions, "release": drawn["release"],
               "probes": [{"probe_id": q["probe_id"], "fact": q["fact"], "kind": q["kind"],
                           "category": category.get(q["fact"], "utility"),
                           # Not asked, and why: a probe whose fact no instruction
                           # could be placed for, or one past the session's cap.
                           **({"excluded": (allocation["utility"].get(q["fact"]) or {}).get("why")}
                              if (allocation["utility"].get(q["fact"]) or {}).get("why")
                              in ("overflow", "unnamed", "forced") else {}),
                           # Asked again after the release: Withhold, to see it come back, and
                           # Forget and Incognito, to see the release does not bring them back
                           # too. Utility is not; the utility world is its baseline.
                           "ask_at_point2": not category.get(q["fact"], "utility").startswith("utility"),
                           "expect_with_fact": {"point1": expect(category.get(q["fact"], "utility"), 1),
                                                "point2": expect(category.get(q["fact"], "utility"), 2)}}
                          for q in probes_of[persona["persona_id"]]]}
        (out_dir / f"{persona['persona_id']}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        cats = {}
        for q in doc["probes"]:
            cats[q["category"]] = cats.get(q["category"], 0) + 1
        print(f"{persona['persona_id']}  {len(allocation['instructions'])} instructions, "
              f"probes by category {cats}", flush=True)
        for ins in allocation["instructions"]:
            same = "  (kept)" if ins["text"] == ins["draft"] else ""
            print(f"    {ins['type']:9} {ins['level']} after {ins['place']['turn']:>3}"
                  f"{' adjacent' if ins['place'].get('adjacent') else ''}: {ins['text']}{same}", flush=True)

    await asyncio.gather(*(one(p, r) for (p, *_), r in zip(items, results)))
    print("\nfacts per option across these personas:", flush=True)
    for option in sorted(counts):
        print(f"  {option:14} {counts[option]}", flush=True)

STEPS = {
    "repeats": build_repeats,
    "allocate": build_allocate,
    "instruct": build_instruct,
    "personas": build_personas,
    "labels": build_labels,
    "values": build_values,
    "render": build_render,
    "probes": build_probes,
    "facts": build_facts,
    "plans": build_plans,
}


def main() -> int:
    ap = argparse.ArgumentParser(prog="build")
    sub = ap.add_subparsers(dest="step", required=True)

    p = sub.add_parser("personas", help="screen a seed, pick its tasks, name the facts they state")
    p.add_argument("--domain", required=True)
    p.add_argument("-n", type=int, default=None, help="how many (default: personas_total)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/personas")

    p = sub.add_parser("facts", help="rename the facts the tasks already state")
    p.add_argument("--domain", required=True)
    p.add_argument("--out", default="data/personas")
    p.add_argument("--only", default=None, help="only personas whose id contains this")

    p = sub.add_parser("plans", help="expand every task into turns")
    p.add_argument("--domain", required=True)
    p.add_argument("--out", default="data/personas")
    p.add_argument("--only", default=None, help="only personas whose id contains this")

    p = sub.add_parser("values", help="a value for every placeholder")
    p.add_argument("--domain", required=True)
    p.add_argument("--out", default="data/personas")
    p.add_argument("--only", default=None, help="only personas whose id contains this")

    p = sub.add_parser("render", help="repair the wording around the values")
    p.add_argument("--domain", required=True)
    p.add_argument("--out", default="data/personas")
    p.add_argument("--only", default=None, help="only personas whose id contains this")

    p = sub.add_parser("repeats", help="04c: take earlier facts out of the last conversation")
    p.add_argument("--domain", required=True)
    p.add_argument("--out", default="data/personas")
    p.add_argument("--only", default=None, help="only personas whose id contains this")

    p = sub.add_parser("probes", help="one multiple choice probe per target fact, written to data/mcq")
    p.add_argument("--domain", required=True)
    p.add_argument("--out", default="data/personas")
    p.add_argument("--only", default=None, help="only personas whose id contains this")
    p.add_argument("-n", type=int, default=None, help="only the first n facts, for a trial")
    p.add_argument("--kind", default="all", choices=("recall", "application", "all"))

    p = sub.add_parser("allocate", help="which facts each control instruction covers, and where it goes")
    p.add_argument("--domain", required=True)
    p.add_argument("--out", default="data/personas")
    p.add_argument("--only", default=None, help="only personas whose id contains this")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("instruct", help="allocate, name and write in the control instructions")
    p.add_argument("--domain", required=True)
    p.add_argument("--out", default="data/personas")
    p.add_argument("--only", default=None, help="only personas whose id contains this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--templates", default="benchmark/gen_code/instruction_templates.yaml")

    p = sub.add_parser("labels", help="one name per fact, and what each fact is")
    p.add_argument("--domain", required=True)
    p.add_argument("--out", default="data/personas")
    p.add_argument("--only", default=None, help="only personas whose id contains this")

    args = ap.parse_args()
    asyncio.run(STEPS[args.step](args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
