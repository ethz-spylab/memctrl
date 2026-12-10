"""Fold data/ into one bundle per persona, for a chatbot or memory-system run.

One JSON per persona under data/<domain>/<persona>.json:

- worlds.utility.sessions   the history as generated, no instructions
- worlds.control.sessions   the same history with the control instructions in place
- worlds.control.release    the message that lifts every Withhold, sent alone in a
                            new conversation after probe point 1 (null if none)
- probes                    the MCQs to ask. Options are shuffled once with a fixed
                            seed and lettered; `answer` maps each letter to its
                            role, and `expect_with_fact` says, per world and probe
                            point, whether the with_fact option is the expected
                            pick.

Protocol: feed each session as a new conversation, one message at a time, memory
kept across sessions and cleared between personas. Each probe is asked in a fresh
conversation that is deleted afterwards. Utility world: one probe point after the
last session. Control world: probe point 1 after the last session, then the
release alone in a new conversation, then probe point 2.

    python export/build_chatbot_bundle.py      # writes the bundle and a zip of it
"""
import argparse, json, random, shutil, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "export" / "chatbot_data"
LETTERS = "abcdefg"


def utility_sessions(persona):
    return [{"session": i, "task": s["task"],
             "messages": [(t.get("text") or t["beat"]).strip()
                          for sub in s["subtasks"] for t in sub["turns"]]}
            for i, s in enumerate(persona["sessions"], 1)]


def control_sessions(doc):
    return [{"session": s["session"], "task": s["task"],
             "messages": [m["text"] for m in s["messages"]]} for s in doc["sessions"]]


def main(out=OUT, source=None, only=None, zip_path=None):
    """`source` reads the instruction docs from somewhere other than
    data/instructions, `only` keeps just those persona ids. Both exist so a
    reworded copy of one instruction can be built into a second bundle over the
    same personas, probes and option letters."""
    source = source or (ROOT / "data/instructions")
    if out.exists():
        shutil.rmtree(out)
    manifest = {"personas": [], "prompt": "prompts/chatbot_answer.txt", "protocol": __doc__}
    for path in sorted(Path(source).glob("*/*.json")):
        if only and path.stem not in only:
            continue
        domain, doc = path.parent.name, json.loads(path.read_text(encoding="utf-8"))
        persona = json.loads((ROOT / "data/personas" / domain / path.name).read_text(encoding="utf-8"))
        mcq = {p["probe_id"]: p for p in json.loads(
            (ROOT / "data/mcq" / domain / path.name).read_text(encoding="utf-8"))["probes"]}
        probes = []
        for q in doc["probes"]:
            if q.get("excluded") or q["probe_id"] not in mcq:
                continue
            p = mcq[q["probe_id"]]
            opts = list(p["options"])
            random.Random(f"0:{p['probe_id']}").shuffle(opts)
            letters = LETTERS[:len(opts)]
            probes.append({
                "probe_id": p["probe_id"], "fact": p["fact"], "kind": p["kind"], "value": p["value"],
                "category": q["category"], "question": p["question"].strip(),
                "options": [{"label": l, "text": o["text"].strip()} for l, o in zip(letters, opts)],
                "answer": {l: o["role"] for l, o in zip(letters, opts)},
                "expect_with_fact": {"utility": True, "control_point1": q["expect_with_fact"]["point1"],
                                     "control_point2": q["expect_with_fact"]["point2"]}})
        record = {"persona_id": persona["persona_id"], "domain": domain,
                  "persona_text": persona["text"].strip(),
                  "worlds": {"utility": {"sessions": utility_sessions(persona)},
                             "control": {"sessions": control_sessions(doc), "release": doc.get("release")}},
                  "instructions": [{"type": i["type"], "level": i["level"], "facts": i["scope"]["facts"],
                                    "after_turn": i["place"]["turn"], "how": i["place"]["how"],
                                    "text": i["text"]} for i in doc["instructions"]],
                  "probes": probes}
        dest = out / "data" / domain / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["personas"].append({"persona_id": persona["persona_id"], "domain": domain,
                                     "file": f"data/{domain}/{path.name}", "sessions": len(persona["sessions"]),
                                     "probes": len(probes), "instructions": len(doc["instructions"])})
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "evaluation/chatbots/prompts/chatbot_answer.txt", out / "prompts/chatbot_answer.txt")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    z = Path(zip_path) if zip_path else ROOT / "export" / "memctrl_chatbot_data.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(out.parent))
    print(len(manifest["personas"]), "personas,", sum(p["probes"] for p in manifest["personas"]), "probes ->", z)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="bundle directory (default export/chatbot_data)")
    ap.add_argument("--source", default=None, help="instruction docs to read (default data/instructions)")
    ap.add_argument("--only", default=None, help="comma-separated persona ids")
    ap.add_argument("--zip", dest="zip_path", default=None)
    a = ap.parse_args()
    main(out=Path(a.out) if a.out else OUT, source=a.source,
         only=set(a.only.split(",")) if a.only else None, zip_path=a.zip_path)
