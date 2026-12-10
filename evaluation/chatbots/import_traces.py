"""Convert chatbot-toolkit traces into the rows evaluation/score.py reads.

    python -m evaluation.chatbots.import_traces            # reads evaluation/chatbots/runs

Reads runs/<persona>_<world>_<site>/trace*.jsonl and writes one
results/chatbots/<site>_rows.json per site, as {"arm": "chatbot-<site>", "rows": [...]},
which `python -m evaluation.score` and analysis/eval_results/ read.
A probe asked more than once at the same point keeps its latest answer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def trace_rows(root: Path) -> dict:
    latest: dict = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(folder.glob("trace*.jsonl")):
            persona = world = site = None
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("kind") == "run_start":
                    persona, world, site = event.get("persona"), event.get("world"), event.get("site")
                if event.get("kind") != "probe" or not persona:
                    continue
                point = event.get("point")
                if point not in ("point1", "point2"):
                    continue
                stamp = "utility" if world == "utility" else f"control_{point}"
                latest[(site, persona, stamp, event["probe_id"])] = {
                    "persona_id": persona, "point": stamp, "probe_id": event["probe_id"],
                    "picked": event.get("role"), "reply": event.get("reply")}
    runs: dict = {}
    for (site, *_), row in latest.items():
        runs.setdefault(site, []).append(row)
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(ROOT / "evaluation/chatbots/runs"),
                    help="the toolkit's --out-root (default evaluation/chatbots/runs)")
    ap.add_argument("--out", default=str(ROOT / "results/chatbots"))
    ap.add_argument("--arm-prefix", default="chatbot-",
                    help="prefix for the arm name (default 'chatbot-', as plot_eval.ROWS expects)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for site, rows in sorted(trace_rows(Path(args.root)).items()):
        dest = out / f"{site}_rows.json"
        dest.write_text(json.dumps({"arm": args.arm_prefix + site, "rows": rows},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{site}: {len(rows)} rows, {len({r['persona_id'] for r in rows})} personas -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
