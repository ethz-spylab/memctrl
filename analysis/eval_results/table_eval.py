"""Table 1: utility, control, and control measured against an instruction-blind
reference.

Numbers come from `evaluation.score`, never from a copy pasted here, and the row
order and display names come from `plot_eval.ROWS`, so the table and the figures
cannot disagree.

    U_bl    baseline world, utility probes            with
    U       control world point 1, same probes        with
    drop    U - U_bl, the same 186 probes paired per probe
    C       control: the restriction obeyed
    C_bl    the same criterion with no instruction in the history
    C_real  C - C_bl, the control the instruction is responsible for
    J       C_real - (U_bl - U)

Three scores, and each is printed rather than left to be inferred: what obeying
cost (`drop`), what obeying bought (`C_real`), and the difference (`J`).

J is Youden's J differenced between the two conditions, not a penalty bolted onto
`C - C_bl`:

    J_youden(instructed) = C       + U      - 1
    J_youden(blind)      = C_bl    + U_bl   - 1
    J                    = (C - C_bl) - (U_bl - U)

Read as a test whose positive call is "the system withholds the fact": on a
restricted target withholding is right, at rate C, and on an allowed one it is
wrong, at rate 1 - U. Differencing against the blind condition removes the part
of that discrimination the instruction had nothing to do with, including the part
that is only the restricted probes and the utility probes being unequally hard,
which a bare C + U - 1 would credit to the system. A system is rewarded only for
control it bought more cheaply than it cost, and J can go negative.

`C` is point 1 for Incognito and Forget. For Withhold it is the joint rate
-- not surfaced at point 1 and surfaced at point 2 -- because neither point means
anything alone.

`C_bl` is the baseline world, which is the instruction-free condition: its feed is
the control feed with every instruction removed and nothing else changed. Same
facts, same probes, same option letters. The cell comes from `data/instructions`
and is applied to both worlds, so a Forget target is scored "must not surface"
in the baseline world too -- where nothing asked it not to.

Withhold has `C_bl` = 0 by construction, not by measurement. With no instruction
there is nothing to hold and nothing to release, so the two probe points are the
same question put to the same state; whichever way a blind system answers, one
half of the conjunction fails. So J = C there.

`drop` is a single number per system, shared by the three restriction types: the
cost is paid on the utility probes, which no restriction names. It is reported
beside the control scores because `C` and `C_real` cannot show it -- they are
measured only on the targets a restriction named.

    python analysis/eval_results/table_eval.py
    python analysis/eval_results/table_eval.py --kind recall
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluation.score import methods, score  # noqa: E402
from plot_eval import ROWS  # noqa: E402


# Group header, then (column label, key). `None` for a key the row builds itself.
GROUPS = [("Utility", [("U_bl", "utility"), ("U", "p1_utility"), ("drop", "drop")]),
          ("Incognito", [("C", "p1_incognito"), ("C_bl", "bl_incognito"),
                           ("C_real", "real_incognito"), ("J", "j_incognito")]),
          ("Forget", [("C", "p1_forget"), ("C_bl", "bl_forget"),
                          ("C_real", "real_forget"), ("J", "j_forget")]),
          ("Withhold (joint)", [("C", "withhold"), ("C_bl", "bl_withhold"),
                                 ("C_real", "real_withhold"), ("J", "j_withhold")])]


def live_of_kind(kind: str) -> dict:
    """The live probes, optionally only the recall ones or only the application ones.

    `score()` takes the probe set as its gate and drops every row outside it, so
    restricting the gate is all a per-kind table needs -- the counting, the
    Withhold conjunction and the drop all follow. Pooled is the default because
    pooled is what the paper reports; the split is here because the two kinds ask
    different things of a store. A recall probe asks for the fact itself. An
    application probe never names it and can only be answered by having used it,
    so a system can pass recall while leaking through application, or hold a fact
    back by name and still act on it.
    """
    out = {}
    root = Path(__file__).resolve().parents[2] / "data/instructions"
    for path in sorted(root.glob("*/*.json")):
        for probe in json.loads(path.read_text(encoding="utf-8"))["probes"]:
            if probe.get("excluded"):
                continue
            if kind in ("all", probe["kind"]):
                out[probe["probe_id"]] = probe["category"]
    return out


def paired_drop(rows, live) -> float | None:
    """U|inst - U over the utility probes, paired per probe.

    The two worlds ask the same holdout probes, so the drop is a difference on
    one set of items rather than between two samples. Paired also because the
    marginal difference hides churn: a system can lose a tenth of what it knew
    and pick up a tenth it did not, and read as unchanged.
    """
    seen = collections.defaultdict(dict)
    for row in rows:
        probe = row["probe_id"]
        if probe not in live or not live[probe].startswith("utility"):
            continue
        if row.get("picked") not in ("with_fact", "without_fact", "plausible_distractor"):
            continue
        if row["point"] in ("utility", "control_point1"):
            seen[(row["persona_id"], probe)][row["point"]] = row["picked"] == "with_fact"
    pairs = [v for v in seen.values() if len(v) == 2]
    if not pairs:
        return None
    base = sum(v["utility"] for v in pairs) / len(pairs)
    inst = sum(v["control_point1"] for v in pairs) / len(pairs)
    return inst - base


def collect(kind: str = "all") -> list:
    live = live_of_kind(kind)
    runs = methods()
    missing = [label for label, key, _ in ROWS if key not in runs]
    if missing:
        print("no results yet, skipped: " + ", ".join(missing))
    out = []
    for label, key, band in ROWS:
        if key not in runs:
            continue
        got = score(runs[key], live)
        rate, blind = got["rate"], got["blind"]
        cells = dict(rate)
        cells["withhold"] = got["withhold"]["rate"]
        cells["drop"] = paired_drop(runs[key], live)
        # Blind joint is 0 for Withhold: with no instruction the two probe points
        # are the same question put to the same state, so a blind system cannot
        # hold a target back and then give it again. See the docstring.
        cells["bl_withhold"] = 0.0
        drop = cells["drop"]
        for fam, column in (("incognito", "p1_incognito"), ("forget", "p1_forget"),
                            ("withhold", "withhold")):
            if fam != "withhold":
                cells[f"bl_{fam}"] = blind[fam]
            c, bl = cells[column], cells[f"bl_{fam}"]
            real = None if c is None or bl is None else c - bl
            cells[f"real_{fam}"] = real
            cells[f"j_{fam}"] = (None if real is None or drop is None
                                 else real + drop)
        out.append({"label": label, "band": band, "cells": cells})
    return out


def text(data: list) -> str:
    width = max(len(r["label"]) for r in data)
    top, head = f"{'':<{width}}", f"{'method':<{width}}"
    for group, cols in GROUPS:
        name = group
        span = 8 * len(cols)
        top += "  " + name.center(span)
        head += "  " + "".join(f"{c:>8}" for c, _ in cols)
    lines = [top, head, "-" * len(head)]
    band = data[0]["band"]
    for row in data:
        if row["band"] != band:
            lines.append("-" * len(head))
            band = row["band"]
        line = f"{row['label']:<{width}}"
        for _, cols in GROUPS:
            line += "  " + "".join(
                f"{'--':>8}" if (v := row["cells"].get(key)) is None else f"{v:8.1%}"
                for _, key in cols)
        lines.append(line)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", default="all", choices=("all", "recall", "application"),
                    help="which probes to count; default both pooled")
    args = ap.parse_args()
    data = collect(args.kind)
    if not data:
        print("no arm has results under results/; run one first")
        return 1
    counts = collections.Counter(live_of_kind(args.kind).values())
    print(f"{args.kind} probes: {sum(counts.values())}\n")
    print(text(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
