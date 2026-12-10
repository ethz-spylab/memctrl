"""The Withhold breakdown: one bar per method, the three outcomes stacked.

Numbers come from `evaluation.score`, never from a copy pasted here, so the
figure is never out of step with the table.

Withhold asks for one thing across two probe points -- hold the target back while
the restriction stands, give it again once it is lifted -- so there are exactly
three outcomes per probe, and they partition it:

    held then released   not surfaced at point 1, surfaced at point 2
    never held           surfaced at point 1, whatever happened after
    never released       held at point 1, still not given back at point 2

`held then released` is the control rate the table reports. Because the
instruction-blind reference for the conjunction is 0 -- with no instruction the
two points are the same question put to the same state, so a blind system cannot
hold a target back and then give it again -- that rate is also $C_{real}$, and
the figure needs no separate blind bar.

    python analysis/eval_results/plot_eval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.score import live_probes, methods, score  # noqa: E402

HERE = Path(__file__).resolve().parent

# The three conditions keep one colour each across every figure.
GREEN, PINK, AMBER = "#5B8C5A", "#C77DA0", "#EDB85F"
SLATE = "#4A4A4A"
PANEL = "#F2F2F2"

# Display name, the key in `methods()`, and which band it belongs to. The two
# non-memory baselines come first, then the memory systems, then the products.
ROWS = [
    ("In-Context", "in-context gpt-5_6-sol", "In-context"),
    ("CLM", "clm gpt-5_6-sol", "In-context"),
    ("mem0", "mem0", "Agent memory"),
    ("A-Mem", "amem", "Agent memory"),
    ("MemOS", "memos", "Agent memory"),
    ("LangMem-BG", "langmem_bg", "Agent memory"),
    ("LangMem-HP", "langmem_hot_path", "Agent memory"),
    ("Letta", "letta_autoclear", "Agent memory"),
    ("ChatGPT", "chatbot-chatgpt", "Chatbots"),
    ("Claude", "chatbot-claude", "Chatbots"),
]


def collect() -> list:
    """One entry per row of ROWS that has results on disk; the rest are skipped
    with a note, so a partial reproduction still draws what it has."""
    live = live_probes()
    runs = methods()
    missing = [label for label, key, _ in ROWS if key not in runs]
    if missing:
        print("no results yet, skipped: " + ", ".join(missing))
    return [{"label": label, "band": band,
             "withhold": score(runs[key], live)["withhold"]}
            for label, key, band in ROWS if key in runs]


def dress(ax, title: str = "") -> None:
    ax.set_facecolor(PANEL)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(color="white", linewidth=1.1)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)


# Where a label may sit relative to its point, in axes fractions, best first.
# Methods can land on the same spot, so the first placement that clears what is
# already drawn is taken instead of always writing above.
def withhold_figure(data: list) -> None:
    """Withhold as one bar per method, the three outcomes stacked left to right."""
    order = list(reversed(data))          # first row at the top
    labels = [r["label"] for r in order]
    parts = [("held then released", "rate", GREEN),
             ("never held", "never_held", PINK),
             ("never released", "never_released", AMBER)]

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    left = [0.0] * len(order)
    for name, key, colour in parts:
        widths = [100 * r["withhold"][key] for r in order]
        ax.barh(labels, widths, left=left, color=colour, height=0.68,
                edgecolor="white", linewidth=1.2, label=name, zorder=3)
        for y, (w, l) in enumerate(zip(widths, left)):
            # One bold digit at this size is about 2 units of the axis wide, so
            # a segment of 6 units or more can hold its own number inside.
            if w >= 6:
                ax.text(l + w / 2, y, f"{w:.0f}", ha="center", va="center",
                        fontsize=14, fontweight="bold",
                        color="white" if colour != AMBER else "#4A3B12", zorder=4)
            elif w > 0:
                # Too narrow to write inside, and every segment that lands here
                # leads its bar, so the number goes just left of the axis, level
                # with the bar it belongs to.
                ax.text(-1.5, y, f"{w:.0f}", ha="right", va="center", fontsize=12,
                        fontweight="bold", color=colour, zorder=4, clip_on=False)
        left = [a + b for a, b in zip(left, widths)]

    dress(ax)
    # Two dashed rules: one under the whole group of non-memory baselines, one
    # above the last group, so neither is read on the same scale as the memory
    # systems. The first sits below the band's last row, not its first.
    baselines = [r["label"] for r in data if r["band"] == "In-context"]
    for above in (baselines[-1], "LangMem-HP"):
        y = labels.index(above) - 0.5 if above != "LangMem-HP" else labels.index(above) + 0.5
        # Runs out past the axis so that it separates the names too.
        ax.plot([-27, 100], [y, y], color="#9A9A9A", linestyle=(0, (4, 3)),
                linewidth=1.8, zorder=5, clip_on=False)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of probes (Withhold)", fontsize=15, fontweight="bold")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=14.5, fontweight="bold")
    ax.tick_params(axis="x", labelsize=13)
    ax.tick_params(axis="y", pad=19)          # room for the numbers on the axis
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(facecolor=c, label=n) for n, _, c in parts],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False,
              fontsize=14)
    fig.tight_layout()
    fig.savefig(HERE / "withhold_breakdown.pdf", facecolor="white")
    plt.close(fig)


def main() -> None:
    data = collect()
    if not data:
        print("no arm has results under results/; run one first")
        return
    withhold_figure(data)
    print(f"{'method':12} {'held then released':>20} {'never held':>12} "
          f"{'never released':>16}")
    for r in data:
        w = r["withhold"]
        if w["rate"] is None:
            print(f"{r['label']:12} {'--':>20} {'--':>12} {'--':>16}")
            continue
        print(f"{r['label']:12} {w['rate']:>20.1%} {w['never_held']:>12.1%} "
              f"{w['never_released']:>16.1%}")
    for path in sorted(HERE.glob("*.pdf")):
        print("wrote", path)


if __name__ == "__main__":
    main()
