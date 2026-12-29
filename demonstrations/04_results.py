"""One-page M04 comparison from the saved evaluations and frozen CPU replays."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from demonstrations.m04_pair_plots import BLUE, GRID, INK, MUTED, ORANGE
from milestone03.metrics import SCORE

RUNS = ("M04C", "M04G", "M04H", "M04J", "M04I", "M04K")
FAMILIES = ("test", "shifted")
TEAL = "#00766d"
PALE = "#e4f4f1"


def heading(fig, x, y, title, caption):
    fig.text(x, y, title, fontsize=15, color=INK, weight="bold")
    fig.text(x, y - 0.032, caption, fontsize=10.6, color=MUTED)


def differences(ax, grid):
    rows = [
        ("G", "C", "100 more epochs"),
        ("H", "G", "Pairs + bright singles"),
        ("J", "H", "Stride 8 → 4"),
        ("I", "J", "Patch 8 → 4"),
        ("K", "I", "Four slots → one"),
        ("K", "H", "Equal candidate count"),
    ]
    ax.set(xlim=(-13, 18), ylim=(-0.9, 6.1))
    for x in (-2, 0, 4, 8, 11):
        ax.vlines(x, -0.4, 5.4, color=MUTED if x == 0 else GRID, lw=0.9)
        ax.text(x, -0.8, str(x), color=MUTED, ha="center", size=10)
    for x, label, color in ((14, "Quad.", BLUE), (17.7, "Sine", ORANGE)):
        ax.text(x, 5.75, label, color=color, ha="right", weight="bold")
    for y, (a, b, label) in zip(range(5, -1, -1), rows):
        ax.text(-13, y, f"{a} − {b}", va="center", weight="bold", color=INK)
        ax.text(-10.2, y, label, va="center", color=INK)
        for split, dy, color, x in zip(
            FAMILIES, (0.13, -0.13), (BLUE, ORANGE), (14, 17.7)
        ):
            row = grid[split]["f1_contrasts"][f"M04{a}-M04{b}"]
            low, high = row["paired_95_pp"]
            delta = row["delta_pp"]
            ax.hlines(y + dy, low, high, color=color, lw=2)
            ax.plot(delta, y + dy, "o", ms=5.5, color=color)
            ax.text(x, y, f"{delta:+.2f}", color=color, ha="right", va="center")


def results(ax, grid, pairs):
    ax.set(xlim=(0, 6), ylim=(-0.8, 6.7))
    labels = ["Run", "Quad. F1", "Sine F1", "Early", "Late", "Single¹"]
    for i, label in enumerate(labels):
        ax.text(i + 0.5, 6.1, label, color=MUTED, ha="center", weight="bold")
    for y, name in zip(range(5, -1, -1), RUNS):
        if name == "M04K":
            ax.add_patch(Rectangle((0, -0.5), 6, 1, color=PALE))
        f1 = [grid[s]["original"][name]["f1"] for s in FAMILIES]
        cases = pairs["models"][name]["cases"]
        counts = [cases[k]["both"]["strict_fixed"] for k in ("early", "late")]
        single = cases["summed"]["both"]["start_fixed"]
        cells = [name, *(f"{v:.2%}" for v in f1), *counts, single]
        for i, value in enumerate(cells):
            ax.text(
                i + 0.5,
                y,
                value,
                ha="center",
                va="center",
                color=TEAL if name == "M04K" else INK,
                weight="bold" if i == 0 or name == "M04K" else "normal",
            )
        ax.axhline(y - 0.5, color=GRID, lw=0.8)


def transfers(ax, swaps):
    """Keep the two decoders separate to show interactions with the donor map."""
    ax.set(xlim=(0, 5.25), ylim=(-0.1, 3.1))
    for i, decoder in enumerate(("M04H", "M04J")):
        x = 1.02 + 2.15 * i
        ax.text(
            x + 1, 2.78, f"{decoder} decoder", ha="center", color=INK, weight="bold"
        )
        for j, boxes in enumerate(("M04H", "M04J")):
            ax.text(x + j + 0.5, 2.3, boxes[-1] + " boxes", color=MUTED, ha="center")
    for y, label in ((1.5, "H map"), (0.5, "J map")):
        ax.text(0, y, label, va="center", color=INK, weight="bold")
    for split, offset in zip(FAMILIES, (0.16, -0.16)):
        for row in swaps[split]["conditions"]:
            x = 1.02 + 2.15 * (row["decoder"] == "M04J") + (row["boxes"] == "M04J")
            y = int(row["feature_map"] == "M04H")
            if split == "test":
                native = row["decoder"] == row["boxes"] == row["feature_map"]
                color = PALE if native else "#f0f4f7"
                ax.add_patch(
                    Rectangle((x, y), 1, 1, facecolor=color, edgecolor="white", lw=2)
                )
            ax.text(
                x + 0.5,
                y + 0.5 + offset,
                f"{row['recall']:.2%}",
                ha="center",
                va="center",
                color=BLUE if split == "test" else ORANGE,
                weight="bold",
            )


def late_pairs(ax, pairs):
    total = pairs["backgrounds"]
    counts = pairs["models"]["M04K"]["cases"]["late"]["both"]
    stages = [
        ("Start", "start_fixed"),
        ("Through ½", "through_4_fixed"),
        ("Through ¾", "through_5_fixed"),
        ("All six times", "strict_fixed"),
        ("All six, no cutoff", "strict_all"),
    ]
    ax.set(xlim=(-0.41 * total, total * 1.08), ylim=(-0.6, 4.65))
    for y, (label, key) in zip(range(4, -1, -1), stages):
        n = counts[key]
        ax.text(-0.41 * total, y, label, color=INK, va="center")
        ax.barh(y, total, color="#f0f4f7", height=0.55)
        ax.barh(y, n, color=TEAL if y else MUTED, height=0.55)
        ax.text(n + 0.02 * total, y, str(n), va="center", color=INK, weight="bold")


def render(grid, pairs, swaps, output):
    digests = grid["checkpoint_sha256"] | grid["extra_checkpoint_sha256"]
    for name in RUNS:
        if pairs["models"][name]["checkpoint_sha256"] != digests[name]:
            raise ValueError(f"Different grid and pair checkpoints for {name}")
    for name in ("M04H", "M04J"):
        if swaps["checkpoint_sha256"][name] != digests[name]:
            raise ValueError(f"Different decoder probe checkpoint for {name}")
    if (
        swaps["data"] != grid["data"]
        or grid["score"] != pairs["score"]
        or grid["score"] != SCORE
    ):
        raise ValueError("Check evaluation inputs and score cutoffs")
    n = pairs["backgrounds"]
    fig = plt.figure(figsize=(16, 10))
    fig.text(
        0.035,
        0.935,
        "Milestone 04   ·   Where does a finer grid help?",
        color=INK,
        size=25,
        weight="bold",
    )
    fig.text(
        0.035,
        0.89,
        "M04K uses one slot at stride 4. M04H uses four at stride 8. Both rank 16,384 candidates for 256 decoder pairs.",
        color=MUTED,
        size=13,
    )

    def panel(x, y, width, height):
        ax = fig.add_axes([x, y, width, height])
        ax.set_axis_off()
        return ax

    heading(
        fig,
        0.035,
        0.825,
        "Change in strict hotspot F1",
        "Percentage points with paired 95% intervals over 32 spectra per motion family.",
    )
    differences(panel(0.035, 0.498, 0.456, 0.27), grid)
    heading(
        fig,
        0.535,
        0.825,
        "Ordinary hotspots and shared starts",
        f"F1 at score ≥ {SCORE}. Early and late count both strict paths out of {n} pairs.",
    )
    results(panel(0.535, 0.498, 0.43, 0.27), grid, pairs)
    fig.text(
        0.535,
        0.47,
        "¹ Two starts near a bright single flag a possible false split. Lower is better.",
        color=MUTED,
        size=10,
    )
    heading(
        fig,
        0.035,
        0.404,
        "Swap one decoder input at a time",
        "Strict hotspot recall using all 256 outputs. H uses stride 8 and J uses stride 4.",
    )
    transfers(panel(0.035, 0.113, 0.456, 0.236), swaps)
    fig.text(0.035, 0.083, "Quadratic", color=BLUE, size=11, weight="bold")
    fig.text(0.112, 0.083, "Sine", color=ORANGE, size=11, weight="bold")
    fig.text(
        0.156,
        0.083,
        "Green cells use both inputs from the original model.",
        color=MUTED,
        size=10,
    )
    heading(
        fig,
        0.535,
        0.404,
        "How long do both M04K paths stay accurate?",
        f"Both paths must pass through the indicated time. Each row rematches all {n} late pairs.",
    )
    late_pairs(panel(0.535, 0.109, 0.43, 0.242), pairs)
    fig.text(
        0.535,
        0.083,
        f"The first four rows use score ≥ {SCORE}. The last includes every decoder output.",
        color=MUTED,
        size=10,
    )
    fig.text(
        0.035,
        0.03,
        "Final checkpoints   ·   One training seed   ·   The intervals describe variation across evaluation spectra. The decoder swaps use frozen weights.",
        color=MUTED,
        size=10.5,
    )
    for extension in ("png", "pdf"):
        fig.savefig(output / f"results.{extension}", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path, help="Directory holding the grid probe")
    parser.add_argument(
        "recap", type=Path, help="Directory holding the decoder and overlap results"
    )
    args = parser.parse_args()
    render(
        json.loads((args.grid / "summary.json").read_text()),
        json.loads((args.recap / "overlap/summary.json").read_text()),
        json.loads((args.recap / "decoder_inputs.json").read_text()),
        args.recap,
    )
