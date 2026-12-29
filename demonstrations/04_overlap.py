"""Plot measured M04 pair recovery and individual predictions on matched inputs."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from demonstrations.m04_pair_plots import (
    BLUE,
    GRID,
    INK,
    LABELS,
    MODELS,
    MUTED,
    ORANGE,
    projection,
    read_scene,
)
from milestone04.overlap_scenes import ROOT, WIDE
from trajectory_acquisition import FRACTIONS

CASES = {
    "random": "Usual motions",
    "early": "Early split",
    "late": "Late split",
    "original": "M01 late split",
    "reverse": "Opposite directions",
    "timing": "Different speeds",
}


def checkpoint_label(weights):
    return {
        "last": "Epoch 100",
        "best": "Validation-selected weights",
        "first_slot": "Slot 0 only",
    }[weights]


def spectrum(ax, image, truth, scale):
    x, y = truth[0, 0]
    ax.imshow(
        image,
        cmap="RdBu_r",
        vmin=-scale,
        vmax=scale,
        interpolation="bilinear",
        extent=(-0.5, 511.5, 255.75, -0.25),
        origin="upper",
    )
    ax.set_xlim(x - 10, x + 10)
    ax.set_ylim(y / 2 + 10, y / 2 - 10)
    for path in truth:
        ax.annotate(
            "",
            xy=path[-1] * [1, 0.5],
            xytext=path[0] * [1, 0.5],
            arrowprops={"arrowstyle": "->", "lw": 1.5, "color": INK},
        )
    ax.scatter(x, y / 2, s=35, zorder=5, facecolor="white", edgecolor=INK, lw=1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_color(GRID)


def paired_example(root, weights, output, index=10):
    """Show the same two predictions through time, selected only by start matching."""
    cases = ("early", "late")
    columns = {m: f"{weights}/{m}" for m in MODELS}
    examples = [read_scene(root, case, index, columns) for case in cases]
    truth = examples[0][1]
    np.testing.assert_array_equal(truth[:, [0, -1]], examples[1][1][:, [0, -1]])
    x, y = np.round(truth[0, 0]).astype(int)
    scale = max(
        abs(image[y - 20 : y + 21, x - 10 : x + 11]).max() for image, _, _ in examples
    )
    project = projection(truth)

    fig, axes = plt.subplots(
        2, 4, figsize=(13.2, 7.7), gridspec_kw={"width_ratios": [0.92, 1, 1, 1]}
    )
    fig.subplots_adjust(
        left=0.075, right=0.98, top=0.765, bottom=0.175, wspace=0.23, hspace=0.42
    )
    fig.text(
        0.054,
        0.935,
        "Two peaks start together. When do they separate?",
        color=INK,
        fontsize=21,
        weight="bold",
    )
    note = "Same starts, endpoints, amplitudes and noise"
    if weights == "best":
        note = "Same pair and noise   ·   Validation-selected weights"
    fig.text(
        0.055,
        0.884,
        f"Hotspot background {index}   ·   200 peaks   ·   {note}",
        color=MUTED,
        fontsize=12,
    )
    headings = ["Input and true paths", *(f"{m}   {LABELS[m]}" for m in MODELS)]
    for ax, title in zip(axes[0], headings):
        fig.text(ax.get_position().x0, 0.808, title, size=13, weight="bold", color=INK)
    for i, (image, targets, results) in enumerate(examples):
        spectrum(axes[i, 0], image, targets, scale)
        axes[i, 0].set_ylabel(
            ("Early split", "Late split")[i],
            fontsize=13,
            labelpad=12,
            color=INK,
            weight="bold",
        )
        for ax, model in zip(axes[i, 1:], MODELS):
            prediction = results[model]
            row, paths = prediction.row, prediction.paths
            ids = row["start_fixed_ids"]
            if min(ids) < 0:
                raise ValueError(f"{model} lacks two start matches in this example")
            paths = project(paths[ids])
            ax.axhline(0, color=GRID, lw=1)
            for path in project(targets):
                ax.plot(FRACTIONS, path, color=INK, ls="--", lw=1.7)
            for j, color in zip(np.argsort(paths[:, -1]), (BLUE, ORANGE)):
                ax.plot(FRACTIONS, paths[j], "o-", color=color, lw=2.2, markersize=4.8)
            ax.text(
                0.01,
                0.98,
                f"{row['strict_fixed']}/2 strict",
                va="top",
                transform=ax.transAxes,
                fontsize=11,
                weight="bold",
                color=INK,
            )
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(GRID)
            ax.set(
                ylim=(-5.6, 5.6),
                xlim=(-0.03, 1.03),
                yticks=[-4, -2, 0, 2, 4],
                xticks=[0, 0.25, 0.5, 0.75, 1],
            )
            ax.set_xticklabels(["0", "¼", "½", "¾", "1"])
            ax.tick_params(colors=MUTED, length=0, pad=5, labelsize=10)
            ax.grid(axis="y", color=GRID, lw=0.65)
            ax.set_axisbelow(True)
    handles = [
        Line2D([], [], color=INK, ls="--", label="True paths"),
        Line2D([], [], color=BLUE, marker="o", label="Prediction 1"),
        Line2D([], [], color=ORANGE, marker="o", label="Prediction 2"),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.045, 0.061),
        ncol=3,
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    fig.text(
        0.559,
        0.094,
        "x   Fraction of acquisition     y   Position along split (ref. px)",
        color=MUTED,
        fontsize=10.4,
    )
    caption = "Colored paths follow the two start matches at score ≥ 0.5. Counts use both spatial axes at all six times."
    if all(
        result.token_distance(result.row["start_fixed_ids"]) == 1
        and not result.slot[result.row["start_fixed_ids"]].any()
        for _, _, models in examples
        for result in models.values()
    ):
        caption += " Both queries came from slot 0 on adjacent tokens."
    fig.text(
        0.055,
        0.04,
        caption,
        fontsize=10.2,
        color=MUTED,
    )
    fig.savefig(output / f"example_{index:03d}.png", dpi=165)
    plt.close(fig)


def separation_profiles(summary, output):
    """Compare the same start-matched backgrounds within each model."""
    models = {
        name: info["paired_separation"]
        for name, info in summary["models"].items()
        if name.startswith("M04") and info.get("paired_separation", {}).get("n")
    }
    if not models:
        return
    fig, axes = plt.subplots(
        2, len(models), figsize=(max(13, 1.5 + 3.85 * len(models)), 7.8), squeeze=False
    )
    fig.subplots_adjust(
        left=0.098, right=0.973, top=0.724, bottom=0.185, hspace=0.28, wspace=0.24
    )
    fig.text(
        0.045,
        0.928,
        "How far apart do the predicted peaks get?",
        color=INK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.973,
        0.934,
        checkpoint_label(summary["weights"]),
        ha="right",
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.046,
        0.871,
        "Separation along the split as a percentage of the true final distance   ·   Score ≥ 0.5",
        color=MUTED,
        fontsize=12,
    )
    for j, (model, values) in enumerate(models.items()):
        x = axes[0, j].get_position().x0
        fig.text(
            x,
            0.807,
            f"{model}   {LABELS[model]}",
            color=INK,
            fontsize=13,
            weight="bold",
        )
        fig.text(
            x, 0.766, f"{values['n']} paired backgrounds", color=MUTED, fontsize=10.6
        )
        for i, (case, color) in enumerate((("early", BLUE), ("late", ORANGE))):
            ax = axes[i, j]
            low, median, high = 100 * np.asarray(values[case]["quartiles"])
            truth = 100 * np.asarray(values[case]["truth_median"])
            ax.fill_between(FRACTIONS, low, high, color=color, alpha=0.15, lw=0)
            ax.plot(FRACTIONS, truth, color=INK, ls="--", lw=1.6)
            ax.plot(FRACTIONS, median, "o-", color=color, lw=2.3, markersize=5)
            ax.text(
                0.027,
                0.93,
                f"{median[-1]:.0f}% at end",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                transform=ax.transAxes,
                color=color,
                fontsize=11,
                weight="bold",
                va="top",
            )
            ax.set(ylim=(-4, 113), xlim=(-0.025, 1.025), yticks=[0, 25, 50, 75, 100])
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "¼", "½", "¾", "1"])
            ax.tick_params(colors=MUTED, length=0, pad=5, labelsize=10)
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(GRID)
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel(
                    CASES[case], fontsize=13, weight="bold", color=INK, labelpad=12
                )
    fig.text(
        0.046,
        0.095,
        "x   Fraction of acquisition      Dashed   Median truth      Solid   Median prediction      Shading   Middle 50% of predictions",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.046,
        0.046,
        "Each model uses backgrounds where it found two starts in both versions. We follow those queries through the acquisition.",
        color=MUTED,
        fontsize=10.5,
    )
    fig.savefig(output / "separation.png", dpi=165)
    plt.close(fig)


def recovery_matrix(summary, output):
    """Keep the same color scale throughout and print every measured percentage."""
    models = [m for m in summary["models"] if m.startswith("M04")]
    info = {m: summary["models"][m]["cases"] for m in models}
    panels = [
        ("Two starts", "start_fixed", False),
        ("Two full paths", "strict_fixed", False),
        ("All queries", "strict_all", False),
        ("Wide control", "strict_fixed", True),
    ]
    n = summary["backgrounds"]
    cases = [k for k in CASES if k in info[models[0]]]
    has_wide = all(WIDE[c] in info[models[0]] for c in cases)
    if not has_wide:
        panels.pop()
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 6.7))
    fig.subplots_adjust(left=0.185, right=0.98, bottom=0.225, top=0.72, wspace=0.12)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "recovery", ["#edf3f6", "#9dced2", "#2d8790", "#0c4858"]
    )
    fig.text(
        0.98,
        0.93,
        checkpoint_label(summary["weights"]),
        ha="right",
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.925,
        "Can the detector recover both peaks?",
        fontsize=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.036,
        0.867,
        f"Percent of pairs recovered    ·    {n} hotspot backgrounds per row    ·    {n // 2} for the original M01 motion",
        color=MUTED,
        fontsize=12,
    )
    for j, (ax, (title, key, wide)) in enumerate(zip(axes, panels)):
        values = np.empty((len(cases), len(models)))
        for i, case in enumerate(cases):
            for col, model in enumerate(models):
                row = info[model][WIDE[case] if wide else case]
                values[i, col] = 100 * row["both"][key] / row["n"]
        ax.imshow(values, vmin=0, vmax=100, cmap=cmap, aspect="auto")
        for (i, col), value in np.ndenumerate(values):
            txt = f"{value:.1f}" if value else "0"
            ax.text(
                col,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=11,
                weight="bold",
                color="white" if value >= 62 else INK,
            )
        ax.set_xticks(np.arange(len(models)), models, fontsize=11, color=MUTED)
        ax.set_yticks(
            np.arange(len(cases)),
            [CASES[k] for k in cases] if j == 0 else [],
            fontsize=11,
            color=INK,
        )
        ax.tick_params(length=0, pad=6)
        ax.xaxis.tick_top()
        ax.set_title(title, fontsize=13, pad=14, loc="center", color=INK, weight="bold")
        ax.spines[:].set_visible(False)
        for k in range(len(models) - 1):
            ax.axvline(k + 0.5, color="white", lw=1.5)
        for i in range(len(cases) - 1):
            ax.axhline(i + 0.5, color="white", lw=1.5)
    fig.text(
        0.036,
        0.147,
        "Strict gates throughout. Starts use the first point. Full paths require the same two predictions at all six times.",
        color=INK,
        fontsize=11,
    )
    note = "Score ≥ 0.5 except in All queries, which keeps all 256."
    if has_wide:
        note += (
            " The wide control moves the same paths at least three linewidths apart."
        )
    fig.text(
        0.036,
        0.097,
        note,
        color=MUTED,
        fontsize=10.6,
    )
    fig.text(
        0.036,
        0.049,
        "Different speeds share a start, an end and a segment. Even two identical predictions can pass that row. See the separate timing test.",
        color=MUTED,
        fontsize=10.6,
    )
    fig.savefig(output / "recovery.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--weights", choices=["last", "best"], default="last")
    parser.add_argument("--report", type=Path, help="Directory holding a subset report")
    args = parser.parse_args()
    output_dir = args.report or args.root / args.weights
    summary = json.loads((output_dir / "summary.json").read_text())
    recovery_matrix(summary, output_dir)
    separation_profiles(summary, output_dir)
    if set(MODELS).issubset(summary["models"]) and {"early", "late"}.issubset(
        summary["models"]["M04A"]["cases"]
    ):
        paired_example(args.root, summary["weights"], output_dir)
