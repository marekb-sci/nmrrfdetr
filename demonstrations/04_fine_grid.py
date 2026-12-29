"""Visualize where the fine grid helps and which frozen-model changes matter."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from demonstrations.m04_pair_plots import GRID, INK, MUTED

COLORS = {"M04C": "#586c88", "M04I": "#007d75", "M04J": "#cd551b"}
MODELS = list(COLORS)
PATCHES = ("8 px · stride 8", "4 px · stride 4", "8 px · stride 4")
MARKERS = ("o", "D", "s")


def heading(fig, x, y, title, caption):
    fig.text(x, y, title, fontsize=15, color=INK, weight="bold")
    fig.text(x, y - 0.029, caption, fontsize=11, color=MUTED)


def legend(fig, y):
    handles = [
        Line2D([], [], color=COLORS[m], marker=marker, lw=2, label=f"{m}   {patch}")
        for m, marker, patch in zip(MODELS, MARKERS, PATCHES)
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.033, y),
        ncol=3,
        labelcolor=INK,
        fontsize=11.5,
        frameon=False,
        columnspacing=3,
    )


def percent_axis(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, pad=6, labelsize=10.5)


def by_crowding(ax, stored):
    sides = ["16", "8", "4", "2", "0"]
    x = np.arange(len(sides))
    ax.axvspan(1.63, 2.37, color="#e5f5f2", zorder=-1)
    for i, name in enumerate(MODELS):
        y = [stored[name]["first_alone"][s]["recall"] for s in sides]
        ax.plot(
            x + 0.05 * (i - 1),
            y,
            marker=MARKERS[i],
            color=COLORS[name],
            lw=2,
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=0.8,
        )
    counts = [stored["M04C"]["first_alone"][s]["targets"] for s in sides]
    labels = ["16 px", "8 px", "4 px", "2 px", "Shared 2 px"]
    ax.set_xticks(x, [f"{label}\nn = {n:,}" for label, n in zip(labels, counts)])
    ax.set_yticks([0.4, 0.6, 0.8, 1])
    ax.set_ylim(0.35, 1.01)
    percent_axis(ax)


def rates(ax, cpu, metrics, models, low):
    """Dot plot plus exact values, keeping close pairs of numbers legible."""
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(-0.5, len(metrics) + 0.55))
    labels_x = np.linspace(1.03 - 0.10 * len(models), 0.93, len(models))
    start, stop = 0.409, labels_x[0] - 0.08
    for m, x in zip(models, labels_x):
        ax.text(
            x, len(metrics), m, color=COLORS[m], ha="center", va="center", weight="bold"
        )
    for x, val in ((start, low), (stop, 1)):
        ax.text(
            x,
            len(metrics),
            f"{val:.0%}",
            ha="center",
            va="center",
            color=MUTED,
            fontsize=10,
        )
    for i, (metric, label) in enumerate(metrics.items()):
        y = len(metrics) - i - 1
        ax.text(0, y, label, fontsize=11, va="center", color=INK)
        ax.plot([start, stop], [y, y], color=GRID, lw=2, zorder=-2)
        for j, (m, col) in enumerate(zip(models, labels_x)):
            value = cpu[m][metric]
            x = start + (stop - start) * (value - low) / (1 - low)
            offset = ((len(models) - 1) / 2 - j) * 0.22
            ax.scatter(
                x, y + offset, color=COLORS[m], marker=MARKERS[MODELS.index(m)], s=35
            )
            ax.text(
                col,
                y,
                f"{value:.1%}",
                color=COLORS[m],
                fontsize=11,
                ha="center",
                va="center",
            )


def boxes(ax, cpu):
    matrix = np.array([[cpu[m]["boxes_" + donor] for donor in MODELS] for m in MODELS])
    colors = LinearSegmentedColormap.from_list(
        "recall", ["#edf2f7", "#78c3bb", "#005550"]
    )
    ax.imshow(matrix, vmin=0.7, vmax=0.88, cmap=colors, aspect="auto")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            f"{value:.1%}",
            va="center",
            ha="center",
            fontsize=15,
            weight="bold" if i == j else "normal",
            color="white" if value >= 0.827 else INK,
        )
    ax.set_xticks(range(3), [m + " boxes" for m in MODELS])
    ax.set_yticks(range(3), [m + " receives" for m in MODELS])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, colors=MUTED, labelsize=11, pad=9)
    ax.spines[:].set_visible(False)
    for sep in (0.5, 1.5):
        ax.axhline(sep, lw=3, color="white")
        ax.axvline(sep, lw=3, color="white")


def grid_figure(result, family):
    fig = plt.figure(figsize=(16, 10))
    n = result["original"]["M04C"]["targets"]
    fig.text(
        0.041,
        0.937,
        "Where does a finer grid help?",
        fontsize=25,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.957,
        0.94,
        f"{family} motion    ·    {result['spectra']} spectra    ·    {n:,} hotspot targets",
        ha="right",
        fontsize=12,
        color=MUTED,
    )
    legend(fig, 0.885)
    heading(
        fig,
        0.042,
        0.808,
        "Which targets were recovered?",
        "First cell size where a target's box center is alone. Strict recall at score ≥ 0.5.",
    )
    by_crowding(fig.add_axes([0.078, 0.56, 0.373, 0.18]), result["original"])
    cpu = result["cpu"]
    heading(
        fig,
        0.523,
        0.808,
        "How accurate are the selected boxes and paths?",
        "Each row rematches independently. Center tolerances apply to x and y in pixels.",
    )
    rates(
        fig.add_axes([0.523, 0.519, 0.443, 0.231]),
        cpu,
        {
            "references_strict": "Center within ±1.5, ±3",
            "references_tight": "Center within ±0.5, ±1",
            "auxiliary": "Encoder path estimate",
            "decoded": "Decoded path",
            "scored": "Decoded, score ≥ 0.5",
        },
        MODELS,
        0.5,
    )
    heading(
        fig,
        0.042,
        0.421,
        "What happens when the boxes change?",
        "Strict recall with the recipient's own feature map, content and decoder weights.",
    )
    boxes(fig.add_axes([0.137, 0.123, 0.32, 0.207]), cpu)
    heading(
        fig,
        0.523,
        0.421,
        "What if fewer locations can win?",
        "Strict recall over 256 decoded paths. The last row changes only the decoder map.",
    )
    rates(
        fig.add_axes([0.523, 0.099, 0.443, 0.268]),
        cpu,
        {
            "decoded": "All four slots",
            "slot0": "Slot 0 only",
            "best2": "Best two per 8 px cell",
            "best1": "Best one per 8 px cell",
            "thinned": "Fixed site per 8 px cell",
            "smooth": "Smoothed features",
        },
        MODELS[1:],
        0.4,
    )
    fig.text(
        0.042,
        0.042,
        "The lower panels change frozen models at inference. Best locations use slot 0. Fixed sites use all slots and average four grid offsets. "
        "Swapping boxes or smoothing features can disrupt learned behavior.",
        fontsize=10.2,
        color=MUTED,
    )
    return fig


def pair_figure(report):
    """Keep control warnings and conditional gap estimates separate from pair recall."""
    from trajectory_acquisition import FRACTIONS

    fig = plt.figure(figsize=(16, 10))
    n = report["backgrounds"]
    fig.text(
        0.041,
        0.937,
        "What happens when two peaks start together?",
        fontsize=25,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.957,
        0.94,
        f"{n} shared backgrounds    ·    Score ≥ 0.5",
        ha="right",
        fontsize=12,
        color=MUTED,
    )
    legend(fig, 0.885)
    heading(
        fig,
        0.042,
        0.808,
        "Both trajectories recovered",
        "Same endpoints and background. Only the time of separation changes.",
    )
    heading(
        fig,
        0.523,
        0.808,
        "Warnings on a single bright peak",
        "Replace the moving pair with a single stationary peak. Lower is better.",
    )
    pair = fig.add_axes([0.085, 0.537, 0.366, 0.21])
    single = fig.add_axes([0.565, 0.537, 0.366, 0.21])
    heading(
        fig,
        0.042,
        0.414,
        "How long do both late paths match?",
        "Each point rematches from the start through the indicated fraction of time.",
    )
    common = report["common_starts"]["late"]
    heading(
        fig,
        0.523,
        0.414,
        "How far do the late predictions separate?",
        f"Median gap on the {common['n']} backgrounds where all three models found both starts.",
    )
    through = fig.add_axes([0.085, 0.115, 0.366, 0.21])
    gap = fig.add_axes([0.565, 0.115, 0.366, 0.21])
    for ax in (pair, single, through, gap):
        ax.set_ylim(0, 1.07)
        ax.set_yticks(np.arange(0, 1.01, 0.25))
        percent_axis(ax)
    for i, name in enumerate(MODELS):
        cases = report["models"][name]["cases"]
        late = cases["late"]["both"]
        control = cases["summed"]["both"]
        for ax, values in (
            (pair, [cases["early"]["both"]["strict_fixed"], late["strict_fixed"]]),
            (single, [control["start_fixed"], control["absent_strict_fixed"]]),
        ):
            bars = ax.bar(
                np.arange(2) + 0.24 * (i - 1),
                np.array(values) / n,
                width=0.212,
                color=COLORS[name],
            )
            ax.bar_label(
                bars,
                labels=[f"{v}/{n}" for v in values],
                padding=4,
                fontsize=10,
                color=INK,
            )
        style = {
            "lw": 2.2,
            "marker": MARKERS[i],
            "color": COLORS[name],
            "markeredgecolor": "white",
            "markersize": 7,
        }
        keys = ["start_fixed", "through_4_fixed", "through_5_fixed", "strict_fixed"]
        through.plot([0, 0.5, 0.75, 1], [late[k] / n for k in keys], **style)
        if common["n"]:
            gap.plot(FRACTIONS, common["median_gap_over_final_truth"][name], **style)
    pair.set_xticks([0, 1], ["Early split", "Late split"])
    single.set_xticks([0, 1], ["Two start matches", "Both absent paths matched"])
    for ax in (through, gap):
        ax.set_xticks([0, 0.5, 0.75, 1], ["Start", "½", "¾", "End"])
    if common["n"]:
        gap.plot(
            FRACTIONS,
            common["truth_median"],
            color=INK,
            ls="--",
            lw=1.8,
            label="True gap",
        )
        gap.legend(loc="upper left", frameon=False, labelcolor=INK, fontsize=10.5)
    fig.text(
        0.042,
        0.041,
        "Strict recovery checks both axes at every time. A neighboring peak can also give two start matches. "
        "The absent-path check scores the single-peak input against the original late pair.",
        color=MUTED,
        fontsize=10.4,
    )
    return fig


def render(folder, pairs=None):
    result = json.loads((folder / "summary.json").read_text())
    with PdfPages(folder / "grid_diagnostics.pdf") as pdf:
        for split, family in (("test", "Quadratic"), ("shifted", "Sine")):
            fig = grid_figure(result[split], family)
            pdf.savefig(fig)
            fig.savefig(folder / f"{split}.png", dpi=155)
            plt.close(fig)
        if pairs is not None:
            fig = pair_figure(json.loads((pairs / "summary.json").read_text()))
            pdf.savefig(fig)
            fig.savefig(pairs / "pair_recovery.png", dpi=155)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--pairs",
        type=Path,
        help="Optional M04C/I/J early, late and summed report directory",
    )
    args = parser.parse_args()
    matplotlib.rcParams["pdf.fonttype"] = 42
    render(args.folder, args.pairs)
