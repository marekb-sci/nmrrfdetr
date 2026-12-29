"""A printable page of M04 pair disagreements, motion families and single controls."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from demonstrations.m04_pair_plots import BLUE, GRID, INK, MUTED, ORANGE
from milestone03.metrics import SCORE
from milestone04.peak_counts import MODELS

PURPLE = "#6447aa"
COLORS = (BLUE, ORANGE, PURPLE)
CASES = (
    ("early", "Early split"),
    ("late", "Late split"),
    ("random", "Ordinary motion"),
)


def read(directory, name):
    with (directory / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def measurements(directory):
    records = {}
    for row in read(directory, "sites"):
        key = (
            row["case"],
            row["model"],
            row["view"],
            row["subset"],
            float(row["cutoff"]),
        )
        records[key] = row
    for row in read(directory, "ordinary"):
        if row["split"] == "pooled":
            key = (row["group"], row["model"], row["view"], "all", float(row["cutoff"]))
            row["extra_sites"] = row["sites_with_extras"]
            records[key] = row

    def get(group, model, view="path_loose", family="all", score=SCORE):
        row = records[group, model, view, family, score]
        return {k: int(row[k]) for k in ("sites", "zero", "one", "two", "extra_sites")}

    return get


def disagreements(ax, directory):
    rows = {
        r["case"]: r
        for r in read(directory, "joint")
        if r["event"] == "displayed_two"
        and r["subset"] == "all"
        and float(r["cutoff"]) == SCORE
    }
    limit = max(int(rows[k][p]) for k, _ in CASES for p in ("J2_I1_K1", "J1_I2_K2")) + 7
    ax.set(xlim=(-2 * limit, limit), ylim=(-0.7, 3.2))
    ax.vlines(0, -0.5, 2.45, lw=1, color=MUTED)
    for x, label, color in ((-0.5, "J alone", ORANGE), (0.5, "I and K", BLUE)):
        ax.text(x * limit, 2.8, label, color=color, ha="center", weight="bold")
    for y, (case, label) in zip((2, 1, 0), CASES):
        ax.text(-2 * limit, y, label, color=INK, va="center")
        for key, sign, color in (("J2_I1_K1", -1, ORANGE), ("J1_I2_K2", 1, BLUE)):
            count = int(rows[case][key])
            ax.barh(y, sign * count, height=0.42, color=color)
            ax.text(
                sign * (count + 4),
                y,
                str(count),
                ha="center",
                va="center",
                color=color,
                weight="bold",
            )


def table(ax, headers, rows, x):
    ax.set(xlim=(0, 1), ylim=(-0.6, len(rows) + 0.55))
    for i, cells in enumerate([headers, *rows]):
        y = len(rows) - i
        if i and i % 2:
            ax.add_patch(Rectangle((0, y - 0.5), 1, 1, facecolor="#f1f6f9"))
        for j, (position, cell) in enumerate(zip(x, cells, strict=True)):
            color = MUTED if i == 0 else INK
            if cell in MODELS:
                color = COLORS[MODELS.index(cell)]
            ax.text(
                position,
                y,
                cell,
                color=color,
                ha="left" if j == 0 else "center",
                va="center",
                weight="bold" if i == 0 else "normal",
            )


def pairs(ax, get):
    rows = []
    for group, label in CASES:
        for family in ("quadratic", "sine"):
            cells = [label, family.capitalize()]
            for model in MODELS:
                a = get(group, model, "path_loose", family)
                b = get(group, model, "path_strict", family)
                cells.append(f"{a['two']} / {b['two']}")
            rows.append(cells)
    table(
        ax, ["Shared start", "Family", *MODELS], rows, (0.015, 0.36, 0.55, 0.73, 0.91)
    )


def singles(ax, get):
    rows = []
    for group, label in (
        ("summed", "Bright stationary"),
        ("one_line", "Bright moving"),
        ("isolated", "Ordinary isolated"),
    ):
        for model in MODELS:
            r = get(group, model)
            n = r["extra_sites"]
            rows.append(
                [label, model, r["zero"], r["one"] - n, n, f"{n / r['sites']:.1%}"]
            )
    table(
        ax,
        ["Single", "Model", "Zero", "Once", "2+", "2+ rate"],
        rows,
        (0.015, 0.425, 0.56, 0.675, 0.79, 0.92),
    )


def thresholds(ax, get):
    rows = (
        ("early", "Both early paths", "two"),
        ("late", "Both late paths", "two"),
        ("lt050", "Both near paths¹", "two"),
        ("summed", "Extra on stationary", "extra_sites"),
        ("one_line", "Extra on moving", "extra_sites"),
        ("isolated", "Extra on isolated", "extra_sites"),
    )
    ax.set(xlim=(-87, 181), ylim=(-0.7, 6.35))
    ax.hlines(2.5, -87, 181, color=GRID)
    for x in (0, 50, 100):
        ax.vlines(x, -0.4, 5.55, color=GRID)
        ax.text(x, 6, f"{x}%", color=MUTED, ha="center", va="center", size=10)
    for x, score, color in ((126, 0.5, INK), (166, 0.35, PURPLE)):
        ax.text(
            x, 6, f"{score:.2f}", weight="bold", color=color, va="center", ha="center"
        )
    for y, (group, label, key) in zip(range(5, -1, -1), rows):
        ax.text(-87, y, label, va="center", color=INK)
        values = []
        for x, score, color in ((126, 0.5, INK), (166, 0.35, PURPLE)):
            counts = get(group, "M04K", score=score)
            value = counts[key] / counts["sites"]
            values.append(100 * value)
            ax.text(x, y, f"{value:.1%}", color=color, va="center", ha="center")
            ax.plot(
                100 * value,
                y,
                "o" if score == 0.5 else "D",
                color=color,
                markersize=7 if score == 0.5 else 5,
                zorder=3,
            )
        ax.plot(values, [y, y], color=MUTED, lw=1.6)


def render(directory):
    get = measurements(directory)
    n = get("late", "M04K")["sites"]
    small = get("lt050", "M04K")["sites"]
    isolated = get("isolated", "M04K")["sites"]
    fig = plt.figure(figsize=(16, 10.8))
    fig.text(
        0.038,
        0.936,
        "When do the models lose a peak?",
        weight="bold",
        size=25,
        color=INK,
    )
    fig.text(
        0.038,
        0.892,
        "M04   /   All models use stride 4. I and K use 4 × 4 patches, J uses overlapping 8 × 8 patches. Only K has one slot per token.",
        color=MUTED,
        size=13,
    )

    def panel(x, y, title, detail):
        fig.text(x, y, title, weight="bold", size=15, color=INK)
        fig.text(x, y - 0.033, detail, size=10.9, color=MUTED)
        ax = fig.add_axes([x, y - 0.325, 0.442, 0.257])
        ax.set_axis_off()
        return ax

    disagreements(
        panel(
            0.038,
            0.829,
            "Which models draw two curves?",
            f"Only the named models draw two. The others draw one. {n} pairs per row.",
        ),
        directory,
    )
    pairs(
        panel(
            0.52,
            0.829,
            "Both true paths recovered",
            f"Loose / strict counts out of {n // 2} pairs in each row. Score ≥ 0.50.",
        ),
        get,
    )
    singles(
        panel(
            0.038,
            0.445,
            "How often does one peak get extra detections?",
            f"Loose paths at 0.50. Each bright control has {n} sites. There are {isolated:,} isolated sites.",
        ),
        get,
    )
    thresholds(
        panel(
            0.52,
            0.445,
            "Lowering the cutoff for M04K",
            "Loose paths at score ≥ 0.50 and ≥ 0.35. Extras count sites with at least one.",
        ),
        get,
    )
    fig.text(
        0.038,
        0.077,
        "Curves use the panel rule at 0.50. Each path must pass on both axes at all six times. The loose tolerance is twice the strict tolerance.",
        color=MUTED,
        size=11,
    )
    fig.text(
        0.038,
        0.043,
        f"¹ The {small} near pairs are mutual nearest neighbors under half a linewidth apart. Ordinary isolated peaks have no neighbor within 1.5 linewidths.",
        color=MUTED,
        size=11,
    )
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"summary.{ext}", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    with matplotlib.rc_context({"pdf.fonttype": 42, "font.size": 11}):
        render(parser.parse_args().directory)
