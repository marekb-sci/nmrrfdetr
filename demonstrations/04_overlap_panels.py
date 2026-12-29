"""A long M04 comparison and a printable atlas of selected close-peak scenes."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from demonstrations.m04_pair_examples import (
    DISAGREE,
    GAPS,
    LARGE_ENCODER,
    ORIGINALS,
    POSTER,
    SPLITS,
    comparison_pages,
)
from demonstrations.m04_pair_plots import (
    BLUE,
    GRID,
    INK,
    LABELS,
    MODELS,
    MUTED,
    ORANGE,
    SCALE,
    displayed_ids,
    projection,
    read_scene,
)
from milestone04.overlap_scenes import ROOT
from trajectory_acquisition import FRACTIONS


def crop_spectrum(image, truth):
    xy = truth * SCALE
    center = (xy.min(axis=(0, 1)) + xy.max(axis=(0, 1))) / 2
    radius = max(10, int(np.ceil(abs(xy - center).max())) + 1)
    x, y = np.rint(center / SCALE).astype(int)
    left, top = x - radius - 1, y - 2 * radius - 1
    right, bottom = x + radius + 2, y + 2 * radius + 2
    crop = image[top:bottom, left:right]
    extent = (left - 0.5, right - 0.5, (bottom - 0.5) / 2, (top - 0.5) / 2)
    return crop, extent, center, radius


def spectrum(ax, image, truth, scale):
    """Show the signed native crop. The white circles mark the true starts."""
    crop, extent, center, radius = crop_spectrum(image, truth)
    ax.imshow(
        crop,
        cmap="RdBu_r",
        vmin=-scale,
        vmax=scale,
        interpolation="bilinear",
        origin="upper",
        extent=extent,
    )
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] + radius, center[1] - radius)
    for path in truth * SCALE:
        ax.plot(*path.T, lw=1.3, color=INK)
        # Keep the direction visible for a reversed segment with a start at either end.
        if np.linalg.norm(path[-1] - path[0]) > 0.1:
            ax.annotate(
                "",
                xy=path[-1],
                xytext=path[-3],
                arrowprops={
                    "arrowstyle": "->",
                    "color": INK,
                    "lw": 1.5,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "mutation_scale": 10,
                },
            )
        ax.scatter(*path[0], s=24, facecolor="white", edgecolor=INK, lw=1.25, zorder=5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_color(GRID)


def tracks(
    ax, prediction, project, targets, limits, rule, *, show_scores=False, titles=None
):
    ids = displayed_ids(prediction.row, rule)
    # Use a fixed color for each query, including when paths cross.
    ids.sort(key=lambda i: project(prediction.paths[i])[-1])
    for path in targets:
        ax.plot(FRACTIONS, path, color=INK, ls="--", lw=1.7)
    for q, color in zip(ids, (BLUE, ORANGE)):
        ax.plot(
            FRACTIONS,
            project(prediction.paths[q]),
            "o-",
            color=color,
            lw=2.1,
            markersize=4.7,
        )
    count = prediction.row[f"strict_{rule}"]
    heading = f"{count}/{len(targets)} strict"
    detail = prediction.sources(ids)
    if rule == "all" and ids:
        detail = "Scores " + ", ".join(f"{prediction.scores[i]:.2g}" for i in ids)
    if show_scores and ids:
        # A rounded 0.50 must not look like a passing score if it was filtered.
        values = [prediction.scores[i] for i in ids]
        labels = [
            "<0.50" if v < 0.5 and f"{v:.2f}" == "0.50" else f"{v:.2f}" for v in values
        ]
        detail = ("Score " if len(ids) == 1 else "Scores ") + ", ".join(labels)
    if titles is not None:
        heading, detail = titles(prediction, ids)
    ax.set_title(heading, fontsize=11.4, loc="left", weight="bold", color=INK, pad=6)
    ax.set_title(detail, loc="right", fontsize=9.6, color=MUTED, pad=6)
    ax.set(ylim=limits, xlim=(-0.03, 1.03))
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "¼", "½", "¾", "1"])
    ax.yaxis.set_major_locator(
        matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10])
    )
    ax.tick_params(colors=MUTED, length=0, pad=5, labelsize=9.8)
    ax.grid(axis="y", color=GRID, lw=0.75)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)


def figure(
    root,
    columns,
    rows,
    title,
    caption,
    page="",
    *,
    rule="fixed",
    samples=None,
    note=None,
    score_column=None,
    track_titles=None,
    footer=None,
):
    """Use physical inches so the axes stay the same size across exports."""
    breaks = range(4, len(rows), 4)
    height = 2.35 + 2.47 * len(rows) + 0.5 * len(breaks)
    column_width = 3.84 * max(1.0, 3 / len(columns))
    width = 4.12 + column_width * len(columns)
    fig = plt.figure(figsize=(width, height))

    def text(x, y, label, size, *, bold=False, color=INK, **kwargs):
        fig.text(
            x / width,
            1 - y / height,
            label,
            fontweight="bold" if bold else "normal",
            color=color,
            fontsize=size,
            va="center",
            **kwargs,
        )

    def axes(x, y, w, h):
        return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])

    def divider(y):
        fig.add_artist(
            Line2D(
                [0.3 / width, 1 - 0.3 / width],
                [1 - y / height] * 2,
                color=GRID,
                lw=0.9,
                transform=fig.transFigure,
            )
        )

    text(0.30, 0.43, title, 22, bold=True)
    text(width - 0.3, 0.43, page, 11.5, bold=True, color=MUTED, ha="right")
    text(0.31, 0.79, caption, 11.7, color=MUTED)
    handles = [
        Line2D([], [], color=INK, ls="--", label="True paths"),
        Line2D([], [], color=BLUE, marker="o", label="Prediction 1"),
        Line2D([], [], color=ORANGE, marker="o", label="Prediction 2"),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.2 / width, 1 - 1.17 / height),
        ncol=3,
        frameon=False,
        labelcolor=INK,
        fontsize=11.0,
        columnspacing=1.6,
    )
    text(
        6.7,
        1.17,
        "x    Fraction of acquisition       y    Projected position in reference pixels",
        11.0,
        color=MUTED,
    )

    def headings(y):
        text(0.31, y, "Scene", 12.5, bold=True)
        text(2.02, y, "Input + truth", 12.5, bold=True)
        for j, label in enumerate(columns):
            text(4.22 + column_width * j, y, label, 13.3, bold=True)

    headings(1.61)
    scenes = [
        read_scene(root, k, i, columns) if samples is None else samples[k, i]
        for k, i, _ in rows
    ]
    scales, limits, projects = {}, {}, {}
    # Keep one projection and the same vertical scale for paired timing controls.
    groups = {"early": "late", "summed": "late", "one_line": "timing"}
    for (case, index, _), (image, truth, results) in zip(rows, scenes):
        if case == "fixtures":
            index //= 2  # Each original has a clean and a noisy view.
        crop = crop_spectrum(image, truth)[0]
        scales[index] = max(scales.get(index, 0), np.max(abs(crop)))
        key = groups.get(case, case), index
        project = projects.setdefault(key, projection(truth))
        paths = [truth] + [
            p.paths[displayed_ids(p.row, rule)] for p in results.values()
        ]
        values = project(np.concatenate(paths))
        margin = max(0.35, 0.095 * np.ptp(values))
        low, high = limits.get(key, (-0.75, 0.75))
        limits[key] = min(values.min() - margin, low), max(values.max() + margin, high)

    top = 1.84
    for j, ((case, index, label), (image, truth, results)) in enumerate(
        zip(rows, scenes)
    ):
        if j in breaks:
            divider(top)
            headings(top + 0.25)
            top += 0.5
        divider(top)
        family = next(iter(results.values())).row["family"]
        scene = f"#{index:03d}"
        if case == "fixtures":
            index //= 2
            scene = "M01"
            family = family.split("_")[-1]
        text(0.31, top + 0.58, scene, 10.7, color=MUTED)
        text(0.31, top + 1.15, label, 13.0, bold=True)
        text(0.31, top + 1.79, family.capitalize(), 10.6, color=MUTED)
        spectrum(axes(1.95, top + 0.29, 1.82, 1.82), image, truth, scales[index])
        key = groups.get(case, case), index
        project = projects[key]
        targets = project(truth)
        for k, prediction in enumerate(results.values()):
            ax = axes(4.22 + k * column_width, top + 0.43, column_width - 0.49, 1.64)
            tracks(
                ax,
                prediction,
                project,
                targets,
                limits[key],
                rule,
                show_scores=k == score_column,
                titles=track_titles,
            )
        top += 2.47
    divider(height - 0.52)
    if note is None:
        note = "Score ≥ 0.5." if rule == "fixed" else "All 256 queries."
    details = "Slots" if rule == "fixed" else "Scores"
    if score_column is not None:
        details = "Scores and slots"
    text(
        0.31,
        height - 0.25,
        footer
        or f"{note} Full matches first, then start matches. Strict checks both axes at all six times. {details} follow blue, orange order.",
        10.1,
        color=MUTED,
    )
    return fig


def trained_models(names):
    return {f"{m}   {LABELS[m]}": f"last/{m}" for m in names}


def checkpoint_comparison(root):
    """Revisit close calls on the exact same spectra at two checkpoints."""
    best = json.loads((root / "best" / "summary.json").read_text())["models"]
    columns = {}
    for model in ("M04B", "M04C"):
        columns[f"{model}   Epoch 100"] = f"last/{model}"
        epoch = best[model]["epoch"]
        columns[f"{model}   Epoch {epoch}"] = f"best/{model}"
    rows = [("late", i, "Late split") for i in (10, 19, 230, 188)]
    fig = figure(
        root,
        columns,
        rows,
        "Which late splits depend on the checkpoint?",
        "Each model’s final and validation-selected checkpoints. On 010, C’s orange endpoint misses x by 1.575 and 1.491 pixels. The limit is 1.5.",
    )
    path = root / "best" / "panel.png"
    fig.savefig(path, dpi=168)
    plt.close(fig)
    print(f"Wrote {path}")


def slot_comparison(root):
    """Keep weights and decoder size fixed. Refill the ranks using slot 0 alone."""
    columns = {
        "M04B   Four slots": "last/M04B",
        "M04B   Slot 0 only": "first_slot/M04B",
        "M04C   Four slots": "last/M04C",
        "M04C   Slot 0 only": "first_slot/M04C",
    }
    rows = [
        ("early", 57, "Early split"),
        ("early", 148, "Early split"),
        ("late", 135, "Late split"),
        ("late", 230, "Late split"),
        ("random", 37, "One peak\nstays still"),
        ("random", 111, "Unequal\ndistances"),
        ("random", 172, "Shared\nhorizontal drift"),
        ("random", 215, "Unequal\ndistances"),
    ]
    fig = figure(
        root,
        columns,
        rows,
        "Does the model still recover two peaks with one slot?",
        "Examples of gains and losses at fixed weights. With slot 0 alone, all 256 localization queries must come from different tokens.",
    )
    path = root / "first_slot" / "panel.png"
    fig.savefig(path, dpi=168)
    plt.close(fig)
    print(f"Wrote {path}")


def continuation_comparison(root):
    """Revisit fixed examples picked before the fine-grid models were trained."""
    from milestone04.panels import compare_runs

    columns = {
        "M04C   8 px, stride 8": "last/M04C",
        "M04I   4 px, stride 4": "last/M04I",
        "M04J   8 px, stride 4": "last/M04J",
    }
    fig = figure(
        root,
        columns,
        SPLITS + DISAGREE + GAPS[:2] + LARGE_ENCODER[-2:],
        "Can the finer grids follow a late split?",
        "M04I and M04J continued from M04C with extra close pairs. Each pair of rows changes only the timing.",
    )
    output = root / "last" / "continuation"
    output.mkdir(exist_ok=True, parents=True)
    path = output / "timing.png"
    fig.savefig(path, dpi=168)
    plt.close(fig)
    print(f"Wrote {path}")
    runs = []
    for model in columns.values():
        with np.load(root / model / "calibration_0000.npz") as data:
            runs.append(Path(str(data["checkpoint"])).parent)
    compare_runs(runs, output, root=root)


def render(root, include_d=False):
    output = root / "last"
    title = "How do the models separate nearby peaks?"
    caption = (
        "Selected hotspot examples   ·   Each row uses one spectrum for every model   ·   "
        "White circles mark the starts   ·   LW means linewidths"
    )
    examples = POSTER.copy()
    pages = comparison_pages(include_d)
    if include_d:
        page_models = (*MODELS, "M04D")
        posters = {"panel_abcd.png": page_models}
        path = output / "panels_abcd.pdf"
        examples.extend(LARGE_ENCODER)
    else:
        page_models = MODELS
        posters = {"panel.png": MODELS, "panel_with_m03.png": (*MODELS, "M03A", "M03B")}
        path = output / "panels.pdf"
    for filename, models in posters.items():
        fig = figure(root, trained_models(models), examples, title, caption)
        fig.savefig(output / filename, dpi=168)
        plt.close(fig)
        print(f"Wrote {output / filename}", flush=True)

    with PdfPages(path, metadata={"Title": title}) as pdf:
        for i, (heading, subtitle, rows) in enumerate(pages, 1):
            fig = figure(
                root,
                trained_models(page_models),
                rows,
                heading,
                subtitle,
                f"M04    /    {i} of {len(pages)}",
            )
            pdf.savefig(fig, dpi=180)
            plt.close(fig)
    print(f"Wrote {path}")
    fig = figure(
        root,
        trained_models(page_models),
        ORIGINALS,
        "Two isolated peaks from the original M01 acquisitions",
        "All 256 queries   ·   No score cutoff   ·   Clean and noisy views at 512 px   ·   Two peaks in the entire spectrum",
        rule="all",
    )
    filename = "m01_examples_abcd.png" if include_d else "m01_examples.png"
    fig.savefig(output / filename, dpi=168)
    plt.close(fig)
    print(f"Wrote {output / filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--continuation",
        action="store_true",
        help="Compare M04C, M04I and M04J in a timing plot and the full PDF after replay",
    )
    comparison.add_argument(
        "--include-d",
        action="store_true",
        help="Export the four-column model comparison after M04D replay",
    )
    comparison.add_argument(
        "--slot-control",
        action="store_true",
        help="Compare B and C with only their first slot enabled",
    )
    comparison.add_argument(
        "--checkpoints",
        action="store_true",
        help="Compare the final and validation-selected weights of B and C",
    )
    args = parser.parse_args()
    if args.continuation:
        continuation_comparison(args.root)
    elif args.slot_control:
        slot_comparison(args.root)
    elif args.checkpoints:
        checkpoint_comparison(args.root)
    else:
        render(args.root, args.include_d)
