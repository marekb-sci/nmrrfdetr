"""Trace two M04K predictions back to different tokens on the ordinary test set."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from demonstrations.m04_pair_plots import BLUE, GRID, INK, MUTED, ORANGE
from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.realistic_density import CROP_SIZE
from milestone04.grid_results import center_pairs, matched_queries
from milestone04.metrics import SCORE
from milestone04.overlap_metrics import center_cells
from trajectory_acquisition import FRACTIONS

TEAL = "#00766d"
COLORS = (BLUE, ORANGE)
# Selected after evaluation to illustrate three mechanisms. IDs are zero-based.
EXAMPLES = (
    ("test", 8, [117, 119], "One neighbor"),
    ("shifted", 31, [1, 43], "Two neighbors"),
    ("shifted", 11, [22, 82], "One low score"),
)


def example(run, benchmark, split, index, pair):
    with np.load(run / f"{split}_200.npz") as arrays:
        data = dict(arrays)
    sample = next(
        s
        for scene, s in benchmark.samples(split, paired=False)
        if scene["index"] == index
    )
    image, truth, _, region, _ = sample
    np.testing.assert_array_equal(truth, data["truth"][index])
    np.testing.assert_array_equal(region, data["region"][index])
    centers = data["box_centers"][index]
    assert pair in center_pairs(centers, region)["shared_4"].tolist()
    ranks = matched_queries(data, index, -np.inf)[pair]
    kept = matched_queries(data, index, SCORE)[pair]
    assert min(ranks) >= 0 and np.all((kept == ranks) | (kept == -1))
    token = data["token"][index, ranks]
    assert token[0] != token[1] and not data["slot"][index, ranks].any()
    row, col = np.divmod(token, CROP_SIZE // 4)
    sources = np.column_stack((col, row)) * 4 + 2
    cell = np.floor(centers[pair[0]] / 4).astype(int) * 4
    proposals = data["proposals"][index, ranks]
    paths = data["paths"][index, ranks]
    for points in (proposals, center_cells(paths)):
        assert np.all(points // 4 == cell // 4)
    x, y = cell
    crop = image[0, y - 5 : y + 10, x - 5 : x + 10]
    scores = data["scores"][index, ranks]
    np.testing.assert_array_equal(kept >= 0, scores >= SCORE)
    return (
        crop,
        truth[pair] - cell,
        sources - cell,
        proposals - cell,
        paths - cell,
        ranks,
        scores,
    )


def spatial(ax, *, grid):
    ax.set(xlim=(-4, 8), ylim=(8, -4), aspect="equal", xticks=[], yticks=[])
    ax.spines[:].set_color(GRID)
    if grid:
        for x in (0, 4):
            ax.axvline(x, color=GRID)
            ax.axhline(x, color=GRID)
    ax.add_patch(
        Rectangle(
            (0, 0), 4, 4, ec=TEAL, lw=1.6, fc="#e4f4f1" if grid else "none", zorder=2
        )
    )


def draw_row(axes, label, title, sample):
    crop, truth, sources, proposals, paths, ranks, scores = sample
    text, spectrum, tokens, *plots = axes
    text.axis("off")
    text.text(0, 0.91, label, color=MUTED, size=11)
    text.text(0, 0.72, title, color=INK, size=13, weight="bold")
    for k, color in enumerate(COLORS):
        text.text(
            0,
            0.5 - 0.16 * k,
            f"Rank {ranks[k] + 1}  ·  {scores[k]:.2f}",
            color=color,
            weight="bold",
            size=11,
        )
    text.text(
        0, 0.08, f"{sum(scores >= SCORE)}/2 at score ≥ {SCORE}", color=INK, size=11
    )

    scale = np.abs(crop).max()
    spectrum.imshow(
        crop,
        extent=(-5.5, 9.5, 9.5, -5.5),
        origin="upper",
        interpolation="bilinear",
        cmap="RdBu_r",
        vmin=-scale,
        vmax=scale,
    )
    spatial(spectrum, grid=False)
    spatial(tokens, grid=True)
    for path, src, dest, color in zip(truth, sources, proposals, COLORS):
        spectrum.plot(*path.T, lw=1.8, color=INK)
        spectrum.scatter(*path[0], s=30, color="white", ec=INK, zorder=4)
        tokens.plot(*np.stack([src, dest]).T, color=color, lw=2.2, zorder=3)
        tokens.scatter(*src, marker="s", s=65, color="white", ec=color, lw=2, zorder=4)
        tokens.scatter(*dest, s=72, color=color, ec="white", zorder=4)

    for dim, ax in enumerate(plots):
        ax.axhspan(0, 4, color="#e4f4f1")
        for true, path, color in zip(truth, paths, COLORS):
            ax.plot(FRACTIONS, path[:, dim], "o-", lw=2.3, ms=4.5, color=color)
            ax.plot(FRACTIONS, true[:, dim], "--", lw=1.55, color=INK)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "¼", "½", "¾", "1"])
        ax.set_yticks([-2, 0, 2, 4, 6])
        ax.set(xlim=(-0.03, 1.03), ylim=(-2.7, 6.7))
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.tick_params(colors=MUTED, length=0, pad=5)
        ax.spines[:].set_visible(False)


def render(run, grid, output):
    summary = json.loads((grid / "summary.json").read_text())
    if sha256(run / "last.pt") != summary["extra_checkpoint_sha256"]["M04K"]:
        raise ValueError(
            "Provide the M04K checkpoint used in the ordinary grid summary"
        )
    benchmark = FrozenDensityBenchmark(
        json.loads((run / "run.json").read_text())["config"]
    )
    assert summary["data"] == benchmark.digest
    requested = {(split, i) for split, i, *_ in EXAMPLES}
    benchmark.scenes = [
        s
        for s in benchmark.scenes
        if s["layout"] == "hotspots"
        and s["count"] == 200
        and (s["split"], s["index"]) in requested
    ]
    fig, rows = plt.subplots(
        3, 5, figsize=(15, 9), width_ratios=[1, 1.1, 1.1, 1.7, 1.7]
    )
    fig.subplots_adjust(
        left=0.035, right=0.97, top=0.777, bottom=0.12, hspace=0.31, wspace=0.23
    )
    fig.text(
        0.035,
        0.929,
        "M04K   ·   How can one slot recover two peaks in the same cell?",
        size=22,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.879,
        "Both true trajectory centers fall in the green 4 × 4 cell. Each square marks a source token. Its dot marks the encoder proposal center.",
        size=12,
        color=MUTED,
    )
    for ax, title in zip(
        rows[0],
        (
            "Rank and score",
            "Input + truth",
            "Token to proposal",
            "Horizontal position (px)",
            "Vertical position (px)",
        ),
    ):
        ax.set_title(
            title,
            fontsize=12,
            weight="bold",
            color=INK,
            pad=16,
            loc="left" if ax is rows[0, 0] else "center",
        )
    for axes, (split, i, pair, title) in zip(rows, EXAMPLES):
        family = "Quadratic" if split == "test" else "Sine"
        draw_row(
            axes, f"{family}   #{i:03d}", title, example(run, benchmark, split, i, pair)
        )
    fig.text(
        0.035,
        0.055,
        "Encoder rank and decoder score refer to strict matches among all 256 outputs. Curves show truth (dashed) and predictions (solid) over acquisition time.",
        color=MUTED,
        size=11,
    )
    fig.text(
        0.035,
        0.025,
        "Positions use native pixels from the green cell’s top left. Shading spans that cell. The white dots mark starts. Examples were selected after evaluation.",
        color=MUTED,
        size=11,
    )
    output.mkdir(exist_ok=True, parents=True)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"one_cell.{ext}", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("grid", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.run, args.grid, args.output)
