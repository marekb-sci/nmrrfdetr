"""Plot ground truth and predicted keypoints on Milestone 02 spectrum contours."""

import argparse
from pathlib import Path

import numpy as np

from milestone02.diagnostics import FIXED_SCORE, RELAXED_TOLERANCE_XY
from milestone02.evaluation import assign, pairwise_cost
from trajectory_acquisition import FRACTIONS

CONTOUR_LEVELS = (0.02, 0.05, 0.1, 0.2, 0.5)
TIME_MARKERS = ("o", "s", "^", "D", "v", "X")
MAX_ZOOMS = 9


def select_zooms(gt, predicted, gt_match, pred_match, *, pair=None, seed=0):
    """Sample missed GT, matched pairs, and unmatched predictions for the close-ups."""
    zooms = []

    def add_zoom(heading, paths):
        points = paths.reshape(-1, 2)
        low, high = points.min(axis=0), points.max(axis=0)
        for _, xlim, ylim in zooms:
            if (low >= (xlim[0], ylim[1])).all() and (high <= (xlim[1], ylim[0])).all():
                return False
        x, y = (low + high) / 2
        radius = max(6, (high - low).max() / 2 + 4)
        zooms.append((heading, (x - radius, x + radius), (y + radius, y - radius)))
        return True

    pair_members = np.empty(0, dtype=int)
    if pair is not None:
        pair_members = np.flatnonzero(
            (gt[:, None] == pair).all(axis=(-1, -2)).any(axis=1)
        )
        in_pair = np.isin(gt_match, pair_members)
        pair_paths = np.concatenate((pair, predicted[pred_match[in_pair]]))
        add_zoom("Designated pair", pair_paths)

    missed = np.setdiff1d(np.arange(len(gt)), np.concatenate((gt_match, pair_members)))
    unmatched = np.setdiff1d(np.arange(len(predicted)), pred_match)
    groups = (
        [(f"Missed GT {g + 1}", gt[g]) for g in missed],
        [
            (
                f"Matched GT {g + 1} and prediction {p + 1}",
                np.stack((gt[g], predicted[p])),
            )
            for g, p in zip(gt_match, pred_match)
            if g not in pair_members
        ],
        [(f"Unmatched prediction {p + 1}", predicted[p]) for p in unmatched],
    )
    rng = np.random.default_rng(seed)
    shuffled = [
        iter([group[i] for i in rng.permutation(len(group))]) for group in groups
    ]
    for _ in range(3):
        for group in shuffled:
            if len(zooms) == MAX_ZOOMS:
                return zooms
            for candidate in group:
                if add_zoom(*candidate):
                    break

    extras = [candidate for group in shuffled for candidate in group]
    for i in rng.permutation(len(extras)):
        if len(zooms) == MAX_ZOOMS:
            break
        add_zoom(*extras[i])
    return zooms


def plot_keypoints(
    image, gt, predicted, *, title, tolerance=RELAXED_TOLERANCE_XY, pair=None, seed=0
):
    """Draw paths shaped (objects, times, xy) over the 2D spectrum crop.

    Coordinates are (f2 column, f1 row), in pixels. Pass the target paths of
    the designated pair to add a close-up of their neighborhood.
    """
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    pred_match, gt_match = assign(*pairwise_cost(predicted, gt, tolerance))
    gt_matched = np.isin(np.arange(len(gt)), gt_match)
    pred_matched = np.isin(np.arange(len(predicted)), pred_match)
    gt_groups = (
        ("GT matched", gt[gt_matched], "#008353", "-"),
        ("GT unmatched", gt[~gt_matched], "#222222", "-"),
    )
    pred_groups = (
        ("Prediction matched", predicted[pred_matched], "#6e35c2", "--"),
        ("Prediction unmatched", predicted[~pred_matched], "#c42739", "--"),
    )

    scale = np.abs(image).max()
    spectrum = image / scale if scale else image
    low, high = spectrum.min(), spectrum.max()
    levels = [level for level in CONTOUR_LEVELS if low < level < high]
    contour_colors = [
        "0.80" if level == CONTOUR_LEVELS[0] else "0.53" for level in levels
    ]
    height, width = spectrum.shape
    full_limits = ((-0.5, width - 0.5), (height - 0.5, -0.5))
    zooms = select_zooms(gt, predicted, gt_match, pred_match, pair=pair, seed=seed)
    rows = 1 + (len(zooms) + 2) // 3

    def draw_panel(ax, entries, heading, xlim, ylim, *, zoom=False):
        if levels:
            ax.contour(spectrum, levels=levels, colors=contour_colors, linewidths=0.6)
        for _, paths, color, style in entries:
            marker_size = (46 if zoom else 18) + (8 if style == "-" else 0)
            for path in paths:
                ax.plot(*path.T, style, color=color, lw=0.85, alpha=0.85)
            for time, marker in enumerate(TIME_MARKERS):
                ax.scatter(
                    *paths[:, time].T,
                    marker=marker,
                    s=marker_size - 2 * time,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=0.85,
                    zorder=3,
                )
        ax.set(title=heading, xlim=xlim, ylim=ylim, aspect="equal")
        if zoom:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

    fig, axes = plt.subplots(
        rows,
        3,
        squeeze=False,
        figsize=(13.5, 4.25 * rows + 1),
        layout="constrained",
    )
    groups = (gt_groups, pred_groups, gt_groups + pred_groups)
    headings = (
        f"Ground truth ({len(gt)})",
        f"Predictions ({len(predicted)})",
        f"Overlay ({len(gt_match)} matched)",
    )
    for ax, entries, heading in zip(axes[0], groups, headings):
        draw_panel(ax, entries, heading, *full_limits)

    zoom_axes = list(axes[1:].flat)
    for ax, (heading, xlim, ylim) in zip(zoom_axes, zooms):
        draw_panel(ax, gt_groups + pred_groups, heading, xlim, ylim, zoom=True)
    for ax in zoom_axes[len(zooms) :]:
        ax.set_axis_off()

    handles = [
        Line2D([], [], color=color, ls=style, label=label)
        for label, _, color, style in gt_groups + pred_groups
    ]
    handles.extend(
        Line2D(
            [],
            [],
            color="0.2",
            ls="",
            marker=marker,
            markerfacecolor="none",
            label=f"{fraction:g}",
        )
        for marker, fraction in zip(TIME_MARKERS, FRACTIONS)
    )
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=len(handles),
        title="Match status and visible time fraction (t/T)",
        frameon=False,
    )
    axes[0, 1].set_xlabel("f2 crop column (px)")
    fig.supylabel("f1 crop row (px)")
    fig.suptitle(title)
    return fig


def save_keypoint_plot(
    image,
    record,
    directory,
    *,
    score=FIXED_SCORE,
    tolerance=RELAXED_TOLERANCE_XY[0],
    epoch=None,
):
    from matplotlib import pyplot as plt

    split = record.metadata["split"]
    arm = record.metadata["arm"]
    level = record.metadata["level"]
    index = record.metadata["scene_index"]
    scene = f"{level:g} linewidths" if arm == "local" else f"{level:g} peaks"
    epoch_label = f" · epoch {epoch}" if epoch is not None else ""
    title = (
        f"{directory.name} · {split} · {scene} · scene {index}{epoch_label}\n"
        f"Score ≥ {score:g} · whole-path tolerance {tolerance:g} px per axis"
    )
    name = f"{split}_{arm}_{level:g}_scene_{index:03d}_score_{score:g}_tol_{tolerance:g}.png"
    output = directory / "keypoints" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_keypoints(
        image,
        record.truth,
        record.paths[record.scores >= score],
        title=title,
        tolerance=(tolerance, tolerance),
        pair=record.truth[:2] if arm == "local" else None,
        seed=record.metadata.get("noise_seed", 0),
    )
    try:
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_directory", type=Path, help="Run directory containing best.pt"
    )
    parser.add_argument(
        "--split", choices=("test", "shifted", "calibration"), default="test"
    )
    parser.add_argument("--arm", choices=("local", "density"), default="local")
    parser.add_argument(
        "--level", type=float, help="Starting separation in linewidths or peak count"
    )
    parser.add_argument("--scene", type=int, default=0, help="Zero-based scene index")
    parser.add_argument(
        "--score", type=float, default=FIXED_SCORE, help="Minimum prediction score"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=RELAXED_TOLERANCE_XY[0],
        help="Match tolerance in pixels per axis at every keypoint (default %(default)g)",
    )
    args = parser.parse_args()
    if not np.isfinite(args.score) or args.score < 0:
        parser.error("--score must be finite and nonnegative")
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("--tolerance must be finite and positive")

    import matplotlib
    import torch

    from milestone02.data import Spectra
    from milestone02.model import build
    from milestone02.train import benchmark_levels, predict_scene

    matplotlib.use("Agg")
    checkpoint = torch.load(
        args.run_directory / "best.pt", map_location="cpu", weights_only=True
    )
    config = checkpoint["settings"] | {"device": "cpu"}
    levels = benchmark_levels(config)[args.arm]
    level = levels[-1] if args.level is None else args.level
    if level not in levels:
        parser.error(f"--level for {args.arm} must be one of {levels}")
    if not 0 <= args.scene < config["scenes_per_level"]:
        parser.error(f"--scene must be between 0 and {config['scenes_per_level'] - 1}")

    torch.set_num_threads(config["cpu_threads"])
    model, _, _ = build(
        config["head"],
        "cpu",
        config["resolution"],
        config["queries"],
        keypoint_loss_weight=config.get("keypoint_loss_weight", 1.0),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    spectra = Spectra(config.get("paired_late_view", "late"))
    record, image = predict_scene(
        model, config, spectra, args.split, args.arm, level, args.scene
    )
    output = save_keypoint_plot(
        image, record, args.run_directory, score=args.score, tolerance=args.tolerance
    )
    print(output)


if __name__ == "__main__":
    main()
