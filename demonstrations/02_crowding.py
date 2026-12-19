"""Render crowding controls and exercise evaluation with known trajectories."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from milestone02.data import COUNTS, SEPARATIONS, Scene, Spectra, describe, draw_scene
from milestone02.evaluation import (
    Prediction,
    assign,
    calibrate,
    pairwise_cost,
    summarize,
)
from milestone02.model import boxes_xyxy
from trajectory_acquisition import FRACTIONS, ROOT


def fixtures(spectra):
    def scene(pixels, displacement, bend, amplitude):
        n = len(amplitude)
        return Scene(
            spectra.hz(np.array(pixels, dtype=float)),
            np.array(displacement, dtype=float),
            np.array(bend, dtype=float),
            np.array(amplitude),
            np.zeros(n),
            np.zeros(n, dtype=int),
            noise_seed=82004,
        )

    adjacent = scene(
        [(126, 128), (128, 128)], [(0, 0), (34, 41)], [(0, 0), (4, -5)], [1.0, 0.8]
    )
    reversed_motion = replace(
        adjacent,
        start=adjacent.start + adjacent.displacement,
        displacement=-adjacent.displacement,
    )
    absent = scene(
        [(126, 126), (128, 128)], [(10, 25), (-17, 35)], [(4, -5), (5, 5)], [1.0, 0.95]
    )
    weak = scene(
        [(126, 126), (128, 128), (127, 129)],
        [(10, 25), (-17, 35), (15, -12)],
        [(4, -5), (5, 5), (0, 2)],
        [1.0, 0.95, 0.18],
    )
    extreme = scene(
        [(127, 128), (128, 128), (128, 129), (129, 128)],
        [(0, 0), (20, 32), (-26, 13), (11, -25)],
        [(0, 0), (0, 2), (-4, -2), (0, 2)],
        [1.0, 0.85, 0.72, 0.58],
    )
    coincident = scene([(128, 128)] * 2, [(10, 23)] * 2, [(2, -2)] * 2, [0.75, 0.5])
    summed = scene([(128, 128)], [(10, 23)], [(2, -2)], [1.25])
    return {
        "Stationary beside moving": adjacent,
        "Reversed traversal": reversed_motion,
        "Weak third peak absent": absent,
        "Weak third peak present": weak,
        "Extreme local crowding": extreme,
        "Coincident pair": coincident,
        "Summed amplitude": summed,
    }


def check_evaluation():
    frames = len(FRACTIONS)
    first = np.column_stack((np.linspace(10, 30, frames), np.zeros(frames)))
    second = first[::-1]
    truth = np.stack((first, second))
    swapped = truth.copy()
    swapped[:, 3:] = truth[::-1, 3:]
    assert len(assign(*pairwise_cost(swapped, truth, (1.5, 1.5)))[0]) == 0
    assert len(assign(*pairwise_cost(truth[:1], truth, (1.5, 1.5)))[0]) == 1
    # In a conflicting assignment, recovering both targets outranks a single
    # exact match. Swapped-time predictions cannot act as hits.
    cost = np.array([[0, 1], [1, 0]])
    valid = np.array([[True, True], [True, False]])
    np.testing.assert_array_equal(assign(cost, valid)[1], [1, 0])
    box_lo, box_hi = np.split(boxes_xyxy(truth), 2, axis=-1)
    centers = (box_lo + box_hi) / 2
    prediction = Prediction(
        truth,
        np.concatenate((truth, swapped)),
        np.array([0.9, 0.8, 0.2, 0.2]),
        np.zeros(2),
        centers,
        centers,
        {"arm": "local"},
    )
    threshold, fp = calibrate([prediction], budget=0.5)
    result = summarize([prediction], threshold)
    assert threshold == 0.8 and fp == 0
    assert result["cluster_recovery"] == 1 and result["proposal_coverage"] == 1
    assert np.all(np.asarray(result["rmse_xy_px_by_time"]) == 0)


def panel(ax, title, image, target, zoom=False):
    amplitude = np.max(np.abs(image))
    ax.imshow(image, cmap="RdBu_r", origin="upper", vmin=-amplitude, vmax=amplitude)
    ax.set_title(title)
    for path in target:
        ax.plot(*path.T, color="black", lw=0.72)
    ax.scatter(
        *target[:, 0].T,
        s=22,
        facecolors="none",
        edgecolors="#542788",
        label="First time",
    )
    ax.scatter(*target[:, -1].T, s=22, marker="x", c="#dd6114", label="Last time")
    if zoom:
        center = (target.max(axis=(0, 1)) + target.min(axis=(0, 1))) / 2
        radius = max(6, np.ptp(target, axis=(0, 1)).max() / 2 + 5)
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] + radius, center[1] - radius)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/02_crowding/preview"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")

    spectra = Spectra()
    check_evaluation()
    controls = fixtures(spectra)
    clean = {
        name: spectra.render(scene, noise_std=0) for name, scene in controls.items()
    }
    difference = clean["Coincident pair"][0] - clean["Summed amplitude"][0]
    np.testing.assert_allclose(
        difference, 0, atol=1e-5 * np.max(np.abs(clean["Summed amplitude"][0]))
    )
    np.testing.assert_allclose(
        clean["Stationary beside moving"][1],
        spectra.xy(controls["Reversed traversal"].positions(1 - np.array(FRACTIONS))),
        rtol=0,
        atol=0.001,
    )
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    for ax, (name, (image, paths)) in zip(axes.flat, clean.items()):
        panel(ax, name, image[0], paths, zoom=True)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center")
    fig.savefig(args.output / "controls.png", dpi=150)
    plt.close(fig)

    metadata = []
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    levels = (
        ("local", 0.25),
        ("local", 0.75),
        ("local", 1.5),
        ("local", 3.0),
        ("density", 4),
        ("density", 16),
        ("density", 32),
        ("density", 48),
    )
    for ax, (arm, level) in zip(axes.flat, levels):
        scene, _, _ = draw_scene(spectra, 20701, "fixtures", 0, arm, level)
        standard, paths = spectra.render(scene)
        paired, paired_paths = spectra.render(scene, paired=True)
        np.testing.assert_array_equal(standard, paired[:1])
        np.testing.assert_array_equal(paths, paired_paths)
        title = f"{level:g} linewidths" if arm == "local" else f"{level} peaks"
        panel(
            ax,
            title,
            standard[0],
            paths[:2] if arm == "local" else paths,
            zoom=arm == "local",
        )
        metadata.append(describe(spectra, scene, arm, level))
    fig.savefig(args.output / "sweeps.png", dpi=150)
    plt.close(fig)

    for split in ("train", "calibration", "test", "shifted"):
        for arm, values in (("local", SEPARATIONS), ("density", COUNTS)):
            for level in values:
                for index in range(32):
                    scene, _, _ = draw_scene(spectra, 20701, split, index, arm, level)
                    xy = spectra.xy(scene.positions(FRACTIONS))
                    assert np.all((xy >= 0) & (xy <= 255))
                    if arm == "local":
                        np.testing.assert_allclose(
                            describe(spectra, scene, arm, level)[
                                "min_separation_linewidths"
                            ],
                            level,
                            atol=1e-4,
                        )
    (args.output / "preview.json").write_text(
        json.dumps(
            {
                "two_vs_one_max_abs_difference": float(np.abs(difference).max()),
                "sweep_levels": metadata,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Crowding, assignment and paired-channel checks passed. Figures in {args.output}"
    )


if __name__ == "__main__":
    main()
