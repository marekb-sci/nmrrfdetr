"""Replay a native 512 px Head A checkpoint on CPU. No training or new noise."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from milestone02.data import PATCH_SIZE
from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.evaluation import assign, pairwise_cost
from milestone02.model import build
from milestone02.realistic_density import CROP_SIZE, RELAXED_XY, STRICT_XY, infer


def centers(paths):
    """Midrange of each coordinate, the center of the unpadded path envelope."""
    return (paths.min(axis=1) + paths.max(axis=1)) / 2


def shared_cell(points):
    cells = np.floor(points / PATCH_SIZE).astype(int)
    _, index, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return counts[index] > 1


def hits(paths, truth, tolerance):
    # Assign globally before looking at individual regions or subsets.
    _, matched = assign(*pairwise_cost(paths, truth, tolerance))
    return np.isin(np.arange(len(truth)), matched)


def replay(model, images, truth, inside):
    half = PATCH_SIZE // 2
    if truth.min() < half or truth.max() >= CROP_SIZE - half:
        raise ValueError("A target would wrap around the image boundary")

    points = centers(truth)
    results = {}
    predictions = {}
    # Shift the entire observation including noise. Undo the translation on output.
    for offset in (0, half, -half):
        image = np.roll(images, (offset, offset), axis=(-2, -1))
        paths, _, proposals = infer(model, "A", image)
        paths -= offset
        proposals -= offset
        predictions[offset] = paths
        results[offset] = {
            "proposal": hits(proposals[:, None], points[:, None], RELAXED_XY),
            "loose": hits(paths, truth, RELAXED_XY),
            "strict": hits(paths, truth, STRICT_XY),
        }
        if offset == 0:
            constant = np.repeat(centers(paths)[:, None], truth.shape[1], axis=1)
            results[0]["constant_loose"] = hits(constant, truth, RELAXED_XY)
            results[0]["constant_strict"] = hits(constant, truth, STRICT_XY)

    shared = shared_cell(points)
    shifted_shared = shared_cell(points + half)
    changed = inside & (shared != shifted_shared)
    row = {"inside": int(inside.sum()), "changed": int(changed.sum())}
    for key, matched in results[0].items():
        row[key] = int(matched[inside].sum())
    for key, tolerance in (("loose", RELAXED_XY), ("strict", STRICT_XY)):
        fits = (np.abs(truth - points[:, None]) <= tolerance).all(axis=(1, 2))
        row[f"constant_possible_{key}"] = int(fits[inside].sum())
        # Match the combined candidate set once. Both pools have twice the queries.
        for name, other in (("half", 0), ("full", -half)):
            pool = np.concatenate([predictions[half], predictions[other]])
            row[f"{key}_{name}_pool"] = int(hits(pool, truth, tolerance)[inside].sum())

    # Each changed target is seen once alone in its cell and once sharing it.
    # The negative shift repeats the positive shift's cell partition.
    for key in ("proposal", "loose", "strict"):
        original, plus, minus = (results[i][key] for i in (0, half, -half))
        row[f"{key}_alone"] = int(np.where(shared, plus, original)[changed].sum())
        row[f"{key}_shared"] = int(np.where(shared, original, plus)[changed].sum())
        row[f"{key}_half_flip"] = int((original != plus)[inside].sum())
        row[f"{key}_full_flip"] = int((minus != plus)[inside].sum())
    return row


def paired_intervals(rows):
    """Resample spectra together with all their targets and translated views."""
    rng = np.random.default_rng(2026)
    sample = rng.integers(len(rows), size=(10000, len(rows)))
    totals = {
        key: np.array([row[key] for row in rows])[sample].sum(axis=1) for key in rows[0]
    }

    def interval(first, second, subset):
        diff = 100 * (totals[first] - totals[second]) / totals[subset]
        return np.percentile(diff, [2.5, 97.5]).tolist()

    return {
        key: {
            "alone_minus_shared": interval(f"{key}_alone", f"{key}_shared", "changed"),
            "half_minus_full_pool": interval(
                f"{key}_half_pool", f"{key}_full_pool", "inside"
            ),
            "ordered_minus_constant": interval(key, f"constant_{key}", "inside"),
        }
        for key in ("loose", "strict")
    }


def plot(report, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), sharey=True)
    test = report["splits"]["test"]["totals"]
    panels = [
        (
            "Same peaks, different cells",
            "changed",
            "Alone",
            "{}_alone",
            "Shared",
            "{}_shared",
        ),
        (
            "Two views, 512 candidates",
            "inside",
            "8 px apart",
            "{}_half_pool",
            "16 px apart",
            "{}_full_pool",
        ),
        (
            "One view, 256 candidates",
            "inside",
            "Ordered",
            "{}",
            "Constant",
            "constant_{}",
        ),
    ]
    for ax, (title, subset, left, left_key, right, right_key) in zip(axes, panels):
        x = np.arange(2)
        for label, key, dx, color in (
            (left, left_key, -0.19, "#196974"),
            (right, right_key, 0.19, "#bc592e"),
        ):
            values = [
                100 * test[key.format(k)] / test[subset] for k in ("loose", "strict")
            ]
            bars = ax.bar(x + dx, values, width=0.36, label=label, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_title(f"{title}\n{test[subset]:,} targets", fontsize=12)
        ax.set_xticks(x, ["Loose", "Strict"])
        ax.set_ylim(0, 105)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False
        )
    axes[0].set_ylabel("Whole-path recall (%)")
    fig.suptitle(
        "Inside hotspots   /   200 peaks per spectrum   /   test split, all queries",
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/03_grid_and_motion")
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["settings"]
    benchmark = FrozenDensityBenchmark(config)
    model, _, _ = build("A", "cpu", CROP_SIZE, config["queries"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "epoch": checkpoint["epoch"],
        "manifest_sha256": benchmark.digest,
        "splits": {},
    }
    for split in ("test", "shifted"):
        rows = []
        for scene, sample in benchmark.samples(split, paired=config["paired"]):
            if scene["layout"] == "hotspots" and scene["count"] == 200:
                images, truth, _, inside, _ = sample
                rows.append(replay(model, images, truth, inside))
        totals = {key: sum(row[key] for row in rows) for key in rows[0]}
        print(split, totals, flush=True)
        report["splits"][split] = {
            "totals": totals,
            "scenes": rows,
            "paired_95ci_points": paired_intervals(rows),
        }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "counts.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(report, args.output / "grid_and_motion.png")


if __name__ == "__main__":
    main()
