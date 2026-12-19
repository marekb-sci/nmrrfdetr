"""Compare motion on the same simulated peaks across layouts and patch positions."""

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
from milestone02.realistic_density import CROP_SIZE, STRICT_XY, infer
from trajectory_acquisition import FRACTIONS


def motion(paths):
    """Subtract the first point and convert native x,y to reference pixels."""
    return (paths - paths[..., :1, :]) * [1.0, 0.5]


def match_starts(paths, scores, truth, score):
    """Match globally with no information about later times. Keep missed IDs."""
    paths = paths[scores >= score]
    cost, valid = pairwise_cost(paths[:, :1], truth[:, :1], STRICT_XY)
    queries, targets = assign(cost, valid)
    aligned = np.full(truth.shape, np.nan)
    aligned[targets] = motion(paths[queries])
    unique = np.zeros(len(truth), dtype=bool)
    unique[targets] = (valid[queries].sum(1) == 1) & (valid[:, targets].sum(0) == 1)
    return aligned, unique


def shared(truth, offset):
    centers = (truth.min(axis=1) + truth.max(axis=1)) / 2
    cells = np.floor((centers + offset) / PATCH_SIZE)
    _, index, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return count[index] > 1


def replay(model, benchmark, split, paired, score):
    rows = {}
    half = PATCH_SIZE // 2
    for scene, sample in benchmark.samples(split, paired=paired):
        if scene["count"] != 200:
            continue
        image, truth, _, inside, _ = sample
        row = rows.setdefault(scene["index"], {})
        paths, scores, _ = infer(model, "A", image)
        pred, unique = match_starts(paths, scores, truth, score)
        if scene["layout"] == "uniform":
            row.update(uniform=pred, uniform_unique=unique, uniform_truth=truth)
            continue

        if truth.max() + half >= CROP_SIZE:
            raise ValueError("A target would wrap around the image boundary")
        shifted_image = np.roll(image, (half, half), axis=(-2, -1))
        paths, scores, _ = infer(model, "A", shifted_image)
        shifted, shifted_unique = match_starts(paths - half, scores, truth, score)
        original_shared = shared(truth, 0)
        swap = original_shared[:, None, None]
        row.update(
            truth=truth,
            hotspots=pred,
            hotspots_unique=unique,
            inside=inside,
            changed=inside & (original_shared != shared(truth, half)),
            alone=np.where(swap, shifted, pred),
            sharing=np.where(swap, pred, shifted),
            grid_unique=unique & shifted_unique,
        )
    return {key: np.stack([r[key] for r in rows.values()]) for key in rows[0]}


def length(vectors):
    return np.linalg.norm(vectors, axis=-1)


def measure(predicted, truth):
    """Inputs contain displacements from each track's own start."""
    if not len(truth):
        return None
    error = predicted - truth
    mid = FRACTIONS.index(0.5)
    bend_error = error[:, mid] - error[:, -1] / 2
    return {
        "median_travel_by_time": np.median(length(predicted), axis=0).tolist(),
        "rmse_by_time": np.sqrt(np.mean(length(error) ** 2, axis=0)).tolist(),
        "bend_rmse": float(np.sqrt(np.mean(length(bend_error) ** 2))),
        "fraction_squared_error_saved_vs_stationary": float(
            1 - np.sum(error**2) / np.sum(truth**2)
        ),
    }


def compare(truth, eligible, predictions, unique):
    """Keep the same moving targets on both sides, including bad endpoints."""
    moving = (truth != 0).any(axis=(-2, -1))
    both = eligible.copy()
    result = {"moving": int((eligible & moving).sum()), "matched_starts": {}}
    for name, pred in predictions.items():
        matched = np.isfinite(pred[..., 0, 0])
        result["matched_starts"][name] = int((eligible & moving & matched).sum())
        both &= matched

    stationary = both & ~moving
    result["stationary_both"] = int(stationary.sum())
    both &= moving
    if not both.any():
        raise ValueError("No common moving peaks. Try a lower score cutoff.")
    result["both"] = int(both.sum())
    result["both_unique"] = int((both & unique).sum())
    result["true_median_travel_by_time"] = np.median(
        length(truth[both]), axis=0
    ).tolist()
    for name, pred in predictions.items():
        result[name] = measure(pred[both], truth[both])
        result[name]["unique_starts"] = measure(
            pred[both & unique], truth[both & unique]
        )
        result[name]["stationary_travel_p90"] = (
            float(np.percentile(length(pred[stationary][:, -1]), 90))
            if stationary.any()
            else None
        )

    # Bootstrap the difference in endpoint RMSE by paired scene, not by peak.
    sample = np.random.default_rng(2026).integers(len(both), size=(10000, len(both)))
    counts = both.sum(axis=1)[sample].sum(axis=1)
    rmses = []
    for pred in predictions.values():
        squared = length(pred[..., -1, :] - truth[..., -1, :]) ** 2
        by_scene = np.where(both, squared, 0).sum(axis=1)
        keep = counts > 0
        rmses.append(np.sqrt(by_scene[sample].sum(axis=1)[keep] / counts[keep]))
    result["second_minus_first_endpoint_rmse_95ci"] = np.percentile(
        rmses[1] - rmses[0], [2.5, 97.5]
    ).tolist()
    return result


def summarize(data):
    truth = motion(data["truth"])
    # The paired generator changes only the starts of the first 60% of peaks.
    np.testing.assert_allclose(motion(data["uniform_truth"]), truth, atol=1e-4)
    moved = (data["uniform_truth"][..., 0, :] != data["truth"][..., 0, :]).any(-1)
    return {
        "outside_per_spectrum": float((~data["inside"]).sum(axis=1).mean()),
        "layout": compare(
            truth,
            moved,
            {"uniform": data["uniform"], "hotspots": data["hotspots"]},
            data["uniform_unique"] & data["hotspots_unique"],
        ),
        "grid": compare(
            truth,
            data["changed"],
            {"alone": data["alone"], "sharing": data["sharing"]},
            data["grid_unique"],
        ),
    }


def plot(test, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    for ax, stats, title, labels in (
        (
            axes[0],
            test["layout"],
            "Same motions, different layouts",
            ("uniform", "hotspots"),
        ),
        (axes[1], test["grid"], "Same spectrum, shifted grid", ("alone", "sharing")),
    ):
        ax.plot(
            FRACTIONS,
            stats["true_median_travel_by_time"],
            "--",
            color="#435162",
            label="Truth",
        )
        for label, color in zip(labels, ("#14776f", "#bf512d")):
            ax.plot(
                FRACTIONS,
                stats[label]["median_travel_by_time"],
                "o-",
                color=color,
                label=label.title(),
            )
        ax.set_title(
            f"{title}\n{stats['both']:,} moving peaks matched at the start", fontsize=11
        )
        ax.set_xlabel("Acquisition fraction")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Median distance from start (reference px)")
    fig.savefig(output / "travel.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--score", type=float, default=0.5)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/03_motion_by_layout")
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
        "checkpoint_sha256": sha256(args.checkpoint),
        "epoch": checkpoint["epoch"],
        "manifest_sha256": benchmark.digest,
        "fractions": FRACTIONS,
        "score": args.score,
        "start_tolerance_xy": STRICT_XY,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("test", "shifted"):
        data = replay(model, benchmark, split, config["paired"], args.score)
        report[split] = summarize(data)
        for key in ("layout", "grid"):
            result = report[split][key]
            print(
                split,
                key,
                result["both"],
                "common starts among",
                result["moving"],
                "moving peaks",
                flush=True,
            )
    plot(report["test"], args.output)
    (args.output / "motion.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
