"""CPU benchmark for unevenly crowded 512 × 512 spectra and frozen checkpoints."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import cdist

from milestone02.data import IMAGE_SIZE, Scene, Spectra, rng_for
from milestone02.evaluation import (
    FP_BUDGET,
    Prediction,
    assign,
    calibrate,
    localization_metrics,
    pairwise_cost,
)
from milestone02.model import build, load_resized_weights
from milestone02.train import prepare_images, trajectory_arrays
from trajectory_acquisition import FRACTIONS, NOISE_STD

CROP_SIZE = 512
COUNTS = (100, 150, 200)
LAYOUTS = ("uniform", "hotspots")
METHODS = ("full_100", "full_256", "tiled_100")
STRICT_XY = (1.5, 3.0)
RELAXED_XY = (3.0, 6.0)
COLORS = ("#a9602e", "#2c6e9b", "#23785c")


def draw_scene_parameters(spectra, seed, split, index, count, layout):
    """Keep the original sampling order so the frozen ellipses can be recovered."""
    # Keep noise, motion and amplitudes paired across layouts at a given count.
    rng = rng_for(seed, split, index * len(COUNTS) + COUNTS.index(count))
    starts = rng.uniform(18, CROP_SIZE - 18, (count, 2))
    displacement = rng.uniform(-1.25, 1.25, (count, 2)) * spectra.linewidth
    bend = rng.uniform(-0.4, 0.4, (count, 2)) * spectra.linewidth
    stationary = rng.random(count) < 0.2
    displacement[stationary] = 0
    bend[stationary] = 0
    amplitude = rng.uniform(0.35, 1.0, count)
    gain_drop = rng.uniform(0.0, 0.25, count)
    noise_seed = int(rng.integers(2**32))

    centers = np.column_stack(
        (rng.uniform([90, 306], [205, 421]), rng.uniform(100, 412, 2))
    )
    radii = np.array([50, 70])
    if layout == "hotspots":
        n = round(0.6 * count)
        angle = rng.uniform(0, 2 * np.pi, n)
        radius = np.sqrt(rng.random(n))
        offset = np.column_stack((np.cos(angle), np.sin(angle))) * radius[:, None]
        starts[:n] = centers[np.arange(n) % 2] + offset * radii
    scene = Scene(
        spectra.hz(starts),
        displacement,
        bend,
        amplitude,
        gain_drop,
        np.arange(count),
        noise_seed,
        "sine" if split == "shifted" else "quadratic",
    )
    return scene, starts, centers, radii


def in_hotspots(starts, centers, radii):
    radius_squared = np.square((starts[:, None] - centers) / radii).sum(axis=-1)
    return radius_squared.min(axis=1) <= 1


def draw_scene(spectra, seed, split, index, count, layout):
    scene, starts, centers, radii = draw_scene_parameters(
        spectra, seed, split, index, count, layout
    )
    in_region = in_hotspots(starts, centers, radii)
    positions = scene.positions(np.linspace(0, 1, 17)) / spectra.linewidth
    distance = np.minimum.reduce([cdist(p, p) for p in positions.transpose(1, 0, 2)])
    np.fill_diagonal(distance, np.inf)
    return scene, in_region, distance.min(axis=1)


def load_models(checkpoint):
    config = checkpoint["settings"]
    if (config["resolution"], config["queries"]) != (IMAGE_SIZE, 100):
        raise ValueError("Use a 256 × 256 checkpoint with 100 queries")
    for method, size, queries in (
        ("full_100", CROP_SIZE, 100),
        ("full_256", CROP_SIZE, 256),
        ("tiled_100", IMAGE_SIZE, 100),
    ):
        model, _, _ = build(
            config["head"],
            "cpu",
            size,
            queries,
            keypoint_loss_weight=config.get("keypoint_loss_weight", 1.0),
        )
        load_resized_weights(model, checkpoint["model"])
        yield method, model.eval()


@torch.inference_mode()
def infer(model, head, images, device="cpu"):
    size = images.shape[-1]
    x = prepare_images(torch.from_numpy(images[None]), size, device)
    prediction = model(x)
    return prediction_arrays(prediction, head, size)


def prediction_arrays(prediction, head, size):
    paths, scores = trajectory_arrays(prediction, head, size)
    proposals = prediction["enc_outputs"]["pred_boxes"][0, :, :2].float().cpu().numpy()
    return paths, scores, proposals * size


def infer_tiles(model, head, images):
    # Every second f1 bin has the original frequency spacing. Assign each x
    # coordinate to one tile's central region, using overlap for context.
    pieces = []
    for left, start, stop in ((0, 0, 192), (128, 192, 320), (256, 320, 512)):
        tile = images[:, ::2, left : left + IMAGE_SIZE]
        paths, scores, proposals = infer(model, head, tile)
        paths = paths * [1, 2] + [left, 0]
        proposals = proposals * [1, 2] + [left, 0]
        x = paths[:, 0, 0]
        keep = (start <= x) & (x < stop)
        proposed = (start <= proposals[:, 0]) & (proposals[:, 0] < stop)
        pieces.append((paths[keep], scores[keep], proposals[proposed]))
    return tuple(np.concatenate(parts) for parts in zip(*pieces))


def evaluate(records, threshold, tolerance, *, first_position=False):
    metrics = localization_metrics(
        records, threshold, tolerance, first_position=first_position
    )
    counts = defaultdict(lambda: np.zeros(2, dtype=int))
    times = slice(1) if first_position else slice(None)
    for record in records:
        kept = record.paths[record.scores >= threshold, times]
        _, matched = assign(*pairwise_cost(kept, record.truth[:, times], tolerance))
        hits = np.isin(np.arange(len(record.truth)), matched)
        region, nearest = record.metadata["region"], record.metadata["nearest_linewidths"]
        strata = {
            "inside_hotspots": region,
            "outside_hotspots": ~region,
            "under_one_linewidth": nearest < 1,
            "one_to_two_linewidths": (nearest >= 1) & (nearest < 2),
            "two_or_more_linewidths": nearest >= 2,
        }
        if "box_cell_occupancy" in record.metadata:
            occupancy = record.metadata["box_cell_occupancy"]
            strata.update(
                one_peak_in_cell=occupancy == 1,
                two_peaks_in_cell=occupancy == 2,
                three_or_more_peaks_in_cell=occupancy >= 3,
            )
        for key, mask in strata.items():
            counts[key] += [mask.sum(), (mask & hits).sum()]
    metrics["strata"] = {
        key: dict(targets=int(n), matched=int(hits), recall=float(hits / n) if n else None)
        for key, (n, hits) in counts.items()
    }
    return metrics


def proposal_coverage(records):
    proposal_hits = 0
    for record in records:
        _, matched = assign(*pairwise_cost(
            record.proposals[:, None], record.box_centers[:, None], RELAXED_XY,
        ))
        proposal_hits += len(matched)
    return proposal_hits / sum(len(record.truth) for record in records)


def summarize(records, threshold, *, latency_key="mean_cpu_seconds"):
    return {
        "proposal_coverage": proposal_coverage(records),
        "first_position_fixed": evaluate(records, 0.5, STRICT_XY, first_position=True),
        "whole_path_strict_fixed": evaluate(records, 0.5, STRICT_XY),
        "whole_path_fixed": evaluate(records, 0.5, RELAXED_XY),
        "whole_path_calibrated": evaluate(records, threshold, RELAXED_XY),
        "whole_path_unfiltered": evaluate(records, -np.inf, RELAXED_XY),
        latency_key: float(np.mean([r.metadata["seconds"] for r in records])),
    }


def plot_results(
    results, examples, output, *, fixed_key="whole_path_fixed", unfiltered_key="whole_path_unfiltered"
):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, layout="constrained")
    for col, layout in enumerate(LAYOUTS):
        for method, color in zip(results, COLORS):
            rows = results[method]["test"][layout]
            fixed = [rows[count][fixed_key] for count in COUNTS]
            raw = [rows[count][unfiltered_key] for count in COUNTS]
            axes[0, col].plot(
                COUNTS, [r["recall"] for r in fixed], "o-", color=color, label=method
            )
            axes[0, col].plot(COUNTS, [r["recall"] for r in raw], ":", color=color)
            axes[1, col].plot(
                COUNTS, [r["false_positives_per_spectrum"] for r in fixed], "o-", color=color
            )
        axes[0, col].set(title=layout.capitalize(), ylim=(0, 1.04))
        axes[0, col].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1, col].set(xlabel="Peaks in spectrum", xticks=COUNTS)
    axes[0, 0].set_ylabel("Full-path recall")
    axes[1, 0].set_ylabel("False positives per spectrum")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("512 × 512 held-out spectra · score ≥ 0.5 (solid), all queries (dotted)")
    fig.savefig(output / "recall.png", dpi=160)
    plt.close(fig)
    plot_examples(examples, output)


def plot_examples(examples, output, *, title="200 peaks"):
    from matplotlib import pyplot as plt

    methods = tuple(examples[LAYOUTS[0]][1])
    columns = 1 + len(methods)
    fig, axes = plt.subplots(
        2, columns, figsize=(3.25 * columns, 6.8),
        sharex=True, sharey=True, layout="constrained",
    )
    for row, layout in enumerate(LAYOUTS):
        image, records = examples[layout]
        truth = records[methods[0]].truth
        for col, method in enumerate(("Ground truth", *methods)):
            ax = axes[row, col]
            ax.contour(
                image,
                levels=image.max() * np.array([0.05, 0.12, 0.3, 0.6]),
                colors="0.68",
                linewidths=0.45,
            )
            if col == 0:
                ax.plot(truth[..., 0].T, truth[..., 1].T, color="#2c6e9b", lw=0.75)
                ax.scatter(*truth[:, 0].T, s=4, c="#2c6e9b")
            else:
                record = records[method]
                paths = record.paths[record.scores >= 0.5]
                hits, matched = assign(*pairwise_cost(paths, truth, RELAXED_XY))
                false_positives = np.setdiff1d(np.arange(len(paths)), hits)
                for indices, color in ((hits, "#23785c"), (false_positives, "#b04838")):
                    xy = paths[indices]
                    ax.plot(xy[..., 0].T, xy[..., 1].T, color=color, lw=0.85)
                    ax.scatter(*paths[indices, 0].T, s=4, c=color)
                missed = np.setdiff1d(np.arange(len(truth)), matched)
                ax.scatter(*truth[missed, 0].T, s=5, c="#2c6e9b", marker="x")
            ax.set(title=method, xlim=(0, CROP_SIZE), ylim=(CROP_SIZE, 0), aspect="equal")
        axes[row, 0].set_ylabel(layout.capitalize())
    fig.suptitle(f"{title} · green matched · red false positive · blue ground truth")
    fig.savefig(output / "examples.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing the 256 px best.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes-per-level", type=int, default=8)
    parser.add_argument("--seed", type=int, default=86129)
    args = parser.parse_args()
    if args.scenes_per_level < 1:
        parser.error("--scenes-per-level must be positive")
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    config = checkpoint["settings"]
    torch.set_num_threads(config["cpu_threads"])
    models = dict(load_models(checkpoint))
    spectra = Spectra(config.get("paired_late_view", "late"), crop_size=CROP_SIZE)
    args.output.mkdir(parents=True, exist_ok=False)
    records = defaultdict(list)
    examples = {}
    for split in ("calibration", "test"):
        for count in COUNTS:
            for index in range(args.scenes_per_level):
                for layout in LAYOUTS:
                    scene, region, nearest = draw_scene(
                        spectra, args.seed, split, index, count, layout
                    )
                    images, truth = spectra.render(scene, paired=config["paired"])
                    box_centers = (truth.min(axis=1) + truth.max(axis=1)) / 2
                    scene_records = {}
                    for method, model in models.items():
                        started = perf_counter()
                        predict = infer_tiles if method == "tiled_100" else infer
                        paths, scores, proposals = predict(model, config["head"], images)
                        record = Prediction(
                            truth,
                            paths,
                            scores,
                            scene.groups,
                            proposals,
                            box_centers,
                            {
                                "region": region,
                                "nearest_linewidths": nearest,
                                "seconds": perf_counter() - started,
                            },
                        )
                        records[method, split, layout, count].append(record)
                        scene_records[method] = record
                    if split == "test" and count == max(COUNTS) and index == 0:
                        examples[layout] = images[0], scene_records
            print(f"Finished {split} at {count} peaks", flush=True)

    results = {}
    for method in METHODS:
        calibration = [
            record
            for layout in LAYOUTS
            for count in COUNTS
            for record in records[method, "calibration", layout, count]
        ]
        threshold, fp = calibrate(calibration, tolerance=RELAXED_XY)
        results[method] = {
            "score_threshold": threshold,
            "calibration_false_positives_per_spectrum": fp,
            "test": {
                layout: {
                    count: summarize(records[method, "test", layout, count], threshold)
                    for count in COUNTS
                }
                for layout in LAYOUTS
            },
        }
    metadata = dict(
        checkpoint=str(args.run / "best.pt"),
        epoch=checkpoint["epoch"],
        head=config["head"],
        paired=config["paired"],
        scene_seed=args.seed,
        scenes_per_level=args.scenes_per_level,
        crop_size=CROP_SIZE,
        crop_origin_row_col=spectra.origin.tolist(),
        fid_noise_std=NOISE_STD,
        target_fractions=FRACTIONS,
        strict_tolerance_xy=STRICT_XY,
        relaxed_tolerance_xy=RELAXED_XY,
        fp_budget=FP_BUDGET,
    )
    report = {"settings": metadata, "methods": results}
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_results(results, examples, args.output)
    print(f"Reports in {args.output}")


if __name__ == "__main__":
    main()
