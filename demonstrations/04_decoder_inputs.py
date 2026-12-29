"""Swap ranked boxes and native decoder feature maps between the matched M04H/J runs."""

import argparse
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np
import torch

from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.realistic_density import CROP_SIZE
from milestone02.train import prepare_images
from milestone03.train import write_json
from milestone04.grid_probe import freeze_image, predict
from milestone04.grid_results import matches, paired
from milestone04.model import load_detector

MODELS = ("M04H", "M04J")
FACTORS = ("decoder", "boxes", "feature_map")


@torch.inference_mode()
def count_hits(models, sample):
    """Keep content queries and readout with the decoder. Match all Q before filtering."""
    images, truth, _, inside, _ = sample
    image = prepare_images(torch.from_numpy(images[None]), CROP_SIZE, "cpu")
    inputs = {name: {} for name in models}
    native, counts = {}, {}
    with ExitStack() as stack:
        for name, model in models.items():
            stack.enter_context(freeze_image(model, image))
            native[name] = predict(model, image, capture=inputs[name])

        for decoder, boxes, features in product(models, repeat=3):
            output = predict(
                models[decoder],
                image,
                boxes=inputs[boxes]["boxes"],
                feature_map=inputs[features]["feature_map"],
                zero_points=True,
            )
            # Self-transfer must reproduce both outputs, even with zero auxiliary paths.
            if decoder == boxes == features:
                for key in ("paths", "scores"):
                    np.testing.assert_array_equal(output[key], native[decoder][key])
            hit, _ = matches(output["paths"], truth)
            counts[decoder, boxes, features] = int((hit & inside).sum())
    return counts, int(inside.sum())


def summarize(rows):
    """Compare J with H on one input at a time, keeping both other sources fixed."""
    n = len(rows)
    draws = np.random.default_rng(20704).integers(n, size=(10000, n))
    totals = [total for _, total in rows]
    counts, results, changes = {}, [], []
    for sources in product(MODELS, repeat=3):
        hits = [row[sources] for row, _ in rows]
        counts[sources] = np.column_stack((hits, totals))
        results.append(
            dict(zip(FACTORS, sources), hits=hits, recall=sum(hits) / sum(totals))
        )
    for sources, coarse_counts in counts.items():
        for i, factor in enumerate(FACTORS):
            if sources[i] == "M04H":
                fine = sources[:i] + ("M04J",) + sources[i + 1 :]
                fixed = dict(zip(FACTORS, sources))
                del fixed[factor]
                changes.append(
                    dict(
                        swap=factor,
                        **fixed,
                        **paired(counts[fine], coarse_counts, draws),
                    )
                )
    return {"targets": totals, "conditions": results, "J_minus_H": changes}


def run(directories, output):
    models, configs, checkpoints = {}, {}, {}
    for name, folder, stride in zip(MODELS, directories, (8, 4), strict=True):
        path = folder / "last.pt"
        model, config = load_detector(path)
        if (
            config["variant"] != name
            or config["smoke"]
            or config["checkpoint_epoch"] != 100
            or config["patch_size_px"] != 8
            or config["stride_px"] != stride
            or config["queries"] != 256
            or config["slots_per_token"] != 4
        ):
            raise ValueError(f"Expected a completed {name} checkpoint at {path}")
        models[name], configs[name], checkpoints[name] = model, config, sha256(path)

    for key in (
        "init_sha256",
        "train_data_id",
        "scene_seed",
        "first_train_index",
        "samples_per_epoch",
        "close_sites",
        "eval_data_sha256",
    ):
        if configs["M04H"][key] != configs["M04J"][key]:
            raise ValueError(f"Expected matched H/J settings for {key}")

    benchmark = FrozenDensityBenchmark(configs["M04H"])
    benchmark.scenes = [
        s for s in benchmark.scenes if s["layout"] == "hotspots" and s["count"] == 200
    ]
    report = {"checkpoint_sha256": checkpoints, "data": benchmark.digest}
    for split in ("test", "shifted"):
        rows = []
        for scene, sample in benchmark.samples(split, paired=False):
            rows.append(count_hits(models, sample))
            print(split, scene["index"], rows[-1][1], "hotspot targets", flush=True)
        report[split] = summarize(rows)
        for row in report[split]["conditions"]:
            print(*(row[key] for key in FACTORS), f"{row['recall']:.2%}", flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    write_json(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=2, help="M04H and M04J directories")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.runs, args.output)
