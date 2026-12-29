"""CPU replay of trained detectors on identical, fixed pair scenes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.realistic_density import CROP_SIZE, prediction_arrays
from milestone02.train import prepare_images
from milestone03.model import build_detector as build_m03
from milestone04.model import build_detector as build_m04
from milestone04.model import keep_first_slot
from milestone04.overlap_scenes import CASES, DATA_ID, ROOT, blocks, save_arrays


def load_model(directory, weights):
    filename = "best.pt" if weights == "best" else "last.pt"
    path = directory / filename
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = checkpoint["settings"] | {"device": "cpu"}
    history = json.loads((directory / "history.json").read_text())
    epoch = history[-1]["best_epoch"] if weights == "best" else 100
    if (
        config["smoke"]
        or config["paired"]
        or config["resolution"] != CROP_SIZE
        or config["queries"] != 256
        or config["variant"] != directory.name
        or history[-1]["epoch"] != 100
        or checkpoint["epoch"] != epoch
    ):
        raise ValueError(f"Expected a completed M03 or M04 512 px run at {path}")
    factory = build_m04 if directory.name.startswith("M04") else build_m03
    model, _, _ = factory(config)
    model.load_state_dict(checkpoint["model"])
    if weights == "first_slot":
        if directory.name not in ("M04B", "M04C", "M04I", "M04J"):
            raise ValueError("Use the first-slot control on M04B, M04C, M04I or M04J")
        keep_first_slot(model)
        config["slots_per_token"] = 1
    source = {
        "model": directory.name,
        "epoch": epoch,
        "checkpoint": str(path),
        "checkpoint_sha256": sha256(path),
        "stride": config.get("stride_px", 16),
        "slots": config["slots_per_token"],
    }
    return model.eval(), config, source


def predict(model, images):
    """Use one spectrum per forward, as in validation. Never pass labels to the detector."""
    rows = []
    for image in images:
        x = prepare_images(torch.from_numpy(image[None]), CROP_SIZE, "cpu")
        paths, scores, proposals = prediction_arrays(model(x), "A", CROP_SIZE)
        if hasattr(model.transformer, "token_ids"):
            token = model.transformer.token_ids[0].numpy()
            slot = model.transformer.slot_ids[0].numpy()
            if model.transformer.slots == 1:
                assert len(np.unique(token)) == 256 and not slot.any()
        else:
            # The original M03A head has one slot and does not expose token IDs.
            token = np.full(len(scores), -1)
            slot = np.zeros(len(scores), dtype=int)
        rows.append((paths, scores, proposals, token, slot))
    names = ("paths", "scores", "proposals", "token", "slot")
    return {key: np.stack(values) for key, values in zip(names, zip(*rows))}


def calibration_data(config):
    benchmark = FrozenDensityBenchmark(config)
    benchmark.scenes = [
        s for s in benchmark.scenes if s["layout"] == "hotspots" and s["count"] == 200
    ]
    samples = [s for _, s in benchmark.samples("calibration", paired=False)]
    return np.stack([s[0] for s in samples]), np.stack([s[1] for s in samples])


@torch.inference_mode()
def replay(directories, root, weights, count, cases):
    models = [load_model(d, weights) for d in directories]
    if len({c["eval_data_sha256"] for _, c, _ in models}) != 1:
        raise ValueError("Checkpoints use different calibration sets")
    config = models[0][1]
    out = root / weights
    for _, _, source in models:
        (out / source["model"]).mkdir(parents=True, exist_ok=True)
        print(f"Loaded {source['checkpoint']} at epoch {source['epoch']}", flush=True)

    for case, first in [("calibration", 0), *blocks(count)]:
        if case not in ("calibration", "fixtures") and case not in cases:
            continue
        name = f"{case}_{first:04d}.npz"
        images = None
        path = root / "inputs" / name
        digest = config["eval_data_sha256"] if case == "calibration" else sha256(path)
        for model, _, source in models:
            target = out / source["model"] / name
            if target.exists():
                with np.load(target) as saved:
                    if (
                        saved["checkpoint_sha256"] != source["checkpoint_sha256"]
                        or saved["input_sha256"] != digest
                        or saved["data_id"] != DATA_ID
                        or saved["slots"] != source["slots"]
                    ):
                        raise ValueError(
                            f"Stale replay at {target}. Choose a new output directory"
                        )
                continue
            if images is None:
                if case == "calibration":
                    images, truth = calibration_data(config)
                    index = np.arange(len(truth))
                    family = np.repeat("calibration", len(truth))
                else:
                    with np.load(path) as data:
                        if data["data_id"] != DATA_ID or data["case"] != case:
                            raise ValueError(f"Wrong pair dataset at {path}")
                        images, truth = data["images"], data["truth"]
                        index, family = data["index"], data["family"]
            start = perf_counter()
            results = predict(model, images)
            save_arrays(
                target,
                **source,
                **results,
                truth=truth,
                index=index,
                family=family,
                case=case,
                data_id=DATA_ID,
                input_sha256=digest,
            )
            elapsed = perf_counter() - start
            print(f"{target} · {len(images)} spectra in {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--scenes", type=int, default=256)
    parser.add_argument(
        "--weights", choices=["last", "best", "first_slot"], default="last"
    )
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    replay(args.runs, args.root, args.weights, args.scenes, args.cases)
