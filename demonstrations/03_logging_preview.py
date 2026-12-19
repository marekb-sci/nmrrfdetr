"""Preview the Milestone 03 metrics using the real A-single starting checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.model import build, training_loss, training_target
from milestone02.train_realistic_density import CROP_SIZE, MARGIN_XY, predict
from milestone03.metrics import calibrated_report, validation_report
from milestone03.run_logging import (
    RUN_NAMES,
    epoch_curves,
    final_summary,
    run_settings,
    start_run,
)


@torch.inference_mode()
def replay(checkpoint, output):
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = source["settings"] | {"device": "cpu", "slots_per_token": 1}
    if (config["head"], config["paired"], config["resolution"], config["queries"]) != (
        "A",
        False,
        CROP_SIZE,
        256,
    ):
        raise ValueError("The preview needs the 512 px, 256-query A-single checkpoint")
    benchmark = FrozenDensityBenchmark(config)
    model, criterion, _ = build(
        "A", "cpu", CROP_SIZE, 256, keypoint_loss_weight=config["keypoint_loss_weight"]
    )
    model.load_state_dict(source["model"])
    model.eval()
    criterion.eval()
    records = {}
    losses = []
    for split in ("validation", "calibration", "test", "shifted"):
        for scene, sample in benchmark.samples(split, paired=False):
            layout = scene["layout"]
            if scene["count"] != 200 or (
                split != "validation" and layout != "hotspots"
            ):
                continue
            prediction, record = predict(model, config, sample)
            records.setdefault((split, layout), []).append(record)
            if split == "validation":
                target = training_target(
                    record.truth, "cpu", image_size=CROP_SIZE, margin=MARGIN_XY
                )
                loss, _ = training_loss(prediction, [target], criterion, "A")
                losses.append(loss.item())
        print(f"Finished {split}", flush=True)

    validation = validation_report(
        records["validation", "hotspots"], records["validation", "uniform"]
    )
    held_out = calibrated_report(
        records["calibration", "hotspots"],
        records["test", "hotspots"],
        records["shifted", "hotspots"],
    )
    metadata = {
        "checkpoint_epoch": source["epoch"],
        "checkpoint_sha256": sha256(checkpoint),
        "eval_data_id": config["eval_data_id"],
        "eval_data_sha256": benchmark.digest,
        "queries": config["queries"],
        "slots_per_token": config["slots_per_token"],
    }
    results = {
        "preview": run_settings(metadata, preview=True),
        "planned_runs": list(RUN_NAMES.values()),
        "epoch_zero": epoch_curves(validation, float(np.mean(losses))),
        "summary": final_summary(held_out),
        "details": {"validation": validation, **held_out},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "preview.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/03_logging_preview")
    )
    parser.add_argument(
        "--offline-wandb", action="store_true", help="Also write a local W&B run"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = replay(args.checkpoint, args.output)
    for section in ("epoch_zero", "summary"):
        print(section)
        for key, value in results[section].items():
            print(f"  {key:42} {value:.5g}")
    if args.offline_wandb:
        with start_run(
            args.output, results["preview"]["config"], mode="offline", preview=True
        ) as run:
            run.log({"epoch": 0, **results["epoch_zero"]})
            run.summary.update(results["summary"])


if __name__ == "__main__":
    main()
