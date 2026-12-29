"""Evaluate the last or best M04 checkpoint on the original frozen benchmark."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from milestone02.data import Spectra
from milestone02.density_benchmark import EVAL_SPLITS, FrozenDensityBenchmark, freeze
from milestone02.model import training_loss
from milestone02.realistic_density import CROP_SIZE, plot_results
from milestone02.train_realistic_density import MAX_PEAKS, METRIC_KEYS
from milestone03.evaluation import pooled_report, prediction, slot_report
from milestone03.metrics import fraction, start_errors, summarize_motion
from milestone03.train import write_json
from milestone03.training import target_for
from milestone04.metrics import (
    FP_BUDGET,
    SCORE,
    TOLERANCES,
    calibrated_report,
    fixed_report,
    label_predictions,
)
from milestone04.model import load_detector
from milestone04.run_logging import final_summary


def get_benchmark(config):
    benchmark = FrozenDensityBenchmark(config)
    if config["smoke"]:
        benchmark.scenes = [s for s in benchmark.scenes if s["index"] == 0]
    return benchmark


def predict_scene(model, config, spectra, scene, sample):
    output, record = prediction(model, config, sample)
    label_predictions(record, scene, config["scene_seed"], spectra)
    return output, record


@torch.inference_mode()
def validate(model, criterion, config, samples):
    model.eval()
    criterion.eval()
    spectra = Spectra(crop_size=CROP_SIZE)
    records, losses = defaultdict(list), []
    for scene, sample in samples:
        output, record = predict_scene(model, config, spectra, scene, sample)
        records[scene["layout"]].append(record)
        target = target_for(record.truth, config["device"])
        loss, _ = training_loss(output, [target], criterion, "A")
        losses.append(loss.item())
    if not np.isfinite(losses).all():
        raise FloatingPointError("Nonfinite validation loss")
    report = fixed_report(records["hotspots"], records["uniform"])
    report["loss"] = float(np.mean(losses))
    report["slots"] = slot_report(records["hotspots"], config["slots_per_token"])
    return report


def add_pooled_f1(pooled):
    """Use the same matched counts as M02's whole-spectrum precision and recall."""
    for split in ("test", "shifted"):
        for levels in pooled[split].values():
            for metrics in levels.values():
                for row in metrics.values():
                    if isinstance(row, dict) and "matched" in row:
                        row["f1"] = fraction(
                            2 * row["matched"], row["predictions"] + row["targets"]
                        )


@torch.inference_mode()
def final_report(
    model, config, benchmark, output, epoch, best_epoch, *, checkpoint=None
):
    from milestone04.panels import finish_run

    model.eval()
    spectra = Spectra(crop_size=CROP_SIZE)
    splits, examples = {}, {}
    for split in EVAL_SPLITS:
        levels = defaultdict(list)
        for scene, sample in benchmark.samples(split, paired=False):
            layout, count = scene["layout"], scene["count"]
            _, record = predict_scene(model, config, spectra, scene, sample)
            levels[layout, count].append(record)
            if split == "test" and count == MAX_PEAKS and scene["index"] == 0:
                examples[layout] = sample[0][0], {config["variant"]: record}
        splits[split] = levels
        print(f"Finished {split} predictions", flush=True)

    dense = {split: rows["hotspots", MAX_PEAKS] for split, rows in splits.items()}
    result = {
        "epoch": epoch,
        "best_validation_epoch": best_epoch,
        "metric_id": config["metric_id"],
        "eval_data_sha256": benchmark.digest,
        "device": config["device"],
        "fixed_score": SCORE,
        "tolerance_native_xy": TOLERANCES,
        "calibration_fp_budget": FP_BUDGET,
        "smoke": config["smoke"],
        "hotspots_200": calibrated_report(**dense),
        "pooled": pooled_report(splits),
        "fixed_score_200": {},
    }
    add_pooled_f1(result["pooled"])
    for split in ("test", "shifted"):
        records = dense[split]
        report = fixed_report(records, splits[split]["uniform", MAX_PEAKS])
        report["slots"] = slot_report(records, config["slots_per_token"])
        errors, moving, inside = start_errors(records)
        occupancy = np.concatenate([r.metadata["box_cell_occupancy"] for r in records])
        report["motion_alone"] = summarize_motion(
            errors, moving, inside & (occupancy == 1)
        )
        report["motion_sharing"] = summarize_motion(
            errors, moving, inside & (occupancy > 1)
        )
        result["fixed_score_200"][split] = report
        np.savez_compressed(
            output / f"{split}_motion.npz", errors=errors, moving=moving, inside=inside
        )
        # Keep dense predictions for paired analysis without another inference pass.
        arrays = {
            key: np.stack([getattr(r, key) for r in records])
            for key in ("paths", "scores", "proposals", "truth", "box_centers")
        }
        for key in (
            "region",
            "predicted_region",
            "box_cell_occupancy",
            "slot",
            "token",
        ):
            arrays[key] = np.stack([r.metadata[key] for r in records])
        np.savez_compressed(output / f"{split}_200.npz", **arrays)

    result["summary"] = final_summary(result["hotspots_200"])
    write_json(output / "evaluation.json", result)
    plot_results(
        {config["variant"]: result["pooled"]},
        examples,
        output,
        fixed_key=METRIC_KEYS["whole_path_fixed"],
        unfiltered_key=METRIC_KEYS["whole_path_unfiltered"],
    )
    finish_run(model, config, output, checkpoint or output / "last.pt", epoch)
    return result


def evaluate(directory, *, best=False, device="cpu"):
    import json

    name = "best" if best else "last"
    model, config = load_detector(directory / f"{name}.pt", device)
    torch.set_num_threads(config["cpu_threads"])
    history = json.loads((directory / "history.json").read_text())
    best_epoch = history[-1]["best_epoch"]
    epoch = best_epoch if best else history[-1]["epoch"]
    output = directory / "best_evaluation" if best else directory
    output.mkdir(exist_ok=True)
    freeze(config)
    return final_report(
        model,
        config,
        get_benchmark(config),
        output,
        epoch,
        best_epoch,
        checkpoint=directory / f"{name}.pt",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--best", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    evaluate(args.directory, best=args.best, device=args.device)
