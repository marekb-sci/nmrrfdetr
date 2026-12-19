"""Train Head A on native 512 × 512 spectra with up to 200 peaks."""

import argparse
import json
from collections import defaultdict
from functools import partial
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

from milestone02.data import PATCH_SIZE, Spectra, rng_for
from milestone02.density_benchmark import EVAL_SPLITS, FrozenDensityBenchmark, freeze
from milestone02.diagnostics import FIXED_SCORE
from milestone02.evaluation import FP_BUDGET, Prediction, calibrate
from milestone02.model import (
    boxes_xyxy,
    build,
    load_resized_weights,
    training_loss,
    training_target,
)
from milestone02.realistic_density import (
    COUNTS,
    CROP_SIZE,
    LAYOUTS,
    RELAXED_XY,
    STRICT_XY,
    draw_scene,
    evaluate,
    plot_examples,
    plot_results,
    prediction_arrays,
    proposal_coverage,
    summarize,
)
from milestone02.run_logging import WandbLog, epoch_scalars, logging_settings
from milestone02.train import (
    choose_gpu_batch_size,
    loss_scalars,
    mean_scalars,
    prepare_images,
    train_epochs,
    write_provenance,
)
from trajectory_acquisition import FRACTIONS

MARGIN_XY = np.array([2.0, 4.0], dtype=np.float32)
MAX_PEAKS = max(COUNTS)
METRIC_KEYS = {
    "first_position_fixed": "first_position_1.5px_fixed",
    "whole_path_strict_fixed": "whole_path_1.5px_fixed",
    "whole_path_fixed": "whole_path_3px_fixed",
    "whole_path_calibrated": "whole_path_3px_calibrated",
    "whole_path_unfiltered": "whole_path_3px_unfiltered",
}


def render(spectra, config, split, index, count, layout):
    scene, region, nearest = draw_scene(spectra, config["scene_seed"], split, index, count, layout)
    images, truth = spectra.render(scene, paired=config["paired"])
    return images, truth, scene.groups, region, nearest


class TrainingScenes512(Dataset):
    def __init__(self, config, epoch, *, probe=False):
        self.config = config
        self.epoch = epoch
        self.probe = probe
        self.spectra = Spectra(crop_size=CROP_SIZE)

    def __len__(self):
        return self.config["samples_per_epoch"]

    def __getitem__(self, index):
        index += self.epoch * len(self)
        # Use a separate random stream for the layout and count selection.
        rng = rng_for(self.config["scene_seed"], "train", index).spawn(1)[0]
        count = MAX_PEAKS if self.probe else int(rng.choice(self.config["train_peak_counts"]))
        layout = "hotspots" if self.probe else str(rng.choice(LAYOUTS))
        split = "fixtures" if self.probe else "train"
        images, truth, *_ = render(self.spectra, self.config, split, index, count, layout)
        return images, truth


def predict(model, config, sample):
    images, truth, groups, region, nearest = sample
    x = prepare_images(torch.from_numpy(images[None]), CROP_SIZE, config["device"])
    started = perf_counter()
    output = model(x)
    paths, scores, proposals = prediction_arrays(output, "A", CROP_SIZE)
    boxes = boxes_xyxy(truth, image_size=CROP_SIZE, margin=MARGIN_XY)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    cells = np.floor(centers / PATCH_SIZE).astype(int)
    _, cell_index, cell_count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    record = Prediction(
        truth, paths, scores, groups, proposals, centers,
        {
            "region": region,
            "nearest_linewidths": nearest,
            "box_cell_occupancy": cell_count[cell_index],
            "seconds": perf_counter() - started,
        },
    )
    return output, record


def match_scalars(metrics, prefix):
    fields = ("recall", "precision", "false_positives_per_spectrum")
    result = {f"{prefix}/{key}": metrics[key] for key in fields}
    result[f"{prefix}/f1"] = 2 * metrics["matched"] / (metrics["predictions"] + metrics["targets"])
    for key in (
        "inside_hotspots", "outside_hotspots", "under_one_linewidth", "three_or_more_peaks_in_cell",
    ):
        result[f"{prefix}/{key}/recall"] = metrics["strata"][key]["recall"]
    if metrics["rmse_xy_px_by_time"] is not None:
        # Report in 256-crop-equivalent pixels. f1 has twice as many bins here.
        rmse = np.linalg.norm(np.asarray(metrics["rmse_xy_px_by_time"]) * (1, 0.5), axis=1)
        result.update({f"{prefix}/rmse_px_t{t:g}": float(v) for t, v in zip(FRACTIONS, rmse)})
    return result


@torch.no_grad()
def validate(model, criterion, config, samples, examples):
    model.eval()
    criterion.eval()
    losses, metrics = [], {}
    for layout, spectra in samples.items():
        records = []
        for sample in spectra:
            output, record = predict(model, config, sample)
            target = training_target(
                record.truth, config["device"], image_size=CROP_SIZE, margin=MARGIN_XY
            )
            loss, terms = training_loss(output, [target], criterion, "A")
            losses.append(loss_scalars(loss, terms))
            records.append(record)
        whole = evaluate(records, FIXED_SCORE, RELAXED_XY)
        first = evaluate(records, FIXED_SCORE, STRICT_XY, first_position=True)
        prefix = f"validation_{layout}/{MAX_PEAKS}"
        metrics.update(match_scalars(whole, prefix))
        metrics.update(match_scalars(first, f"{prefix}/first_position"))
        metrics[f"{prefix}/proposal_coverage"] = proposal_coverage(records)
        unfiltered = evaluate(records, -np.inf, RELAXED_XY)
        metrics[f"{prefix}/unfiltered/recall"] = unfiltered["recall"]
        metrics[f"{prefix}/unfiltered/inside_hotspots/recall"] = (
            unfiltered["strata"]["inside_hotspots"]["recall"]
        )
        examples[layout] = spectra[0][0][0], {"Predictions": records[0]}
    metrics.update({f"validation_{key}": value for key, value in mean_scalars(losses).items()})
    return metrics


def rank_checkpoint(metrics):
    return (
        -metrics[f"validation_hotspots/{MAX_PEAKS}/f1"],
        -metrics[f"validation_uniform/{MAX_PEAKS}/f1"],
        metrics["validation_loss"],
    )


def monitor(output, examples, epoch, _deadline):
    path = output / "monitor"
    path.mkdir(exist_ok=True)
    plot_examples(examples, path, title=f"200 peaks · validation at epoch {epoch}")
    return {}, {"monitor/validation_overlays": path / "examples.png"}


@torch.no_grad()
def report(model, config, benchmark, output, best_epoch, tracker, epoch):
    model.eval()
    splits = {}
    examples = {}
    for split in EVAL_SPLITS:
        levels = defaultdict(list)
        for scene, sample in benchmark.samples(split, paired=config["paired"]):
            layout, count = scene["layout"], scene["count"]
            _, record = predict(model, config, sample)
            levels[layout, count].append(record)
            if split == "test" and count == MAX_PEAKS and scene["index"] == 0:
                examples[layout] = sample[0][0], {"Predictions": record}
        splits[split] = levels
        print(f"Finished 512 px evaluation for {split}", flush=True)

    calibration = [record for rows in splits.pop("calibration").values() for record in rows]
    relaxed, relaxed_fp = calibrate(calibration, tolerance=RELAXED_XY)
    strict, strict_fp = calibrate(calibration, tolerance=STRICT_XY)
    first, first_fp = calibrate(calibration, tolerance=STRICT_XY, first_position=True)
    result = {
        "best_epoch": best_epoch,
        **{
            key: config[key]
            for key in ("train_data_id", "eval_data_id", "eval_data_sha256", "metric_id", "experiment_group")
        },
        "scene_seed": config["scene_seed"],
        "scenes_per_level": config["scenes_per_level"],
        "target_fp_per_calibration_spectrum": FP_BUDGET,
        "fixed_score_threshold": FIXED_SCORE,
        "reference_pixels_per_native_pixel_xy": [1, 0.5],
        "operating_points": {
            "whole_path_3px_fixed": dict(threshold=FIXED_SCORE, tolerance_xy=RELAXED_XY),
            "whole_path_1.5px_fixed": dict(threshold=FIXED_SCORE, tolerance_xy=STRICT_XY),
            "first_position_1.5px_fixed": dict(threshold=FIXED_SCORE, tolerance_xy=STRICT_XY),
            "whole_path_3px_calibrated": dict(
                threshold=relaxed, calibration_fp_per_spectrum=relaxed_fp, tolerance_xy=RELAXED_XY
            ),
            "whole_path_1.5px_calibrated": dict(
                threshold=strict, calibration_fp_per_spectrum=strict_fp, tolerance_xy=STRICT_XY
            ),
            "first_position_1.5px_calibrated": dict(
                threshold=first, calibration_fp_per_spectrum=first_fp, tolerance_xy=STRICT_XY
            ),
        },
    }
    scalars = {"final/checkpoint_epoch": best_epoch}
    for split, levels in splits.items():
        result[split] = {layout: {} for layout in LAYOUTS}
        for (layout, count), records in levels.items():
            summary = summarize(records, relaxed, latency_key="prediction_seconds_per_spectrum")
            row = {METRIC_KEYS.get(key, key): value for key, value in summary.items()}
            row["whole_path_1.5px_calibrated"] = evaluate(records, strict, STRICT_XY)
            row["first_position_1.5px_calibrated"] = evaluate(
                records, first, STRICT_XY, first_position=True
            )
            result[split][layout][count] = row
            prefix = f"final/{split}/{layout}/{count}"
            scalars[f"{prefix}/proposal_coverage"] = row["proposal_coverage"]
            scalars[f"{prefix}/whole_path_3px_unfiltered/recall"] = row["whole_path_3px_unfiltered"]["recall"]
            for name in (
                "first_position_1.5px_fixed", "first_position_1.5px_calibrated",
                "whole_path_1.5px_fixed", "whole_path_1.5px_calibrated",
                "whole_path_3px_fixed", "whole_path_3px_calibrated",
            ):
                scalars.update(match_scalars(row[name], f"{prefix}/{name}"))
    evaluation = output / "evaluation.json"
    evaluation.write_text(json.dumps(result, indent=2) + "\n")
    plot_results(
        {"A-paired" if config["paired"] else "A-single": result}, examples, output,
        fixed_key="whole_path_3px_fixed", unfiltered_key="whole_path_3px_unfiltered",
    )
    tracker.log(
        epoch, scalars,
        {"final/recall": output / "recall.png", "final/overlays": output / "examples.png"},
        report_files=(evaluation,),
    )
    print(f"Native density reports in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--eval-only", action="store_true", help="Rescore a checkpoint on the frozen benchmark")
    parser.add_argument(
        "--batch-size-from", type=Path, help="Use and verify a previously probed batch size"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run a small CPU test at full crop size and density"
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    keys = ("train_data_id", "eval_data_id", "metric_id", "experiment_group")
    if any(not isinstance(config.get(key), str) or not config[key] for key in keys):
        parser.error("The config needs training data, evaluation data, metric and experiment IDs")
    config.update(
        head="A", paired=args.paired, smoke=args.smoke,
        job_type="evaluation" if args.eval_only else "training",
        crop_size=CROP_SIZE, box_margin_xy_px=MARGIN_XY.tolist(),
        gpu_probe_peak_count=MAX_PEAKS,
    )
    if args.device is not None:
        config["device"] = args.device
        if args.device == "cpu":
            config["precision"] = "fp32"
    if args.smoke:
        config.update(
            device="cpu", precision="fp32", epochs=1, samples_per_epoch=1, batch_size=1,
            workers=0, validation_scenes_per_layout=1, scenes_per_level=1,
            train_peak_counts=[MAX_PEAKS],
        )
    if config["resolution"] != CROP_SIZE or not MAX_PEAKS <= config["queries"] <= 1024:
        parser.error("The benchmark uses 512 px and 200–1,024 queries")
    counts = set(config["train_peak_counts"])
    if counts - set(COUNTS) or MAX_PEAKS not in counts:
        parser.error("Train on benchmark counts including 200 peaks")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --smoke for the CPU check")
    config["logging"] = logging_settings(config)
    matplotlib.use("Agg")
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["model_seed"])
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    if args.smoke:
        for key in ("train_data_id", "eval_data_id", "experiment_group"):
            config[key] += "-smoke"
        config.pop("eval_data_sha256", None)
        config["eval_data_directory"] = str(output / "benchmark")
        config["eval_data_manifest"] = str(output / "benchmark" / "manifest.json")
    freeze(config, create=args.smoke)
    benchmark = FrozenDensityBenchmark(config)
    config["eval_data_sha256"] = benchmark.digest
    model, criterion, model_config = build(
        "A", config["device"], CROP_SIZE, config["queries"],
        keypoint_loss_weight=config["keypoint_loss_weight"],
    )
    checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    config.update(init_checkpoint=str(args.init_checkpoint), init_epoch=checkpoint["epoch"])
    if args.eval_only:
        source = checkpoint["settings"]
        if source["head"] != "A":
            parser.error("The native density comparison rescores Head A checkpoints")
        config["train_data_id"] = source.get("train_data_id", "legacy-unversioned")
        config["source_resolution"] = source["resolution"]
        config["source_queries"] = source["queries"]
    load_resized_weights(model, checkpoint["model"])
    del checkpoint
    if config["device"] == "cuda" and not args.eval_only:
        cap = min(config["batch_size"], config["samples_per_epoch"])
        candidates = sorted({1, cap, *range(2, cap, 2)})
        if args.batch_size_from:
            target = json.loads(args.batch_size_from.read_text())["batch_size"]
            if not 1 <= target <= cap:
                parser.error("The shared batch size must fit the configured cap")
            candidates = [target]
        probe = choose_gpu_batch_size(
            model, criterion, config,
            dataset=TrainingScenes512(config, epoch=0, probe=True), candidates=candidates,
        )
        config["batch_size_cap"] = config["batch_size"]
        config["batch_size"] = probe["batch_size"]
        (output / "batch_probe.json").write_text(json.dumps(probe, indent=2) + "\n")
        print(f"Selected GPU batch size {config['batch_size']}", flush=True)

    provenance = write_provenance(config, model_config, output)
    name = f"density_512_{config['job_type']}_{output.name}"
    with WandbLog(output, provenance, name=name) as tracker:
        tracker.log_benchmark(benchmark)
        if args.eval_only:
            report(model, config, benchmark, output, config["init_epoch"], tracker, config["init_epoch"])
            return
        samples = defaultdict(list)
        for scene, sample in benchmark.samples("validation", paired=config["paired"]):
            samples[scene["layout"]].append(sample)
        examples = {}
        validation = partial(validate, model, criterion, config, samples, examples)
        initial = validation()
        (output / "initial_validation.json").write_text(json.dumps(initial, indent=2) + "\n")
        tracker.log(0, epoch_scalars(initial))
        history, best_epoch = train_epochs(
            model, criterion, config, output, tracker,
            dataset_for_epoch=partial(TrainingScenes512, config), validate_epoch=validation,
            rank_checkpoint=rank_checkpoint, monitor=partial(monitor, output, examples),
            started=perf_counter(),
        )
        report(model, config, benchmark, output, best_epoch, tracker, history[-1]["epoch"])


if __name__ == "__main__":
    main()
