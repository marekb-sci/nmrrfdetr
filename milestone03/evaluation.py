"""Frozen validation, proposal diagnostics and equal-exposure held-out comparisons."""

from collections import defaultdict
from zlib import crc32

import numpy as np
import torch

from milestone02.density_benchmark import EVAL_SPLITS
from milestone02.evaluation import assign, calibrate, pairwise_cost
from milestone02.model import training_loss
from milestone02.realistic_density import (
    LAYOUTS,
    RELAXED_XY,
    STRICT_XY,
    evaluate,
    plot_results,
    summarize,
)
from milestone02.train_realistic_density import MAX_PEAKS, METRIC_KEYS, predict
from milestone03.metrics import (
    FP_BUDGET,
    SCORE,
    TOLERANCES,
    calibrated_report,
    path_metrics,
    start_errors,
    summarize_motion,
    validation_report,
)
from milestone03.training import target_for


def prediction(model, config, sample):
    if "random_content_seed" in config:
        # One reproducible permutation per spectrum, independent of visit order.
        model.content_assignment.eval_seed = (
            config["random_content_seed"] + 1 + crc32(np.ascontiguousarray(sample[0]))
        )
    output, record = predict(model, config, sample)
    if hasattr(model.transformer, "token_ids"):
        record.metadata["token"] = model.transformer.token_ids[0].cpu().numpy()
        record.metadata["slot"] = model.transformer.slot_ids[0].cpu().numpy()
    return output, record


def slot_report(records, num_slots=4):
    """Trace one-to-one loose matches back to the slots on each source token."""
    selected = np.zeros(num_slots, dtype=int)
    for r in records:
        selected += np.bincount(r.metadata["slot"], minlength=num_slots)
    result = {"selected_per_slot": selected.tolist()}
    for stage in ("proposals", "all_paths", "scored_paths"):
        hits = np.zeros(num_slots, dtype=int)
        histogram = np.zeros(num_slots + 1, dtype=int)
        duplicates = sibling_duplicates = 0
        for r in records:
            tokens, slots = r.metadata["token"], r.metadata["slot"]
            sources = np.unique(tokens)
            if stage == "proposals":
                pred, truth = r.proposals[:, None], r.box_centers[:, None]
            else:
                pred, truth = r.paths, r.truth
            if stage == "scored_paths":
                keep = r.scores >= SCORE
                pred, tokens, slots = pred[keep], tokens[keep], slots[keep]
            cost, valid = pairwise_cost(pred, truth, RELAXED_XY)
            queries, targets = assign(cost, valid)
            hits += np.bincount(slots[queries], minlength=num_slots)
            # One matched query per distinct target. Include selected source tokens
            # whose candidates were all filtered out or missed.
            counts = np.bincount(tokens[queries], minlength=sources.max() + 1)
            histogram += np.bincount(counts[sources], minlength=num_slots + 1)
            # An unmatched candidate with a valid edge lost to another prediction.
            valid[queries] = False
            duplicates += int(valid.any(axis=1).sum())
            same_token = tokens[:, None] == tokens[queries]
            sibling_duplicates += int(
                (valid[:, targets] & same_token).any(axis=1).sum()
            )
        result[stage] = {
            "matched_per_slot": hits.tolist(),
            f"tokens_by_distinct_matches_0_to_{num_slots}": histogram.tolist(),
            "duplicates": duplicates,
            "duplicates_from_same_token": sibling_duplicates,
        }
    return result


def fixed_score_report(hotspots, uniform, config):
    report = validation_report(hotspots, uniform)
    if "random_content_seed" in config or config.get("shared_localization"):
        report["all_query_recall_strict"] = path_metrics(hotspots, -np.inf, STRICT_XY)[
            "inside_recall"
        ]
    return report


@torch.inference_mode()
def validate(model, criterion, config, samples):
    model.eval()
    criterion.eval()
    records, losses = defaultdict(list), []
    for scene, sample in samples:
        output, record = prediction(model, config, sample)
        records[scene["layout"]].append(record)
        target = target_for(record.truth, config["device"])
        loss, _ = training_loss(output, [target], criterion, "A")
        losses.append(loss.item())
    if not np.isfinite(losses).all():
        raise FloatingPointError("Nonfinite validation loss")
    report = fixed_score_report(records["hotspots"], records["uniform"], config)
    report["loss"] = float(np.mean(losses))
    if config["slots_per_token"] == 4:
        report["slots"] = slot_report(records["hotspots"])
    return report


def pooled_report(splits):
    """Milestone 02 comparison, calibrated over all counts and both layouts."""
    calibration = [r for rows in splits["calibration"].values() for r in rows]
    loose, loose_fp = calibrate(calibration, tolerance=RELAXED_XY)
    strict, strict_fp = calibrate(calibration, tolerance=STRICT_XY)
    first, first_fp = calibrate(calibration, tolerance=STRICT_XY, first_position=True)
    pooled = {
        "calibration": {
            "loose": {"cutoff": loose, "fp_per_spectrum": loose_fp},
            "strict": {"cutoff": strict, "fp_per_spectrum": strict_fp},
            "first_position": {"cutoff": first, "fp_per_spectrum": first_fp},
        }
    }
    for split in ("test", "shifted"):
        pooled[split] = {layout: {} for layout in LAYOUTS}
        for (layout, count), records in splits[split].items():
            summary = summarize(
                records, loose, latency_key="prediction_seconds_per_spectrum"
            )
            row = {METRIC_KEYS.get(k, k): v for k, v in summary.items()}
            row["whole_path_1.5px_calibrated"] = evaluate(records, strict, STRICT_XY)
            row["first_position_1.5px_calibrated"] = evaluate(
                records, first, STRICT_XY, first_position=True
            )
            pooled[split][layout][count] = row
    return pooled


@torch.inference_mode()
def final_report(model, config, benchmark, output):
    """Evaluate the last model once, sharing predictions across both calibrations."""
    model.eval()
    splits, examples = {}, {}
    for split in EVAL_SPLITS:
        levels = defaultdict(list)
        for scene, sample in benchmark.samples(split, paired=False):
            layout, count = scene["layout"], scene["count"]
            _, record = prediction(model, config, sample)
            levels[layout, count].append(record)
            if split == "test" and count == MAX_PEAKS and scene["index"] == 0:
                examples[layout] = sample[0][0], {config["variant"]: record}
        splits[split] = levels
        print(f"Finished {split} predictions", flush=True)

    dense = {split: rows["hotspots", MAX_PEAKS] for split, rows in splits.items()}
    result = {
        "epoch": config["epochs"],
        "metric_id": config["metric_id"],
        "eval_data_sha256": benchmark.digest,
        "fixed_score": SCORE,
        "tolerance_native_xy": TOLERANCES,
        "calibration_fp_budget": FP_BUDGET,
        "smoke": config["smoke"],
        "hotspots_200": calibrated_report(**dense),
        "pooled": pooled_report(splits),
        "fixed_score_200": {},
    }
    for split in ("test", "shifted"):
        records = dense[split]
        report = fixed_score_report(
            records, splits[split]["uniform", MAX_PEAKS], config
        )
        errors, moving, inside = start_errors(records)
        occupancy = np.concatenate([r.metadata["box_cell_occupancy"] for r in records])
        report["motion_alone"] = summarize_motion(
            errors, moving, inside & (occupancy == 1)
        )
        report["motion_sharing"] = summarize_motion(
            errors, moving, inside & (occupancy > 1)
        )
        if config["slots_per_token"] == 4:
            report["slots"] = slot_report(records)
        result["fixed_score_200"][split] = report
        np.savez_compressed(
            output / f"{split}_motion.npz", errors=errors, moving=moving, inside=inside
        )
    plot_results(
        {config["variant"]: result["pooled"]},
        examples,
        output,
        fixed_key=METRIC_KEYS["whole_path_fixed"],
        unfiltered_key=METRIC_KEYS["whole_path_unfiltered"],
    )
    return result
