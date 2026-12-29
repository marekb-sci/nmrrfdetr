"""One-to-one whole-path measurements for the grid and emission experiment."""

import numpy as np

from milestone02.evaluation import FP_BUDGET, assign, calibrate, pairwise_cost
from milestone02.realistic_density import draw_scene_parameters, in_hotspots
from milestone03.metrics import (
    SCORE,
    TOLERANCES,
    fraction,
    motion_metrics,
    proposal_coverage,
)

METRIC_ID = "m04-grid-motion-v1"


def label_predictions(record, scene, seed, spectra):
    """Recover the two original ellipses for scoring unmatched predictions."""
    _, starts, centers, radii = draw_scene_parameters(
        spectra, seed, scene["split"], scene["index"], scene["count"], scene["layout"]
    )
    if not np.array_equal(
        in_hotspots(starts, centers, radii), record.metadata["region"]
    ):
        raise ValueError(
            f"Hotspot geometry disagrees with frozen scene {scene['file']}"
        )
    record.metadata["predicted_region"] = in_hotspots(
        record.paths[:, 0], centers, radii
    )


def scores(hits, targets, fp):
    """Pool counts over spectra. Precision is undefined when nothing was predicted."""
    return {
        "matched": int(hits),
        "targets": int(targets),
        "predictions": int(hits + fp),
        "recall": fraction(hits, targets),
        "precision": fraction(hits, hits + fp),
        "f1": fraction(2 * hits, targets + hits + fp),
    }


def path_metrics(records, cutoff, tolerance, *, top_k=None):
    """Assign globally, then partition matched targets and false positives by region."""
    hits = total = fp = 0
    inside_hits = inside_total = inside_fp = 0
    required_hits = required_total = 0
    for record in records:
        keep = np.flatnonzero(record.scores >= cutoff)
        if top_k is not None:
            order = np.argsort(-record.scores[keep], kind="stable")
            keep = keep[order[:top_k]]
        queries, targets = assign(
            *pairwise_cost(record.paths[keep], record.truth, tolerance)
        )
        unmatched = np.ones(len(keep), dtype=bool)
        unmatched[queries] = False
        inside = record.metadata["region"]
        # A matched path belongs to its target, including near ellipse edges.
        # Only an unmatched path needs a region based on its own first point.
        inside_fp += record.metadata["predicted_region"][keep[unmatched]].sum()
        inside_hits += inside[targets].sum()
        inside_total += inside.sum()
        hits += len(targets)
        total += len(record.truth)
        fp += int(unmatched.sum())
        required = inside & (
            np.ptp(record.truth, axis=1) > 2 * np.asarray(tolerance)
        ).any(axis=1)
        required_hits += required[targets].sum()
        required_total += required.sum()

    report = scores(hits, total, fp)
    local = scores(inside_hits, inside_total, inside_fp)
    report.update({f"inside_{key}": value for key, value in local.items()})
    report["fp_per_spectrum"] = fraction(fp, len(records))
    report["motion_required_recall"] = fraction(required_hits, required_total)
    report["motion_required_targets"] = int(required_total)
    return report


def fixed_report(hotspots, uniform):
    """Use 0.5 for the PR and F1 curves. Rematch the ranking diagnostics separately."""
    report = {
        "motion": motion_metrics(hotspots),
        "proposal_coverage": proposal_coverage(hotspots),
        "top200": {},
        "all_queries": {},
        "uniform": {},
    }
    for gate, tolerance in TOLERANCES.items():
        report[gate] = path_metrics(hotspots, SCORE, tolerance)
        report["top200"][gate] = path_metrics(hotspots, -np.inf, tolerance, top_k=200)
        report["all_queries"][gate] = path_metrics(hotspots, -np.inf, tolerance)
        report[f"all_query_recall_{gate}"] = report["all_queries"][gate][
            "inside_recall"
        ]
        uniform_row = path_metrics(uniform, SCORE, tolerance)
        report["uniform"][gate] = {
            k: v
            for k, v in uniform_row.items()
            if not k.startswith(("inside_", "motion_"))
        }
    report["uniform_strict_recall"] = report["uniform"]["strict"]["recall"]
    return report


def calibrated_report(calibration, test, shifted):
    report = {"calibration": {}, "test": {}, "shifted": {}}
    for gate, tolerance in TOLERANCES.items():
        cutoff, fp = calibrate(calibration, FP_BUDGET, tolerance)
        report["calibration"][gate] = {"cutoff": cutoff, "fp_per_spectrum": fp}
        report["test"][gate] = path_metrics(test, cutoff, tolerance)
        report["shifted"][gate] = path_metrics(shifted, cutoff, tolerance)
    return report
