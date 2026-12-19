"""Milestone 03 measurements on the frozen 200-peak scenes."""

import numpy as np

from milestone02.evaluation import FP_BUDGET, assign, calibrate, pairwise_cost
from milestone02.realistic_density import RELAXED_XY, STRICT_XY
from trajectory_acquisition import FRACTIONS

METRIC_ID = "m03-hotspot-motion-v1"
SCORE = 0.5
TOLERANCES = {"strict": STRICT_XY, "loose": RELAXED_XY}


def fraction(hits, total):
    return int(hits) / int(total) if total else None


def path_metrics(records, cutoff, tolerance):
    """Assign the whole spectrum first. Count FP across the entire spectrum."""
    hits = total = inside_hits = inside_total = fp = 0
    required_hits = required_total = 0
    for r in records:
        paths = r.paths[r.scores >= cutoff]
        _, targets = assign(*pairwise_cost(paths, r.truth, tolerance))
        inside = r.metadata["region"]
        # A constant prediction can fit every time iff both coordinate ranges
        # fit in windows twice as wide as the respective tolerances.
        required = inside & (np.ptp(r.truth, axis=1) > 2 * np.asarray(tolerance)).any(
            axis=1
        )
        total += len(r.truth)
        hits += len(targets)
        fp += len(paths) - len(targets)
        inside_hits += inside[targets].sum()
        inside_total += inside.sum()
        required_hits += required[targets].sum()
        required_total += required.sum()
    return {
        "recall": fraction(hits, total),
        "inside_recall": fraction(inside_hits, inside_total),
        "motion_required_recall": fraction(required_hits, required_total),
        "motion_required_targets": int(required_total),
        "fp_per_spectrum": fp / len(records),
    }


def start_errors(records):
    """Keep target order for paired model comparisons. Missing starts stay NaN."""
    errors, moving, inside = [], [], []
    for r in records:
        paths = r.paths[r.scores >= SCORE]
        queries, targets = assign(
            *pairwise_cost(paths[:, :1], r.truth[:, :1], STRICT_XY)
        )
        inside.append(r.metadata["region"])
        moving.append((r.truth != r.truth[:, :1]).any(axis=(1, 2)))
        p, t = paths[queries], r.truth[targets]
        # The indirect axis has twice as many pixels as the reference grid.
        predicted = (p - p[:, :1]) * [1.0, 0.5]
        actual = (t - t[:, :1]) * [1.0, 0.5]
        aligned = np.full(r.truth.shape, np.nan)
        aligned[targets] = predicted - actual
        errors.append(aligned)
    return np.concatenate(errors), np.concatenate(moving), np.concatenate(inside)


def motion_metrics(records):
    """Use only the first time for assignment, retaining wrong endpoints."""
    return summarize_motion(*start_errors(records))


def summarize_motion(errors, moving, inside):
    matched = np.isfinite(errors[:, 0, 0]) & inside
    moving_targets = (inside & moving).sum()
    error = errors[matched & moving]
    # For stationary peaks the displacement error equals predicted travel.
    stationary_travel = np.linalg.norm(errors[matched & ~moving, -1], axis=1)
    result = {
        "moving_targets": int(moving_targets),
        "moving_matches": len(error),
        "moving_start_recall": fraction(len(error), moving_targets),
        "stationary_matches": len(stationary_travel),
        "stationary_travel_p90_px": (
            float(np.percentile(stationary_travel, 90))
            if len(stationary_travel)
            else None
        ),
        "displacement_rmse_by_time_px": None,
        "endpoint_rmse_px": None,
        "bend_rmse_px": None,
    }
    if len(error):
        rmse = np.sqrt(np.mean(np.sum(error**2, axis=-1), axis=0))
        bend = error[:, FRACTIONS.index(0.5)] - error[:, -1] / 2
        result.update(
            displacement_rmse_by_time_px=rmse.tolist(),
            endpoint_rmse_px=float(rmse[-1]),
            bend_rmse_px=float(np.sqrt(np.mean(np.sum(bend**2, axis=-1)))),
        )
    return result


def proposal_coverage(records):
    hits = total = 0
    for r in records:
        _, targets = assign(
            *pairwise_cost(r.proposals[:, None], r.box_centers[:, None], RELAXED_XY)
        )
        inside = r.metadata["region"]
        hits += inside[targets].sum()
        total += inside.sum()
    return fraction(hits, total)


def validation_report(hotspots, uniform):
    """The uniform control uses all targets, including peaks outside the ellipses."""
    return {
        "strict": path_metrics(hotspots, SCORE, STRICT_XY),
        "loose": path_metrics(hotspots, SCORE, RELAXED_XY),
        "uniform_strict_recall": path_metrics(uniform, SCORE, STRICT_XY)["recall"],
        "motion": motion_metrics(hotspots),
        "proposal_coverage": proposal_coverage(hotspots),
        "all_query_recall_loose": path_metrics(hotspots, -np.inf, RELAXED_XY)[
            "inside_recall"
        ],
    }


def calibrated_report(calibration, test, shifted):
    """Only pass 200-peak hotspot spectra. Each tolerance gets one locked cutoff."""
    report = {"calibration": {}, "test": {}, "shifted": {}}
    for name, tolerance in TOLERANCES.items():
        cutoff, fp = calibrate(calibration, FP_BUDGET, tolerance)
        report["calibration"][name] = {"cutoff": cutoff, "fp_per_spectrum": fp}
        report["test"][name] = path_metrics(test, cutoff, tolerance)
        report["shifted"][name] = path_metrics(shifted, cutoff, tolerance)
    return report
