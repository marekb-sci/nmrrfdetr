"""One-to-one trajectory recovery and score calibration."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from trajectory_acquisition import FRACTIONS

TOLERANCE_XY = (1.5, 1.5)
FP_BUDGET = 0.5


@dataclass
class Prediction:
    truth: np.ndarray
    paths: np.ndarray
    scores: np.ndarray
    groups: np.ndarray
    proposals: np.ndarray  # Selected encoder proposal centers in pixels.
    box_centers: np.ndarray  # Corresponding target surrogate box centers.
    metadata: dict


def pairwise_cost(predicted, truth, tolerance):
    """Gate every time on both axes, then rank edges by scaled RMS error."""
    delta = (predicted[:, None] - truth[None, :]) / np.asarray(tolerance)
    return np.sqrt(np.square(delta).mean(axis=(-2, -1))), (np.abs(delta) <= 1).all(
        axis=(-2, -1)
    )


def assign(cost, valid):
    """Maximize the number of admissible edges, then minimize their total error."""
    if not valid.any():
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    penalty = min(cost.shape) + 1  # Admissible costs are at most one.
    rows, cols = linear_sum_assignment(np.where(valid, cost, penalty))
    keep = valid[rows, cols]
    return rows[keep], cols[keep]


def cluster_hits(groups, matched):
    """Report one hit per multi-peak cluster with every member matched."""
    hits = []
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        if len(members) > 1:
            hits.append(bool(np.isin(members, matched).all()))
    return hits


def calibrate(
    records, budget=FP_BUDGET, tolerance=TOLERANCE_XY, *, first_position=False
):
    """Choose one threshold on the calibration split, handling tied scores together."""
    stop = 1 if first_position else None
    edges = [
        pairwise_cost(r.paths[:, :stop], r.truth[:, :stop], tolerance) for r in records
    ]
    thresholds = np.unique(
        np.concatenate([r.scores for r in records] + [np.array([2.0])])
    )[::-1]

    def false_positives(threshold):
        total = 0
        for record, (cost, valid) in zip(records, edges):
            keep = record.scores >= threshold
            _, matched = assign(cost[keep], valid[keep])
            total += int(keep.sum()) - len(matched)
        return total

    # Adding one candidate raises maximum matching cardinality by at most one,
    # so FP count is monotone as the threshold is lowered.
    lo, hi = 0, len(thresholds)
    while hi - lo > 1:
        middle = (lo + hi) // 2
        if false_positives(thresholds[middle]) <= budget * len(records):
            lo = middle
        else:
            hi = middle
    return float(thresholds[lo]), false_positives(thresholds[lo]) / len(records)


def localization_metrics(records, threshold, tolerance, *, first_position=False):
    """Report one-to-one recovery and follow the same matches through every time."""
    targets = predictions = hits = 0
    errors = []
    clusters = []
    stop = 1 if first_position else None
    for record in records:
        paths = record.paths[record.scores >= threshold]
        pred, truth = assign(
            *pairwise_cost(paths[:, :stop], record.truth[:, :stop], tolerance)
        )
        targets += len(record.truth)
        predictions += len(paths)
        hits += len(truth)
        errors.extend(paths[pred] - record.truth[truth])
        clusters.extend(cluster_hits(record.groups, truth))
    return {
        "spectra": len(records),
        "targets": targets,
        "predictions": predictions,
        "matched": hits,
        "precision": hits / predictions if predictions else None,
        "recall": hits / targets if targets else None,
        "false_positives_per_spectrum": (predictions - hits) / len(records),
        "clusters": len(clusters),
        "clusters_recovered": sum(clusters),
        "cluster_recovery": sum(clusters) / len(clusters) if clusters else None,
        "rmse_xy_px_by_time": np.sqrt(np.square(errors).mean(axis=0)).tolist()
        if hits
        else None,
    }


def summarize(records, threshold, tolerance=TOLERANCE_XY):
    n_truth = n_pred = n_matched = n_proposed = n_groups = n_recovered = 0
    pair_groups = pair_recovered = pair_proposed = 0
    errors, motion, stationary, diverging = [], [], [], []
    late = np.array(FRACTIONS) >= 0.75
    for record in records:
        keep = record.paths[record.scores >= threshold]
        pred, truth = assign(*pairwise_cost(keep, record.truth, tolerance))
        _, selected = assign(
            *pairwise_cost(
                record.proposals[:, None], record.box_centers[:, None], tolerance
            )
        )
        counts = np.unique(record.groups, return_counts=True)[1]
        recovered = np.array(
            [
                np.isin(np.flatnonzero(record.groups == group), truth).all()
                for group in np.unique(record.groups)
            ],
            dtype=bool,
        )
        covered = np.array(
            [
                np.isin(np.flatnonzero(record.groups == group), selected).all()
                for group in np.unique(record.groups)
            ],
            dtype=bool,
        )
        n_groups += len(counts)
        n_recovered += int(recovered.sum())
        pair_groups += int((counts > 1).sum())
        pair_recovered += int((recovered & (counts > 1)).sum())
        pair_proposed += int((covered & (counts > 1)).sum())
        n_truth += len(record.truth)
        n_matched += len(truth)
        n_pred += len(keep)
        n_proposed += len(selected)
        correct, estimate = record.truth[truth], keep[pred]
        delta = estimate - correct
        errors.extend(delta)
        motion.extend(delta - delta[:, :1])
        stays = (correct == correct[:, :1]).all(axis=(1, 2))
        stationary.extend((estimate - estimate[:, :1])[stays])
        if record.metadata["arm"] == "local":
            diverging.extend(delta[truth < 2][:, late])

    def rmse(values):
        return np.sqrt(np.square(values).mean(axis=0)).tolist() if len(values) else None

    return dict(
        spectra=len(records),
        targets=n_truth,
        matched=n_matched,
        false_positives_per_spectrum=(n_pred - n_matched) / len(records),
        peak_recall=n_matched / n_truth,
        group_recovery=n_recovered / n_groups,
        cluster_recovery=pair_recovered / pair_groups if pair_groups else None,
        proposal_coverage=n_proposed / n_truth,
        cluster_proposal_coverage=pair_proposed / pair_groups if pair_groups else None,
        rmse_xy_px_by_time=rmse(errors),
        anchor_relative_rmse_xy_px_by_time=rmse(motion),
        stationary_displacement_rmse_xy_px_by_time=rmse(stationary),
        diverging_pair_rmse_xy_px_late=rmse(diverging),
    )
