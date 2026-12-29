"""Evaluate the designated peaks after matching *all* targets in each spectrum."""

from types import SimpleNamespace

import numpy as np

from milestone02.evaluation import FP_BUDGET, assign, calibrate, pairwise_cost
from milestone02.model import boxes_xyxy
from milestone02.train_realistic_density import CROP_SIZE, MARGIN_XY
from milestone03.metrics import SCORE, TOLERANCES
from milestone04.overlap_scenes import SINGLES

METRIC_ID = "m04-pair-recovery-v1"
RULES = ("fixed", "all", "top200", "calibrated")


def thresholds(data):
    """Lock each gate using only the ordinary 200-peak hotspot calibration split."""
    if data["case"] != "calibration":
        raise ValueError("Calibration requires a separate set")
    records = [
        SimpleNamespace(paths=p, scores=s, truth=t)
        for p, s, t in zip(data["paths"], data["scores"], data["truth"])
    ]
    result = {}
    for name, tolerance in TOLERANCES.items():
        cutoff, fp = calibrate(records, FP_BUDGET, tolerance)
        result[name] = {"cutoff": cutoff, "fp_per_spectrum": fp}
    return result


def match(cost, valid, keep, size=2):
    """Return original query IDs for the designated targets, and total matches."""
    queries, targets = assign(cost[keep], valid[keep])
    designated = targets < size
    ids = np.full(size, -1, dtype=int)
    ids[targets[designated]] = keep[queries[designated]]
    return ids, len(targets)


def two_possible(valid):
    """Could two distinct paths cover the pair if we ignored every other target?"""
    pair = valid[:, :2]
    return bool(pair.any(axis=0).all() and pair.any(axis=1).sum() >= 2)


def center_cells(truth):
    bounds = boxes_xyxy(truth, image_size=CROP_SIZE, margin=MARGIN_XY)
    return (bounds[:, :2] + bounds[:, 2:]) / 2


def bend_fractions(paths, truth):
    """Signed fraction of the correct midpoint bend along each target's bend."""

    def bend(tracks):
        return (tracks[:, 3] - (tracks[:, 0] + tracks[:, -1]) / 2) * [1, 0.5]

    expected = bend(truth[:2])
    return (bend(paths) @ expected.T) / np.sum(expected**2, axis=1)


def split_fraction(paths, truth):
    """Absolute separation along the final split axis, relative to its true length."""
    end = (truth[1, -1] - truth[0, -1]) * [1, 0.5]
    gap = (paths[1] - paths[0]) * [1, 0.5]
    return np.abs(gap @ end) / (end @ end)


def score_scene(paths, scores, proposals, token, slot, truth, cutoffs, *, case, stride):
    """First two targets form the pair. In the summed control only target 0 is special."""
    result = {}
    single = case in SINGLES
    size = 1 if single else 2
    all_ids = np.arange(len(paths))
    fixed = np.flatnonzero(scores >= SCORE)
    top = np.argsort(-scores, kind="stable")[:200]
    centers = center_cells(truth)
    result["predictions"] = len(fixed)
    result["targets"] = len(truth)
    if not single:
        for side in (8, 16):
            cells = np.floor(centers[:2] / side)
            result[f"same_cell_{side}"] = np.array_equal(cells[0], cells[1])
        separation = np.abs(truth[0] - truth[1])
        result["disjoint"] = bool(
            (separation > 2 * np.array(TOLERANCES["strict"])).any()
        )
        result["both_require_motion"] = bool(
            (np.ptp(truth[:2], axis=1) > 2 * np.array(TOLERANCES["strict"]))
            .any(axis=1)
            .all()
        )

    for gate, tolerance in TOLERANCES.items():
        cost, valid = pairwise_cost(paths, truth, tolerance)
        calibrated = np.flatnonzero(scores >= cutoffs[gate]["cutoff"])
        for rule, keep in zip(RULES, (fixed, all_ids, top, calibrated)):
            key = f"{gate}_{rule}"
            ids, matched = match(cost, valid, keep, size)
            result[key] = int((ids >= 0).sum())
            result[key + "_fp"] = len(keep) - matched
            if rule in ("fixed", "all"):
                result[key + "_ids"] = ids.tolist()
                if not single:
                    result[key + "_possible"] = two_possible(valid[keep])
                    if (ids >= 0).all():
                        result[key + "_same_token"] = bool(
                            token[ids[0]] >= 0 and token[ids[0]] == token[ids[1]]
                        )
                        result[key + "_slots"] = sorted(slot[ids].tolist())
                        if token[ids[0]] >= 0:
                            cells = np.array(divmod(token[ids], CROP_SIZE // stride))
                            result[key + "_token_distance"] = int(
                                np.ptp(cells, axis=1).max()
                            )
                    if case in ("timing", "timing_wide") and gate == "strict":
                        bends = bend_fractions(paths, truth)
                        # The two temporal profiles have the same endpoints. Check
                        # the sign and amplitude of both bends under the same assignment.
                        result[key + "_bend"] = (
                            bends[ids, [0, 1]].tolist() if (ids >= 0).all() else None
                        )
                        result[key + "_timing_possible"] = two_possible(
                            valid[keep, :2] & (bends[keep] >= 0.5)
                        )

    # To check for false splitting, ask for a second prediction at the single
    # start. Only this diagnostic duplicates the control target.
    starts = truth[:, :1]
    if single:
        starts = np.concatenate((starts[:1], starts))
    cost, valid = pairwise_cost(paths[:, :1], starts, TOLERANCES["strict"])
    for rule, keep in (("fixed", fixed), ("all", all_ids)):
        ids, _ = match(cost, valid, keep)
        result[f"start_{rule}"] = int((ids >= 0).sum())
        result[f"start_{rule}_ids"] = ids.tolist()
        if case in ("late", "early", "original") and (ids >= 0).all():
            result[f"start_{rule}_split"] = split_fraction(paths[ids], truth).tolist()

    if not single:
        # Additional assignments diagnose where candidates disappear. Each
        # prefix is matched once over the whole prefix, never frame by frame.
        for n in (4, 5):
            cost, valid = pairwise_cost(
                paths[:, :n], truth[:, :n], TOLERANCES["strict"]
            )
            ids, _ = match(cost, valid, fixed)
            result[f"through_{n}_fixed"] = int((ids >= 0).sum())
        cost, valid = pairwise_cost(
            proposals[:, None], centers[:, None], TOLERANCES["loose"]
        )
        ids, _ = match(cost, valid, all_ids)
        result["proposal_loose"] = int((ids >= 0).sum())
        result["proposal_ids"] = ids.tolist()
    return result


def score_block(data, cutoffs, paired_truth=None):
    keys = ("paths", "scores", "proposals", "token", "slot", "truth")
    case = str(data["case"])
    rows = []
    for i, index in enumerate(data["index"]):
        values = [data[key][i] for key in keys]
        stride = int(data["stride"])
        row = score_scene(*values, cutoffs, case=case, stride=stride)
        if paired_truth is not None:
            # Would the single-peak input also have passed the two-path test?
            # Keep all competing background targets in the counterfactual.
            other = "timing" if case == "one_line" else "late"
            np.testing.assert_array_equal(values[-1][1:], paired_truth[i, 2:])
            values[-1] = paired_truth[i]
            alternate = score_scene(*values, cutoffs, case=other, stride=stride)
            for key in (
                "strict_fixed",
                "strict_all",
                "loose_fixed",
                "strict_fixed_bend",
            ):
                if key in alternate:
                    row[f"absent_{key}"] = alternate[key]
        row.update(index=int(index), family=str(data["family"][i]))
        rows.append(row)
    return rows
