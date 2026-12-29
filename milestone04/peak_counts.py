"""Count missing and extra peaks on the M04 shared-start replays, without training."""

import argparse
import csv
from pathlib import Path

import numpy as np

from demonstrations.m04_pair_plots import displayed_ids
from milestone02.density_benchmark import sha256
from milestone02.evaluation import assign, pairwise_cost
from milestone03.metrics import SCORE, TOLERANCES
from milestone04.overlap_metrics import bend_fractions, two_possible
from milestone04.overlap_scenes import BLOCK, DATA_ID, ROOT, SINGLES

MODELS = ("M04I", "M04J", "M04K")
CASES = ("early", "late", "random", "summed", "timing", "one_line")
CUTOFFS = (0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, SCORE, 0.55, 0.6, 0.7, 0.8, 0.9)
VIEWS = ("start_strict", "start_loose", "path_strict", "path_loose")


def assignment(cost, valid, keep):
    """Match the real targets once. Retain the original ranks of all unused outputs."""
    queries, targets = assign(cost[keep], valid[keep])
    ranks = np.full(cost.shape[1], -1, dtype=int)
    ranks[targets] = keep[queries]
    return ranks, np.delete(keep, queries)


def count_site(cost, valid, keep, size):
    """The first one or two targets are the planted site, followed by 198 neighbors."""
    ranks, unused = assignment(cost, valid, keep)
    hits = int((ranks[:size] >= 0).sum())
    # Never label a prediction assigned to a neighboring peak as a duplicate.
    extras = int(valid[unused, :size].any(axis=1).sum())
    possible = two_possible(valid[keep]) if size == 2 else valid[keep, 0].any()
    return ranks[:size], {
        "hits": hits,
        "misses": size - hits,
        "extras": extras,
        "whole_fp": len(unused),
        "possible": int(possible),
    }


def panel_starts(cost, valid, keep, size, ids):
    """Replicate the panel's second-start warning on single controls separately."""
    if size == 2:
        return ids
    columns = np.r_[0, np.arange(cost.shape[1])]
    ranks, _ = assignment(cost[:, columns], valid[:, columns], keep)
    return ranks[:2]


def relative_motion(paths, truth):
    """Project the change in pair separation onto the true change over all times.

    Two translated copies of one trajectory score zero, even with separate starts.
    The planted pairs always have some relative motion.
    """

    def changes(pair):
        gap = (pair[1] - pair[0]) * [1.0, 0.5]  # M01 reference pixels
        return gap - gap[0]

    target = changes(truth)
    if not target.any():
        return None
    return float((changes(paths) * target).sum() / np.square(target).sum())


def scene_rows(paths, scores, truth, case, cutoffs=CUTOFFS):
    """Reassign the full spectrum for every score cutoff, tolerance and time window."""
    size = 1 if case in SINGLES else 2
    pair = truth[:size]
    if size == 2 and not np.array_equal(pair[0, 0], pair[1, 0]):
        raise ValueError("Both designated peaks must start together")
    meta = {
        "gt": size,
        "stationary": int((np.ptp(pair, axis=1) == 0).all(axis=1).sum()),
    }
    for gate, tol in TOLERANCES.items():
        # If both tolerance boxes intersect at every time, two identical
        # midpoint paths could pass a nominal two-path test.
        meta["disjoint_" + gate] = int(
            (np.ptp(pair, axis=0) > 2 * np.asarray(tol)).any()
        )

    selection = {t: np.flatnonzero(scores >= t) for t in cutoffs}
    starts = {}
    for view in VIEWS:
        window, gate = view.split("_")
        stop = 1 if window == "start" else None
        cost, valid = pairwise_cost(paths[:, :stop], truth[:, :stop], TOLERANCES[gate])
        for cutoff, keep in selection.items():
            ids, counts = count_site(cost, valid, keep, size)
            row = meta | {"view": view, "cutoff": cutoff} | counts
            row["matched_ranks"] = " ".join(str(i + 1) for i in ids if i >= 0)
            row["min_score"] = (
                float(scores[ids].min()) if counts["hits"] == size else ""
            )
            row["two_starts_warning"] = row["displayed"] = row["both_bends"] = ""
            row["relative_motion"] = ""
            if view == "start_strict":
                starts[cutoff] = panel_starts(cost, valid, keep, size, ids)
                if size == 1:
                    row["two_starts_warning"] = int((starts[cutoff] >= 0).all())
            if view == "path_strict":
                picks = {
                    "strict_fixed_ids": ids.tolist(),
                    "start_fixed_ids": starts[cutoff].tolist(),
                }
                row["displayed"] = len(displayed_ids(picks))
            if window == "path" and counts["hits"] == 2:
                row["relative_motion"] = relative_motion(paths[ids], pair)
            if window == "path" and case == "timing":
                row["both_bends"] = int(
                    counts["hits"] == 2
                    and (bend_fractions(paths, truth)[ids, [0, 1]] >= 0.5).all()
                )
            yield row


def read_block(root, model, case, first, checkpoint):
    """Verify that predictions came from the same immutable input and final weights."""
    filename = f"{case}_{first:04d}.npz"
    source = root / "inputs" / filename
    path = root / "last" / model / filename
    with np.load(path) as arrays:
        data = dict(arrays)
    if (
        data["data_id"] != DATA_ID
        or data["model"] != model
        or data["case"] != case
        or data["epoch"] != 100
        or data["checkpoint_sha256"] != checkpoint
        or data["input_sha256"] != sha256(source)
    ):
        raise ValueError(f"Stale model or input at {path}")
    with np.load(source) as original:
        for key in ("index", "truth", "family"):
            np.testing.assert_array_equal(data[key], original[key])
    np.testing.assert_array_equal(data["index"], np.arange(first, first + BLOCK))
    return data


def measure(root, output, model, case, scenes):
    with np.load(root / "last" / model / "calibration_0000.npz") as reference:
        digest = str(reference["checkpoint_sha256"])
        if digest != sha256(Path(str(reference["checkpoint"]))):
            raise ValueError(f"Changed checkpoint for {model}")
    path = output / f"{model}_{case}.csv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = None
        for first in range(0, scenes, BLOCK):
            data = read_block(root, model, case, first, digest)
            for i, index in enumerate(data["index"]):
                header = {
                    "model": model,
                    "case": case,
                    "index": int(index),
                    "family": str(data["family"][i]),
                }
                arrays = [data[k][i] for k in ("paths", "scores", "truth")]
                for row in scene_rows(*arrays, case):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=[*header, *row])
                        writer.writeheader()
                    writer.writerow(header | row)
    temporary.replace(path)
    print(path, scenes, "backgrounds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--scenes", type=int, default=256)
    args = parser.parse_args()
    if args.scenes <= 0 or args.scenes % BLOCK:
        parser.error(f"--scenes must be a positive multiple of {BLOCK}")
    args.output.mkdir(exist_ok=True, parents=True)
    for case in args.cases:
        for model in args.models:
            measure(args.root, args.output, model, case, args.scenes)
