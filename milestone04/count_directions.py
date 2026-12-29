"""Explore how the early-to-late change depends on the dominant split direction."""

import argparse
from pathlib import Path

import numpy as np

from milestone02.data import Spectra
from milestone02.realistic_density import CROP_SIZE
from milestone04.count_results import REPORT_CUTOFFS, load_rows, write_rows
from milestone04.overlap_scenes import BLOCK, ROOT
from milestone04.peak_counts import MODELS, VIEWS


def geometry(root, n):
    """Compute direction and crowding from target coordinates only."""
    spectra = Spectra(crop_size=CROP_SIZE)
    truths, families = [], []
    for first in range(0, n, BLOCK):
        with (
            np.load(root / "inputs" / f"early_{first:04d}.npz") as early,
            np.load(root / "inputs" / f"late_{first:04d}.npz") as late,
        ):
            np.testing.assert_array_equal(early["index"], late["index"])
            np.testing.assert_array_equal(early["family"], late["family"])
            np.testing.assert_array_equal(
                early["truth"][:, :, [0, -1]], late["truth"][:, :, [0, -1]]
            )
            truths.extend(late["truth"])
            families.extend(late["family"])
    truth = np.stack(truths)
    # Spectra.hz returns indirect, direct. Reverse to x, y after scaling in Hz.
    positions = (spectra.hz(truth) / spectra.linewidth)[..., ::-1]
    split = np.abs(positions[:, 1, -1] - positions[:, 0, -1])
    neighbors = positions[:, 2:, 0] - positions[:, :1, 0]
    nearest = np.linalg.norm(neighbors, axis=2).min(axis=1)
    groups = {
        "all": np.ones(n, dtype=bool),
        "quadratic": np.array(families) == "quadratic",
        "sine": np.array(families) == "sine",
        "neighbor_under_1": nearest < 1,
        "neighbor_at_least_1": nearest >= 1,
    }
    return split[:, 0] > split[:, 1], groups, families


def timing_difference(early, late, horizontal):
    """Compare paired changes in two disjoint groups of backgrounds."""
    result = {}
    rng = np.random.default_rng(20704)
    draws = []
    for axis, subset in (("x", horizontal), ("y", ~horizontal)):
        e, l = early[subset], late[subset]
        result[axis + "_n"] = len(e)
        result[axis + "_early"] = int(e.sum())
        result[axis + "_late"] = int(l.sum())
        difference = 100 * (e.astype(float) - l)
        result[axis + "_drop_pp"] = difference.mean()
        samples = rng.integers(len(e), size=(10000, len(e)))
        draws.append(difference[samples].mean(axis=1))
    result["difference_pp"] = result["x_drop_pp"] - result["y_drop_pp"]
    result["low_pp"], result["high_pp"] = np.percentile(
        draws[0] - draws[1], [2.5, 97.5]
    )
    return result


def run(root, output):
    rows = []
    for model in MODELS:
        cases = {}
        for case in ("early", "late"):
            for r in load_rows(output / "scenes" / f"{model}_{case}.csv"):
                key = case, r["view"], r["cutoff"]
                cases.setdefault(key, []).append(r)
        n = len(cases["early", VIEWS[0], 0])
        horizontal, groups, families = geometry(root, n)
        for view in VIEWS:
            for t in (*REPORT_CUTOFFS, 0.0):
                matched = []
                for case in ("early", "late"):
                    records = cases[case, view, t]
                    if [(r["index"], r["family"]) for r in records] != list(
                        enumerate(families)
                    ):
                        raise ValueError(f"Unpaired measurements for {model} {case}")
                    matched.append(np.array([r["hits"] == 2 for r in records]))
                early, late = matched
                for name, mask in groups.items():
                    if np.unique(horizontal[mask]).size < 2:
                        continue
                    rows.append(
                        {
                            "model": model,
                            "view": view,
                            "cutoff": t,
                            "subset": name,
                            **timing_difference(
                                early[mask], late[mask], horizontal[mask]
                            ),
                        }
                    )
    write_rows(output / "directions.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.root, args.output)
