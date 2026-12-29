"""Use ordinary 200-peak spectra to check close pairs, isolated singles and cutoffs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from milestone02.data import Spectra
from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.evaluation import pairwise_cost
from milestone02.realistic_density import CROP_SIZE
from milestone03.metrics import TOLERANCES
from milestone04.overlap_scenes import ROOT
from milestone04.peak_counts import CUTOFFS, MODELS, VIEWS, assignment

BREAKS = (0.25, 0.5, 1.0, 1.5)
GROUPS = ("lt025", "025_050", "050_100", "100_150", "isolated")


def sites(positions, region):
    """Disjoint pairs of mutual nearest neighbors and isolated singles at time zero."""
    distance = cdist(positions, positions)
    np.fill_diagonal(distance, np.inf)
    nearest = distance.argmin(axis=1)
    groups = {name: [] for name in GROUPS}
    for i, j in enumerate(nearest):
        if not region[i]:
            continue
        gap = distance[i, j]
        if gap >= BREAKS[-1]:
            groups["isolated"].append([i])
        elif j > i and nearest[j] == i and region[j]:
            group = GROUPS[np.searchsorted(BREAKS, gap, side="right")]
            groups[group].append([i, j])
    return {
        group: np.asarray(ids, dtype=int).reshape(-1, 1 if group == "isolated" else 2)
        for group, ids in groups.items()
    }


def duplicate_counts(cost, valid, unused):
    """Assign each unused prediction to at most one compatible target for diagnostics."""
    eligible = unused[valid[unused].any(axis=1)]
    closest = np.where(valid[eligible], cost[eligible], np.inf).argmin(axis=1)
    return np.bincount(closest, minlength=valid.shape[1])


def measure_scene(paths, scores, truth, groups):
    if groups:
        # A combined row for the closest two bins. The other bins remain disjoint.
        close = np.concatenate((groups["lt025"], groups["025_050"]))
        groups = groups | {"lt050": close}
    for view in VIEWS:
        window, gate = view.split("_")
        stop = 1 if window == "start" else None
        cost, valid = pairwise_cost(paths[:, :stop], truth[:, :stop], TOLERANCES[gate])
        for cutoff in CUTOFFS:
            ranks, unused = assignment(cost, valid, np.flatnonzero(scores >= cutoff))
            found = ranks >= 0
            yield {
                "group": "spectrum",
                "view": view,
                "cutoff": cutoff,
                "sites": 1,
                "targets": len(truth),
                "misses": int((~found).sum()),
                "extras": len(unused),
            }
            if not groups:
                continue
            duplicates = duplicate_counts(cost, valid, unused)
            for name, ids in groups.items():
                hits = found[ids].sum(axis=1)
                extras = duplicates[ids].sum(axis=1)
                yield {
                    "group": name,
                    "view": view,
                    "cutoff": cutoff,
                    "sites": len(ids),
                    "targets": ids.size,
                    "misses": int(ids.size - hits.sum()),
                    "extras": int(extras.sum()),
                    "sites_with_extras": int((extras > 0).sum()),
                    "zero": int((hits == 0).sum()),
                    "one": int((hits == 1).sum()),
                    "two": int((hits == 2).sum()),
                }


def run(root, output, models):
    spectra = Spectra(crop_size=CROP_SIZE)
    output.mkdir(exist_ok=True, parents=True)
    for model in models:
        folder = root / "last" / model
        with np.load(folder / "calibration_0000.npz") as data:
            calibration = dict(data)
        path = Path(str(calibration["checkpoint"]))
        if (
            path.parent.name != model
            or sha256(path) != calibration["checkpoint_sha256"]
        ):
            raise ValueError(f"Different calibration weights for {model}")
        config = json.loads((path.parent / "run.json").read_text())["config"]
        benchmark = FrozenDensityBenchmark(config)
        if calibration["input_sha256"] != benchmark.digest:
            raise ValueError(f"Different calibration dataset for {model}")
        benchmark.scenes = [
            s
            for s in benchmark.scenes
            if s["layout"] == "hotspots" and s["count"] == 200
        ]
        rows = []
        for split in ("calibration", "test", "shifted"):
            if split == "calibration":
                predictions = calibration
            else:
                with np.load(path.parent / f"{split}_200.npz") as data:
                    predictions = dict(data)
            for scene, sample in benchmark.samples(split, paired=False):
                i = scene["index"]
                truth, region = sample[1], sample[3]
                np.testing.assert_array_equal(predictions["truth"][i], truth)
                groups = {}
                if split != "calibration":
                    np.testing.assert_array_equal(predictions["region"][i], region)
                    positions = spectra.hz(truth[:, 0]) / spectra.linewidth
                    groups = sites(positions, region)
                paths, scores = predictions["paths"][i], predictions["scores"][i]
                for values in measure_scene(paths, scores, truth, groups):
                    rows.append({"model": model, "split": split, "index": i, **values})
        destination = output / f"{model}_ordinary.csv"
        with destination.open("w", newline="") as stream:
            fields = [
                "model",
                "split",
                "index",
                "group",
                "view",
                "cutoff",
                "sites",
                "targets",
                "misses",
                "extras",
                "sites_with_extras",
                "zero",
                "one",
                "two",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(destination, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args()
    run(args.root, args.output, args.models)
