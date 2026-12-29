"""Paired measurements from the saved training evaluations and frozen grid probes."""

import argparse
import json
from pathlib import Path

import numpy as np

from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.evaluation import assign, pairwise_cost
from milestone03.train import write_json
from milestone04.grid_probe import NAMES
from milestone04.metrics import SCORE, TOLERANCES
from milestone04.overlap_metrics import center_cells

SIDES = (16, 8, 4, 2)
TIGHT_XY = (0.5, 1.0)


def isolation(centers):
    """First grid where this target occupies a cell alone, including all neighbors."""
    result = np.zeros(len(centers), dtype=int)
    for side in SIDES:
        cells = np.floor(centers / side)
        _, ids, counts = np.unique(
            cells, axis=0, return_inverse=True, return_counts=True
        )
        result[(result == 0) & (counts[ids] == 1)] = side
    return result


def matches(paths, truth, tolerance=TOLERANCES["strict"]):
    """Return one flag per target and the indices of predictions still unmatched."""
    query, target = assign(*pairwise_cost(paths, truth, tolerance))
    hit = np.zeros(len(truth), dtype=bool)
    hit[target] = True
    return hit, np.delete(np.arange(len(paths)), query)


def center_pairs(centers, inside):
    """Find cells with exactly two true box centers, both starting in hotspots."""
    fine = np.floor(centers / 4)
    groups = {}
    for side, name in ((4, "shared_4"), (8, "separate_at_4")):
        cells = np.floor(centers / side)
        _, ids, counts = np.unique(
            cells, axis=0, return_inverse=True, return_counts=True
        )
        pairs = []
        for cell in np.flatnonzero(counts == 2):
            a, b = np.flatnonzero(ids == cell)
            if not (inside[a] and inside[b]):
                continue
            if side == 8 and np.array_equal(fine[a], fine[b]):
                continue
            pairs.append((a, b))
        groups[name] = np.asarray(pairs, dtype=int).reshape(-1, 2)
    return groups


def matched_queries(data, i, cutoff):
    """Return original query ranks for every target, with −1 for unmatched targets."""
    truth = data["truth"][i]
    keep = np.flatnonzero(data["scores"][i] >= cutoff)
    paths = data["paths"][i, keep]
    query, target = assign(*pairwise_cost(paths, truth, TOLERANCES["strict"]))
    by_target = np.full(len(truth), -1)
    by_target[target] = keep[query]
    return by_target


def pair_counts(data):
    """Look up both members in each global assignment and trace their source tokens."""
    rows = {}
    for i, centers in enumerate(data["box_centers"]):
        groups = center_pairs(centers, data["region"][i])
        proposal_cells = np.floor(data["proposals"][i] / 4)
        path_cells = np.floor(center_cells(data["paths"][i]) / 4)
        for rule, cutoff in (("scored", SCORE), ("all_queries", -np.inf)):
            by_target = matched_queries(data, i, cutoff)
            for name, pairs in groups.items():
                ids = by_target[pairs]
                complete = (ids >= 0).all(axis=1)
                found = ids[complete]
                token = data["token"][i, found]
                same_token = (token[:, 0] == token[:, 1]).sum()
                both_slot_zero = (data["slot"][i, found] == 0).all(axis=1).sum()
                # Each candidate and its decoded path must land in its own target's
                # 4 px cell. In shared_4 this is one cell for both predictions.
                cells = np.floor(centers[pairs[complete]] / 4)
                inside = (proposal_cells[found] == cells) & (path_cells[found] == cells)
                both_inside = inside.all(axis=(1, 2)).sum()
                rows.setdefault((name, rule), []).append(
                    (len(found), len(pairs), same_token, both_slot_zero, both_inside)
                )
    return rows


def pair_report(counts, draws):
    result = {}
    for group, rule in counts["M04I"]:
        totals, models = {}, {}
        for model, records in counts.items():
            values = np.asarray(records[group, rule])
            totals[model] = values[:, :2]
            both, n, same, zero, inside = values.sum(axis=0).tolist()
            models[model] = {
                "pairs": n,
                "both": both,
                "same_token": same,
                "both_slot_zero": zero,
                "both_proposals_and_paths_in_target_cells_4": inside,
            }
        row = {"models": models}
        if "M04K" in totals:
            row["K_minus_I"] = paired(totals["M04K"], totals["M04I"], draws)
        result.setdefault(group, {})[rule] = row
    return result


def paired(first, second, draws):
    """Difference of pooled ratios. Each draw uses the same spectra for both models."""

    def estimate(counts):
        num, den = np.asarray(counts).T
        return num.sum() / den.sum(), num[draws].sum(1) / den[draws].sum(1)

    a, boot_a = estimate(first)
    b, boot_b = estimate(second)
    return {
        "delta_pp": float(100 * (a - b)),
        "paired_95_pp": np.percentile(100 * (boot_a - boot_b), [2.5, 97.5]).tolist(),
    }


def original(data, num_slots=4):
    """Reproduce the training report. Then partition the very same matches by geometry."""
    hit, extra, cells = [], [], []
    for i, truth in enumerate(data["truth"]):
        keep = data["scores"][i] >= SCORE
        found, misses = matches(data["paths"][i, keep], truth)
        hit.append(found)
        extra.append(data["predicted_region"][i, keep][misses].sum())
        cells.append(isolation(data["box_centers"][i]))
    inside = data["region"]
    hit = np.asarray(hit)
    tp = (inside & hit).sum(axis=1)
    n = inside.sum(axis=1)
    f1 = np.column_stack((2 * tp, n + tp + extra))
    groups = {}
    for side in (*SIDES, 0):
        mask = inside & (np.asarray(cells) == side)
        groups[str(side)] = {
            "targets": int(mask.sum()),
            "hits": int((mask & hit).sum()),
            "recall": float(np.mean(hit[mask])) if mask.any() else None,
        }
    return {
        "targets": int(n.sum()),
        "matched": int(tp.sum()),
        "false_positives": int(sum(extra)),
        "f1": float(f1[:, 0].sum() / f1[:, 1].sum()),
        "recall": float(tp.sum() / n.sum()),
        "precision": float(tp.sum() / (tp.sum() + sum(extra)))
        if tp.sum() + sum(extra)
        else None,
        "first_alone": groups,
        "slot_counts": np.bincount(data["slot"].ravel(), minlength=num_slots).tolist(),
    }, f1


def probe_counts(data, model):
    """One spectrum, one frozen recipient. Match before restricting to hotspots."""
    truth, inside = data["truth"], data["region"]

    def hits(paths, targets=truth, tolerance=TOLERANCES["strict"]):
        matched, _ = matches(paths, targets, tolerance)
        return int((inside & matched).sum())

    def recovery(key, *, scored=False):
        paths = data[key + "_paths"]
        if scored:
            paths = paths[data[key + "_scores"] >= SCORE]
        return hits(paths)

    result = {}
    centers = center_cells(truth)[:, None]
    for key in ("centers", "references"):
        predicted = data[f"{model}_{key}"][:, None, :2]
        for label, gate in {**TOLERANCES, "tight": TIGHT_XY}.items():
            result[key + "_" + label] = hits(predicted, centers, gate)
    result["auxiliary"] = hits(data[model + "_initial"])
    result["decoded"] = recovery(model)
    result["scored"] = recovery(model, scored=True)
    result["slot0_scored"] = recovery(model + "_slot0", scored=True)
    for mode in ("slot0", "smooth"):
        result[mode] = recovery(model + "_" + mode)
    if model != "M04C":
        for mode in ("best1", "best2"):
            result[mode] = recovery(model + "_" + mode)
    # Average the four phases within a spectrum before the paired bootstrap.
    phases = [recovery(f"{model}_{offset}") for offset in range(4)]
    result["thinned"] = float(np.mean(phases))
    for donor in NAMES:
        key = model if donor == model else f"{model}_from_{donor}"
        result["boxes_" + donor] = recovery(key)
    return result


def local_counts(data, model):
    """Where do we lose paths when just one fine location may win per 8 px cell?"""
    truth = data["truth"]
    side = isolation(center_cells(truth))
    group = np.select([side >= 8, side == 4], [0, 1], default=2)
    inside = data["region"]
    counts = {"targets": np.bincount(group[inside], minlength=3)}
    for mode in ("slot0", "best2", "best1"):
        hit, _ = matches(data[f"{model}_{mode}_paths"], truth)
        counts[mode] = np.bincount(group[inside & hit], minlength=3)
    return counts


def local_report(rows, draws):
    counts = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    results = {}
    for i, label in enumerate(("alone_8", "first_alone_4", "sharing_4")):
        targets = counts["targets"][:, i]
        results[label] = {
            "targets": int(targets.sum()),
            "recall": {
                key: float(values[:, i].sum() / targets.sum())
                for key, values in counts.items()
                if key != "targets"
            },
            "best1_minus_slot0": paired(
                np.column_stack((counts["best1"][:, i], targets)),
                np.column_stack((counts["slot0"][:, i], targets)),
                draws,
            ),
        }
    return results


def summarize_split(runs, folder, scenes, digests):
    n = len(scenes)
    draws = np.random.default_rng(20704).integers(n, size=(10000, n))
    split = folder.name
    stored, f1, rows, pairs = {}, {}, {}, {}
    for run in runs:
        with np.load(run / f"{split}_200.npz") as arrays:
            data = dict(arrays)
        evaluation = json.loads((run / "evaluation.json").read_text())
        stored[run.name], f1[run.name] = original(
            data, num_slots=1 if run.name == "M04K" else 4
        )
        expected = evaluation["fixed_score_200"][split]["strict"]["inside_f1"]
        np.testing.assert_allclose(stored[run.name]["f1"], expected, atol=1e-12, rtol=0)
        if run == runs[0]:
            truth, inside, centers = data["truth"], data["region"], data["box_centers"]
        else:
            np.testing.assert_array_equal(data["truth"], truth)
            np.testing.assert_array_equal(data["region"], inside)
            np.testing.assert_array_equal(data["box_centers"], centers)
        pairs[run.name] = pair_counts(data)
        rows[run.name] = []
    if len(truth) != n:
        raise ValueError(f"Expected {n} spectra in {split}")
    local = {"M04I": [], "M04J": []}
    for i, scene in enumerate(scenes):
        with np.load(folder / f"{i:03d}.npz") as arrays:
            data = dict(arrays)
        np.testing.assert_array_equal(data["checkpoints"], digests)
        np.testing.assert_array_equal(data["scene"], scene["sha256"])
        np.testing.assert_array_equal(data["truth"], truth[i])
        np.testing.assert_array_equal(data["region"], inside[i])
        for name in NAMES:
            rows[name].append(probe_counts(data, name))
        for name, records in local.items():
            records.append(local_counts(data, name))

    cpu = {}
    totals = inside.sum(1)
    for name in NAMES:
        counts = {
            key: np.column_stack(([r[key] for r in rows[name]], totals))
            for key in rows[name][0]
        }
        cpu[name] = {
            key: float(values[:, 0].sum() / totals.sum())
            for key, values in counts.items()
        }
        cpu[name]["slot0_minus_scored"] = paired(
            counts["slot0_scored"], counts["scored"], draws
        )
        modes = ["slot0", "thinned", "smooth"] + [
            "boxes_" + d for d in NAMES if d != name
        ]
        if name != "M04C":
            modes.extend(["best1", "best2"])
            cpu[name]["by_density"] = local_report(local[name], draws)
        cpu[name]["change_from_decoded"] = {
            key: paired(counts[key], counts["decoded"], draws) for key in modes
        }
    comparisons = [
        ("M04C", "M04B"),
        ("M04I", "M04J"),
        ("M04I", "M04C"),
        ("M04J", "M04C"),
        ("M04G", "M04C"),
        ("M04H", "M04G"),
        ("M04J", "M04H"),
        ("M04K", "M04I"),
        ("M04K", "M04H"),  # Same 16,384 candidates, different spatial grids.
    ]
    return {
        "spectra": n,
        "original": stored,
        "center_pairs": pair_report(pairs, draws),
        "f1_contrasts": {
            a + "-" + b: paired(f1[a], f1[b], draws)
            for a, b in comparisons
            if a in f1 and b in f1
        },
        "cpu": cpu,
    }


def summarize(runs, output, extra=()):
    if tuple(d.name for d in runs) != NAMES:
        raise ValueError(f"Use this order: {NAMES}")
    if any(d.name not in ("M04B", "M04G", "M04H", "M04K") for d in extra):
        raise ValueError("Optional stored evaluations can be M04B, M04G, M04H or M04K")
    digests = [sha256(d / "last.pt") for d in runs]
    config = json.loads((runs[0] / "run.json").read_text())["config"]
    benchmark = FrozenDensityBenchmark(config)
    result = {
        "checkpoint_sha256": dict(zip(NAMES, digests)),
        "extra_checkpoint_sha256": {d.name: sha256(d / "last.pt") for d in extra},
        "data": benchmark.digest,
        "tolerance_xy": {**TOLERANCES, "tight": TIGHT_XY},
        "score": SCORE,
    }
    for split in ("test", "shifted"):
        scenes = [
            s
            for s in benchmark.scenes
            if s["split"] == split and s["count"] == 200 and s["layout"] == "hotspots"
        ]
        result[split] = summarize_split(
            [*runs, *extra], output / split, scenes, digests
        )
        print(split, result[split]["f1_contrasts"], flush=True)
    write_json(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=3)
    parser.add_argument(
        "--extra",
        type=Path,
        nargs="+",
        default=[],
        help="Also compare saved M04B, G, H or K predictions",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory holding the grid probe"
    )
    args = parser.parse_args()
    summarize(args.runs, args.output, args.extra)
