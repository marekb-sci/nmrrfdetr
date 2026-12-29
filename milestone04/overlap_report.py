"""Summarize overlap replays, with paired differences on the same backgrounds."""

import argparse
import json
from pathlib import Path

import numpy as np

from milestone02.density_benchmark import sha256
from milestone03.metrics import SCORE, TOLERANCES
from milestone03.train import write_json
from milestone04.overlap_metrics import METRIC_ID, RULES, score_block, thresholds
from milestone04.overlap_scenes import CASES, DATA_ID, ROOT, SINGLES, WIDE, blocks
from trajectory_acquisition import FRACTIONS

GATES = [f"{gate}_{rule}" for gate in TOLERANCES for rule in RULES]
SOURCES = ("strict_fixed", "loose_fixed", "strict_all", "loose_all")
STAGES = (
    "proposal_loose",
    "start_all",
    "start_fixed",
    "through_4_fixed",
    "through_5_fixed",
)
ABSENT = {"summed": "late", "one_line": "timing"}


def provenance(rows, key):
    """Where did the two successful decoder queries come from?"""
    hits = [r for r in rows if r[key] == 2]
    return {
        "pairs": len(hits),
        "same_token": sum(r[key + "_same_token"] for r in hits),
        "adjacent_tokens": sum(r.get(key + "_token_distance") == 1 for r in hits),
        "both_slot_zero": sum(r[key + "_slots"] == [0, 0] for r in hits),
    }


def counts(rows):
    """Count complete pairs, with separate totals for the single-peak controls."""
    result = {
        "n": len(rows),
        "strict_fixed_0_1_2": np.bincount(
            [r["strict_fixed"] for r in rows], minlength=3
        ).tolist(),
        "fp_per_spectrum": {
            key: sum(r[key + "_fp"] for r in rows) / len(rows) for key in GATES
        },
        "both": {
            key: sum(r[key] == 2 for r in rows)
            for key in (
                *STAGES,
                *GATES,
                "absent_strict_fixed",
                "absent_strict_all",
                "absent_loose_fixed",
            )
            if key in rows[0]
        },
    }
    predictions = sum(r["predictions"] for r in rows)
    targets = sum(r["targets"] for r in rows)
    result["whole_spectrum_f1"] = {
        gate: 2
        * (predictions - sum(r[f"{gate}_fixed_fp"] for r in rows))
        / (predictions + targets)
        for gate in TOLERANCES
    }
    if "proposal_loose" in rows[0]:
        result["sources"] = {key: provenance(rows, key) for key in SOURCES}
        result["possible_ignoring_background"] = {
            key: sum(r[key + "_possible"] for r in rows) for key in SOURCES
        }
    for key in ("strict_fixed", "strict_all", "absent_strict_fixed"):
        if key + "_bend" in rows[0]:
            bends = [r[key + "_bend"] for r in rows if r[key + "_bend"] is not None]
            result[key + "_timing"] = {
                "correct_signs": sum(min(pair) > 0 for pair in bends),
                "at_least_half": sum(min(pair) >= 0.5 for pair in bends),
            }
            if key + "_timing_possible" in rows[0]:
                result[key + "_timing"]["possible_ignoring_background"] = sum(
                    r[key + "_timing_possible"] for r in rows
                )
    for rule in ("fixed", "all"):
        key = f"start_{rule}_split"
        values = [r[key] for r in rows if key in r]
        if values:
            result[key + "_median"] = np.median(values, axis=0).tolist()
    return result


def summarize(rows, case):
    result = counts(rows)
    for family in ("quadratic", "sine"):
        selected = [r for r in rows if r["family"] == family]
        if selected:
            result[family] = counts(selected)
    if case not in SINGLES:
        for key in ("same_cell_8", "same_cell_16", "disjoint", "both_require_motion"):
            selected = [r for r in rows if r[key]]
            if selected:
                result[key] = counts(selected)
    return result


def true_gap(family, case):
    """Analytic separation divided by the final separation of the planted pair."""
    u = np.asarray(FRACTIONS)
    bend = u * (1 - u) if family == "quadratic" else np.sin(np.pi * u) / 4
    return u + bend if case == "early" else u - bend


def paired_separation(early, late):
    """Follow start-matched queries on backgrounds with two starts in both views."""
    pairs = []
    for a, b in zip(early, late, strict=True):
        if (a["index"], a["family"]) != (b["index"], b["family"]):
            raise ValueError("The two splits must use the same backgrounds")
        if a["start_fixed"] == b["start_fixed"] == 2:
            pairs.append((a, b))
    if not pairs:
        return {"n": 0}
    result = {"n": len(pairs)}
    for i, case in enumerate(("early", "late")):
        values = [pair[i]["start_fixed_split"] for pair in pairs]
        result[case] = {
            "quartiles": np.percentile(values, [25, 50, 75], axis=0).tolist(),
            "truth_median": np.median(
                [true_gap(a["family"], case) for a, _ in pairs], axis=0
            ).tolist(),
        }
    result["larger_early_endpoint_gap"] = sum(
        a["start_fixed_split"][-1] > b["start_fixed_split"][-1] for a, b in pairs
    )
    return result


def paired(a, b, key="strict_fixed", other=None):
    """Paired bootstrap of the difference in complete-pair rates, in percentage points."""
    if [(r["index"], r["family"]) for r in a] != [(r["index"], r["family"]) for r in b]:
        raise ValueError("Paired comparisons require the same backgrounds in order")
    first = np.array([r[key] == 2 for r in a])
    second = np.array([r[other or key] == 2 for r in b])
    return paired_events(first, second)


def paired_events(first, second):
    """Bootstrap two binary outcomes recorded in identical background order."""
    first, second = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    if first.shape != second.shape or first.ndim != 1 or not first.size:
        raise ValueError("Provide two equal, nonempty lists of paired events")
    wins = int((first & ~second).sum())
    losses = int((~first & second).sum())
    n = len(first)
    interval = None
    if wins + losses:
        # Sampling differences of paired binary outcomes is equivalent to
        # resampling their counts of +1, -1 and ties.
        rng = np.random.default_rng(20704)
        draws = rng.multinomial(
            n, [wins / n, losses / n, (n - wins - losses) / n], size=10000
        )
        delta = 100 * (draws[:, 0] - draws[:, 1]) / n
        interval = np.percentile(delta, [2.5, 97.5]).tolist()
    return {
        "n": n,
        "both": int((first & second).sum()),
        "first_only": wins,
        "second_only": losses,
        "delta_pp": 100 * (wins - losses) / n,
        "paired_95_pp": interval,
    }


def common_separation(results, case):
    """Follow start matches on exactly the backgrounds where all models found both."""
    common, truth = [], []
    for rows in zip(*(data[case] for data in results.values()), strict=True):
        if len({(row["index"], row["family"]) for row in rows}) != 1:
            raise ValueError("Compare the same backgrounds in order")
        if all(row["start_fixed"] == 2 for row in rows):
            common.append([row["start_fixed_split"] for row in rows])
            truth.append(true_gap(rows[0]["family"], case))
    if not common:
        return {"n": 0}
    gaps = np.median(common, axis=0)
    return {
        "n": len(common),
        "truth_median": np.median(truth, axis=0).tolist(),
        "median_gap_over_final_truth": {
            name: value.tolist() for name, value in zip(results, gaps)
        },
    }


def differences(results, cases):
    comparisons = {}
    pair_keys = ("strict_fixed", "loose_fixed", "strict_all", "start_fixed")
    # A single has only one true path. Count two starts and the absent-pair test instead.
    single_keys = ("start_fixed", "absent_strict_fixed")
    for first, second in (
        ("M04C", "M04B"),
        ("M04B", "M04A"),
        ("M04C", "M04A"),
        ("M04A", "M03B"),
        ("M03B", "M03A"),
        ("M04D", "M04C"),
        ("M04D", "M04B"),
        ("M04D", "M03B"),
        ("M04G", "M04C"),
        ("M04H", "M04C"),
        ("M04H", "M04G"),
        ("M04I", "M04C"),
        ("M04J", "M04C"),
        ("M04I", "M04H"),
        ("M04J", "M04H"),
        ("M04I", "M04J"),
        ("M04K", "M04I"),
        ("M04K", "M04J"),
        ("M04K", "M04H"),
    ):
        if first in results and second in results:
            comparisons[f"{first}-{second}"] = {
                case: {
                    key: paired(results[first][case], results[second][case], key)
                    for key in (single_keys if case in SINGLES else pair_keys)
                }
                for case in cases
            }
    for name, rows in results.items():
        comparisons[name] = {}
        for case, control in [*WIDE.items(), ("late", "early")]:
            if case in rows and control in rows:
                comparisons[name][f"{control}-{case}"] = {
                    key: paired(rows[control], rows[case], key)
                    for key in ("strict_fixed", "loose_fixed", "start_fixed")
                }
        for single, case in ABSENT.items():
            if single in rows and case in rows:
                comparisons[name][f"{case}-{single}"] = {
                    "two_starts": paired(rows[case], rows[single], "start_fixed"),
                    "both_paths": paired(
                        rows[case], rows[single], other="absent_strict_fixed"
                    ),
                }
    return comparisons


def read_block(path):
    with np.load(path) as data:
        return dict(data)


def measurements(root, directory, source, cutoffs, case, first):
    """Keep per-scene assignments for overlays and paired comparisons."""
    path = directory / f"{case}_{first:04d}.npz"
    cache = directory / "measurements" / path.with_suffix(".json").name
    version = {
        "metrics": METRIC_ID,
        "metric_source": sha256(Path(__file__).with_name("overlap_metrics.py")),
        "checkpoint": source["checkpoint_sha256"],
        "predictions": sha256(path),
        "thresholds": cutoffs,
    }
    if case in SINGLES:
        paired_path = root / "inputs" / f"{ABSENT[case]}_{first:04d}.npz"
        version["paired_data"] = sha256(paired_path)
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved["version"] == version:
            return saved["input_sha256"], saved["rows"]

    data = read_block(path)
    if (
        data["checkpoint_sha256"] != source["checkpoint_sha256"]
        or data["data_id"] != DATA_ID
        or data["case"] != case
        or data["model"] != directory.name
    ):
        raise ValueError(f"Stale replay at {path}")
    paired_truth = None
    if case in SINGLES:
        with np.load(paired_path) as paired_data:
            paired_truth = paired_data["truth"]
    rows = score_block(data, cutoffs, paired_truth)
    digest = str(data["input_sha256"])
    cache.parent.mkdir(exist_ok=True)
    write_json(cache, {"version": version, "input_sha256": digest, "rows": rows})
    return digest, rows


def compare_slots(root, name, rows, source, inputs, count):
    """Compare slot 0 alone with the untouched checkpoint on matched spectra."""
    directory = root / "last" / name
    calibration = read_block(directory / "calibration_0000.npz")
    if (
        source["checkpoint_sha256"] != calibration["checkpoint_sha256"]
        or calibration["slots"] != 4
    ):
        raise ValueError(f"Expected four slots in the reference run for {name}")
    cutoffs = thresholds(calibration)
    original = {case: [] for case in rows}
    for case, first in blocks(count):
        if case in original:
            digest, block = measurements(root, directory, source, cutoffs, case, first)
            if digest != inputs[case, first]:
                raise ValueError("Slot comparisons need identical spectra")
            original[case].extend(block)
    return {
        case: {
            key: paired(items, original[case], key)
            for key in ("strict_fixed", "loose_fixed", "start_fixed", "strict_all")
        }
        for case, items in rows.items()
    }


def report(root, weights, models, count, cases, output):
    results, details, inputs = {}, {}, {}
    for name in models:
        directory = root / weights / name
        calibration = read_block(directory / "calibration_0000.npz")
        source = {
            k: calibration[k].item()
            for k in ("checkpoint", "checkpoint_sha256", "epoch", "stride", "slots")
        }
        if sha256(Path(source["checkpoint"])) != source["checkpoint_sha256"]:
            raise ValueError(f"Changed checkpoint for {name}")
        cutoffs = thresholds(calibration)
        rows = {}
        for case, first in blocks(count):
            if case != "fixtures" and case not in cases:
                continue
            digest, block = measurements(root, directory, source, cutoffs, case, first)
            if inputs.setdefault((case, first), digest) != digest:
                raise ValueError("Models must be compared on the same inputs")
            rows.setdefault(case, []).extend(block)
        fixtures = rows.pop("fixtures")
        results[name] = rows
        details[name] = {
            **source,
            "calibration": cutoffs,
            "fixtures": fixtures,
            "cases": {case: summarize(items, case) for case, items in rows.items()},
        }
        if "early" in rows and "late" in rows:
            details[name]["paired_separation"] = paired_separation(
                rows["early"], rows["late"]
            )
        if weights == "first_slot":
            details[name]["first_minus_four"] = compare_slots(
                root, name, rows, source, inputs, count
            )
        print(
            name,
            " · ".join(
                f"{case} {info['both']['strict_fixed']}/{info['n']}"
                for case, info in details[name]["cases"].items()
                if case not in SINGLES
            ),
            flush=True,
        )
    summary = {
        "data_id": DATA_ID,
        "metric_id": METRIC_ID,
        "score": SCORE,
        "tolerances_xy": TOLERANCES,
        "backgrounds": count,
        "weights": weights,
        "models": details,
        "differences": differences(results, cases),
        "common_starts": {
            case: common_separation(results, case)
            for case in ("early", "late")
            if case in cases
        },
    }
    output.mkdir(exist_ok=True, parents=True)
    write_json(output / "summary.json", summary)
    return summary, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--weights", choices=["last", "best", "first_slot"], default="last"
    )
    parser.add_argument(
        "--models", nargs="+", default=["M03A", "M03B", "M04A", "M04B", "M04C"]
    )
    parser.add_argument("--scenes", type=int, default=256)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    report(
        args.root,
        args.weights,
        args.models,
        args.scenes,
        args.cases,
        args.output or args.root / args.weights,
    )
