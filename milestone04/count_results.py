"""Summaries of the shared-start and ordinary M04 peak counts."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from milestone03.metrics import SCORE
from milestone04.grid_results import paired as paired_ratios
from milestone04.overlap_report import paired_events
from milestone04.peak_counts import CASES, CUTOFFS, MODELS, VIEWS

FAMILIES = ("all", "quadratic", "sine")
COMPARISONS = (("M04I", "M04J"), ("M04K", "M04J"), ("M04K", "M04I"))
REPORT_CUTOFFS = (SCORE, 0.35)


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_rows(path):
    labels = {"model", "case", "family", "group", "split", "view", "matched_ranks"}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            for key, value in row.items():
                if key not in labels and value:
                    row[key] = (
                        float(value)
                        if key in ("cutoff", "min_score", "relative_motion")
                        else int(value)
                    )
            yield row


def subsets(rows):
    """Keep family and motion groups separate. Their denominators can differ."""
    yield "all", rows
    for family in FAMILIES[1:]:
        yield family, [r for r in rows if r["family"] == family]
    if rows[0]["case"] == "random":
        for name, key, value in (
            ("one_stationary", "stationary", 1),
            ("both_moving", "stationary", 0),
            ("strict_separable", "disjoint_strict", 1),
            ("strict_ambiguous", "disjoint_strict", 0),
            ("loose_separable", "disjoint_loose", 1),
            ("loose_ambiguous", "disjoint_loose", 0),
        ):
            yield name, [r for r in rows if r[key] == value]


def site_totals(rows):
    """Count eligible unused predictions separately from real target matches."""
    result = {
        "sites": len(rows),
        "gt": rows[0]["gt"],
        "zero": sum(r["hits"] == 0 for r in rows),
        "one": sum(r["hits"] == 1 for r in rows),
        "two": sum(r["hits"] == 2 for r in rows),
        "misses": sum(r["misses"] for r in rows),
        "extras": sum(r["extras"] for r in rows),
        "extra_sites": sum(r["extras"] > 0 for r in rows),
        "whole_fp": sum(r["whole_fp"] for r in rows),
        "possible": sum(r["possible"] for r in rows),
    }
    for field in ("two_starts_warning", "displayed", "both_bends"):
        key = "displayed_two" if field == "displayed" else field
        goal = 2 if field == "displayed" else 1
        result[key] = (
            "" if rows[0][field] == "" else sum(r[field] == goal for r in rows)
        )
    result["motion_half"] = ""
    if rows[0]["gt"] == 2 and rows[0]["view"].startswith("path_"):
        result["motion_half"] = sum(
            r["relative_motion"] >= 0.5
            for r in rows
            if r["relative_motion"] not in ("", None)
        )
    return result


def paired_results(groups, info):
    """Compare two recovered truths, or an unwanted extra on one real truth."""
    first = groups[MODELS[0]][0]
    if first["gt"] == 2:
        events = {"both": lambda r: r["hits"] == 2}
    else:
        events = {
            "extra_site": lambda r: r["extras"] > 0,
            "missed_single": lambda r: r["hits"] == 0,
        }
    if first["view"] == "path_strict":
        events["displayed_two"] = lambda r: r["displayed"] == 2
    for field, event in events.items():
        records = {model: [event(r) for r in rows] for model, rows in groups.items()}
        for a, b in COMPARISONS:
            effect = paired_events(records[a], records[b])
            bounds = effect.pop("paired_95_pp") or ["", ""]
            yield {
                **info,
                "event": field,
                "first": a,
                "second": b,
                **effect,
                "low_pp": bounds[0],
                "high_pp": bounds[1],
            }


def explain_misses(fixed, raw):
    """Why did a site fail at a given score? Rematch all outputs to check."""
    missed = [(a, b) for a, b in zip(fixed, raw, strict=True) if a["misses"]]
    return {
        "sites": len(fixed),
        "failed": len(missed),
        "recovered_all_q": sum(b["misses"] == 0 for _, b in missed),
        "blocked_by_background": sum(
            b["misses"] > 0 and b["possible"] for _, b in missed
        ),
        "no_covering_outputs": sum(not b["possible"] for _, b in missed),
        "lost_on_rematch": sum(
            not a["misses"] and b["misses"] > 0 for a, b in zip(fixed, raw, strict=True)
        ),
    }


def joint_outcomes(rows, field):
    """Distinguish a missing second peak from losing both peaks."""
    i, j, k = (np.array([r[field] for r in rows[m]]) for m in MODELS)
    return {
        "event": "both" if field == "hits" else "displayed_two",
        "sites": len(i),
        "J_only": int(((j == 2) & (i < 2) & (k < 2)).sum()),
        "I_and_K_only": int(((j < 2) & (i == 2) & (k == 2)).sum()),
        "J2_I1_K1": int(((j == 2) & (i == 1) & (k == 1)).sum()),
        "J1_I2_K2": int(((j == 1) & (i == 2) & (k == 2)).sum()),
        "all_three": int(((i == 2) & (j == 2) & (k == 2)).sum()),
        "none": int(((i < 2) & (j < 2) & (k < 2)).sum()),
    }


def panel_disagreements(case, groups):
    """On the exact one/two/one panel pattern, did the curves actually fit?"""
    visible = np.array(
        [[r["displayed"] for r in groups[m, "path_strict", SCORE]] for m in MODELS]
    ).T
    for pattern in ((1, 2, 1), (2, 1, 2)):
        selected = np.flatnonzero((visible == pattern).all(axis=1))
        for model in MODELS:
            for view in VIEWS:
                for cutoff in (*REPORT_CUTOFFS, 0.0):
                    rows = groups[model, view, cutoff]
                    hits = [rows[i]["hits"] for i in selected]
                    yield {
                        "case": case,
                        "curves_I_J_K": " ".join(map(str, pattern)),
                        "model": model,
                        "view": view,
                        "cutoff": cutoff,
                        "sites": len(hits),
                        "zero": hits.count(0),
                        "one": hits.count(1),
                        "two": hits.count(2),
                        "indices": " ".join(map(str, selected)),
                    }


def matched_controls(flags):
    """Keep the background fixed while changing the timing or the number of peaks."""
    for (model, view, family, cutoff), cases in flags.items():
        if not {"early", "late", "summed"} <= set(cases):
            continue
        early, late, single = (cases[c] for c in ("early", "late", "summed"))
        effect = paired_events(early, late)
        low, high = effect["paired_95_pp"] or ("", "")
        yield {
            "model": model,
            "view": view,
            "subset": family,
            "cutoff": cutoff,
            "sites": len(single),
            "early_and_late": effect["both"],
            "early_only": effect["first_only"],
            "late_only": effect["second_only"],
            "early_minus_late_pp": effect["delta_pp"],
            "low_pp": low,
            "high_pp": high,
            "clean_single": single.sum(),
            "early_and_clean_single": (early & single).sum(),
            "late_and_clean_single": (late & single).sum(),
        }


def planted(output, cases, references=()):
    totals, contrasts, misses, joint, panels = [], [], [], [], []
    flags = defaultdict(dict)
    backgrounds = None
    for case in cases:
        groups = defaultdict(list)
        models = MODELS
        if case in ("early", "late", "summed"):
            models += tuple(references)
        for model in models:
            for row in load_rows(output / "scenes" / f"{model}_{case}.csv"):
                groups[model, row["view"], row["cutoff"]].append(row)
        reference = [
            (r["index"], r["family"]) for r in groups[MODELS[0], VIEWS[0], SCORE]
        ]
        if not reference or [i for i, _ in reference] != list(range(len(reference))):
            raise ValueError(f"Unordered backgrounds for {case}")
        if backgrounds is not None and reference != backgrounds:
            raise ValueError(f"Different backgrounds for {case}")
        backgrounds = reference
        for view in VIEWS:
            split = defaultdict(dict)
            for model in models:
                for cutoff in CUTOFFS:
                    rows = groups[model, view, cutoff]
                    if [(r["index"], r["family"]) for r in rows] != reference:
                        raise ValueError(
                            f"Unpaired measurements for {model} {case} {view}"
                        )
                    for subset, selected in subsets(rows):
                        if not selected:
                            continue
                        split[subset, cutoff][model] = selected
                        totals.append(
                            {
                                "model": model,
                                "case": case,
                                "view": view,
                                "subset": subset,
                                "cutoff": cutoff,
                                **site_totals(selected),
                            }
                        )
            for (subset, cutoff), rows in split.items():
                if cutoff not in REPORT_CUTOFFS:
                    continue
                info = {"case": case, "view": view, "subset": subset, "cutoff": cutoff}
                contrasts.extend(paired_results(rows, info))
                for model in MODELS:
                    raw = split[subset, 0.0][model]
                    misses.append(
                        {**info, "model": model, **explain_misses(rows[model], raw)}
                    )
                    if case in ("early", "late", "summed"):
                        flags[model, view, subset, cutoff][case] = np.array(
                            [
                                r["hits"] == 2
                                if case != "summed"
                                else r["hits"] == 1 and r["extras"] == 0
                                for r in rows[model]
                            ]
                        )
                if rows[MODELS[0]][0]["gt"] == 2:
                    joint.append(info | joint_outcomes(rows, "hits"))
                    if view == "path_strict":
                        joint.append(info | joint_outcomes(rows, "displayed"))
        if groups[MODELS[0], VIEWS[0], SCORE][0]["gt"] == 2:
            panels.extend(panel_disagreements(case, groups))
    for name, rows in (
        ("sites", totals),
        ("paired", contrasts),
        ("misses", misses),
        ("joint", joint),
        ("panel_disagreements", panels),
        ("matched_controls", list(matched_controls(flags))),
    ):
        if rows:
            write_rows(output / f"{name}.csv", rows)


def ordinary(output):
    """Group ordinary pairs by their starting gap. Bootstrap entire spectra."""
    groups = defaultdict(list)
    for model in MODELS:
        for r in load_rows(output / "scenes" / f"{model}_ordinary.csv"):
            key = (r["split"], r["index"])
            for split in (
                [r["split"], "pooled"]
                if r["split"] != "calibration"
                else ["calibration"]
            ):
                group = groups[model, split, r["group"], r["view"], r["cutoff"]]
                group.append((key, r))
    totals, contrasts = [], []
    for (model, split, group, view, cutoff), values in groups.items():
        info = {"split": split, "group": group, "view": view, "cutoff": cutoff}
        counts = {}
        for key in (
            "sites",
            "targets",
            "misses",
            "extras",
            "zero",
            "one",
            "two",
            "sites_with_extras",
        ):
            counts[key] = (
                sum(row[key] for _, row in values) if values[0][1][key] != "" else ""
            )
        totals.append({"model": model, **info, **counts})
        if (
            model != MODELS[0]
            or cutoff not in REPORT_CUTOFFS
            or group in ("spectrum", "isolated")
        ):
            continue
        n = len(values)
        draws = np.random.default_rng(20704).integers(n, size=(10000, n))
        pair_counts = {}
        for name in MODELS:
            records = groups[name, split, group, view, cutoff]
            if [(k, r["sites"]) for k, r in records] != [
                (k, r["sites"]) for k, r in values
            ]:
                raise ValueError("Ordinary pairs must be evaluated on matching spectra")
            pair_counts[name] = np.asarray([(r["two"], r["sites"]) for _, r in records])
        for a, b in COMPARISONS:
            effect = paired_ratios(pair_counts[a], pair_counts[b], draws)
            low, high = effect["paired_95_pp"]
            contrasts.append(
                {
                    **info,
                    "first": a,
                    "second": b,
                    "delta_pp": effect["delta_pp"],
                    "low_pp": low,
                    "high_pp": high,
                }
            )
    write_rows(output / "ordinary.csv", totals)
    write_rows(output / "ordinary_paired.csv", contrasts)
    write_rows(output / "cutoffs.csv", list(calibrated(totals)))
    write_rows(output / "cost_changes.csv", list(cost_changes(groups)))


def cost_changes(groups):
    """Resample calibration choices and held-out cost changes separately by spectrum."""
    for model in MODELS:
        for view in VIEWS:
            # With descending thresholds, argmin chooses the higher cutoff on ties.
            grid = np.array(sorted(CUTOFFS, reverse=True))
            counts = {}
            for split in ("calibration", "pooled"):
                samples = [groups[model, split, "spectrum", view, t] for t in grid]
                keys = [key for key, _ in samples[0]]
                if not keys or any(
                    [key for key, _ in group] != keys for group in samples
                ):
                    raise ValueError(f"Unpaired spectra for {model} {view} {split}")
                counts[split] = np.array(
                    [
                        [(r["misses"], r["extras"]) for _, r in group]
                        for group in samples
                    ]
                )
            rng = np.random.default_rng(20704)
            nc, nt = (counts[s].shape[1] for s in ("calibration", "pooled"))
            train = rng.integers(nc, size=(10000, nc))
            test = rng.integers(nt, size=(10000, nt))
            for weight in (1, 0.5, 0.25):
                calibration = counts["calibration"] @ [1, weight]
                choice = calibration.sum(axis=1).argmin()
                choices = calibration[:, train].sum(axis=2).argmin(axis=0)
                costs = counts["pooled"] @ [1, weight]
                gain = costs[grid == SCORE][0] - costs[choice]
                lo, hi = np.percentile(gain[test].mean(axis=1), [2.5, 97.5])
                yield {
                    "model": model,
                    "view": view,
                    "extra_cost": weight,
                    "cutoff": grid[choice],
                    "calibration_agreement": (choices == choice).mean(),
                    "test_spectra": nt,
                    "lower_cost": (gain > 0).sum(),
                    "same_cost": (gain == 0).sum(),
                    "higher_cost": (gain < 0).sum(),
                    "mean_saving": gain.mean(),
                    "low": lo,
                    "high": hi,
                }


def choose_cutoff(rows, weight):
    """Minimize misses plus a fractional cost per extra. Break ties upward."""
    return min(rows, key=lambda x: (x["misses"] + weight * x["extras"], -x["cutoff"]))[
        "cutoff"
    ]


def calibrated(totals):
    """Choose cutoffs on ordinary calibration spectra only. Prefer higher cutoffs on ties."""
    rows = {
        (r["model"], r["view"], r["split"], r["cutoff"]): r
        for r in totals
        if r["group"] == "spectrum"
    }
    for model in MODELS:
        for view in VIEWS:
            calibration = [rows[model, view, "calibration", t] for t in CUTOFFS]
            for weight in (1, 0.5, 0.25):
                chosen = choose_cutoff(calibration, weight)
                for split in ("calibration", "test", "shifted", "pooled"):
                    for rule, t in (("fixed", SCORE), ("calibrated", chosen)):
                        row = rows[model, view, split, t]
                        misses = row["misses"] / row["sites"]
                        extras = row["extras"] / row["sites"]
                        yield {
                            "model": model,
                            "view": view,
                            "extra_cost": weight,
                            "rule": rule,
                            "cutoff": t,
                            "split": split,
                            "spectra": row["sites"],
                            "misses_per_spectrum": misses,
                            "extras_per_spectrum": extras,
                            "cost_per_spectrum": misses + weight * extras,
                        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument(
        "--references",
        nargs="+",
        default=(),
        choices=("M04C", "M04G", "M04H"),
        help="Also include stride-8 counts for early, late and stationary single controls",
    )
    args = parser.parse_args()
    planted(args.output, args.cases, args.references)
    ordinary(args.output)
