"""Find which strict paths the final detector misses on frozen hotspot spectra."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from milestone02.data import PATCH_SIZE
from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.evaluation import FP_BUDGET, assign, calibrate, pairwise_cost
from milestone02.realistic_density import CROP_SIZE, STRICT_XY, infer
from milestone03.evaluation import prediction
from milestone03.metrics import SCORE, path_metrics
from milestone03.model import load_detector
from trajectory_acquisition import FRACTIONS

SPLITS = ("validation", "test", "shifted")


@torch.inference_mode()
def replay(checkpoint, output, splits=("calibration", *SPLITS)):
    """Translate the whole input, including noise. Undo the translation on predictions."""
    torch.set_num_threads(2)
    model, config = load_detector(checkpoint, device="cpu")
    benchmark = FrozenDensityBenchmark(config)
    benchmark.scenes = [
        s for s in benchmark.scenes if s["count"] == 200 and s["layout"] == "hotspots"
    ]
    half = PATCH_SIZE // 2
    digest = sha256(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    for split in splits:
        rows = []
        for _, sample in benchmark.samples(split, paired=False):
            images, truth, _, inside, nearest = sample
            if truth.min() < half or truth.max() >= CROP_SIZE - half:
                raise ValueError("A target would cross the image boundary")
            _, record = prediction(model, config, sample)
            row = {
                "paths": record.paths,
                "scores": record.scores,
                "truth": truth,
                "inside": inside,
                "occupancy": record.metadata["box_cell_occupancy"],
                "nearest": nearest,
            }
            for name, shift in (("plus", half), ("minus", -half)):
                moved = np.roll(images, (shift, shift), axis=(-2, -1))
                paths, scores, _ = infer(model, "A", moved)
                row[name] = paths - shift
                row[name + "_scores"] = scores
            rows.append(row)
        arrays = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
        np.savez_compressed(
            output / f"{split}.npz",
            **arrays,
            checkpoint_sha256=digest,
            benchmark_sha256=benchmark.digest,
        )
        print(f"Replayed {len(rows)} {split} spectra on CPU", flush=True)


def matches(paths, truth):
    """Keep assignment global even when we report only targets inside hotspots."""
    hit = np.zeros(len(truth), dtype=bool)
    _, targets = assign(*pairwise_cost(paths, truth, STRICT_XY))
    hit[targets] = True
    return hit


def diagnose(paths, scores, truth):
    """Distinguish assignment and score effects from missing coordinates."""
    keep = scores >= SCORE
    selected = paths[keep]
    hits = matches(selected, truth)
    delta = (paths[:, None] - truth[None, :]) / np.asarray(STRICT_XY)
    valid_time = (np.abs(delta) <= 1).all(axis=-1)
    valid = valid_time.all(axis=-1)
    scored = valid[keep].any(axis=0)
    available = valid.any(axis=0)
    prefix = valid_time[:, :, :-1].all(axis=-1)
    first_five = prefix.any(axis=0)
    first = valid_time[:, :, 0].any(axis=0)

    # These six outcomes partition the targets. Only the first counts as a hit.
    outcomes = {
        "matched": hits,
        "lost_assignment": scored & ~hits,
        "only_below_cutoff": available & ~scored,
        "fails_at_last": first_five & ~available,
        "fails_earlier": first & ~first_five,
        "no_start": ~first,
    }
    if not (np.sum(list(outcomes.values()), axis=0) == 1).all():
        raise ValueError("The strict miss categories must partition the targets")

    # Oracle diagnostic. The same shift on an axis must work at all six times.
    # Allow up to 0.5 reference px (one third of the strict tolerance) per axis.
    low, high = delta.min(axis=2), delta.max(axis=2)
    shiftable = ((high - low <= 2) & (low >= -4 / 3) & (high <= 4 / 3)).all(axis=-1)
    extra = {
        "all_queries": matches(paths, truth),
        "any_valid_query": available,
        "any_valid_after_small_shift": shiftable.any(axis=0),
        "last_failure_shiftable": outcomes["fails_at_last"]
        & (prefix & shiftable).any(axis=0),
        "start_scored": matches(selected[:, :1], truth[:, :1]),
    }
    for k in range(2, len(FRACTIONS)):
        extra[f"through_{k}"] = matches(selected[:, :k], truth[:, :k])
    return outcomes, extra


def compare_grids(row):
    """Compare two views separated by half a cell or a full cell."""
    truth = row["truth"]
    views = {
        "original": (row["paths"], row["scores"]),
        "plus": (row["plus"], row["plus_scores"]),
        "minus": (row["minus"], row["minus_scores"]),
    }
    results = {}
    for label, names in (
        ("full_cell", ("minus", "plus")),
        ("half_cell", ("original", "plus")),
    ):
        # Both two-view pools keep half the fixed budget from each view.
        n = len(row["paths"]) // len(names)
        paths = np.concatenate([views[key][0] for key in names])
        capped = np.concatenate(
            [
                views[key][0][np.argsort(-views[key][1], kind="stable")[:n]]
                for key in names
            ]
        )
        results[label + "_all"] = matches(paths, truth)
        results[label + "_capped"] = matches(capped, truth)
    return results


def cell_switch(row, matched, all_queries):
    """Follow a peak when translating the grid changes whether it shares a cell."""
    truth = row["truth"]
    centers = (truth.max(axis=1) + truth.min(axis=1)) / 2
    cells = np.floor((centers + PATCH_SIZE // 2) / PATCH_SIZE)
    _, index, n = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    alone = row["occupancy"] == 1
    changed = row["inside"] & (alone != (n[index] == 1))
    plus = row["plus"]
    counts = {"targets": int(changed.sum())}
    for key, original, shifted in (
        ("scored", matched, matches(plus[row["plus_scores"] >= SCORE], truth)),
        ("all", all_queries, matches(plus, truth)),
    ):
        counts[key + "_alone"] = int(np.where(alone, original, shifted)[changed].sum())
        counts[key + "_shared"] = int(np.where(alone, shifted, original)[changed].sum())
    return counts


def scene_counts(row):
    outcomes, extra = diagnose(row["paths"], row["scores"], row["truth"])
    inside = row["inside"]
    occupancy = row["occupancy"]
    span = np.ptp(row["truth"], axis=1)
    groups = {
        "inside": inside,
        "one_in_cell": inside & (occupancy == 1),
        "two_in_cell": inside & (occupancy == 2),
        "three_plus_in_cell": inside & (occupancy >= 3),
        "stationary": inside & (span == 0).all(axis=1),
        "requires_motion": inside & (span > 2 * np.asarray(STRICT_XY)).any(axis=1),
        "within_one_linewidth": inside & (row["nearest"] < 1),
        "at_least_two_linewidths": inside & (row["nearest"] >= 2),
    }
    fields = outcomes | extra | compare_grids(row)
    result = {}
    for name, mask in groups.items():
        counts = {key: int((values & mask).sum()) for key, values in fields.items()}
        result[name] = {"targets": int(mask.sum()), **counts}
    result["cell_switch"] = cell_switch(row, outcomes["matched"], extra["all_queries"])
    return result


def summarize(data):
    rows = [
        scene_counts({key: arr[i] for key, arr in data.items() if arr.ndim})
        for i in range(len(data["truth"]))
    ]
    totals = {
        name: {key: sum(r[name][key] for r in rows) for key in fields}
        for name, fields in rows[0].items()
    }
    return {"totals": totals, "spectra": [r["inside"] for r in rows]}


def merge_views(left, right):
    """Pair agreeing predictions once, keeping the stronger score for each pair."""
    p, s = left
    q, t = right
    i, j = assign(*pairwise_cost(p, q, STRICT_XY))
    # Confidence-weighted coordinates. Keep unpaired candidates from both views.
    weights = s[i] + t[j]
    fraction = np.divide(
        t[j], weights, out=np.full_like(weights, 0.5), where=weights > 0
    )
    paths = p[i] + fraction[:, None, None] * (q[j] - p[i])
    return (
        np.concatenate([paths, np.delete(p, i, axis=0), np.delete(q, j, axis=0)]),
        np.concatenate([np.maximum(s[i], t[j]), np.delete(s, i), np.delete(t, j)]),
    )


def view_records(data):
    """Apply the same selection rule to both two-view experiments, without labels."""
    records = {
        key: []
        for key in ("single", "full_pool", "half_pool", "full_merge", "half_merge")
    }
    for i, truth in enumerate(data["truth"]):
        original = data["paths"][i], data["scores"][i]
        plus = data["plus"][i], data["plus_scores"][i]
        minus = data["minus"][i], data["minus_scores"][i]
        candidates = {"single": original}
        for label, other in (("full", minus), ("half", original)):
            candidates[label + "_pool"] = tuple(
                np.concatenate(pair) for pair in zip(other, plus)
            )
            candidates[label + "_merge"] = merge_views(other, plus)
        for name, (paths, scores) in candidates.items():
            records[name].append(
                SimpleNamespace(
                    paths=paths,
                    scores=scores,
                    truth=truth,
                    metadata={"region": data["inside"][i]},
                )
            )
    return records


def paired_gain(records, cutoffs):
    """Bootstrap whole spectra with the calibration cutoffs held fixed."""
    counts = {}
    for name in ("single", "half_merge", "full_merge"):
        threshold = cutoffs[name]["fp_60"]
        counts[name] = np.array(
            [
                (
                    matches(r.paths[r.scores >= threshold], r.truth)
                    & r.metadata["region"]
                ).sum()
                for r in records[name]
            ]
        )
    n = len(records["single"])
    targets = np.array([r.metadata["region"].sum() for r in records["single"]])
    ids = np.random.default_rng(20261221).integers(n, size=(10000, n))
    result = {}
    for other in ("single", "full_merge"):
        diff = counts["half_merge"] - counts[other]
        change = 100 * diff[ids].sum(axis=1) / targets[ids].sum(axis=1)
        result[f"half_merge_minus_{other}"] = {
            "difference_pp": float(100 * diff.sum() / targets.sum()),
            "interval_95_pp": np.percentile(change, [2.5, 97.5]).tolist(),
        }
    return result


def evaluate_scores(data):
    """Fit thresholds only on calibration, including the original low FP target."""
    cal = view_records(data["calibration"])
    cutoffs = {}
    for name, rows in cal.items():
        cutoffs[name] = {"score_0.5": SCORE}
        for budget in (FP_BUDGET, 20, 60):
            cutoff, _ = calibrate(rows, budget, STRICT_XY)
            cutoffs[name][f"fp_{budget}"] = cutoff
    result = {"cutoffs": cutoffs, "paired_fp_60": {}}
    for split in SPLITS:
        result[split] = {}
        records = view_records(data[split])
        result["paired_fp_60"][split] = paired_gain(records, cutoffs)
        for name, rows in records.items():
            result[split][name] = {
                key: path_metrics(rows, cutoff, STRICT_XY)
                for key, cutoff in cutoffs[name].items()
            }
    return result


def analyze(batch, variant, cached):
    checkpoint = batch / variant / "last.pt"
    output = batch / "analysis" / "strict" / variant
    config = json.loads((batch / variant / "run.json").read_text())["config"]
    if not cached:
        replay(checkpoint, output)
    digest = sha256(checkpoint)
    data = {}
    for split in ("calibration", *SPLITS):
        with np.load(output / f"{split}.npz") as source:
            if (
                source["checkpoint_sha256"] != digest
                or source["benchmark_sha256"] != config["eval_data_sha256"]
            ):
                raise ValueError(
                    f"{split} predictions are stale. Run without --cached."
                )
            data[split] = dict(source)
    counts = {split: summarize(data[split]) for split in SPLITS}
    scores = evaluate_scores(data)
    report = {
        "variant": variant,
        "epoch": config["epochs"],
        "checkpoint_sha256": digest,
        "benchmark_sha256": config["eval_data_sha256"],
        "score_threshold": SCORE,
        "tolerance_xy": STRICT_XY,
        "fractions": FRACTIONS,
        "counts": counts,
        "scores": scores,
    }
    (output / "strict_recall.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report, output


def plot(report, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(
        left=0.085, right=0.97, bottom=0.125, top=0.87, wspace=0.44, hspace=0.45
    )
    (time, misses), (cells, views) = axes
    colors = ("#4c6295", "#007567", "#c55c17")
    counts = report["counts"]
    keys = [
        "start_scored",
        "through_2",
        "through_3",
        "through_4",
        "through_5",
        "matched",
    ]
    for split, label, color in zip(
        SPLITS, ("Validation", "Test", "Sine bends"), colors
    ):
        row = counts[split]["totals"]["inside"]
        time.plot(
            [row[k] / row["targets"] for k in keys], "o-", color=color, label=label
        )
    time.set_xticks(range(len(FRACTIONS)), [f"{u:g}" for u in FRACTIONS])
    time.set(
        title="All points through each time · score ≥ 0.5",
        xlabel="Last time required",
        ylabel="Strict hotspot recall",
        ylim=(0.35, 0.75),
    )
    time.legend(loc="lower left", frameon=False, fontsize=9)

    val = counts["validation"]["totals"]["inside"]
    failures = {
        "No start": "no_start",
        "Lost before endpoint": "fails_earlier",
        "Endpoint only": "fails_at_last",
        "Below score cutoff": "only_below_cutoff",
        "Lost in assignment": "lost_assignment",
    }
    bars = misses.barh(
        list(failures),
        [val[k] for k in failures.values()],
        color=colors[0],
        height=0.65,
    )
    misses.bar_label(bars, padding=4)
    misses.invert_yaxis()
    misses.margins(x=0.16)
    misses.set(
        title=f"Validation · {val['targets'] - val['matched']} strict misses",
        xlabel="Hotspot targets",
    )

    test = counts["test"]["totals"]
    groups = [test[k] for k in ("one_in_cell", "two_in_cell", "three_plus_in_cell")]
    x = np.arange(3)
    for dx, key, label, color in (
        (-0.18, "start_scored", "Start", "#7190b1"),
        (0.18, "matched", "All six", colors[1]),
    ):
        y = [r[key] / r["targets"] for r in groups]
        bars = cells.bar(x + dx, y, 0.36, label=label, color=color)
        cells.bar_label(bars, labels=[f"{v:.1%}" for v in y], fontsize=9, padding=3)
    cells.set(
        title="Test · crowding at score ≥ 0.5",
        xlabel="True box centers per cell",
        ylabel="Strict hotspot recall",
        ylim=(0, 1.15),
    )
    cells.set_xticks(x, ["1", "2", "3 or more"])
    cells.legend(frameon=False, ncols=2, loc="upper right", fontsize=9)

    for dx, split, label, color in (
        (-0.18, "test", "Test", colors[1]),
        (0.18, "shifted", "Sine bends", colors[2]),
    ):
        y = [
            report["scores"][split][k]["fp_60"]["inside_recall"]
            for k in ("single", "full_merge", "half_merge")
        ]
        bars = views.bar(x + dx, y, 0.36, color=color, label=label)
        views.bar_label(bars, labels=[f"{v:.1%}" for v in y], fontsize=9, padding=3)
    views.set_xticks(x, ["Single view", "16 px apart", "8 px apart"])
    views.set(
        title="Two-view merge · calibrated to 60 FP per spectrum",
        xlabel="Separation along both axes",
        ylim=(0, 0.66),
    )
    views.legend(frameon=False, ncols=2, fontsize=9, loc="upper left")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is misses else "y", alpha=0.2)
        ax.set_axisbelow(True)
        if ax is not misses:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.suptitle(
        f"{report['variant']} · strict recall inside hotspots · epoch {report['epoch']}",
        fontsize=17,
        weight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.028,
        "The 60 FP comparison approximates the single view at score 0.5. The milestone target is 0.5 FP per spectrum.",
        ha="center",
        color="#3e5264",
    )
    fig.savefig(output / "strict_recall.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--variant", choices=("M03A", "M03B", "M03C"), default="M03B")
    parser.add_argument(
        "--cached", action="store_true", help="Reuse saved CPU predictions"
    )
    args = parser.parse_args()
    report, output = analyze(args.batch, args.variant, args.cached)
    plot(report, output)
    print(f"Saved results in {output}")
