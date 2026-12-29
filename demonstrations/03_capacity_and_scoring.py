"""Replay the 200-peak hotspot benchmark on CPU and compare selection rules."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from milestone02.density_benchmark import EVAL_SPLITS, FrozenDensityBenchmark, sha256
from milestone02.evaluation import FP_BUDGET, assign, calibrate, pairwise_cost
from milestone03.compare import common_motion
from milestone03.evaluation import prediction
from milestone03.metrics import (
    SCORE,
    TOLERANCES,
    fraction,
    start_errors,
    summarize_motion,
)
from milestone03.model import build_detector

MODELS = ("M03A", "M03B", "M03C")
COUNTS = (50, 75, 100, 125, 150, 160, 170, 180, 190, 200, 210, 224, 240, 256)
BUDGETS = (0.5, 1, 2, 5, 10, 20, 30, 50, 80)


@torch.inference_mode()
def replay(batch, output, checkpoint="last.pt"):
    """Run each full detector once per spectrum and keep all output paths."""
    torch.set_num_threads(2)
    config = json.loads((batch / "M03A/run.json").read_text())["config"]
    benchmark = FrozenDensityBenchmark(config)
    benchmark.scenes = [
        s for s in benchmark.scenes if s["count"] == 200 and s["layout"] == "hotspots"
    ]
    sources = {name: batch / name / checkpoint for name in MODELS}
    sources["M02"] = Path(config["init_checkpoint"])
    if sha256(sources["M02"]) != config["init_sha256"]:
        raise ValueError("The starting checkpoint has changed")
    output.mkdir(parents=True, exist_ok=True)
    for name, path in sources.items():
        source = torch.load(path, map_location="cpu", weights_only=True)
        settings = {"slots_per_token": 1, **source["settings"], "device": "cpu"}
        if settings["eval_data_sha256"] != benchmark.digest:
            raise ValueError(f"{name} used a different benchmark")
        model, _, _ = build_detector(settings)
        model.load_state_dict(source["model"])
        model.eval()
        digest = sha256(path)
        for split in EVAL_SPLITS:
            records = [
                prediction(model, settings, sample)[1]
                for _, sample in benchmark.samples(split, paired=False)
            ]
            arrays = {
                key: np.stack([getattr(r, key) for r in records])
                for key in ("paths", "scores", "proposals", "truth", "box_centers")
            }
            for key in ("region", "box_cell_occupancy", "slot", "token"):
                if key in records[0].metadata:
                    arrays[key] = np.stack([r.metadata[key] for r in records])
            np.savez_compressed(
                output / f"{name}_{split}.npz",
                **arrays,
                epoch=source["epoch"],
                checkpoint_sha256=digest,
                benchmark_sha256=benchmark.digest,
            )
            print(
                f"{name} epoch {source['epoch']} · {split} · {len(records)} spectra",
                flush=True,
            )
        del model, source


def load_predictions(output, name, split):
    with np.load(output / f"{name}_{split}.npz") as data:
        return dict(data)


def check_predictions(batch, output, checkpoint):
    """Make sure cached predictions are paired and come from the requested weights."""
    config = json.loads((batch / "M03A/run.json").read_text())["config"]
    for name in (*MODELS, "M02"):
        digest = (
            config["init_sha256"]
            if name == "M02"
            else sha256(batch / name / checkpoint)
        )
        for split in EVAL_SPLITS:
            data = load_predictions(output, name, split)
            if (
                data["checkpoint_sha256"] != digest
                or data["benchmark_sha256"] != config["eval_data_sha256"]
            ):
                raise ValueError(
                    f"{name} {split} cache is stale. Rerun without --cached."
                )
            reference = load_predictions(output, "M03A", split)
            for key in ("truth", "region", "box_cell_occupancy"):
                np.testing.assert_array_equal(data[key], reference[key])


def thresholds(data, tolerance):
    """Choose one cutoff per budget, using the original global calibration rule."""
    records = [
        SimpleNamespace(paths=p, scores=s, truth=t)
        for p, s, t in zip(data["paths"], data["scores"], data["truth"])
    ]
    return {f"fp_{b}": calibrate(records, b, tolerance)[0] for b in BUDGETS}


def selections(scores, cutoffs):
    """Sort by decoder confidence after running the model at its trained query count."""
    yield "all", slice(None)
    yield "score_0.5", scores >= SCORE
    order = np.argsort(-scores, kind="stable")
    for k in COUNTS:
        yield f"top_{k}", order[:k]
    for key, threshold in cutoffs.items():
        yield key, scores >= threshold


def compare_selections(data, tolerance, cutoffs):
    """Reassign the full spectrum for every selection before counting hotspot hits."""
    totals = {}
    inside = data["region"]
    crowded = inside & (data["box_cell_occupancy"] >= 3)
    requires_motion = inside & (
        np.ptp(data["truth"], axis=2) > 2 * np.asarray(tolerance)
    ).any(axis=2)
    for i, truth in enumerate(data["truth"]):
        scores = data["scores"][i]
        cost, valid = pairwise_cost(data["paths"][i], truth, tolerance)
        for key, keep in selections(scores, cutoffs):
            _, targets = assign(cost[keep], valid[keep])
            # Extra candidates with a valid edge that lose the one-to-one assignment.
            duplicates = valid[keep].any(axis=1).sum() - len(targets)
            totals.setdefault(key, []).append(
                (
                    inside[i, targets].sum(),
                    len(scores[keep]),
                    len(targets),
                    duplicates,
                    crowded[i, targets].sum(),
                    requires_motion[i, targets].sum(),
                )
            )
    report = {}
    for key, rows in totals.items():
        hits, kept, matched, duplicates, dense, moving = np.array(rows).T
        report[key] = {
            "inside_recall": float(hits.sum() / inside.sum()),
            "inside_hits_by_spectrum": hits.tolist(),
            "predictions": float(kept.mean()),
            "fp_per_spectrum": float((kept - matched).mean()),
            "duplicates_per_spectrum": float(duplicates.mean()),
            "three_plus_in_cell_recall": fraction(dense.sum(), crowded.sum()),
            "motion_required_recall": fraction(moving.sum(), requires_motion.sum()),
        }
    return report


def paired_differences(rows, targets, pairs=None):
    """Resample the same spectra for both models, holding fitted cutoffs fixed."""
    ids = np.random.default_rng(20702).integers(
        len(targets), size=(10000, len(targets))
    )
    denominators = targets[ids].sum(axis=1)
    comparisons = {}
    if pairs is None:
        pairs = (("M03B", "M03C"), ("M03B", "M03A"), ("M03C", "M03A"))
    for first, second in pairs:
        diffs = {}
        for key in rows[first]:
            delta = (
                np.array(rows[first][key]["inside_hits_by_spectrum"])
                - rows[second][key]["inside_hits_by_spectrum"]
            )
            values = 100 * delta[ids].sum(axis=1) / denominators
            diffs[key] = {
                "difference_pp": float(100 * delta.sum() / targets.sum()),
                "interval_95_pp": np.percentile(values, [2.5, 97.5]).tolist(),
            }
        comparisons[f"{first}_minus_{second}"] = diffs
    return comparisons


def resampled_cutoffs(data, tolerance, ids):
    """Recalibrate the 0.5 FP rule for each bootstrap draw of calibration spectra."""
    allowed = int(FP_BUDGET * ids.shape[1])
    mistakes = []
    for scores, paths, truth in zip(data["scores"], data["paths"], data["truth"]):
        order = np.argsort(-scores)
        cost, valid = pairwise_cost(paths[order], truth, tolerance)
        # Adding a query either increases the number of matches by one or
        # adds one false positive. Rematch to allow reassignment of earlier hits.
        fp_scores = []
        for k, index in enumerate(order, 1):
            _, targets = assign(cost[:k], valid[:k])
            if k - len(targets) > len(fp_scores):
                fp_scores.append(scores[index])
            if len(fp_scores) > allowed:
                break
        # A spectrum may have fewer mistakes than the whole split can afford.
        mistakes.append(fp_scores + [-np.inf] * (allowed + 1 - len(fp_scores)))

    # With 32 spectra, exclude the 17th false positive and any tied scores.
    # The original calibrator takes the next higher score present in the draw.
    ranked = -np.asarray(mistakes)[ids].reshape(len(ids), -1)
    boundary = -np.partition(ranked, allowed, axis=1)[:, allowed]
    next_scores = []
    for scores in data["scores"]:
        ascending = np.sort(scores)
        idx = np.searchsorted(ascending, boundary, side="right")
        next_scores.append(np.append(ascending, 2.0)[idx])
    return np.array(next_scores)[ids, np.arange(len(ids))[:, None]].min(axis=1)


def budget_uncertainty(output, gate, calibration):
    """Resample calibration and evaluation independently, pairing models within each."""
    rng = np.random.default_rng(20261221)
    n = len(load_predictions(output, "M03A", "calibration")["truth"])
    draws = rng.integers(n, size=(10000, n))
    cal_ids = np.vstack((np.arange(n), draws))
    test_ids = {
        split: rng.integers(n, size=draws.shape) for split in ("test", "shifted")
    }
    scores = {split: {} for split in test_ids}
    tolerance = TOLERANCES[gate]
    for name in (*MODELS, "M02"):
        data = load_predictions(output, name, "calibration")
        thresholds = resampled_cutoffs(data, tolerance, cal_ids)
        assert thresholds[0] == calibration[name][gate]["fp_0.5"]
        cutoffs, choices = np.unique(thresholds[1:], return_inverse=True)
        for split, ids in test_ids.items():
            data = load_predictions(output, name, split)
            counts = []
            for i, truth in enumerate(data["truth"]):
                cost, valid = pairwise_cost(data["paths"][i], truth, tolerance)
                pairs = []
                for cutoff in cutoffs:
                    keep = data["scores"][i] >= cutoff
                    _, hits = assign(cost[keep], valid[keep])
                    pairs.append(
                        (data["region"][i, hits].sum(), keep.sum() - len(hits))
                    )
                counts.append(pairs)
            hits, fp = np.array(counts)[ids, choices[:, None]].sum(axis=1).T
            totals = data["region"].sum(axis=1)[ids].sum(axis=1)
            scores[split][name] = {
                "recall_pct": 100 * hits / totals,
                "fp_per_spectrum": fp / n,
            }
    for rows in scores.values():
        rows["M03B_minus_M03C"] = {
            "difference_pp": rows["M03B"]["recall_pct"] - rows["M03C"]["recall_pct"]
        }
        for row in rows.values():
            for key, values in row.items():
                row[key] = np.percentile(values, [2.5, 97.5]).tolist()
    return scores


def top_200_motion(output, split):
    """Match starts after keeping exactly 200 paths, then compare the same peaks."""
    errors = {}
    for name in MODELS:
        data = load_predictions(output, name, split)
        records = []
        for i, scores in enumerate(data["scores"]):
            keep = np.argsort(-scores, kind="stable")[:200]
            # start_errors normally applies a score cutoff. Keep this entire subset.
            records.append(
                SimpleNamespace(
                    paths=data["paths"][i, keep],
                    scores=np.ones(len(keep)),
                    truth=data["truth"][i],
                    metadata={"region": data["region"][i]},
                )
            )
        errors[name], moving, inside = start_errors(records)
    common = (
        inside
        & np.isfinite(errors["M03B"][:, 0, 0])
        & np.isfinite(errors["M03C"][:, 0, 0])
    )
    return {
        "own": {
            name: summarize_motion(e, moving, inside) for name, e in errors.items()
        },
        "shared_BC": {
            name: summarize_motion(errors[name], moving, common)
            for name in ("M03B", "M03C")
        },
    }


def analyze(output):
    result = {"models": {}, "calibration": {}, "test": {}, "shifted": {}}
    for name in (*MODELS, "M02"):
        data = load_predictions(output, name, "calibration")
        result["models"][name] = {
            "epoch": int(data["epoch"]),
            "checkpoint_sha256": str(data["checkpoint_sha256"]),
            "benchmark_sha256": str(data["benchmark_sha256"]),
        }
        result["calibration"][name] = {}
        for gate, tolerance in TOLERANCES.items():
            cutoffs = thresholds(data, tolerance)
            result["calibration"][name][gate] = cutoffs
            for split in ("test", "shifted"):
                samples = load_predictions(output, name, split)
                result[split].setdefault(gate, {})[name] = compare_selections(
                    samples, tolerance, cutoffs
                )
            print(f"Finished {name} · {gate}", flush=True)

    for split in ("test", "shifted"):
        ref = load_predictions(output, "M03A", split)
        targets = ref["region"].sum(axis=1)
        result[split]["targets_by_spectrum"] = targets.tolist()
        result[split]["top_200_motion"] = top_200_motion(output, split)
        for gate in TOLERANCES:
            rows = result[split][gate]
            rows["paired"] = paired_differences(rows, targets)
    return result


def plot(result, output, split):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    colors = {"M02": "#91969d", "M03A": "#4c6295", "M03B": "#007567", "M03C": "#ce6417"}
    labels = {
        "M02": "M02 starting model",
        "M03A": "A · 1 slot, 256 queries",
        "M03B": "B · 4 slots, 256 queries",
        "M03C": "C · 1 slot, 384 queries",
    }
    counts = [k for k in COUNTS if k >= 125]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.subplots_adjust(
        left=0.085, right=0.97, top=0.84, bottom=0.125, hspace=0.45, wspace=0.20
    )
    for col, gate in enumerate(("loose", "strict")):
        top, bottom = axes[:, col]
        top.axvline(200, color="#aab4bb", zorder=0)
        bottom.axvline(FP_BUDGET, color="#aab4bb", zorder=0)
        for name, color in colors.items():
            rows = result[split][gate][name]
            style = "--" if name == "M02" else "-"
            y = [rows[f"top_{k}"]["inside_recall"] for k in counts]
            top.plot(counts, y, style, lw=2.2, color=color, label=labels[name])
            top.scatter(
                200, rows["top_200"]["inside_recall"], color=color, zorder=4, s=35
            )
            fp = [rows[f"fp_{b}"]["fp_per_spectrum"] for b in BUDGETS]
            recall = [rows[f"fp_{b}"]["inside_recall"] for b in BUDGETS]
            bottom.plot(fp, recall, style, lw=1.8, marker="o", ms=4, color=color)
        top.set(
            title=f"{gate.capitalize()} gate · ranked predictions",
            xlabel="Highest-scoring paths kept per spectrum",
            xticks=[125, 150, 175, 200, 225, 256],
        )
        top.yaxis.set_major_locator(MultipleLocator(0.05 if gate == "loose" else 0.03))
        bottom.set(
            title=f"{gate.capitalize()} gate · calibrated thresholds",
            xlabel="False positives per spectrum (log scale)",
            xscale="log",
            ylim=(0, 0.90 if gate == "loose" else 0.50),
        )
        ticks = [0.5, 1, 2, 5, 10, 20, 50, 80]
        bottom.set_xticks(ticks, [str(x) for x in ticks])
        for ax in (top, bottom):
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.22)
            if col == 0:
                ax.set_ylabel("Recall inside hotspots")
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncols=4,
        frameon=False,
    )
    epochs = [result["models"][n]["epoch"] for n in MODELS]
    selection = (
        f"epoch {epochs[0]}"
        if len(set(epochs)) == 1
        else "validation-selected checkpoints"
    )
    fig.suptitle(
        f"200 peaks · {split} spectra · {selection}",
        y=0.978,
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.5,
        0.033,
        "Vertical lines mark 200 retained paths and the 0.5 FP target. Bottom panels show observed rates after calibration.",
        ha="center",
        color="#3e5264",
    )
    fig.savefig(output / f"{split}_scoring.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument(
        "--best", action="store_true", help="Use the strict-validation winners"
    )
    parser.add_argument(
        "--cached", action="store_true", help="Reuse saved CPU predictions"
    )
    args = parser.parse_args()
    output = args.batch / "analysis" / ("capacity_best" if args.best else "capacity")
    checkpoint = "best.pt" if args.best else "last.pt"
    if not args.cached:
        replay(args.batch, output, checkpoint)
    check_predictions(args.batch, output, checkpoint)
    result = analyze(output)
    if not args.best:
        # The trainer saved start matches for the final epoch only.
        result["saved_motion_BC"] = {
            split: common_motion(args.batch, ["M03B", "M03C"], split)
            for split in ("test", "shifted")
        }
    (output / "scoring.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for gate in TOLERANCES:
        intervals = budget_uncertainty(output, gate, result["calibration"])
        (output / f"{gate}_bootstrap.json").write_text(
            json.dumps(intervals, indent=2, allow_nan=False) + "\n"
        )
    for split in ("test", "shifted"):
        plot(result, output, split)
    print(f"Saved results in {output}")


if __name__ == "__main__":
    main()
