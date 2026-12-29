"""Compare saved B, E and F logs through their last common validation epoch."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np


def measurements(report):
    """All 256 winners are counted before applying the 0.5 path score cutoff."""
    slots = report["slots"]
    scored = slots["scored_paths"]
    unfiltered = slots["all_paths"]
    histogram = scored["tokens_by_distinct_matches_0_to_4"]
    all_histogram = unfiltered["tokens_by_distinct_matches_0_to_4"]
    winners = sum(slots["selected_per_slot"])
    spectra = winners / 256
    extra = winners - sum(histogram)

    def extra_match_fraction(counts):
        # A token matching three distinct targets contributes two extra matches.
        matches = sum((k - 1) * counts[k] for k in range(2, len(counts)))
        return matches / extra if extra else None

    return {
        "strict_recall": report["strict"]["inside_recall"],
        "strict_recall_all": report.get("all_query_recall_strict"),
        "proposal_coverage": report["proposal_coverage"],
        "loose_recall": report["loose"]["inside_recall"],
        "loose_recall_all": report["all_query_recall_loose"],
        "loose_fp_per_spectrum": report["loose"]["fp_per_spectrum"],
        "paths_kept_per_spectrum": sum(scored["matched_per_slot"]) / spectra
        + report["loose"]["fp_per_spectrum"],
        "extra_pairs_per_spectrum": extra / spectra,
        "extra_matches_per_extra_pair_all": extra_match_fraction(all_histogram),
        "extra_matches_per_extra_pair_scored": extra_match_fraction(histogram),
        "tokens_with_multiple_matches_all_per_spectrum": sum(all_histogram[2:])
        / spectra,
        "tokens_with_multiple_matches_per_spectrum": sum(histogram[2:]) / spectra,
        "sibling_duplicates_all_per_spectrum": unfiltered["duplicates_from_same_token"]
        / spectra,
        "sibling_duplicates_per_spectrum": scored["duplicates_from_same_token"]
        / spectra,
        "selected_per_slot": slots["selected_per_slot"],
        "matched_per_slot": scored["matched_per_slot"],
    }


def compare(original, followup, *, include_f=True):
    paths = {"M03B": original / "M03B", "M03E": followup / "M03E"}
    if include_f and (followup / "M03F/history.json").exists():
        paths["M03F"] = followup / "M03F"
    histories = {}
    for name, path in paths.items():
        config = json.loads((path / "run.json").read_text())["config"]
        keys = (
            "init_sha256",
            "eval_data_sha256",
            "metric_id",
            "smoke",
            "model_seed",
            "scene_seed",
            "train_data_id",
            "first_train_index",
            "samples_per_epoch",
            "train_peak_counts",
            "keypoint_loss_weight",
            "learning_rate",
            "batch_size",
            "queries",
            "slots_per_token",
        )
        if name == "M03B":
            reference = config
        if config["variant"] != name or any(config[k] != reference[k] for k in keys):
            raise ValueError(f"{path} does not match the B comparison settings")
        histories[name] = json.loads((path / "history.json").read_text())

    epoch = min(rows[-1]["epoch"] for rows in histories.values())
    report = {
        "epoch": epoch,
        "smoke": reference["smoke"],
        "benchmark_sha256": reference["eval_data_sha256"],
        "runs": {},
    }
    for name, rows in histories.items():
        rows = rows[: epoch + 1]
        result = {
            "path": str(paths[name]),
            "validation": [measurements(row["validation"]) for row in rows],
        }
        if epoch:
            stats = [row["training"] for row in rows[1:]]
            result["skipped_updates"] = sum(row["skipped_updates"] for row in stats)
            seconds = [row["seconds"] for row in stats]
            result["mean_training_seconds"] = float(np.mean(seconds))
            result["median_training_seconds"] = float(np.median(seconds))
            if "gpu_peak_reserved_mib" in stats[0]:
                result["peak_reserved_mib"] = max(
                    row["gpu_peak_reserved_mib"] for row in stats
                )
        report["runs"][name] = result

    if all((path / "evaluation.json").exists() for path in paths.values()):
        from milestone03.compare import common_motion

        for name, path in paths.items():
            saved = json.loads((path / "evaluation.json").read_text())
            if saved["epoch"] != epoch:
                raise ValueError("Compare final evaluations at equal exposure")
            report["runs"][name]["best_validation_epoch"] = saved[
                "best_validation_epoch"
            ]
            for split, row in saved["fixed_score_200"].items():
                report["runs"][name][split] = measurements(row)
        report["common_motion"] = {}
        for split in ("test", "shifted"):
            paired = common_motion(Path("."), paths.values(), split)
            for name, path in paths.items():
                paired[name] = paired.pop(path)
            report["common_motion"][split] = paired
    return report


def sibling_matches(records, tolerance):
    """Keep the original assignments fixed while checking which matches survive."""
    from milestone02.evaluation import assign, pairwise_cost
    from milestone03.metrics import SCORE

    def multiple(tokens):
        return int((np.bincount(tokens) >= 2).sum())

    counts = {
        "tokens_with_multiple_winners": 0,
        "tokens_matching_multiple_targets": 0,
        "still_multiple_at_score_0.5": 0,
        "still_multiple_in_top_200": 0,
        "extra_pairs": 0,
        "extra_distinct_matches": 0,
    }
    for r in records:
        tokens = r.metadata["token"]
        matched, _ = assign(*pairwise_cost(r.paths, r.truth, tolerance))
        sources = tokens[matched]
        top = np.argsort(-r.scores, kind="stable")[:200]
        counts["tokens_with_multiple_winners"] += multiple(tokens)
        counts["tokens_matching_multiple_targets"] += multiple(sources)
        counts["still_multiple_at_score_0.5"] += multiple(
            sources[r.scores[matched] >= SCORE]
        )
        counts["still_multiple_in_top_200"] += multiple(sources[np.isin(matched, top)])
        counts["extra_pairs"] += len(tokens) - len(np.unique(tokens))
        counts["extra_distinct_matches"] += len(sources) - len(np.unique(sources))
    return counts


def replay(report, *, best=False):
    """Compare checkpoints at equal output counts on exactly the same spectra."""
    import torch

    from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
    from milestone03.evaluation import prediction
    from milestone03.metrics import TOLERANCES
    from milestone03.model import load_detector

    scoring = import_module("demonstrations.03_capacity_and_scoring")
    if any("test" not in row for row in report["runs"].values()):
        raise ValueError("Use --replay after all included runs finish evaluation")
    torch.set_num_threads(2)
    results = {"epochs": {}, "smoke": report["smoke"], "checkpoints": {}}
    pairs = [("M03E", "M03B")]
    if "M03F" in report["runs"]:
        pairs.extend([("M03F", "M03E"), ("M03F", "M03B")])
    # Include the single-candidate reference when the original A–C batch is present.
    # Only B/E/F have slot metadata, so A contributes to recall comparisons alone.
    runs = report["runs"].copy()
    single = Path(runs["M03B"]["path"]).with_name("M03A")
    if (single / "evaluation.json").exists():
        saved = json.loads((single / "evaluation.json").read_text())
        if saved["epoch"] != report["epoch"] or saved["smoke"] != report["smoke"]:
            raise ValueError("M03A does not have the same training exposure")
        pairs.extend((name, "M03A") for name in runs)
        runs["M03A"] = {
            "path": str(single),
            "best_validation_epoch": saved["best_validation_epoch"],
        }
    for name, run in runs.items():
        checkpoint = Path(run["path"]) / ("best.pt" if best else "last.pt")
        model, config = load_detector(checkpoint)
        results["epochs"][name] = (
            run["best_validation_epoch"] if best else report["epoch"]
        )
        results["checkpoints"][name] = sha256(checkpoint)
        benchmark = FrozenDensityBenchmark(config)
        if benchmark.digest != report["benchmark_sha256"]:
            raise ValueError(f"{name} used a different benchmark")
        benchmark.scenes = [
            s
            for s in benchmark.scenes
            if s["count"] == 200
            and s["layout"] == "hotspots"
            and (not report["smoke"] or s["index"] == 0)
        ]
        for split in ("validation", "test", "shifted"):
            with torch.inference_mode():
                records = [
                    prediction(model, config, sample)[1]
                    for _, sample in benchmark.samples(split, paired=False)
                ]
            data = {
                key: np.stack([getattr(r, key) for r in records])
                for key in ("paths", "scores", "truth")
            }
            for key in ("region", "box_cell_occupancy"):
                data[key] = np.stack([r.metadata[key] for r in records])
            rows = results.setdefault(split, {})
            targets = data["region"].sum(axis=1)
            if name == "M03B":
                rows["targets_by_spectrum"] = targets.tolist()
            np.testing.assert_array_equal(targets, rows["targets_by_spectrum"])
            for gate, tolerance in TOLERANCES.items():
                if name != "M03A":
                    siblings = rows.setdefault("sibling_matches", {}).setdefault(
                        gate, {}
                    )
                    siblings[name] = sibling_matches(records, tolerance)
                choices = scoring.compare_selections(data, tolerance, {})
                rows.setdefault(gate, {})[name] = {
                    key: choices[key] for key in ("score_0.5", "top_200", "all")
                }
            print(f"Replayed {name} on {len(records)} {split} spectra", flush=True)
    for split in ("validation", "test", "shifted"):
        targets = np.asarray(results[split]["targets_by_spectrum"])
        for gate in TOLERANCES:
            rows = results[split][gate]
            rows["paired"] = scoring.paired_differences(rows, targets, pairs)
    return results


def plot(report, output):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = plt.subplots(3, 3, figsize=(13, 9.5), sharex=True)
    fig.subplots_adjust(
        left=0.06, right=0.985, top=0.87, bottom=0.11, wspace=0.23, hspace=0.34
    )
    panels = [
        ("strict_recall", "Strict recall · scored"),
        ("loose_recall_all", "Loose recall · all queries"),
        ("loose_recall", "Loose recall · scored"),
        ("extra_pairs_per_spectrum", "Extra pairs after one per token"),
        (
            "tokens_with_multiple_matches_all_per_spectrum",
            "Tokens matching ≥2 targets · all queries",
        ),
        (
            "tokens_with_multiple_matches_per_spectrum",
            "Tokens matching ≥2 targets · scored",
        ),
        ("paths_kept_per_spectrum", "Predictions at score ≥ 0.5"),
        ("sibling_duplicates_all_per_spectrum", "Same-token duplicates · all queries"),
        ("sibling_duplicates_per_spectrum", "Same-token duplicates · scored"),
    ]
    for ax, (key, title) in zip(axes.flat, panels):
        for name, run in report["runs"].items():
            values = [row[key] for row in run["validation"]]
            ax.plot(values, label=name, marker="o" if len(values) < 12 else None)
        ax.set_title(title, fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if "recall" in key:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        elif key != "paths_kept_per_spectrum":
            ax.set_ylim(0, max(1, ax.get_ylim()[1] * 1.08))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    label = "CPU smoke check" if report["smoke"] else "Hotspot validation"
    fig.suptitle(
        f"{label} through epoch {report['epoch']} · four scores per token",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.5,
        0.93,
        "Recall is inside hotspots. Counts are per full spectrum at the loose gate. Scored predictions have confidence ≥ 0.5.",
        ha="center",
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


def plot_intervals(panels, labels, heading, caption, destination):
    """Paired uncertainty at fixed weights, including sensitivity to filtering."""
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(11.5, 6))
    fig.subplots_adjust(left=0.18, right=0.98, top=0.79, bottom=0.19, wspace=0.10)
    for ax, (title, rows) in zip(axes, panels.items()):
        ax.axvline(0, color="#889097", lw=1, ls="--")
        for key, label, color, dy in (
            ("score_0.5", "Score ≥ 0.5", "#bf6236", 0.23),
            ("top_200", "Top 200", "#24477c", 0),
            ("all", "All 256", "#138073", -0.23),
        ):
            estimates = [rows[pair][key] for pair in labels]
            lower, upper = np.array([s["interval_95_pp"] for s in estimates]).T
            y = -np.arange(len(labels)) + dy
            ax.hlines(y, lower, upper, color=color, lw=1.6)
            ax.scatter(
                [s["difference_pp"] for s in estimates],
                y,
                color=color,
                s=22,
                label=label,
            )
        ax.set_title(title)
        ax.set_yticks(-np.arange(len(labels)), list(labels.values()))
        ax.set_xlabel("Recall difference (percentage points)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.18)
    fig.suptitle(heading, weight="bold", fontsize=16)
    fig.text(0.5, 0.90, caption, ha="center")
    fig.text(
        0.5,
        0.85,
        "Lines show 95% intervals from paired spectra at fixed weights.",
        ha="center",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plot_differences(results, destination):
    panels = {
        "Test": results["test"]["strict"]["paired"],
        "Sine bends": results["shifted"]["strict"]["paired"],
    }
    labels = {key: key.replace("_minus_", " − ") for key in panels["Test"]}
    epochs = " · ".join(f"{name} epoch {n}" for name, n in results["epochs"].items())
    plot_intervals(
        panels,
        labels,
        "Strict whole-path recall inside hotspots",
        f"{epochs}  ·  Positive differences favor the first model.",
        destination,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Original batch containing M03B")
    parser.add_argument(
        "followup", type=Path, help="Batch containing M03E and optionally M03F"
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Also compare final weights on CPU at 200 predictions",
    )
    parser.add_argument(
        "--only-e", action="store_true", help="Compare B and E while F is training"
    )
    parser.add_argument(
        "--best",
        action="store_true",
        help="Replay validation-selected checkpoints on CPU",
    )
    args = parser.parse_args()
    report = compare(args.original, args.followup, include_f=not args.only_e)
    output = args.followup / "analysis" / "shared_localization"
    if args.only_e:
        output = output / "B_vs_E"
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    plot(report, output)
    print(
        f"Compared {', '.join(report['runs'])} through epoch {report['epoch']} in {output}"
    )
    if args.replay or args.best:
        filename = output / ("best_selection.json" if args.best else "selection.json")
        scores = replay(report, best=args.best)
        filename.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
        if not scores["smoke"]:
            plot_differences(scores, filename.with_suffix(".png"))
