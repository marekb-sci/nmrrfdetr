"""Plot validation precision, recall and F1 for one or more M04 batches."""

import argparse
import json
from pathlib import Path

import matplotlib

from milestone02.density_benchmark import sha256
from milestone03.train import write_json

COLORS = {
    "M04A": "#15639a",
    "M04B": "#cc5c21",
    "M04C": "#00785b",
    "M04D": "#7447a8",
    "M04G": "#15639a",
    "M04H": "#cc5c21",
    "M04I": "#00785b",
    "M04J": "#7447a8",
    "M04K": "#b32d59",
}


def plot(history, output, smoke):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey=True)
    for row, gate in enumerate(("strict", "loose")):
        for column, metric in enumerate(("precision", "recall", "f1")):
            ax = axes[row, column]
            key = f"val/hotspot_{metric}_{gate}"
            for name, entries in history.items():
                epochs = [entry["epoch"] for entry in entries]
                values = [entry["curves"].get(key) for entry in entries]
                ax.plot(
                    epochs,
                    values,
                    label=name,
                    color=COLORS[name],
                    marker="o" if len(epochs) < 10 else None,
                    linewidth=1.6,
                )
            if row == 0:
                ax.set_title(("Precision", "Recall", "F1")[column], loc="left")
            else:
                ax.set_xlabel("Epoch")
            if column == 0:
                ax.set_ylabel(gate.capitalize())
            ax.spines[["right", "top"]].set_visible(False)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.set_ylim(0, 1.03)
            ax.grid(axis="y", alpha=0.2)
    title = "Milestone 04" if not smoke else "Milestone 04 · CPU smoke check"
    fig.suptitle(
        f"{title}     |     Validation inside hotspots     |     Score ≥ 0.5", y=0.98
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.94),
        frameon=False,
    )
    fig.tight_layout(rect=(0.01, 0, 0.99, 0.89))
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


def plot_pairs(history, output, smoke):
    """Keep difficult-pair diagnostics visible even when average F1 barely moves."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    panels = {
        "pair_early_both_strict": "Early split · both paths",
        "pair_late_both_strict": "Late split · both paths",
        "pair_late_two_starts": "Late split · both starts",
        "pair_late_final_gap_ratio": "Late split · median final gap / truth",
        "single_two_starts": "Bright single · two starts",
        "hotspot_f1_strict": "Ordinary hotspots · strict F1",
    }
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8), sharex=True)
    for ax, (key, title) in zip(axes.flat, panels.items()):
        for name, entries in history.items():
            rows = [
                e
                for e in entries
                if "pairs" in e["validation"] or key == "hotspot_f1_strict"
            ]
            x = [e["epoch"] for e in rows]
            y = [e["curves"].get("val/" + key) for e in rows]
            ax.plot(
                x,
                y,
                color=COLORS[name],
                label=name,
                linewidth=1.6,
                marker="o" if len(rows) < 20 else None,
                markersize=4,
            )
        if key == "pair_late_final_gap_ratio":
            ax.axhline(1, color="#486278", linestyle="--", linewidth=1)
        # A zero-recovery curve should be visible above the horizontal axis.
        upper = max(0.1, ax.get_ylim()[1])
        ax.set_ylim(-0.035 * upper, upper)
        ax.set_title(title, fontsize=11, loc="left")
        ax.spines[["right", "top"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.2)
    for ax in axes[1]:
        ax.set_xlabel("Epoch after M04C")
    title = "CPU smoke check" if smoke else "Validation at score ≥ 0.5"
    fig.suptitle(f"Milestone 04    ·    {title}", y=0.985)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.945),
        frameon=False,
    )
    fig.text(
        0.04,
        0.015,
        "The final gap uses pairs with both starts matched. Two starts on a bright single flag a possible false split.",
    )
    fig.tight_layout(rect=(0.01, 0.04, 0.99, 0.9))
    fig.savefig(output / "pair_validation.png", dpi=160)
    plt.close(fig)


def compare(batches, output=None, *, reference_run=None):
    output = output or batches[0]
    history, results = {}, {}
    reference = None
    parent = None
    for batch in batches:
        paths = sorted(batch.glob("M04*/history.json"))
        if reference_run is not None and batch == batches[0] and paths:
            config = json.loads((paths[0].parent / "run.json").read_text())["config"]
            if not config["smoke"] and (paths[0].parent / "evaluation.json").exists():
                if (reference_run / "history.json").exists():
                    paths.insert(0, reference_run / "history.json")
                else:
                    print(f"Reference run unavailable at {reference_run}")
        for path in paths:
            directory = path.parent
            config = json.loads((directory / "run.json").read_text())["config"]
            if config.get("init_variant") == "M04C" and not config["smoke"]:
                parent = Path(config["init_checkpoint"]), config["init_sha256"]
            name = config["variant"]
            if name in results:
                raise ValueError(f"Duplicate run {name} in the supplied batches")
            rows = json.loads(path.read_text())
            settings = (
                config.get("base_sha256", config["config_sha256"]),
                config["smoke"],
                config["metric_id"],
                rows[-1]["epoch"],
            )
            if reference is not None and settings != reference:
                raise ValueError(
                    "Compare the same config, mode, metrics and completed epoch"
                )
            reference = settings
            history[name] = rows
            results[name] = {
                "directory": str(directory),
                "microbatch": config["microbatch_size"],
                "activation_checkpointing": config["activation_checkpointing"],
                "best_epoch": rows[-1]["best_epoch"],
                "validation": rows[-1]["curves"],
            }
            if (directory / "evaluation.json").exists():
                held_out = json.loads((directory / "evaluation.json").read_text())
                results[name]["calibrated"] = held_out["summary"]
                results[name]["fixed_score_200"] = held_out["fixed_score_200"]
            print(
                name,
                " · ".join(
                    f"{key} {value:.2%}"
                    for key, value in rows[-1]["curves"].items()
                    if key.startswith("val/hotspot_") and "_strict" in key
                ),
            )
    if not results:
        raise ValueError("No M04 runs found in the supplied batch directories")
    output.mkdir(exist_ok=True, parents=True)
    write_json(output / "comparison.json", results)
    plot(history, output, reference[1])
    if any("pairs" in entries[0]["validation"] for entries in history.values()):
        plot_pairs(history, output, reference[1])
        print(f"Saved {output / 'pair_validation.png'}")
    # A pause or --validation-only run has no final panel cache yet.
    directories = [Path(row["directory"]) for row in results.values()]
    if all((d / "panel_predictions.npz").exists() for d in directories):
        from milestone04.panels import compare_runs

        if parent is not None:
            checkpoint, expected = parent
            if checkpoint.is_file():
                if sha256(checkpoint) != expected:
                    raise ValueError(f"Different parent checkpoint at {checkpoint}")
                directories.insert(0, checkpoint.parent)
        if len(directories) >= 2:
            compare_runs(directories, output, preview=reference[1])
    print(f"Saved {output / 'comparison.json'} and {output / 'comparison.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--reference-run",
        type=Path,
        help="Include a completed run after final evaluation",
    )
    args = parser.parse_args()
    compare(args.batches, args.output, reference_run=args.reference_run)
