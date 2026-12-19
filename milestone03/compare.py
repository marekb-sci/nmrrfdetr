"""Compare saved Milestone 03 runs on the same moving and stationary starts."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import matplotlib
import numpy as np

from milestone03.metrics import summarize_motion
from milestone03.run_logging import RUN_NAMES
from trajectory_acquisition import FRACTIONS


def common_motion(batch, names, split):
    aligned = {}
    for name in names:
        with np.load(batch / name / f"{split}_motion.npz") as data:
            if not aligned:
                moving, inside = data["moving"], data["inside"]
            elif not (
                np.array_equal(moving, data["moving"])
                and np.array_equal(inside, data["inside"])
            ):
                raise ValueError(f"{name} has different evaluation targets")
            aligned[name] = data["errors"]
    common = inside.copy()
    for error in aligned.values():
        common &= np.isfinite(error[:, 0, 0])
    results = {
        "moving_targets": int((inside & moving).sum()),
        "common_moving": int((common & moving).sum()),
        "common_stationary": int((common & ~moving).sum()),
    }
    for name, error in aligned.items():
        own = summarize_motion(error, moving, inside)
        paired = summarize_motion(error, moving, common)
        results[name] = {
            "moving_matches": own["moving_matches"],
            "moving_start_recall": own["moving_start_recall"],
            "stationary_matches": own["stationary_matches"],
            "common_endpoint_rmse_px": paired["endpoint_rmse_px"],
            "common_bend_rmse_px": paired["bend_rmse_px"],
            "common_rmse_by_time_px": paired["displacement_rmse_by_time_px"],
            "common_stationary_travel_p90_px": paired["stationary_travel_p90_px"],
        }
    return results


def plot(batch, history, results):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, key, title in (
        (axes[0, 0], "val/hotspot_recall_strict", "Strict whole-path recall"),
        (axes[0, 1], "motion/moving_start_recall", "Moving start recall"),
    ):
        for name, rows in history.items():
            ax.plot(
                [row["epoch"] for row in rows],
                [row["curves"][key] for row in rows],
                label=name,
            )
        ax.set(title=f"Validation · {title}", xlabel="Epoch")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax, split in zip(axes[1], ("test", "shifted")):
        paired = results[split]
        for name in history:
            rmse = paired[name]["common_rmse_by_time_px"]
            if rmse is not None:
                ax.plot(FRACTIONS, rmse, "o-")
        ax.set(
            title=f"{split.capitalize()} · {paired['common_moving']:,} common moving starts",
            xlabel="Time fraction",
            ylabel="Displacement RMSE (reference px)",
        )
        ax.set_xticks(FRACTIONS, [str(Fraction(t)) for t in FRACTIONS])
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False)
    label = "CPU smoke check" if results["smoke"] else "Milestone 03"
    fig.suptitle(f"{label} · inside hotspots · 200 peaks · score ≥ 0.5")
    fig.savefig(batch / "comparison.png", dpi=160)
    plt.close(fig)


def compare(batch):
    names = [name.split("-")[0] for name in RUN_NAMES.values()]
    history, summaries = {}, {}
    for name in names:
        output = batch / name
        history[name] = json.loads((output / "history.json").read_text())
        report = json.loads((output / "evaluation.json").read_text())
        settings = {
            key: report[key]
            for key in ("epoch", "smoke", "metric_id", "eval_data_sha256")
        }
        if not summaries:
            results = settings
        elif settings != results:
            raise ValueError("Runs must use the same epoch, benchmark and metrics")
        summaries[name] = report["summary"]
    results["calibrated"] = summaries
    results["paired_with_baseline"] = {}
    for split in ("test", "shifted"):
        results[split] = common_motion(batch, names, split)
        # A miss by the third model should not remove an A-vs-B comparison.
        results["paired_with_baseline"][split] = {
            name: common_motion(batch, [names[0], name], split) for name in names[1:]
        }
    (batch / "comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    plot(batch, history, results)
    print(f"Saved {batch / 'comparison.json'} and {batch / 'comparison.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    compare(parser.parse_args().batch)
