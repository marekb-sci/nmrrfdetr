"""Save start-position and whole-trajectory diagnostics for Milestone 02."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from milestone02.compare import RECOVERY_LEVEL
from milestone02.evaluation import (
    FP_BUDGET,
    TOLERANCE_XY,
    calibrate,
    localization_metrics,
)
from trajectory_acquisition import FRACTIONS

FIXED_SCORE = 0.5
RELAXED_TOLERANCE_XY = (3.0, 3.0)
PATH_OPERATING_POINTS = {
    "whole_path_fixed": "1.5 px, score ≥ 0.5",
    "whole_path_relaxed_fixed": "3 px, score ≥ 0.5",
    "whole_path_calibrated": "1.5 px, calibrated",
    "whole_path_relaxed_calibrated": "3 px, calibrated",
}
OPERATING_POINT_LABELS = {
    "first_position_fixed": "Start\n1.5 px",
    "whole_path_fixed": "Path\n1.5 px",
    "whole_path_relaxed_fixed": "Path\n3 px",
    "first_position_calibrated": "Start\ncalibrated",
    "whole_path_calibrated": "Path\ncalibrated",
    "whole_path_relaxed_calibrated": "Path 3 px\ncalibrated",
}


class DiagnosticReport:
    def __init__(
        self,
        calibration=None,
        strict_threshold=None,
        tolerance=TOLERANCE_XY,
        budget=FP_BUDGET,
    ):
        self.operating_points = {
            "first_position_fixed": (FIXED_SCORE, tolerance, True),
            "whole_path_fixed": (FIXED_SCORE, tolerance, False),
            "whole_path_relaxed_fixed": (FIXED_SCORE, RELAXED_TOLERANCE_XY, False),
        }
        self.splits = {}
        self.calibration_fp = None
        self.relaxed_calibration_fp = None
        self.budget = budget
        if calibration is not None:
            start_threshold, self.calibration_fp = calibrate(
                calibration, budget, tolerance, first_position=True
            )
            relaxed_threshold, self.relaxed_calibration_fp = calibrate(
                calibration, budget, RELAXED_TOLERANCE_XY
            )
            self.operating_points.update(
                first_position_calibrated=(start_threshold, tolerance, True),
                whole_path_calibrated=(strict_threshold, tolerance, False),
                whole_path_relaxed_calibrated=(
                    relaxed_threshold,
                    RELAXED_TOLERANCE_XY,
                    False,
                ),
            )

    def _metrics(self, records):
        return {
            name: localization_metrics(records, cutoff, tolerance, first_position=first)
            for name, (cutoff, tolerance, first) in self.operating_points.items()
        }

    def add_split(self, split, by_level):
        records = [record for group in by_level.values() for record in group]
        self.splits[split] = {
            "overall": self._metrics(records),
            "levels": [
                {"arm": arm, "level": level, "metrics": self._metrics(group)}
                for (arm, level), group in by_level.items()
            ],
        }
        levels = self.splits[split]["levels"]
        local = sorted(
            (row for row in levels if row["arm"] == "local"),
            key=lambda row: row["level"],
        )
        self.splits[split]["local_pair_transition"] = {
            name: pair_transition(local, name)
            for name in PATH_OPERATING_POINTS
            if local and name in self.operating_points
        }

    def as_dict(self, device):
        return {
            "inference_device": device,
            "time_fractions": FRACTIONS,
            "target_fp_per_calibration_spectrum": self.budget,
            "first_position_fp_per_calibration_spectrum": self.calibration_fp,
            "relaxed_path_fp_per_calibration_spectrum": self.relaxed_calibration_fp,
            "pair_recovery_target": RECOVERY_LEVEL,
            "operating_points": {
                name: {
                    "score_threshold": cutoff,
                    "tolerance_xy_px": tolerance,
                    "first_position_only": first,
                }
                for name, (cutoff, tolerance, first) in self.operating_points.items()
            },
            "splits": self.splits,
        }

    def save(self, output, best_epoch, device):
        report = {"best_epoch": best_epoch, **self.as_dict(device)}
        (output / "trajectory_diagnostics.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        plot(report, output / "trajectory_diagnostics.png")
        plot_pairs(report, output / "pair_recovery.png")


def pair_transition(local, name):
    widest = local[-1]
    recovery = widest["metrics"][name]["cluster_recovery"]
    # Require a passing wide case before interpreting a crossing as crowding.
    passes = recovery >= RECOVERY_LEVEL
    bracket = None
    if passes:
        for tight, wide in reversed(list(pairwise(local))):
            if (
                tight["metrics"][name]["cluster_recovery"]
                < RECOVERY_LEVEL
                <= wide["metrics"][name]["cluster_recovery"]
            ):
                bracket = [tight["level"], wide["level"]]
                break
    return {
        "widest_linewidths": widest["level"],
        "widest_pair_recovery": recovery,
        "widest_passes": passes,
        "bracket_linewidths": bracket,
    }


def plot_pairs(report, output):
    from matplotlib import pyplot as plt

    splits = report["splits"]
    fig, panels = plt.subplots(
        1,
        len(splits),
        figsize=(5 * len(splits), 4),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    panels = panels[0]
    for panel, (split, data) in zip(panels, report["splits"].items()):
        local = [row for row in data["levels"] if row["arm"] == "local"]
        for name, label in PATH_OPERATING_POINTS.items():
            if name not in report["operating_points"]:
                continue
            panel.plot(
                [row["level"] for row in local],
                [row["metrics"][name]["cluster_recovery"] for row in local],
                "o-",
                label=label,
            )
        panel.axhline(RECOVERY_LEVEL, color="0.5", linestyle="--")
        panel.set(
            xlabel="Initial separation (linewidths)", ylim=(-0.03, 1.03), title=split
        )
    panels[0].set_ylabel("Fraction with both paths recovered")
    panels[-1].legend()
    if "epoch" in report:
        fig.suptitle(f"Monitoring pair recovery · epoch {report['epoch']}")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot(report, output):
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    first_split, data = next(iter(report["splits"].items()))
    overall = data["overall"]
    labels = [OPERATING_POINT_LABELS[name] for name in overall]
    x = np.arange(len(labels))
    for field, offset in (("precision", -0.18), ("recall", 0.18)):
        values = [row[field] for row in overall.values()]
        axes[0].bar(
            x + offset,
            [v if v is not None else np.nan for v in values],
            width=0.36,
            label=field.capitalize(),
        )
    axes[0].set(
        xticks=x,
        xticklabels=labels,
        ylim=(0, 1.05),
        title="Held-out test" if first_split == "test" else "Monitoring set",
    )
    axes[0].legend()
    if not any(row["matched"] for row in overall.values()):
        axes[0].text(
            0.5,
            0.5,
            "No matches at these settings",
            transform=axes[0].transAxes,
            ha="center",
            va="center",
        )
    for split, data in report["splits"].items():
        rmse = data["overall"]["first_position_fixed"]["rmse_xy_px_by_time"]
        if rmse is not None:
            axes[1].plot(FRACTIONS, np.linalg.norm(rmse, axis=1), "o-", label=split)
    axes[1].set(
        xlabel="Visible time fraction",
        ylabel="RMSE (px)",
        title="Error after matching the start",
    )
    if axes[1].lines:
        axes[1].legend()
    else:
        axes[1].text(
            0.5,
            0.5,
            "No start-position matches",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
        )
    if "epoch" in report:
        fig.suptitle(f"Trajectory diagnostics · epoch {report['epoch']}")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def replay(directory):
    from collections import defaultdict

    import torch

    from milestone02.model import build
    from milestone02.train import predict

    checkpoint = torch.load(
        directory / "best.pt", map_location="cpu", weights_only=True
    )
    config = checkpoint["settings"] | {"device": "cpu"}
    original = json.loads((directory / "evaluation.json").read_text())
    if checkpoint["epoch"] != original["best_epoch"]:
        raise ValueError(
            f"{directory} checkpoint and original evaluation use different epochs"
        )
    torch.set_num_threads(config["cpu_threads"])
    model, _, _ = build(config["head"], "cpu", config["resolution"], config["queries"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    calibration = list(predict(model, config, "calibration"))
    diagnostic = DiagnosticReport(
        calibration,
        original["threshold"],
        original["tolerance_xy_px"],
        original["target_fp"],
    )
    print(f"{directory}: calibration complete", flush=True)
    for split in ("test", "shifted"):
        by_level = defaultdict(list)
        for record in predict(model, config, split):
            by_level[record.metadata["arm"], record.metadata["level"]].append(record)
        diagnostic.add_split(split, by_level)
        print(f"{directory}: {split} complete", flush=True)
    diagnostic.save(directory, checkpoint["epoch"], "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, nargs="+")
    for directory in parser.parse_args().run_directory:
        replay(directory)


if __name__ == "__main__":
    main()
