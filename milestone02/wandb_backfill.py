"""Rebuild an offline W&B run from a saved Milestone 02 run directory."""

import argparse
import json
import os
from pathlib import Path
from tempfile import mkdtemp

from milestone02.run_logging import WandbLog, epoch_scalars, log_final


def monitor_history(directory):
    metrics_path = directory / "metrics.jsonl"
    snapshots = {}
    if metrics_path.exists():
        for line in metrics_path.read_text().splitlines():
            metrics = json.loads(line)
            snapshots[metrics.pop("epoch")] = metrics
    return snapshots


def monitor_figures(directory):
    keypoint_labels = {
        "monitor_local_0.25": "tight_pair",
        "monitor_local_3": "wide_pair",
        "monitor_density_48": "dense",
    }
    figures = {
        f"monitor/{name}": directory / f"{name}.png"
        for name in ("trajectory_diagnostics", "pair_recovery")
    }
    for path in (directory / "keypoints").glob("*.png"):
        level = path.stem.split("_scene_")[0]
        label = keypoint_labels.get(level, level)
        figures[f"monitor/keypoints_{label}"] = path
    return {key: path for key, path in figures.items() if path.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    source = parser.parse_args().run_directory
    provenance = json.loads((source / "run.json").read_text())
    history = json.loads((source / "history.json").read_text())
    result = json.loads((source / "evaluation.json").read_text())
    monitor = source / "monitor"
    snapshots = monitor_history(monitor)
    latest, figures = None, {}
    if snapshots:
        latest = json.loads((monitor / "trajectory_diagnostics.json").read_text())["epoch"]
        figures = monitor_figures(monitor)

    settings = provenance["config"]["logging"]
    settings.update(
        wandb_mode="offline",
        wandb_required=True,
        wandb_project=os.getenv("WANDB_PROJECT", settings["wandb_project"]),
    )
    output = Path(mkdtemp(prefix="wandb_backfill.", dir=source))
    with WandbLog(output, provenance, name=f"{source.name}-backfill") as tracker:
        for entry in history:
            epoch = entry["epoch"]
            tracker.log(
                epoch,
                epoch_scalars(entry) | snapshots.get(epoch, {}),
                figures if epoch == latest else None,
            )
        log_final(tracker, source, result, history[-1]["epoch"])
    if not tracker.enabled or tracker.status["state"] != "finished":
        raise RuntimeError(f"W&B backfill incomplete. See {tracker.status_path}")
    print(f"Offline W&B backfill ready at {tracker.status['directory']}")


if __name__ == "__main__":
    main()
