"""Local monitoring snapshots and optional Weights & Biases logging."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from milestone02.diagnostics import DiagnosticReport, plot, plot_pairs
from milestone02.visualization import save_keypoint_plot
from trajectory_acquisition import FRACTIONS


def logging_settings(config):
    settings = {
        "every_epochs": 5,
        "scenes_per_level": 1 if config["smoke"] else 8,
        "wandb_mode": "disabled",
        "wandb_required": False,
        "wandb_project": "nmr-peak-trajectories",
    } | config.get("logging", {})
    settings["wandb_mode"] = os.getenv("WANDB_MODE", settings["wandb_mode"])
    settings["wandb_project"] = os.getenv("WANDB_PROJECT", settings["wandb_project"])
    for key, minimum in (("every_epochs", 0), ("scenes_per_level", 1)):
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"logging.{key} must be an integer >= {minimum}")
    if settings["wandb_mode"] not in {"disabled", "offline", "online"}:
        raise ValueError("W&B mode must be disabled, offline, or online")
    return settings


def diagnostic_scalars(split, prefix):
    metrics = {}
    for name, row in split["overall"].items():
        for field in (
            "spectra",
            "targets",
            "matched",
            "precision",
            "recall",
            "false_positives_per_spectrum",
        ):
            metrics[f"{prefix}/{name}/{field}"] = row[field]
        rmse = row["rmse_xy_px_by_time"]
        if rmse is not None:
            for fraction, error in zip(FRACTIONS, np.linalg.norm(rmse, axis=1)):
                metrics[f"{prefix}/{name}/rmse_px_t{fraction:g}"] = float(error)
    for row in split["levels"]:
        for name, point in row["metrics"].items():
            series = f"{prefix}/{name}"
            level = row["level"]
            if row["arm"] == "local" and not name.startswith("first_position"):
                metrics[f"{series}/pair_recovery_{level:g}lw"] = point["cluster_recovery"]
            if row["arm"] == "density":
                for field in ("precision", "recall", "false_positives_per_spectrum"):
                    metrics[f"{series}/density_{level}/{field}"] = point[field]
    return metrics


def save_monitor_snapshot(output, device, epoch, by_level, examples, started, deadline):
    """Publish the latest complete figures and append their epoch metrics."""
    diagnostic = DiagnosticReport()
    diagnostic.add_split("monitor", by_level)
    report = {"epoch": epoch, **diagnostic.as_dict(device)}
    directory = output / "monitor"
    directory.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=directory, prefix=".snapshot-") as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()
        plot(report, stage / "trajectory_diagnostics.png")
        plot_pairs(report, stage / "pair_recovery.png")
        figures = {
            "monitor/trajectory_diagnostics": stage / "trajectory_diagnostics.png",
            "monitor/pair_recovery": stage / "pair_recovery.png",
        }
        for label, (spectrum, record) in examples.items():
            if perf_counter() >= deadline:
                return None
            figures[f"monitor/keypoints_{label}"] = save_keypoint_plot(
                spectrum, record, stage, epoch=epoch
            )
        metrics = diagnostic_scalars(report["splits"]["monitor"], "monitor")
        metrics["monitor/seconds"] = perf_counter() - started
        (stage / "trajectory_diagnostics.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        if perf_counter() >= deadline:
            return None
        published = {}
        for name, path in figures.items():
            destination = directory / path.relative_to(stage)
            destination.parent.mkdir(exist_ok=True)
            published[name] = path.replace(destination)
        (stage / "trajectory_diagnostics.json").replace(
            directory / "trajectory_diagnostics.json"
        )
    with (directory / "metrics.jsonl").open("a") as log:
        print(json.dumps({"epoch": epoch, **metrics}), file=log)
    return metrics, published


class WandbLog:
    """Keep the trainer and its local files usable when W&B is unavailable."""

    def __init__(self, output, provenance, *, name=None):
        self.run = None
        self.enabled = False
        self.status_path = output / "wandb_status.json"
        config = provenance["config"]
        settings = config["logging"]
        mode = settings["wandb_mode"]
        project = settings["wandb_project"]
        self.status = {"mode": mode, "project": project}
        if mode == "disabled":
            self.write_status("disabled")
            print("W&B disabled. Metrics will be recorded locally.", flush=True)
            return
        try:
            import wandb

            self.wandb = wandb
            self.run = wandb.init(
                project=project,
                name=os.getenv("WANDB_NAME", name or output.name),
                group=config.get("experiment_group"),
                job_type=config.get("job_type"),
                mode=mode,
                dir=str(output.resolve()),
                config={
                    **config,
                    "project_git_revision": provenance["project_git_revision"],
                    "rfdetr_git_revision": provenance["rfdetr_git_revision"],
                },
                settings=wandb.Settings(
                    init_timeout=20,
                    login_timeout=15,
                    finish_timeout=30,
                    console="off",
                    disable_git=True,
                    disable_code=True,
                ),
            )
            for group in ("train", "val", "monitor", "final"):
                self.run.define_metric(f"{group}/*", step_metric="epoch")
            self.enabled = True
        except Exception as error:  # noqa: BLE001
            self.write_status("setup_failed", error=str(error))
            if settings.get("wandb_required", False):
                raise RuntimeError(
                    f"W&B setup failed for project {project}. See {self.status_path}"
                ) from error
            print(
                f"W&B setup failed. Continuing with local logging. {error}", flush=True
            )
            return
        run_directory = str(Path(self.run.dir).parent)
        url = None if self.run.offline else self.run.url
        self.write_status("active", run_id=self.run.id, directory=run_directory, url=url)
        print(f"W&B {mode} run in {project}. {url or run_directory}", flush=True)

    def write_status(self, state, **fields):
        self.status.update(state=state, **fields)
        self.status_path.write_text(json.dumps(self.status, indent=2) + "\n")

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        if self.run is not None:
            try:
                self.run.finish(exit_code=int(error_type is not None))
            except Exception as failure:  # noqa: BLE001
                self.write_status("finish_failed", error=str(failure))
                print(f"W&B could not finish syncing. {failure}", flush=True)
            else:
                if self.enabled:
                    self.write_status("finished" if error_type is None else "run_failed")

    def log(self, epoch, metrics, figures=None, *, report_files=()):
        if not self.enabled:
            return
        try:
            values = {key: value for key, value in metrics.items() if value is not None}
            image_epoch = metrics.get("final/checkpoint_epoch", epoch)
            for key, path in (figures or {}).items():
                values[key] = self.wandb.Image(
                    str(path), caption=f"{key} · epoch {image_epoch}"
                )
            self.run.log({"epoch": epoch, **values})
            if report_files:
                artifact = self.wandb.Artifact(
                    f"{self.run.id}-reports", type="evaluation"
                )
                for path in report_files:
                    artifact.add_file(str(path))
                self.run.log_artifact(artifact)
        except Exception as error:  # noqa: BLE001
            self.enabled = False
            self.write_status("logging_failed", error=str(error))
            print(
                f"W&B logging failed. Continuing with local logging. {error}",
                flush=True,
            )

    def log_benchmark(self, benchmark):
        if not self.enabled:
            return
        data_id = benchmark.manifest["settings"]["eval_data_id"]
        artifact = self.wandb.Artifact(
            data_id, type="dataset", metadata={"manifest_sha256": benchmark.digest},
        )
        artifact.add_file(str(benchmark.manifest_path), name="manifest.json")
        if self.run.offline:
            self.run.log_artifact(artifact)
        else:
            used = self.run.use_artifact(artifact)
            self.run.config.update({"eval_data_artifact": used.qualified_name})
            self.write_status("active", eval_data_artifact=used.qualified_name)


def epoch_scalars(entry):
    metrics = {}
    for key, value in entry.items():
        if key.startswith("validation_"):
            metrics[f"val/{key.removeprefix('validation_')}"] = value
        elif key != "epoch":
            metrics[f"train/{key}"] = value
    return metrics


def log_final(tracker, output, result, epoch):
    if not tracker.enabled:
        return
    report_path = output / "trajectory_diagnostics.json"
    report = json.loads(report_path.read_text())
    metrics = {
        "final/checkpoint_epoch": result["best_epoch"],
        "final/calibration_fp_per_spectrum": result["calibration_fp"],
    }
    for name, point in report["operating_points"].items():
        metrics[f"final/{name}/score_threshold"] = point["score_threshold"]
    for split, data in report["splits"].items():
        metrics.update(diagnostic_scalars(data, f"final/{split}"))
    figures = {
        f"final/{name}": output / f"{name}.png"
        for name in ("trajectory_diagnostics", "pair_recovery", "evaluation")
    }
    tracker.log(
        epoch, metrics, figures, report_files=(output / "evaluation.json", report_path)
    )
