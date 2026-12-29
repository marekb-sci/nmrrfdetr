"""Short, shared W&B keys for the Milestone 03 runs."""

from socket import gaierror

from milestone03.metrics import FP_BUDGET, METRIC_ID, SCORE, TOLERANCES

PROJECT = "nmr-peak-trajectories-m03"
GROUP = "m03-hotspots-512-v1"
RUN_NAMES = {
    (1, 256): "M03A-baseline-1slot-q256",
    (4, 256): "M03B-parallel-4slots-q256",
    (1, 384): "M03C-more-queries-1slot-q384",
}


def run_name(config):
    key = config["slots_per_token"], config["queries"]
    if config.get("shared_projection") and not config.get("shared_localization"):
        raise ValueError("M03F also shares localization")
    if config.get("shared_localization"):
        if key != (4, 256) or "random_content_seed" in config:
            raise ValueError(
                "M03E and M03F use M03B's four scores and 256 ranked queries"
            )
        if config.get("shared_projection"):
            return "M03F-shared-projection-4scores-q256"
        return "M03E-shared-location-4scores-q256"
    if "random_content_seed" in config:
        if key != (1, 256):
            raise ValueError("M03D uses M03A's single slot and 256 queries")
        return "M03D-random-content-1slot-q256"
    return RUN_NAMES[key]


def epoch_curves(report, validation_loss, training=None):
    """Only these curves go to W&B. Epoch zero has validation measurements only."""
    motion = report["motion"]
    curves = {
        "val/loss": validation_loss,
        "val/hotspot_recall_strict": report["strict"]["inside_recall"],
        "val/hotspot_recall_loose": report["loose"]["inside_recall"],
        "val/loose_fp_per_spectrum": report["loose"]["fp_per_spectrum"],
        "val/uniform_recall_strict": report["uniform_strict_recall"],
        "motion/moving_start_recall": motion["moving_start_recall"],
        "motion/endpoint_rmse_px": motion["endpoint_rmse_px"],
        "motion/bend_rmse_px": motion["bend_rmse_px"],
        "motion/stationary_travel_p90_px": motion["stationary_travel_p90_px"],
        "motion/large_motion_recall_strict": report["strict"]["motion_required_recall"],
        "capacity/proposal_coverage_loose": report["proposal_coverage"],
        "capacity/all_query_recall_loose": report["all_query_recall_loose"],
    }
    if "all_query_recall_strict" in report:
        curves["capacity/all_query_recall_strict"] = report["all_query_recall_strict"]
        curves["val/strict_fp_per_spectrum"] = report["strict"]["fp_per_spectrum"]
    if training is not None:
        curves["train/loss"] = training["loss"]
        curves["train/skipped_updates"] = training["skipped_updates"]
        curves["train/spectra_per_second"] = training["samples_per_second"]
        if "gpu_peak_reserved_mib" in training:
            curves["train/peak_reserved_gib"] = training["gpu_peak_reserved_mib"] / 1024
    return {key: value for key, value in curves.items() if value is not None}


def final_summary(report):
    """One row per run in the comparison table, separate from the epoch curves."""
    summary = {}
    for split in ("test", "shifted"):
        section = f"{split}_calibrated"
        for gate in TOLERANCES:
            row = report[split][gate]
            summary[f"{section}/hotspot_recall_{gate}"] = row["inside_recall"]
            summary[f"{section}/{gate}_fp_per_spectrum"] = row["fp_per_spectrum"]
    return summary


def run_settings(config, *, preview=False):
    # Derive the label from the model. A temporary output path is never a run name.
    name = run_name(config)
    return {
        "project": PROJECT,
        "group": GROUP if not preview else "m03-preview",
        "name": name if not preview else f"Preview-{name}",
        "job_type": "preview" if preview else "training",
        "tags": ["milestone03", "hotspots", name.split("-")[0]],
        "config": {
            **config,
            "milestone": "03",
            "metric_id": METRIC_ID,
            "validation_score": SCORE,
            "calibration_fp_budget": FP_BUDGET,
            "calibration_layout": "hotspots_200",
            "tolerance_native_xy": TOLERANCES,
        },
    }


def start_run(output, config, *, mode, preview=False, settings_factory=run_settings):
    """Keep the same run name and metrics if the W&B server is unreachable."""
    import wandb

    def initialize(mode):
        metadata = config | {"wandb_mode": mode}
        return wandb.init(
            **settings_factory(metadata, preview=preview),
            dir=str(output.resolve()),
            mode=mode,
            settings=wandb.Settings(
                init_timeout=20,
                login_timeout=10,
                finish_timeout=30,
                disable_git=True,
                disable_code=True,
                console="off",
            ),
        )

    if preview:
        mode = "offline"
    try:
        run = initialize(mode)
    except (wandb.errors.CommError, TimeoutError, ConnectionError, gaierror) as error:
        if mode != "online":
            raise
        print(
            f"W&B online initialization failed. Retrying offline. {error}", flush=True
        )
        run = initialize("offline")

    run.define_metric("epoch", hidden=True)
    for section in ("train", "val", "motion", "capacity"):
        run.define_metric(f"{section}/*", step_metric="epoch", summary="none")
    return run
