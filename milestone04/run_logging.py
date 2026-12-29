"""Short W&B names, shared by local training and runs retrieved from Colab."""

from contextlib import nullcontext

from milestone03 import run_logging as previous
from milestone04.metrics import FP_BUDGET, METRIC_ID, SCORE, TOLERANCES

PROJECT = "nmr-peak-trajectories-m04"
GROUP = "m04-grid-emission-512-v1"
CONTINUATION_GROUP = "m04-close-pairs-512-v1"
# Architecture keys are patch size, stride, encoder width, depth and GRU width.
LABELS = {
    (16, 16, 384, 12, 128): "M04A-gru",
    (16, 8, 384, 12, 0): "M04B-overlap",
    (8, 8, 384, 12, 0): "M04C-small-fit",
    (16, 16, 768, 20, 0): "M04D-large-w768-d20",
}
CONTINUATIONS = {
    # patch, stride, sites per enriched spectrum, slots per token
    (8, 8, 0, 4): "M04G-more",
    (8, 8, 4, 4): "M04H-pairs",
    (4, 4, 4, 4): "M04I-pairs-fit",
    (8, 4, 4, 4): "M04J-pairs-overlap",
    (4, 4, 4, 1): "M04K-pairs-fit",
}


def run_name(config):
    patch, stride = config["patch_size_px"], config["stride_px"]
    key = (
        patch,
        stride,
        config["encoder_width"],
        config["encoder_depth"],
        config["gru_hidden"],
    )
    slots = config["slots_per_token"]
    label = LABELS.get(key) if slots == 4 else None
    if config.get("init_variant") == "M04C":
        if key[2:] != (384, 12, 0):
            raise ValueError(
                "Continue with the original M04C encoder and parallel slots"
            )
        label = CONTINUATIONS.get((patch, stride, config["close_sites"], slots))
    if not label or config["queries"] != 256:
        raise ValueError(f"Unknown M04 architecture {key}")
    return f"{label}-p{patch}-s{stride}-k{slots}-q256"


def run_settings(config, *, preview=False):
    name = run_name(config)
    settings = {
        "project": PROJECT,
        "group": "m04-preview" if preview else config.get("experiment_group", GROUP),
        "name": f"Preview-{name}" if preview else name,
        "job_type": "preview" if preview else "training",
        "tags": ["milestone04", "hotspots", name.split("-")[0]],
        "config": config
        | {
            "milestone": "04",
            "metric_id": METRIC_ID,
            "validation_score": SCORE,
            "calibration_fp_budget": FP_BUDGET,
            "calibration_layout": "hotspots_200",
            "tolerance_native_xy": TOLERANCES,
        },
    }
    if config.get("resume_run_id") and config["wandb_mode"] == "online":
        settings.update(id=config["resume_run_id"], resume="allow")
    return settings


def start_run(output, config):
    mode = config["wandb_requested_mode"]
    if mode == "disabled":
        return nullcontext()
    return previous.start_run(
        output,
        config,
        mode=mode,
        preview=config["smoke"],
        settings_factory=run_settings,
    )


def epoch_curves(report, training=None):
    curves = previous.epoch_curves(report, report["loss"], training)
    if training and "learning_rate" in training:
        curves["train/learning_rate"] = training["learning_rate"]
    for metric, value in report.get("pairs", {}).items():
        if value is not None:
            curves[f"val/{metric}"] = value
    curves["val/hotspot_recall_strict_top200"] = report["top200"]["strict"][
        "inside_recall"
    ]
    for gate in TOLERANCES:
        for metric in ("precision", "f1"):
            value = report[gate][f"inside_{metric}"]
            if value is not None:
                curves[f"val/hotspot_{metric}_{gate}"] = value
    return curves


def final_summary(report):
    summary = previous.final_summary(report)
    for split in ("test", "shifted"):
        for gate in TOLERANCES:
            for metric in ("precision", "f1"):
                value = report[split][gate][f"inside_{metric}"]
                if value is not None:
                    summary[f"{split}_calibrated/hotspot_{metric}_{gate}"] = value
    return summary
