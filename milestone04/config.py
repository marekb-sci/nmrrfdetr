"""Training settings, verified starting weights and shared memory probes for M04."""

import json
from pathlib import Path

import torch
import yaml

from milestone02.density_benchmark import sha256
from milestone02.train_realistic_density import CROP_SIZE, MARGIN_XY
from milestone03.train import write_json
from milestone03.training import NoBatchFits, probe_batch
from milestone04.model import build_detector
from milestone04.run_logging import CONTINUATION_GROUP, GROUP, METRIC_ID, run_name

CONFIG = Path("milestone04/configs/grid_emission_512.yaml")
CONTINUATION = Path("milestone04/configs/continuation_512.yaml")
SINGLE_SLOT = Path("milestone04/configs/single_slot_512.yaml")
PROBE_GROUPS = {
    "M04A": ("M04A",),
    "dense": ("M04B", "M04C"),
    "M04D": ("M04D",),
    "continuation": ("M04G", "M04H"),
    "fine": ("M04I", "M04J"),
    "M04K": ("M04K",),
}


def probe_group(name):
    return next(key for key, names in PROBE_GROUPS.items() if name in names)


def read_config(path=CONFIG, smoke=False):
    config = yaml.safe_load(path.read_text())
    variants = config.pop("variants")
    if "base_config" in config:
        # A new variant can reuse a finished batch's settings without invalidating
        # the file digest used by its running jobs and resume checkpoints.
        base = path.with_name(config["base_config"])
        if (
            set(config) != {"base_config", "base_sha256"}
            or sha256(base) != config["base_sha256"]
        ):
            raise ValueError(f"Expected unchanged common settings from {base}")
        common = yaml.safe_load(base.read_text())
        common.pop("variants")
        config.update(common)
    continuation = config.get("init_variant") == "M04C"
    if continuation:
        if config["first_train_index"] < 153600 or config["init_epoch"] != 100:
            raise ValueError("Use fresh scenes after M04C epoch 100")
        if not 0 <= config["decay_after_epoch"] < config["epochs"]:
            raise ValueError("Leave at least one epoch for learning rate decay")
        if (
            min(config["pair_validation_scenes"], config["pair_validation_interval"])
            < 1
        ):
            raise ValueError("Use a positive validation size and interval")
    for name, variant in variants.items():
        if variant.get("close_sites"):
            variant["train_data_id"] = "m04-close-pairs-512-training-v1"
        settings = config | variant
        if len(settings["initial_offsets_px"]) != settings["slots_per_token"]:
            raise ValueError(f"Expected one offset per slot for {name}")
        if run_name(settings).split("-")[0] != name:
            raise ValueError(f"{name} disagrees with its architecture")
    if config["resolution"] != CROP_SIZE:
        raise ValueError("M04 uses the 512 px benchmark")
    if config["samples_per_epoch"] % config["batch_size"]:
        raise ValueError("Use a whole number of effective batches per epoch")
    if config["epochs"] < 1 or config["checkpoint_interval"] < 1:
        raise ValueError("Epochs and checkpoint interval must be positive")
    config.update(
        head="A",
        paired=False,
        crop_size=CROP_SIZE,
        box_margin_xy_px=MARGIN_XY.tolist(),
        device="cuda",
        precision="fp16",
        train_layout="hotspots",
        smoke=smoke,
        metric_id=METRIC_ID,
        experiment_group=CONTINUATION_GROUP if continuation else GROUP,
        config_sha256=sha256(path),
    )
    if smoke:
        if continuation:
            config.update(pair_validation_scenes=2, cpu_threads=6)
        config.update(
            device="cpu",
            precision="fp32",
            epochs=1,
            samples_per_epoch=2,
            batch_size=1,
            workers=0,
            experiment_group="m04-preview",
        )
    return config, variants


def initial_weights(config):
    path = Path(config["init_checkpoint"])
    if sha256(path) != config["init_sha256"]:
        raise ValueError(f"The starting checkpoint has changed at {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    epoch = config.get("init_epoch", 195)
    if checkpoint["epoch"] != epoch:
        raise ValueError(f"Expected epoch {epoch} at {path}")
    if "init_variant" in config:
        parent = checkpoint["settings"]
        if parent["variant"] != config["init_variant"] or parent["smoke"]:
            raise ValueError(f"Expected trained {config['init_variant']} at {path}")
        if parent["slots_per_token"] != 4:
            raise ValueError("Expected the four-slot M04C parent")
        for field in ("queries", "eval_data_sha256", "metric_id"):
            if parent[field] != config[field]:
                raise ValueError(f"Parent checkpoint disagrees on {field}")
    return checkpoint["model"]


def choose_batch(config, variants, name, batch, weights):
    group = probe_group(name)
    path = batch / f"probe_{group}.json"
    settings = {
        k: config[k] for k in ("config_sha256", "smoke", "gpu_memory_target_gib")
    }
    if path.exists():
        probe = json.loads(path.read_text())
        if any(probe[k] != value for k, value in settings.items()):
            raise ValueError(f"Different probe settings at {path}. Use a fresh batch")
    else:
        subset = {key: variants[key] for key in PROBE_GROUPS[group]}
        if config["smoke"]:
            probe = {
                "microbatch_size": 1,
                "activation_checkpointing": False,
                "trials": [],
            }
        else:
            # Match the completed M04I run for the one-slot comparison.
            modes = (True,) if name == "M04K" else (False, True)
            for checkpointing in modes:
                trial = config | {"activation_checkpointing": checkpointing}
                try:
                    probe = probe_batch(trial, subset, weights, builder=build_detector)
                    probe["activation_checkpointing"] = checkpointing
                    break
                except NoBatchFits as exc:
                    if checkpointing:
                        if group == "fine":
                            raise NoBatchFits(
                                f"{exc}. Try bash milestone04/train_colab.sh --fine"
                            ) from exc
                        raise
                    print("Retrying with encoder activation checkpointing", flush=True)
        probe.update(settings)
        write_json(path, probe)
    size = probe["microbatch_size"]
    config.update(
        microbatch_size=size,
        accumulation_steps=config["batch_size"] // size,
        activation_checkpointing=probe["activation_checkpointing"],
    )
