"""Continue one Milestone 03 variant. The first run probes memory for the whole batch."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import torch
import yaml

from milestone02.density_benchmark import FrozenDensityBenchmark, freeze, sha256
from milestone02.train import make_optimizer, write_provenance
from milestone02.train_realistic_density import CROP_SIZE, MARGIN_XY
from milestone03.evaluation import final_report, validate
from milestone03.metrics import METRIC_ID
from milestone03.model import build_detector
from milestone03.run_logging import (
    GROUP,
    epoch_curves,
    final_summary,
    run_name,
    run_settings,
    start_run,
)
from milestone03.training import probe_batch, train_epoch


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def read_config(path, smoke):
    config = yaml.safe_load(path.read_text())
    variants = config.pop("variants")
    for name, variant in variants.items():
        if run_name(variant).split("-")[0] != name:
            raise ValueError(f"{name} disagrees with W&B name {run_name(variant)}")
        if variant["slots_per_token"] == 4 and len(variant["initial_offsets_px"]) != 4:
            raise ValueError(f"{name} needs four initial offsets")
    if config["resolution"] != CROP_SIZE:
        raise ValueError("The frozen benchmark uses 512 px spectra")
    if config["samples_per_epoch"] % config["batch_size"]:
        raise ValueError("Use a whole number of effective batches per epoch")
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
        experiment_group=GROUP,
        config_sha256=sha256(path),
    )
    if smoke:
        config.update(
            device="cpu",
            precision="fp32",
            epochs=1,
            samples_per_epoch=2,
            batch_size=2,
            workers=0,
            experiment_group="m03-preview",
        )
    return config, variants


def prepare(config, variants, batch):
    path = Path(config["init_checkpoint"])
    if sha256(path) != config["init_sha256"]:
        raise ValueError(f"The starting checkpoint has changed at {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config["init_epoch"] = checkpoint["epoch"]
    weights = checkpoint["model"]

    probe_path = batch / "batch_probe.json"
    if probe_path.exists():
        probe = json.loads(probe_path.read_text())
        if (
            probe["config_sha256"] != config["config_sha256"]
            or probe["smoke"] != config["smoke"]
        ):
            raise ValueError(
                "Use a fresh batch directory when changing the config or smoke mode"
            )
    else:
        if config["smoke"]:
            probe = {"microbatch_size": 1, "trials": []}
        else:
            freeze(config)
            probe = probe_batch(config, variants, weights)
        probe.update(config_sha256=config["config_sha256"], smoke=config["smoke"])
        write_json(probe_path, probe)
    config["microbatch_size"] = probe["microbatch_size"]
    config["accumulation_steps"] = config["batch_size"] // config["microbatch_size"]
    benchmark = FrozenDensityBenchmark(config)
    if config["smoke"]:
        # Retain one real, checksum-verified scene per split, count and layout.
        benchmark.scenes = [s for s in benchmark.scenes if s["index"] == 0]
    return weights, benchmark


def checkpoint(model, config, epoch, path):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {"model": model.state_dict(), "settings": config, "epoch": epoch}, temporary
    )
    temporary.replace(path)


def train(model, criterion, config, benchmark, output, run):
    samples = list(benchmark.samples("validation", paired=False))
    optimizer, scaler = make_optimizer(model, config)
    history = []
    best_rank = None
    started = perf_counter()
    for epoch in range(config["epochs"] + 1):
        training = None
        if epoch:
            training = train_epoch(
                model, criterion, config, optimizer, scaler, epoch - 1
            )
        report = validate(model, criterion, config, samples)
        curves = epoch_curves(report, report["loss"], training)
        strict, loose = (
            report["strict"]["inside_recall"],
            report["loose"]["inside_recall"],
        )
        rank = (strict, loose, -report["loss"])
        if best_rank is None or rank > best_rank:
            best_rank, best_epoch = rank, epoch
            checkpoint(model, config, epoch, output / "best.pt")
        if epoch:
            checkpoint(model, config, epoch, output / "last.pt")
        history.append(
            {
                "epoch": epoch,
                "best_epoch": best_epoch,
                "elapsed_seconds": perf_counter() - started,
                "training": training,
                "validation": report,
                "curves": curves,
            }
        )
        write_json(output / "history.json", history)
        print(
            f"{config['variant']} epoch {epoch}/{config['epochs']} | "
            f"strict {strict:.1%} | loose {loose:.1%} | val loss {report['loss']:.4f}",
            flush=True,
        )
        if run is not None:
            run.log({"epoch": epoch, **curves})

    # All variants are compared after the same number of scenes, even when
    # their best validation checkpoints come from different epochs.
    result = final_report(model, config, benchmark, output)
    result["best_validation_epoch"] = best_epoch
    result["summary"] = final_summary(result["hotspots_200"])
    write_json(output / "evaluation.json", result)
    if run is not None:
        run.summary.update(result["summary"])
    from milestone04.panels import finish_run

    finish_run(model, config, output, output / "last.pt", config["epochs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--variant", help="Run ID in the YAML (default: first variant)")
    parser.add_argument("--batch-dir", type=Path)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One CPU update and a small frozen evaluation",
    )
    args = parser.parse_args()
    config, variants = read_config(args.config, args.smoke)
    args.variant = args.variant or next(iter(variants))
    if args.variant not in variants:
        parser.error(f"Choose a variant from {list(variants)}")
    mode = os.getenv("WANDB_MODE", "online")
    if args.smoke and mode != "offline":
        mode = "disabled"
    if mode not in ("online", "offline", "disabled"):
        parser.error("Set WANDB_MODE to online, offline or disabled")
    if not args.smoke and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --smoke for the CPU check")
    torch.set_num_threads(config["cpu_threads"])

    batch = args.batch_dir
    if batch is None:
        root = Path("outputs/03_hotspots")
        root.mkdir(parents=True, exist_ok=True)
        batch = Path(mkdtemp(prefix="batch.", dir=root))
    output = batch / args.variant
    output.mkdir(parents=True, exist_ok=False)
    weights, benchmark = prepare(config, variants, batch)
    config.update(
        variants[args.variant],
        variant=args.variant,
        batch_id=batch.name,
        wandb_requested_mode=mode,
        wandb_mode=mode,
    )
    torch.manual_seed(config["model_seed"])
    model, criterion, model_config = build_detector(config, weights)
    del weights
    print(
        f"Loaded verified starting weights from {config['init_checkpoint']} "
        f"(epoch {config['init_epoch']})",
        flush=True,
    )
    provenance = write_provenance(config, model_config, output)
    metadata = config | {"rfdetr_git_revision": provenance["rfdetr_git_revision"]}
    tracker = (
        nullcontext()
        if mode == "disabled"
        else start_run(output, metadata, mode=mode, preview=args.smoke)
    )
    with tracker as run:
        if run is not None and run.offline and mode == "online":
            config["wandb_mode"] = metadata["wandb_mode"] = "offline"
            write_json(output / "run.json", provenance | {"config": config})
        settings = run_settings(metadata, preview=args.smoke)
        if run is not None:
            settings["run_id"] = run.id
            settings["run_directory"] = str(Path(run.dir).parent)
        write_json(output / "logging.json", settings)
        print(
            f"{settings['name']} in {output} | {config['device']} | "
            f"{config['accumulation_steps']} × {config['microbatch_size']} spectra per update | "
            f"W&B {config['wandb_mode']}",
            flush=True,
        )
        torch.manual_seed(config["model_seed"])
        train(model, criterion, config, benchmark, output, run)


if __name__ == "__main__":
    main()
