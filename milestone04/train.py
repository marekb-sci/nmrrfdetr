"""Train one M04 variant. Launch the local queue with bash milestone04/train_batch.sh."""

import argparse
import math
import os
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import torch

from milestone02.density_benchmark import freeze
from milestone02.train import make_optimizer, write_provenance
from milestone03.train import write_json
from milestone03.training import HotspotScenes, train_epoch
from milestone04.checkpoints import load_resume, restore, save, save_resume, weights
from milestone04.close_pairs import ClosePairScenes
from milestone04.config import CONFIG, choose_batch, initial_weights, read_config
from milestone04.evaluate import final_report, get_benchmark, validate
from milestone04.model import build_detector
from milestone04.pair_validation import pair_samples, validate_pairs
from milestone04.run_logging import epoch_curves, run_settings, start_run


def rank(report):
    """Keep M03B's validation checkpoint rule. Top-200 recall is a separate diagnostic."""
    return (
        report["strict"]["inside_recall"],
        report["loose"]["inside_recall"],
        -report["loss"],
    )


def learning_rate(config, epoch):
    """Keep the original rate through the plateau, then reach the floor at the end."""
    initial = config["learning_rate"]
    start = config.get("decay_after_epoch", config["epochs"])
    if epoch <= start:
        return initial
    progress = (epoch - start) / (config["epochs"] - start)
    final = config["final_learning_rate"]
    return final + (initial - final) * (1 + math.cos(math.pi * progress)) / 2


def train(model, criterion, config, samples, output, run, state, stop):
    optimizer, scaler = make_optimizer(model, config)
    dataset = ClosePairScenes if "close_sites" in config else HotspotScenes
    pairs = list(pair_samples(config.get("pair_validation_scenes", 0)))
    history = []
    torch.manual_seed(config["model_seed"])
    if state is not None:
        history = restore(state, output, model, optimizer, scaler)
        if run is not None and (run.offline or not run.resumed):
            for row in history:
                run.log({"epoch": row["epoch"], **row["curves"]})
        state.clear()

    best = history[-1]["best_epoch"] if history else 0
    elapsed = history[-1]["elapsed_seconds"] if history else 0
    started = perf_counter()
    for epoch in range(len(history), stop + 1):
        training = None
        if epoch:
            rate = learning_rate(config, epoch)
            for group in optimizer.param_groups:
                group["lr"] = rate
            training = train_epoch(
                model,
                criterion,
                config,
                optimizer,
                scaler,
                epoch - 1,
                dataset_class=dataset,
            )
            if "decay_after_epoch" in config:
                training["learning_rate"] = rate
        report = validate(model, criterion, config, samples)
        if pairs and (
            epoch % config["pair_validation_interval"] == 0 or epoch == config["epochs"]
        ):
            report["pairs"] = validate_pairs(model, config["device"], pairs)
            print(
                f"{config['variant']} epoch {epoch} | "
                + " | ".join(
                    f"{key} {value:.1%}"
                    for key, value in report["pairs"].items()
                    if value is not None
                ),
                flush=True,
            )
        curves = epoch_curves(report, training)
        if not history or rank(report) > rank(history[best]["validation"]):
            best = epoch
            save(output / "best.pt", weights(model, config, epoch))
        history.append(
            {
                "epoch": epoch,
                "best_epoch": best,
                "elapsed_seconds": elapsed + perf_counter() - started,
                "training": training,
                "validation": report,
                "curves": curves,
            }
        )
        write_json(output / "history.json", history)
        if epoch == config["epochs"]:
            save(output / "last.pt", weights(model, config, epoch))
        elif epoch == stop or (epoch and epoch % config["checkpoint_interval"] == 0):
            save_resume(output, model, config, optimizer, scaler, history)
        strict = report["strict"]
        precision = strict["inside_precision"]
        precision_text = "n/a" if precision is None else f"{precision:.1%}"
        print(
            f"{config['variant']} epoch {epoch}/{config['epochs']} | strict hotspot "
            f"P {precision_text} R {strict['inside_recall']:.1%} F1 {strict['inside_f1']:.1%} | "
            f"R@200 {curves['val/hotspot_recall_strict_top200']:.1%} | loss {report['loss']:.4f}",
            flush=True,
        )
        if run is not None:
            run.log({"epoch": epoch, **curves})
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?", default=CONFIG)
    parser.add_argument("--variant", default="M04A")
    parser.add_argument("--batch-dir", type=Path)
    parser.add_argument(
        "--smoke", action="store_true", help="Two CPU updates and a short evaluation"
    )
    parser.add_argument(
        "--validation-only", action="store_true", help="Defer held-out evaluation"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue from the batch's resume.pt"
    )
    parser.add_argument(
        "--until-epoch", type=int, help="Pause at this epoch with a resumable state"
    )
    parser.add_argument(
        "--use-free-memory",
        action="store_true",
        help="Use the assigned GPU's free VRAM limit on Colab",
    )
    args = parser.parse_args()
    config, variants = read_config(args.config, args.smoke)
    if args.variant not in variants:
        parser.error(f"Choose a variant from {list(variants)}")
    if args.resume and args.batch_dir is None:
        parser.error("--resume requires --batch-dir and the original variant")
    stop = config["epochs"] if args.until_epoch is None else args.until_epoch
    if not 0 <= stop <= config["epochs"]:
        parser.error(f"Choose an epoch from 0 to {config['epochs']}")
    if not args.smoke and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --smoke for a short CPU run")
    if not args.smoke and args.use_free_memory:
        # Match PyTorch's worker recommendation on the assigned Colab VM.
        available_cpus = len(os.sched_getaffinity(0))
        config["workers"] = min(config["workers"], available_cpus)
        print(f"Colab DataLoader workers: {config['workers']} ({available_cpus} CPUs)")
        config["gpu_memory_target_gib"] = (
            torch.cuda.get_device_properties(0).total_memory / 1024**3
        )
    torch.set_num_threads(config["cpu_threads"])
    mode = os.getenv("WANDB_MODE", "online")
    if args.smoke and mode != "offline":
        mode = "disabled"
    if mode not in ("online", "offline", "disabled"):
        parser.error("Set WANDB_MODE to online, offline or disabled")

    batch = args.batch_dir
    if batch is None:
        root = Path("outputs/04_grid")
        root.mkdir(parents=True, exist_ok=True)
        batch = Path(mkdtemp(prefix="batch.", dir=root))
    batch.mkdir(exist_ok=True, parents=True)
    output = batch / args.variant
    if output.exists() and not args.resume:
        parser.error(f"{output} already exists. Use a fresh batch or --resume")
    print(f"Milestone 04 output in {output}", flush=True)
    if not args.validation_only:
        freeze(config)
    benchmark = get_benchmark(config)
    samples = list(benchmark.samples("validation", paired=False))

    config.update(
        variant=args.variant,
        init_epoch=config.get("init_epoch", 195),
        batch_id=batch.name,
        wandb_requested_mode=mode,
        wandb_mode=mode,
    )
    state = None
    initial = None
    if args.resume:
        state = load_resume(output, config)
        if state["epoch"] >= stop or (output / "last.pt").exists():
            parser.error("This checkpoint is already at or beyond the requested epoch")
    else:
        initial = initial_weights(config)
        choose_batch(config, variants, args.variant, batch, initial)
        output.mkdir()
    config.update(variants[args.variant])
    torch.manual_seed(config["model_seed"])
    model, criterion, model_config = build_detector(config, initial)
    del initial
    provenance = write_provenance(config, model_config, output)
    provenance["patch_size_px"] = config["patch_size_px"]
    provenance["stride_px"] = config["stride_px"]
    metadata = config | {
        "rfdetr_git_revision": provenance["rfdetr_git_revision"],
        "gpu": provenance["gpu"],
    }
    with start_run(output, metadata) as run:
        if run is not None:
            config["run_id"] = run.id
            config["wandb_mode"] = "offline" if run.offline else "online"
        write_json(output / "run.json", provenance)
        settings = run_settings(metadata | config, preview=args.smoke)
        if run is not None:
            settings.update(run_id=run.id, run_directory=str(Path(run.dir).parent))
        write_json(output / "logging.json", settings)
        print(
            f"{settings['name']} | {config['device']} | {config['accumulation_steps']} × "
            f"{config['microbatch_size']} spectra per update | W&B {config['wandb_mode']}",
            flush=True,
        )
        best = train(model, criterion, config, samples, output, run, state, stop)
        if stop == config["epochs"] and not args.validation_only:
            result = final_report(model, config, benchmark, output, stop, best)
            if run is not None:
                run.summary.update(result["summary"])


if __name__ == "__main__":
    main()
