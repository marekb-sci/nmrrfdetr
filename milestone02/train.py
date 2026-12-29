"""Train and evaluate one milestone 02 RF-DETR baseline."""

import argparse
import json
import subprocess
from collections import defaultdict
from functools import partial
from importlib.metadata import distribution
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from milestone02.compare import RECOVERY_LEVEL
from milestone02.data import (
    COUNTS,
    IMAGE_SIZE,
    PATCH_SIZE,
    SEPARATIONS,
    Spectra,
    describe,
    draw_scene,
)
from milestone02.diagnostics import FIXED_SCORE, RELAXED_TOLERANCE_XY, DiagnosticReport
from milestone02.evaluation import (
    FP_BUDGET,
    TOLERANCE_XY,
    Prediction,
    assign,
    calibrate,
    cluster_hits,
    pairwise_cost,
    summarize,
)
from milestone02.model import (
    BOX_MARGIN_XY,
    boxes_xyxy,
    build,
    training_loss,
    training_target,
    trajectory,
)
from milestone02.run_logging import (
    WandbLog,
    epoch_scalars,
    log_final,
    logging_settings,
    save_monitor_snapshot,
)
from milestone02.visualization import save_keypoint_plot
from trajectory_acquisition import (
    FRACTIONS,
    LINEWIDTH,
    NOISE_STD,
    REFERENCE,
    ROOT,
    WINDOWS,
)


class TrainingScenes(Dataset):
    def __init__(self, config, epoch, *, probe_peak_count=None):
        self.config = config
        self.epoch = epoch
        self.probe_peak_count = probe_peak_count
        self.spectra = Spectra(config.get("paired_late_view", "late"))

    def __len__(self):
        return self.config["samples_per_epoch"]

    def __getitem__(self, index):
        config = self.config
        index += self.epoch * len(self) + config.get("train_index_offset", 0)
        smoke_baseline = config["smoke"] and "train_local_separations" not in config
        arm, level = ("local", 1.0) if smoke_baseline else (None, None)
        if self.probe_peak_count is not None:
            arm, level = "density", self.probe_peak_count
        scene, _, _ = draw_scene(
            self.spectra,
            config["scene_seed"],
            "train",
            index,
            arm=arm,
            level=level,
            local_separations=config.get("train_local_separations", SEPARATIONS),
            local_fraction=config.get("train_local_fraction", 0.65),
        )
        return self.spectra.render(scene, paired=config["paired"])


def collate(batch):
    images, targets = zip(*batch)
    return torch.from_numpy(np.stack(images)), targets


def prepare_images(images, resolution, device):
    images = images.to(device, non_blocking=True)
    # Share a scale across windows to preserve relative gain. Map one spectrum
    # to three identical channels for RF-DETR's existing image backbone.
    scale = images[:, :1].abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    images = images / scale
    if images.shape[1] == 1:
        images = images.expand(-1, 3, -1, -1)
    if images.shape[-2:] != (resolution, resolution):
        images = torch.nn.functional.interpolate(
            images,
            size=(resolution, resolution),
            mode="bilinear",
            antialias=True,
        )
    return images


def trajectory_arrays(prediction, head, image_size=IMAGE_SIZE):
    paths = trajectory(prediction, head)[0].float().cpu().numpy() * image_size
    scores = prediction["pred_logits"][0, :, 0].float().sigmoid().cpu().numpy()
    return paths, scores


def loss_scalars(loss, parts):
    values = {"loss": loss, **parts}
    numbers = torch.stack([value.detach() for value in values.values()]).cpu().tolist()
    return dict(zip(values, numbers))


def mean_scalars(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


@torch.no_grad()
def validate(model, criterion, config, samples):
    model.eval()
    criterion.eval()
    losses, recovered = [], []
    dense_hits = dense_predictions = dense_targets = dense_spectra = 0
    for image, path, wide_groups, dense in samples:
        image = prepare_images(
            torch.from_numpy(image[None]), config["resolution"], config["device"]
        )
        targets = [training_target(path, config["device"])]
        prediction = model(image)
        loss, parts = training_loss(
            prediction, targets, criterion, config["head"],
            shape_loss_factor=config.get("shape_loss_factor", 1.0),
        )
        losses.append(loss_scalars(loss, parts))
        if wide_groups is None and not dense:
            continue
        paths, scores = trajectory_arrays(prediction, config["head"])
        selected = paths[scores >= FIXED_SCORE]
        _, matched = assign(*pairwise_cost(selected, path, RELAXED_TOLERANCE_XY))
        if wide_groups is not None:
            recovered.extend(cluster_hits(wide_groups, matched))
        if dense:
            dense_hits += len(matched)
            dense_predictions += len(selected)
            dense_targets += len(path)
            dense_spectra += 1
    metrics = {f"validation_{key}": value for key, value in mean_scalars(losses).items()}
    if recovered:
        metrics["validation_wide_pair_recovery_3px"] = float(np.mean(recovered))
    if dense_spectra:
        metrics.update(
            validation_dense_f1_3px=2 * dense_hits / (dense_predictions + dense_targets),
            validation_dense_recall_3px=dense_hits / dense_targets,
            validation_dense_fp_per_spectrum_3px=(dense_predictions - dense_hits)
            / dense_spectra,
        )
    return metrics


def checkpoint_rank(metrics):
    loss = metrics["validation_loss"]
    wide = metrics.get("validation_wide_pair_recovery_3px")
    dense_f1 = metrics.get("validation_dense_f1_3px")
    if wide is None:
        return (loss,)
    if dense_f1 is None:
        return (-wide, loss)
    if wide >= RECOVERY_LEVEL:
        return (0, -dense_f1, -wide, loss)
    return (1, -wide, -dense_f1, loss)


def make_optimizer(model, config):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=1e-4
    )
    amp = config["device"] == "cuda" and config["precision"] == "fp16"
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=amp)
    return optimizer, scaler


def training_step(model, criterion, config, optimizer, scaler, images, paths):
    device = config["device"]
    images = prepare_images(images, config["resolution"], device)
    margin = np.asarray(config.get("box_margin_xy_px", BOX_MARGIN_XY), dtype=np.float32)
    crop_size = config.get("crop_size", IMAGE_SIZE)
    targets = [
        training_target(path, device, image_size=crop_size, margin=margin)
        for path in paths
    ]
    optimizer.zero_grad(set_to_none=True)
    amp = scaler.is_enabled()
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
        prediction = model(images)
        loss, parts = training_loss(
            prediction, targets, criterion, config["head"],
            shape_loss_factor=config.get("shape_loss_factor", 1.0),
        )
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    scale = scaler.get_scale()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1, error_if_nonfinite=not amp
    )
    scaler.step(optimizer)
    scaler.update()
    scalars = loss_scalars(loss, parts | {"gradient_norm": grad_norm})
    return scalars, scaler.get_scale() >= scale


def choose_gpu_batch_size(model, criterion, config, *, dataset=None, candidates=None):
    """Measure two full training steps with AdamW state on the actual device."""
    mib = 1024**2
    target_mib = config["gpu_memory_target_gib"] * 1024
    cap = min(config["batch_size"], config["samples_per_epoch"])
    if candidates is None:
        candidates = sorted({min(cap, 4), cap, *range(8, cap, 8)})
    probe_peak_count = config.get("gpu_probe_peak_count")
    if dataset is None:
        dataset = TrainingScenes(config, epoch=0, probe_peak_count=probe_peak_count)
    batch = collate([dataset[index] for index in range(max(candidates))])
    saved_weights = {
        key: value.detach().to(device="cpu", copy=True)
        for key, value in model.state_dict().items()
    }
    model.train()
    criterion.train()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    available_mib = (free + torch.cuda.memory_reserved()) / mib
    limit_mib = min(target_mib - 256, available_mib - 1024)
    trials = []

    def measure(size):
        optimizer, scaler = make_optimizer(model, config)
        images, paths = batch
        torch.cuda.reset_peak_memory_stats()
        updates = 0
        for _ in range(5):
            _, updated = training_step(
                model, criterion, config, optimizer, scaler, images[:size], paths[:size]
            )
            updates += updated
            if updates == 2:
                break
        if updates < 2:
            raise FloatingPointError(
                "GPU memory probe failed to complete two optimizer updates"
            )
        torch.cuda.synchronize()
        return torch.cuda.max_memory_reserved() / mib

    low, high = -1, len(candidates)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        while high - low > 1:
            middle = (low + high) // 2
            size = candidates[middle]
            model.load_state_dict(saved_weights)
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            try:
                reserved = measure(size)
            except torch.cuda.OutOfMemoryError:
                reserved = None
            fits = reserved is not None and reserved <= limit_mib
            trial = {"batch_size": size, "peak_reserved_mib": reserved, "fits": fits}
            trials.append(trial)
            print(f"GPU batch probe: {trial}", flush=True)
            if fits:
                low = middle
            else:
                high = middle
    model.load_state_dict(saved_weights)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    if low < 0:
        raise RuntimeError(
            f"No tested batch fits the GPU memory limit of {limit_mib:.0f} MiB"
        )
    return {
        "target_mib": target_mib,
        "probe_limit_mib": limit_mib,
        "probe_peak_count": probe_peak_count,
        "batch_size": candidates[low],
        "trials": trials,
    }


def train(model, criterion, config, output, tracker):
    started = perf_counter()
    spectra = Spectra(config.get("paired_late_view", "late"))
    monitor_samples = {}
    select_dense = config.get("select_dense_with_wide_control", False)
    select_wide = select_dense or config.get("select_wide_pair_recovery", False)
    validation = []
    for index in range(config["validation_samples"]):
        arm, level = ("local", SEPARATIONS[index % len(SEPARATIONS)])
        if index % 2:
            arm, level = "density", COUNTS[(index // 2) % len(COUNTS)]
        wide = select_wide and index % 2 == 0
        if wide:
            level = SEPARATIONS[-1]
        scene, _, _ = draw_scene(
            spectra, config["scene_seed"], "validation", index, arm, level
        )
        image, paths = spectra.render(scene, paired=config["paired"])
        dense = select_dense and arm == "density" and level >= 24
        validation.append((image, paths, scene.groups if wide else None, dense))
    return train_epochs(
        model, criterion, config, output, tracker,
        dataset_for_epoch=partial(TrainingScenes, config),
        validate_epoch=partial(validate, model, criterion, config, validation),
        monitor=partial(monitor_epoch, model, config, spectra, monitor_samples, output),
        rank_checkpoint=checkpoint_rank,
        started=started,
    )


def train_epochs(
    model, criterion, config, output, tracker, *, dataset_for_epoch,
    validate_epoch, rank_checkpoint, monitor, started,
):
    on_cuda = config["device"] == "cuda"
    optimizer, scaler = make_optimizer(model, config)
    hours = config.get("training_hours")
    deadline = started + hours * 3600 if hours is not None else float("inf")
    history = []
    best_rank = (float("inf"),)
    best_epoch = None
    interval = config["logging"]["every_epochs"]
    for epoch in range(config["epochs"]):
        model.train()
        criterion.train()
        dataset = dataset_for_epoch(epoch)
        loader = DataLoader(
            dataset,
            batch_size=config["batch_size"],
            num_workers=config["workers"],
            collate_fn=collate,
            pin_memory=on_cuda,
        )
        losses, updates, samples = [], 0, 0
        reached_deadline = False
        if on_cuda:
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for images, paths in loader:
            loss, updated = training_step(
                model, criterion, config, optimizer, scaler, images, paths
            )
            updates += updated
            samples += len(paths)
            losses.append(loss)
            if perf_counter() >= deadline and (updates or history):
                reached_deadline = True
                break
        if reached_deadline and not updates:
            print(
                "Training time budget reached. Evaluating the best checkpoint.",
                flush=True,
            )
            break
        if not updates:
            raise FloatingPointError(f"No optimizer updates in epoch {epoch + 1}")
        training_seconds = perf_counter() - start
        metrics = validate_epoch()
        val = metrics["validation_loss"]
        if not np.isfinite(val):
            raise FloatingPointError(f"Nonfinite validation loss in epoch {epoch + 1}")
        norms = [row.pop("gradient_norm") for row in losses]
        finite_norms = [value for value in norms if np.isfinite(value)]
        entry = {
            "epoch": epoch + 1,
            **mean_scalars(losses),
            **metrics,
            "gradient_norm_before_clip": float(np.mean(finite_norms)) if finite_norms else None,
            "gradient_clip_fraction": (
                float(np.mean(np.asarray(finite_norms) > 1)) if finite_norms else None
            ),
            "seconds": perf_counter() - start,
            "elapsed_training_seconds": perf_counter() - started,
            "samples": samples,
            "samples_per_second": samples / training_seconds,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "updates": updates,
            "batches": len(losses),
            "skipped_updates": len(losses) - updates,
        }
        if on_cuda:
            entry["gpu_peak_allocated_mib"] = (
                torch.cuda.max_memory_allocated() / 1024**2
            )
            entry["gpu_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024**2
        history.append(entry)
        torch.save(
            {"model": model.state_dict(), "settings": config, "epoch": epoch + 1},
            output / "last.tmp",
        )
        (output / "last.tmp").replace(output / "last.pt")
        rank = rank_checkpoint(metrics)
        if rank < best_rank:
            best_rank = rank
            best_epoch = epoch + 1
            torch.save(
                {"model": model.state_dict(), "settings": config, "epoch": epoch + 1},
                output / "best.tmp",
            )
            (output / "best.tmp").replace(output / "best.pt")
        entry["best_epoch"] = best_epoch
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(entry, flush=True)
        tracker.log(entry["epoch"], epoch_scalars(entry))
        if (
            interval
            and (epoch == 0 or (epoch + 1) % interval == 0)
            and perf_counter() < deadline
        ):
            try:
                snapshot = monitor(epoch + 1, deadline)
            except (ArithmeticError, OSError, RuntimeError, ValueError) as error:
                print(f"Monitoring failed for epoch {epoch + 1}. {error}", flush=True)
            else:
                if snapshot is not None:
                    metrics, figures = snapshot
                    print(
                        f"Refreshed monitoring plots at epoch {epoch + 1}", flush=True
                    )
                    tracker.log(epoch + 1, metrics, figures)
        if reached_deadline or perf_counter() >= deadline:
            print(
                "Training time budget reached. Evaluating the best checkpoint.",
                flush=True,
            )
            break
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"])
    # Both M02 training entry points evaluate the selected checkpoint.
    from milestone04.panels import finish_run

    finish_run(model, config, output, output / "best.pt", best["epoch"])
    return history, best["epoch"]


def benchmark_levels(config):
    if config["smoke"]:
        return {"local": (0.25, 3.0), "density": (4, 8)}
    return {"local": SEPARATIONS, "density": COUNTS}


def render_prediction_scene(config, spectra, split, arm, level, index):
    # Levels use the same scene/noise seeds. Scene identities across
    # train, calibration and test are disjoint by construction.
    scene, _, _ = draw_scene(spectra, config["scene_seed"], split, index, arm, level)
    images, truth = spectra.render(scene, paired=config["paired"])
    metadata = describe(
        spectra, scene, arm, level, PATCH_SIZE * IMAGE_SIZE / config["resolution"]
    )
    metadata.update(
        split=split,
        scene_index=index,
        noise_seed=scene.noise_seed,
        queries=config["queries"],
    )
    return images, truth, scene.groups, metadata


@torch.inference_mode()
def predict_rendered(model, config, images, truth, groups, metadata):
    device = config["device"]
    x = prepare_images(torch.from_numpy(images[None]), config["resolution"], device)
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    prediction = model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    latency = (perf_counter() - start) * 1000
    paths, scores = trajectory_arrays(prediction, config["head"])
    proposals = (
        prediction["enc_outputs"]["pred_boxes"][0, :, :2].float().cpu().numpy()
        * IMAGE_SIZE
    )
    if any(not np.isfinite(a).all() for a in (paths, scores, proposals)):
        raise FloatingPointError("Nonfinite model predictions")
    lo, hi = np.split(boxes_xyxy(truth), 2, axis=-1)
    return Prediction(
        truth,
        paths,
        scores,
        groups,
        proposals,
        (lo + hi) / 2,
        metadata | {"model_ms": latency},
    )


def predict_scene(model, config, spectra, split, arm, level, index):
    sample = render_prediction_scene(config, spectra, split, arm, level, index)
    return predict_rendered(model, config, *sample), sample[0][0]


def monitor_epoch(model, config, spectra, cache, output, epoch, deadline):
    started = perf_counter()
    model.eval()
    levels = benchmark_levels(config)
    example_keys = {
        ("local", levels["local"][0]): "tight_pair",
        ("local", levels["local"][-1]): "wide_pair",
        ("density", levels["density"][-1]): "dense",
    }
    by_level = defaultdict(list)
    examples = {}
    for arm, values in levels.items():
        for level in values:
            for index in range(config["logging"]["scenes_per_level"]):
                if perf_counter() >= deadline:
                    return None
                key = (arm, level, index)
                if key not in cache:
                    cache[key] = render_prediction_scene(
                        config, spectra, "monitor", *key
                    )
                sample = cache[key]
                record = predict_rendered(model, config, *sample)
                by_level[arm, level].append(record)
                if index == 0 and (arm, level) in example_keys:
                    examples[example_keys[arm, level]] = sample[0][0], record
    return save_monitor_snapshot(
        output, config["device"], epoch, by_level, examples, started, deadline
    )


def predict_with_spectra(model, config, split):
    spectra = Spectra(config.get("paired_late_view", "late"))
    for arm, values in benchmark_levels(config).items():
        for level in values:
            for index in range(config["scenes_per_level"]):
                yield predict_scene(model, config, spectra, split, arm, level, index)


def predict(model, config, split):
    for record, _ in predict_with_spectra(model, config, split):
        yield record


def report(model, config, output, best_epoch):
    matplotlib.use("Agg")
    model.eval()
    cal = list(predict(model, config, "calibration"))
    threshold, cal_fp = calibrate(cal)
    diagnostic = DiagnosticReport(cal, threshold)
    result = {
        "best_epoch": best_epoch,
        "threshold": threshold,
        "calibration_fp": cal_fp,
        "target_fp": FP_BUDGET,
        "tolerance_xy_px": TOLERANCE_XY,
        "splits": {},
    }
    example_levels = {
        (arm, level)
        for arm, levels in benchmark_levels(config).items()
        for level in (levels[0], levels[-1])
    }
    with (output / "scene_metadata.jsonl").open("w") as metadata:
        for record in cal:
            print(json.dumps(record.metadata), file=metadata)
        for split in ("test", "shifted"):
            by_level = defaultdict(list)
            for record, spectrum in predict_with_spectra(model, config, split):
                key = (record.metadata["arm"], record.metadata["level"])
                by_level[key].append(record)
                print(json.dumps(record.metadata), file=metadata)
                if record.metadata["scene_index"] == 0 and key in example_levels:
                    save_keypoint_plot(spectrum, record, output)
            result["splits"][split] = [
                dict(
                    arm=arm,
                    level=level,
                    **summarize(records, threshold),
                    median_model_ms=float(
                        np.median([r.metadata["model_ms"] for r in records])
                    ),
                )
                for (arm, level), records in by_level.items()
            ]
            diagnostic.add_split(split, by_level)
    (output / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    diagnostic.save(output, best_epoch, config["device"])
    return result


def plot_results(history, result, output):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for key, label in (("loss", "Train"), ("validation_loss", "Validation")):
        axes[0].plot(
            [r["epoch"] for r in history],
            [r[key] for r in history],
            marker="o",
            label=label,
        )
    axes[0].set(xlabel="Epoch", ylabel="Mean loss")
    axes[0].legend()
    for split, rows in result["splits"].items():
        local = [r for r in rows if r["arm"] == "local"]
        density = [r for r in rows if r["arm"] == "density"]
        axes[1].plot(
            [r["level"] for r in local],
            [r["cluster_recovery"] for r in local],
            "o-",
            label=split,
        )
        axes[2].plot(
            [r["level"] for r in density],
            [r["peak_recall"] for r in density],
            "o-",
            label=split,
        )
    axes[1].set(
        xlabel="Initial separation (linewidths)",
        ylabel="Both peaks recovered",
        ylim=(-0.03, 1.03),
    )
    axes[2].set(xlabel="Peaks per spectrum", ylabel="Peak recall", ylim=(-0.03, 1.03))
    axes[2].legend()
    fig.savefig(output / "evaluation.png", dpi=150)
    plt.close(fig)


def git_value(path, *args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def rfdetr_provenance(package_path):
    """Track the code actually imported, including uv's non-editable Git install."""
    package = distribution("rfdetr")
    checkout = package_path.parents[1]
    if package_path.parent.name == "src" and (checkout / ".git").exists():
        return {
            "rfdetr_version": package.version,
            "rfdetr_git_revision": git_value(checkout, "rev-parse", "HEAD"),
            "rfdetr_git_status": git_value(checkout, "status", "--short"),
        }
    direct_url = json.loads(package.read_text("direct_url.json") or "{}")
    return {
        "rfdetr_version": package.version,
        "rfdetr_git_revision": direct_url.get("vcs_info", {}).get("commit_id"),
        "rfdetr_git_status": None,
    }


def write_provenance(config, model_config, output):
    import rfdetr

    package_path = Path(rfdetr.__file__).resolve().parent
    provenance = {
        "config": config,
        "rfdetr_config": model_config,
        **rfdetr_provenance(package_path),
        "project_git_revision": git_value(ROOT, "rev-parse", "HEAD"),
        "project_git_status": git_value(ROOT, "status", "--short", "--untracked-files=all"),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if config["device"] == "cuda" else None,
        "reference_yaml": str(REFERENCE.relative_to(ROOT)),
        "linewidth": LINEWIDTH,
        "windows": WINDOWS,
        "paired_channels": (
            ["standard", "early", config.get("paired_late_view", "late")]
            if config["paired"]
            else ["standard"]
        ),
        "fid_noise_std": NOISE_STD,
        "time_fractions": FRACTIONS,
        "patch_size_px": PATCH_SIZE * config.get("crop_size", IMAGE_SIZE) / config["resolution"],
        "box_margin_xy_px": config.get("box_margin_xy_px", BOX_MARGIN_XY.tolist()),
    }
    (output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--head", choices=("A", "B"), required=True)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path, help="Warm-start model weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), help="Override the config device"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One CPU optimizer update and short evaluation",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    config.update(head=args.head, paired=args.paired, smoke=args.smoke)
    if args.device is not None:
        config["device"] = args.device
        if args.device == "cpu":
            config["precision"] = "fp32"
    if args.smoke:
        config.update(
            device="cpu",
            precision="fp32",
            epochs=1,
            samples_per_epoch=1,
            validation_samples=1,
            batch_size=1,
            scenes_per_level=1,
            workers=0,
        )
        if args.init_checkpoint is None:
            config.update(resolution=64, queries=12)
    config["logging"] = logging_settings(config)
    matplotlib.use("Agg")
    if config.get("paired_late_view", "late") not in {"late", "tail"}:
        raise ValueError("paired_late_view must be late or tail")
    for key in ("training_hours", "gpu_memory_target_gib"):
        if key in config and (not np.isfinite(config[key]) or config[key] <= 0):
            raise ValueError(f"{key} must be finite and positive")
    if "shape_loss_factor" in config:
        factor = config["shape_loss_factor"]
        if args.head != "B" or not np.isfinite(factor) or factor < 0:
            raise ValueError("shape_loss_factor requires head B and a finite nonnegative value")
    if "gpu_probe_peak_count" in config and config["gpu_probe_peak_count"] not in COUNTS:
        raise ValueError("gpu_probe_peak_count must be a benchmark density count")
    if config["device"] not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if config["precision"] not in {"fp32", "fp16"}:
        raise ValueError("precision must be fp32 or fp16")
    if config["device"] == "cpu" and config["precision"] != "fp32":
        raise ValueError("Mixed precision in this trainer requires CUDA")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Use the locked GPU environment on a GPU host."
        )
    if (
        config["resolution"] % 32
        or config["queries"] > (config["resolution"] // 16) ** 2
    ):
        raise ValueError("Use a multiple of 32 and at most one query per encoder cell")
    if not args.smoke and config["queries"] < max(COUNTS):
        raise ValueError("Use at least as many queries as the highest density")
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["model_seed"])
    model, criterion, model_config = build(
        config["head"],
        config["device"],
        config["resolution"],
        config["queries"],
        keypoint_loss_weight=config.get("keypoint_loss_weight", 1.0),
    )
    if args.init_checkpoint is not None:
        if args.init_checkpoint.resolve().parent == args.output.resolve():
            raise ValueError("Use a new output directory when warm-starting")
        initial = torch.load(
            args.init_checkpoint, map_location="cpu", weights_only=True
        )
        model.load_state_dict(initial["model"])
        config.update(
            init_checkpoint=str(args.init_checkpoint), init_epoch=initial["epoch"]
        )
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if "gpu_memory_target_gib" in config and config["device"] == "cuda":
        probe = choose_gpu_batch_size(model, criterion, config)
        config["batch_size_cap"] = config["batch_size"]
        config["batch_size"] = probe["batch_size"]
        (output / "batch_probe.json").write_text(json.dumps(probe, indent=2) + "\n")
        print(f"Selected GPU batch size {config['batch_size']}", flush=True)
    provenance = write_provenance(config, model_config, output)
    with WandbLog(output, provenance) as tracker:
        history, best_epoch = train(model, criterion, config, output, tracker)
        result = report(model, config, output, best_epoch)
        plot_results(history, result, output)
        log_final(tracker, output, result, history[-1]["epoch"])
    print(
        f"Calibration FP/spectrum {result['calibration_fp']:.3f}. Reports in {output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
