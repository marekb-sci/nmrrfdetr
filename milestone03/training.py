"""Paired hotspot scenes, effective-batch updates and a shared CUDA memory probe."""

import gc
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from milestone02.data import Spectra, rng_for
from milestone02.model import training_loss, training_target
from milestone02.train import collate, make_optimizer, prepare_images
from milestone02.train_realistic_density import CROP_SIZE, MARGIN_XY, MAX_PEAKS, render
from milestone03.model import build_detector


class HotspotScenes(Dataset):
    def __init__(self, config, epoch, *, probe=False):
        self.config = config
        self.first = config["first_train_index"] + epoch * config["samples_per_epoch"]
        self.probe = probe
        self.spectra = Spectra(crop_size=CROP_SIZE)

    def __len__(self):
        return self.config["samples_per_epoch"]

    def __getitem__(self, index):
        if self.probe:
            split, count = "fixtures", MAX_PEAKS
        else:
            index += self.first
            split = "train"
            rng = rng_for(self.config["scene_seed"], split, index).spawn(1)[0]
            count = int(rng.choice(self.config["train_peak_counts"]))
        images, truth, *_ = render(
            self.spectra, self.config, split, index, count, "hotspots"
        )
        return images, truth


def target_for(path, device):
    return training_target(path, device, image_size=CROP_SIZE, margin=MARGIN_XY)


def update(model, criterion, config, optimizer, scaler, images, paths):
    """One AdamW attempt, including all microbatches and a single gradient clip."""
    device = config["device"]
    size = config["microbatch_size"]
    total_peaks = sum(map(len, paths))
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0
    for start in range(0, len(paths), size):
        chunk = paths[start : start + size]
        inputs = prepare_images(images[start : start + size], CROP_SIZE, device)
        targets = [target_for(path, device) for path in chunk]
        with torch.autocast(device, dtype=torch.float16, enabled=scaler.is_enabled()):
            loss, _ = training_loss(model(inputs), targets, criterion, "A")
            # RF-DETR divides each term by the number of targets. Preserve this
            # denominator when 100- and 200-peak scenes share an effective batch.
            loss = loss * (sum(map(len, chunk)) / total_peaks)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        scaler.scale(loss).backward()
        total_loss += loss.detach()

    scale = scaler.get_scale()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1, error_if_nonfinite=not scaler.is_enabled()
    )
    scaler.step(optimizer)
    scaler.update()
    return total_loss.item(), scaler.get_scale() >= scale


def train_epoch(
    model, criterion, config, optimizer, scaler, epoch, *, dataset_class=HotspotScenes
):
    model.train()
    criterion.train()
    cuda = config["device"] == "cuda"
    loader = DataLoader(
        dataset_class(config, epoch),
        batch_size=config["batch_size"],
        collate_fn=collate,
        num_workers=config["workers"],
        pin_memory=cuda,
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    losses, updates, gradients = [], 0, {}
    for images, paths in loader:
        loss, updated = update(
            model, criterion, config, optimizer, scaler, images, paths
        )
        losses.append(loss)
        updates += updated
        if updated and not gradients and hasattr(model.transformer, "slots"):
            base = model.transformer.base
            for name, layers in (
                ("projection", base.enc_output),
                ("score", base.enc_out_class_embed),
            ):
                gradients[name] = [layer.weight.grad.norm().item() for layer in layers]
    if not updates:
        raise FloatingPointError(f"No optimizer updates in epoch {epoch + 1}")
    seconds = perf_counter() - started
    stats = {
        "loss": float(np.mean(losses)),
        "updates": updates,
        "skipped_updates": len(losses) - updates,
        "samples": len(loader.dataset),
        "seconds": seconds,
        "samples_per_second": len(loader.dataset) / seconds,
    }
    if cuda:
        stats["gpu_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024**2
    if gradients:
        stats["first_update_slot_gradient_norms"] = gradients
    return stats


def measure_memory(config, initial_weights, batch, *, builder=build_detector):
    """Discard this model after observing two complete updates with optimizer state."""
    torch.manual_seed(config["model_seed"])
    torch.cuda.reset_peak_memory_stats()
    model, criterion, _ = builder(config, initial_weights)
    model.train()
    criterion.train()
    optimizer, scaler = make_optimizer(model, config)
    updates = 0
    for _ in range(5):
        _, updated = update(model, criterion, config, optimizer, scaler, *batch)
        updates += updated
        if updates == 2:
            if config.get("stride_px") == 4:
                # Check the FP32 evaluation pass with optimizer state still live.
                model.eval()
                with torch.inference_mode():
                    model(prepare_images(batch[0][:1], CROP_SIZE, config["device"]))
            torch.cuda.synchronize()
            return torch.cuda.max_memory_reserved() / 1024**2
    raise FloatingPointError(
        "The memory probe could not complete two optimizer updates"
    )


class NoBatchFits(RuntimeError):
    """All candidate microbatches exceeded the current free-memory limit."""


def probe_batch(config, variants, initial_weights, *, builder=build_detector):
    """Try divisors of the effective batch until every model fits the same size."""
    effective = config["batch_size"]
    scenes = HotspotScenes(config, epoch=0, probe=True)
    batch = collate([scenes[i] for i in range(effective)])
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    limit = min(config["gpu_memory_target_gib"] * 1024 - 256, free / 1024**2 - 1024)
    trials = []
    largest = min(effective, config.get("max_microbatch_size", effective))
    for size in range(largest, 0, -1):
        if effective % size:
            continue
        for name, variant in variants.items():
            trial = config | variant | {"microbatch_size": size}
            gc.collect()
            torch.cuda.empty_cache()
            try:
                peak = measure_memory(trial, initial_weights, batch, builder=builder)
            except torch.cuda.OutOfMemoryError:
                peak = None
            fits = peak is not None and peak <= limit
            trials.append(
                {
                    "variant": name,
                    "microbatch_size": size,
                    "peak_reserved_mib": peak,
                    "fits": fits,
                }
            )
            print(f"Memory probe {trials[-1]}", flush=True)
            if not fits:
                break
        else:
            gc.collect()
            torch.cuda.empty_cache()
            return {
                "microbatch_size": size,
                "limit_mib": limit,
                "peak_count": MAX_PEAKS,
                "trials": trials,
            }
    raise NoBatchFits(f"No shared microbatch fits the {limit:.0f} MiB memory limit")
