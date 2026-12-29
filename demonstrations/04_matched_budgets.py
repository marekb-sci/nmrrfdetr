"""Compare parameter and arithmetic budgets at stride 4 on one 200-peak scene.

Run on CPU from the repository root. No optimizer or parameter updates.
See docs/milestones/04_matched-budgets.md for the designs and limitations.
"""

import argparse
import gc
from pathlib import Path
from weakref import WeakValueDictionary

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.flop_counter import (
    FlopCounterMode,
    sdpa_backward_flop_count,
    sdpa_flop_count,
)

from demonstrations.m04_convolutions import Residual, ShortEncoder, stage
from milestone02.model import training_loss
from milestone02.train import prepare_images
from milestone03.train import write_json
from milestone03.training import HotspotScenes, target_for
from milestone04.config import SINGLE_SLOT, initial_weights, read_config
from milestone04.model import build_detector

OUTPUT = Path("outputs/04_grid/conv_review/matches")
# Width at strides 2 / 4 / 8 and residual block count at stride 2.
# Only "training" has a preceding full-resolution stage.
SIZES = {
    "M04K": None,
    "small": (32, 64, 128, 1),
    "parameter": (176, 320, 656, 1),
    "joint": (320, 64, 128, 12),
    "forward": (440, 880, 1760, 1),
    "training": (240, 272, 384, 9),
}


class CheckpointBlock(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, features):
        if self.training:
            return checkpoint(self.module, features, use_reentrant=False)
        return self.module(features)


def partial_unet(name, checkpointed):
    """Change the widths of the partial U-Net, preserving its three fusion inputs."""
    from rfdetr.models.backbone.projector import LayerNorm

    a, b, c, n = SIZES[name]
    encoder = ShortEncoder()
    if name == "training":
        encoder.stem = nn.Sequential(*stage(1, 192, 1, 5), *stage(192, a, 2, n))
    else:
        encoder.stem = stage(1, a, 2, n)
    encoder.fine = stage(a, b, 2, 2)
    encoder.context = nn.Sequential(stage(b, c, 2, 2), nn.Conv2d(c, b, 1))
    encoder.fusion = nn.Conv2d(2 * b + 16, b, 1)
    encoder.out = nn.Sequential(Residual(b), nn.Conv2d(b, 256, 1), LayerNorm(256))
    if checkpointed:
        for branch in [encoder.stem, encoder.fine, encoder.context[0], encoder.out]:
            for i, layer in enumerate(branch):
                if isinstance(layer, Residual):
                    branch[i] = CheckpointBlock(layer)
    return encoder


def measure(model, criterion, images, truth):
    """Use the same CPU flash-attention formulas as the GPU counter in torch 2.8."""
    counts = {}

    def track(query, key, value, *args, **kwargs):
        f = sdpa_flop_count(query, key, value)
        # Only encoder attention has a sequence this long in M04K.
        if query[2] in (4097, 16388):
            s = str(query[2])
            counts[s] = counts.get(s, 0) + f
        return f

    def backward(grad, query, key, value, *args, **kwargs):
        return sdpa_backward_flop_count(grad, query, key, value)

    mapping = {
        torch.ops.aten._scaled_dot_product_flash_attention_for_cpu: track,
        torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward: backward,
    }
    # Keep weak references so tensors released during forward do not count.
    # This is a CPU diagnostic. CUDA peak memory requires a separate device test.
    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    saved = WeakValueDictionary()

    def pack(tensor):
        value = tensor.detach()
        saved[id(value)] = value
        return value

    model.train()
    criterion.train()
    params = sum(p.numel() for p in model.parameters())
    stats = {
        "parameters": params,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "backbone_parameters": sum(p.numel() for p in model.backbone.parameters()),
        "fp32_state_mib": params * 16 / 1024**2,
    }
    with FlopCounterMode(display=False, custom_mapping=mapping) as counter:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            output = model(images)
        stats["forward_gflops"] = counter.get_total_flops() / 1e9
        stats["attention_by_length_gflops"] = {k: v / 1e9 for k, v in counts.items()}
        # A tensor and its views can share one backing storage.
        storage_bytes = {}
        for value in saved.values():
            storage = value.untyped_storage()
            if storage.data_ptr() not in weights:
                storage_bytes[storage.data_ptr()] = storage.nbytes()
        stats["fp32_saved_storage_mib"] = sum(storage_bytes.values()) / 1024**2
        assert model.transformer.token_ids.unique().numel() == 256
        assert output["pred_keypoints"].shape[:3] == (1, 256, 6)
        loss, _ = training_loss(output, [truth], criterion, "A")
        loss.backward()
        stats["training_gflops"] = counter.get_total_flops() / 1e9
    assert torch.isfinite(loss)
    stats["gradient_parameters"] = sum(
        p.numel() for p in model.parameters() if p.grad is not None
    )
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    return stats


def run(folder, names, checkpointed):
    common, variants = read_config(SINGLE_SLOT)
    c = (
        common
        | variants["M04K"]
        | {
            "device": "cpu",
            "precision": "fp32",
            "activation_checkpointing": checkpointed,
        }
    )
    fixture, truth = HotspotScenes(c, epoch=0, probe=True)[0]
    image = prepare_images(torch.as_tensor(fixture[None]), 512, "cpu")
    truth = target_for(truth, "cpu")
    torch.manual_seed(c["model_seed"])
    model, criterion, _ = build_detector(c, initial_weights(c))
    folder.mkdir(exist_ok=True, parents=True)
    # Measure M04K before replacing its backbone, even if it was listed last.
    for name, shape in SIZES.items():
        if name not in names:
            continue
        model.zero_grad(set_to_none=True)
        if name != "M04K":
            torch.manual_seed(c["model_seed"])
            model.backbone[0].encoder = partial_unet(name, checkpointed)
            model.backbone[0].projector = nn.Identity()
        gc.collect()
        print("Measuring", name, flush=True)
        row = measure(model, criterion, image, truth)
        row.update(
            architecture=name, activation_checkpointing=checkpointed, shape=shape
        )
        if name == "training":
            row["stride_one"] = [192, 5]
        print(row, flush=True)
        filename = name + ("_checkpointed.json" if checkpointed else ".json")
        write_json(folder / filename, row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--models", nargs="+", choices=list(SIZES), default=list(SIZES))
    parser.add_argument("--no-checkpointing", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.output, args.models, not args.no_checkpointing)
