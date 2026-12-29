"""Compare candidate Milestone 04 designs on one CPU fixture, without an optimizer."""

import gc
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from demonstrations.m04_patches import (
    dense_grid,
    fitted_kernel,
    patch_products,
    patch_projection,
    starting_point,
)
from milestone02.model import training_loss
from milestone02.train import prepare_images
from milestone03.model import build_detector as build_reference
from milestone03.training import HotspotScenes, target_for
from milestone04.config import read_config
from milestone04.model import build_detector


def check_gradients(model, name):
    """Check that the new branches can start learning from the transferred weights."""
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    if name in ("M04A", "M04E", "M04F"):
        proposals = model.transformer
        assert proposals.readout.weight.grad.norm() > 0
        # A zero readout blocks the first gradient to the recurrent weights.
        assert proposals.gru.weight_hh.grad.norm() == 0
    if name in ("M04D", "M04E", "wide12"):
        encoder = model.backbone[0].encoder.encoder
        projection = encoder.embeddings.patch_embeddings.projection
        first, second = projection.weight.grad.chunk(2)
        assert first.norm() > 0 and second.norm() > 0
        assert not torch.equal(first, second)
        if name != "wide12":
            # The first new block begins as an identity. Its scales can move.
            block = encoder.encoder.layer[3]
            assert block.layer_scale1.lambda1.grad.norm() > 0
            assert block.layer_scale2.lambda1.grad.norm() > 0


def measure(name, config, weights, images, targets):
    """Count matrix and convolution operations. Each model sees the same 200 peaks."""
    torch.manual_seed(config["model_seed"])
    builder = build_reference if name == "M03B" else build_detector
    model, criterion, _ = builder(config, weights)
    if name == "center_only":
        kernel = fitted_kernel(
            patch_projection(model).weight.detach(), patch_products(config)
        )
        dense_grid(model, kernel, zero_border=True)

    model.train()
    criterion.train()
    torch.manual_seed(config["model_seed"])
    with (
        sdpa_kernel(SDPBackend.MATH),
        FlopCounterMode(display=False) as counter,
    ):
        output = model(images)
        forward = counter.get_total_flops()
        loss, _ = training_loss(output, targets, criterion, "A")
        loss.backward()
    assert torch.isfinite(loss)
    check_gradients(model, name)

    params = sum(p.numel() for p in model.parameters())
    stats = {
        "parameters": params,
        "fp32_adamw_with_gradients_mib": params * 16 / 1024**2,
        "forward_gflops": forward / 1e9,
        "forward_loss_backward_gflops": counter.get_total_flops() / 1e9,
    }
    winners = 4 * model.transformer.token_ids + model.transformer.slot_ids
    paths = output["pred_keypoints"][..., :2].detach() * 512
    return stats, winners, paths


def main():
    torch.set_num_threads(2)
    config, weights = starting_point()
    _, variants = read_config()
    # Optional controls are probes only. The training YAML contains A–D.
    designs = {
        "M03B": {},
        **variants,
        "M04E": variants["M04D"] | {"gru_hidden": 128},
        "M04F": variants["M04C"] | {"gru_hidden": 128},
        "wide12": variants["M04D"] | {"encoder_depth": 12},
        "center_only": variants["M04B"],
    }
    image, truth = HotspotScenes(config, epoch=0, probe=True)[0]
    images = prepare_images(torch.as_tensor(image[None]), 512, "cpu")
    targets = [target_for(truth, "cpu")]

    results, initial = {}, {}
    for name, changes in designs.items():
        gc.collect()
        row, ids, paths = measure(name, config | changes, weights, images, targets)
        initial[name] = ids, paths
        if name not in ("M03B", "M04B", "M04C"):
            reference = "M04C" if name in ("M04F", "center_only") else "M03B"
            original_ids, original_paths = initial[reference]
            torch.testing.assert_close(ids, original_ids)
            torch.testing.assert_close(paths, original_paths, atol=0.001, rtol=0)
            row["initial_reference"] = reference
            row["max_abs_difference_px"] = float((paths - original_paths).abs().max())
        results[name] = row
        print(name, row, flush=True)

    output = Path("outputs/04_grid/encoder_budget.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
