"""Verify the I → slot-0 equivalence at initialization and count complete detectors.

The two original configurations both start from C. The CNNs are disposable CPU
prototypes, using the same single-slot detector. This script makes no updates.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode, sdpa_flop_count

from demonstrations.m04_convolutions import ShortEncoder, StandardPyramid
from milestone02.model import training_loss
from milestone02.train import prepare_images
from milestone03.train import write_json
from milestone03.training import HotspotScenes, target_for
from milestone04.axis_probe import OUTPUT
from milestone04.config import CONTINUATION, SINGLE_SLOT, initial_weights, read_config
from milestone04.model import build_detector, keep_first_slot


def attention_cost(query, key, value, *args, **kwargs):
    # In torch 2.8 the built-in formula covers CUDA flash attention only.
    return sdpa_flop_count(query, key, value)


@torch.no_grad()
def count(model, image):
    model.eval()
    # RF-DETR passes slices of learned embeddings to the decoder. Keep the
    # FLOP counter from registering autograd hooks on those views in no_grad.
    trainable = [p for p in model.parameters() if p.requires_grad]
    model.requires_grad_(False)
    result = {}
    mapping = {
        torch.ops.aten._scaled_dot_product_flash_attention_for_cpu: attention_cost
    }

    def observe(_, args):
        features = args[0][0]
        assert features.shape[:2] == (1, 256)
        height, width = features.shape[-2:]
        result.update(
            map_hw=[height, width],
            tokens=height * width,
            candidates=height * width * model.transformer.slots,
            backbone_gflops=counter.get_total_flops() / 1e9,
        )

    try:
        with (
            FlopCounterMode(display=False, custom_mapping=mapping) as counter,
            model.transformer.register_forward_pre_hook(observe),
        ):
            output = model(image)
    finally:
        for parameter in trainable:
            parameter.requires_grad_(True)
    paths = output["pred_keypoints"]
    assert paths.shape[:3] == (1, 256, 6) and torch.isfinite(paths).all()
    if model.transformer.slots == 1:
        assert model.transformer.token_ids.unique().numel() == 256
    result.update(
        parameters=sum(p.numel() for p in model.parameters()),
        backbone_parameters=sum(p.numel() for p in model.backbone.parameters()),
        forward_gflops=counter.get_total_flops() / 1e9,
    )
    return result


def check_gradients(model, criterion, image, target):
    """Run the actual six-point loss without an optimizer or a parameter update."""
    model.train()
    model.zero_grad(set_to_none=True)
    loss, _ = training_loss(model(image), [target], criterion, "A")
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.backbone[0].encoder.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    head = model.transformer.base
    for layer in (head.enc_output[0], head.enc_out_class_embed[0]):
        assert layer.weight.grad.norm() > 0
    model.zero_grad(set_to_none=True)


def build(path, name, weights):
    common, variants = read_config(path)
    config = common | variants[name] | {"device": "cpu", "precision": "fp32"}
    torch.manual_seed(config["model_seed"])
    model, criterion, _ = build_detector(config, weights)
    return model, criterion


def prototypes():
    yield "resnet18", StandardPyramid("resnet18")
    yield "convnextv2_atto", StandardPyramid("convnextv2_atto")
    yield "flat4", ShortEncoder(coarse=False)
    yield "short4_no_raw", ShortEncoder(raw=False)
    yield "short4", ShortEncoder()
    yield "short_x2_y4", ShortEncoder(stride_xy=(2, 4))
    yield "short_x4_y2", ShortEncoder(stride_xy=(4, 2))
    yield "short2", ShortEncoder(stride_xy=(2, 2))


def run(output):
    common, _ = read_config(SINGLE_SLOT)
    weights = initial_weights(common)
    fixture, truth = HotspotScenes(common, epoch=0, probe=True)[0]
    image = prepare_images(torch.as_tensor(fixture[None]), 512, "cpu")
    target = target_for(truth, "cpu")
    results = {}
    reference, _ = build(CONTINUATION, "M04I", weights)
    results["M04I"] = count(reference, image)
    print("M04I", results["M04I"], flush=True)
    keep_first_slot(reference)
    detector, criterion = build(SINGLE_SLOT, "M04K", weights)
    torch.testing.assert_close(
        reference.state_dict(), detector.state_dict(), atol=0, rtol=0
    )
    del reference, weights
    results["M04K"] = count(detector, image)
    print("M04K", results["M04K"], flush=True)

    # Each prototype includes its own projection. Keep RF-DETR's masks, position
    # encoding, proposal heads, learned content queries and decoder in place.
    backbone = detector.backbone[0]
    backbone.projector = nn.Identity()
    for name, encoder in prototypes():
        backbone.encoder = encoder
        results[name] = count(detector, image)
        check_gradients(detector, criterion, image, target)
        print(name, results[name], flush=True)

    output.mkdir(exist_ok=True, parents=True)
    write_json(output / "budget.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.output)
