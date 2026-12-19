"""Probe A-single and B-single loss scales on matching CPU batches."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import yaml

from milestone02.data import IMAGE_SIZE
from milestone02.model import build, training_target, trajectory
from milestone02.train import (
    TrainingScenes,
    collate,
    make_optimizer,
    prepare_images,
    training_step,
)


def gradient_norm(gradients):
    return sum(g.float().square().sum() for g in gradients if g is not None).sqrt().item()


def measure_batch(model, criterion, head, batch, backbone):
    images, paths = batch
    targets = [training_target(path, "cpu") for path in paths]
    output = model(prepare_images(images, IMAGE_SIZE, "cpu"))
    assignments = []
    with criterion.matcher.register_forward_hook(
        lambda _module, _args, result: assignments.append(result)
    ):
        losses = criterion(output, targets)
    weighted = {
        key: value * criterion.weight_dict[key]
        for key, value in losses.items()
        if key in criterion.weight_dict
    }
    total = sum(weighted.values())
    predictions = trajectory(output, head)
    estimate = torch.cat([predictions[b, p] for b, (p, _) in enumerate(assignments[0])])
    truth = torch.cat([
        target["keypoints"][t, :, :2] for target, (_, t) in zip(targets, assignments[0])
    ])
    error = estimate - truth
    anchor = error[:, :1].abs().mean()
    # Use the same offset arithmetic as the training objective for the B probe.
    estimated_offsets = estimate[:, 1:] - estimate[:, :1]
    true_offsets = truth[:, 1:] - truth[:, :1]
    shape = (estimated_offsets - true_offsets).abs().mean()
    row = {"anchor_px": anchor.item() * IMAGE_SIZE, "shape_px": shape.item() * IMAGE_SIZE}
    if head == "A":
        xy = sum(v for key, v in weighted.items() if key.startswith("loss_keypoints_l1"))
        layers = [output, *output.get("aux_outputs", []), output.get("enc_outputs", {})]
        points = [layer["pred_keypoints"] for layer in layers if "pred_keypoints" in layer]
        gradients = torch.autograd.grad(xy, points, retain_graph=True, allow_unused=True)
        # Remove the per-trajectory common translation from the native xy gradients.
        used = [
            (point, grad - grad.mean(dim=-2, keepdim=True))
            for point, grad in zip(points, gradients)
            if grad is not None
        ]
        shape_gradients = torch.autograd.grad(
            [p for p, _ in used], backbone, [g for _, g in used],
            retain_graph=True, allow_unused=True,
        )
        row["native_xy"] = xy.item()
    else:
        shape_gradients = torch.autograd.grad(
            10 * shape, backbone, retain_graph=True, allow_unused=True
        )
        total = total + 10 * (anchor + shape)
        row["weighted_b_shape"] = 10 * shape.item()
    total_gradients = torch.autograd.grad(total, backbone, allow_unused=True)
    return row | {
        "total": total.item(),
        "backbone_shape_grad": gradient_norm(shape_gradients),
        "backbone_total_grad": gradient_norm(total_gradients),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = Path("milestone02/configs/wide_density_comparison.yaml")
    config = yaml.safe_load(source.read_text())
    config.update(device="cpu", precision="fp32", paired=False, smoke=False)
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["model_seed"])
    dataset = TrainingScenes(config, epoch=0)
    replay_starts = range(0, 64, 4)
    probe_starts = range(80, len(dataset), 320)
    train_batches = [collate([dataset[i + j] for j in range(4)]) for i in replay_starts]
    probe_batches = [collate([dataset[i + j] for j in range(4)]) for i in probe_starts]
    results = {}
    for head in ("A", "B"):
        init_path = Path(f"outputs/02_crowding/{head}_single/best.pt")
        checkpoint = torch.load(init_path, map_location="cpu", weights_only=True)
        model, criterion, _ = build(
            head, "cpu", config["resolution"], config["queries"],
            keypoint_loss_weight=config["keypoint_loss_weight"],
        )
        model.load_state_dict(checkpoint["model"])
        run_config = config | {"head": head}
        optimizer, scaler = make_optimizer(model, run_config)
        backbone = [
            param for name, param in model.named_parameters()
            if name.removeprefix("detector.").startswith("backbone.") and param.requires_grad
        ]
        stages = {}
        for stage in ("initial", "early_replay"):
            if stage == "early_replay":
                model.train()
                criterion.train()
                for images, paths in train_batches:
                    training_step(
                        model, criterion, run_config, optimizer, scaler, images, paths
                    )
            model.eval()
            criterion.eval()
            rows = [
                measure_batch(model, criterion, head, batch, backbone)
                for batch in probe_batches
            ]
            summary = {key: median(r[key] for r in rows) for key in rows[0]}
            stages[stage] = {"median": summary, "batches": rows}
            print(head, stage, summary, flush=True)
        results[head] = {
            "checkpoint": str(init_path), "epoch": checkpoint["epoch"], "stages": stages
        }
    a = results["A"]["stages"]["early_replay"]["median"]
    b = results["B"]["stages"]["early_replay"]["median"]
    report = {
        "config": str(source),
        "scene_seed": config["scene_seed"],
        "train_index_offset": config["train_index_offset"],
        "batch_size": 4,
        "replay_batch_start_indices": list(replay_starts),
        "probe_batch_start_indices": list(probe_starts),
        "early_replay_coordinate_to_shape_loss_ratio": (
            a["native_xy"] / b["weighted_b_shape"]
        ),
        "early_replay_backbone_shape_gradient_ratio": (
            a["backbone_shape_grad"] / b["backbone_shape_grad"]
        ),
        "heads": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
