"""RF-DETR's native keypoints and its box detector with a decoder offset readout."""

from math import isqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from milestone02.data import IMAGE_SIZE
from trajectory_acquisition import FRACTIONS

BOX_MARGIN_XY = np.array([2.0, 2.0], dtype=np.float32)


def boxes_xyxy(paths, *, image_size=IMAGE_SIZE, margin=BOX_MARGIN_XY):
    lo = paths.min(axis=1) - margin
    hi = paths.max(axis=1) + margin
    return np.concatenate([lo.clip(0, image_size), hi.clip(0, image_size)], axis=-1)


def training_target(paths, device, *, image_size=IMAGE_SIZE, margin=BOX_MARGIN_XY):
    bounds = boxes_xyxy(paths, image_size=image_size, margin=margin)
    boxes = torch.as_tensor(bounds / image_size, device=device)
    lo, hi = boxes.split(2, dim=-1)
    xy = torch.as_tensor(paths / image_size, device=device)
    return {
        "labels": torch.zeros(len(paths), dtype=torch.long, device=device),
        "boxes": torch.cat(((lo + hi) / 2, hi - lo), dim=-1),
        "keypoints": torch.cat((xy, torch.full_like(xy[..., :1], 2)), dim=-1),
    }


class BoxOffsetDetector(nn.Module):
    """Read the RF-DETR decoder features before its final classification layer."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        width = detector.class_embed.in_features
        self.offset_head = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2 * len(FRACTIONS))
        )
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)

    def forward(self, image):
        features = []

        def capture(_, inputs):
            features.append(inputs[0][-1])

        # This native layer consumes [decoder layer, batch, query, feature].
        with self.detector.class_embed.register_forward_pre_hook(capture):
            out = self.detector(image)
        offset = self.offset_head(features[0]).unflatten(-1, (len(FRACTIONS), 2))
        anchor = out["pred_boxes"][..., None, :2] + offset[..., :1, :]
        out["trajectory"] = torch.cat((anchor, anchor + offset[..., 1:, :]), dim=-2)
        return out


def build(head, device, resolution, queries, *, keypoint_loss_weight=1.0):
    from rfdetr.config import RFDETRNanoConfig, TrainConfig
    from rfdetr.models.lwdetr import (
        build_criterion_from_config,
        build_model_from_config,
    )

    config = RFDETRNanoConfig(
        device=device,
        resolution=resolution,
        positional_encoding_size=resolution // 16,
        num_queries=queries,
        num_select=queries,
        num_classes=1,
        group_detr=1,
        pretrain_weights=None,
        ia_bce_loss=False,
        use_grouppose_keypoints=head == "A",
        num_keypoints_per_class=[len(FRACTIONS)] if head == "A" else [],
    )
    training = TrainConfig(
        dataset_dir=".",
        amp_dtype=None,
        keypoint_l1_loss_coef=keypoint_loss_weight,
        keypoint_findable_loss_coef=1,
        keypoint_visible_loss_coef=1,
        keypoint_nll_loss_coef=0,
    )
    model = build_model_from_config(config, training)
    criterion, _ = build_criterion_from_config(config, training)
    if head == "B":
        model = BoxOffsetDetector(model)
    return model.to(device), criterion.to(device), config.model_dump(mode="json")


def trajectory(output, head):
    return output["pred_keypoints"][..., :2] if head == "A" else output["trajectory"]


def load_resized_weights(model, weights):
    """Transfer a checkpoint across patch-grid sizes and query counts."""
    adapted = weights.copy()
    for key, target in model.state_dict().items():
        weight = weights[key]
        if weight.shape == target.shape:
            continue
        if key.endswith(".embeddings.position_embeddings"):
            # Keep the class token and interpolate the square patch grid.
            old_side = isqrt(weight.shape[1] - 1)
            new_side = isqrt(target.shape[1] - 1)
            cls, grid = weight[:, :1], weight[:, 1:]
            grid = grid.transpose(1, 2).reshape(1, -1, old_side, old_side)
            grid = F.interpolate(grid, size=(new_side, new_side), mode="bicubic", align_corners=False)
            adapted[key] = torch.cat((cls, grid.flatten(2).transpose(1, 2)), dim=1)
        elif key.endswith(("query_feat.weight", "refpoint_embed.weight")):
            adapted[key] = weight[torch.arange(target.shape[0]) % len(weight)]
    model.load_state_dict(adapted)


def training_loss(output, targets, criterion, head, *, shape_loss_factor=1.0):
    """Return the optimized loss and the components used for reporting."""
    if head == "A":
        weighted = {
            key: value * criterion.weight_dict[key]
            for key, value in criterion(output, targets).items()
            if key in criterion.weight_dict
        }
        xy = sum(
            value for key, value in weighted.items() if key.startswith("loss_keypoints_l1")
        )
        return sum(weighted.values()), {"loss_keypoint_xy": xy}

    # Reuse the native final box assignment for B's reference and motion losses.
    assignments = []
    with criterion.matcher.register_forward_hook(
        lambda _module, _args, result: assignments.append(result)
    ):
        losses = criterion(output, targets)
    loss = sum(
        criterion.weight_dict[k] * v
        for k, v in losses.items()
        if k in criterion.weight_dict
    )
    predictions = torch.cat(
        [output["trajectory"][b, p] for b, (p, _) in enumerate(assignments[0])]
    )
    truth = torch.cat(
        [
            target["keypoints"][t, :, :2]
            for target, (_, t) in zip(targets, assignments[0])
        ]
    )
    anchor_error = (predictions[:, :1] - truth[:, :1]).abs().mean()
    predicted_offsets = predictions[:, 1:] - predictions[:, :1]
    truth_offsets = truth[:, 1:] - truth[:, :1]
    offset_error = (predicted_offsets - truth_offsets).abs().mean()
    shape_error = shape_loss_factor * offset_error
    total = loss + 10 * (anchor_error + shape_error)
    return total, {
        "loss_detection": loss,
        "loss_anchor": 10 * anchor_error,
        "loss_shape": 10 * shape_error,
        "shape_mae_px": IMAGE_SIZE * offset_error,
    }
