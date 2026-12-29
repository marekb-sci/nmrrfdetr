"""Disposable convolutional encoders for testing the M04 detector interface on CPU.

Each encoder returns a list containing one 256-channel map, ready for RF-DETR's
mask and position code. The convolutional weights have no accuracy claims.
"""

import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    def forward(self, x):
        return F.gelu(x + self.branch(x))


def readout():
    """Same final local mixing and pointwise normalization for all prototypes."""
    from rfdetr.models.backbone.projector import LayerNorm

    return nn.Sequential(Residual(64), nn.Conv2d(64, 256, 1), LayerNorm(256))


class ResNetStages(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18

        net = resnet18(weights=None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])

    def forward(self, x):
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class StandardPyramid(nn.Module):
    """Project stages 4, 8, 16, 32 onto a single 64-channel stride-4 grid."""

    def __init__(self, name):
        super().__init__()
        if name == "resnet18":
            widths = [64, 128, 256, 512]
            self.encoder = ResNetStages()
        elif name == "convnextv2_atto":
            from transformers import ConvNextV2Backbone, ConvNextV2Config

            widths = [40, 80, 160, 320]
            config = ConvNextV2Config(
                image_size=512,
                hidden_sizes=widths,
                depths=[2, 2, 6, 2],
                out_indices=[1, 2, 3, 4],
            )
            self.encoder = ConvNextV2Backbone(config)
        else:
            raise ValueError(f"Unknown backbone {name}")
        self.lateral = nn.ModuleList(nn.Conv2d(w, 64, 1) for w in widths)
        self.out = readout()

    def forward(self, x):
        stages = self.encoder(x)
        if hasattr(stages, "feature_maps"):
            stages = stages.feature_maps
        features = [project(f) for project, f in zip(self.lateral, stages, strict=True)]
        fused = features[-1]
        for fine in reversed(features[:-1]):
            fused = fine + F.interpolate(fused, size=fine.shape[-2:], mode="nearest")
        return [self.out(fused)]


def pack_pixels(image, stride_xy):
    """Store every value of each nonoverlapping cell in a separate channel."""
    sx, sy = stride_xy
    batch, channels, height, width = image.shape
    cells = image.reshape(batch, channels, height // sy, sy, width // sx, sx)
    return cells.permute(0, 1, 3, 5, 2, 4).flatten(1, 3)


def stage(inputs, width, stride, blocks):
    return nn.Sequential(
        nn.Conv2d(inputs, width, kernel_size=stride, stride=stride),
        *(Residual(width) for _ in range(blocks)),
    )


class ShortEncoder(nn.Module):
    """Hold the fine grid or take one extra step down and back for context.

    Two residual blocks at twice the width and half the height and width have
    the same convolution cost as two on the fine map. Both use a fine skip.
    """

    def __init__(self, *, coarse=True, raw=True, stride_xy=(4, 4)):
        super().__init__()
        sx, sy = self.stride_xy = stride_xy
        self.raw = raw
        self.stem = stage(1, 32, 2, 1)
        self.fine = stage(32, 64, (sy // 2, sx // 2), 2)
        if coarse:
            self.context = nn.Sequential(stage(64, 128, 2, 2), nn.Conv2d(128, 64, 1))
        else:
            self.context = nn.Sequential(Residual(64), Residual(64))
        inputs = 128 + (sx * sy if raw else 0)
        self.fusion = nn.Conv2d(inputs, 64, 1)
        self.out = readout()

    def forward(self, image):
        # prepare_images repeats the same normalized spectrum three times.
        original = image[:, :1]
        fine = self.fine(self.stem(original))
        context = self.context(fine)
        if context.shape[-2:] != fine.shape[-2:]:
            context = F.interpolate(
                context, size=fine.shape[-2:], mode="bilinear", align_corners=False
            )
        parts = [fine, context]
        if self.raw:
            parts.append(pack_pixels(original, self.stride_xy))
        return [self.out(self.fusion(torch.cat(parts, dim=1)))]
