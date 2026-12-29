"""Verified starting checkpoint and patch helpers for the CPU demonstrations."""

from pathlib import Path

import torch

from milestone02.density_benchmark import sha256
from milestone03.train import read_config
from milestone04.patches import (
    dense_grid,
    fitted_kernel,
    grid_priors,
    patch_products,
    patch_projection,
)

__all__ = [
    "dense_grid",
    "fitted_kernel",
    "grid_priors",
    "patch_products",
    "patch_projection",
    "starting_point",
]


def starting_point():
    config, variants = read_config(Path("milestone03/configs/hotspots_512.yaml"), False)
    config.update(variants["M03B"], device="cpu", precision="fp32")
    path = Path(config["init_checkpoint"])
    assert sha256(path) == config["init_sha256"]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 195
    return config, checkpoint["model"]
