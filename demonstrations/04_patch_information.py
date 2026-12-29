"""Separate spatial spacing from within-cell detail in the actual M04 spectra."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from demonstrations.m04_convolutions import pack_pixels
from milestone03.train import write_json
from milestone04.axis_probe import OUTPUT
from milestone04.overlap_scenes import BLOCK, DATA_ID, ROOT

STRIDES = [(8, 8), (4, 4), (2, 4), (4, 2), (2, 2)]


def means(images, sx, sy):
    """Return one signed intensity per cell, at the same origin as the detector."""
    n, h, w = images.shape
    return images.reshape(n, h // sy, sy, w // sx, sx).mean((2, 4))


def compare_images(root):
    """Difference before per-spectrum normalization. The other 198 peaks cancel."""
    fractions = {f"{sx}x{sy}": [] for sx, sy in STRIDES}
    for first in range(0, 256, BLOCK):
        with (
            np.load(root / "inputs" / f"late_{first:04d}.npz") as late,
            np.load(root / "inputs" / f"summed_{first:04d}.npz") as single,
        ):
            for block, name in ((late, "late"), (single, "summed")):
                assert block["data_id"] == DATA_ID and block["case"] == name
                np.testing.assert_array_equal(
                    block["index"], np.arange(first, first + BLOCK)
                )
            np.testing.assert_array_equal(late["truth"][:, 2:], single["truth"][:, 1:])
            delta = late["images"][:, 0].astype(float) - single["images"][:, 0]
        power = np.square(delta).sum((1, 2))
        for sx, sy in STRIDES:
            reduced = means(delta, sx, sy)
            # Repeating the average over the cell multiplies its energy by the area.
            ratio = np.square(reduced).sum((1, 2)) * sx * sy / power
            fractions[f"{sx}x{sy}"].extend(ratio.tolist())
    return {
        key: {
            "quartiles": np.percentile(values, [25, 50, 75]).tolist(),
            "per_scene": values,
        }
        for key, values in fractions.items()
    }


def projection(run, image):
    checkpoint = torch.load(
        run / "last.pt", map_location="cpu", mmap=True, weights_only=True
    )
    config = checkpoint["settings"]
    assert config["variant"] == run.name and checkpoint["epoch"] == 100
    key = "backbone.0.encoder.encoder.embeddings.patch_embeddings.projection."
    kernel, bias = (checkpoint["model"][key + name] for name in ("weight", "bias"))
    # All three channels are identical. Each filter sees just p² independent values.
    p = config["patch_size_px"]
    matrix = kernel.double().sum(dim=1).flatten(1)
    singular = torch.linalg.svdvals(matrix)
    stride = config["stride_px"]
    pad = (p - stride) // 2
    response = F.conv2d(
        image.expand(-1, 3, -1, -1), kernel, bias, stride=stride, padding=pad
    )
    pixels = F.unfold(image, p, padding=pad, stride=stride).double()
    if p == stride:
        torch.testing.assert_close(
            pack_pixels(image, (p, p)).flatten(2).double(), pixels
        )
    recovered = torch.linalg.pinv(matrix) @ (
        response.double().flatten(2) - bias[:, None]
    )
    return {
        "patch": p,
        "stride": stride,
        "rank": int(torch.linalg.matrix_rank(matrix)),
        "condition_number": float(singular[0] / singular[-1]),
        "relative_rms": float((recovered - pixels).norm() / pixels.norm()),
    }


def run(directories, root, output):
    with np.load(root / "inputs" / "late_0000.npz") as data:
        image = torch.from_numpy(data["images"][10:11])
    image = image / image.abs().max()
    report = {
        "data": DATA_ID,
        "projection": {d.name: projection(d, image) for d in directories},
        "block_mean_energy": compare_images(root),
    }
    output.mkdir(exist_ok=True, parents=True)
    write_json(output / "patch_information.json", report)
    print(report["projection"])
    for name, row in report["block_mean_energy"].items():
        print(name, row["quartiles"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.runs, args.root, args.output)
