"""CPU planning check for overlapping patches using M03B and its saved replay."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from milestone02.data import Spectra
from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.evaluation import assign, pairwise_cost
from milestone02.realistic_density import CROP_SIZE, STRICT_XY
from milestone03.model import load_detector
from milestone04.metrics import SCORE, TOLERANCES, label_predictions, path_metrics


def baseline_scores(data, config, split):
    """Measure M03B on the same hotspot ellipses and gates as the M04 curves."""
    spectra = Spectra(crop_size=CROP_SIZE)
    scenes = [
        s
        for s in FrozenDensityBenchmark(config).scenes
        if s["split"] == split and s["layout"] == "hotspots" and s["count"] == 200
    ]
    records = []
    for i, scene in enumerate(scenes):
        record = SimpleNamespace(
            paths=data["paths"][i],
            scores=data["scores"][i],
            truth=data["truth"][i],
            metadata={"region": data["region"][i]},
        )
        label_predictions(record, scene, config["scene_seed"], spectra)
        records.append(record)
    for gate, tolerance in TOLERANCES.items():
        row = path_metrics(records, SCORE, tolerance)
        print(
            f"M03B · {split} · {gate} · score ≥ {SCORE} · hotspot "
            f"P {row['inside_precision']:.2%} R {row['inside_recall']:.2%} "
            f"F1 {row['inside_f1']:.2%}"
        )


def occupancy(centers, stride):
    """Count all true box centers in each target's cell, including background."""
    cells = np.floor(centers / stride).astype(int)
    _, ids, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return counts[ids]


def summarize(data):
    """Rematch M03B's top 200, then count hotspot hits in fixed target subsets."""
    totals = np.zeros(3, dtype=int)
    hits = np.zeros(3, dtype=int)
    for i, centers in enumerate(data["box_centers"]):
        coarse = occupancy(centers, 16)
        fine = occupancy(centers, 8)
        np.testing.assert_array_equal(coarse, data["box_cell_occupancy"][i])
        assert (fine <= coarse).all()
        group = np.select([coarse == 1, fine == 1], [0, 1], default=2)
        inside = data["region"][i]
        keep = np.argsort(-data["scores"][i], kind="stable")[:200]
        cost, valid = pairwise_cost(data["paths"][i, keep], data["truth"][i], STRICT_XY)
        _, matched = assign(cost, valid)
        totals += np.bincount(group[inside], minlength=3)
        hits += np.bincount(group[matched[inside[matched]]], minlength=3)
    return hits, totals


def crowded_cells(data, stride):
    """Count cells with at least one hotspot target and more than four centers."""
    cells = targets = 0
    for centers, inside in zip(data["box_centers"], data["region"]):
        crowded = inside & (occupancy(centers, stride) > 4)
        cells += len(np.unique(np.floor(centers[crowded] / stride), axis=0))
        targets += int(crowded.sum())
    return cells, targets


@torch.inference_mode()
def probe(model, stride, windows):
    """Change one disposable CPU model in memory. Only count work and check shapes."""
    from rfdetr.models.transformer import gen_encoder_output_proposals

    encoder = model.backbone[0].encoder
    embeddings = encoder.encoder.embeddings
    projection = embeddings.patch_embeddings.projection
    assert projection.kernel_size == (16, 16)
    projection.stride = (stride, stride)
    projection.padding = ((16 - stride) // 2,) * 2
    # RF-DETR uses patch_size for the position grid and window reshapes.
    # The actual convolution keeps the checkpoint's 16 x 16 kernel.
    encoder.patch_size = embeddings.patch_size = embeddings.config.patch_size = stride
    encoder.num_windows = embeddings.config.num_windows = windows
    for layer in encoder.encoder.encoder.layer:
        layer.num_windows = windows

    side = CROP_SIZE // stride
    memory = torch.ones(1, side**2, 256)
    _, priors = gen_encoder_output_proposals(
        memory, spatial_shapes=[(side, side)], unsigmoid=False
    )
    zero_priors = int((priors[..., 2] == 0).sum())

    def check_grid(module, inputs):
        assert inputs[0].shape == memory.shape

    image = torch.zeros(1, 3, CROP_SIZE, CROP_SIZE)
    first_projection = model.transformer.base.enc_output[0]
    with (
        first_projection.register_forward_pre_hook(check_grid),
        sdpa_kernel(SDPBackend.MATH),
        FlopCounterMode(display=False) as counter,
    ):
        output = model(image)
    assert output["pred_keypoints"].shape[:3] == (1, 256, 6)
    assert torch.isfinite(output["pred_keypoints"]).all()
    print(
        f"Grid {side} × {side}, windows {windows} × {windows}, "
        f"{zero_priors} zero priors, {counter.get_total_flops() / 1e9:.2f} GFLOPs"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Milestone 03 batch containing M03B")
    batch = parser.parse_args().batch
    torch.set_num_threads(2)
    checkpoint = batch / "M03B/last.pt"
    digest = sha256(checkpoint)
    model, config = load_detector(checkpoint, device="cpu")
    model.requires_grad_(False)
    labels = ("alone at 16", "alone only at 8", "shared at 8")
    for split in ("validation", "test", "shifted"):
        cache = batch / "analysis/capacity" / f"M03B_{split}.npz"
        with np.load(cache) as data:
            if (
                data["checkpoint_sha256"] != digest
                or data["benchmark_sha256"] != config["eval_data_sha256"]
            ):
                raise ValueError(f"Stale M03B replay in {cache}")
            arrays = dict(data)
        baseline_scores(arrays, config, split)
        hits, totals = summarize(arrays)
        for label, h, n in zip(labels, hits, totals):
            print(f"{split} · {label} · {h}/{n} strict matches at 200")
        for stride in (16, 8):
            cells, targets = crowded_cells(arrays, stride)
            print(
                f"{stride} px · {cells} cells with 5+ centers · {targets} hotspot targets"
            )
        counts = [np.bincount(tokens, minlength=1024) for tokens in arrays["token"]]
        selected = np.asarray(counts)
        print(
            f"Four winners · {(selected == 4).sum()}/{(selected > 0).sum()} selected tokens"
        )
    for stride, windows in ((16, 2), (8, 2), (8, 4)):
        probe(model, stride, windows)
