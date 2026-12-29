"""Compare patch initializations on eight hotspot validation spectra, with no updates."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from demonstrations.m04_patches import (
    dense_grid,
    fitted_kernel,
    grid_priors,
    patch_products,
    patch_projection,
    starting_point,
)
from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.evaluation import assign, pairwise_cost
from milestone02.realistic_density import STRICT_XY
from milestone03.evaluation import prediction
from milestone03.metrics import SCORE, path_metrics, proposal_coverage
from milestone03.model import build_detector


def strict_matches(record):
    """Match the top 200 across the entire spectrum, then keep the hotspot flags."""
    keep = np.argsort(-record.scores, kind="stable")[:200]
    _, targets = assign(*pairwise_cost(record.paths[keep], record.truth, STRICT_XY))
    hits = np.zeros(len(record.truth), dtype=bool)
    hits[targets] = True
    return hits[record.metadata["region"]]


def transfer_errors(original, small, products):
    """Compare filter responses on 16 further training spectra, without the common bias."""

    def norm(weights):
        # The three channels carry the same image, so their weights add.
        weights = weights.double().sum(1).flatten(1)
        return ((weights @ products) * weights).sum().sqrt()

    padded = torch.nn.functional.pad(small, (4, 4, 4, 4))
    return {
        "relative_feature_error": float(norm(original - padded) / norm(original)),
        "relative_weight_norm": float(small.norm() / original.norm()),
        "fp16_weight_rounding_error": float(
            norm(padded.half().float() - padded) / norm(original)
        ),
    }


@torch.inference_mode()
def main(batch):
    torch.set_num_threads(2)
    config, weights = starting_point()
    benchmark = FrozenDensityBenchmark(config)
    samples = [
        sample
        for scene, sample in benchmark.samples("validation", paired=False)
        if scene["layout"] == "hotspots"
    ]
    assert len(samples) == 8
    path = batch / "M03B/last.pt"
    trained = torch.load(path, map_location="cpu", weights_only=True)
    assert trained["epoch"] == 100
    assert trained["settings"]["eval_data_sha256"] == benchmark.digest
    assert trained["settings"]["init_sha256"] == config["init_sha256"]

    products = patch_products(config)
    check = patch_products(config, first=16)
    rows, hits = {}, {}
    for name in (
        "M03B_start",
        "M04B",
        "crop",
        "pool",
        "M04C",
        "strong_ridge",
        "center_only",
        "M03B_trained",
        "trained_overlap",
    ):
        torch.manual_seed(config["model_seed"])
        model, _, _ = build_detector(config, weights)
        row = {}
        if name in ("M03B_trained", "trained_overlap"):
            model.load_state_dict(trained["model"])
        if name in ("M04B", "trained_overlap"):
            dense_grid(model)
        elif name in ("crop", "pool", "M04C", "strong_ridge", "center_only"):
            original = patch_projection(model).weight
            if name == "crop":
                kernel = original[:, :, 4:12, 4:12]
            elif name == "pool":
                kernel = 4 * torch.nn.functional.avg_pool2d(original, 2)
            else:
                strength = 1e-2 if name == "strong_ridge" else 1e-4
                kernel = fitted_kernel(original, products, strength)
            row.update(transfer_errors(original, kernel, check))
            dense_grid(model, kernel, zero_border=name == "center_only")

        model.eval()
        # M03 uses a 1% border cutoff. For this CPU probe only, keep valid edge cells.
        with patch(
            "rfdetr.models.transformer.gen_encoder_output_proposals", grid_priors
        ):
            records = [prediction(model, config, sample)[1] for sample in samples]
        matched = [strict_matches(record) for record in records]
        hits[name] = np.concatenate(matched)
        row.update(
            targets=len(hits[name]),
            strict_at_200=int(hits[name].sum()),
            strict_at_200_per_scene=[int(m.sum()) for m in matched],
            strict_at_threshold=path_metrics(records, SCORE, STRICT_XY)[
                "inside_recall"
            ],
            proposal_coverage_loose=proposal_coverage(records),
        )
        rows[name] = row
        print(name, row, flush=True)

    for name, reference in (
        ("M04C", "M04B"),
        ("center_only", "M04C"),
        ("strong_ridge", "M04B"),
        ("trained_overlap", "M03B_trained"),
    ):
        rows[name]["reference"] = reference
        rows[name]["changed_target_count"] = int((hits[name] != hits[reference]).sum())
    np.testing.assert_array_equal(hits["M04C"], hits["center_only"])
    output = Path("outputs/04_grid/patch_start.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    data = {
        "benchmark_sha256": benchmark.digest,
        "trained_sha256": sha256(path),
        "rows": rows,
    }
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Milestone 03 batch containing M03B")
    main(parser.parse_args().batch)
