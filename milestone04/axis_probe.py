"""Where does M04I need fine sampling? Change x and y separately, with frozen weights."""

import argparse
from hashlib import sha256 as image_digest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from milestone02.data import Spectra
from milestone02.density_benchmark import sha256
from milestone02.evaluation import pairwise_cost
from milestone02.realistic_density import draw_scene
from milestone02.train import prepare_images
from milestone03.train import write_json
from milestone04.grid_probe import freeze_image, predict
from milestone04.grid_results import matches, paired
from milestone04.metrics import SCORE, TOLERANCES
from milestone04.model import keep_first_slot, load_detector
from milestone04.overlap_metrics import center_cells, match, split_fraction
from milestone04.overlap_scenes import pair_scene, save_arrays

OUTPUT = Path("outputs/04_grid/conv_review")
AXES = {"x": (1, 2), "y": (2, 1)}


def keep_stronger(logits, axis):
    """Keep one slot-0 candidate per horizontal or vertical pair of grid cells."""
    batch, n, _ = logits.shape
    side = int(n**0.5)
    scores = logits.amax(-1).reshape(batch, side, side)
    if axis == "y":
        scores = scores.transpose(1, 2)
    pairs = scores.reshape(batch, side, side // 2, 2)
    winner = pairs.argmax(-1, keepdim=True)
    keep = torch.zeros_like(pairs, dtype=torch.bool).scatter_(-1, winner, True)
    keep = keep.reshape(batch, side, side)
    if axis == "y":
        keep = keep.transpose(1, 2)
    return logits.masked_fill(~keep.reshape(batch, n, 1), -torch.inf)


def blur(memory, axis):
    """Average neighbors on one axis, then restore the decoder's original grid."""
    batch, n, width = memory.shape
    side = int(n**0.5)
    features = memory.transpose(1, 2).reshape(batch, width, side, side)
    pooled = F.avg_pool2d(features, AXES[axis])
    restored = F.interpolate(pooled, size=side, mode="bilinear", align_corners=False)
    return restored.flatten(2).transpose(1, 2).contiguous()


@torch.inference_mode()
def outputs(model, image):
    """Reuse the same feature map and change only one decoder input at a time."""
    head = model.transformer
    inputs = prepare_images(torch.from_numpy(image[None]), 512, "cpu")
    with freeze_image(model, inputs):
        baseline = {}
        rows = {"full": predict(model, inputs, capture=baseline)}
        for axis, (height, width) in AXES.items():

            def restrict(_, args, logits, axis=axis):
                return keep_stronger(logits, axis)

            def smooth(_, args, axis=axis):
                content, memory = args
                return content, blur(memory, axis)

            with head.enc_out_class_embed[0].register_forward_hook(restrict):
                result = predict(model, inputs)
                y, x = np.divmod(result["token"], 128)
                ids = (y // height) * 128 + x // width
                assert len(np.unique(ids)) == 256
                rows["limit_" + axis] = result
            with head.base.decoder.register_forward_pre_hook(smooth):
                changed = {}
                result = predict(model, inputs, capture=changed)
                np.testing.assert_array_equal(result["token"], rows["full"]["token"])
                torch.testing.assert_close(
                    changed["boxes"], baseline["boxes"], rtol=0, atol=0
                )
                rows["blur_" + axis] = result
    return rows


def replay(model, image, checkpoint_digest, path):
    """Keep the five predictions for each expensive forward, including for plots."""
    digest = image_digest(image.tobytes()).hexdigest()
    if path.exists():
        with np.load(path) as cache:
            if cache["checkpoint"] != checkpoint_digest or cache["image"] != digest:
                raise ValueError(f"Different weights or input at {path}")
            return {
                name: {key: cache[f"{name}_{key}"] for key in ("paths", "scores")}
                for name in cache["modes"]
            }
    rows = outputs(model, image)
    arrays = {
        f"{name}_{key}": values[key]
        for name, values in rows.items()
        for key in ("paths", "scores")
    }
    save_arrays(
        path, modes=list(rows), image=digest, checkpoint=checkpoint_digest, **arrays
    )
    return rows


def alone(centers, x, y):
    cells = np.floor(centers / [x, y])
    _, ids, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return counts[ids] == 1


def follow_starts(rows, truth):
    """Follow the same two decoder ranks through both changes to the feature map."""
    tol = TOLERANCES["strict"]
    original = rows["full"]["paths"]
    ids, _ = match(
        *pairwise_cost(original[:, :1], truth[:, :1], tol), np.arange(len(original))
    )
    if (ids < 0).any():
        return None
    result = {"ranks": ids.tolist(), "starts_retained": True}
    for mode in ("full", "blur_x", "blur_y"):
        paths = rows[mode]["paths"][ids]
        if (np.abs(paths[:, 0] - truth[:2, 0]) > tol).any():
            result["starts_retained"] = False
        result[mode] = float(split_fraction(paths, truth)[-1])
    return result


def gap_summary(pairs):
    """The denominator is fixed across all three versions of each spectrum."""
    cases = [row for row in pairs if row is not None]
    if not cases:
        return {"pairs": 0}
    result = {"pairs": len(cases)}
    for mode in ("full", "blur_x", "blur_y"):
        result[mode] = {
            "median": float(np.median([row[mode] for row in cases])),
            "smaller_than_original": sum(row[mode] < row["full"] for row in cases),
        }
    return result


def measure(rows, truth, inside):
    """Use all Q to avoid score calibration effects. Also report the usual cutoff."""
    results = {}
    tol = TOLERANCES["strict"]
    for mode, row in rows.items():
        metrics = {}
        paths = row["paths"]
        keep = np.flatnonzero(row["scores"] >= SCORE)
        if inside is None:
            cost, valid = pairwise_cost(paths, truth, tol)
            for name, ids in (("late", np.arange(len(paths))), ("late_scored", keep)):
                hits, _ = match(cost, valid, ids)
                metrics[name] = [int((hits >= 0).all()), 1]
        else:
            hit, _ = matches(paths, truth)
            scored, _ = matches(paths[keep], truth)
            total = int(inside.sum())
            metrics["recall"] = [int(hit[inside].sum()), total]
            metrics["recall_scored"] = [int(scored[inside].sum()), total]
            if mode == "full":
                centers = center_cells(truth)
                shared = inside & ~alone(centers, 4, 4)
                geometry = {}
                for x, y in ((2, 4), (4, 2), (2, 2)):
                    separated = shared & alone(centers, x, y)
                    geometry[f"{x}x{y}"] = [
                        int(separated.sum()),
                        int((separated & ~hit).sum()),
                    ]
                metrics["geometry"] = geometry
        results[mode] = metrics
    return results


def summarize(rows, key):
    counts = {mode: np.asarray([r[mode][key] for r in rows]) for mode in rows[0]}
    draws = np.random.default_rng(413).integers(len(rows), size=(10000, len(rows)))
    result = {}
    for mode, values in counts.items():
        hits, targets = values.sum(0).tolist()
        result[mode] = {"hits": hits, "targets": targets, "rate": hits / targets}
    for stage in ("limit", "blur"):
        result[stage + "_x_minus_y"] = paired(
            counts[stage + "_x"], counts[stage + "_y"], draws
        )
    return result


def run(checkpoint, output, ordinary, late):
    if min(ordinary, late) < 1:
        raise ValueError("Use at least one ordinary spectrum and one late split")
    cache = output / "replay"
    cache.mkdir(exist_ok=True, parents=True)
    model, config = load_detector(checkpoint, "cpu")
    if (
        config["variant"] != "M04I"
        or config["smoke"]
        or config["checkpoint_epoch"] != 100
    ):
        raise ValueError("Use the trained M04I final checkpoint")
    keep_first_slot(model)
    spectra = Spectra(crop_size=512)
    report = {
        "checkpoint": str(checkpoint),
        "sha256": sha256(checkpoint),
        "score": SCORE,
    }
    report["linewidth_xy"] = np.abs(
        spectra.xy(spectra.hz(np.array([256.0, 256.0])) + spectra.linewidth) - 256
    ).tolist()
    gaps = []
    for case, n in (("ordinary", ordinary), ("late", late)):
        rows = []
        for i in range(n):
            if case == "ordinary":
                # Extra validation spectra, separate from the benchmark and training.
                scene, inside, _ = draw_scene(
                    spectra,
                    config["scene_seed"],
                    "validation",
                    100 + i,
                    200,
                    "hotspots",
                )
            else:
                # Same 64 late splits used in the training curves.
                scene = pair_scene(spectra, 1024 + 2 * i, "late")
                inside = None
            image, truth = spectra.render(scene)
            predictions = replay(
                model, image, report["sha256"], cache / f"{case}_{i:03d}.npz"
            )
            rows.append(measure(predictions, truth, inside))
            if case == "late":
                gaps.append(follow_starts(predictions, truth))
            print(f"{case} {i + 1}/{n}", flush=True)
        key = "late" if case == "late" else "recall"
        report[key] = summarize(rows, key)
        report[key + "_scored"] = summarize(rows, key + "_scored")
        report[case + "_rows"] = rows
        if case == "ordinary":
            report["geometry"] = {
                name: np.sum(
                    [r["full"]["geometry"][name] for r in rows], axis=0
                ).tolist()
                for name in rows[0]["full"]["geometry"]
            }
        write_json(output / f"{case}.json", rows)
    report["gap_rows"] = gaps
    report["original_starts"] = gap_summary(gaps)
    report["retained_starts"] = gap_summary(
        [row for row in gaps if row and row["starts_retained"]]
    )
    write_json(output / "axes.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--ordinary", type=int, default=32)
    parser.add_argument("--late", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.checkpoint, args.output, args.ordinary, args.late)
