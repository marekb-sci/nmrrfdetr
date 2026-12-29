"""Intervene on frozen M04 models, reusing one backbone pass per spectrum and model."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.realistic_density import CROP_SIZE, prediction_arrays
from milestone02.train import prepare_images, trajectory_arrays
from milestone04.model import load_detector
from milestone04.overlap_scenes import save_arrays

NAMES = ("M04C", "M04I", "M04J")
# The decoder samples each feature map at its own native resolution.
MAP_FIELDS = (
    "memory_key_padding_mask",
    "pos",
    "level_start_index",
    "spatial_shapes",
    "spatial_shapes_hw",
    "valid_ratios",
)


class FixedFeatures(nn.Module):
    """Use one real backbone output for repeated calls on this image only."""

    def __init__(self, features):
        super().__init__()
        self.features = features

    def forward(self, _):
        return self.features


@contextmanager
def freeze_image(model, image):
    from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

    backbone = model.backbone
    model.backbone = FixedFeatures(backbone(nested_tensor_from_tensor_list(image)))
    try:
        yield
    finally:
        model.backbone = backbone


def thin_grid(logits, offset):
    """Allow one of four lattice phases. The decoder still sees the complete map."""
    side = int(logits.shape[1] ** 0.5)
    valid = torch.zeros(side, side, dtype=torch.bool, device=logits.device)
    row, col = divmod(offset, 2)
    valid[row::2, col::2] = True
    return logits.masked_fill(~valid.reshape(1, -1, 1), -torch.inf)


def spatial_winners(logits, limit):
    """Keep the strongest one or two locations in each 2 × 2 block of slot 0."""
    batch, n, _ = logits.shape
    half = int(n**0.5) // 2
    cells = logits.amax(-1).reshape(batch, half, 2, half, 2)
    blocks = cells.transpose(2, 3).reshape(batch, half, half, 4)
    ids = blocks.topk(limit, dim=-1).indices
    keep = torch.zeros_like(blocks, dtype=torch.bool).scatter_(-1, ids, True)
    grid = keep.reshape(batch, half, half, 2, 2).transpose(2, 3)
    return logits.masked_fill(~grid.reshape(batch, n, 1), -torch.inf)


@contextmanager
def candidates(head, mode):
    """Change which logits may win in top-Q. Do not retrain the classifiers."""

    def restrict(module, args, logits):
        if isinstance(mode, int):
            return thin_grid(logits, mode)
        if module is not head.enc_out_class_embed[0]:
            return torch.full_like(logits, -torch.inf)
        if mode == "slot0":
            return logits
        return spatial_winners(logits, {"best1": 1, "best2": 2}[mode])

    with ExitStack() as stack:
        for classifier in head.enc_out_class_embed:
            stack.enter_context(classifier.register_forward_hook(restrict))
        yield


def smooth_memory(memory):
    """Coarsen features only, retaining the exact sampling coordinates and grid size."""
    batch, n, channels = memory.shape
    side = int(n**0.5)
    features = memory.transpose(1, 2).reshape(batch, channels, side, side)
    pooled = F.avg_pool2d(features, 2)
    restored = F.interpolate(pooled, size=side, mode="bilinear", align_corners=False)
    return restored.flatten(2).transpose(1, 2).contiguous()


def predict(
    model,
    image,
    *,
    capture=None,
    boxes=None,
    feature_map=None,
    smooth=False,
    zero_points=False,
):
    """All interventions happen before entering the first decoder layer."""

    def edit(_, args, kwargs):
        content, memory = args
        if capture is not None:
            capture["boxes"] = kwargs["refpoints_unsigmoid"].clone()
            capture["feature_map"] = memory, {key: kwargs[key] for key in MAP_FIELDS}
        if boxes is not None:
            kwargs["refpoints_unsigmoid"] = boxes
        if feature_map is not None:
            memory, geometry = feature_map
            kwargs.update(geometry)
        if zero_points:
            kwargs["init_kp_ref_xy"] = torch.zeros_like(kwargs["init_kp_ref_xy"])
        if smooth:
            memory = smooth_memory(memory)
        return (content, memory), kwargs

    head = model.transformer
    with head.base.decoder.register_forward_pre_hook(edit, with_kwargs=True):
        output = model(image)
    paths, scores, centers = prediction_arrays(output, "A", CROP_SIZE)
    initial, _ = trajectory_arrays(output["enc_outputs"], "A", CROP_SIZE)
    return {
        "paths": paths,
        "scores": scores,
        "centers": centers,
        "initial": initial,
        "token": head.token_ids[0].numpy(),
        "slot": head.slot_ids[0].numpy(),
    }


def block_controls(model, image):
    """Preserve strong locations even when two neighbors belong to the same 8 px cell."""
    rows = {}
    for limit in (1, 2):
        mode = f"best{limit}"
        with candidates(model.transformer, mode):
            test = predict(model, image)
        y, x = np.divmod(test["token"], CROP_SIZE // 4)
        cells = (y // 2) * (CROP_SIZE // 8) + x // 2
        assert not test["slot"].any() and np.bincount(cells).max() <= limit
        rows[mode] = test
    return rows


@torch.inference_mode()
def interventions(models, images):
    image = prepare_images(torch.from_numpy(images[None]), CROP_SIZE, "cpu")
    variants = {}
    refs = {}
    with ExitStack() as stack:
        for name, model in models.items():
            stack.enter_context(freeze_image(model, image))
            capture = {}

            def save_logits(_, args, logits, target=capture):
                target["slot0"] = logits[0].amax(-1).numpy()

            first = model.transformer.enc_out_class_embed[0]
            with first.register_forward_hook(save_logits):
                base = predict(model, image, capture=capture)
            variants[name] = base
            refs[name] = capture["boxes"]
            base["references"] = refs[name][0].numpy() * CROP_SIZE
            zeroed = predict(model, image, zero_points=True)
            for key in ("paths", "scores"):
                np.testing.assert_array_equal(zeroed[key], base[key])
            for mode in ("slot0", 0, 1, 2, 3):
                with candidates(model.transformer, mode):
                    test = predict(model, image)
                if mode == "slot0":
                    assert not test["slot"].any()
                    if not base["slot"].any():
                        # Masking other slots can change topk order within an exact tie.
                        scores = capture["slot0"]
                        np.testing.assert_array_equal(
                            scores[base["token"]], scores[test["token"]]
                        )
                        if np.array_equal(base["token"], test["token"]):
                            np.testing.assert_array_equal(base["paths"], test["paths"])
                else:
                    side = CROP_SIZE // (8 if name == "M04C" else 4)
                    y, x = np.divmod(test["token"], side)
                    assert ((y % 2 * 2 + x % 2) == mode).all()
                variants[f"{name}_{mode}"] = test
            if name != "M04C":
                for mode, test in block_controls(model, image).items():
                    variants[f"{name}_{mode}"] = test

            # Isolate access to local feature detail from candidate generation.
            changed = predict(model, image, smooth=True)
            for key in ("centers", "initial", "token", "slot"):
                np.testing.assert_array_equal(changed[key], base[key])
            variants[f"{name}_smooth"] = changed

        # Transfer ranked adjusted boxes. Decoder weights, content and memory stay together.
        for name, model in models.items():
            for source, boxes in refs.items():
                if name == source:
                    continue
                variants[f"{name}_from_{source}"] = predict(model, image, boxes=boxes)
    return variants


def replay(directories, output, splits, count):
    if tuple(d.name for d in directories) != NAMES:
        raise ValueError(f"Provide the run directories in the order {NAMES}")
    models = {}
    digests = []
    for path in directories:
        checkpoint = path / "last.pt"
        model, config = load_detector(checkpoint)
        if (
            config["variant"] != path.name
            or config["smoke"]
            or config["queries"] != 256
            or config["checkpoint_epoch"] != config["epochs"]
        ):
            raise ValueError(f"Check the model at {path}")
        if path.name != "M04C" and config["init_sha256"] != digests[0]:
            raise ValueError("Both runs must start from the supplied C")
        digests.append(sha256(checkpoint))
        models[path.name] = model
    benchmark = FrozenDensityBenchmark(config)
    benchmark.scenes = [
        s
        for s in benchmark.scenes
        if s["layout"] == "hotspots" and s["count"] == 200 and s["index"] < count
    ]
    for split in splits:
        folder = output / split
        folder.mkdir(parents=True, exist_ok=True)
        for scene, sample in benchmark.samples(split, paired=False):
            index = scene["index"]
            path = folder / f"{index:03d}.npz"
            if path.exists():
                with np.load(path) as old:
                    np.testing.assert_array_equal(old["checkpoints"], digests)
                    np.testing.assert_array_equal(old["scene"], scene["sha256"])
                    if "M04J_best2_paths" in old:
                        continue
            start = perf_counter()
            variant = interventions(models, sample[0])
            rows = {
                key + "_" + field: values
                for key, row in variant.items()
                for field, values in row.items()
            }
            save_arrays(
                path,
                **rows,
                truth=sample[1],
                region=sample[3],
                scene=scene["sha256"],
                checkpoints=digests,
            )
            print(
                f"{split} {index:02d} saved {len(variant)} conditions in {perf_counter() - start:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=3)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument(
        "--splits", nargs="+", choices=("test", "shifted"), default=["test", "shifted"]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    replay(args.runs, args.output, args.splits, args.count)
