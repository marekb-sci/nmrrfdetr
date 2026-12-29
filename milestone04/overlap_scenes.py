"""Plant a designated pair in a 512 px hotspot and preserve the other 198 peaks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from milestone02.data import Scene, Spectra
from milestone02.realistic_density import CROP_SIZE, draw_scene_parameters, in_hotspots
from reference_code.spectra_generation.torch_data_generator_v2 import (
    process_states_numpy,
)
from trajectory_acquisition import FRACTIONS, WINDOWS

DATA_ID = "m04-overlap-512-v1"
ROOT = Path("outputs/04_overlap") / DATA_ID
REFERENCE = Path("outputs/01_peak_trajectories")
SEED = 4202601
BLOCK = 16
SINGLES = ("summed", "one_line")
WIDE = {
    "late": "wide",
    "early": "early_wide",
    "random": "random_wide",
    "reverse": "reverse_wide",
    "timing": "timing_wide",
    "original": "original_wide",
}
CASES = (
    "late",
    "early",
    "random",
    "reverse",
    "original",
    "summed",
    "middle",
    "timing",
    "one_line",
    *WIDE.values(),
)
EXAMPLES = ("shared_start_late_divergence", "nearly_coincident_curves")


def separation_axis(scene, case, axis, linewidth):
    """Translate the two paths so their separation stays at least three linewidths."""
    if case == "early":
        return axis
    if case in ("reverse", "timing"):
        return np.array([-axis[1], axis[0]])
    drift = (scene.displacement[1] - scene.displacement[0]) / linewidth
    drift /= np.linalg.norm(drift)
    if case == "original":
        return drift
    # Random motion. Move perpendicular to the relative drift and choose
    # the side towards which the relative bend points.
    direction = np.array([-drift[1], drift[0]])
    bend = (scene.bend[1] - scene.bend[0]) / linewidth
    return direction if direction @ bend >= 0 else -direction


def pair_scene(spectra, index, case):
    """Use the same scene index across cases. Only the first two peaks change."""
    split = "test" if index % 2 == 0 else "shifted"
    scene, _, centers, radii = draw_scene_parameters(
        spectra, SEED, split, index // 2, 200, "hotspots"
    )
    rng = np.random.default_rng([SEED, index, 200])
    # Stay inside one ellipse, even after moving the starts apart by three linewidths.
    angle, direction = rng.uniform(0, 2 * np.pi, 2)
    point = centers[index // 2 % 2] + (
        0.75 * np.sqrt(rng.random()) * radii * [np.cos(angle), np.sin(angle)]
    )
    center = spectra.hz(point)
    axis = np.array([np.cos(direction), np.sin(direction)])
    unit = axis * spectra.linewidth
    # In each path the larger displacement component is 1.2 axis linewidths.
    # No constant path can meet the strict gate for either member.
    step = 1.2 * unit / np.abs(axis).max()
    signs = np.array([[-1], [1]])
    scene.groups[1] = 0
    # Apply offsets before rounding to simulator precision. This keeps the two
    # traversals of a reversed segment identical at corresponding times.
    scene.start = scene.start.astype(np.float64)
    scene.start[:2] = center
    separated = case.endswith("_wide")
    case = case.removesuffix("_wide")
    if case == "random":
        # Preserve ordinary motions, including stationary + moving. Exclude two stationary.
        if not scene.displacement[:2].any():
            scene.displacement[0] = rng.uniform(-1.25, 1.25, 2) * spectra.linewidth
            scene.bend[0] = rng.uniform(-0.4, 0.4, 2) * spectra.linewidth
    elif case in ("late", "early", "middle", "wide"):
        separation = {"wide": 3.0, "middle": 1.5}.get(case, 0.0)
        scene.start[:2] += signs * (separation / 2) * unit
        scene.displacement[:2] = signs * step
        scene.bend[:2] = scene.displacement[:2] * (0.25 if case == "early" else -0.25)
    elif case == "reverse":
        # Same line segment and box center. They cross at exactly half time.
        scene.start[:2] += signs * step / 2
        scene.displacement[:2] = -signs * step
        scene.bend[:2] = 0
    elif case == "timing":
        # Same start, end and geometric segment. One moves earlier, one later.
        scene.start[:2] -= step / 2
        scene.displacement[:2] = step
        scene.bend[:2] = signs * step / 4
    elif case == "original":
        if scene.family != "quadratic":
            raise ValueError("The original M01 trajectories are quadratic")
        source = REFERENCE / EXAMPLES[0] / "metadata.json"
        if source.exists():
            peaks = json.loads(source.read_text())["peaks"]
        else:
            # A fresh checkout can render the panel without running the M01 demo.
            from dataclasses import asdict
            from importlib import import_module

            scenes = import_module("demonstrations.01_peak_trajectories").SCENES
            example = next(item for item in scenes if item.name == EXAMPLES[0])
            peaks = [asdict(peak) for peak in example.peaks]
        for i, peak in enumerate(peaks):
            scene.displacement[i] = peak["displacement_hz"]
            scene.bend[i] = peak["bend_hz"]
            scene.amplitude[i] = peak["a0"]
            scene.gain_drop[i] = peak["gain_drop"]
    elif case in SINGLES:
        # Identical tracks add to one with the summed amplitude. Use either
        # a stationary peak or the straight, constant-speed path of "timing".
        amp = scene.amplitude[:2]
        scene.gain_drop[1] = np.average(scene.gain_drop[:2], weights=amp)
        scene.amplitude[1] = amp.sum()
        scene.displacement[1] = scene.bend[1] = 0
        if case == "one_line":
            scene.start[1] -= step / 2
            scene.displacement[1] = step
        return Scene(
            scene.start[1:],
            scene.displacement[1:],
            scene.bend[1:],
            scene.amplitude[1:],
            scene.gain_drop[1:],
            np.arange(199),
            scene.noise_seed,
            scene.family,
        )
    else:
        raise ValueError(case)
    if separated:
        direction = separation_axis(scene, case, axis, spectra.linewidth)
        scene.start[:2] += signs * 1.5 * direction * spectra.linewidth
    if not in_hotspots(spectra.xy(scene.start[:2]), centers, radii).all():
        raise ValueError("A designated peak left its hotspot")
    return scene


def original_examples(spectra):
    """Reprocess the saved M01 FIDs at native 512 sampling, without resizing an image."""
    row, col = spectra.origin
    for name in EXAMPLES:
        with np.load(REFERENCE / name / "scene.npz") as data:
            np.testing.assert_array_equal(data["target_time_fractions"], FRACTIONS)
            truth = spectra.xy(data["targets_f1_f2_hz"])
            np.testing.assert_allclose(
                truth, data["targets_xy_px"] * [1, 2] + [128, 0], atol=1e-4, rtol=0
            )
            for view in ("noisy", "clean"):
                full = process_states_numpy(
                    *data[f"{view}_fid"],
                    **spectra.direct,
                    **spectra.indirect,
                    **WINDOWS["standard"],
                )
                x = full[row : row + 512, col : col + 512].astype("float32")
                old = data[f"{view}_single"][0]
                np.testing.assert_allclose(
                    x[::2, 128:384], old, atol=1e-6 * abs(old).max(), rtol=0
                )
                yield f"{name}_{view}", x[None], truth


def save_arrays(path, **arrays):
    # A partial block should never be mistaken for a finished one on restart.
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def blocks(count):
    if count <= 0 or count % BLOCK:
        raise ValueError(f"Use a positive multiple of {BLOCK} background spectra")
    yield "fixtures", 0
    for first in range(0, count, BLOCK):
        for case in CASES:
            yield case, first


def generate(root, count, cases=CASES):
    directory = root / "inputs"
    directory.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    spectra = Spectra(crop_size=CROP_SIZE)
    for case, first in blocks(count):
        if case != "fixtures" and case not in cases:
            continue
        path = directory / f"{case}_{first:04d}.npz"
        if path.exists():
            continue
        if case == "fixtures":
            family, images, truth = zip(*original_examples(spectra))
            indices = np.arange(len(truth))
        else:
            step = 2 if case.startswith("original") else 1
            indices = np.arange(first, first + BLOCK, step)
            scenes = [pair_scene(spectra, int(i), case) for i in indices]
            family = [scene.family for scene in scenes]
            images, truth = zip(*(spectra.render(scene) for scene in scenes))
        save_arrays(
            path,
            data_id=DATA_ID,
            case=case,
            index=indices,
            family=family,
            images=np.stack(images),
            truth=np.stack(truth),
        )
        print(f"Rendered {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=256)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    generate(args.output, args.scenes, args.cases)
