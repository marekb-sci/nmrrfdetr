"""What makes a late split hard? Compare the actual input to two known templates."""

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import torch
from scipy.spatial import cKDTree

from milestone02.data import Scene, Spectra
from milestone02.realistic_density import draw_scene_parameters, in_hotspots
from milestone03.train import write_json
from milestone04.close_pairs import training_scene
from milestone04.config import CONTINUATION, read_config
from milestone04.overlap_scenes import BLOCK, ROOT, pair_scene
from trajectory_acquisition import NOISE_STD

# Each binary test includes one positive and one negative on the same background.
CHOICES = {
    "early": ("early", "summed"),
    "late": ("late", "summed"),
    "early_distance": ("early", "early_half"),
    "late_distance": ("late", "late_half"),
    "two_speeds": ("timing", "one_line"),
}
CASES = ("late", "early", "summed", "timing", "one_line")


def foreground(scene, n):
    """Render just the planted peaks, with the original amplitude law and noise seed."""
    return Scene(
        scene.start[:n],
        scene.displacement[:n],
        scene.bend[:n],
        scene.amplitude[:n],
        scene.gain_drop[:n],
        scene.groups[:n],
        scene.noise_seed,
        scene.family,
    )


def unit(image):
    return image / np.linalg.norm(image)


def distinguish(a, b, observed_a, observed_b, noise):
    """Choose the closest template after normalizing away the overall amplitude."""
    direction = unit(a) - unit(b)
    result = {"distance": float(np.linalg.norm(direction))}
    for label, x, y in (
        ("crowded", observed_a, observed_b),
        ("isolated", a + noise, b + noise),
    ):
        result[label] = [
            bool(np.sum(x * direction) > 0),
            bool(np.sum(y * direction) < 0),
        ]
    return result


def compare(spectra, index, inputs):
    # All conditions use the same local field around the planted midpoint.
    pair = pair_scene(spectra, index, "late")
    x, y = np.rint(spectra.xy(pair.start[0])).astype(int)
    crop = np.s_[y - 20 : y + 21, x - 10 : x + 11]

    def render(scene, noise_std=0):
        image, _ = spectra.render(scene, noise_std=noise_std)
        return image[0][crop].astype(float)

    observed = {k: v[crop].astype(float) for k, v in inputs.items()}
    templates = {}
    for case in CASES:
        scene = pair_scene(spectra, index, case)
        n = 1 if case in ("summed", "one_line") else 2
        peaks = foreground(scene, n)
        templates[case] = render(peaks)
        if case in ("early", "late"):
            half = replace(
                peaks, displacement=peaks.displacement / 2, bend=peaks.bend / 2
            )
            name = case + "_half"
            templates[name] = render(half)
            # The processor is linear before the detector's normalization.
            observed[name] = observed[case] + templates[name] - templates[case]

    # Reuse the exact thermal noise realization, without any of the other 198 peaks.
    noise = render(foreground(pair, 2), NOISE_STD) - templates["late"]
    rows = {}
    for key, (a, b) in CHOICES.items():
        # Check that all nuisance terms cancel in the saved pairs.
        delta = templates[a] - templates[b]
        np.testing.assert_allclose(
            observed[a] - observed[b], delta, atol=1e-5 * np.linalg.norm(templates[a])
        )
        rows[key] = distinguish(
            templates[a], templates[b], observed[a], observed[b], noise
        )
    return rows


def summarize(rows):
    results = {}
    for key in CHOICES:
        entry = {
            "distance_quartiles": np.percentile(
                [r[key]["distance"] for r in rows], [25, 50, 75]
            ).tolist()
        }
        for label in ("isolated", "crowded"):
            correct = np.array([r[key][label] for r in rows])
            entry[label] = {
                "accuracy": float(correct.mean()),
                "correct_per_class": correct.sum(0).tolist(),
                "both_correct": int(correct.all(1).sum()),
            }
        results[key] = entry
    return results


def training_counts(spectra, config):
    """Count naturally occurring and enriched events with the same physical test."""
    counts = Counter()
    sites = Counter()
    first = config["first_train_index"]
    for index in range(first, first + config["epochs"] * config["samples_per_epoch"]):
        scene, changes = training_scene(spectra, config, index)
        sites.update(changes)
        n = len(scene.start)
        _, _, centers, radii = draw_scene_parameters(
            spectra, config["scene_seed"], "train", index, n, "hotspots"
        )
        inside = in_hotspots(spectra.xy(scene.start), centers, radii)
        positions = scene.positions([0, 0.5, 1])[inside] / spectra.linewidth
        neighbors = cKDTree(positions[:, 0]).query_pairs(0.25, output_type="ndarray")
        a, b = neighbors.T
        start, middle, end = np.linalg.norm(positions[a] - positions[b], axis=2).T
        far = end >= 2
        late = far & (middle <= 0.35 * end)
        counts.update(
            scenes=1,
            peaks=n,
            close=len(start),
            coincident=int((start == 0).sum()),
            divergent=int(far.sum()),
            early=int((far & (middle >= 0.65 * end)).sum()),
            late=int(late.sum()),
            scenes_with_late=int(late.any()),
        )
    return {"events": dict(counts), "added_sites": dict(sites)}


def main():
    torch.set_num_threads(2)
    spectra = Spectra(crop_size=512)
    rows = []
    for first in range(0, 256, BLOCK):
        block = {}
        for case in CASES:
            with np.load(ROOT / "inputs" / f"{case}_{first:04d}.npz") as data:
                assert data["case"] == case
                np.testing.assert_array_equal(
                    data["index"], np.arange(first, first + BLOCK)
                )
                block[case] = data["images"][:, 0]
        for j in range(BLOCK):
            sample = {case: images[j] for case, images in block.items()}
            rows.append(compare(spectra, first + j, sample))
        print(f"Checked {len(rows)} backgrounds", flush=True)
    stats = summarize(rows)
    print(json.dumps(stats, indent=2))
    output = ROOT / "timing"
    output.mkdir(exist_ok=True, parents=True)
    write_json(
        output / "templates.json", {"summary": stats, "choices": CHOICES, "rows": rows}
    )
    original, _ = read_config()
    config, variants = read_config(CONTINUATION)
    streams = {
        "M04C": original | {"close_sites": 0},
        "M04G": config | variants["M04G"],
        "M04H": config | variants["M04H"],
    }
    counts = {}
    for name, stream in streams.items():
        counts[name] = training_counts(spectra, stream)
        print(name, counts[name], flush=True)
    write_json(output / "training_mix.json", counts)


if __name__ == "__main__":
    main()
