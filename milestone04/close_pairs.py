"""An optional enrichment of the same single-channel hotspot training stream."""

import numpy as np

from milestone02.data import rng_for
from milestone02.realistic_density import draw_scene_parameters
from milestone03.training import HotspotScenes

SITES = ((0, 2), (1, 3), (4, 6), (5, 7))


def add_site(scene, spectra, center, indices, rng):
    """Modify one hotspot, retaining the peak count. Return its type for diagnostics."""
    # The first 60% of the original peaks alternate between the two ellipses.
    # Place both members in the same ellipse, a little away from the boundary.
    a, b = indices
    anchor = 0.9 * scene.start[a] + 0.1 * spectra.hz(center)
    scene.start[a] = anchor
    kind = rng.choice(["late", "late", "early", "single"])
    if kind == "single":
        # A bright single with the amplitude law of two peaks. Leave b unrelated.
        extra = rng.uniform(0.35, 1)
        total = scene.amplitude[a] + extra
        scene.gain_drop[a] = (
            scene.amplitude[a] * scene.gain_drop[a] + extra * rng.uniform(0, 0.25)
        ) / total
        scene.amplitude[a] = total
        scene.bend[a] = 0
        if rng.random() < 0.5:
            scene.displacement[a] = 0
        return kind

    # A quarter of designated pairs start exactly together. Vary direction,
    # length and timing independently so a single fixed split cannot solve it.
    gap = 0 if rng.random() < 0.25 else rng.uniform(0, 0.5)
    angle = rng.uniform(0, 2 * np.pi)
    scene.start[b] = anchor + gap * spectra.linewidth * [np.cos(angle), np.sin(angle)]
    direction = rng.uniform(0, 2 * np.pi)
    for peak, theta in (
        (a, direction),
        (b, direction + np.pi + rng.uniform(-0.6, 0.6)),
    ):
        axis = np.array([np.cos(theta), np.sin(theta)])
        step = rng.uniform(0.55, 1.25) * axis / np.max(np.abs(axis))
        scene.displacement[peak] = step * spectra.linewidth
        # Progress at u=0.5 is 25–35% for late and 65–75% for early.
        bend = rng.uniform(0.15, 0.25) * (-1 if kind == "late" else 1)
        scene.bend[peak] = bend * scene.displacement[peak]
    scene.groups[b] = a
    return kind


def training_scene(spectra, config, index):
    """Use the original count, background, gains and noise at this absolute index."""
    seed = config["scene_seed"]
    count_rng, pair_rng = rng_for(seed, "train", index).spawn(2)
    count = int(count_rng.choice(config["train_peak_counts"]))
    scene, _, centers, _ = draw_scene_parameters(
        spectra, seed, "train", index, count, "hotspots"
    )
    kinds = []
    if index % 2 == 0:
        for indices in SITES[: config["close_sites"]]:
            center = centers[indices[0] % 2]
            kinds.append(add_site(scene, spectra, center, indices, pair_rng))
    return scene, kinds


class ClosePairScenes(HotspotScenes):
    def __getitem__(self, index):
        scene, _ = training_scene(self.spectra, self.config, self.first + index)
        return self.spectra.render(scene)
