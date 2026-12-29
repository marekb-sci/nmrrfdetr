"""Show the four modified sites of a real M04I/J training spectrum."""

from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch

from demonstrations.m04_pair_plots import BLUE, GRID, INK, MUTED, ORANGE, projection
from milestone02.data import Spectra
from milestone04.close_pairs import SITES, training_scene
from milestone04.config import CONTINUATION, read_config
from trajectory_acquisition import FRACTIONS

matplotlib.use("Agg")
from matplotlib import pyplot as plt

spectrum = import_module("demonstrations.04_overlap_panels").spectrum


def main():
    torch.set_num_threads(2)
    config, variants = read_config(CONTINUATION)
    spectra = Spectra(crop_size=512)
    # This one spectrum includes all four examples, including exact coincidence.
    index = 153614
    scene, kinds = training_scene(spectra, config | variants["M04I"], index)
    assert kinds == ["early", "late", "late", "single"]
    images, truth = spectra.render(scene)
    image = images[0]
    scale = np.abs(image).max()
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.7), height_ratios=(1.45, 1))
    fig.subplots_adjust(
        left=0.07, right=0.98, top=0.77, bottom=0.16, wspace=0.22, hspace=0.2
    )
    fig.text(
        0.055,
        0.924,
        "What changes in a training spectrum?",
        size=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.055,
        0.868,
        f"M04I and M04J    ·    Training scene {index}    ·    {len(truth)} peaks    ·    White circles mark the starts. Only the modified targets are traced.",
        size=11.5,
        color=MUTED,
    )
    for col, ((a, b), kind) in enumerate(zip(SITES, kinds)):
        single = kind == "single"
        tracks = truth[[a]] if single else truth[[a, b]]
        gap = np.linalg.norm((scene.start[a] - scene.start[b]) / spectra.linewidth)
        title = (
            "Bright stationary single"
            if single
            else f"{kind.capitalize()} split · {gap:.2f} LW gap"
        )
        tile, curve = axes[:, col]
        spectrum(tile, image, tracks, scale)
        tile.set_aspect("equal")
        tile.set_title(title, fontsize=12, color=INK, weight="bold", pad=10)
        values = projection(tracks)(tracks)
        for path, color in zip(values, [BLUE, ORANGE]):
            curve.plot(FRACTIONS, path, color=color, marker="o", ms=4, lw=2)
        curve.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "¼", "½", "¾", "1"])
        curve.set_ylim(-5.5, 5.5)
        curve.set_yticks([-4, -2, 0, 2, 4])
        curve.grid(axis="y", color=GRID)
        curve.tick_params(colors=MUTED, length=0, pad=5)
        curve.spines[["top", "right"]].set_visible(False)
        curve.spines[["left", "bottom"]].set_color(GRID)
    axes[1, 0].set_ylabel("Position (reference pixels)", color=MUTED)
    fig.text(0.52, 0.075, "Fraction of acquisition", ha="center", color=INK, size=11)
    fig.text(
        0.055,
        0.02,
        "LW = linewidths. Curves show the true positions along each split direction. The detector sees the complete spectrum.",
        color=MUTED,
        size=10,
    )
    path = Path("outputs/04_grid/continuation/training_example.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
