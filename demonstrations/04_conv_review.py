"""A short illustrated comparison of spatial detail, grid interventions and cost."""

import argparse
import json
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from demonstrations.m04_pair_plots import GRID, INK, MUTED, Prediction
from milestone02.data import Spectra
from milestone02.evaluation import pairwise_cost
from milestone04.axis_probe import OUTPUT
from milestone04.metrics import TOLERANCES
from milestone04.overlap_metrics import match
from milestone04.overlap_scenes import ROOT, pair_scene

TEAL = "#00796e"
GOLD = "#d46228"
BLUE = "#346aa0"


def page(title, subtitle):
    fig = plt.figure(figsize=(14, 8.5))
    fig.text(0.048, 0.94, title, size=22, weight="bold", color=INK)
    fig.text(0.05, 0.889, subtitle, size=12, color=MUTED)
    return fig


def guide(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=INK, labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID)


def architecture_page():
    fig = page(
        "How can a CNN keep a fine map?",
        "Proposed partial U-Net    ·    One signed spectrum    ·    Shapes give height × width × channels    ·    No max pooling",
    )
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def node(x, y, title, size, color=BLUE):
        ax.add_patch(
            Rectangle(
                (x - 0.073, y - 0.048), 0.146, 0.096, color=color, alpha=0.09, lw=0
            )
        )
        ax.text(x, y + 0.011, title, ha="center", color=color, weight="bold", size=12)
        ax.text(x, y - 0.023, size, ha="center", color=INK, size=11)

    def arrow(start, end):
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.5},
        )

    # The same fine feature goes straight to fusion and into the coarser branch.
    node(0.123, 0.683, "Input", "512 × 512 × 1")
    node(0.310, 0.683, "Stride 2", "256 × 256 × 32")
    node(0.497, 0.683, "Stride 4", "128 × 128 × 64", TEAL)
    node(0.497, 0.542, "Stride 8", "64 × 64 × 128")
    node(0.684, 0.542, "Project and resize", "128 × 128 × 64")
    node(0.497, 0.815, "Pack 4 × 4 pixels", "128 × 128 × 16", GOLD)
    node(0.684, 0.683, "Concatenate", "128 × 128 × 144", TEAL)
    node(0.871, 0.683, "Refine and mix", "128 × 128 × 256", TEAL)
    for x in (0.123, 0.310, 0.497, 0.684):
        arrow((x + 0.073, 0.683), (x + 0.114, 0.683))
    arrow((0.497, 0.635), (0.497, 0.590))
    arrow((0.570, 0.542), (0.611, 0.542))
    arrow((0.684, 0.590), (0.684, 0.635))
    ax.plot([0.123, 0.123], [0.731, 0.815], color=MUTED, lw=1.5)
    arrow((0.123, 0.815), (0.424, 0.815))
    ax.plot([0.570, 0.684], [0.815, 0.815], color=MUTED, lw=1.5)
    arrow((0.684, 0.815), (0.684, 0.731))
    ax.text(
        0.05,
        0.403,
        "One feature map serves two purposes",
        color=INK,
        size=15,
        weight="bold",
    )
    ax.text(
        0.05,
        0.348,
        "H [16384, 256]    →    scores S [16384, 1]    →    top 256    →    adjusted boxes r [256, 4]",
        size=12.4,
        color=TEAL,
    )
    ax.text(
        0.05,
        0.302,
        "H [16384, 256]    +    learned content c [256, 256]    +    r    →    decoder    →    paths [256, 6, 2]",
        size=12.4,
        color=TEAL,
    )
    ax.axhline(0.258, 0.05, 0.945, color=GRID)
    for y, title, note in (
        (
            0.195,
            "Flat residual control",
            "Replace the lower branch with two more stride-4 blocks. The pixel connection stays.",
        ),
        (
            0.134,
            "Input control",
            "Remove the top branch to measure the benefit of passing each cell’s 16 values directly.",
        ),
        (
            0.073,
            "Standard baseline",
            "ConvNeXt V2 Atto or ResNet-18 with stages at strides 4, 8, 16 and 32 fused back to stride 4.",
        ),
    ):
        ax.text(0.05, y, title, size=12.5, color=INK, weight="bold")
        ax.text(0.275, y, note, size=11.6, color=MUTED)
    return fig


def patch_page(data, root):
    fig = page(
        "What survives downsampling?",
        "Scene #010    ·    Same amplitude, 198 neighbors and noise    ·    The signed difference isolates the effect of motion.",
    )
    with (
        np.load(root / "inputs/late_0000.npz") as a,
        np.load(root / "inputs/summed_0000.npz") as b,
    ):
        pair, single = a["images"][10, 0], b["images"][10, 0]
        x, y = 4 * np.rint(a["truth"][10, 0, 0] / 4).astype(int)
    diff = pair - single
    means = import_module("demonstrations.04_patch_information").means
    pooled = means(diff[None], 4, 4)[0].repeat(4, axis=0).repeat(4, axis=1)
    crop = np.s_[y - 24 : y + 24, x - 12 : x + 12]
    signal = max(abs(pair[crop]).max(), abs(single[crop]).max())
    scale = abs(diff[crop]).max()
    panels = [
        ("Late split", pair, signal),
        ("One bright peak", single, signal),
        ("Late split − single", diff, scale),
        ("After 4 × 4 averaging", pooled, scale),
    ]
    for i, (title, values, vmax) in enumerate(panels):
        ax = fig.add_axes([0.048 + i * 0.235, 0.528, 0.196, 0.292])
        ax.imshow(
            values[crop],
            aspect=0.5,
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            interpolation="nearest",
        )
        ax.set_title(title, fontsize=12, weight="bold", color=INK, pad=10)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_color(GRID)
    fig.text(
        0.05,
        0.485,
        "Each crop spans 24 × 48 native pixels (x × y). The two difference images share a more sensitive color scale. Red is positive and blue is negative.",
        color=MUTED,
        size=10.4,
    )
    fig.text(
        0.05, 0.416, "Signal retained by block means", weight="bold", color=INK, size=15
    )
    fig.text(
        0.05, 0.38, "Median and middle 50% over 256 backgrounds", color=MUTED, size=11
    )
    ax = fig.add_axes([0.105, 0.104, 0.35, 0.245])
    labels = []
    for i, (key, stats) in enumerate(data["block_mean_energy"].items()):
        low, mid, high = stats["quartiles"]
        color = TEAL if key == "4x4" else BLUE
        ax.plot(
            [low, high], [i, i], lw=4, color=color, solid_capstyle="round", alpha=0.6
        )
        ax.scatter(mid, i, s=75, c=color, edgecolors="white", zorder=3)
        ax.text(high + 0.032, i, f"{mid:.1%}", color=INK, va="center", size=10.5)
        labels.append(key.replace("x", " × "))
    ax.set(
        xlim=(0, 1),
        yticks=range(len(labels)),
        yticklabels=labels,
        ylim=(len(labels) - 0.5, -0.5),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    guide(ax)
    fig.text(
        0.526,
        0.416,
        "Learned patch filters keep more detail",
        size=15,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.526,
        0.38,
        "Reconstruction from the first convolution, before normalization",
        color=MUTED,
        size=11,
    )
    for col, title in zip(
        (0.526, 0.622, 0.724, 0.838), ("Model", "Patch", "Rank", "Relative error")
    ):
        fig.text(col, 0.32, title, color=MUTED, size=11)
    for i, (name, row) in enumerate(data["projection"].items()):
        p = row["patch"]
        fields = [
            name,
            f"{p} × {p}",
            f"{row['rank']} / {p * p}",
            f"{row['relative_rms']:.1e}",
        ]
        for col, value in zip((0.526, 0.622, 0.724, 0.838), fields):
            fig.text(col, 0.27 - 0.047 * i, value, color=INK, size=12)
    fig.text(
        0.526,
        0.095,
        "A stride-4 CNN can also pass all 16 pixel values directly\nto its final mixing layer, alongside the learned features.",
        size=11.4,
        color=TEAL,
    )
    fig.text(
        0.05,
        0.023,
        "Retention measures squared differences before image normalization. Reconstruction uses the normalized late spectrum on scene #010.",
        color=MUTED,
        size=10.3,
    )
    return fig


def budget_page(data):
    fig = page(
        "How much does a dense feature map cost?",
        "One 512 × 512 spectrum    ·    Complete forward pass    ·    One localization candidate per token and 256 decoder pairs",
    )
    names = {
        "convnextv2_atto": "ConvNeXt V2 Atto + pyramid",
        "resnet18": "ResNet-18 + pyramid",
        "flat4": "Residual CNN at stride 4",
        "short4_no_raw": "Partial U-Net",
        "short4": "Partial U-Net + input pixels",
        "short_x2_y4": "Partial U-Net, finer x",
        "short_x4_y2": "Partial U-Net, finer y",
        "short2": "Partial U-Net, finer x and y",
    }
    x0 = 0.35
    ax = fig.add_axes([x0, 0.267, 0.588, 0.516])
    for col, title in (
        (0.05, "Convolutional backbone"),
        (0.259, "Stride x × y"),
        (x0 + 0.013, "Counted forward GFLOPs"),
    ):
        fig.text(col, 0.808, title, weight="bold", color=INK, size=12.4)
    for i, (name, label) in enumerate(names.items()):
        row = data[name]
        backbone, total = row["backbone_gflops"], row["forward_gflops"]
        height, width = row["map_hw"]
        y = 0.783 - 0.516 * (i + 0.5) / len(names)
        fig.text(
            0.05,
            y,
            label,
            size=11.7,
            color=INK,
            va="center",
            weight="bold" if name == "short4" else "normal",
        )
        fig.text(
            0.272,
            y,
            f"{512 // width} × {512 // height}",
            size=11.7,
            color=INK,
            va="center",
        )
        ax.barh(i, backbone, height=0.52, color=TEAL)
        ax.barh(i, total - backbone, left=backbone, height=0.52, color=BLUE)
        ax.text(total + 1.5, i, f"{total:.1f}", va="center", color=INK, size=11.5)
    ax.set(xlim=(0, 120), ylim=(len(names) - 0.5, -0.5), yticks=[])
    guide(ax)
    fig.text(0.621, 0.808, "■  Backbone", color=TEAL, weight="bold", size=11.3)
    fig.text(
        0.764, 0.808, "■  Detector and decoder", color=BLUE, weight="bold", size=11.3
    )
    k, i = (data[key]["forward_gflops"] for key in ("M04K", "M04I"))
    fig.text(
        0.05,
        0.159,
        "Transformer reference at stride 4",
        color=INK,
        size=14,
        weight="bold",
    )
    fig.text(
        0.05,
        0.107,
        f"M04K uses {k:,.1f} GFLOPs with one slot. M04I uses {i:,.1f} with four. The encoder accounts for {data['M04K']['backbone_gflops'] / k:.1%} of M04K's count.",
        color=INK,
        size=12,
    )
    fig.text(
        0.05,
        0.042,
        "Finer grids include the input pixels. Counts cover matrix products, convolutions and attention. GPU speed, memory and accuracy still need measurement.",
        color=MUTED,
        size=10.3,
    )
    return fig


def axis_page(data):
    base = data["recall"]["full"]
    pairs = data["late"]["full"]["targets"]
    fig = page(
        "Where does M04I use spatial detail?",
        "Frozen M04I    ·    Slot 0 only    ·    Both axes must match at all six times    ·    Each intervention affects one axis at a time.",
    )
    labels = {
        "full": "Unchanged",
        "limit_x": "Limit candidates along x",
        "limit_y": "Limit candidates along y",
        "blur_x": "Smooth decoder map along x",
        "blur_y": "Smooth decoder map along y",
    }
    colors = [TEAL, BLUE, GOLD, BLUE, GOLD]
    fig.text(0.05, 0.795, "Intervention", size=13.5, color=INK, weight="bold")
    fig.text(0.05, 0.748, "Before the final score cutoff", size=11, color=MUTED)
    for i, label in enumerate(labels.values()):
        fig.text(
            0.05,
            0.676 - 0.09 * i,
            label,
            size=11.6,
            color=colors[i],
            va="center",
            weight="bold" if i == 0 else "normal",
        )
    for left, key, title, caption in (
        (
            0.312,
            "recall",
            "Ordinary hotspot recall",
            f"{base['targets']:,} targets in {len(data['ordinary_rows'])} spectra",
        ),
        (0.675, "late", "Both late paths recovered", f"{pairs} validation backgrounds"),
    ):
        fig.text(left, 0.795, title, color=INK, size=13.5, weight="bold")
        fig.text(left, 0.748, caption, color=MUTED, size=11)
        ax = fig.add_axes([left, 0.271, 0.266, 0.45])
        guide(ax)
        ax.set(yticks=[], ylim=(4.5, -0.5))
        if key == "recall":
            ax.set_xlim(0, 1.07)
            ax.xaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.set_xlim(
                0, max(4, max(data[key][name]["hits"] for name in labels) * 1.25)
            )
            ax.xaxis.get_major_locator().set_params(integer=True)
        for i, name in enumerate(labels):
            entry = data[key][name]
            value = entry["rate"] if key == "recall" else entry["hits"]
            text = f"{value:.1%}" if key == "recall" else f"{value}/{pairs}"
            ax.barh(i, value, height=0.46, color=colors[i])
            ax.annotate(
                text,
                xy=(value, i),
                xytext=(6, 0),
                textcoords="offset points",
                color=INK,
                size=11,
                va="center",
            )
    fig.text(0.05, 0.156, "Limit candidates", color=INK, size=12, weight="bold")
    fig.text(
        0.242,
        0.156,
        "Keep the stronger of each horizontal or vertical pair of locations, then refill all 256 ranks.",
        color=MUTED,
        size=11.5,
    )
    fig.text(0.05, 0.102, "Smooth decoder map", color=INK, size=12, weight="bold")
    fig.text(
        0.242,
        0.102,
        "Average and interpolate adjacent features. Keep the 256 localization queries and their ranks fixed.",
        color=MUTED,
        size=11.5,
    )
    gap = data["retained_starts"]
    if gap["pairs"]:
        fig.text(
            0.05,
            0.037,
            f"On {gap['pairs']} pairs where the same two ranks kept both starts, median final separation was "
            f"{gap['full']['median']:.1%} of truth, {gap['blur_x']['median']:.1%} after smoothing x and {gap['blur_y']['median']:.1%} after smoothing y.",
            color=INK,
            size=10.9,
        )
    return fig


def example_page(folder, data):
    """Illustrate three different outcomes on matched late validation spectra."""
    plot = import_module("demonstrations.04_overlap_panels")
    spectra = Spectra(crop_size=512)
    modes = {
        "Original map": "full",
        "Smoothed along x": "blur_x",
        "Smoothed along y": "blur_y",
    }
    samples, rows = {}, []
    for i in (4, 11, 15):
        index = 1024 + 2 * i
        image, truth = spectra.render(pair_scene(spectra, index, "late"))
        results = {}
        with np.load(folder / "replay" / f"late_{i:03d}.npz") as cache:
            assert cache["image"] == sha256(image.tobytes()).hexdigest()
            assert cache["checkpoint"] == data["sha256"]
            for label, mode in modes.items():
                paths = cache[mode + "_paths"]
                scores = cache[mode + "_scores"]
                ids = np.arange(len(paths))
                gate = TOLERANCES["strict"]
                full, _ = match(*pairwise_cost(paths, truth, gate), ids)
                starts, _ = match(*pairwise_cost(paths[:, :1], truth[:, :1], gate), ids)
                row = {
                    "family": "quadratic",
                    "strict_all": int((full >= 0).sum()),
                    "strict_all_ids": full.tolist(),
                    "start_all_ids": starts.tolist(),
                }
                # The compact axis cache has scores but no source token IDs.
                results[label] = Prediction(
                    row, paths, np.full_like(ids, -1), np.zeros_like(ids), 4, scores
                )
        samples["late", index] = image[0], truth[:2], results
        rows.append(("late", index, "Late split"))
    return plot.figure(
        None,
        modes,
        rows,
        "Which direction carries the missing motion?",
        "Selected late splits    ·    Same M04I weights, 256 localization queries and learned content    ·    Only the decoder feature map changes.",
        rule="all",
        samples=samples,
    )


def render(folder, root):
    budget = json.loads((folder / "budget.json").read_text())
    raw = json.loads((folder / "patch_information.json").read_text())
    axes = json.loads((folder / "axes.json").read_text())
    figures = {
        "architecture": architecture_page(),
        "patches": patch_page(raw, root),
        "dependence": axis_page(axes),
    }
    if len(axes["late_rows"]) >= 16:
        figures["examples"] = example_page(folder, axes)
    figures["compute"] = budget_page(budget)
    with PdfPages(
        folder / "encoder_review.pdf",
        metadata={"Title": "M04 · Convolutional encoder choices"},
    ) as pdf:
        for name, fig in figures.items():
            pdf.savefig(fig, dpi=160)
            fig.savefig(folder / f"{name}.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        render(args.folder, args.root)
