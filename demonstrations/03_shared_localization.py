"""Count B/E/F training operations and replay frozen B with shared references."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.model import training_loss
from milestone02.train import prepare_images
from milestone03.evaluation import prediction, slot_report
from milestone03.metrics import SCORE, TOLERANCES, path_metrics
from milestone03.model import build_detector, load_detector
from milestone03.train import read_config
from milestone03.training import HotspotScenes, target_for


def training_cost(config, weights, images, targets):
    """Make attention matrix products visible to the CPU operation counter."""
    torch.manual_seed(config["model_seed"])
    model, criterion, _ = build_detector(config, weights)
    model.train()
    criterion.train()
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        outputs = model(images)
        forward = counter.get_total_flops()
        counts = {
            key: sum(row.values()) for key, row in counter.get_flop_counts().items()
        }
        loss, _ = training_loss(outputs, targets, criterion, "A")
        loss.backward()
    prefix = "LWDETR.transformer.base."

    def operations(layer):
        return counts[prefix + layer]

    projections = model.transformer.base.enc_output
    geometry = sum(
        operations(key)
        for key in (
            "enc_out_bbox_embed.0",
            "keypoint_query_initializer_enc",
            "enc_out_keypoint_embed.0",
        )
    )
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "forward_flops": forward,
        "forward_loss_backward_flops": counter.get_total_flops(),
        "extra_projection_parameters": sum(
            p.numel() for layer in list(projections)[1:] for p in layer.parameters()
        ),
        "extra_projection_flops": sum(
            operations(f"enc_output.{i}") for i in range(1, len(projections))
        ),
        "extra_classifier_flops": sum(
            operations(f"enc_out_class_embed.{i}")
            for i in range(1, model.transformer.slots)
        ),
        "geometry_flops": geometry,
    }


def compare_cost(config, variants):
    """Use one full 200-peak fixture and the same starting weights for all three."""
    checkpoint = Path(config["init_checkpoint"])
    if sha256(checkpoint) != config["init_sha256"]:
        raise ValueError(f"Unexpected starting weights in {checkpoint}")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    image, truth = HotspotScenes(config, epoch=0, probe=True)[0]
    images = prepare_images(torch.as_tensor(image[None]), config["resolution"], "cpu")
    targets = [target_for(truth, "cpu")]
    _, original = read_config(Path("milestone03/configs/hotspots_512.yaml"), True)
    return {
        name: training_cost(config | variant, weights, images, targets)
        for name, variant in {"M03B": original["M03B"], **variants}.items()
    }


def summarize(records):
    slots = slot_report(records)
    return {
        "distinct_scored_paths_per_token": slots["scored_paths"][
            "tokens_by_distinct_matches_0_to_4"
        ],
        "same_token_duplicates": slots["scored_paths"]["duplicates_from_same_token"],
        **{
            gate: {
                "scored": path_metrics(records, SCORE, tolerance),
                "all": path_metrics(records, -np.inf, tolerance),
            }
            for gate, tolerance in TOLERANCES.items()
        },
    }


def winners_by_rank(tokens):
    # Top-Q is sorted. A token's first appearance ranks its best candidate.
    _, first, counts = np.unique(tokens, return_index=True, return_counts=True)
    return counts[first.argsort()]


def monotone_allocation(tokens):
    """Best possible overlap with B if a higher token score never gets fewer pairs."""
    counts = winners_by_rank(tokens)
    extra = len(tokens) - len(counts)
    # A monotone allocation gives the second pair to a prefix of tokens,
    # the third to a shorter prefix and the fourth to a shorter one again.
    # Count how many of B's extra pairs each possible prefix preserves.
    second, third, fourth = [np.r_[0, np.cumsum(counts >= k)] for k in (2, 3, 4)]
    best = 0
    for n4 in range(extra // 3 + 1):
        for n3 in range(n4, (extra - n4) // 2 + 1):
            n2 = extra - n3 - n4
            if n2 <= len(counts):
                overlap = second[n2] + third[n3] + fourth[n4]
                best = max(best, int(overlap))
    # Sorting B's actual counts keeps the exact histogram of multiplicities.
    sorted_counts = np.sort(counts)[::-1]
    return {
        "extra_pairs": extra,
        "minimum_reassigned": extra - best,
        "reassigned_with_same_histogram": int(
            np.maximum(counts - sorted_counts, 0).sum()
        ),
    }


@torch.no_grad()
def replay(batch, variant, cost):
    checkpoint = batch / "M03B/last.pt"
    model, config = load_detector(checkpoint)
    model.requires_grad_(False)
    benchmark = FrozenDensityBenchmark(config)
    benchmark.scenes = [
        s for s in benchmark.scenes if s["count"] == 200 and s["layout"] == "hotspots"
    ]
    shared_config = config | variant
    shared_model, _, _ = build_detector(shared_config)
    # Keep every learned weight from B, with E's zero slot offsets.
    weights = model.state_dict()
    weights["transformer.offsets"] = shared_model.transformer.offsets
    shared_model.load_state_dict(weights)
    shared_model.eval().requires_grad_(False)
    result = {
        "checkpoint_sha256": sha256(checkpoint),
        "benchmark_sha256": benchmark.digest,
        "cost": cost,
    }
    for split in ("validation", "test", "shifted"):
        baseline, shared = [], []
        max_roundoff = 0.0
        for _, sample in benchmark.samples(split, paired=False):
            _, original = prediction(model, config, sample)
            _, merged = prediction(shared_model, shared_config, sample)
            for key in ("token", "slot"):
                np.testing.assert_array_equal(
                    original.metadata[key], merged.metadata[key]
                )
            _, first, groups = np.unique(
                merged.metadata["token"], return_index=True, return_inverse=True
            )
            # Identical feature rows can take different vectorized arithmetic
            # paths in the dense geometry heads. Measure roundoff in pixels.
            centers = merged.proposals
            difference = np.max(np.abs(centers - centers[first[groups]]))
            max_roundoff = max(max_roundoff, float(difference))
            np.testing.assert_allclose(
                centers, centers[first[groups]], rtol=0, atol=0.0002
            )
            baseline.append(original)
            shared.append(merged)
        unique = [len(np.unique(r.metadata["token"])) for r in baseline]
        by_rank = [winners_by_rank(r.metadata["token"]) for r in baseline]
        multiplicity = np.concatenate(by_rank)
        allocations = [monotone_allocation(r.metadata["token"]) for r in baseline]
        result[split] = {
            "unique_tokens": unique,
            "winners_by_token_rank": [row.tolist() for row in by_rank],
            "monotone_allocation": {
                key: sum(row[key] for row in allocations) for key in allocations[0]
            },
            "max_sibling_center_difference_px": max_roundoff,
            "tokens_with_1_to_4_winners": np.bincount(multiplicity, minlength=5)[
                1:
            ].tolist(),
            "ideal_geometry_saving_flops": cost["M03B"]["geometry_flops"]
            * (1 - np.mean(unique) / config["queries"]),
            "original": summarize(baseline),
            "shared_localization": summarize(shared),
        }
        print(
            split,
            np.mean(unique),
            [
                result[split][key]["strict"]["scored"]["inside_recall"]
                for key in ("original", "shared_localization")
            ],
            flush=True,
        )
    return result


def plot_allocation(report, output):
    """Show the effect of forcing multiplicity to decrease with token rank."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    test = report["test"]
    rows = test["winners_by_token_rank"]
    grid = np.zeros((len(rows), max(map(len, rows))), dtype=int)
    for i, row in enumerate(rows):
        grid[i, : len(row)] = row
    colors = ["#ffffff", "#e0e9ee", "#4798a3", "#20416f", "#da5727"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.81, bottom=0.19, hspace=0.27)
    for ax, values, title in (
        (axes[0], grid, "Four learned scores per token"),
        (
            axes[1],
            np.sort(grid)[:, ::-1],
            "Monotone allocation with the same counts per spectrum",
        ),
    ):
        ax.imshow(
            values,
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap(colors),
            vmin=0,
            vmax=4,
        )
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_ylabel("Test spectrum")
        ax.set_yticks([0, len(rows) - 1], [1, len(rows)])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    ranks = [1, *range(20, grid.shape[1] + 1, 20)]
    axes[1].set_xticks(np.array(ranks) - 1, ranks)
    axes[1].set_xlabel("Distinct source tokens in descending order of their best score")
    handles = [
        Patch(color=color, label=f"{k} pair" if k == 1 else f"{k} pairs")
        for k, color in enumerate(colors[1:], 1)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle("How M03B allocates its 256 decoder pairs", weight="bold", fontsize=16)
    stats = test["monotone_allocation"]
    fig.text(
        0.5,
        0.89,
        f"Sorting the counts moves {stats['reassigned_with_same_histogram']:,} of {stats['extra_pairs']:,} extra pairs to other tokens. White cells are beyond the last winner.",
        ha="center",
    )
    fig.savefig(output / "allocation.png", dpi=160)
    plt.close(fig)


def plot(report, output):
    """Compare B and its frozen shared-location copy on the same test scenes."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (recall, siblings) = plt.subplots(
        1, 2, figsize=(11.5, 4.9), width_ratios=(1.6, 1)
    )
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.24, top=0.75, wspace=0.22)
    test = report["test"]
    for key, name, color, dx in [
        ("original", "M03B", "#43618a", -0.19),
        ("shared_localization", "M03B with shared localization", "#c76039", 0.19),
    ]:
        row = test[key]
        rates = [
            row[gate][selection]["inside_recall"]
            for gate in ("strict", "loose")
            for selection in ("scored", "all")
        ]
        bars = recall.bar(np.arange(4) + dx, rates, 0.38, color=color, label=name)
        recall.bar_label(
            bars, labels=[f"{rate:.1%}" for rate in rates], fontsize=9, padding=3
        )
        counts = [
            sum(row["distinct_scored_paths_per_token"][2:]),
            row["same_token_duplicates"],
        ]
        bars = siblings.bar(np.arange(2) + dx, counts, 0.38, color=color)
        siblings.bar_label(bars, padding=3)
    recall.set(title="Whole-path recall inside hotspots", ylim=(0, 1))
    recall.set_xticks(
        np.arange(4),
        [
            "Strict\nscored",
            "Strict\nall queries",
            "Loose\nscored",
            "Loose\nall queries",
        ],
    )
    recall.yaxis.set_major_formatter(PercentFormatter(1))
    siblings.set_title("Loose matches across full spectra")
    siblings.margins(y=0.16)
    siblings.set_xticks(
        np.arange(2),
        ["Tokens matching\n≥2 distinct paths", "Same-token\nduplicate predictions"],
    )
    for ax in (recall, siblings):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Frozen M03B · same 256 winners, shared spatial references",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.5,
        0.862,
        f"{len(test['unique_tokens'])} test spectra with 200 peaks each. Scored paths and both counts use score ≥ 0.5.",
        ha="center",
    )
    fig.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.015))
    fig.savefig(output / "shared_localization.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    batch = parser.parse_args().batch
    output = batch / "analysis" / "query_assignment"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    config, variants = read_config(
        Path("milestone03/configs/shared_localization_512.yaml"), True
    )
    cost = compare_cost(config, variants)
    print(cost, flush=True)
    report = replay(batch, variants["M03E"], cost)
    (output / "shared_localization.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    plot(report, output)
    plot_allocation(report, output)
