"""Replay frozen M03A and M03B on CPU to test content rank and clone allocation."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from milestone02.data import PATCH_SIZE
from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone02.evaluation import assign, pairwise_cost
from milestone02.realistic_density import CROP_SIZE, RELAXED_XY
from milestone03.evaluation import prediction
from milestone03.metrics import SCORE, TOLERANCES, path_metrics
from milestone03.model import RandomContentAssignment, load_detector

TOKENS = (CROP_SIZE // PATCH_SIZE) ** 2
SEEDS = (20703, 20704, 20705, 20706)


def ranked_prediction(model, config, sample):
    """Capture raw selection logits before the encoder adds keypoint scores."""
    logits = []

    def capture(module, inputs, output):
        logits.append(output)

    classifier = model.transformer.enc_out_class_embed[0]
    with classifier.register_forward_hook(capture):
        _, record = prediction(model, config, sample)
    all_tokens, selected = logits
    order = all_tokens[0].max(dim=-1).values.topk(config["queries"]).indices
    torch.testing.assert_close(all_tokens[0, order], selected[0])
    return record, order.numpy()


def count_by_rank(a, b, order):
    """Use two proxies for a useful clone, including B's actual distinct matches."""
    cells = np.floor(a.box_centers / PATCH_SIZE).astype(int)
    tokens = cells[:, 1] * (CROP_SIZE // PATCH_SIZE) + cells[:, 0]
    occupancy = np.bincount(tokens, minlength=TOKENS)
    keep = b.scores >= SCORE
    queries, _ = assign(*pairwise_cost(b.paths[keep], b.truth, RELAXED_XY))
    sources = b.metadata["token"][keep][queries]
    matched = np.bincount(sources, minlength=TOKENS)
    # The final group includes tokens that did not enter A's decoder.
    groups = list(np.split(order, 8)) + [np.setdiff1d(np.arange(TOKENS), order)]
    return np.array(
        [
            [
                len(group),
                (occupancy[group] >= 1).sum(),
                (occupancy[group] >= 2).sum(),
                (matched[group] >= 2).sum(),
                occupancy[group].sum(),
            ]
            for group in groups
        ]
    )


def evaluate(records):
    return {
        gate: {
            "scored": path_metrics(records, SCORE, tolerance),
            "all": path_metrics(records, -np.inf, tolerance),
        }
        for gate, tolerance in TOLERANCES.items()
    }


def nearby_shuffle(model):
    """Shuffle the learned table within bands of 32 before keypoint initialization."""

    def hook(transformer, args):
        src, masks, positions, refs, content = args
        rng = torch.Generator().manual_seed(model.content_assignment.eval_seed)
        order = torch.cat(
            [
                start + torch.randperm(32, generator=rng)
                for start in range(0, len(content), 32)
            ]
        )
        return src, masks, positions, refs, content[order]

    return model.transformer.register_forward_pre_hook(hook)


def shuffle_results(model, config, samples, ranked):
    values = {}
    for seed in SEEDS:
        randomized = config | {"random_content_seed": seed}
        records = [prediction(model, randomized, s)[1] for s in samples]
        for original, shuffled in zip(ranked, records):
            np.testing.assert_array_equal(original.proposals, shuffled.proposals)
        values[seed] = evaluate(records)
    return values


@torch.inference_mode()
def replay(batch):
    torch.set_num_threads(2)
    a_path, b_path = batch / "M03A/last.pt", batch / "M03B/last.pt"
    a, config = load_detector(a_path)
    b, b_config = load_detector(b_path)
    benchmark = FrozenDensityBenchmark(config)
    if b_config["eval_data_sha256"] != benchmark.digest:
        raise ValueError("M03A and M03B must use the same frozen benchmark")
    benchmark.scenes = [
        s for s in benchmark.scenes if s["count"] == 200 and s["layout"] == "hotspots"
    ]
    report = {
        "M03A_sha256": sha256(a_path),
        "M03B_sha256": sha256(b_path),
        "benchmark_sha256": benchmark.digest,
        "rank_groups": [f"{i + 1}–{i + 32}" for i in range(0, 256, 32)]
        + ["unselected"],
        "count_columns": [
            "tokens",
            "occupied",
            "multiple_targets",
            "multiple_B_matches",
            "targets",
        ],
    }
    a.content_assignment = RandomContentAssignment(SEEDS[0])
    for split in ("validation", "test", "shifted"):
        samples = [sample for _, sample in benchmark.samples(split, paired=False)]
        ranked, counts = [], []
        for sample in samples:
            record, order = ranked_prediction(a, config, sample)
            _, parallel = prediction(b, b_config, sample)
            ranked.append(record)
            counts.append(count_by_rank(record, parallel, order))
        rows = np.sum(counts, axis=0)
        result = {"ranked": evaluate(ranked), "by_rank": rows.tolist(), "prefix": {}}
        for k in (64, 128, 192, 224):
            # Trim after decoding, using encoder rank. No change to self-attention.
            prefix = [
                replace(r, paths=r.paths[:k], scores=r.scores[:k]) for r in ranked
            ]
            result["prefix"][str(k)] = evaluate(prefix)
        print(
            split,
            "ranked",
            result["ranked"]["strict"]["scored"]["inside_recall"],
            rows,
            flush=True,
        )
        with nearby_shuffle(a):
            result["nearby"] = shuffle_results(a, config, samples, ranked)
            print(
                split,
                "within 32",
                [
                    v["strict"]["scored"]["inside_recall"]
                    for v in result["nearby"].values()
                ],
                flush=True,
            )
        with a.transformer.decoder.register_forward_pre_hook(
            a.content_assignment, with_kwargs=True
        ):
            result["permuted"] = shuffle_results(a, config, samples, ranked)
        report[split] = result
    return report


def clone_first_32(decoder, args, kwargs):
    """Keep 224 localization queries. Repeat the first 32 beside their originals."""
    content = args[0]
    ranks = torch.arange(224, device=content.device)
    parents = torch.cat([ranks[:32].repeat_interleave(2), ranks[32:]])
    if content.shape[1] != len(parents):
        raise ValueError("This frozen probe expects M03A with 256 decoder pairs")
    # Copy the fully refined spatial inputs. Each copy gets a different c_i.
    for key in ("refpoints_unsigmoid", "init_kp_ref_xy"):
        kwargs[key] = kwargs[key][:, parents]
    return args, kwargs


@torch.inference_mode()
def clone_probe(batch):
    """Stress-test literal clones on frozen M03A, without any training updates."""
    torch.set_num_threads(2)
    model, config = load_detector(batch / "M03A/last.pt")
    benchmark = FrozenDensityBenchmark(config)
    benchmark.scenes = [
        s for s in benchmark.scenes if s["count"] == 200 and s["layout"] == "hotspots"
    ]
    results = {}
    with model.transformer.decoder.register_forward_pre_hook(
        clone_first_32, with_kwargs=True
    ):
        for split in ("validation", "test", "shifted"):
            records = [
                prediction(model, config, sample)[1]
                for _, sample in benchmark.samples(split, paired=False)
            ]
            row = {"recall": evaluate(records), "sibling_pairs": 32 * len(records)}
            for gate, tolerance in TOLERANCES.items():
                close = distinct = distinct_scored = 0
                for r in records:
                    diff = r.paths[:64:2] - r.paths[1:64:2]
                    close += int((np.abs(diff) <= tolerance).all(axis=(1, 2)).sum())
                    cost, valid = pairwise_cost(r.paths, r.truth, tolerance)
                    for cutoff in (-np.inf, SCORE):
                        keep = r.scores >= cutoff
                        queries, _ = assign(cost[keep], valid[keep])
                        hits = np.zeros(len(keep), dtype=bool)
                        hits[np.flatnonzero(keep)[queries]] = True
                        both = int(hits[:64].reshape(32, 2).all(axis=1).sum())
                        if cutoff == SCORE:
                            distinct_scored += both
                        else:
                            distinct += both
                row[gate] = {
                    "agree": close,
                    "both_matched": distinct,
                    "both_matched_scored": distinct_scored,
                }
            results[split] = row
            print(
                split,
                "frozen clone pairs",
                row["sibling_pairs"],
                row["strict"],
                flush=True,
            )
    return results


def plot(report, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    test = report["test"]
    fig, (order, tokens, cost) = plt.subplots(1, 3, figsize=(14, 4.8))
    fig.subplots_adjust(left=0.05, right=0.985, bottom=0.26, top=0.78, wspace=0.28)
    blue, green = "#526990", "#007568"
    x = np.arange(3)
    groups = [[test["ranked"]], test["nearby"].values(), test["permuted"].values()]
    for key, label, dx, color in (
        ("scored", "Score ≥ 0.5", -0.18, blue),
        ("all", "All queries", 0.18, green),
    ):
        y = [
            np.mean([r["strict"][key]["inside_recall"] for r in rows])
            for rows in groups
        ]
        bars = order.bar(x + dx, y, 0.36, color=color, label=label)
        order.bar_label(bars, labels=[f"{v:.1%}" for v in y], fontsize=9, padding=3)
    order.set(title="A · strict hotspot recall", ylim=(0, 0.51))
    order.set_xticks(x, ["Ranked", "Within 32", "Global"])

    values = np.asarray(test["by_rank"])[:-1]
    ranks = np.arange(32, 257, 32)
    for col, label, color in (
        (2, "≥2 target centers", blue),
        (3, "≥2 matches from B", green),
    ):
        tokens.plot(
            ranks, values[:, col] / values[:, 0], "o-", label=label, color=color
        )
    tokens.set(
        title="Share of A's source patches",
        xticks=ranks,
        xlabel="Last encoder rank in each band of 32",
        ylim=(0, 0.4),
    )

    lengths = [64, 128, 192, 224, 256]
    results = [test["prefix"][str(k)] for k in lengths[:-1]] + [test["ranked"]]
    for key, label, color in (("strict", "Strict", blue), ("loose", "Loose", green)):
        cost.plot(
            lengths,
            [r[key]["all"]["inside_recall"] for r in results],
            "o-",
            label=label,
            color=color,
        )
    cost.set(
        title="A · hotspot recall after trimming",
        xlabel="Outputs kept by encoder rank",
        xticks=lengths,
        ylim=(0, 0.9),
    )
    for ax in (order, tokens, cost):
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.245),
            frameon=False,
            ncol=2,
            fontsize=9,
        )
    fig.suptitle(
        "Frozen M03A and M03B · 200 peaks · test spectra",
        fontsize=16,
        y=0.96,
        weight="bold",
    )
    fig.text(
        0.5,
        0.855,
        "Shuffles average four seeds. B matches use the loose gate at score ≥ 0.5 across the entire spectrum.",
        ha="center",
    )
    fig.savefig(output / "assignment.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    output = args.batch / "analysis" / "query_assignment"
    output.mkdir(parents=True, exist_ok=True)
    report = replay(args.batch)
    report["cloned"] = clone_probe(args.batch)
    (output / "assignment.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    plot(report, output)


if __name__ == "__main__":
    main()
