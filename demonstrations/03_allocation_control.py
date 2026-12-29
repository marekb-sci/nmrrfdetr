"""Test how trained B and E choose which source tokens get another decoder pair."""

import argparse
import json
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone03.evaluation import prediction, slot_report
from milestone03.metrics import TOLERANCES, proposal_coverage
from milestone03.model import load_detector


def allocation_mask(scores, unique, queries=256):
    """Choose one winner per top token. Fill the rest from those tokens by score."""
    n_tokens, slots = scores.shape
    if not 1 <= unique <= min(queries, n_tokens) or queries > unique * slots:
        raise ValueError("Infeasible number of distinct tokens for the query budget")
    token_scores, first = scores.max(dim=1)
    tokens = token_scores.topk(unique).indices
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[tokens, first[tokens]] = True
    if unique < queries:
        extra = scores[tokens].masked_fill(mask[tokens], -torch.inf)
        ids = extra.flatten().topk(queries - unique).indices
        mask[tokens[ids // slots], ids % slots] = True
    return mask


def rerank_repeats(scores, tokens, *, keep_counts):
    """Keep the original ranks of all first winners and reuse the repeat ranks."""
    # Insertion order is the order of the tokens' highest scores.
    places = {}
    for rank, token in enumerate(tokens.tolist()):
        places.setdefault(token, []).append(rank)
    order = list(places)
    plan = torch.full_like(scores, -torch.inf)
    for k in range(scores.shape[1]):
        eligible = [token for token in order if len(places[token]) > k]
        ranks = sorted(places[token][k] for token in eligible)
        # Either reorder the original recipients of copy k, or give it to the
        # strongest tokens in the spectrum. In both cases the histogram stays fixed.
        recipients = eligible if keep_counts else order[: len(ranks)]
        plan[recipients, k] = -scores.new_tensor(ranks)
    # Rank 0 gets score 0, rank 1 gets -1, etc. E shares geometry across slots.
    slots = scores.argsort(dim=1, descending=True)
    return plan.scatter(1, slots, plan.sort(dim=1, descending=True).values)


def native(model, config, sample):
    """Collect all four ranking scores before global selection."""
    scores = []

    def capture(_, args, output):
        scores.append(output[0].amax(dim=-1))

    with ExitStack() as stack:
        for layer in model.transformer.enc_out_class_embed:
            stack.enter_context(layer.register_forward_hook(capture))
        _, record = prediction(model, config, sample)
    scores = torch.stack(scores, dim=1)
    tokens = record.metadata["token"]
    masks = allocation_mask(scores, len(np.unique(tokens)))
    actual = torch.zeros_like(masks)
    actual[tokens, record.metadata["slot"]] = True
    torch.testing.assert_close(masks, actual)
    return record, scores


def constrained(model, config, sample, scores, unique):
    """Replace encoder ranking scores only. Decoder confidence remains learned."""
    mask = allocation_mask(scores, unique)
    selected = scores.masked_fill(~mask, -torch.inf)
    with ExitStack() as stack:
        for slot, layer in enumerate(model.transformer.enc_out_class_embed):

            def replace(_, args, output, slot=slot):
                return selected[None, :, slot, None].expand_as(output)

            stack.enter_context(layer.register_forward_hook(replace))
        _, record = prediction(model, config, sample)
    tokens = record.metadata["token"]
    assert len(np.unique(tokens)) == unique
    order = scores[tokens, record.metadata["slot"]]
    assert (order[:-1] >= order[1:]).all()
    return record


def summarize(records):
    scoring = import_module("demonstrations.03_capacity_and_scoring")
    data = {
        key: np.stack([getattr(r, key) for r in records])
        for key in ("paths", "scores", "truth")
    }
    for key in ("region", "box_cell_occupancy"):
        data[key] = np.stack([r.metadata[key] for r in records])
    summary = {
        "mean_unique": float(
            np.mean([len(np.unique(r.metadata["token"])) for r in records])
        ),
        "proposal_coverage": proposal_coverage(records),
        "slots": slot_report(records),
        "targets": data["region"].sum(axis=1).tolist(),
    }
    for gate, tol in TOLERANCES.items():
        rows = scoring.compare_selections(data, tol, {})
        summary[gate] = {k: rows[k] for k in ("score_0.5", "top_200", "all")}
    return summary


@torch.inference_mode()
def replay(original, followup, split):
    torch.set_num_threads(2)
    b, bc = load_detector(original / "M03B/last.pt")
    e, ec = load_detector(followup / "M03E/last.pt")
    bench = FrozenDensityBenchmark(bc)
    if ec["eval_data_sha256"] != bench.digest:
        raise ValueError("Use checkpoints evaluated on the same benchmark")
    bench.scenes = [
        s for s in bench.scenes if s["count"] == 200 and s["layout"] == "hotspots"
    ]
    names = (
        "B",
        "B_at_E_count",
        "E",
        "E_at_B_count",
        "E_one_per_token",
        "E_reorder_only",
        "E_monotone",
    )
    records = {n: [] for n in names}
    extra_pairs = reassigned = 0
    for i, (_, sample) in enumerate(bench.samples(split, paired=False)):
        rb, sb = native(b, bc, sample)
        re, se = native(e, ec, sample)
        ub = len(np.unique(rb.metadata["token"]))
        tokens = re.metadata["token"]
        sources, first, counts = np.unique(
            tokens, return_index=True, return_counts=True
        )
        ue = len(sources)
        extra_pairs += len(tokens) - ue
        records["B"].append(rb)
        records["E"].append(re)
        records["B_at_E_count"].append(constrained(b, bc, sample, sb, ue))
        records["E_at_B_count"].append(constrained(e, ec, sample, se, ub))
        records["E_one_per_token"].append(constrained(e, ec, sample, se, 256))
        for name in ("E_reorder_only", "E_monotone"):
            keep_counts = name == "E_reorder_only"
            plan = rerank_repeats(se, tokens, keep_counts=keep_counts)
            row = constrained(e, ec, sample, plan, ue)
            ids, ranks, new_counts = np.unique(
                row.metadata["token"], return_index=True, return_counts=True
            )
            np.testing.assert_array_equal(ids, sources)
            np.testing.assert_array_equal(ranks, first)
            if keep_counts:
                np.testing.assert_array_equal(new_counts, counts)
            else:
                np.testing.assert_array_equal(
                    new_counts[first.argsort()], np.sort(counts)[::-1]
                )
                reassigned += int(np.maximum(counts - new_counts, 0).sum())
            records[name].append(row)
        if i == 0:
            control = constrained(e, ec, sample, se, ue)
            np.testing.assert_array_equal(control.paths, re.paths)
            np.testing.assert_array_equal(control.scores, re.scores)
    result = {name: summarize(rows) for name, rows in records.items()}
    print(
        "Split, allocation, mean token count, proposal coverage, strict and loose recall (score 0.5, top 200, all), sibling duplicates"
    )
    for name, row in result.items():
        print(
            split,
            name,
            round(row["mean_unique"], 1),
            round(row["proposal_coverage"], 4),
            *(
                round(v["inside_recall"], 4)
                for g in ("strict", "loose")
                for v in row[g].values()
            ),
            row["slots"]["all_paths"]["duplicates_from_same_token"],
            flush=True,
        )
    scoring = import_module("demonstrations.03_capacity_and_scoring")
    pairs = [
        ("E_at_B_count", "E"),
        ("B_at_E_count", "B"),
        ("E_one_per_token", "E"),
        ("E_reorder_only", "E"),
        ("E_monotone", "E"),
        ("E_monotone", "E_reorder_only"),
        ("E_at_B_count", "B"),
        ("E", "B_at_E_count"),
    ]
    paired = {}
    for gate in TOLERANCES:
        rows = {name: result[name][gate] for name in names}
        paired[gate] = scoring.paired_differences(
            rows, np.asarray(result["B"]["targets"]), pairs
        )
    return {
        "split": split,
        "benchmark_sha256": bench.digest,
        "M03B_sha256": sha256(original / "M03B/last.pt"),
        "M03E_sha256": sha256(followup / "M03E/last.pt"),
        "extra_pairs": extra_pairs,
        "reassigned_for_monotone": reassigned,
        "arms": result,
        "paired": paired,
    }


def plot(data, destination):
    results = import_module("demonstrations.03_shared_results")
    split = {"validation": "Validation", "test": "Test", "shifted": "Sine bends"}
    panels = {gate.capitalize(): rows for gate, rows in data["paired"].items()}
    labels = {
        "E_at_B_count_minus_E": "Use B's token count",
        "E_reorder_only_minus_E": "Reorder repeats",
        "E_monotone_minus_E": "Repeat strongest first",
        "E_one_per_token_minus_E": "One pair per token",
    }
    results.plot_intervals(
        panels,
        labels,
        f"{split[data['split']]} · Does it matter which tokens get another pair?",
        "Change in hotspot recall relative to M03E's learned allocation. All controls keep 256 decoder pairs.",
        destination,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("followup", type=Path)
    parser.add_argument("split", choices=("validation", "test", "shifted"))
    args = parser.parse_args()
    output = args.followup / "analysis" / "shared_localization" / "B_vs_E"
    output.mkdir(parents=True, exist_ok=True)
    data = replay(args.original, args.followup, args.split)
    (output / f"allocation_{args.split}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    plot(data, output / f"allocation_{args.split}.png")
