# Milestone 03 — can several candidates share one localization?

See the [training results](03_shared-results.md) for what changed after the decoder adapted.

Run the [two trainings](../../milestone03/train_shared_batch.sh) sequentially from the repository root.

```bash
bash milestone03/train_shared_batch.sh
```

For a CPU check add `--smoke`. The [single-run launcher](../../milestone03/train_shared_localization.sh) accepts `--variant M03E` or `--variant M03F` and defaults to E. A new launch gets a fresh directory under `outputs/03_hotspots/`. The [randomized content experiment](03_query-assignment.md) runs separately.

## What changes?

Use the [query notation](../query-notation.md). Each of the 1,024 encoder tokens supplies four independently scored candidates. All 4,096 scores compete for the same 256 decoder pairs. The 256-dimensional projection and the count of 256 decoder pairs are separate quantities.

| Model | Token projections | Independent scoring heads | Possible initial locations per token | Decoder pairs |
|---|---:|---:|---:|---:|
| M03B | 4 | 4 | 4 | 256 |
| M03E | 4 | 4 | 1 | 256 |
| M03F | 1 | 4 | 1 | 256 |

**B → E tests localization.** All four scoring projections stay trainable. The first projection supplies the box and six initial keypoint positions for every winner from its token. All four initial offsets are zero. The [model](../../milestone03/model.py) also shares the learned box adjustment of that token's highest-ranked winner. If candidates from one token finish at ranks 3 and 81, the decoder gets $(c_3, r_3(x))$ and $(c_{81}, r_3(x))$. Each content query retains its own learned keypoint embeddings. The decoder can move the two predictions apart.

**E → F tests scoring capacity.** Four classifiers read one projected token feature. B and E each give those classifiers separate projections. At initialization all projections are copies, so E and F start with the same winners and predictions. The first optimizer update lets E's projections diverge. Comparing B directly to F measures both changes together.

**Why keep four scores?** Ranking already determines how many candidates each token sends to the decoder. A token can win zero through four places, including one for a strong isolated peak. A single score with a fixed penalty for later copies ties peak strength to multiplicity. Four learned scores allow the second score to change independently of the first. Each classifier has its own weights. The model learns their order and the scores need not be statistically independent. Their values determine selection and rank. The decoder receives the content and localization queries.

**Training caveat.** The encoder still uses one-to-one assignment for the selected candidates. Two winners from one token may be assigned to different targets and pull the same initial geometry in different directions. This experiment includes that training effect. A drop in E could come from the encoder supervision, the decoder's ability to separate siblings, or both. Check the selection counts as well as duplicate predictions. The fourth slot in [trained B](03_results.md#what-changed-inside-b) was rarely selected.

The [configuration](../../milestone03/configs/shared_localization_512.yaml) starts each run independently at Milestone 02 A-single epoch 195 with fresh AdamW. It repeats B's 51,200 hotspot training scenes over 100 epochs, effective batch 16, keypoint loss weight 2.0, model seed and −5 bias adjustment on extra classifiers. The shared memory probe starts at two spectra per forward pass, matching B, and can fall back to one. See the [W&B names and curves](03_wandb.md).

## Could a monotone rule reproduce B's allocation?

On the CPU test replay B selected 8,192 candidates from 6,127 source tokens across 32 spectra. That leaves **2,065 extra pairs** after the first winner per token. There were 4,576 tokens with one winner, 1,052 with two, 484 with three and 15 with four.

Rank the selected tokens within each spectrum by their highest candidate score. If each later copy's score increases with the original score, the tokens receiving a second pair must occupy a prefix of that ranking. A shorter or equal prefix gets a third and a still shorter or equal prefix gets a fourth. Ties use a consistent token order.

The [allocation plot](../../outputs/03_hotspots/batch.vx5hPO/analysis/query_assignment/allocation.png) shows what happens if we keep the histogram of winners per token in each spectrum and sort it. **927 extra pairs (44.9%) move to a different token.** Even if we choose all three prefix lengths separately for each spectrum to maximize agreement with B, at least **859 extra pairs (41.6%)** move. The minimum is 42.8% on validation and 42.6% on sine bends.

This measures disagreement with B at a fixed token order, set of selected tokens and decoder budget. A model trained with a single score could change the ordering. The calculation says nothing by itself about the recall cost of reallocating a pair.

## How much work does sharing save?

The [CPU operation count](../../outputs/03_hotspots/batch.vx5hPO/analysis/query_assignment/shared_localization.json) uses one 512 px, 200-peak fixture in training mode with the same starting weights. PyTorch counts a multiply and an add as two operations. The replay uses the math attention backend to include the attention matrix products. Elementwise, sorting and indexing costs are incompletely represented. The backward count includes the forward pass and loss. It excludes data loading and the optimizer step. Training time can change by a different amount.

| Model | Parameters | Forward GFLOPs | Forward + loss + backward GFLOPs | Saved vs B |
|---|---:|---:|---:|---:|
| M03B | 30,001,316 | 66.263 | 198.190 | — |
| M03E | 30,001,316 | 66.263 | 198.190 | 0% |
| M03F | 29,803,940 | 65.861 | 196.982 | 0.61% |

F removes three $256 \times 256$ projections over 1,024 tokens. That saves 197,376 parameters and 402,653,184 operations. Once the projection is shared, the three extra two-logit classifiers together cost about 3.15 million operations, or 0.0047% of B. There is little computational reason to impose a one-score rule.

B already uses common box and keypoint heads after top-256 selection. Those heads cost about 0.812 GFLOPs. E and F keep the dense batch of 256 rows and repeat the same geometry calculation for siblings. In B's test replay the 256 winners came from 191.47 unique tokens on average. Computing geometry once per unique token would save another 0.205 GFLOPs (0.31%) at that allocation, before the cost of grouping tokens. This optimization is outside these two runs. All variants keep the backbone and full decoder.

## Can frozen B separate siblings from shared references?

The [replay](../../demonstrations/03_shared_localization.py) puts B's epoch-100 weights into E's architecture with zero offsets. It checks that selected token IDs, slot IDs and ranks agree for every spectrum. The largest measured difference between sibling box centers from repeated dense calculations was 0.000031 native pixels on CPU. F is counted for cost only because switching the projection of a trained classifier could change selection.

In the [CPU test predictions](../../outputs/03_hotspots/batch.vx5hPO/analysis/capacity/M03B_test.npz), slot one supplied the first winner of all 6,127 selected tokens. It already has zero offset. So the intervention kept each first winner's localization query and gave it to the 2,065 later winners from those tokens. The decoder still updates all 256 predictions jointly.

[Frozen comparison plot](../../outputs/03_hotspots/batch.vx5hPO/analysis/query_assignment/shared_localization.png) · [Measurements](../../outputs/03_hotspots/batch.vx5hPO/analysis/query_assignment/shared_localization.json)

| 32 test spectra with 200 peaks each | Original B | Same weights with shared localization |
|---|---:|---:|
| Strict hotspot recall at score ≥ 0.5 | 42.2% | 38.8% |
| Strict hotspot recall, all queries | 47.4% | 41.7% |
| Loose hotspot recall at score ≥ 0.5 | 71.8% | 63.4% |
| Loose hotspot recall, all queries | 86.3% | 72.8% |
| Loose false positives per spectrum at score ≥ 0.5 | 8.81 | 16.97 |
| Source tokens matching ≥2 distinct scored paths | 420 | 125 |
| Same-token duplicate predictions | 29 | 352 |

The last two rows count loose matches across whole spectra at score ≥ 0.5. A duplicate is an unmatched prediction close enough to a target that another winner from the same source token matched. Across all spectra, 1,551 tokens sent multiple candidates to the decoder. The fraction of these tokens recovering multiple targets fell from 27.1% to 8.1%. Strict scored recall also fell on validation (42.7% to 39.1%) and sine bends (40.5% to 37.3%). These are frozen interventions. E and F get the opportunity to learn from the new geometry.

Reproduce the counts and plot on CPU from the repository root.

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m demonstrations.03_shared_localization outputs/03_hotspots/batch.vx5hPO
```

## Compare training progress

The [log comparison](../../demonstrations/03_shared_results.py) reads B and E and includes F once its history appears. Run it from the repository root with the original batch and the new batch as arguments.

```bash
uv run --project environments/gpu --locked --no-sync \
    python -m demonstrations.03_shared_results \
    outputs/03_hotspots/batch.vx5hPO outputs/03_hotspots/batch.dEObaA
```

The [comparison plot](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/comparison.png) and [JSON](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/comparison.json) are snapshots through the latest epoch common to the included runs. After training the JSON includes training times, peak reserved memory, test and sine-bend results. The `common_motion` section compares displacement errors on starts that every included model recovered. Strict recall before filtering is missing from the original B logs. The CPU checkpoint replay below supplies that measurement for the selected epochs.

“Extra pairs” counts places beyond the first per selected token. Check it alongside the number of tokens matching at least two distinct targets and the number of same-token duplicates. Low duplicates can also mean the model stopped selecting siblings.

The JSON also gives extra matches per extra pair, both before and after score filtering. A token with three distinct matches contributes two extra matches. Divide by the total number of decoder pairs beyond the first per token, using the same denominator for both filters. The result describes how often repeated attempts recover distinct targets. Establishing what would happen with those pairs reassigned to other tokens requires a separate control.

Use `--only-e` to keep the B–E comparison independent of F's progress. The two-run snapshot goes under `outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/B_vs_E/`.

After evaluation, append `--replay` to the comparison command to score the last checkpoints on CPU. Use `--best` for the strict-validation winners. The two versions write `selection.json` and `best_selection.json` with matching plots under `outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/`. The replay includes A for comparison if it is in the original batch. Compare the 200 highest-confidence predictions per spectrum, all 256 predictions and the standard 0.5 cutoff. The top-200 diagnostic uses the known scene count. It measures ranking quality under a fixed output budget. Each rule rematches the whole spectrum before counting hotspot hits. The 95% intervals resample paired spectra 10,000 times at fixed trained weights. They leave training seed uncertainty open.

The separate `sibling_matches` section holds the original all-query matches fixed. For each token that matched at least two distinct targets, count whether at least two of those matches survive each filter. Rematching could give another sibling credit for a dropped target. This diagnostic isolates the retention of the original matches. The comparison plot uses rematching at the loose gate.

## What if B and E distribute their pairs over the same number of tokens?

The [allocation control](../../demonstrations/03_allocation_control.py) freezes both epoch-100 models. On each spectrum, count the distinct source tokens among B's original winners. Give E the same number of tokens, using its own scores to choose them. First take each selected token's best candidate, then fill the remaining places from those tokens in score order. Rank the resulting 256 candidates by their original scores. Repeat with B using E's count, and with E sending exactly one candidate from each of 256 tokens.

This changes the number of repeated attempts. It preserves each model's scoring and localization weights. The chosen tokens and content ranks can change. Matching a count leaves the actual token identities free to differ. For each native prediction the demo checks that the rule reproduces its exact winner set at its own count.

## What if E hands out repeats in order of the first score?

The same demo runs two additional controls on E. Keep every selected token, the rank of its first appearance and the histogram of how many tokens get one, two, three or four pairs in each spectrum. Keep the 256 learned content queries in their usual order. The only change is which tokens provide the localization queries at repeat ranks.

1. **Reorder only.** Collect the ranks at which tokens receive a second pair. Assign these ranks to the original recipients in descending order of their first score. Repeat for the third and fourth pairs. Each token keeps its original number of pairs.
2. **Monotone allocation.** Use the same ranks. If 50 tokens received a second pair, give those places to the 50 highest-scoring tokens. If 12 received a third pair, give those to the top 12. Do the same for fourth pairs.

For example, the source token sequence `7 1 6 6 7 3 6 6` gives tokens 7, 1, 6 and 3 two, one, four and one pairs. Reordering gives `7 1 6 7 6 3 6 6`. Monotone allocation gives `7 1 6 7 1 3 7 7`. All three sequences use the same four tokens with the same first ranks.

The demo substitutes artificial encoder logits just to enforce these rankings. Final confidence still comes from the trained decoder. The monotone control uses E's own per-spectrum histogram and repeat ranks. It tests a constraint implied by a one-score model with a fixed, increasing function of the first score for each copy. A real one-score model would also have to choose the histogram and ranks, and could learn a different order of first scores.

Run all controls on CPU from the repository root.

```bash
for split in validation test shifted; do
    CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
        python -m demonstrations.03_allocation_control \
        outputs/03_hotspots/batch.vx5hPO outputs/03_hotspots/batch.dEObaA "$split"
done
```
