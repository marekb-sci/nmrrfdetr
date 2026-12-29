# Milestone 04 — denser sampling or a larger encoder?

**Follow-up.** [The fine-grid training plan](04_timing-and-training.md) continues M04C with more late splits, comparing 4 × 4 patches and overlapping 8 × 8 patches at stride 4.

**New results.** [The overlap study](04_overlapped-pairs.md) follows two nearby peaks through time, with matched spectra, side-by-side trajectory panels and an offline viewer.

**Four runs.** M04A tests whether a token benefits from remembering its earlier localization candidates. M04B, M04C and M04D ask where to spend about five times [M03B's](03_shared-results.md) compute. All three keep M03B's parallel proposal head. Their measured forward, loss and backward operation counts agree within 0.4%.

**Launch from the repository root.** Use `bash milestone04/train_batch.sh` for M04A → M04B → M04C locally and `bash milestone04/train_colab.sh` for M04D on Colab. These queues run independently. The [run guide](04_training.md) covers scoring, recovery and the dense pair's fallback. The [compute and Colab notes](04_compute-and-colab.md) cover the measurements and transfer checks.

## What changes?

For one 512 × 512 spectrum, `N` counts tokens and `H[N, 256]` holds their projected features. Each produces `K=4` localization candidates with ranking scores `S[N, 4]`. The encoder column gives internal width × blocks. All models keep `Q=256` decoder pairs and the same learned [content queries](../query-notation.md).

```text
             patch / stride     encoder          H                proposals       S
M03B reference 16 / 16     →   384 × 12   → [1024, 256]   →   parallel   → [1024, 4]
M04A GRU       16 / 16     →   384 × 12   → [1024, 256]   →   GRU × 4    → [1024, 4]
M04B overlap   16 /  8     →   384 × 12   → [4096, 256]   →   parallel   → [4096, 4]
M04C small      8 /  8     →   384 × 12   → [4096, 256]   →   parallel   → [4096, 4]
M04D large     16 / 16     →   768 × 20   → [1024, 256]   →   parallel   → [1024, 4]

S → global top 256 of NK → selected features [256, 256]
  ├→ auxiliary encoder trajectories [256, 6, 2]
  └→ localization queries r = adjusted boxes [256, 4]
     → pair with learned c [256, 256] → decoder → trajectories [256, 6, 2]
```

The [decoder check](../query-notation.md#what-happens-to-the-six-encoder-keypoints) explains why the auxiliary paths have their own branch.

- **M04A vs M03B** tests communication between candidates at about 2% extra arithmetic. Keep the four slot projections and classifiers. A shared GRU with 128 hidden units reads the projected features in slot order and adds a correction before scoring and localization. Reset per token. Each step proposes a whole trajectory. A later slot can win without the earlier ones.
- **M04B vs M04C** compares overlapping 16 px patches with disjoint 8 px patches on the same 64 × 64 grid. Both score 16,384 candidates and give the decoder the same number of encoder features. B keeps the learned kernel. C uses 8 × 8 filters fitted to approximate B's patch features using unlabeled training spectra. The [transfer check](04_compute-and-colab.md#what-changes-before-training) explains why cropping the kernel would handicap C.
- **M04D vs M04B and M04C** compares spending the same arithmetic on richer features at 1,024 locations or on sampling 4,096 locations. D keeps M03B's grid and 4,096 scores. Its width, depth and attention schedule change together. M04D vs M03B measures the combined benefit of that larger encoder.

**Keep four slots.** In the 32 M03B test spectra, only 15 of 6,127 selected source tokens sent all four candidates to the decoder. Just 50 coarse cells with hotspot targets contained five or more centers, covering 267 of 4,091 hotspot targets. On the 8 px grid there were none. Neighbors can predict across cell boundaries and ranking may suppress late slots. This is weak motivation for a higher cap. Leave dynamic stopping and longer emission sequences out of this batch.

## How much changes before training?

On the eight validation spectra, M03B's starting model recovered **365 of 1,022** hotspot targets among the 200 highest-confidence paths per spectrum. Overlap recovered **468**, and the fitted 8 × 8 filters recovered **463**. Overlap improved strict recall on every spectrum at initialization. Record epoch zero for every run. Compare final quality and the improvement from each model's own start.

B and C differ on 183 targets despite the five-hit gap. Keep the original overlap run to test the full warm start. To isolate the effect of overlap, reserve **M04B0** as a follow-up. Start the 16 × 16 convolution with C's fitted kernel in the center and zeros around it, then train all weights. This reproduces C's initial matches on all 1,022 targets and lets the model learn to use the extra context. B0 vs C tests that context. B vs B0 tests transfer.

Switching an **already trained** M03B to overlap at inference moved recall from 476 to 481 hits. It gained 147 targets and lost 142. Training on the new grid is still an open question.

## Which peaks should benefit?

The [half-cell experiment](03_strict-recall.md#does-patch-placement-still-matter) motivates a finer grid. Count **all** true trajectory box centers in aligned 16 px and 8 px cells. Match across the whole spectrum, then score hotspot targets in the same fixed groups for every model.

| Target group | Test targets | M03B strict recall at 200 | Main question |
|---|---:|---:|---|
| Alone at 16 px | 1,113 | 68.9% | Does any change hurt easier peaks? |
| Shared at 16 px, alone at 8 px | 1,768 | 38.4% | Do B and C gain more than D where the grid separates centers? |
| Still shared at 8 px | 1,210 | 35.7% | Can A or D help where finer sampling leaves neighbors together? |

Also translate each validation scene and its noise together by (+4, +4) and (+8, +8) native pixels, undo the translation on predictions and score each view separately. Count targets that switch match status relative to the original. The 4 px shift tests half a fine cell. The 8 px shift tests half a coarse cell and a whole fine cell.

## Training and evaluation

1. Start each run independently from Milestone 02 A-single epoch 195 in [the training config](../../milestone04/configs/grid_emission_512.yaml). Repeat M03B's 51,200 hotspot scenes in order for 100 epochs with fresh AdamW at 0.00005, effective batch 16 and keypoint weight 2.0. Uniform scenes stay in evaluation. Keep the offsets in native pixels, decoder attention, matching and content assignment fixed.
2. Reuse [M03B's run](../../outputs/03_hotspots/batch.vx5hPO/M03B/run.json) after checking seeds, data, initialization, microbatch and evaluation settings. Compare after equal exposure. Record elapsed time, memory, hardware and skipped updates. If the microbatch changes, repeat the affected control at the new size.
3. **Screen on epoch-100 validation strict hotspot recall at 200.** Rank the decoded paths by confidence, keep 200 per 200-peak spectrum and rematch one-to-one at all six times. The known count makes this a ranking diagnostic. M03B recovered 476 of 1,022 validation targets (46.58%), 45.91% on test and 44.75% on sine bends. Repeat with checkpoints chosen by the original scored strict validation rule.
4. Compare hotspot precision, recall and F1 at score ≥ 0.5, with all 256 paths and after calibration at 0.5 false positives per spectrum. Report the achieved false positives per spectrum. Compare proposal coverage, duplicates, strict recovery when motion is required, displacement errors on common starts and stationary travel.
5. Give paired 95% intervals over spectra and check both curve families. The existing test set informed this plan. Confirm any gain on fresh scenes, a second training seed and the [designated pair sweep](03_grid-and-motion.md#what-would-justify-keeping-a-change). A pair succeeds only if two predictions recover its two trajectories.

## Reading W&B

All four runs use project `nmr-peak-trajectories-m04` and group `m04-grid-emission-512-v1`. The [validation curves](04_training.md#what-appears-in-wb) retain [M03's names](03_wandb.md#epoch-curves) and add `val/hotspot_precision_strict`, `val/hotspot_f1_strict` and their `_loose` counterparts at score ≥ 0.5. Read `val/hotspot_recall_strict_top200` separately as a ranking diagnostic. Hardware, microbatch, patch size, stride, initialization and the transfer coefficient are run metadata. Keep the target groups and translation tables for the paired analysis after training.

| Run name | Comparison |
|---|---|
| `M04A-gru-p16-s16-k4-q256` | M03B |
| `M04B-overlap-p16-s8-k4-q256` | M03B, M04C and M04D |
| `M04C-small-fit-p8-s8-k4-q256` | M04B and M04D |
| `M04D-large-w768-d20-p16-s16-k4-q256` | M03B, M04B and M04C |

## What earns a follow-up?

- If A helps, reset the GRU state between slots to check how much of the gain comes from recurrence. Then pair the GRU with the strongest encoder. Reserve **M04E** for D + GRU and **M04F** for C + GRU. If overlap wins, combine it with the GRU instead. None of these combinations is in the first batch.
- If the finer grid helps, compare one slot per fine token with M03B. Both score 4,096 candidates. This checks how much of the gain survives at equal candidate count.
- If only all-query coverage improves, study ranking. A practical gain should also survive calibration. If none of the changes helps, keep M03B and test input-dependent content with localization fixed. Leave changes to Q and query self-attention for separate comparisons.
