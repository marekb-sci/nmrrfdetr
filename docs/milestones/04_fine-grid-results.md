# Milestone 04 — where does a finer grid help?

**This page covers C, I and J.** The [Milestone 04 recap](04_results.md) adds the completed G, H and K controls. It uses K as the simple baseline and I as the accuracy reference. Both stride-4 runs here improve on C. I leads on ordinary spectra and early splits, with fewer warnings on bright singles. Late splits alone leave the choice between I and J open. Every strict late-pair success used slot 0 from two distinct tokens. Swapping the localization queries also shows that both box quality and the receiving model matter.

Open the [12-page comparison](../../outputs/04_overlap/m04-overlap-512-v1/last/continuation/panels.pdf) or the [long poster](../../outputs/04_overlap/m04-overlap-512-v1/last/continuation/panel.png). Page 1 gives a useful warning against picking a winner by eye. Only J recovers both late paths on #010. Both I and J recover both on #178, where C loses both. Page 8 shows what happens when the two peaks are replaced by one bright peak.

The [four-column version](../../outputs/04_overlap/m04-overlap-512-v1/last/continuation/strides/panels.pdf) pairs the non-overlapping and overlapping patches at each stride. For one model at a time, see [C](../../outputs/04_grid/batch.PfrNyv/M04C/panels.pdf), [B](../../outputs/04_grid/batch.PfrNyv/M04B/panels.pdf), [I](../../outputs/04_grid/batch.EhdZXd/M04I/panels.pdf) and [J](../../outputs/04_grid/batch.EhdZXd/M04J/panels.pdf). Each page compares the encoder's auxiliary estimate, the final paths and the paths left after scoring. [How these reports are generated](04_training.md#automatic-close-peak-panels).

Page 2 separates two different failures. In I on #215 both decoded predictions match, but the second scores 0.38 and disappears at the cutoff. In J on #161 both auxiliary paths match and only one decoded path matches, even with no threshold. The reverse can happen too. I on #178 (page 1, late) goes from one accurate auxiliary estimate to two accurate decoded paths.

## What the two pairs of runs tell us

The smaller non-overlapping patch has a modest advantage on ordinary hotspots at both strides. The much bigger difference is between the old and new **training runs**. Both new runs also had twice the total exposure after the M02 checkpoint, with [more close pairs in the second half](04_timing-and-training.md#which-scenes-change).

| Last weights | Patch / stride | Training after M02 | Quadratic F1 | Sine F1 |
|---|---|---|---:|---:|
| [M04B](../../outputs/04_grid/batch.PfrNyv/M04B/evaluation.json) | 16 / 8 | 100 epochs | 67.53% | 67.31% |
| [M04C](../../outputs/04_grid/batch.PfrNyv/M04C/evaluation.json) | 8 / 8 | 100 epochs | 70.26% | 70.77% |
| [M04I](../../outputs/04_grid/batch.EhdZXd/M04I/evaluation.json) | 4 / 4 | C + 100 enriched epochs | 85.09% | 84.86% |
| [M04J](../../outputs/04_grid/batch.EhdZXd/M04J/evaluation.json) | 8 / 4 | C + 100 enriched epochs | 83.56% | 82.48% |

These are strict whole-path F1 scores inside the two hotspot ellipses, at score ≥ 0.5. Match all 200 targets one-to-one first. A prediction must stay within 1.5 native pixels in x and 3 in y at all six times. Count unmatched predictions by their own starting location. Each family has 32 frozen spectra, 4,091 hotspot targets for quadratic motion and 4,078 for sine.

[Paired 95% intervals](../../outputs/04_grid/batch.EhdZXd/grid_probe/summary.json) resample entire spectra 10,000 times within each family, recomputing F1 from pooled counts. Differences are in percentage points.

| Smaller footprint minus wider footprint | Quadratic | Sine |
|---|---:|---:|
| C − B at stride 8 | +2.73 [1.46, 3.96] | +3.45 [2.07, 4.83] |
| I − J at stride 4 | +1.54 [0.70, 2.38] | +2.38 [1.24, 3.49] |

Each comparison has just one training seed. These intervals describe variation across evaluation spectra given these checkpoints. In each pair the smaller kernel was fitted to approximate the wider one. The wider kernel transferred directly. The result includes that initialization difference.

The practical gain includes motion. On the 1,254 quadratic hotspot targets that no stationary prediction could cover, strict recall was 53.3% for C, 76.6% for I and 73.8% for J. A low false-positive budget is still hard. At the threshold calibrated for ≤ 0.5 strict false positives per whole spectrum, test hotspot recall was only 1.4%, 5.4% and 4.0% respectively. The observed test false-positive counts per spectrum were 0.56, 0.63 and 0.66. F1 at 0.5 does not imply reliable high-confidence reconstruction.

## The shared-start experiment

### The original 256 backgrounds

The [complete CPU replay](../../outputs/04_overlap/m04-overlap-512-v1/last/continuation/summary.json) uses the [same backgrounds](04_overlapped-pairs.md) as the first overlap study. Each has 198 surrounding peaks. Replace the two designated peaks by an early split, a late split or one stationary peak with their summed amplitude. Half the backgrounds use quadratic motion and half use sine motion. These examples helped motivate the new training mix. Interpret this as a follow-up on known scenarios.

![Recovery of early and late pairs, single-peak controls and separation through the acquisition](../../outputs/04_overlap/m04-overlap-512-v1/last/continuation/pair_recovery.png)

| Model | Both early paths | Both late paths | Both late paths with all Q | Two starts on a single |
|---|---:|---:|---:|---:|
| C | 83 | 15 | 15 | 68 |
| I | 176 | 60 | 64 | 31 |
| J | 157 | 53 | 58 | 52 |

Use the strict gate and score ≥ 0.5 except in the all-Q column. Each count is out of 256. The single-peak control sometimes attracts two matches near the start. In zero cases did a model reproduce both absent late paths on the single-peak input.

**Late splits are a close comparison.** Both I and J recovered 42 of the same pairs. I alone recovered 18 and J alone recovered 11. I − J is +2.73 percentage points with a paired 95% interval of [−1.17, +6.64]. On early splits I leads by +7.42 [+1.56, +13.28] and on single-peak warnings I is lower by 8.20 [3.12, 13.67]. These are descriptive intervals over backgrounds for fixed checkpoints. The two improvements over C on late pairs are much larger, +17.58 points for I and +14.84 for J.

All 60 late successes by I and all 53 by J used **two slot-0 queries from different encoder tokens**. The tokens were adjacent in 57/60 and 53/53 cases respectively. Even with identical starts, the model can use spatially distinct evidence.

| Late split, both recovered through | C | I | J |
|---|---:|---:|---:|
| Start | 135 | 187 | 169 |
| Halfway | 133 | 185 | 169 |
| Three quarters | 64 | 145 | 127 |
| End | 15 | 60 | 53 |

Each prefix rematches globally, so rows need not contain the same predictions. The largest remaining loss for I and J occurs in the final quarter. Removing the score cutoff recovers only four more pairs for I and five for J. On the **101 shared backgrounds** where all three matched both starts, follow the start matches to the end. Median absolute separation along the true split, divided by the true final gap, was **41.7% for C, 70.9% for I and 67.0% for J**. The fine models recover more of the motion but still tend to stop short.

The [early versus late examples](../../outputs/04_overlap/m04-overlap-512-v1/last/continuation/timing.png) illustrate these differences. The compact PDF and full replay agreed on all displayed query IDs and strict counts for the 27 shared examples per fine model. All original C results for the three conditions reproduced exactly.

### Separate validation backgrounds

The [validation scenes](04_timing-and-training.md#what-to-watch) are 64 quadratic backgrounds separate from the original overlap study. The [validation comparison](../../outputs/04_grid/batch.EhdZXd/pair_control.json) uses the final weights at score ≥ 0.5. I and J use their stored CUDA validation results. C was replayed on CPU using [the same 64 inputs and evaluation function](../../milestone04/pair_validation.py).

| Model | Both early paths | Both late starts | Both late paths | Median final gap, late | Two starts on a single |
|---|---:|---:|---:|---:|---:|
| C | 27 | 35 | 5 | 42.2% | 25 |
| I | 44 | 46 | 15 | 66.3% | 7 |
| J | 41 | 47 | 15 | 60.4% | 14 |

Both fine models recover three times as many late pairs here, and both produce fewer warnings on bright stationary singles. A nearby background peak can also trigger a second start, so this is a screening diagnostic. The gap ratio follows each model's own start matches, which select different subsets. A tie on 15/64 is weak evidence about the difference between I and J.

## Where can spatial resolution enter?

Using the [query notation](../query-notation.md), let N be the number of encoder tokens, K = 4 the slots per token and Q = 256 the decoder pairs. The projected map H has 256 channels. The same H feeds two branches.

```text
                H [N,256]  →  scores S [N,K]   →   top Q
C    8 / 8      [4096,256]    [4096,4]              256
I    4 / 4     [16384,256]   [16384,4]              256
J    8 / 4     [16384,256]   [16384,4]              256

H → S → top Q candidates → adjusted boxes r [Q,4] ─┐
H ───────────────────────→ feature map [N,256] ───┼→ decoder → paths [Q,6,2]
                           learned content [Q,256] ┘
```

One implementation detail changes the interpretation. The encoder also predicts six positions per path. The [pinned decoder](../query-notation.md#what-happens-to-the-six-encoder-keypoints) checks that the argument is present and uses the adjusted boxes for its spatial references. Zeroing the supplied six positions at the decoder entrance leaves scores and paths exactly unchanged in the CPU check. The encoder trajectory loss still supervises the shared network.

[Three-page diagnostic report](../../outputs/04_grid/batch.EhdZXd/grid_probe/grid_diagnostics.pdf) · [Quadratic](../../outputs/04_grid/batch.EhdZXd/grid_probe/test.png) · [Sine](../../outputs/04_grid/batch.EhdZXd/grid_probe/shifted.png)

### Who benefits?

Group each true trajectory by the coarsest grid that leaves its bounding-box center alone. Test 16, 8, 4 and 2 px square cells in that order. Count every neighboring center, including those outside the hotspot. For each model, keep the same global matches used in its ordinary evaluation.

| First cell size with one center | Quadratic targets | C recall | I recall | J recall |
|---|---:|---:|---:|---:|
| 16 px | 1,113 | 82.9% | 92.2% | 92.0% |
| 8 px | 1,768 | 70.5% | 85.4% | 83.3% |
| 4 px | 868 | 50.5% | 78.8% | 74.8% |
| 2 px | 244 | 43.9% | 58.2% | 58.6% |
| Still sharing at 2 px | 98 | 48.0% | 55.1% | 59.2% |

The largest I − C gain is +28.3 points on centers sharing an 8 px cell that separate at 4 px. For sine it is +26.6 points on the same type of target. Yet even the most isolated group improved. These are geometric groups. A localization candidate from another cell can still cover the target.

### Are there enough good localization proposals?

[The frozen probe](../../milestone04/grid_probe.py) changes one input at a time without retraining. It uses the same ordinary scenes as the evaluation. Tables below use CPU replays, with small numerical differences from the stored CUDA outputs. Recall uses all Q decoder outputs unless stated otherwise. There is no score threshold to tune in these interventions.

On quadratic motion, **loose coverage** was already near saturation. Within ±3 px in x and ±6 px in y, 98.5%, 99.1% and 99.2% of centers had a distinct adjusted reference for C, I and J. Tightening the gate to ±0.5 px in x and ±1 px in y reveals a larger difference, 55.6%, 72.9% and 71.4%. This extra gate measures center accuracy only. It never replaces the ordinary strict path metric.

### Which part can we transfer?

Swap the complete ranked list of adjusted boxes between frozen models. Keep the receiving model's content queries, feature map and decoder. Each cell below is strict path recall on quadratic hotspots, before the score cutoff.

| Receiving model | C boxes | I boxes | J boxes |
|---|---:|---:|---:|
| C | **71.5%** | 77.6% | 77.1% |
| I | 79.0% | **86.3%** | 84.9% |
| J | 77.1% | 84.9% | **84.2%** |

I's localization queries help C by 6.1 points. Holding C's localization queries fixed, moving to I's feature map and decoder helps by 7.5 points. The sine test repeats both effects, +5.0 and +7.0 points respectively. Both branches matter. The swaps also change which object goes to each rank. They cannot establish a unique percentage of the improvement due to either branch.

The [probe](../../milestone04/grid_probe.py) also keeps the exact chosen locations, ranks and boxes and smooths only the decoder's input map. It averages each 2 × 2 block then upsamples bilinearly to the original coordinates. I falls to 52.2% and J to 60.2%. They rely on spatial feature detail at inference. Smoothing alters feature statistics too, so a model trained with a coarser decoder map could perform much better.

### How many candidates need to compete?

At stride 4, K = 4 gives 65,536 scores. Among 8,192 selected candidates in the original quadratic test, 8,180 in I and all 8,192 in J came from slot 0. Initializing extra slots with a negative bias can discourage their use. Slot utilization alone cannot prove that training with K = 1 will be equivalent.

The following checks keep the full decoder map and refill all 256 ranks. The eligible column counts candidates allowed into the global ranking. All scores were still computed. The results are **strict recall before the final score cutoff** on the quadratic test.

| Selection on the fine map | Eligible | I | J |
|---|---:|---:|---:|
| All four slots per token | 65,536 | 86.26% | 84.16% |
| Slot 0 at every location | 16,384 | 86.21% | 84.16% |
| Two best slot-0 locations in every 8 × 8 region | 8,192 | 85.77% | 83.96% |
| One best slot-0 location in every 8 × 8 region | 4,096 | 79.91% | 79.37% |
| One fixed location per 8 × 8 region, all four slots | 16,384 | 56.69% | 56.64% |

The second and last rows allow exactly as many candidates as C. Their outcomes are very different. For the last row, choose one of the four positions in each 2 × 2 block of fine tokens. Use the same offset across the spectrum, repeat for each offset and average. This can discard a strong detection before ranking. Keeping the highest-scoring position in each block is much better, even with only 4,096 eligible candidates. A detector trained at stride 8 can learn to compensate for the coarser spacing, so the fixed-offset result describes only this intervention.

**The second good location matters most in crowded cells.** Relative to slot 0 everywhere, limiting I to the best single location per 8 × 8 region costs just 1.70 points when the true center is alone at 8 px. It costs **18.66 points** [16.01, 21.24] for the 868 centers that separate at 4 px. Keeping the best two instead recovers almost all of that loss, from 63.59% back to 81.22% versus 82.26% with slot 0 everywhere. J shows the same pattern with losses of 1.84 and 13.13 points. Each grouping is based on the targets, independently of the token a model actually selected.

On the sine test, the corresponding single-location losses for I are 0.92 points on centers alone at 8 px and 19.13 points on the 805 centers that separate at 4 px. For J the losses are 1.61 and 13.17 points. Selecting the best two sites per region leaves overall recall within 0.15 points of unrestricted I and 0.07 points of unrestricted J.

This favors dense spatial scoring followed by local selection. Reducing the number of eligible scores alone did very little when good locations survived. The experiment leaves open how cheaply a model can *find* those locations in the first place. A small detail for exact replication is that masking the other slots can change score tie-breaking. In J on sine spectrum 12, two equally ranked slot-0 candidates exchanged ranks. The set stayed the same.

## What to try next

1. **Measure enrichment at stride 4.** The [G and H controls](04_results.md#what-earned-the-improvement) separate 100 more epochs, the enriched mix at stride 8 and the grid change at fixed 8 px footprint. An ordinary continuation matched to I or K would measure the mix at stride 4.
2. **Repeat the single-slot comparison across seeds if small gains matter.** [M04K](04_single-slot.md) uses I as the reference and holds Q = 256 fixed. Extra slots rarely survive selection, yet I leads by 0.55–0.73 F1 points. Both runs inherit the same four-slot parent.
3. **Vary the proposal and decoder grids separately.** Train a shared fine encoder with a fine or pooled proposal map, crossed with a fine or pooled decoder map. Keep the receptive field, training scenes, initialization and Q matched. Fit the pooling adapters during training so the decoder can adapt. Compare ordinary F1, late-pair recovery and bright-single warnings together.
4. **Try stride 2 cheaply.** In the quadratic test only 244 of 4,091 hotspot centers first become isolated at 2 px. I misses 102 of those. Recovering every one would add 2.5 recall points from this group alone. Other groups can also benefit. A full stride-2 transformer has N = 65,536 tokens, 4× the stride-4 count and about 16× the attention pairs at the same window layout. Total time and memory also depend on the other layers and attention kernels.

The [convolutional encoder review](04_convolutional-encoders.md) compares working CPU prototypes. A feature pixel becomes one token after flattening. Its sampling stride and receptive field are different quantities. Start with stride 4 so the comparison uses the same number of locations as I. Preserve fine spatial detail and add context from a coarser stage. The first experiment can keep the existing proposal heads, position encoding and decoder. A projected stride-2 branch can then test denser candidate generation while the decoder continues to read the stride-4 map.

```text
512 × 512 input → conv F₂ [256,256,d₂] → conv F₄ [128,128,d₄] → F₈ [64,64,d₈]
                                             ↓                    ↓
                                      project to 256    +    upsample and project
                                             ↓
                                   H₄ [16384,256] → S [16384,K] → top Q → r [Q,4]
                                             └────────────────→ decoder with (c,r)
```

Here d₂, d₄ and d₈ are the channel widths at each stride. A convolutional encoder may need a different warm start. Compare matched training schedules and include a transformer trained from the same starting conditions when judging the backbone itself.

## Reproduce the grid checks

From the repository root with the original checkpoints and frozen benchmark, run the following on CPU. The first step caches each spectrum separately. An interrupted replay can restart from its last complete file. The report checks checkpoint and scene digests, exact target arrays and the F1 values in each original evaluation.

```bash
export CUDA_VISIBLE_DEVICES=""
uv run --project environments/gpu --locked --no-sync python -m milestone04.grid_probe \
    outputs/04_grid/batch.PfrNyv/M04C outputs/04_grid/batch.EhdZXd/M04{I,J} \
    --output outputs/04_grid/batch.EhdZXd/grid_probe --threads 5
uv run --project environments/gpu --locked --no-sync python -m milestone04.grid_results \
    outputs/04_grid/batch.PfrNyv/M04C outputs/04_grid/batch.EhdZXd/M04{I,J} \
    --extra outputs/04_grid/batch.PfrNyv/M04B outputs/04_grid/batch.NzrHJI/M04{G,H} \
    outputs/04_grid/batch.l1xAzR/M04K --output outputs/04_grid/batch.EhdZXd/grid_probe
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_fine_grid \
    outputs/04_grid/batch.EhdZXd/grid_probe
```

The extra directories add the matched controls to the paired F1 report. To reproduce C's 64-background control, load the same checkpoint in the same environment and call the validation function directly.

```python
import torch
from milestone04.model import load_detector
from milestone04.pair_validation import pair_samples, validate_pairs

torch.set_num_threads(2)
model, _ = load_detector("outputs/04_grid/batch.PfrNyv/M04C/last.pt", "cpu")
print(validate_pairs(model, "cpu", pair_samples(64)))
```

The [separate pair replay](04_timing-and-training.md#reproduce-the-checks) uses the original overlap backgrounds. After that replay, append `--pairs outputs/04_overlap/m04-overlap-512-v1/last/continuation` to the plotting command above for the third page and the pair recovery figure. The compact panel needs only the selected inputs and runs automatically. To reproduce the four-column version, run

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m milestone04.panels outputs/04_grid/batch.PfrNyv/M04{C,B} \
    outputs/04_grid/batch.EhdZXd/M04{I,J} \
    --output outputs/04_overlap/m04-overlap-512-v1/last/continuation/strides
```
