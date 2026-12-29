# Milestone 04 — how dense should the grid be?

**Use M04K as the simple baseline for new architectures. Keep M04I as the accuracy reference.** Both score a location every four pixels. K uses one slot per token and keeps most of I's gain. I has a small, consistent edge on ordinary hotspot F1. The choice of slot count saves very little transformer compute.

- **High confidence in a dense grid.** Halving the stride gives a large gain even with the same patch footprint. Reducing the footprint at a fixed stride gives a smaller gain.
- **High confidence that one slot works at inference here.** There is less evidence about learning. Keeping four slots through continuation gives slightly better F1 and a larger advantage for some close pairs.
- **Moderate evidence for two uses of fine detail.** The ranked localization queries and the features sampled by the decoder both matter. The swaps also test how well components trained together work with a different partner.
- **Late motion remains the main difficulty in the shared-start test.** K recovered 175 early pairs and 62 late pairs with identical true endpoints. Keeping every decoded path lifted late recovery to just 65.
- **I and K tend to lose the same peaks.** The [one- versus two-peak analysis](04_peak-counts.md) checks visible curves, strict and loose matches, early and late motion, and the cost of duplicating a true single. On 256 late pairs, I and K each drew two curves while J drew one on 36 backgrounds. The opposite happened on 16.

[![F1 changes, strict pair counts, decoder swaps and late split recovery](../../outputs/04_grid/batch.l1xAzR/recap/results.png)](../../outputs/04_grid/batch.l1xAzR/recap/results.pdf)

Open the [one-page summary](../../outputs/04_grid/batch.l1xAzR/recap/results.pdf) or the [six-model comparison](../../outputs/04_grid/batch.l1xAzR/recap/panels.pdf) to follow the same peaks through C, G, H, I, J and K. Page 1 of the comparison shows two instructive late splits. On #010, G, H and J recover both paths while I and K recover one. On #178, all three stride-4 runs recover both and all three stride-8 runs miss both. Use the complete benchmark for rates.

## What earned the improvement?

At similar arithmetic cost, the first [B/C/D comparison](04_grid-and-emission.md) favored spatial density. B and C used stride 8 and reached **67.53% and 70.26%** strict hotspot F1 on quadratic motion. The wider, deeper D at stride 16 reached **48.90%**. D changed width, depth and attention together.

The recurrent head in A reached **47.49%**. Against its [matched M03B control](04_overlapped-pairs.md), A recovered 13 versus 15 early pairs, zero versus zero late pairs, and 20 versus 12 pairs with ordinary motions from the same start. The tested GRU gave no clear advantage on forced splits.

All five continuations start independently from [M04C at epoch 100](../../outputs/04_grid/batch.PfrNyv/M04C/last.pt). Each adds 51,200 spectra, 3,200 optimizer updates and zero skips. G uses ordinary hotspots. H, J, I and K use the [same enriched mix](04_timing-and-training.md#which-scenes-change). Read the rows as comparisons of final checkpoints. Only C is a parent.

| Comparison | What changes | Quadratic F1 difference | Sine F1 difference |
|---|---|---:|---:|
| G − C | 100 more epochs with a fresh optimizer | +5.26 [4.30, 6.20] | +4.50 [3.63, 5.41] |
| H − G | Add early and late pairs plus bright singles | −0.55 [−1.26, 0.22] | −0.41 [−1.04, 0.20] |
| J − H | Stride 8 → 4, same 8 × 8 patch | **+8.58 [7.54, 9.54]** | **+7.62 [6.48, 8.73]** |
| I − J | 8 × 8 → 4 × 4 patch at stride 4 | +1.54 [0.70, 2.38] | +2.38 [1.24, 3.49] |
| K − I | Four slots → one at stride 4 | −0.55 [−1.04, −0.07] | −0.73 [−1.23, −0.23] |
| K − H | Same number of candidates, four times as many locations | **+9.56 [8.36, 10.70]** | **+9.28 [8.24, 10.34]** |

These are percentage points at score ≥ 0.5, with [paired 95% bootstrap intervals](../../outputs/04_grid/batch.EhdZXd/grid_probe/summary.json) from 10,000 resamples of whole spectra. Each family has 32 spectra with 200 targets each. We match globally, then score inside hotspots. A strict hit must stay within 1.5 native pixels in x and 3 in y at all six times. The intervals quantify evaluation variation for **one training seed**. The sine family checks a change in motion shape. See also the [ordinary validation curves](../../outputs/04_grid/batch.l1xAzR/recap/comparison.png) and [64-background pair validation curves](../../outputs/04_grid/batch.l1xAzR/recap/pair_validation.png).

**Spacing is the strongest result.** J and H use the same parent, patch and input stream. J also needs padding, more compute and activation checkpointing. I and J hold spacing fixed, with a fitted small kernel in I and direct filter transfer in J. The smaller footprint helps too, in agreement with [C versus B](04_fine-grid-results.md#what-the-two-pairs-of-runs-tell-us). These measurements cover strides 16, 8 and 4. We have no trained stride-2 result.

**Motion improves with density.** Of 1,254 quadratic hotspot targets that no stationary prediction could cover, H recovers 60.93%, J 73.76%, I 76.56% and K 75.84%. The largest K − H gain in ordinary strict recall occurs for centers that share an 8 px cell and separate in 4 px cells. K recovers 662/868 versus H's 504/868 on quadratic motion (+18.2 points), and 606/805 versus 456/805 on sine (+18.6). Splitting a grid cell gives those neighbors separate places to compete.

## What does one slot cost?

In the [query notation](../query-notation.md), N counts encoder tokens, K counts localization candidates per token, and Q counts decoder pairs. The run suffix K identifies M04K. Shapes omit the batch dimension.

```text
           patch / stride     features H [N,256]    scores S [N,K]    candidates NK
M04H          8 / 8       →      [4096,256]     →      [4096,4]          16,384
M04J          8 / 4       →     [16384,256]     →     [16384,4]          65,536
M04I          4 / 4       →     [16384,256]     →     [16384,4]          65,536
M04K          4 / 4       →     [16384,256]     →     [16384,1]          16,384

S → global top Q → adjusted boxes r [256,4] ─┐
H → spatial features [N,256] ────────────────┼→ decoder → paths [256,6,2]
    learned content queries c [256,256] ─────┘
```

- **At inference**, only 23 of 16,384 selected candidates in I came from slots 1–3 across both ordinary test families. Restricting frozen I to slot 0 and refilling all 256 ranks changed strict hotspot hits from 3,415 to 3,414 on quadratic motion and left 3,393 on sine. These are paired CPU results at score ≥ 0.5. Small numerical differences from the original CUDA counts occur near ties. Even at stride 8, [removing slots from frozen B and C](../../outputs/04_overlap/m04-overlap-512-v1/first_slot/summary.json) changed early and late pair totals by at most one each.
- **During continuation**, K trained with one slot. Compared with I it recovered 37 fewer hotspot targets in each family, a net loss of 74 out of 8,169. I also had higher validation F1 in each of the last ten epochs. The extra slots may influence learning even when they rarely survive ranking. The two runs share a parent trained with four slots and the same training seed. We have yet to test a single slot throughout training.
- **In cost**, K removes 75% of the scores but only [0.22% of counted forward arithmetic](04_single-slot.md#what-changes). Both encoders process 16,384 tokens. The recorded continuations took 11.18 hours in K and 11.25 hours in I through epoch 100. K gives us a simpler architecture for changing the backbone. I remains the score to beat.

The score cutoff matters. Pool the two motion families in the original [I evaluation](../../outputs/04_grid/batch.EhdZXd/M04I/evaluation.json) and [K evaluation](../../outputs/04_grid/batch.l1xAzR/M04K/evaluation.json). Rematch the whole spectrum for each rule and count strict hotspot hits. The gap shrinks as we admit more predictions. The top-200 rule uses the known scene count and serves only as a diagnostic.

| Decoder outputs admitted | I | K | I − K |
|---|---:|---:|---:|
| Score ≥ 0.5 | 6,807 | 6,733 | 74 |
| Highest 200 scores | 6,915 | 6,872 | 43 |
| All 256 | 7,009 | 6,975 | 34 |

### What if two targets occupy one cell?

On ordinary test spectra, find cells containing exactly two true trajectory-box centers. Count all neighbors before requiring both targets to start inside hotspots. Match the entire spectrum first. A pair succeeds only if two distinct queries recover both complete paths. The two rows below use disjoint groups of targets, pooled across motion families. These are exploratory subgroups of the same ordinary benchmark.

| Geometry | Pairs | H | J | I | K | I and K with all Q |
|---|---:|---:|---:|---:|---:|---:|
| Share an 8 × 8 cell, separate at 4 × 4 | 728 | 257 | 415 | **470** | **436** | 506 / 490 |
| Share a 4 × 4 cell | 336 | 65 | 109 | **106** | **102** | 168 / 165 |

At score ≥ 0.5, the first row shows a larger gap than average F1 suggests. K recovers both paths in 59.9% of cases and I in 64.6%. The K − I differences are −5.12 points [−8.70, −1.72] on quadratic and −4.20 [−7.04, −1.59] on sine. Dropping the cutoff narrows the gap. In the second row, K and I differ by just four pairs and the intervals include zero for both families.

**M04I used two distinct source tokens in all 576 successes** at score ≥ 0.5 across the two rows. In 575 of them both winners came from slot 0. One candidate per token still lets the model place two predictions inside the same cell.

In **65 of K's 102 successes** on pairs sharing a 4 × 4 cell, both encoder proposal centers and both decoded trajectory-box centers fell inside that very cell. The proposal center is measured before the learned adjustment that produces the localization query. See `center_pairs` in the [grid measurements](../../outputs/04_grid/batch.EhdZXd/grid_probe/summary.json).

![Three M04K examples tracing the source tokens, proposal centers and decoded trajectories](../../outputs/04_grid/batch.l1xAzR/recap/one_cell.png)

In [the second example](../../outputs/04_grid/batch.l1xAzR/recap/one_cell.pdf), both predictions come from neighboring tokens outside the target cell. In the last, both strict paths exist among the 256 outputs but the orange one scores 0.30. The counts at 0.5 use a fresh global assignment. These selected examples explain how recovery works. Only 102/336 pairs sharing a cell actually passed the full test at 0.5.

## Where does the decoder use spatial detail?

The [earlier C/I swaps](04_fine-grid-results.md) changed training exposure and patch size as well as stride. H and J give a closer comparison. Both used the same 8 × 8 footprint, four slots, parent weights and training spectra. H uses stride 8 and J uses stride 4.

The [CPU experiment](../../demonstrations/04_decoder_inputs.py) crosses three choices for each spectrum. The decoder brings its own learned content queries, keypoint embeddings and output heads. The localization queries are the 256 adjusted boxes in rank order. The feature map travels with its own sampling geometry. Weights stay frozen. Feeding a model its own inputs reproduced scores and paths exactly on all 64 spectra, even when zeroing the unused auxiliary keypoints.

Each cell gives **strict hotspot recall before the score cutoff**, quadratic / sine. Match all 256 outputs to the entire spectrum, then count hits on the 4,091 / 4,078 hotspot targets. Bold cells are unmodified. The [full results](../../outputs/04_grid/batch.l1xAzR/recap/decoder_inputs.json) include per-spectrum counts and paired intervals. The original CUDA and replayed CPU totals differ by at most two hits per model and family.

| Decoder | Localization queries | H feature map | J feature map |
|---|---|---:|---:|
| H | H | **75.82% / 75.99%** | 76.14% / 76.29% |
| H | J | 78.93% / 78.32% | 80.76% / 80.16% |
| J | H | 72.89% / 71.85% | 79.69% / 78.64% |
| J | J | 73.72% / 73.27% | **84.16% / 83.10%** |

- **Fine-grid localization queries transfer.** With H's decoder and H's map, replacing H's boxes with J's gains 3.10 [2.28, 3.92] points on quadratic motion and 2.33 [1.00, 3.59] on sine. With J's decoder and map, those gains are 4.47 and 4.46. Swapping the ranked boxes also changes which peak each content query receives.
- **The map helps more when the other inputs fit it.** With H's decoder and boxes, J's map adds just 0.32 [−0.88, 1.57] and 0.29 [−1.03, 1.54] points. Keep H's decoder but give it J's boxes and the map adds 1.83 [0.76, 2.88] and 1.84 [0.63, 3.01]. With J's decoder and J's boxes the map adds 10.44 and 9.83 points.
- **Why the last effect is so large.** Even on identical boxes and features, changing the decoder from H to J hurts on H's map and helps on J's. Each decoder has learned to use the features it trained with. Transplanting a map changes its learned representation as well as its spacing. The large penalty measures sensitivity to that switch. It cannot tell us how a decoder trained to use a coarse map would perform.

For design purposes I would keep a dense grid for both selecting localization candidates and sampling features in the decoder. Evidence for the first is stronger. The second remains worth testing with a trained coarse alternative.

## What did harder training change?

The [shared-start benchmark](04_overlapped-pairs.md) repeats each of 256 hotspot backgrounds with 198 surrounding peaks. The two designated peaks start together and separate either early or late, with the same endpoints. The control replaces both with a stationary peak of their summed amplitude. Half the backgrounds use quadratic motion and half use sine motion. These scenarios helped motivate the enriched training. This is a follow-up on known scenarios.

| Run | Ordinary F1, quadratic | Ordinary F1, sine | Both early | Both late | Both late, all Q | Two starts on a single |
|---|---:|---:|---:|---:|---:|---:|
| C | 70.26% | 70.77% | 83 | 15 | 15 | 68 |
| G | 75.52% | 75.27% | 103 | 24 | 25 | 99 |
| H | 74.98% | 74.86% | 105 | 31 | 34 | 49 |
| J | 83.56% | 82.48% | 157 | 53 | 58 | 52 |
| I | **85.09%** | **84.86%** | **176** | 60 | 64 | **31** |
| K | 84.54% | 84.13% | 175 | **62** | **65** | **31** |

F1 uses the ordinary 200-peak hotspot tests. The last four columns give counts out of 256 from the [separate CPU replay](../../outputs/04_grid/batch.l1xAzR/recap/overlap/summary.json). Both paths must pass the strict gate at all six times after global matching. All columns use score ≥ 0.5 except “all Q”, which admits all 256 decoder outputs. On the single control, fewer two-start warnings are better. No model recovered both absent late paths from the single at 0.5.

**At stride 8 the clearest effect is on bright singles.** Compared with C, ordinary continuation G improved F1 and recovered 20 more early pairs and 9 more late pairs, but raised two-start warnings from 68 to 99. With the same training budget, H reduced warnings to 49. That is a change of −19.53 points [−25.00, −14.06] relative to G. We count two predictions at the single start as a warning because a nearby peak can also explain a second prediction.

H recovered 31 late pairs versus G's 24. They shared 22 successes, with nine unique to H and two unique to G. This small number of disagreements warrants caution. The early counts differed by two. The enriched mix changes early splits, late splits and singles together. We cannot tell which ingredient helped or how much the mix matters at stride 4.

**Changing stride had the larger effect on true pairs.** At the same 8 × 8 footprint, J recovered 52 more early and 22 more late pairs than H. That is +20.31 points [14.06, 26.56] early and +8.59 [3.91, 13.28] late. The two-start warnings changed by just three.

**K and I are close on shared starts.** They recovered 54 of the same late pairs, with eight unique to K and six unique to I. K − I is +0.78 points [−1.95, 3.52] late and −0.39 [−3.91, 2.73] early. Both recorded 31 single warnings, 20 in common. All 60 late successes by I used slot 0 from two distinct tokens. K used adjacent tokens in 61 of 62 successes.

## What goes wrong late?

K can match both starts on 189 of 256 late pairs. Requiring accuracy through half of the acquisition gives 185 pairs, through three quarters gives 148 and through the end gives **62**. Each step rematches the entire spectrum using a single assignment over the indicated times. The numbers describe counts at each step. An individual query can change between assignments.

Two checks help explain the drop.

1. **Look at the same queries through time.** On 160 backgrounds K matches both starts in both the early and late versions. Follow each version's start matches to the end and project their separation onto the true split axis. The median predicted gap reaches **97% of the true final gap early and 67% late**. It is larger in the early version on 154 of those 160 backgrounds. K underestimates how far the peaks eventually separate when the motion starts slowly.
2. **Remove the score cutoff.** With all Q, K matches both starts in 238 cases and both complete late paths in just 65. Even ignoring competition from all 198 background targets, only 65 spectra contain two distinct predictions that could cover both paths. Lowering the threshold alone has little room to help on this test.

## What to compare next

Use the [K configuration](../../milestone04/configs/single_slot_512.yaml) and [final K checkpoint](../../outputs/04_grid/batch.l1xAzR/M04K/last.pt) as the practical baseline. Retain the [I checkpoint](../../outputs/04_grid/batch.EhdZXd/M04I/last.pt) as the accuracy reference. Report both complete late paths, possible splitting of bright singles and ordinary F1 together. At a cutoff calibrated for 0.5 strict false positives per spectrum, [K](../../outputs/04_grid/batch.l1xAzR/M04K/evaluation.json) produced 1.06 on quadratic test spectra and recovered only 7.8% of hotspot paths. Its high F1 at score 0.5 describes a different operating point.

For a [CNN comparison](04_matched-budgets.md), keep the stride-4 feature map, one slot and 256 rank-paired queries. Compare fresh encoders with the same detector initialization and training budget. K and I inherit a trained transformer. A direct test of the two uses of spatial detail would cross a fine or pooled proposal map with a fine or pooled decoder map and train all four combinations.

## Reproduce the comparison

Use the saved final checkpoints, [ordinary grid checks](04_fine-grid-results.md#reproduce-the-grid-checks) and [frozen pair inputs](04_overlapped-pairs.md). Run from the repository root. The pair replay reuses predictions after checking the input and checkpoint digests. The decoder swap reruns inference.

```bash
export CUDA_VISIBLE_DEVICES=""
root=outputs/04_grid
coarse=$root/batch.NzrHJI
fine=$root/batch.EhdZXd
single=$root/batch.l1xAzR
out=$single/recap

uv run --project environments/gpu --locked --no-sync python -m milestone04.compare \
    "$coarse" "$fine" "$single" --output "$out"
uv run --project environments/gpu --locked --no-sync python -m milestone04.grid_results \
    "$root"/batch.PfrNyv/M04C "$fine"/M04{I,J} \
    --extra "$root"/batch.PfrNyv/M04B "$coarse"/M04{G,H} "$single"/M04K \
    --output "$fine"/grid_probe
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_one_cell \
    "$single"/M04K "$fine"/grid_probe "$out"
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_decoder_inputs \
    "$coarse"/M04H "$fine"/M04J --threads 2 --output "$out"/decoder_inputs.json
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_predict \
    "$root"/batch.PfrNyv/M04C "$fine"/M04{I,J} "$single"/M04K --cases early late summed
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_predict \
    "$coarse"/M04{G,H} --threads 4 --cases early late summed
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_report \
    --models M04C M04G M04H M04J M04I M04K --cases early late summed --output "$out"/overlap
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_results \
    "$fine"/grid_probe "$out"
```
