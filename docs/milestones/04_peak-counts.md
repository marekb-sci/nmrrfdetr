# Milestone 04 — one peak or two?

**The two 4 × 4 models tend to fail together. J sometimes rescues the second peak. The reverse happens more often on the controlled splits.** There is a smaller warning for K on naturally close pairs. I would keep K as the simple baseline and include I whenever we optimize for missed peaks.

[![M04 curve counts, recovery by family, single controls and the effect of lowering the score](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/summary.png)](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/summary.pdf)

- [Change the score, cost of an extra detection, fraction of pairs, motion family and match rule](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/index.html). Open the report locally in a browser.
- [Inspect individual spectra and source patches](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/overlap/inspect.html). Under **Compare examples → Show**, select **J alone draws two at 0.50** or **I and K alone draw two at 0.50**. The chosen backgrounds stay fixed as you change the cutoff or tolerance.
- [Inspect the eight examples](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/examples.pdf). Pages 1–2 use 0.50, pages 3–4 use 0.35 and pages 5–6 admit all 256 decoder outputs.
- [Original six-model panels](../../outputs/04_grid/batch.l1xAzR/recap/panels.pdf) and [M04 architecture comparison](04_results.md).

## Was the impression from the panels real?

All three runs use stride 4, 16,384 encoder tokens and 256 decoder queries. I and J have four slots per token. I uses non-overlapping 4 × 4 patches and J overlaps 8 × 8 patches. K uses one slot and the same grid and footprint as I. They continue the same M04C parent on the same enriched stream. I versus J is our closest comparison of patch size, including the transfer of the patch projection. K versus I changes slot count.

At score ≥ 0.50, count **exactly one or two colored curves** per model with the original panel rule. Each row has 256 planted pairs with identical starts and 198 other peaks. A background contributes to at most one column in each row. Ties and all other patterns are omitted.

| Two true peaks | I one, J two, K one | I two, J one, K two |
|---|---:|---:|
| Early split | 11 | 29 |
| Late split | 16 | 36 |
| Ordinary motions, shared start | 20 | 19 |

On those 16 late splits where J alone draws two curves, J recovers both complete paths on **7** with loose matching. On the 36 reverse cases, I and K each recover both on **23**. [The case list](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/panel_disagreements.csv) keeps those same backgrounds when the score changes.

I and K disagree on whether both loose late paths were found on only **14** backgrounds. I and J disagree on 61, K and J on 57. K gains 39 over J and loses 18, a net **+8.20 percentage points** [2.73, 14.06]. I minus J is **+7.42** [1.56, 13.28]. The [paired intervals](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/paired.csv) resample backgrounds 10,000 times and cover evaluation variation for one training seed.

On the ordinary motions behind #171 and #215, J gets both loose paths on 18 of the 20 cases where only J draws two. Across all 256, I / J / K recover both loose paths on **147 / 140 / 139**. The I minus J difference is +2.73 points [−3.13, 8.59] and K minus J is −0.39 [−5.86, 5.08]. Among the 89 pairs with one stationary peak, the counts are **54 / 49 / 51**. There is no clear winner here.

How often does exactly one peak disappear? Each cell gives the number of scenes with **zero / one / two** matched ground-truth peaks at 0.50. Loose matching allows 3 pixels in x and 6 in y. A complete path needs the same prediction to pass at all six times.

| Test on 256 shared starts | I | J | K |
|---|---:|---:|---:|
| Early, loose starts | 1 / 49 / 206 | 1 / 53 / 202 | 4 / 44 / 208 |
| Early, loose paths | 2 / 37 / 217 | 1 / 52 / 203 | 4 / 38 / 214 |
| Late, loose starts | 1 / 64 / 191 | 3 / 81 / 172 | 3 / 62 / 191 |
| Late, loose paths | 20 / 82 / 154 | 27 / 94 / 135 | 27 / 73 / 156 |
| Ordinary motions, loose starts | 0 / 109 / 147 | 2 / 105 / 149 | 0 / 112 / 144 |
| Ordinary motions, loose paths | 0 / 109 / 147 | 4 / 112 / 140 | 1 / 116 / 139 |

Starts and paths are assigned separately over the whole spectrum. A nearby peak can claim one of the outputs at the start and lose it when the motion is considered. That is why a few more early pairs pass the path test than the start test. On late splits K loses both paths more often than I, so **I misses fewer individual peaks** (122 versus 127) even with two fewer complete pairs.

**Where did the second localization query come from?** At 0.50, across the three rows, every loose success by I and J used two distinct source tokens. Both localization candidates came from slot 0 in **515 of 518** successes for I and **478 of 478** for J. On late splits J used adjacent tokens in 129 of 135 successes. Their 8 × 8 input footprints overlap. These [source counts](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/overlap/summary.json) give little reason to attribute J's rescues to extra slots on a single token.

### What happened in the named examples?

The [example table](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/examples.csv) uses the original panel predictions. Values in the PDF read **strict starts / loose paths / strict paths**. Each count uses a fresh global assignment.

| Scene | What the score and motion checks show |
|---|---|
| #010 late, quadratic | J gets both strict paths. I has another start at 0.3649 but only one loose path even with all outputs. K has a second loose path at 0.3494, just below 0.35. |
| #171, sine, one stationary | J gets both strict paths at 0.50. K has a strict pair with a score of 0.2590 on one path. I needs loose matching even with all outputs. |
| #215, sine, unequal travel | Lowering the score to 0.35 restores both strict paths for I and K. The second strict matches score about 0.38 and 0.36. |
| #000 late, quadratic | J has two starts and **zero** complete loose paths. I and K each have one loose path at 0.50. |
| #000 and #001 early | In this benchmark #000 is quadratic and #001 is sine. Each model gets one strict path on #000 and two on #001. |
| #001 late, sine | I and K get both loose paths, J gets one even with all outputs. Only I gets both strict paths. |

## Separating timing from family

The [scene generator](../../milestone04/overlap_scenes.py) holds the two starts, endpoints, amplitudes, noise and surrounding peaks fixed between early and late. Each family has 128 backgrounds. Quadratic and sine use different backgrounds, so the family comparison is descriptive. The timing comparison is paired.

| Scene | Both strict starts I / J / K | Both loose paths I / J / K | Both strict paths I / J / K |
|---|---:|---:|---:|
| Early quadratic | 97 / 95 / 96 | 107 / 104 / 105 | 86 / 78 / 83 |
| Early sine | 97 / 87 / 102 | 110 / 99 / 109 | 90 / 79 / 92 |
| Late quadratic | 90 / 84 / 91 | 75 / 63 / 74 | 31 / 24 / 33 |
| Late sine | 97 / 85 / 98 | 79 / 72 / 82 | 29 / 29 / 29 |
| Ordinary quadratic, shared start | 73 / 69 / 66 | 76 / 71 / 71 | 36 / 36 / 33 |
| Ordinary sine, shared start | 64 / 69 / 68 | 71 / 69 / 68 | 39 / 32 / 37 |

Timing has a larger effect than the observed family differences. With K, early beats late by 3.52 points [−2.73, 9.77] for two strict starts, **22.66** [16.80, 28.52] for two loose paths, and **44.14** [37.50, 50.78] for two strict paths. See the [matched controls](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/matched_controls.csv).

K misses at least one of the late paths on 100 backgrounds with loose matching at 0.50. [Rematching all decoder outputs](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/misses.csv) recovers 33 of these. In two more, other targets compete for the needed outputs. In **65**, even ignoring every neighbor, there are no two outputs covering both loose trajectories. For strict matching the corresponding counts are 3, 0 and 191 out of 194 failures. Better ranking can help with counts. Improving late motion still requires more accurate trajectories.

The score cutoff matters much more for ordinary motions with a shared start. Admitting every output recovers **82 of 109** failed loose pairs for I, **80 of 116** for J and **77 of 117** for K. The corresponding late recoveries are **33 of 102**, **42 of 121** and **33 of 100**. These are diagnostic counts. A low-scoring second prediction can still reproduce too little of the relative motion.

### A direction worth checking

The early-to-late drop depends on the main direction of separation. Identify the larger component of the **true final gap in linewidths**. Keep the early and late versions of each background together. At 0.50, the loose counts are

| Main direction | Pairs | I early → late | J early → late | K early → late |
|---|---:|---:|---:|---:|
| Horizontal, x | 121 | 103 → 58 | 90 → 49 | 100 → 58 |
| Vertical, y | 135 | 114 → 96 | 113 → 86 | 114 → 98 |

For K, late timing costs **34.7 points** in the horizontal group and **11.9** in the vertical group. The extra drop of 22.9 points [10.9, 34.5] is similar for quadratic and sine motion (22.6 and 23.0). It persists without a neighboring start within one linewidth (24.3 points) and with all decoder outputs (19.3 points). [Direction measurements](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/directions.csv) resample backgrounds within direction.

This is exploratory. The directions use different backgrounds, pixel displacements, sampling and tolerances relative to linewidth. A useful next test would rotate only the split in linewidth coordinates on the **same** backgrounds before attributing the difference to patch geometry or acquisition.

### Are two loose paths enough?

In the early and late tests, the true paths separate enough that two identical predictions can never cover both, even loosely. With the ordinary motions behind #171 and #215, the tolerance boxes overlap at every measured time on **233 out of 256** backgrounds. The mean path, copied twice, could satisfy both loose spatial gates there. Even strict matching has this ambiguity in 122 cases.

As a diagnostic, take the separation vector between the two matched predictions at each time, subtract its initial value, and project that sequence onto the equivalent true sequence in reference pixels. Divide by the squared length of the true sequence. Matching the true change scores 1. Two translated copies of a single curve score 0. The sign matters. The “half” check asks for a projection of at least 0.5 on top of a complete match. It is an exploratory test of relative motion and allows errors perpendicular to the true separation.

For K at 0.50, 206 of 214 loose early successes and 130 of 156 loose late successes also recover half the relative motion. At 0.35 the late numbers become 139 of 175. Some of the gain in pair counts comes from weakly separated paths.

On the ordinary shared starts, adding this check gives **105 / 93 / 104** for I / J / K at 0.50. At 0.35 the nominal loose counts rise to **186 / 189 / 184**, but the motion check gives **117 / 114 / 120**. It is worth keeping both measures when trying to improve detection of a second peak.

On **#215** at 0.35 all three pass the strict position gate twice. The loose matches reproduce about **34% / 77% / 64%** of the true change in separation. I still substantially underestimates the difference in travel.

## How often does a single look like two?

The stationary control replaces the pair with one peak at the same start, with the two amplitudes added. Another control moves one bright peak along a straight line. The family label on these controls describes the background. Each spectrum now has 199 true targets. This makes the examples unusually bright and challenging for duplicate suppression.

For one true peak, report **missed / detected once / detected with at least one extra**. An extra is an output left unassigned by the global match that could also fit the designated peak. This protects detections assigned to neighbors. It also means the number of sites with extras can be smaller than the number of extra outputs.

| Single control, score ≥ 0.50 | Sites | I | J | K |
|---|---:|---:|---:|---:|
| Stationary, strict start | 256 | 2 / 229 / 25 | 3 / 209 / 44 | 3 / 226 / 27 |
| Moving, strict start | 256 | 6 / 211 / 39 | 8 / 197 / 51 | 7 / 213 / 36 |
| Stationary, loose path | 256 | 2 / 230 / 24 | 2 / 211 / 43 | 2 / 227 / 27 |
| Moving, loose path | 256 | 6 / 217 / 33 | 9 / 200 / 47 | 7 / 218 / 31 |
| Ordinary isolated, loose path | 4,044 | 41 / 3,991 / 12 | 43 / 3,991 / 10 | 43 / 3,996 / 5 |

The panel's older warning gives 31 / 52 / 31 for stationary controls. It duplicates the start in the assignment to see if two curves can be drawn. That can borrow a neighbor's detection. The table uses the **one real target**.

To see these errors, select either **One peak** option in the [spectrum inspector](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/overlap/inspect.html). In **Compare examples**, choose either single-peak filter. The default view draws the full match and the highest scoring eligible extra, if any. Switching to **Matched at the start** applies the same rule to the strict start gate.

An additional check asks for both loose late paths **and** exactly one detection on the stationary control of that same background. I passes on 138 of 256, J on 109 and K on 137. This check tolerates extra predictions on the pair. For context, the stride-8 models C, G and H recover both loose late paths on 68, 89 and 100 backgrounds even before checking the single.

### Can the detector count two peaks without recovering two speeds?

Yes. Here both peaks traverse the same segment with the same start and endpoint. One moves earlier and one later. The matched single control travels the segment at constant speed with the summed amplitude. These are different from the early and late divergent pairs above.

| Test at 0.50 on 256 backgrounds | I | J | K |
|---|---:|---:|---:|
| Two speeds, both strict starts | 141 | 133 | 131 |
| One speed, unassigned extra at the strict start | 39 | 51 | 36 |
| Two speeds, both loose paths | 98 | 90 | 89 |
| Two speeds, both strict paths | 15 | 10 | 11 |
| Single input scored against the two absent paths, both strict | 29 | 31 | 26 |
| Two speeds, strict positions and at least half of both true bends | 0 | 0 | 0 |

Two copies of the mean trajectory can pass the strict position gate. To check motion, measure the signed deviation at half time from the midpoint of each path's endpoints. Require [at least half the true bend on each path](04_overlapped-pairs.md#can-a-strict-hit-miss-the-motion). **No model has even one qualifying strict pair** among all 256 outputs on any background, even ignoring competition from other targets. The loose assignments also yield zero qualifying pairs. The models respond to differences in the input, but the count alone gives no assurance that they recovered both speeds.

## What about peaks drawn in the ordinary way?

Among 64 frozen test spectra with 200 peaks each, select mutual nearest neighbors at the start. Both must be in a hotspot. Measure Euclidean gaps after dividing each axis by its linewidth. These are naturally occurring pairs in the synthetic generator. Only the **ordinary isolated** singles above require a gap of at least 1.5 linewidths to the nearest other start. The bright controls keep all 198 neighboring peaks.

| Initial gap in linewidths | Pairs | Both loose paths, I | J | K |
|---|---:|---:|---:|---:|
| Under 0.25 | 100 | 64 | 59 | 55 |
| 0.25 to under 0.50 | 221 | 137 | 141 | 133 |
| 0.50 to under 1 | 729 | 575 | 567 | 562 |
| 1 to under 1.5 | 661 | 626 | 612 | 622 |

At 0.50, I / J / K recover both loose paths on **201 / 200 / 188 of the 321 closest pairs**. K minus I is −4.05 points [−8.06, −0.32], K minus J is −3.74 [−9.36, 1.95]. At 0.35 the counts become **249 / 260 / 248**, and K minus I shrinks to −0.31 [−3.29, 2.52]. J has a numerical advantage there, with an interval spanning zero against either alternative. These [exploratory comparisons](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/ordinary_paired.csv) bootstrap whole spectra so pairs from the same spectrum stay together. The small gap at 0.50 deserves monitoring, especially for K.

## What if an extra is cheaper than a miss?

For each model choose a cutoff on 32 separate ordinary quadratic calibration spectra. Minimize **misses + w × extras** over 14 cutoffs with the higher cutoff winning ties. Count every unmatched output anywhere in the spectrum. For both illustrative costs, w = 0.50 and w = 0.25, all three choose 0.35 for loose paths. The table uses the other 64 spectra, with 32 quadratic and 32 sine.

| Per 200-peak spectrum | Misses at 0.50 → 0.35 | Extras at 0.50 → 0.35 | Cost at w = 0.50 |
|---|---:|---:|---:|
| I | 7.05 → 3.92 | 1.80 → 5.08 | 7.95 → 6.46 |
| J | 7.41 → 4.25 | 1.77 → 4.88 | 8.29 → 6.69 |
| K | 7.72 → 4.09 | 1.67 → 4.97 | 8.55 → 6.58 |

With an extra costing half a miss, the change to 0.35 lowers K's cost on 51 of 64 held-out spectra, ties on seven and raises it on six. The mean saving is 1.98 [1.52, 2.43] per spectrum. In a separate bootstrap of the 32 calibration spectra, 0.35 is chosen in 97.7% of K's resamples but just 59.8% of I's. The exact cutoff has more uncertainty for I. [Cost changes](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/cost_changes.csv) keep those two questions separate.

**Bright singles change the decision.** For K on 256 late pairs and their 256 stationary controls, dropping to 0.35 gains 19 complete loose pairs (156 → 175), while 62 more singles have extras (27 → 89). Across those 512 sites, missed targets fall from 129 to 102 and local extras rise from 37 to 119. Between these two options, 0.35 wins when an extra costs less than **27 / 82 ≈ 0.33** misses. That break-even point is specific to this equal mixture and the local definition of an extra.

I would keep reporting 0.50 for comparability and include 0.35 as a recall-oriented check for ordinary loose paths. Use the [cutoff table](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/cutoffs.csv) or change the mixture and penalty in the interactive report before choosing a cutoff for a particular experiment. Training, W&B history and detector defaults are unchanged.

## Definitions and reproduction

[Per-site measurements](../../milestone04/peak_counts.py) use the project's [one-to-one matcher](../../milestone02/evaluation.py). A strict match is within 1.5 native pixels in x and 3 in y. Loose doubles both. A start checks the first time only. A path uses the same prediction at all six times. Each cutoff and criterion gets a fresh assignment on the entire spectrum, maximizing the number matched and then minimizing summed normalized RMS error. The panel first draws strict paths and fills up to two curves with distinct strict start matches. A valid loose match can be absent from the drawing.

The [planted totals](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/sites.csv) include four match criteria and counts of zero, one or two matched truths. On one-peak controls, subtract sites with extras from the one-hit column to count clean sites. In the [per-scene tables](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/scenes/), `matched_ranks` follows the [query notation](../query-notation.md) and starts at 1. The inspector shows the corresponding array index starting at 0.

The [ordinary totals](../../outputs/04_grid/batch.l1xAzR/recap/peak_counts/ordinary.csv) assign each unused compatible prediction to its closest valid truth once. The combined group `lt050` includes the first two bins. Never sum it with them. A local extra must pass the selected tolerance. A failed path can be both a miss and a whole-spectrum false positive while producing no local extra.

The panels use the original run caches, the planted benchmark uses CPU inference, and the ordinary test counts use saved final predictions. Small score differences are possible close to a cutoff. For the eight examples the panel and CPU replay agreed on all 360 counts across three models, three thresholds, four matching criteria and the number of curves drawn. All trained models have a single input channel.

From the repository root, with [the frozen inputs](04_overlapped-pairs.md) and [completed runs](04_results.md#reproduce-the-comparison) available, use the commands below. The replay verifies cached predictions and computes any missing blocks on CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
grid=outputs/04_grid
c=$grid/batch.PfrNyv/M04C
coarse=$grid/batch.NzrHJI
fine=$grid/batch.EhdZXd
k=$grid/batch.l1xAzR/M04K
out=$grid/batch.l1xAzR/recap/peak_counts
run=(uv run --project environments/gpu --locked --no-sync python -m)

"${run[@]}" milestone04.overlap_predict "$c" "$coarse"/M04{G,H} --threads 4 --cases early late summed
"${run[@]}" milestone04.overlap_predict "$fine"/M04{I,J} "$k" --threads 4 --cases early late random summed one_line timing
"${run[@]}" milestone04.peak_counts --output "$out"/scenes --models M04C M04G M04H --cases early late summed
"${run[@]}" milestone04.peak_counts --output "$out"/scenes
"${run[@]}" milestone04.ordinary_counts --output "$out"/scenes
"${run[@]}" milestone04.count_results "$out" --references M04C M04G M04H
"${run[@]}" milestone04.count_directions "$out"
"${run[@]}" milestone04.overlap_report --models M04I M04J M04K --cases early late random summed one_line timing --output "$out"/overlap
"${run[@]}" demonstrations.04_overlap_viewer --counts --report "$out"/overlap
"${run[@]}" demonstrations.04_count_examples "$fine"/M04{I,J} "$k" --output "$out"
"${run[@]}" demonstrations.04_peak_counts "$out"
"${run[@]}" demonstrations.04_count_summary "$out"
```
