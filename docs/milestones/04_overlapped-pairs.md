# Milestone 04 — two peaks in one hotspot

The [M04C/I/J continuation](04_fine-grid-results.md) reuses these backgrounds and shows [the same 12 pages with the finer grids](../../outputs/04_overlap/m04-overlap-512-v1/last/continuation/panels.pdf). [Every completed run now gets its own panel](04_training.md#automatic-close-peak-panels).

**What happens when the two starts coincide exactly?** On 256 fresh backgrounds, M04C recovers both peaks on 83 early splits and only 15 late splits. M04B gets 79 and 11. Timing changes the result much more than the choice between these two patch sizes. The two coarse-grid models lag behind. M04A gets 13 and 0, M04D gets 12 and 1. When the two peaks traverse exactly the same segment in opposite directions, none of the four recovers both paths.

## Open the examples

- [20 examples with all four M04 models](../../outputs/04_overlap/m04-overlap-512-v1/last/panel_abcd.png) and [the 13-page PDF](../../outputs/04_overlap/m04-overlap-512-v1/last/panels_abcd.pdf). The 52 rows in the PDF cover 50 distinct spectra. D was still training when the first 16 examples and pages 1–12 were selected. The last four rows of the poster and page 13 were chosen to show how D succeeds, including its only late split at epoch 100.
- [16 examples, M04A–C side by side](../../outputs/04_overlap/m04-overlap-512-v1/last/panel.png). Each row uses the same spectrum for all models. The left crop shows the signed input with true starts in white and arrows along the true paths.
- [Printable A–C PDF, four rows per page](../../outputs/04_overlap/m04-overlap-512-v1/last/panels.pdf). Pages 1–3 change timing, direction and start spacing. Page 4 includes a crossing and its separated control. Pages 5–8 compare distances, long motion and one-peak controls. Pages 9–10 cover model disagreements and shared grid cells. Pages 11–12 show backgrounds 0–3 in order. The other pages deliberately include a mix of successes and failures.
- [Same 16 examples including M03A and M03B](../../outputs/04_overlap/m04-overlap-512-v1/last/panel_with_m03.png).
- [The two original M01 examples, with and without noise](../../outputs/04_overlap/m04-overlap-512-v1/last/m01_examples_abcd.png). These are isolated pairs. This panel allows **all 256 queries** and labels their scores. At score ≥ 0.5 none of A–D has even one strict match to a designated peak on the four isolated inputs. With the cutoff removed, C matches both nearly coincident curves in both views and B does so in the clean view. None recovers the long late split.
- [Offline viewer](../../outputs/04_overlap/m04-overlap-512-v1/last/inspect.html). Open locally to explore all 3,588 spectra. Under **Compare examples → Show**, choose a PDF page, select any input, enable **Source patches** and step through the six times. You can also compare the same background across motions, consecutive scenes or examples selected by outcome. The models menu includes the older M03 controls.
- [Recovery rates](../../outputs/04_overlap/m04-overlap-512-v1/last/recovery.png) and [full counts, controls and paired intervals](../../outputs/04_overlap/m04-overlap-512-v1/last/summary.json). Use these for rates. The panels illustrate individual cases.
- [Ordinary validation curves](../../outputs/04_overlap/m04-overlap-512-v1/standard/comparison.png) and [standard held-out results](../../outputs/04_overlap/m04-overlap-512-v1/standard/comparison.json) combine the local and Colab runs. On the ordinary hotspot test strict peak recall is 45.9%, 64.3%, 67.5% and 45.5% for A–D. This gives credit for each recovered peak separately.

**How to read a chart.** The dashed curves are the two true paths. Each solid curve follows one decoder query at all six times. We show full matches first, then fill up to two curves with distinct queries from a separate match at the start. A dashed-only chart means there was no selected match. The [original background 10 figure](../../outputs/04_overlap/m04-overlap-512-v1/last/example_010.png) uses the start assignment directly. All its full hits are among those starts.

The vertical coordinate is a projection in reference pixels, with native y divided by two. Its origin is the midpoint of the two starts. The direction is the difference of the two true displacements, or their common direction for the speed test. Blue ends lower than orange on this projection. Slot numbers follow that color order and start at zero. The viewer can show the perpendicular component or either native axis. **The strict count checks both axes.** A projected crossing can also happen for two paths that are apart in 2D.

## Which models share a patch?

**M04C has four independent localization candidates per token**, just like M04B, M04D and M03B. The [architecture notes](04_grid-and-emission.md) and [query notation](../query-notation.md) explain the branches. For a single 512 × 512 spectrum, `N` counts tokens, `K` counts candidates per token and `Q` counts decoder pairs.

```text
             patch / stride     features H[N,256]     scores S[N,K]       selection
M03A          16 / 16        →  [1024,256]          → [1024,1]        →  Q = 256
M03B          16 / 16        →  [1024,256]          → [1024,4]        →  Q = 256
M04A GRU      16 / 16        →  [1024,256]          → [1024,4]        →  Q = 256
M04B overlap  16 /  8        →  [4096,256]          → [4096,4]        →  Q = 256
M04C small     8 /  8        →  [4096,256]          → [4096,4]        →  Q = 256
M04D large    16 / 16        →  [1024,256]          → [1024,4]        →  Q = 256
```

The table gives feature shapes after projection. D uses the coarse grid and parallel head of M03B with a 768-wide, 20-block encoder. A–C have a 384-wide, 12-block encoder. B, C and D have [similar arithmetic cost](04_compute-and-colab.md).

Ranking is global. The decoder sees 256 localization queries, each paired with a learned content query. A token can supply a candidate for a peak outside its own patch. **Adjacent** means one step horizontally, vertically or diagonally on the source grid. A displayed source patch locates the token, which can already contain information from other patches.

## Count complete pairs

Each cell counts backgrounds with **two distinct predictions** matched to the two designated peaks. We first match the entire spectrum one-to-one, maximizing the number of admissible edges and then minimizing total scaled RMS error. One assignment must satisfy the gate at all six fractions of acquisition time (0, 1/16, 1/4, 1/2, 3/4 and 1). The strict gate allows 1.5 native pixels in x and 3 in y at each time. Loose doubles both. Unless stated otherwise the score cutoff is 0.5.

| Designated pair | Backgrounds | M03A | M03B | M04A | M04B | M04C | M04D |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary motions, same start | 256 | 14 | 12 | 20 | 31 | 42 | 22 |
| Early split, same start | 256 | 10 | 15 | 13 | 79 | 83 | 12 |
| Late split, same start | 256 | 0 | 0 | 0 | 11 | 15 | 1 |
| Late split, starts 1.5 linewidths apart | 256 | 0 | 3 | 2 | 12 | 20 | 1 |
| Late split, starts 3 linewidths apart | 256 | 2 | 3 | 3 | 25 | 26 | 2 |
| Same segment, opposite directions | 256 | 0 | 0 | 0 | 0 | 0 | 0 |
| Same segment, different speeds, position gate only | 256 | 0 | 0 | 1 | 5 | 7 | 0 |
| Original M01 late split in a hotspot | 128 | 0 | 0 | 0 | 0 | 0 | 0 |

B and C both gain 26.6 percentage points when we move the split earlier. Paired 95% intervals are 21.1 to 32.0 points for B and 20.7 to 32.4 for C. **C minus B** is 1.6 points for both splits, with intervals of −3.5 to 6.3 early and −1.2 to 4.3 late. The models still disagree on individual scenes. On the late split, six backgrounds work for both, five only for B and nine only for C. The two curve families give the same broad pattern. For C, early versus late is 40 vs 6 out of 128 quadratic and 43 vs 9 out of 128 sine examples.

**More encoder capacity on the coarse grid did little for forced splits.** Relative to M03B, D loses 1.2 points early (−3.1 to +0.8) and gains 0.4 late (0 to +1.2). D gains 3.9 points (+0.8 to +7.0) on ordinary motions with a shared start. At similar compute, C leads D by 27.7 points early (22.3 to 33.2) and 5.5 late (2.7 to 8.2). All 12 of D’s successful early splits and its one successful late split also worked for C.

These exploratory intervals resample paired background outcomes 10,000 times at fixed trained weights. A single training seed leaves run-to-run uncertainty. B and C used microbatch 1. The coarse models used 2. All used effective batch 16 and 100 epochs. D trained on Colab. We replayed every checkpoint on the same local CPU. M03B is the close control for A's recurrent head. The comparison of A with B or C also changes the grid, encoder compute and microbatch.

### Does checkpoint choice change the result?

The main poster, PDF and viewer use epoch 100. We also replayed the [validation-selected weights](../../outputs/04_overlap/m04-overlap-512-v1/best/summary.json) on the same six pair types before spatial translation.

| Model | Selected epoch | Both early | Both late | Both with ordinary motion |
|---|---:|---:|---:|---:|
| M04A | 96 | 14 | 0 | 21 |
| M04B | 98 | 80 | 11 | 40 |
| M04C | 95 | 81 | 14 | 33 |
| M04D | 96 | 16 | 1 | 21 |

The [checkpoint comparison](../../outputs/04_overlap/m04-overlap-512-v1/best/panel.png) revisits four late splits. On background 10, the orange path for C has a final x error of 1.575 pixels at epoch 100 and 1.491 at epoch 95. The 1.5 pixel threshold changes the count from 1/2 to 2/2 even though the plots look very similar. Both scores exceed 0.9. On 230, B changes more visibly, with only one matched start at epoch 98. Across all 256 late splits B recovers 11 pairs at each checkpoint, but only seven are common to both. C recovers ten at both checkpoints. D succeeds only on 231 at both epochs.

Opposite traversals and the long M01 motion still give zero. On ordinary shared starts the order of B and C reverses. The C minus B interval there is −7.0 to +1.6 percentage points. The sensitivity to timing is much more consistent than a ranking between B and C.

### What would the score filter let through?

On the late-split spectra, strict **whole-spectrum F1** is 56.8%, 74.2%, 77.3% and 57.9% for A–D at the displayed score threshold. A single hard pair contributes only two of 200 targets. The same models average 79.8, 43.4, 38.6 and 71.2 strict false positives across the whole spectrum, counting trajectories that miss the strict gate as well as extra detections.

For a much lower false positive rate, calibrate each model on the same 32 independent ordinary 200-peak hotspot spectra. Targeting 0.5 strict false positives per spectrum gives score cutoffs about 0.99544, 0.99519, 0.99583 and 0.99554 for A–D. They give 0.44, 0.68, 0.54 and 0.36 false positives per late-split spectrum respectively. **None keeps a complete strict early or late pair at that operating point.** The plots explore which trajectories the decoder can produce and where they go wrong.

## What breaks on the late split?

The [timing and training follow-up](04_timing-and-training.md#what-does-timing-mean) checks how often these motions occur in training, how distinguishable they are in the single-channel input, and what the next runs change.

| Number of backgrounds with both matches | M04A | M04B | M04C | M04D |
|---|---:|---:|---:|---:|
| Selected proposal centers, loose gate | 185 | 227 | 234 | 186 |
| First point, strict | 106 | 118 | 135 | 88 |
| First four points through half time, strict | 96 | 109 | 133 | 86 |
| First five points through three quarters, strict | 20 | 49 | 64 | 16 |
| Full six points, strict | 0 | 11 | 15 | 1 |
| Full six points, strict, all 256 queries | 0 | 11 | 15 | 1 |
| Full six points, loose | 35 | 61 | 68 | 28 |

Each row rematches globally over its own time prefix. The selected queries can change between rows. For a different check, freeze the two start matches and follow them to the end. Median predicted separation along the split is just 18%, 40%, 39% and 17% of the true final distance for A–D. On the early split the medians are 35%, 87%, 87% and 39%. These medians are conditional on finding two starts for that model and condition.

The [paired separation curves](../../outputs/04_overlap/m04-overlap-512-v1/last/separation.png) restrict each model to backgrounds with two start hits **in both versions**. A finds two in both on 56 backgrounds, B on 76, C on 92 and D on 42. For C the median final separation goes from 90% early to 47% late. The early split gives a larger predicted final gap on 86 of those 92 backgrounds. B shows the same direction on 71 of 76, A on 45 of 56 and D on 38 of 42. This check uses the absolute gap along the true split, so it cannot detect an identity swap.

Even ignoring competition from all 198 background targets and retaining every decoded path gives 0, 11, 15 and 1 possible strict late pairs for A–D. Reranking those paths alone cannot improve this count. Ordinary coincident starts behave differently. All-query strict recovery there reaches 24, 72, 72 and 26. In 134 of those 256 examples the strict acceptance regions are disjoint at some time. A–D recover both in 6, 10, 14 and 5 of those 134 at score ≥ 0.5.

**Having two starts can be misleading.** Replacing the pair by a single stationary peak of the same summed amplitude still gives two start matches on 99, 70, 68 and 77 backgrounds for A–D. None passes both absent late trajectories. For the one-peak controls we duplicate the target only for the start diagnostic. Full-path evaluation uses one actual target. The absent-pair comparison separately scores the same output against the original two trajectories and all background targets. Summing amplitudes can create an unusually strong peak, so this control measures splitting at that signal strength.

## Would more separation solve it?

The arrows compare the original pair with the **same motion** after moving the paths three linewidths apart. Each column counts pairs that passed the strict gate, out of 256 except the M01 example (128). The background peaks stay put. Changing the positions also changes their surroundings and their alignment with the grid.

| Motion | M04A | M04B | M04C | M04D |
|---|---:|---:|---:|---:|
| Ordinary | 20 → 28 | 31 → 86 | 42 → 96 | 22 → 36 |
| Early split | 13 → 31 | 79 → 126 | 83 → 130 | 12 → 34 |
| Late split | 0 → 3 | 11 → 25 | 15 → 26 | 1 → 2 |
| Opposite directions | 0 → 8 | 0 → 67 | 0 → 84 | 0 → 7 |
| Different speeds, position gate only | 1 → 4 | 5 → 35 | 7 → 49 | 0 → 2 |
| Long M01 split | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |

Separating the opposing tracks helps C by 32.8 percentage points, but the gain for a late split is just 4.3 points. The end of the trajectory remains hard even after moving the two peaks apart. The best wide result here is 130/256, below the [80% threshold in the sweep plan](03_grid-and-motion.md#what-would-justify-keeping-a-change). We cannot quote a reliable resolution limit.

### Can a strict hit miss the motion?

**Yes.** For the two speeds, both paths start together and finish together. Two copies of the mean linear path fit inside the strict gate at all six times. Take each path's position at half time and subtract the midpoint of its predicted endpoints. Project this bend onto the corresponding true bend and divide by the squared length of that true bend. A correct bend scores 1, constant speed scores 0 and a bend in the reverse direction scores below 0. Require both paths to pass strict and both fractions to be at least 0.5 as an extra diagnostic.

At score ≥ 0.5, none of A–D gets even the two signs right among the nominal strict pairs. Even allowing all 256 outputs and ignoring other targets, **zero pairs** clear the half-bend test. After separating the tracks, 1, 16, 17 and 0 pairs clear it for A–D at score ≥ 0.5. As a negative control, score the single straight peak against the two absent paths. The ordinary strict test passes both on 1, 18, 14 and 4 backgrounds for A–D. This is why the timing row needs a separate interpretation.

See page 7 of the [PDF](../../outputs/04_overlap/m04-overlap-512-v1/last/panels.pdf). On background 5 C scores 2/2 but recovers −44% and +95% of the two bends. Its predictions for a single steady peak would also pass both original paths. Background 57 shows how the shapes change after separating the peaks.

## Where did the successful queries come from?

All strict early and late successes for A–D used **slot 0 on two different tokens**. For the late split these were always adjacent. Identical starts can have distinct trajectory box centers. Of 256 shared starts, both box centers landed in the same 8 × 8 grid cell on only 35. In those 35 cases B and C recovered 3 and 4 early pairs and neither recovered a late pair. The opposite traversal always has identical box centers. Ordinary shared starts sometimes use two slots of one token, on 11 of A's 20 successes, 2 of B's 31, 3 of C's 42 and 15 of D's 22. Page 2 shows one such example for all four models on background 215.

Page 13 gives two more examples with ordinary motions. On 043, A and D both use slots 2 and 0 of one token, while C gets both paths from adjacent tokens. On 178 only D gets both, this time using adjacent tokens. In each example the paths eventually move too far apart for one prediction to be within tolerance of both.

### What if only slot 0 can enter the ranking?

Disable slots 1–3 on a freshly loaded copy of the trained detector. Recompute the ranking over 4,096 candidates and keep 256 distinct tokens. Run the entire decoder again, including its original learned content queries. This can change the rank of a candidate and the other queries it interacts with. A model trained from the start with one slot could behave differently.

| Both strict paths out of 256 | B, four slots | B, slot 0 | C, four slots | C, slot 0 |
|---|---:|---:|---:|---:|
| Early split | 79 | 78 | 83 | 83 |
| Late split | 11 | 11 | 15 | 15 |
| Ordinary shared start | 31 | 26 | 42 | 39 |
| Opposite directions | 0 | 0 | 0 | 0 |

With only slot 0, B gains one late success on 135 and loses one on 230. Its two-start count falls from 118 to 91. For ordinary motions it gains one complete pair and loses six.

**C keeps all 15 late successes** with slot 0 alone, even though its two-start count falls from 135 to 118. It keeps 82 of the 83 early successes and gains a different one. On ordinary shared starts the count falls from 42 to 39. In the [slot comparison](../../outputs/04_overlap/m04-overlap-512-v1/first_slot/panel.png) C recruits an adjacent token on background 37 and keeps both matches. On 111 and 215 it loses one. Those cases illustrate why looking only at which slots won in the original run can be misleading. The [paired counts](../../outputs/04_overlap/m04-overlap-512-v1/first_slot/summary.json) include both gains and losses.

The useful distinction is between the input patch that supplies a token and the region the token can see after attention. C's distinct tokens start on disjoint 8 × 8 patches. The encoder and decoder can still combine their information.

## How the scenes were made

The [scene generator](../../milestone04/overlap_scenes.py) uses seed 4202601 with 128 fresh quadratic and 128 fresh sine-bend backgrounds. In the 200-peak hotspot generator, replace two peaks in one ellipse. Preserve the same other 198 peaks and noise within each background. Render a new acquisition through the standard single-channel simulator for each condition. The detector sees one processed spectrum. The slider follows the outputs of that one prediction.

- **Early and late.** Each peak moves in one of two opposite directions. Its largest normalized component is 1.2 linewidths. Both peaks require motion to pass strict. For the quadratic family use `2u − u²` or `u²` times the same endpoint displacement. The sine family uses `u ± sin(πu)/4`. Only the bend changes within an early/late pair.
- **Ordinary.** Move two ordinary starts together and keep their original trajectories. If both were stationary, redraw the first motion. Some pairs can fit a single approximate trajectory within the strict tolerance.
- **Reverse.** Move at constant speed along the exact same segment in opposite directions. The starts are at opposite ends and the peaks coincide halfway.
- **Different speeds.** Use the exact same start, end and geometric segment. Give one peak the early and the other the late profile. A single constant-speed control replaces them with their summed amplitude, preserving the total signal amplitude at every time.
- **Original.** Put the [M01 late-divergence pair](01_peak-trajectory-example.md) in each of the 128 quadratic backgrounds with its own amplitudes and displacements. The 60 Hz absolute direct displacement is 2.31 linewidths, beyond the training range of 1.25. We also reprocess the saved clean and noisy M01 acquisitions of both two-peak fixtures at native 512 sampling. The isolated examples are a substantial density change.
- **Wide.** Translate the two paths around their common midpoint. Keep the two motions, amplitudes and noise fixed. Distance is Euclidean after dividing each frequency coordinate by its own linewidth (29 and 26 Hz). The wide control stays at least three linewidths apart over the acquisition. This does not control distance from every background peak.

## Reproduce locally

Use the [uv environment](../rfdetr-gpu-environment.md), the saved [M01 simulations](01_peak-trajectory-example.md), the M02 calibration cache and the completed run directories. The commands below run from the repository root on CPU. No training or W&B logging is involved.

```bash
export CUDA_VISIBLE_DEVICES=""
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_scenes
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_predict \
    outputs/04_grid/batch.PfrNyv/M04{A,B,C} outputs/04_grid/colab.knerh9dz/M04D \
    outputs/03_hotspots/batch.vx5hPO/M03{A,B} --threads 7
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_report \
    --models M03A M03B M04A M04B M04C M04D
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_overlap
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_overlap_panels
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_overlap_panels --include-d
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_overlap_viewer
uv run --project environments/gpu --locked --no-sync python -m milestone04.compare \
    outputs/04_grid/batch.PfrNyv outputs/04_grid/colab.knerh9dz \
    --output outputs/04_overlap/m04-overlap-512-v1/standard
```

The [replay](../../milestone04/overlap_predict.py) loads epoch 100 on CPU. It saves the source checkpoint digest, input digest, final paths, scores, proposal centers and token and slot IDs. M03A's original head does not expose token IDs. [Matching](../../milestone04/overlap_metrics.py) and [aggregation](../../milestone04/overlap_report.py) run separately from inference, so a change to the metric can reuse those arrays. Use a fresh output directory for changed simulations or model code. The complete input cache is about 3.6 GiB.

The [list of examples](../../demonstrations/m04_pair_examples.py) gives the case IDs, scene numbers and page titles. Edit those lists and rerun the [panel script](../../demonstrations/04_overlap_panels.py) and the viewer export to change the selection. The [viewer exporter](../../demonstrations/04_overlap_viewer.py) embeds the measured paths and small intensity-normalized crops in [one HTML template](../../demonstrations/04_overlap_viewer.html).

Run the slot control after the ordinary replay. The comparison uses the original checkpoint digest and checks that the inputs are identical.

```bash
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_predict \
    outputs/04_grid/batch.PfrNyv/M04{B,C} --weights first_slot --cases late early random reverse timing
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_report \
    --weights first_slot --models M04B M04C --cases late early random reverse timing
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_overlap_panels --slot-control
```

For the checkpoint check use the same local inputs and the validation-selected weights.

```bash
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_predict \
    outputs/04_grid/batch.PfrNyv/M04{A,B,C} outputs/04_grid/colab.knerh9dz/M04D \
    --weights best --cases early late random reverse timing original
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_report \
    --weights best --models M04A M04B M04C M04D --cases early late random reverse timing original
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_overlap --weights best
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_overlap_panels --checkpoints
```
