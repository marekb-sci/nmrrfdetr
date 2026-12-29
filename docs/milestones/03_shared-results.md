# Milestone 03 — what does distinct localization buy?

**I would keep M03B.** E learned to separate several trajectories from one localization query, recovering much of the gain over A. B spread its 256 decoder pairs over more tokens, produced fewer same-token duplicates and usually ranked the precise paths higher. The strict recall difference depends on checkpoint selection. Sharing the scoring projection in F cost coverage without a measurable speed advantage in these runs.

The [next experiment](04_grid-and-emission.md) tests recurrence on B's grid and compares overlapping patches, smaller disjoint patches and a larger encoder at similar compute. All keep 256 decoder pairs.

[Model definitions and replay commands](03_shared-localization.md) · [Original A–C comparison](03_results.md) · [B, E and F training curves](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/comparison.png) · [Epoch-100 intervals](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/selection.png) · [Validation-selected intervals](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/best_selection.png)

## What survives training?

In the [frozen intervention](03_shared-localization.md#can-frozen-b-separate-siblings-from-shared-references), replacing B's initial references with shared ones dropped strict test recall from 42.2% to 38.8%. Training with shared references from the common Milestone 02 checkpoint recovered much of that loss.

All three models score four candidates per token and decode 256 pairs. [B](../../outputs/03_hotspots/batch.vx5hPO/M03B/evaluation.json) can supply four different localization queries. [E](../../outputs/03_hotspots/batch.dEObaA/M03E/evaluation.json) supplies one shared localization query with four scoring projections. [F](../../outputs/03_hotspots/batch.dEObaA/M03F/evaluation.json) also shares one projection across the four classifiers.

Validation averages epochs 81–100 on eight fixed spectra. The epoch-100 test set contains 32 different 200-peak spectra. Scored paths pass the 0.5 cutoff. Recall counts targets inside hotspots after one-to-one matching across each full spectrum. A same-token duplicate is an unmatched prediction that passes the loose gate on a target already matched by another prediction from the same token. Duplicate counts cover the entire test set.

| Saved evaluation | B | E | F |
|---|---:|---:|---:|
| Validation strict recall, scored | 43.1% | 40.4% | 40.6% |
| Validation strict recall, all 256 | unavailable | 46.6% | 43.3% |
| Validation loose recall, all 256 | 84.7% | 85.1% | 81.4% |
| Test proposal coverage, loose | 93.5% | 79.9% | 77.8% |
| Test loose recall, all 256 | 86.3% | 86.1% | 82.2% |
| Test strict recall, scored | 42.17% | 42.12% | 41.43% |
| Test loose recall, scored | 71.8% | 72.7% | 76.2% |
| Test loose false positives per spectrum | 8.78 | 11.47 | 20.63 |
| Test predictions kept per spectrum | 170.6 | 175.3 | 188.5 |
| Test same-token duplicates, all queries | 173 | 507 | 306 |
| Test same-token duplicates, scored | 29 | 65 | 119 |

B beat E on scored strict validation recall in 19 of the final 20 epochs. It also beat F in 19. Those are repeated measurements on the same scenes. The gap was much smaller on the last checkpoint's held-out test. E recovered almost all of B's loose coverage despite substantially worse proposal centers.

E and F had identical validation results before training. E led F on strict and loose recall with all queries in each of the last 20 epochs. At a fixed score cutoff F kept more paths, so some of this advantage disappeared. On test, F's higher scored loose recall came with over twice as many false positives as B.

The milestone's **0.5 false positives per spectrum** is a separate calibration target. At the calibrated strict thresholds, test recall was only 0.39%, 0.22% and 0.12% for B, E and F, at actual rates of 0.38, 0.84 and 0.44 false positives per spectrum. E exceeded the budget. The comparisons below diagnose path quality at high output counts. We still need a much better way to select a few trustworthy predictions.

## Compare the same number of paths

The CPU replay keeps the best 200 paths by final confidence and rematches them across the whole spectrum. The known target count is a diagnostic aid. The [epoch-100 comparison](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/selection.json) holds training exposure fixed. The [validation-selected comparison](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/best_selection.json) tests which checkpoint we would have saved using strict validation recall.

| Strict hotspot recall at 200 predictions | A | B | E | F |
|---|---:|---:|---:|---:|
| Test, epoch 100 | 41.19% | **45.91%** | 45.10% | 42.51% |
| Sine bends, epoch 100 | 40.24% | **44.75%** | 43.45% | 41.47% |
| Test, best validation | 41.85% | **46.17%** | 43.73% | 42.53% |
| Sine bends, best validation | 40.78% | **44.68%** | 42.05% | 40.98% |

**Distinct localization.** At epoch 100 E gained 3.91 percentage points over A on test (paired 95% interval 2.70 to 5.09). B led E by 0.81 points (−0.34 to 1.93) on test and 1.30 points (0.05 to 2.56) on sine bends. With validation-selected weights from epochs A 86, B 99, E 83 and F 83, B's advantage over E increased to 2.44 points (1.56 to 3.32) on test and 2.62 points (1.39 to 3.85) on sine bends.

**Scoring projections.** Sharing the projection in F cost 2.59 points relative to E at epoch 100 (1.42 to 3.84) and 1.20 points at the validation-selected epoch (0.17 to 2.33) on test. On the latter checkpoints E and F scored almost identically at the 0.5 cutoff, 42.09% and 42.07%. With all 256 outputs E reached 45.69% and F reached 43.44%. The difference already exists before the final confidence filter.

**Crowded cells.** For hotspot targets in cells containing at least three true box centers, epoch-100 strict recall at 200 was 24.97% for A, 30.25% for B, 29.75% for E and 26.69% for F. E can recover multiple nearby trajectories. At the validation-selected checkpoints B and E scored 30.45% and 28.03%.

The intervals hold the weights fixed and resample spectra in pairs. These runs used one training seed. Sharing initial localization also couples the encoder regression losses when several candidates from one token are assigned to different targets. We cannot attribute the whole B–E gap to the decoder.

## What did the extra pairs do?

Count one decoder pair per selected source token and call any further pairs from that token extra. Apply the same rule to the distinct targets each source matched across the whole spectrum. For example, a token with three winners matching two targets contributes two extra pairs and one extra match.

| CPU test, epoch 100, all queries | B | E | F |
|---|---:|---:|---:|
| Source tokens per spectrum | 191.5 | 169.1 | 169.9 |
| Extra pairs across 32 spectra | 2,065 | 2,781 | 2,756 |
| Extra distinct loose matches | 878 | 977 | 810 |
| Extra distinct strict matches | 193 | 192 | 147 |
| Extra strict matches per 100 extra pairs | 9.35 | 6.90 | 5.33 |

E spends 35% more attempts at already represented tokens than B. It gets more distinct loose matches from them, yet almost exactly the same number of strict ones. F spends almost as many extra pairs as E and gets fewer matches at both tolerances. This counts outcomes within each model. We cannot tell which targets another allocation would have recovered from those counts alone. Small differences from saved GPU counts reflect numerical differences in the CPU replay.

Among tokens that matched at least two strict targets with all 256 pairs, B kept at least two of those original matches in its top 200 for 153 of 189 tokens. E did so for 134 of 184 and F for 112 of 144. This check freezes the assignment before filtering.

## Can we close the gap by reallocating pairs?

In the [allocation control](03_shared-localization.md#what-if-b-and-e-distribute-their-pairs-over-the-same-number-of-tokens), the two trained models exchange the number of distinct tokens they use per spectrum. Each still chooses its own tokens and ranks its own candidates. An additional control gives E exactly one candidate from each of 256 tokens. All runs keep the full decoder. The table shows [CPU test results](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/B_vs_E/allocation_test.json).

| Frozen model and allocation | Mean distinct tokens | Strict recall at 200 | Loose recall at 200 | Same-token duplicates, all queries |
|---|---:|---:|---:|---:|
| B, original | 191.5 | 45.91% | 82.25% | 176 |
| B, E's count | 169.1 | 45.91% | 82.57% | 251 |
| E, original | 169.1 | 45.10% | 81.30% | 508 |
| E, B's count | 191.5 | 44.61% | 80.74% | 335 |
| E, one per token | 256.0 | 40.01% | 69.25% | 0 |

Spreading E's pairs over more tokens reduced duplicates but did not improve test recall. Removing repeats cost E 5.08 strict points (paired 95% interval 4.26 to 5.87). On [sine bends](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/B_vs_E/allocation_shifted.json) removing repeats cost 5.10 points (4.13 to 6.11). Matching B's distinct token count changed E's strict recall at 200 by −0.49 points on test and −0.12 points on sine bends. The shared model relies on repeated starts. Changing only their number cannot reproduce B's behavior. Training could adapt to a different allocation, just as it adapted to sharing geometry.

## Can we decide who gets a repeat from just the first score?

E's trained decoder is sensitive to **which tokens get the extra pairs**. In the [repeat controls](03_shared-localization.md#what-if-e-hands-out-repeats-in-order-of-the-first-score) every first winner stays at its original rank. Each spectrum keeps the same number of tokens with one, two, three or four pairs. The content queries stay in rank order throughout.

| E, frozen test replay | Strict at 200 | Loose at 200 | Loose, all 256 | Same-token duplicates, all 256 |
|---|---:|---:|---:|---:|
| Learned allocation | 45.10% | 81.30% | 86.04% | 508 |
| Keep each token's count, reorder its repeats by first score | 44.29% | 79.30% | 84.14% | 777 |
| Give repeats to the highest first scores | 42.56% | 74.38% | 74.65% | 874 |

Reordering alone cost 0.81 strict points at 200 (paired 95% interval 0.27 to 1.39). Giving repeats to the strongest tokens also moved 1,400 of 2,781 extra pairs to other tokens. That cost another 1.74 points (1.10 to 2.38), for a total of 2.54 points (1.88 to 3.22). The differences are rounded separately.

The [test plot](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/B_vs_E/allocation_test.png) also shows the effect before filtering. The loss of 11.39 loose points with all queries rules out a change in decoder confidence as the sole explanation. On [sine bends](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/B_vs_E/allocation_shifted.png), the same rule moved 1,386 of 2,734 extra pairs. It cost 2.62 strict points at 200 (1.82 to 3.45) and 10.81 loose points with all queries.

I would keep the four learned scores. The result concerns a frozen E. A model trained with a single score could learn a different ordering of source tokens.

## What about motion and runtime?

The [paired motion results](../../outputs/03_hotspots/batch.dEObaA/analysis/shared_localization/comparison.json) use the saved epoch-100 predictions at score ≥ 0.5. B, E and F recovered 2,275, 2,258 and 2,359 of the 3,245 moving starts inside test hotspots. On the 1,839 starts all three recovered, endpoint displacement RMSE was 2.146, 2.183 and 2.196 reference pixels. Midpoint bend RMSE was 0.860, 0.870 and 0.877. On the 527 shared stationary starts, the 90th percentile of predicted travel was 1.01, 0.99 and 0.99 pixels. I would keep the motion loss unchanged.

| Training, 100 epochs | B | E | F |
|---|---:|---:|---:|
| [Forward, loss and backward](03_shared-localization.md#how-much-work-does-sharing-save), GFLOPs per spectrum | 198.19 | 198.19 | 196.98 |
| Mean training seconds per epoch | 57.84 | 58.11 | 58.52 |
| Median training seconds per epoch | 57.61 | 57.98 | 58.31 |
| Peak reserved GPU memory, MiB | 1,322 | 1,266 | 1,260 |
| Successful updates | 3,200 | 3,199 | 3,200 |

E skipped one optimizer update at epoch 93, after its validation peak. All three saw 51,200 training spectra with the same effective batch of 16. F saved about 0.61% of counted operations. The timing ranges overlap, and these separate runs had different background workloads. There is no practical speedup here.
