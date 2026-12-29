# Why does M03B recover only around 43% of strict paths?

**At epoch 100, 532 of 586 validation misses have no acceptable path in any of B's 256 queries.** Confidence ranking has limited room to lift this particular metric. It still matters for selecting a few predictions we can trust.

[Batch results](03_results.md) · [Diagnostic plot](../../outputs/03_hotspots/batch.vx5hPO/analysis/strict/M03B/strict_recall.png) · [Counts, thresholds and intervals](../../outputs/03_hotspots/batch.vx5hPO/analysis/strict/M03B/strict_recall.json)

## What did we miss?

W&B's `val/hotspot_recall_strict` uses score ≥ 0.5 on eight fixed 200-peak spectra. One prediction must stay within 1.5 native pixels in x and 3 in y at **all six times**. Assign predictions to targets one-to-one across the full spectrum, then count targets inside the hotspots.

| Model | W&B mean, epochs 81–100 | W&B epoch 100 | Epoch 100 with every query, CPU |
|---|---:|---:|---:|
| A | 38.2% | 39.4% | 40.2% |
| B | 43.1% | 42.7% | 47.7% |
| C | 36.3% | 35.9% | 45.1% |

B's mean strict recall in successive 20-epoch blocks was 37.7%, 39.9%, 41.2%, 42.1% and 43.1%. It peaked at 45.2% at epoch 99. The curve is still rising slowly. All three detectors miss more than half of the paths even before filtering.

The CPU replay assigns each target to one row. For missed targets, we checked every query for a geometrically valid path, including those below the cutoff. A candidate fitting two targets can only win one.

| Outcome | Validation | Test | Sine bends |
|---|---:|---:|---:|
| Strict match at score ≥ 0.5 | 436 | 1,726 | 1,650 |
| Valid scored path assigned elsewhere | 6 | 25 | 39 |
| All valid paths below the cutoff | 48 | 203 | 218 |
| A path fits the first five points, none fits all six | 178 | 800 | 799 |
| A path fits the start, none fits the first five | 204 | 763 | 811 |
| No path fits the start | 150 | 574 | 561 |
| **Hotspot targets** | **1,022** | **4,091** | **4,078** |

With the same score cutoff, rematching from scratch through progressively later times gives **70.0%, 69.5%, 68.3%, 64.8%, 57.5%, 42.7%** on validation. Dropping the score cutoff entirely gets 47.7% for all six points. Even allowing the same prediction to count for multiple targets gives only 47.9%. Small numerical differences between CPU and the original evaluation can change a few matches.

**An endpoint miss can also reflect position error.** In 94 of the 178 endpoint-only cases, translating an otherwise unchanged five-point match by up to 0.5 reference pixels per axis would bring all six points inside tolerance. On test this holds for 397 of 800. The calculation uses the true path to find a feasible constant shift for each pair independently. It preserves motion and supplies no deployable correction. I would keep the current motion loss while checking localization.

## Does patch placement still matter?

Inside test hotspots, B's strict recall at score ≥ 0.5 was 68.3%, 40.3% and 25.4% for cells containing one, two and at least three true box centers. Close neighbors are also more common in shared cells. To test sensitivity to grid placement, we moved each spectrum and its noise together, then undid the shift on the predicted paths. No target wrapped around the image.

The 8 px shift on both axes made **1,332 test peaks switch between being alone and sharing a cell**. For those same peaks, strict recall was 66.5% when alone and 37.8% when sharing. With the cutoff removed the difference persisted at 67.7% vs 44.0%. The sine-bend split gave 63.8% vs 36.6% at score ≥ 0.5.

The half-cell pair uses the original view and (+8, +8) native pixels. The full-cell control uses (−8, −8) and (+8, +8), which preserve the same 16 px cell partition. Both cost two forward passes. Matching all 512 candidates gives 63.2% vs 50.1% strict test recall. With only the top 128 paths from each view those figures are 51.3% vs 34.1%. A single view with all 256 gives 47.4%.

For a practical comparison we paired predictions across views one-to-one, requiring strict agreement over all six times. Take confidence-weighted mean coordinates and the higher score for each pair. Keep unpaired paths. This uses no target information. Calibrate each method separately on 32 calibration spectra. A target of **60 strict false positives (FP) per spectrum** approximates B's usual score ≥ 0.5, which incurs 61.8 FP on test. This is a deliberately high error rate for diagnosis.

| Method | Test recall | Test FP | Sine-bend recall | Sine-bend FP |
|---|---:|---:|---:|---:|
| Single view | 41.8% | 59.3 | 39.7% | 60.4 |
| Merge, full cell apart | 41.9% | 56.7 | 40.0% | 59.3 |
| Merge, half a cell apart | **50.3%** | 57.9 | **48.3%** | 61.2 |

The half-cell gain over one view is 8.5 percentage points on test (95% interval 7.4–9.6) and 8.6 on sine bends (7.4–9.7). These exploratory intervals resample paired spectra 10,000 times at fixed weights and thresholds. At 20 FP the test gain drops to 1.8 points. At the milestone target of **0.5 FP**, B's single view and half-cell merge give 0.39% and 0.59% strict test recall at 0.38 and 0.53 actual FP.

The other models show the same grid effect. At the 60 FP calibration target, [A](../../outputs/03_hotspots/batch.vx5hPO/analysis/strict/M03A/strict_recall.json) improved from 38.1% to 46.6% on test (60.2 to 57.8 actual FP) and [C](../../outputs/03_hotspots/batch.vx5hPO/analysis/strict/M03C/strict_recall.json) improved from 39.6% to 46.4% (56.6 to 56.7 actual FP). The full-cell controls scored 37.7% and 39.2%. B retained the highest strict recall under this comparison.

## What to try next

I would compare continued training of B with overlapping or finer input patches at fixed decoder query count, using the two-view result as a reference. A half-cell shift also changes absolute position and edge context, so this experiment cannot isolate the cause. Track strict all-query recall, strict recall through time 0.75 and the original six-point score together. Include the subset where no constant path can pass. B recovers only 25.5% of those test targets at score ≥ 0.5 and 27.0% with all queries.

Run the [CPU demo](../../demonstrations/03_strict_recall.py) from the repository root with the frozen benchmark and local checkpoint available.

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m demonstrations.03_strict_recall outputs/03_hotspots/batch.vx5hPO
```

Add `--cached` to reuse predictions in the batch analysis directory. Use `--variant M03A` or `--variant M03C` to repeat the experiment for the other models.
