# Milestone 03 results — which paths survive scoring?

**21 December 2026.** I would carry B forward. Its four proposal slots per token give about the same loose whole-path coverage with 256 decoder queries as C gets with 384. B puts more distinct matches among the first 200 predictions. The [strict recall analysis](03_strict-recall.md) shows why improving confidence alone leaves most misses unresolved.

[Batch and training plan](03_motion-and-training.md) · [Validation and motion plot](../../outputs/03_hotspots/batch.vx5hPO/comparison.png) · [Test curves](../../outputs/03_hotspots/batch.vx5hPO/analysis/capacity/test_scoring.png) · [Sine-bend curves](../../outputs/03_hotspots/batch.vx5hPO/analysis/capacity/shifted_scoring.png)

## What the validation curves say

All three runs continued from the same Milestone 02 checkpoint on the same 51,200 hotspot scenes. Each completed 3,200 updates with zero skips. The table averages epochs 81–100 on eight fixed 200-peak hotspot spectra. Those epochs reuse the same examples.

| Model | Loose proposal coverage | Loose recall, all queries | Strict recall at score ≥ 0.5 | Loose recall at score ≥ 0.5 | Loose FP per spectrum |
|---|---:|---:|---:|---:|---:|
| A · 1 slot, 256 queries | 85.1% | 79.7% | 38.2% | 70.1% | 20.4 |
| B · 4 slots, 256 queries | 92.2% | 84.7% | 43.1% | 75.1% | 14.1 |
| C · 1 slot, 384 queries | 91.7% | 86.6% | 36.3% | 59.7% | 6.8 |

C led B on loose all-query recall in 92 of 100 epochs. B led C at score ≥ 0.5 in all 100 epochs at both tolerances. A also beat C in all 100 at the loose gate and 94 at the strict gate. A's weakness is coverage. C is more selective.

## Compare the same number of predictions

The epoch 100 test set has 4,091 targets inside hotspots across 32 spectra. Match predictions one-to-one across each full spectrum before counting hotspot hits. All six points must pass the loose (3, 6) or strict (1.5, 3) native pixel tolerances in x and y. False positives (FP) count unmatched predictions anywhere in the spectrum.

| Test result | A | B | C |
|---|---:|---:|---:|
| Loose proposal coverage | 84.3% | 93.5% | 91.9% |
| Loose recall, all queries | 79.4% | 86.3% | 86.5% |
| Paths kept per spectrum at score ≥ 0.5 | 197.5 | 170.6 | 151.8 |
| Loose recall at score ≥ 0.5 | 75.7% | 71.8% | 60.5% |
| Loose FP per spectrum at score ≥ 0.5 | 30.1 | 8.8 | 4.7 |
| Strict recall at score ≥ 0.5 | 40.9% | 42.2% | 38.2% |
| Loose recall, top 200 | 76.4% | **82.3%** | 77.0% |
| Strict recall, top 200 | 41.2% | **45.9%** | 42.8% |

The first six rows use the saved evaluations. The last two use a CPU replay. Run each complete detector, rank its final paths by confidence, then rematch the best 200. This diagnostic uses the known scene count. It leaves the trained decoder unchanged.

B and C are close at 150 predictions (60.0% vs 59.6% loose). At 200 B recovers 213 extra hotspot targets, a **5.2 percentage point** gain over C (paired 95% interval 4.2–6.2). The gain is 4.6 points on sine bends. In cells containing at least three target box centers, B recovers 73.4% vs C's 66.2% on test. Across whole spectra B averages 8.8 duplicate predictions vs C's 13.1. A duplicate can pass the gate but loses the one-to-one assignment.

The [validation-selected checkpoints](../../outputs/03_hotspots/batch.vx5hPO/analysis/capacity_best/test_scoring.png) at epochs 86, 99 and 72 give 76.4%, 82.4% and 76.3% loose recall at 200. B's advantage survives checkpoint selection.

## What changed inside B?

At score ≥ 0.5, 418 source tokens each recovered at least two distinct paths across the test spectra. Slots 2 and 3 contributed 245 and 242 loose matches. Slot 4 was selected only 15 times out of 8,192 queries and contributed zero scored matches. Its initialization and supervision deserve a check before drawing conclusions about the optimal slot count.

At the same score cutoff, B and C found 2,275 and 1,930 moving starts inside hotspots. On the 1,791 shared starts both had endpoint displacement RMSE of 2.103 reference pixels. At 200 predictions B still finds 218 more moving starts. On those 2,134 shared starts endpoint RMSE is 2.24 for both, and bend RMSE is 0.875 vs 0.884. I would keep the motion loss unchanged. Uniform strict test recall at score ≥ 0.5 was 71.0%, 71.3% and 67.3% for A, B and C.

## What can we trust at low FP?

Calibrating separate loose cutoffs to **20 FP per spectrum** gives 71.4%, 79.9% and 72.6% test recall at actual rates of 19.3, 19.6 and 19.7. That is an exploratory comparison.

At the planned **0.5 FP per spectrum**, the [saved evaluation](../../outputs/03_hotspots/batch.vx5hPO/comparison.json) gives 8.8%, 9.8% and 11.8% loose recall at 0.34, 0.44 and 0.75 actual FP. C exceeds the target. Strict recall is below 1% for all three. Calibration allows only 16 mistakes over 32 spectra. In the CPU replay, independently resampling calibration and test gives a [95% interval](../../outputs/03_hotspots/batch.vx5hPO/analysis/capacity/loose_bootstrap.json) of −8.5 to +3.2 points for B minus C. Both this and the top-200 interval use 10,000 paired spectrum draws with fixed weights. They leave training seed uncertainty open.

**Next experiments.** For strict recall, prioritize the [half-cell comparison and endpoint checks](03_strict-recall.md). For low FP, freeze B and learn to score whether each prediction wins a distinct whole-path match on fresh training scenes. Compare that score with the current confidence on identical paths, using a larger independent calibration split. Check B against A on the [designated pair sweep](03_grid-and-motion.md#what-would-justify-keeping-a-change) to see whether it resolves two close peaks.

## Reproduce the CPU comparison

Run the [demo](../../demonstrations/03_capacity_and_scoring.py) from the repository root with the local checkpoints and benchmark cache available.

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m demonstrations.03_capacity_and_scoring outputs/03_hotspots/batch.vx5hPO
```

Add `--best` for the validation-selected checkpoints or `--cached` to reuse CPU predictions. The [full results](../../outputs/03_hotspots/batch.vx5hPO/analysis/capacity/scoring.json) include per-spectrum counts and intervals holding calibration fixed. CPU and training-device scores can differ slightly near thresholds. The separate bootstrap files include calibration uncertainty.
