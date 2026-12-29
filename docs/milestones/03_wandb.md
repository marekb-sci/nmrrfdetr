# Milestone 03 — reading the W&B plots

The [three detector runs](03_motion-and-training.md#what-should-we-train-first) share project `nmr-peak-trajectories-m03`, group `m03-hotspots-512-v1` and metric version `m03-hotspot-motion-v1`. Their names start with `M03A`, `M03B` or `M03C` and include the proposal slots per token and total decoder queries. All three use identical chart keys. Milestone 02 stays in its original project.

Launch from the repository root with `bash milestone03/train_batch.sh`. See [the batch instructions](03_motion-and-training.md#run-the-batch) for offline logging and the CPU check. The W&B config field `batch_id` identifies the three runs from one launch if you repeat the experiment.

Start with **`val/hotspot_recall_strict`** and **`motion/endpoint_rmse_px`**. Check **`motion/moving_start_recall`** too. A model that misses the harder starts can have a lower endpoint error on its remaining matches.

The follow-ups keep the same project, group and epoch axis. Use the run ID tag to select a comparison.

| Follow-up | Compare with | Question |
|---|---|---|
| [`M03D-random-content-1slot-q256`](03_query-assignment.md) | M03A | Can the model adapt to randomized content assignment? |
| [`M03E-shared-location-4scores-q256`](03_shared-localization.md) | M03B | Can candidates from one token share their box and keypoint positions? |
| [`M03F-shared-projection-4scores-q256`](03_shared-localization.md) | M03E | Can all four score heads also share the same projection? |

Use `bash milestone03/train_random_content.sh` for D or `bash milestone03/train_shared_batch.sh` for E followed by F. Each launcher creates a fresh batch. The [comparison plot](03_shared-localization.md#compare-training-progress) includes slot diagnostics from local reports to keep W&B compact.

## Recover after a connection failure

The trainer tries online logging first. If W&B reports a connection failure or initialization timeout, it retries once in offline mode before epoch zero. The SDK initialization timeout is 20 seconds. Login and shutdown have separate time limits. An offline training run keeps the same project, group, name and metrics for later sync. Each variant makes its own connection attempt.

To skip network attempts during an outage, use `WANDB_MODE=offline bash milestone03/train_batch.sh`. With the environment and W&B package already cached, you can also set `UV_OFFLINE=1` to keep uv offline.

For each completed run, open `outputs/03_hotspots/batch.*/M03*/logging.json`. Check `config.wandb_requested_mode`, `config.wandb_mode` and `run_directory`. When the network is back, use the actual batch directory printed by the launcher in place of `batch.XXXXXX` below. Run this from the repository root for a batch with offline runs.

```bash
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    wandb sync outputs/03_hotspots/batch.XXXXXX/M03*/wandb/offline-run-*
```

The pattern selects only the offline runs in that batch. A failed online attempt may leave an empty `run-*` directory. If the original launcher failed during W&B startup before validation or training, start a fresh batch. The memory probe uses disposable models.

## Epoch curves

Epoch zero evaluates the starting weights. Each training epoch adds at most 16 scalar curves for A–C and 18 for D–F. Validation uses the frozen 200-peak scenes and score ≥ 0.5. Recall is a fraction from zero to one. Capacity curves use all selected queries.

| Section | Keys after the slash | Meaning |
|---|---|---|
| `val/` | `hotspot_recall_strict`, `hotspot_recall_loose` | Fraction of targets inside hotspots recovered at all six times. |
| `val/` | `loose_fp_per_spectrum` | Unmatched predictions per entire hotspot spectrum with the loose gate. |
| `val/` | `strict_fp_per_spectrum` | D–F only. Same count at the strict gate. |
| `val/` | `uniform_recall_strict`, `loss` | Whole-path recall across uniform scenes, and average validation loss over both layouts. |
| `motion/` | `moving_start_recall` | Fraction of moving targets inside hotspots matched at the first time with the strict gate. |
| `motion/` | `endpoint_rmse_px`, `bend_rmse_px` | Vector errors in displacement and midpoint bend on those moving start matches, including failed endpoints. |
| `motion/` | `stationary_travel_p90_px` | 90th percentile of predicted end-to-end distance on matched stationary starts inside hotspots. |
| `motion/` | `large_motion_recall_strict` | Strict whole-path recall inside hotspots where a constant trajectory cannot pass. This includes missed starts in the denominator. |
| `capacity/` | `proposal_coverage_loose`, `all_query_recall_loose` | One-to-one coverage of true box centers before decoding and of whole paths after decoding, both inside hotspots. |
| `capacity/` | `all_query_recall_strict` | D–F only. Strict whole-path recall inside hotspots before filtering. |
| `train/` | `loss`, `skipped_updates`, `spectra_per_second`, `peak_reserved_gib` | Training loss, skipped optimizer steps, throughput and peak reserved GPU memory in GiB. |

We match globally before selecting the hotspot subset. Strict and loose allow 1.5 and 3 reference pixels per axis at every time, respectively. Their native (x, y) tolerances are (1.5, 3) and (3, 6). A path requires motion at the strict gate when its native x range exceeds 3 or its native y range exceeds 6.

Motion errors use reference pixels throughout. Subtract the initial point of each track before comparing displacements. Bend is the position at half time minus the mean of the two endpoints. A missing measurement, such as endpoint error when there are no matched moving starts, is omitted. Each run's live error curves use its own matches. For a final comparison across models, also check the same targets matched by both models.

## Final comparison

The summary adds eight fields. Both `test_calibrated/` and `shifted_calibrated/` contain the same four keys.

| Tolerance | Recall inside hotspots | Achieved false positives across the whole spectrum |
|---|---|---|
| Strict | `hotspot_recall_strict` | `strict_fp_per_spectrum` |
| Loose | `hotspot_recall_loose` | `loose_fp_per_spectrum` |

Each model gets separate strict and loose thresholds calibrated to **0.5 false positives per spectrum** on the 200-peak hotspot calibration split. Reuse those two thresholds on both held-out splits. This changes the main calibration population from the pooled Milestone 02 benchmark. Keep the pooled comparison, other peak counts, per-time arrays, match counts and slot diagnostics in detailed reports. These fields do not need individual W&B plots.

## Check the layout before training

The [CPU preview](../../demonstrations/03_logging_preview.py) uses the actual A-single starting checkpoint and verifies the frozen benchmark. From the repository root with the Milestone 02 cache and environment available, run

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m demonstrations.03_logging_preview \
    outputs/02_crowding/realistic_density_512/training.oPEp19/A_single/best.pt --offline-wandb
```

Inspect [the local preview](../../outputs/03_logging_preview/preview.json). It contains epoch zero and the two held-out summaries for the starting model. The optional W&B copy uses offline mode, group `m03-preview` and a `Preview-` name. Omit both `--with wandb==0.28.2` and `--offline-wandb` for JSON alone.

The CPU preview of A-single epoch 195 gave 35.9% strict and 68.4% loose validation recall inside hotspots. At the calibrated loose cutoff the test result was 11.24% at 0.5625 false positives per spectrum, matching the earlier hotspot-specific analysis. The old and new scorers agreed on identical CPU predictions. At the fixed score cutoff, the CPU replay kept one extra unmatched prediction across eight validation spectra compared with the original GPU history, giving 20.5 versus 20.375 loose false positives per spectrum.

The [trainer](../../milestone03/train.py) uses the same [metric functions](../../milestone03/metrics.py) and [W&B settings](../../milestone03/run_logging.py) as the preview. A CPU replay through the training evaluator matched all 12 starting validation metrics and all eight final summary values from the preview on the full frozen benchmark. The [logging tests](../../tests/test_milestone03_logging.py) check naming, calibration and motion on known paths. The [training tests](../../tests/test_milestone03_training.py) cover selection, accumulation, the shared memory fallback and common-start comparisons.
