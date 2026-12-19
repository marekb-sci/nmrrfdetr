# Milestone 02 handoff after `wide_long`

Prepare the next training as a separate run. Use [the Milestone 02 trainer](../../milestone02/train.py), a new YAML in `milestone02/configs/`, and a short Bash launcher in `milestone02/`. The project owner runs GPU commands.

## Starting checkpoint and baseline

- Warm-start from [the epoch 767 best checkpoint](../../outputs/02_crowding/a_paired_followup/wide_long/best.pt) in `outputs/02_crowding/a_paired_followup/wide_long/`. The run trained for 849 epochs, including the final partial epoch. `--init-checkpoint` loads model weights and starts a fresh optimizer and epoch count.
- Keep Head A, `--paired` with the standard, early and late windows, crop and model resolution 256, and 100 queries for a compatible starting point. Use [the prior YAML](../../milestone02/configs/a_paired_wide_long.yaml) under `milestone02/configs/` as a reference. The prior GPU probe selected batch 80 under a 10.5 GiB target. Keep the existing probe if the next run uses the same long-run setup.
- With the same scene seed `20701`, start the new training stream at `train_index_offset: 5000000`. The completed run used indices 50,000 through 3,526,287. Keeping the same scene seed preserves the validation, calibration, test, shifted, and monitoring scene definitions when their other settings stay the same.
- The run's [training progress](../../outputs/02_crowding/a_paired_followup/wide_long/training_progress.png) and [pair recovery plot](../../outputs/02_crowding/a_paired_followup/wide_long/pair_recovery.png) show the starting performance. At 3 px and score ≥ 0.5, complete recovery at 3 linewidths reached 63/64 on both held-out splits. Both crossed 80% between 1 and 1.5 linewidths. At 48 dispersed peaks, whole-path recall at that same setting was 39.1% on both splits, rising to about 99% when all 100 queries were considered. The full-query replay helps diagnose ranking and comes with a high false-positive rate. [Milestone 02 results and density analysis](02_crowding-benchmark.md#long-run-results)

If the next experiment targets crowded or dense scenes, consider mixing harder local separations and density scenes into training while retaining wide pairs as a control. Choose the mix and checkpoint selection according to the experiment. The existing `select_wide_pair_recovery: true` ranks checkpoints by validation recovery at 3 linewidths, then validation loss. Review dense-scene recall and false positives alongside the wide-pair metric.

## Logging and figures

The trainer uses these defaults. Include them in the new YAML if the run should record them explicitly.

```yaml
logging:
  every_epochs: 5
  scenes_per_level: 8
  wandb_project: nmr-peak-trajectories
```

- Each run records scalars every epoch in its root `history.json`. At epoch 1 and then at multiples of `every_epochs`, it evaluates a fixed monitoring set, refreshes the plots in `monitor/`, and appends an entry to `monitor/metrics.jsonl`. The latest per-level density metrics live in `monitor/trajectory_diagnostics.json`.
- `monitor/keypoints/` shows full-spectrum contours and zoomed overlays for a tight pair, a wide pair, and a dense scene. The overlays use score ≥ 0.5 and 3 px per axis at all six time points. At the end, calibrated best-checkpoint diagnostics go in the run root and final scene overlays go in `keypoints/`.
- W&B is opt-in. Set `WANDB_MODE=online` to upload or `WANDB_MODE=offline` to store the W&B run locally. `WANDB_PROJECT` and `WANDB_ENTITY` can select the destination. W&B keeps epoch-stamped image history, while local PNGs under `monitor/` show the latest completed snapshot.
- The [GPU smoke launcher](../../milestone02/smoke_logging_gpu.sh) in `milestone02/` already completed a three-epoch run in `outputs/02_crowding/logging_gpu_smoke.MXvKXM/`. Its local records contain monitoring snapshots at epochs 1 and 3 and a W&B run summary with final evaluation and five monitoring image keys. The [smoke commands and logging reference](02_crowding-benchmark.md#wb-and-smoke-runs) cover sign-in and the CPU-only check.

## Launch template

Create `milestone02/configs/next_run.yaml` for the chosen experiment, then use a fresh output directory. This uses the existing locked RF-DETR environment and adds W&B through uv for this invocation.

```bash
WANDB_MODE=online uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone02.train milestone02/configs/next_run.yaml \
    --head A --paired \
    --init-checkpoint outputs/02_crowding/a_paired_followup/wide_long/best.pt \
    --output outputs/02_crowding/a_paired_followup/next_run
```
