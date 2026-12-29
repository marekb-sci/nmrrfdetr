# Milestone 03 — motion and the next detector batch

**Completed batch.** See the [results and scoring comparisons](03_results.md) for all three runs.

**Follow-ups.** Run [M03D for randomized content assignment](03_query-assignment.md) separately. The [M03E and M03F batch](03_shared-localization.md) tests shared localization with four learned scores. The [results and allocation controls](03_shared-results.md) compare them with B. The A–C batch below stays unchanged.

**Agreed plan, 18 December 2026.** Keep the current loss and train on scenes with hotspots. Measure whether the model follows each path after finding the peak. Keep fully uniform spectra in validation and testing. This is a continuation experiment with a model that has already seen uniform spectra.

## Run the batch

From the repository root, with the [GPU environment](../rfdetr-gpu-environment.md) already synced and W&B logged in, run

```bash
bash milestone03/train_batch.sh
```

The [launcher](../../milestone03/train_batch.sh) runs A, B and C in order, then makes the comparison plot. Each invocation gets a fresh directory under `outputs/03_hotspots/`. It prints the directory before starting. The [shared YAML](../../milestone03/configs/hotspots_512.yaml) pins the input checkpoint and evaluation manifest by SHA-256. Keep the existing Milestone 02 checkpoint in place. The first run verifies the frozen benchmark and can regenerate missing scene files from the manifest.

W&B defaults to online for training. If online initialization times out or the connection fails, that variant starts an offline W&B run with the same project, group and name. Each later variant tries online again. For a known outage, use `WANDB_MODE=offline bash milestone03/train_batch.sh` to skip the connection attempts. See [how to sync the saved runs](03_wandb.md#recover-after-a-connection-failure). Use `WANDB_MODE=disabled` for JSON and plots alone. To check the entire sequence on CPU, run

```bash
bash milestone03/train_batch.sh --smoke
```

This uses two full-resolution training spectra and one accumulated update per variant. It takes the first frozen example at each count and layout in each split. With a single calibration spectrum, even one false positive exceeds the budget. The smoke scores only check execution. W&B stays off unless explicitly set to `offline`, in which case smoke runs use the preview group.

To run one variant independently, use the same environment and select its ID, for example

```bash
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone03.train milestone03/configs/hotspots_512.yaml --variant M03B
```

### What the launcher checks

- **Memory.** The first full run tries 16, 8, 4, 2 and 1 spectra per forward pass, stopping at the largest size that fits all three models. Each trial uses 200-peak hotspot fixtures and requires two successful AdamW steps. The cap leaves 256 MiB below the 10.5 GiB target and at least 1 GiB of the initially free memory. The probe models are discarded. The chosen size goes in `outputs/03_hotspots/batch.*/batch_probe.json`. All variants use 16 spectra per attempted update. The [training code](../../milestone03/training.py) weights microbatch losses by their share of target peaks because the RF-DETR losses are normalized per target.
- **Starting weights.** The [model code](../../milestone03/model.py) keeps the native detector for M03A and M03C. M03B copies the encoder projection and classifier three times. Slot one keeps the original prediction. The other three start at offsets (−4, −3), (+4, −3) and (0, +6) native pixels, with a −5 classifier bias adjustment and small random perturbations to break ties. Equal scores would spend 256 queries on just 64 tokens. The offsets are added to learned box centers, so each projection can learn corrections. All four use the same box and keypoint heads. Cross-attention still uses the original 32 × 32 feature map.
- **Supervision.** The global top 256 keep their slot-specific logits for the native encoder loss. In M03B's `history.json`, `training.first_update_slot_gradient_norms` records clipped gradient norms after the first successful update of each epoch. `validation.slots` counts selections, matches and duplicates across whole hotspot spectra. The five histogram bins count selected source tokens recovering 0 through 4 distinct targets under the loose gate. A duplicate is an unmatched candidate that could pass the gate on an already matched target. The same-token count requires that target's winning query to come from the same token.

### Read the outputs

Each variant has a directory such as `outputs/03_hotspots/batch.*/M03B/`. The [trainer](../../milestone03/train.py) writes the following files there.

| File in the variant directory | Contents |
|---|---|
| `run.json`, `logging.json` | Resolved config, requested and actual W&B mode, run identity, software versions and data IDs |
| `history.json` | Epoch zero and each training epoch, including validation, elapsed time, memory, skipped updates and the W&B curves |
| `best.pt` | Highest strict validation recall inside hotspots, breaking ties by loose recall and then lower validation loss. Epoch zero is eligible. |
| `last.pt` | Latest completed epoch. This is the model used for the final equal-exposure comparison. |
| `evaluation.json` | Hotspot-only calibration at 200 peaks, pooled calibration across counts and layouts, fixed-score motion and detailed breakdowns |
| `recall.png`, `examples.png` | Test recovery by density and overlays on the two layouts |
| `test_motion.npz`, `shifted_motion.npz` | Displacement errors in target order with missing starts marked NaN |

Use `milestone03.model.load_detector(path)` to load either checkpoint on CPU. The [comparison](../../milestone03/compare.py) writes `comparison.json` and `comparison.png` in the parent batch directory. It reports moving starts found by each model and measures displacement, bend and stationary travel on the same starts found by all three. The two held-out splits have separate match sets. The JSON also includes `paired_with_baseline` for direct A–B and A–C comparisons, so misses by the third model do not affect either comparison.

## What should we train first?

Start each run independently from the [512 px A-single checkpoint, epoch 195](../../outputs/02_crowding/realistic_density_512/training.oPEp19/A_single/best.pt). Score that checkpoint as the zero-update reference. Keep Head A, six keypoints, one standard spectrum, 16 px patches, surrogate boxes and the two-layer decoder.

Use W&B project `nmr-peak-trajectories-m03` and group `m03-hotspots-512-v1`. See [the metric names and offline preview](03_wandb.md). The three variants share metric keys and an epoch axis.

| W&B run in order | Proposals per token | Decoder queries | Comparison |
|---|---:|---:|---|
| `M03A-baseline-1slot-q256` | 1 | 256 | How far can we get with more training on crowded scenes? |
| `M03B-parallel-4slots-q256` | 4 | 256 | Can local multiplicity help at fixed decoder capacity? |
| `M03C-more-queries-1slot-q384` | 1 | 384 | Does a larger global budget give the same benefit? |

M03A and M03B are the minimum useful batch. M03C is a capacity control with higher decoding cost. For M03B, give each token four independently scored candidates with distinct initial offsets. Rank all 4,096 candidates globally and send 256 to the decoder. Check early that additional slots are selected, receive supervision and match different true peaks. Count duplicates and the number of distinct targets recovered from each source token. For M03C, extend the learned queries with the same repeat rule used in Milestone 02.

### Common settings

- **Data.** Keep 100, 150 and 200 peaks with probabilities 25%, 25% and 50%. Keep two hotspots, their radii, background peaks, motion, amplitudes, noise and the 20% chance of stationarity. Force the hotspot layout for every training scene. The [current trainer](../../milestone02/train_realistic_density.py) samples layouts and starts its training indices at zero. The continuation needs an explicit layout and a fresh index range.
- **Paired comparison.** Use scene seed 86129 with training indices 102400 through 153599 inclusive. This continues after the full 200-epoch stream. Use the same draws in all three runs. Leave [the existing evaluation manifest](../../milestone02/benchmarks/density-512-eval-v1.json) unchanged and assign new IDs to the training stream and extended metrics.
- **Optimization.** Keep the [baseline settings](../../milestone02/configs/a_realistic_density_512.yaml), including keypoint weight 2.0, fresh AdamW at 0.00005 and FP16. Aim for effective batch 16 and 100 epochs of 512 scenes, or 3,200 attempted updates per run. Probe memory on 200-peak scenes before starting on the 12 GB card. If needed, use the same smaller microbatch and gradient accumulation across variants. Log skipped updates, memory and elapsed time.
- **Budget.** A-single previously took 3.31 training hours for 200 epochs. At that rate the first 100 epochs take about 1 h 40 min. Five hours is a baseline-speed estimate for three sequential runs. Extra queries, new proposal code, setup and final evaluation can add time. Compare the epoch 100 checkpoints at equal exposure and keep intermediate validation curves. If a variant is still improving rapidly, compare equal extensions.

The control answers whether the new design beats continued training on the same scenes. To measure the effect of removing uniform scenes itself, we would need a further one-slot run with the old 50/50 mix over the same indices. I would reserve it for a regression on sparse scenes or a study of the training mix.

## How much motion does the current model recover?

The earlier [flattening experiment](03_grid-and-motion.md#how-much-motion-does-our-metric-require) showed that a constant position can pass the loose gate. Here we measure the actual displacement vector at each time. For each prediction and true path, subtract its own starting point. This removes a constant position error. Compare the two resulting vectors, including the final one even if the whole path fails the gate.

I ran the frozen A-single model on CPU using 32 pairs of 200-peak spectra per split. At score ≥ 0.5, match starts one-to-one within (1.5, 3) native pixels, then keep the same moving targets matched on both sides. All distances below use reference pixels, so native y is divided by two.

| Test comparison | Moving starts found | Median predicted travel | Endpoint displacement RMSE | Midpoint bend RMSE |
|---|---:|---:|---:|---:|
| Uniform positions | 2,896 / 3,058 | 2.57 | 1.51 | 0.69 |
| Same peaks placed in hotspots | 1,969 / 3,058 | 1.44 | 2.30 | 0.89 |
| Alone in a proposal cell | 964 / 1,053 | 2.17 | 1.70 | 0.80 |
| Same peaks sharing a cell | 637 / 1,053 | 1.19 | 2.37 | 0.91 |

The start counts include misses. The three motion columns use the following common subsets.

- **Layout.** The generator relocates 120 peaks per spectrum while retaining their motion, amplitude and noise draw. The 1,887 moving peaks matched in both layouts had median true travel 2.98. Across the six times the model reduced squared displacement error relative to predicting zero motion by 82.5% in uniform scenes and 49.6% in hotspots.
- **Grid.** Move the entire hotspot image, including noise, by eight pixels on both axes. Consider only peaks inside hotspots whose box center switches between occupying a cell alone and sharing it. The 587 moving peaks matched both ways had median true travel 2.88. Sharing raised endpoint RMSE by 0.66 reference pixels, with a paired 95% bootstrap interval of 0.54–0.78. On the sine-bend split the increase was 0.64 (0.54–0.74). With only unambiguous start matches on both sides, the test RMSEs were 1.67 and 2.30 over 524 peaks.
- **Stationary control.** For 500 stationary peaks matched in both layouts, the 90th percentile of invented endpoint travel rose from 0.27 to 1.23 reference pixels after relocation into hotspots. The sine-bend split gave 0.28 and 1.22. A model that lengthens every predicted trajectory could make this worse.

Midpoint bend is the position at half time minus the midpoint of the two endpoints. These metrics describe identifiable starts under this matching rule. They miss peaks the detector never found. The grid shift also changes patch features and absolute position. It cannot isolate the proposal head. Intervals resample 32 scene pairs 10,000 times and hold the model fixed.

**Why keep the loss?** The model learns motion and often shortens it under crowding. Changing `keypoint_loss_weight` in [Head A](../../milestone02/model.py) affects the coordinate loss for all six points and the matching cost. It does not isolate shape. First check whether better proposals improve motion at the existing weight.

## Can we retire uniform training scenes?

In the [baseline report](../../outputs/02_crowding/realistic_density_512/training.oPEp19/A_single/evaluation.json), 200-peak uniform test recall is 97.7% at the loose gate with all queries. At the same score cutoff of 0.5, loose and strict recall are 93.7% and 71.0%. Among the 529 uniform targets coming within one linewidth of another peak, strict recall falls to 41.0%.

The [hotspot generator](../../milestone02/realistic_density.py) places 60% of peaks in two ellipses and scatters the other 40% across the frame. On average 72 of 200 test peaks lie outside both ellipses. Hotspot-only training still includes many isolated examples and doubles the expected number of hotspot scenes at fixed exposure. Keep uniform tests to catch regressions and check generalization to scenes without the two ellipses.

## How to choose a winner

1. **Detection and shape.** Record one-to-one proposal coverage, strict start recall and whole-path recall at both tolerances inside hotspots. Break out strict recovery for paths that no constant position can fit. Compare displacement RMSE by time, midpoint bend and invented travel on stationary peaks, using common start matches between models. Always show the number of starts recovered alongside conditional errors. Check whether sharing a cell still hurts.
2. **Use at a fixed false-positive budget.** Calibrate each model and tolerance independently on 200-peak hotspot calibration scenes at 0.5 false positives per spectrum. Report actual false positives and both recall curves on test and shifted. Keep the existing pooled results for continuity. If available paths improve while scored recovery stalls, compare a separate quality score on frozen predictions.
3. **Scientific check.** Confirm the best variant against M03A on fresh seeds with the designated pair sweep in [the grid proposal](03_grid-and-motion.md#what-would-justify-keeping-a-change). Require two distinct trajectories in a pair. Track uniform and outside-hotspot performance and stationary motion alongside this result. A larger median predicted travel alone could also come from invented motion.

## Reproduce the measurement

From the project root using the existing Milestone 02 environment, cache and checkpoint, run

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m demonstrations.03_motion_by_layout \
    outputs/02_crowding/realistic_density_512/training.oPEp19/A_single/best.pt
```

The [demo](../../demonstrations/03_motion_by_layout.py) produces the [motion plot](../../outputs/03_motion_by_layout/travel.png) and [measurements for both splits](../../outputs/03_motion_by_layout/motion.json). The launcher passed a CPU smoke run of all three variants, including offline W&B logging and checkpoint reloads. On 19 December 2026 the [GPU probe](../../outputs/03_hotspots/batch.vx5hPO/batch_probe.json) selected two spectra per forward pass with eight accumulation steps for all variants. The [M03A history](../../outputs/03_hotspots/batch.vx5hPO/M03A/history.json) recorded 160 successful updates and zero skips in the first five epochs, with W&B online.
