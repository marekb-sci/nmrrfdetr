# Milestone 02 — crowding benchmark and RF-DETR baselines

## Preview the benchmark

From the repository root, run the CPU example in the project uv environment.

```bash
uv run python -m demonstrations.02_crowding
```

Open `outputs/02_crowding/preview/sweeps.png` for the local-overlap and global-density examples. `controls.png` shows a stationary peak next to a moving one, reversed traversal, the weak third peak and its absent control, extreme local crowding, and the coincidence check. A purple ring marks the first target time and an orange cross marks the last. Each panel scales its own intensity for visibility. The preview also exercises the trajectory matcher with a late identity swap, a two-target assignment conflict, and tied detection scores. The coincidence control compares two equal paths to one path with the summed amplitude through the clean FID pipeline.

## Isolated-peak motion control

```bash
OPENBLAS_NUM_THREADS=1 uv run python -m milestone02.isolated_peak
```

The CPU experiment lives in `milestone02/isolated_peak/`. It generates a stationary peak, one that completes a 4 px move during the first 40% of acquisition, and one that makes the same move during the final 30%. It fits each observation with the reference simulator. The fit receives the true first position, the linewidth and acquisition settings, and two fixed smooth ramps. It estimates both ramp displacements independently on both axes and fits a constant peak amplitude. Every fit can represent zero motion, early motion, late motion, or a combination. It starts with an early-only fit, screens a grid of late offsets, and refines the best candidates against the observed data.

The same FID is processed into four views. The standard and paired views use the baseline windows. A third view adds a sine window supported on the final 30% to the standard channel. The fourth retains complex indirect time after the reference direct transform. The fits use a 37 × 37 window around the known start for processed images and the corresponding 37 direct-frequency bins at every indirect increment for the complex view. Real spectrum channels are scaled by the L2 norms of their windows for relative noise weighting. The channels share noise, so that weighting does not turn them into independent measurements.

By default the command checks one clean case and evaluates eight paired FID noise draws for each motion. `fits.json` reports per-trial trajectories, endpoint errors, and recovery within 1.5 px on each axis at all six times. `trajectories.png` shows median traces and interquartile ranges for the noisy trials under `outputs/02_crowding/isolated_peak/`. Use `--replicates`, `--seed`, and `--output` to run a different set. This experiment measures recoverability for an isolated peak with the correct forward model and known first position. It leaves out crowding, unknown linewidth, and unknown motion timing.

All 12 clean fits recovered the trajectory. The largest error on either axis was 0.000051 px. At the benchmark noise level, the full-trajectory counts were

| Input | Stationary | Early move | Late move |
| --- | ---: | ---: | ---: |
| Standard | 2/8 | 3/8 | 0/8 |
| Paired windows | 2/8 | 3/8 | 0/8 |
| Standard + tail | 4/8 | 5/8 | 2/8 |
| Complex indirect time | 4/8 | 4/8 | 1/8 |

For the early move, the median maximum error through halfway was about 0.02 px for all four inputs. Full-trajectory recovery drops because the free late ramp can fit noise as if it were motion. As a cross-check, every failed noisy fit found a lower residual than the true trajectory with its amplitude fitted under the same objective. The tail window improved recovery for this fixture and set of noise draws, while the late endpoint remained difficult across all views.

## Run the baselines

Run the batch from the project root on the GPU host. The launcher uses the project-local CUDA environment and runs A and B on the standard channel, then repeats both with the three paired channels. The experiments use separate output directories and reuse the same scene/noise seeds in paired runs.

```bash
uv sync --project environments/gpu --locked
bash milestone02/train_baselines.sh
```

The GPU project uses its own `environments/gpu/.venv` on Linux x86-64 with Python 3.12. It pins PyTorch 2.8.0 and torchvision 0.23.0 with CUDA 12.6, Triton 3.4.0, and the upstream RF-DETR revision used by the earlier geometry experiments. Use the root uv environment for CPU previews. Set `RFDETR_PYTHON` only if you want to use another compatible interpreter. [GPU setup and source experiment notes](../rfdetr-gpu-environment.md)

The batch uses the checked-in `milestone02/configs/baselines.yaml`. The initial settings are 256 × 256, 100 queries, batch size 2, FP16 training and 30 epochs with newly generated scenes each epoch. Both heads start from random weights with the same model seed. GPU memory use and convergence still need measurement. An individual run takes the same config as the batch.

```bash
uv run --project environments/gpu --locked python -m milestone02.train \
    milestone02/configs/baselines.yaml --head A --output outputs/02_crowding/A_single
```

For a one-update CPU smoke run, append `--smoke` and use a separate output directory. This exercises the 64 × 64 training and scoring path with 12 queries.

Both heads passed the CPU smoke run with each channel configuration, including checkpoint reload and held-out scoring. A separate CPU backward pass at 256 × 256 with 48 peaks and 100 queries returned finite losses and nonzero gradients in both trajectory heads.

## A-paired follow-up

Run the next GPU batch from the project root.

```bash
bash milestone02/train_a_paired.sh
```

The batch starts from `outputs/02_crowding/A_paired/best.pt` and writes three runs to `outputs/02_crowding/a_paired_followup/`.

| Run | Training scenes | Windows |
| --- | --- | --- |
| `wide` | 12 epochs on eight-peak scenes with the pair 2 or 3 linewidths apart | Standard, early, late |
| `sweep` | 24 epochs from the best wide checkpoint, with 85% local-overlap scenes across the full sweep and 15% density scenes | Standard, early, late |
| `tail_sweep` | The same mixed scenes, seed and initialization as `sweep` | Standard, early, final-30% tail |

These are weight warm-starts with fresh optimizers. The three configs retain six keypoints, 256 × 256 inputs, and 100 queries. They double the native keypoint coordinate loss weight, use batch size four, and use fresh training indices. The reference acquisition and FID noise stay at the benchmark settings. The tail sine bell uses the same support as the isolated-peak test. Its L2 norm is scaled to match the original late window, which keeps the nominal white-noise scale of the replaced channel comparable.

Checkpoint selection uses complete-pair recovery on 32 independent validation scenes at 3 linewidths, with a 3 px tolerance and a fixed score cutoff of 0.5. Validation loss breaks ties. Each run then evaluates 64 scenes per level in each held-out split. Read the complete-pair curves in `pair_recovery.png` and the counts, false positives per spectrum, and brackets in `trajectory_diagnostics.json`.

Use the wide run as the positive control. For the crowding result, look at the mixed runs and check for at least 80% complete-pair recovery at 3 linewidths with a drop below 80% at a closer level under the same evaluation rule. The report marks the widest-level pass and the adjacent tested levels that bracket the drop. It includes both the shared score cutoff and separately calibrated cutoffs at 0.5 false positives per calibration spectrum. A crossing at a fixed score should be read alongside the achieved false-positive rates. Call out which tolerance passed, and use the shifted split to check whether the result carries beyond the training curve family.

The original A-paired checkpoint was rescored with the new pair metric on 32 held-out scenes per level. At 3 px and score ≥ 0.5, it recovered 9/32 complete pairs at 3 linewidths and 2/32 at 0.25 linewidth. At 1.5 px with the same score cutoff, both counts were zero. The wide control still needs improvement before interpreting the drop as the crowding transition.

### Follow-up results

The three trainings completed. At the shared score cutoff of 0.5, these are the held-out counts for complete-pair recovery with the 3 px tolerance.

| Run | Test, 0.25 linewidth | Test, 3 linewidths | Shifted, 3 linewidths |
| --- | ---: | ---: | ---: |
| Original A-paired | 2/32 | 9/32 | 14/32 |
| Wide | 1/64 | 33/64 | 36/64 |
| Sweep | 8/64 | 30/64 | 41/64 |
| Tail sweep | 5/64 | 31/64 | 37/64 |

The follow-up runs use the same held-out scenes and noise seeds as each other. On the first 32 test scenes at 3 linewidths, the CPU replay found 9/32 complete pairs for the original checkpoint and 16/32 for the wide checkpoint. The mixed runs show lower recovery for tighter pairs, but their wide results fall short of the 80% target. The wide run also falls short of that target. At 1.5 px and the fixed score, the best test result at 3 linewidths was 4/64. At the independently calibrated cutoffs, every follow-up recovered zero complete pairs across the local sweep at both tolerances. The best observed test-wide result at 3 px and the fixed score came with 1.23 false positives per spectrum.

The sweep and tail sweep trade small gains across the two test sets. The tail sweep recovered one additional wide pair on the quadratic test set and four fewer on the shifted set. Their overall test recall at 3 px and the fixed score was 85.6% and 85.1%, respectively. Recovering two trajectories in a designated pair remains harder than recovering individual peaks.

A CPU replay of the sweep checkpoint on the 64 quadratic test scenes at 3 linewidths matched both first positions in 42 scenes at score ≥ 0.5 and 1.5 px. Its 3 px complete-path count was 30 at that score and 38 when using all queries. Among designated pair members matched at the start and whose true end-to-end motion exceeded 2 px, median predicted travel was 1.17 px for a median true travel of 4.33 px. Score ranking contributes to the loss, and the available queries also fall short of the wide target because of trajectory error.

[Follow-up comparison plot](../../outputs/02_crowding/a_paired_followup/pair_recovery_comparison.png)

### Longer wide run with a measured GPU batch size

```bash
bash milestone02/train_a_paired_wide_long.sh
```

This continues from the follow-up wide checkpoint with a fresh optimizer, the original three paired windows, and new training scenes at 2 or 3 linewidths. It keeps the previous wide run's learning rate and trajectory loss weights. The config raises the epoch size to 4,096 scenes and the validation set to 128 scenes, including 64 wide-pair scenes for checkpoint selection.

The previous batch of four reserved 886 MiB on the RTX 3060. The new launcher probes candidate batch sizes up to 128 on the GPU with the real training step, including two successful optimizer updates per trial. It chooses the largest passing batch found by the search and restores the original weights before training. The probe leaves 256 MiB below the 10.5 GiB target and at least 1 GiB outside the process based on available memory at startup. `batch_probe.json` records the limit, every trial and the selected batch. `history.json` records the observed per-epoch peaks and sample counts during training.

Training checks the 11.5-hour budget after each batch, saves and validates the final partial epoch, then evaluates the best checkpoint. The remaining half hour of the roughly 12-hour allowance is for setup and evaluation. Outputs go to `outputs/02_crowding/a_paired_followup/wide_long/`, including the full pair sweep at both 1.5 px and 3 px.

#### Long run results

The probe selected batch 80. The run saw 3,476,288 training scenes in 11.5 hours and peaked at 9,808 MiB reserved. The selected checkpoint came from epoch 767. At 3 px per axis across all six times and the calibrated score of 0.382, the model recovered both trajectories in 64/64 test and 63/64 shifted pairs at 3 linewidths. At 0.25 linewidths, the counts were 5/64 and 7/64. The 80% crossing fell between 1 and 1.5 linewidths on both splits. At 1.5 px with its own calibrated score, only 9/64 test and 3/64 shifted wide pairs passed. Both calibrations target 0.5 false positives per spectrum over the pooled calibration set. [Pair recovery plot](../../outputs/02_crowding/a_paired_followup/wide_long/pair_recovery.png)

A CPU replay of the density arm used 64 spectra per count and split. At 48 dispersed peaks, the model's first-position recall was 39.5% test and 39.6% shifted at a score cutoff of 0.5. Precision was about 97%. Full-path recall at 3 px was 39.1% on both splits. The example plots at that cutoff show 23/48 and 16/48 true trajectories, respectively, and every displayed path matches. [Density recall plot](../../outputs/02_crowding/a_paired_followup/wide_long/density_peak_analysis.png)

| CPU diagnostic at 48 peaks | Test recall | Shifted recall |
| --- | ---: | ---: |
| First position at 1.5 px, score ≥ 0.5 | 39.5% | 39.6% |
| First position at 1.5 px, top 48 queries using the known count | 79.6% | 78.9% |
| First position at 1.5 px, all 100 queries | 100% | 100% |
| Entire path at 3 px, all 100 queries | 99.3% | 99.2% |
| Entire path at 1.5 px, all 100 queries | 84.4% | 83.9% |

The unfiltered first-position result includes 52 false positives per spectrum. The median score among recovered first positions below 0.5 was about 0.13–0.14. Lowering the threshold to 0.337, the existing pooled first-position calibration, raised held-out recall to about 52–53% with 1.6–1.7 false positives per 48-peak spectrum. The score ranking contributes a separate loss. Even supplying the known count as a prediction budget recovers only about four in five starts. The long run trained exclusively on eight-peak spectra and scores peaks well at that count. At 48 peaks the earlier mixed `sweep` run had about 97% first-position recall with 0.219 and 0.125 false positives per spectrum at the same fixed cutoff. [Density metrics](../../outputs/02_crowding/a_paired_followup/wide_long/density_peak_analysis.json) · [Query replay metrics](../../outputs/02_crowding/a_paired_followup/wide_long/density_48_query_analysis.json)

As a peak-picking control, smooth the standard spectrum with a 0.65 px Gaussian, find positive maxima in a 7 × 7 neighborhood, and score each by height relative to the strongest maximum. At 3 px per axis from the simulated first position, the cutoff calibrated on all density counts to 0.5 false positives per spectrum recovered all 48 peaks in every held-out spectrum, with 0.23 test and 0.31 shifted false positives per spectrum. At 1.5 px, the 48 tallest maxima matched 87.8% and 88.6% when given the true count, showing that the observed maximum can be a few pixels from the simulated start. The control measures peak picking in a static image. [Local-maxima metrics](../../outputs/02_crowding/a_paired_followup/wide_long/density_local_maxima.json)

### Four-hour wide and density run

Run from the project root.

```bash
bash milestone02/train_a_paired_wide_density_4h.sh
```

The [run config](../../milestone02/configs/a_paired_wide_density_4h.yaml) warm-starts Head A paired from epoch 767 of `outputs/02_crowding/a_paired_followup/wide_long/`, with a fresh optimizer at a learning rate of 0.00005. Half the training draws are dispersed density scenes with 4, 8, 16, 24, 32, or 48 peaks, sampled uniformly. The other half use eight-peak local scenes spanning all seven pair separations. Training scene indices start at 5,000,000 with the previous scene seed. The validation and held-out examples are the same as in the long wide run.

The GPU probe uses full batches of 48-peak spectra and a 10.5 GiB target with the existing safety margins. The training clock allows 3 hours 45 minutes, leaving about 15 minutes for setup and final evaluation. Checkpoint selection first requires at least 80% complete-pair recovery on the validation scenes at 3 linewidths. Among passing checkpoints, it maximizes pooled whole-path F1 on the 24-, 32-, and 48-peak validation scenes. F1 balances precision and recall. Both measures use score ≥ 0.5 and 3 px per axis at every time. Until a checkpoint passes the wide-pair criterion, the best checkpoint is the one with the highest wide-pair recovery.

Outputs go to `outputs/02_crowding/a_paired_followup/wide_density_4h/`. Monitor plots and dense-scene keypoint overlays refresh at epoch 1 and every five epochs under that run's `monitor/` directory. Density recall, precision, and false positives per spectrum are logged by count. The final diagnostics record first-position and whole-path results at fixed and calibrated thresholds, including the 48-peak `test` and `shifted` cases. Use `WANDB_MODE=offline` to keep W&B history locally or `WANDB_MODE=online` to upload it.

The completed run selected epoch 409. At score ≥ 0.5 and 3 px whole-path tolerance, it recovered 99.2% and 99.6% of the 48-peak paths on `test` and `shifted`, with 0.34 and 0.16 false positives per spectrum. It recovered 61/64 and 63/64 wide pairs. The run provenance in `outputs/02_crowding/a_paired_followup/wide_density_4h/run.json` records W&B mode `disabled`. [W&B recovery commands](#recover-the-completed-a-paired-run-in-wb)

### Four-variant wide and density comparison

Run the [CPU W&B smoke check](#verify-wb-before-a-long-run) first. Then start the two GPU trainings in sequence from the project root.

```bash
bash milestone02/train_wide_density_comparison.sh
```

Run the matching A-paired and B-single batch from the project root.

```bash
bash milestone02/train_wide_density_comparison_remaining.sh
```

Both launchers use the same [shared config](../../milestone02/configs/wide_density_comparison.yaml), which carries over the four-hour A-paired run's scene mix, seeds, validation selection and full reports. Each variant starts from its original baseline checkpoint under `outputs/02_crowding/<variant>/` with a fresh optimizer. The A-paired comparison starts from the original A-paired baseline, before its wide and density follow-ups. GPU batch size is probed separately with 48-peak spectra. Each training gets 5 hours 45 minutes, with about 12 hours per batch including setup and evaluation.

The completed A-single and B-paired batch is in `outputs/02_crowding/wide_density_comparison.1tv6o4/`. The matching batch creates a fresh `outputs/02_crowding/wide_density_comparison.*` directory with `A_paired/` and `B_single/` subdirectories. For baseline selection, compare the wide-pair recovery, the crowding transition, and 48-peak recall and false positives on both held-out splits in each run's `trajectory_diagnostics.json`. Compare sample counts in each run's `history.json` alongside wall time because the variants can train at different rates.

Each launcher defaults to online logging in `nmr-peak-trajectories-rfdetr`. Set `WANDB_MODE=offline` to keep a syncable local W&B run if needed. If W&B setup fails in an enabled mode, the trainer writes the reason to `wandb_status.json` in the run directory and exits before training. Successful setup prints the W&B run URL or offline directory and records it in the same file.

### B-single shape-loss balance

In the original comparison, A-single's first-epoch training and validation losses were 3.914 and 3.934. B-single's were 2.761 and 2.774. The total loss values combine different terms. A uses area-normalized absolute keypoint coordinates in its final and auxiliary losses. B uses normalized image coordinates and adds a first-position term and an anchor-relative shape term on its final decoder output. A-single also made about 37 updates per epoch with batch 56 while B-single made 16 with batch 128.

The saved training histories contain total losses and the runs retain best and last checkpoints. To estimate the scale near the start, reload the original single-channel checkpoints, replay the same first 64 scenes with 16 CPU optimizer updates each, and measure both models on seven identical four-scene batches drawn from later in the first epoch. This is a reduced replay. The median weighted native A coordinate term was 1.302 and the median original weighted B shape term was 0.0354, about 37× apart. Their comparable anchor-relative shape errors were 0.86 and 0.91 px, respectively. As a secondary check, the median B shape gradient reaching the backbone was about 0.0048. The median A backbone gradient from the coordinate term after projecting out common trajectory translation was about 0.38. These gradient norms inform the scale and depend on the probe batches and the way each head encodes shape. [Probe measurements](../../outputs/02_crowding/b_single_shape_loss_probe.json)

```bash
uv run --project environments/gpu --locked --no-sync python -m milestone02.loss_balance_probe \
    --output outputs/02_crowding/b_single_shape_loss_probe_rerun.json
```

Run the [200-epoch config](../../milestone02/configs/b_single_shape_balance.yaml) from the original B-single warm start. The experiment sets the B objective to `detection + 10 × anchor + 400 × shape`, a 40× multiplier on the original shape term. It uses the original scene stream, optimizer, batch probe, validation selection and W&B settings. The unmodified B-single run selected batch 128 and reached epoch 200 in about 86 minutes of training. Check the selected batch and update count in the new run when comparing curves.

```bash
bash milestone02/train_b_single_shape_balance.sh
```

The launcher creates `outputs/02_crowding/b_single_shape_balance.*`. Epoch metrics include training and validation detection, anchor and weighted shape losses, shape MAE in pixels, and the training gradient norm before clipping and clipping frequency. Compare marked trajectory metrics against the first 200 epochs of `outputs/02_crowding/wide_density_comparison.IuKFVX/B_single/`. At epoch 200 the original B-single run reached 90.75% dense validation F1 and recovered 43/64 wide pairs. For the future 512 px benchmark, train on comparable counts and hotspot loads before estimating the limit of a model in that regime.

In matched 16-update CPU smoke runs, increasing the shape weight raised the mean pre-clip gradient norm from 9.3 to 30.8. Both runs clipped every update at the existing norm limit of 1 and completed every update. The trial changes the relative weight of shape and detection in the combined gradient. Use the held-out trajectory metrics to judge whether this improves convergence.

### Pilot at 512 × 512 with uneven density

Run the pilot on CPU with a fresh output directory.

```bash
uv run --project environments/gpu --locked --no-sync python -m milestone02.realistic_density \
    outputs/02_crowding/a_paired_followup/wide_density_4h \
    --output outputs/02_crowding/realistic_density_512/a_paired_rerun
```

The synthetic comparison keeps the reference acquisition, linewidths, motion and FID noise. It zero-fills the indirect transform to 512 bins and widens the direct-frequency crop to 512 bins. This doubles the pixel sampling in f1. It leaves the number of acquired increments and the physical resolution along f1 unchanged. The loose match is 3 px in x and 6 px in y, equivalent in Hz to 3 px per axis in the original benchmark. The strict match is 1.5 px in x and 3 px in y.

Use 100, 150 and 200 peaks. In the hotspot layout, place 60% of starts in two ellipses of radii 50 × 70 px with randomly translated centers. In the uniform control, distribute all starts across the crop interior. At each count, the paired layouts share per-peak amplitudes, motions and FID noise draws. The default uses eight calibration and eight test scenes per count and layout. The synthetic placements, linewidths and noise should be checked against representative experimental spectra before treating these numbers as operating limits.

Full-frame inference interpolates the checkpoint's learned 16 × 16 positional grid to 32 × 32. The 256-query variant repeats the learned query embeddings to fill the extra slots. The tile control runs the original checkpoint at its trained size on three overlapping 256 × 256 frequency tiles, using every second indirect bin and retaining predictions by their first position in each tile's assigned region. All methods use frozen weights. The run reports first-position localization, whole-path recall at both tolerances, proposal coverage, and 3 px-equivalent whole-path recall with all queries and with a threshold calibrated to 0.5 false positives per spectrum. It also reports recall by hotspot membership and minimum nearest-neighbor separation over time.

The pilot used the epoch 409 A-paired checkpoint. At score ≥ 0.5 with the loose whole-path match, tiled recall was 84.3%, 69.2% and 57.1% for the uniform spectra at 100, 150 and 200 peaks. It fell to 59.0%, 49.9% and 39.8% with hotspots. At 200 peaks, recall was 18.0% inside and 77.1% outside the hotspots. Retaining all tiled queries raised hotspot recall to 32.8% inside and 92.4% outside. At the calibrated cutoff, the tiled method reached 21.2% overall recall with 0.375 false positives per 200-peak hotspot spectrum. The 256-query full-frame transfer recovered 6.6% there at score ≥ 0.5 and 29.4% with all queries. The pilot measures transfer from the original training regime. The limit of RF-DETR trained for this crop and density is still open. [Recall plot](../../outputs/02_crowding/realistic_density_512/a_paired/recall.png) · [Overlays](../../outputs/02_crowding/realistic_density_512/a_paired/examples.png) · [Evaluation](../../outputs/02_crowding/realistic_density_512/a_paired/evaluation.json)

Counting truth starts in the tile regions of the 200-peak hotspot test, each tile was responsible for at most 94 starts. Including the overlapping context, one tile saw 160 starts with 100 queries. Peaks in the context can therefore compete for queries even when the tile owns fewer than 100 peaks. Tiling provides a control for a future model trained directly on the 512 px crop.

### Train A-single and A-paired on the 512 px benchmark

Run the [native density config](../../milestone02/configs/a_realistic_density_512.yaml) from the project root.

```bash
bash milestone02/train_a_realistic_density_512.sh
```

The batch trains A-single and then A-paired on native 512 × 512 crops with 256 queries. Half the training draws in expectation contain 200 peaks, with the remaining draws split equally between 100 and 150. Uniform and two-hotspot layouts are sampled equally at each count. Both variants see the same training stream, and the paired input adds the early and late windows to the same standard spectrum. The two models start from the same epoch 616 A-single checkpoint under `outputs/02_crowding/wide_density_comparison.1tv6o4/A_single/`. The loader interpolates the positional grid and repeats the learned query embeddings to fill the extra slots. Both runs fine-tune the expanded model with a fresh optimizer.

The GPU probe uses 200-peak hotspot scenes under the existing 10.5 GiB target and safety margins. A-single selects the batch size and A-paired verifies and uses it. Each run has a ceiling of 200 epochs or 5 hours 45 minutes of training. Allow roughly 12 hours for the sequential batch with setup and evaluation. Compare validation curves at the same update count because processing the paired windows can affect throughput.

Validation uses fixed, independent 200-peak examples of each layout. The selected checkpoint has the highest 200-peak hotspot F1 at score ≥ 0.5 and loose whole-path tolerance. Uniform F1 and validation loss break ties. Local and W&B logs show first-position and whole-path recall, inside- and outside-hotspot recall, per-time RMSE, proposal coverage, and recall with all queries. RMSE in W&B uses the original physical pixel scale. The full evaluation records recall by nearest-neighbor separation and by the number of surrogate box centers in each 16 × 16 px proposal cell.

The final evaluation uses the same scene definitions for both channels, with 32 scenes per count and layout in each of calibration, held-out test, and sine-shifted test. It reports the fixed operating point and separate cutoffs calibrated to 0.5 false positives per spectrum for first position and both whole-path tolerances. Read the actual false positives at each count and layout. The most direct test of the crowding limit is to compare uniform versus hotspot recovery at 200 peaks after convergence. Proposal coverage and all-query recovery help distinguish limited candidate coverage from score ranking, alongside the scored recall and per-time errors. The synthetic hotspot geometry and noise remain assumptions to check against experimental spectra.

Results go to `outputs/02_crowding/realistic_density_512/training.*/A_single/` and `outputs/02_crowding/realistic_density_512/training.*/A_paired/` in the same batch directory. Each run saves its starting validation, epoch history, checkpoints, final `evaluation.json`, recall plot and spectrum overlays. The latest validation overlays appear in its `monitor/` directory every five epochs and at epoch 1. The launcher defaults to online W&B in `nmr-peak-trajectories-rfdetr` and accepts `WANDB_MODE=offline`.

#### Benchmark IDs and rescoring

The [native config](../../milestone02/configs/a_realistic_density_512.yaml) logs `train_data_id`, `eval_data_id`, `metric_id` and `experiment_group` to the same W&B project. The training data ID identifies the scene recipe and stream. The experiment group identifies the A-single versus A-paired comparison. The [evaluation manifest](../../milestone02/benchmarks/density-512-eval-v1.json) pins the exact validation, calibration, test and shifted scenes. It records each spectrum's seed and checksum. Both variants read their channels from the same frozen files, including the targets. The trainer verifies the manifest digest from the YAML and checks the files before training.

The frozen arrays are under `outputs/02_crowding/realistic_density_512/benchmarks/density-512-eval-v1/`. On a fresh checkout the trainer restores missing files using the reference renderer and verifies that the output matches the existing checksums. The manifest is the W&B dataset artifact for this local cache. Online runs record it as an input and log the resolved artifact version. Offline runs save the manifest artifact for later sync. [W&B input artifact documentation](https://docs.coreweave.com/products/wandb/artifacts/download-and-use-an-artifact)

Compare runs with the same `eval_data_id`, manifest digest and `metric_id`. Compare the same split, density and operating point. Final keys name the 1.5 px and 3 px whole-path measures explicitly and distinguish fixed from calibrated scores. Those tolerances are in the original reference pixel scale and correspond to `(1.5, 3)` and `(3, 6)` in native 512 px `(x, y)` coordinates. Change the data ID when the frozen scenes change and the metric ID when the matching, calibration or aggregation rules change.

To score the original A-single checkpoint on the same frozen benchmark, use an evaluation run. It adapts the 256 px checkpoint to the configured native grid and query count, then calibrates and scores it without training. This makes the frozen full-frame transfer directly comparable to the trained 512 px result.

```bash
WANDB_MODE=online uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone02.train_realistic_density milestone02/configs/a_realistic_density_512.yaml \
    --eval-only --device cpu \
    --init-checkpoint outputs/02_crowding/wide_density_comparison.1tv6o4/A_single/best.pt \
    --output outputs/02_crowding/realistic_density_512/a_single_rescore_v1
```

#### Completed 512 px channel comparison

Both runs in `outputs/02_crowding/realistic_density_512/training.oPEp19/` completed 200 epochs, 102,400 training scenes and 6,399 optimizer updates each at batch 16 and 256 queries. Training took 3.31 hours for A-single and 3.42 hours for A-paired. Their resolved configs differ only in the input channels. Both used the same starting checkpoint and W&B evaluation artifact `density-512-eval-v1:v0`. The selected checkpoints were epochs 195 and 192. The comparison below uses whole-path matching with the stated tolerances in reference pixels.

| Held-out condition at 200 peaks | A-single test / shifted | A-paired test / shifted |
| --- | ---: | ---: |
| Uniform, 3 px, all queries | 97.7% / 97.3% | 98.0% / 97.6% |
| Uniform, 3 px, score ≥ 0.5 | 93.7% / 93.0% | 93.9% / 92.8% |
| Inside hotspots, 3 px, all queries | 76.1% / 75.7% | 76.7% / 76.9% |
| Inside hotspots, 3 px, score ≥ 0.5 | 68.4% / 68.3% | 69.5% / 69.0% |
| Inside hotspots, 3 px, pooled calibrated cutoff | 25.1% / 24.4% | 23.6% / 23.2% |
| Outside hotspots, 3 px, pooled calibrated cutoff | 37.7% / 38.4% | 55.1% / 52.5% |
| Entire hotspot spectrum, 1.5 px, pooled calibrated cutoff | 2.3% / 2.0% | 1.8% / 1.5% |

At the 3 px pooled cutoff, overall recall in the 200-peak hotspot spectra was 29.6% versus 35.0% on test and 29.5% versus 33.9% on shifted. The actual false positives per hotspot spectrum were 1.25 versus 1.31 on test and 1.50 versus 1.00 on shifted, compared with the pooled calibration target of 0.5. The overall gain came from outside the hotspots. At score ≥ 0.5, 200-peak hotspot spectra incurred about 19–20 false positives per spectrum for both models. Calibrating on the 200-peak hotspot subset alone reproduced the regional split. At a target of one false positive per spectrum, test recall was 21.0% versus 20.2% inside and 31.9% versus 47.7% outside, with 1.03 versus 1.00 actual false positives per spectrum.

On the CPU replay, the selected encoder box centers covered 82.7% versus 82.4% of test peaks inside hotspots. With all queries and the same 3 px tolerance, the decoder located 86.8% versus 87.0% of their starts and recovered 76.1% versus 76.8% of their full paths. Given both models matched the first position of a peak at the 1.5 px gate, endpoint motion RMSE inside hotspots was 1.98 versus 1.96 reference px on test and 2.03 versus 1.99 on shifted. These figures compare the same true peaks in both models. The scene-paired bootstrap interval for the test improvement in all-query hotspot recall was −0.3 to +1.6 percentage points. The shifted interval was +0.3 to +2.0 points. These intervals describe held-out scene variation with the checkpoints and cutoffs fixed.

Inside hotspots, test recall with all queries dropped from about 94–95% at 100 peaks to 87–88% at 150 and about 77% at 200. At 200, test recall was 95.3% versus 94.7% in cells containing one true box center and 64.4% versus 67.5% in cells containing three or more. In the first eight 200-peak hotspot test scenes, supplying true surrogate-box centers to the same selected tokens raised recall from 76.6% to 91.7% for A-single and from 77.1% to 90.8% for A-paired. The decoder still estimated all keypoints. The oracle confirms that better reference placement can recover much of the remaining loss with either input. All-query hotspot validation recall continued to improve after epoch 79 and averaged 75.5% versus 76.1% over the final 20 epochs.

A-single is the reference for investigating local proposal capacity. A-paired remains a comparator for recovery of confident trajectories in less crowded regions. The pilot measures these trained models on the frozen synthetic benchmark. The oracle results leave room for better proposal geometry at the same query count. [Comparison plot](../../outputs/02_crowding/realistic_density_512/training.oPEp19/analysis/comparison_200_peaks.png) · [Paired replay, intervals and score cutoffs](../../outputs/02_crowding/realistic_density_512/training.oPEp19/analysis/comparison_200_peaks.json)

## What the experiment controls

- The local sweep fixes eight peaks per 256 × 256 image. A designated pair starts at 0.25, 0.5, 0.75, 1, 1.5, 2 or 3 linewidths apart after scaling f1 by 29 Hz and f2 by 26 Hz. The separation grows by 1.25 scaled linewidths over the visible acquisition. The pair is rotated and translated around 16-pixel proposal-cell boundaries. Six background peaks use dispersed starts.
- The density sweep spreads 4, 8, 16, 24, 32 or 48 peaks over the same crop. The per-scene log contains cell occupancy, pair start and end separation, overlap duration, amplitude ratio, query budget and model forward time.
- The generator uses the Milestone 01 acquisition and crop, including raw complex FID noise. Validation selects the checkpoint, calibration selects the score threshold, and the held-out test sets use independent scene seeds. The shifted test uses a sine bend through the same endpoints instead of the quadratic bend. The single-channel model sees the standard image copied across its three input planes. The three-channel model sees standard, early and late windows together. Both use the standard image's peak absolute intensity as the common scale.
- A uses the native RF-DETR keypoint head with six visible ordered points. B uses the native RF-DETR box detector and an MLP on the last decoder features. The MLP predicts the first-time anchor relative to the predicted box center, then five displacements from that anchor. B retains the native detection losses and reuses their matched indices for anchor and displacement supervision. Both variants use boxes formed by adding 2 pixels of margin on each side of the trajectory extents.

## Read the results

The matcher maximizes the number of admissible one-to-one pairs, then minimizes RMS error over each full trajectory. A match requires errors within 1.5 pixels along both axes at every time. Each model gets one threshold targeting at most 0.5 false positives per calibration spectrum. The test report records the achieved false-positive rate at each level alongside recovery. The main local metric is the fraction of designated two-peak clusters with both trajectories recovered. The density sweep reports per-peak recall.

The reports also include one-to-one encoder proposal coverage using the surrogate box centers, per-time pixel RMSE, anchor-relative RMSE, invented motion for stationary peaks, and error at fractions 0.75 and 1 for the diverging pair. Error summaries cover matched peaks and use JSON null when no eligible peaks were matched.

Each run also saves `trajectory_diagnostics.json`, `trajectory_diagnostics.png`, and `pair_recovery.png`. At score ≥ 0.5, the report compares first-position matching at 1.5 px with whole-path matching at 1.5 and 3 px. The report also gives all three match rules separately calibrated thresholds at the same false-positive budget. The per-time RMSE curves follow the same first-position matches through all six times, so a wrong endpoint still contributes to the error. This assignment can be ambiguous for peaks that start close together. The JSON includes overall results and results by separation or peak count for both held-out splits.

To backfill diagnostics from existing checkpoints on CPU, run from the project root:

```bash
uv run --project environments/gpu --locked python -m milestone02.diagnostics \
    outputs/02_crowding/{A,B}_{single,paired}
```

The backfill uses each run's original strict score threshold and calibrates the first-position and relaxed thresholds on the original calibration split. A CPU rescore can produce small numerical differences from the GPU evaluation.

Each run saves `run.json`, `best.pt`, `last.pt`, `history.json`, `scene_metadata.jsonl`, `evaluation.json` and `evaluation.png`. The history includes skipped optimizer updates and, on CUDA, each epoch's peak allocated and reserved GPU memory in MiB. The batch adds `comparison.json` under `outputs/02_crowding/`. It reports a tested bracket when neighboring separations cross 80% cluster recovery, plus the paired comparison and measured false-positive rates at every level. Measuring the NMR crowding transition requires the GPU runs.

## Inspect keypoints on a spectrum

Each completed run saves PNGs in `keypoints/` for the first scene at the lowest and highest levels of each arm in the `test` and `shifted` splits. The top row shows the full spectrum with ground truth, predictions, and their overlay. Up to three rows below show close-up overlays. The gray contours are at 2%, 5%, 10%, 20%, and 50% of the standard spectrum's absolute maximum. The axes use the original crop pixels, with f2 along columns and f1 down rows.

A local scene starts with the designated pair and any predictions matched to it. The remaining panels cycle through missed ground-truth peaks, matched ground truth and prediction pairs, and unmatched predictions, taking up to three from each group. Spare panels can take more from any group. Sampling uses the scene's noise seed for reproducibility. Each close-up includes nearby paths visible in its crop, so a candidate whose entire path is already visible in another panel is skipped.

The default score cutoff is 0.5. Colors show whether each path matched under the one-to-one rule with a tolerance of 3 pixels along each axis at all six time fractions. Marker shapes identify the fractions. Lines connect the sampled keypoints.

Plot any saved checkpoint's scene on CPU from the project root:

```bash
uv run --project environments/gpu --locked python -m milestone02.visualization \
    outputs/02_crowding/a_paired_followup/sweep \
    --split test --arm local --level 0.25 --scene 0
```

For `--arm density`, use the peak count as `--level`. Scene indices start at zero. Use `--score` to set the cutoff, including the numeric threshold from the run's `evaluation.json`. Use `--tolerance 1.5` to inspect the stricter whole-path matches. The command reconstructs the scene from the checkpoint settings and writes one PNG under the same run's `keypoints/` directory.

## Monitor future training runs

New trainer processes record scalars every epoch in the run's `history.json`. They refresh the monitoring plots at epoch 1 and every 5 epochs by default. Change the interval in the run YAML under `logging.every_epochs`, or set it to `0` to disable periodic snapshots. `logging.scenes_per_level` defaults to 8. The monitor renders its own fixed scenes once and keeps them in CPU memory. Its scores use a cutoff of 0.5. The final best-checkpoint evaluation still uses the calibration, test, and shifted splits.

The run's `monitor/` directory holds the latest `trajectory_diagnostics.png`, `pair_recovery.png`, `trajectory_diagnostics.json`, and three figures under `monitor/keypoints/` for the tight pair, wide pair, and high density scenes. Each PNG shows the epoch. The run's `monitor/metrics.jsonl` records the epoch and metrics of every complete snapshot. The final reports are saved in the run root.

### W&B and smoke runs

Set `WANDB_MODE=online` to upload or `WANDB_MODE=offline` to keep W&B history on disk for later sync. The default is `disabled`. `WANDB_PROJECT` overrides `logging.wandb_project`. Use `WANDB_ENTITY` if you want to select a W&B account or team. Online or offline runs use an optional uv overlay for W&B, with the locked training environment as the base.

From the project root, sign in and launch the short GPU smoke run when the GPU is available.

```bash
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 wandb login
bash milestone02/smoke_logging_gpu.sh
```

The script creates a fresh `outputs/02_crowding/logging_gpu_smoke.*` directory. Expect scalars for epochs 1–3, two W&B image entries per monitoring figure at epochs 1 and 3, and local monitoring PNGs labeled epoch 3. The final report images and JSON describe the best checkpoint. If W&B setup fails, the terminal reports the failure and the trainer still produces the local files.

To run the same smoke configuration with CPU and local files only, use a fresh output directory.

```bash
WANDB_MODE=disabled uv run --project environments/gpu --locked --no-sync \
    python -m milestone02.train milestone02/configs/logging_smoke.yaml \
    --head A --paired --device cpu --output outputs/02_crowding/logging_cpu_smoke
```

#### Verify W&B before a long run

Run the CPU check from the project root in the same shell and with the same `WANDB_ENTITY` and `WANDB_PROJECT` settings planned for training. It defaults to online logging and the comparison project. If W&B asks for credentials, sign in with the command above and retry.

```bash
bash milestone02/smoke_logging_cpu.sh
```

Open the printed run URL and check for the epoch metrics and the final diagnostic plots. The CPU check saves its reports and `wandb_status.json` under a new `outputs/02_crowding/logging_cpu_smoke.*` directory. `WANDB_MODE=offline` checks local recording and prints the directory for a later sync.

#### Recover the completed A-paired run in W&B

The local history is sufficient to recreate the recorded scalar series without training or GPU work. Run from the project root.

```bash
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone02.wandb_backfill outputs/02_crowding/a_paired_followup/wide_density_4h
```

The recovery command creates an offline W&B run with the per-epoch training metrics, periodic monitor scalars, the latest saved monitoring figures, and the final evaluation. The original monitor directory only kept the latest figures. To publish the backfill, run `uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 wandb sync` with the printed `offline-run-*` directory as its argument. [W&B offline sync documentation](https://docs.coreweave.com/support/models/articles/is-it-possible-to-save-metrics-offline-a)
