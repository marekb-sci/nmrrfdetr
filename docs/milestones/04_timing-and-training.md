# Milestone 04 — late splits and finer patches

The [Milestone 04 recap](04_results.md#what-did-harder-training-change) includes the completed G/H training controls and K single-slot run. The [M04C/I/J results](04_fine-grid-results.md) include [the same 12 pages of examples](../../outputs/04_overlap/m04-overlap-512-v1/last/continuation/panels.pdf) and separate checks of the localization queries and decoder.

## Start the two runs

From the repository root, use the [GPU uv environment](../rfdetr-gpu-environment.md).

```bash
bash milestone04/train_harder.sh
```

[This queue](../../milestone04/train_harder.sh) runs **M04I then M04J**. Save the printed `outputs/04_grid/batch.XXXXXX/` path. Both runs start independently from [M04C epoch 100](../../outputs/04_grid/batch.PfrNyv/M04C/last.pt) and see the same fresh spectra with extra late splits. The [training config](../../milestone04/configs/continuation_512.yaml) pins the checkpoint by SHA-256. Each run gets a fresh optimizer. The standard single-channel input, loss weights, encoder blocks and decoder stay fixed.

| Run | Patch | Stride | Training scenes | Purpose |
|---|---|---|---|---|
| M04I | 4 × 4 | 4 | More close pairs | Non-overlapping patches |
| M04J | 8 × 8 | 4 | More close pairs | Same centers as I, wider context per patch |
| M04H | 8 × 8 | 8 | More close pairs | Keep C's architecture |
| M04G | 8 × 8 | 8 | Ordinary hotspots | Measure extra training alone |

**Optional controls.** Run `bash milestone04/train_controls.sh` for G then H. The letters E and F remain reserved for the [GRU proposals](04_grid-and-emission.md). For just the hard training on C's original grid, use

```bash
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone04.train milestone04/configs/continuation_512.yaml --variant M04H
```

I vs J compares the footprint at a fixed stride. H vs G estimates the effect of the training mix. J vs H changes only stride and the associated padding, grid and compute. Comparing either I or J directly with C combines additional training, the changed sample distribution and a denser grid. One training seed leaves run-to-run uncertainty.

### Memory and recovery

The first run tests **both** fine grids on 200-peak fixtures. Each test includes two successful optimizer steps at microbatch 1 and an FP32 evaluation pass with AdamW state in memory. If either fails the memory check, retry with encoder activation checkpointing for both. The probe discards the weights. The local memory target is 10.5 GiB with a margin for current free memory. Available VRAM and attention kernels determine whether it fits.

If the pair still fails, the local script stops. The following commands verify the package locally and then request a new Colab GPU session, respectively. **The second command may spend compute units.** Choose the accelerator with `--gpu`, for example `--gpu L4`. The default is T4.

```bash
bash milestone04/train_colab.sh --fine --dry-run
bash milestone04/train_colab.sh --fine
```

Keep the local terminal running. The CLI retrieves a verified backup every five epochs. Resume with `bash milestone04/train_colab.sh --fine --resume outputs/04_grid/colab.XXXXXX`. See [how Colab handles checkpoints, local evaluation and W&B](04_training.md#colab-queue). No online credentials go into the package.

Local training saves a rolling recovery checkpoint every five epochs. To continue an interrupted local run, use its printed directory and variant. If the shell queue already exited during I, start J separately in that same directory after I finishes.

```bash
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone04.train milestone04/configs/continuation_512.yaml \
    --variant M04I --batch-dir outputs/04_grid/batch.XXXXXX --resume
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone04.train milestone04/configs/continuation_512.yaml \
    --variant M04J --batch-dir outputs/04_grid/batch.XXXXXX
```

For a CPU execution check use `CUDA_VISIBLE_DEVICES="" bash milestone04/train_harder.sh --smoke`. This performs two optimizer updates per run and a small evaluation. A smoke run does not estimate GPU memory use or trained accuracy.

## What does timing mean?

**Late divergence.** The peaks share a starting point. For an acquisition fraction `u`, the early quadratic motion covers `2u − u²` of the displacement and the late one covers `u²`. At half time that means 75% versus 25%. Their endpoints, background, gains and noise match. The [early and late trajectories](../../outputs/04_overlap/m04-overlap-512-v1/last/example_010.png) illustrate the difference. See the [complete paired results](04_overlapped-pairs.md#what-breaks-on-the-late-split) and [median separation over time](../../outputs/04_overlap/m04-overlap-512-v1/last/separation.png).

M04C recovered both entire paths in 83/256 early splits and 15/256 late splits. On the late version it matched both starts in 135 cases and both paths through halfway in 133. Only 64 passed through three quarters. The final count stayed at 15 even with all 256 decoder outputs available. Each prefix uses a fresh global assignment. Among 92 backgrounds with both starts matched in both versions, following those start matches gave a median final gap of 90% of truth early and 47% late. The detector often underestimates how far the peaks eventually travel.

**Two speeds on a common segment.** Here both starts and both ends coincide. Two copies of a straight path can pass the usual strict tolerance. The [separate timing diagnostic](04_overlapped-pairs.md#can-a-strict-hit-miss-the-motion) measures the signed bend halfway through. The new training mix focuses on diverging pairs. The shared-segment case remains a separate test.

### Does the standard input contain useful evidence?

A controlled [template check](../../demonstrations/04_timing.py) asks a much easier question than detection. Given the exact starting location, direction, amplitudes, decay and a choice of two motions, which clean template better matches the local spectrum? Compare each unit-norm template with the same 21 × 41 native-pixel crop by dot product. Each of 256 backgrounds supplies both alternatives with identical noise. For half travel, replace the planted clean signal by the half-distance version, leaving all other peaks and noise unchanged. The script checks this cancellation. In the isolated control only the foreground peaks and thermal noise remain.

| Choice | Crowded accuracy | Isolated accuracy |
|---|---:|---:|
| Early split vs stationary bright single | 96.3% | 100% |
| Late split vs stationary bright single | 83.4% | 100% |
| Early split, full vs half travel | 90.8% | 100% |
| Late split, full vs half travel | 78.9% | 99.4% |

The [raw decisions](../../outputs/04_overlap/m04-overlap-512-v1/timing/templates.json) show an important bias. For crowded late motion the test picked 253/256 full movements correctly but only 151/256 half movements. These binary choices establish that useful differences survive in many inputs. They give no bound on a detector that has to discover the peaks and infer their paths.

The [M02 isolated-motion check](02_crowding-benchmark.md#isolated-peak-motion-control) used a different late ramp. The [M02 three-channel comparison](02_crowding-benchmark.md#completed-512-px-channel-comparison) gave small average gains. Its late window peaks halfway through the acquisition. If more examples fail to improve late motion at comparable false-split rates, a useful next control would add a view weighted toward later increments of the same acquisition. Keep the training mix fixed for that comparison. Late measurements also have lower signal, so a later window can amplify noise.

## Which scenes change?

![Four sites in one 200-peak training spectrum, including a late split with coincident starts and a bright stationary control](../../outputs/04_grid/continuation/training_example.png)

The [training example](../../demonstrations/04_training_example.py) shows four crops of the **same generated input**. The colored lines are training targets. Each position is projected onto the local split direction, so the projected starting gap can be smaller than the full two-dimensional gap in the heading.

[The sampler](../../milestone04/close_pairs.py) keeps the original simulator, scene seed, 100/150/200/200 count mixture and two hotspot ellipses. All four continuations use training indices 153600–204799, immediately after C's last scene. Half of H/I/J spectra agree exactly with G. In the other half, four sites per spectrum are modified inside the hotspots. Each independently becomes

- a **late split** with probability 1/2, reaching 25–35% of each peak's own displacement at half time,
- an **early split** with probability 1/4, reaching 65–75%,
- a **bright single** with probability 1/4, stationary or moving, with amplitude drawn as the sum of two peaks. Its potential partner remains an unrelated background peak.

For a pair, the starts coincide one quarter of the time. Otherwise the starting gap ranges from zero to half a linewidth. The two directions are approximately opposite with up to 0.6 radians of jitter. Each peak's largest displacement component ranges independently from 0.55 to 1.25 axis linewidths. This gives many examples without fixing the length, angle, speed or starting gap. Quadratic bends remain the training family. Sine bends remain a test.

[Counts from all training scenes](../../outputs/04_overlap/m04-overlap-512-v1/timing/training_mix.json) use a common geometric definition. Both starts lie inside hotspots, their gap is at most 0.25 linewidth, and their final separation is at least two linewidths. For a late event the gap halfway through is at most 35% of the final gap. An early event requires at least 65%. Distances are Euclidean after dividing each frequency axis by its linewidth.

| Stream of 51,200 spectra | Late pairs | Spectra with a late pair | Early pairs |
|---|---:|---:|---:|
| Original C | 486 | 484 | 993 |
| Fresh ordinary G | 551 | 549 | 987 |
| Fresh enriched H, I, J | 14,086 | 11,432 | 8,561 |

The sampler planted 51,069 sites with a late motion profile. The geometric count is lower because many pairs start farther apart or travel less than the thresholds above. Both fresh streams contain 8,291,650 targets. G and H share the same peak counts, noise and unaffected neighbors, allowing a controlled test of the mix.

## What is transferred?

The [query notation](../query-notation.md) uses N encoder tokens, K = 4 localization candidates per token and Q = 256 decoder pairs. The encoder has width 384 and 12 blocks. H below gives projected features.

```text
            patch / stride          H[N,256]           scores S[N,K]
M04C/G/H         8 / 8         →    [4096,256]    →    [4096,4]
M04I             4 / 4         →   [16384,256]    →   [16384,4]
M04J             8 / 4         →   [16384,256]    →   [16384,4]

S → global top Q → localization queries rᵢ (adjusted box [4])
                 → pair with learned content queries cᵢ [256] → paths [256,6,2]
```

M04J keeps C's learned patch filters and uses two pixels of padding on each side. M04I [fits the central 4 × 4 filters](../../milestone04/patches.py) to approximate those same 8 × 8 responses on 16 ordinary unlabeled training spectra. Ridge strength is 0.0001. Both use centers 2, 6, …, 510. They have four times as many tokens as C. Pairwise attention work in a given block grows roughly sixteenfold with the same window layout. Total time depends on hardware and kernels.

**Check epoch zero.** On the eight frozen hotspot validation spectra, [before any optimizer step](../../outputs/04_grid/continuation/epoch_zero.json), strict recall at 0.5 was 68.0% for C/G/H, 49.1% for I and 47.7% for J on CPU. The grid change has an initial cost. The full runs measure recovery after adaptation.

Each run adds 100 epochs × 512 spectra, with effective batch 16 and microbatch 1. AdamW uses 0.00005 for 50 epochs, then a cosine decay to 0.000005. Epoch zero is the transferred model. The selection rule remains ordinary strict hotspot recall, then loose recall, then lowest validation loss. Compare the last weights at equal exposure.

## What to watch

W&B project `nmr-peak-trajectories-m04`, group `m04-close-pairs-512-v1`. The two run names are `M04I-pairs-fit-p4-s4-k4-q256` and `M04J-pairs-overlap-p8-s4-k4-q256`. The optional controls are `M04G-more-p8-s8-k4-q256` and `M04H-pairs-p8-s8-k4-q256`. The [existing validation metrics](04_training.md#what-appears-in-wb) stay unchanged. `train/learning_rate` records the schedule.

[Pair validation](../../milestone04/pair_validation.py) uses 64 fresh quadratic backgrounds, indices 1024, 1026, …, 1150. Each has early, late and summed stationary variants. They share the other 198 peaks and noise. The first 256 backgrounds from the original study stay out of validation. We log the following every ten epochs, including 0 and 100.

| W&B curve | Interpretation at score ≥ 0.5 |
|---|---|
| `val/pair_late_both_strict` | Fraction of late pairs with both whole paths recovered |
| `val/pair_early_both_strict` | Same measure on the early version |
| `val/pair_late_two_starts` | Fraction with two distinct start matches |
| `val/pair_late_final_gap_ratio` | Median final gap along the true split divided by truth, conditional on two start matches |
| `val/single_two_starts` | Two start matches near a single bright peak, a warning for false splits |

The strict gate checks native x and y within 1.5 and 3 pixels at all six times. Match all targets globally, with distinct predictions for the pair. For the bright-single diagnostic only, duplicate its start before matching. A nearby background prediction can also trigger it. A ratio near one can hide swaps and is conditional on which starts were found. Use both-path recovery as the main measure, with the single control and ordinary precision and F1 beside it. One pair changes a 64-background rate by 1.56 points.

Both local queues save `comparison.png`, `pair_validation.png`, `comparison.json` and the [close-peak panels](04_training.md#automatic-close-peak-panels) in their printed batch directory. Combine completed batches at the same epoch with

```bash
uv run --project environments/gpu --locked --no-sync python -m milestone04.compare \
    outputs/04_grid/batch.XXXXXX outputs/04_grid/batch.YYYYYY \
    --output outputs/04_grid/continuation
```

### Reproduce the checks

These commands run on CPU. The template and replay commands use the [frozen M04 overlap inputs](04_overlapped-pairs.md) in `outputs/04_overlap/m04-overlap-512-v1/inputs/`.

```bash
export CUDA_VISIBLE_DEVICES=""
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_training_example
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_timing
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_continuation
```

After training, replace the batch path with the printed one. The following optional **full** follow-up uses the original C replay, writes a separate report and revisits six fixed early/late comparisons in `outputs/04_overlap/m04-overlap-512-v1/last/continuation/timing.png`. It also builds the PDF from the compact caches. These backgrounds motivated the experiment, so treat them as a follow-up on known cases. The new validation and ordinary benchmark curves provide additional checks.

```bash
export CUDA_VISIBLE_DEVICES=""
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_predict \
    outputs/04_grid/batch.XXXXXX/M04{I,J} --cases early late summed
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_report \
    --models M04C M04I M04J --cases early late summed \
    --output outputs/04_overlap/m04-overlap-512-v1/last/continuation
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_overlap_panels --continuation
```
