# Milestone 04 compute and Colab notes

The [experiment plan](04_grid-and-emission.md) keeps the number of decoder pairs fixed. Quadrupling the token count costs about **5.1×** as much arithmetic in the current design. Attention also has more token pairs to process. Making the patches smaller at the same stride saves only 0.36% of the counted training work.

## How close is the match?

The [CPU budget probe](../../demonstrations/04_encoder_budget.py) builds disposable models from the verified M02 checkpoint. Each sees the same 200-peak fixture. Counts use PyTorch's FLOP counter and math attention for one spectrum. The training column includes forward, loss and backward. It excludes the optimizer step, data generation, transfers and any recomputation for activation checkpointing.

| Model | Parameters, M | Forward GFLOPs | Training GFLOPs | Relative to M03B | FP32 state, MiB |
|---|---:|---:|---:|---:|---:|
| M03B parallel | 30.00 | 66.26 | 198.19 | 1.00× | 458 |
| M04A GRU | 30.18 | 67.74 | 202.52 | 1.02× | 461 |
| M04B overlap | 30.00 | 337.66 | 1,010.57 | 5.10× | 458 |
| M04C small | 29.78 | 335.85 | 1,006.95 | 5.08× | 454 |
| M04D large | 151.57 | 337.38 | 1,010.93 | 5.10× | 2,313 |
| M04E large + GRU, optional | 151.75 | 338.85 | 1,015.26 | 5.12× | 2,316 |
| M04F small + GRU, optional | 29.96 | 341.75 | 1,024.26 | 5.17× | 457 |

Doubling width alone to 768 with 12 blocks gave 620.29 training GFLOPs (3.13×). At 20 blocks, D is within 0.04% of B. The four main runs together cost about **16.3 M03B runs** at equal exposure by this measure. GPU throughput and peak memory still need measurement. A has four sequential GRU steps. D has five times as many parameters for AdamW to update.

The last column estimates 16 bytes per parameter for weights, gradients and two AdamW moments. Activations, buffers, workspaces and allocator overhead are extra. The [first M03 batch](../../outputs/03_hotspots/batch.vx5hPO/batch_probe.json) and [shared-localization batch](../../outputs/03_hotspots/batch.dEObaA/batch_probe.json) each had a 2,026 MiB working limit from free memory at launch. D's state alone exceeds that historical limit. The limit can change on the 12 GB card.

## Starting weights

**M04A.** Keep M03B's four normalized slot features. Feed each through a shared 256 → 128 GRU cell and add a 128 → 256 linear readout back to that feature. A zero readout preserves M03B's starting predictions and adds 181,248 parameters including the GRU. The readout gets a gradient on the first backward pass. Check that the GRU gets gradients after the first successful optimizer update.

**M04B and M04C.** B uses stride 8 and 4 px padding around the learned 16 × 16 convolution. C uses a fitted 8 × 8 convolution with the original bias, stride 8 and no padding. Both interpolate the position grid to 64 × 64 with centers at 4, 12, …, 508 px. Keep M03B's 2 × 2 window partition for local layers and its global layers.

**M04B0, optional.** The `center_only` control starts B with C's fitted kernel and zeros in the trainable outer border. On the fixture it chose the same 256 candidates as C and its output trajectories agreed within 0.001 native pixels. Reserve `M04B0-overlap-fit-p16-s8-k4-q256` for this control.

**M04D.** Widen 384 → 768 with 12 heads of width 64. Duplicate embeddings and heads, use block-diagonal copies of the linear weights and split the projector's incoming weights 5/8 and 3/8 between the copies. This preserves their sum and gives the two copies different gradients.

```text
M03B   [3 blocks] × 4   → stages 3, 6, 9, 12    → 4 × 384 channels → H[1024, 256]
M04D   [3 + 2   ] × 4   → stages 5, 10, 15, 20  → 4 × 768 channels → H[1024, 256]
```

Start the two added blocks in each stage as identities by zeroing their residual scales. Use global attention in blocks 3, 5, 8, 10, 13 and 15 (zero-based), and 2 × 2 windows elsewhere. The CPU check matched M03B's 256 selected token/slot pairs in order and its paths within 0.001 native pixels. It also checked that the duplicated patch weights receive different gradients and that the first new block's residual scales have a gradient.

## What changes before training?

The [patch transfer probe](../../demonstrations/04_patch_start.py) uses eight 200-peak hotspot validation spectra with 1,022 targets inside hotspots. Match the top 200 over the whole scene before counting those targets. The score column uses the original 0.5 cutoff. These are exploratory CPU results before any M04 training.

| Starting model | Strict hits at 200 | Strict recall at 200 | Strict recall at score ≥ 0.5 | Loose proposal coverage |
|---|---:|---:|---:|---:|
| M03B at epoch zero | 365 | 35.71% | 34.83% | 73.58% |
| M04B, full 16 × 16 with overlap | 468 | 45.79% | 45.40% | 92.17% |
| 8 × 8, central crop | 146 | 14.29% | 7.24% | 90.12% |
| 8 × 8, sum each 2 × 2 block | 264 | 25.83% | 23.97% | 92.56% |
| M04C, fitted 8 × 8 | 463 | 45.30% | 43.93% | 92.37% |
| 8 × 8, stronger regularization | 442 | 43.25% | 42.27% | 91.49% |
| Trained M03B, epoch 100 | 476 | 46.58% | 42.66% | 91.78% |
| Same trained weights with overlap | 481 | 47.06% | 42.86% | 90.70% |

**How to fit C.** Use the first 16 spectra of the existing M03 training stream, with no labels. At each of the 4,096 positions, let `x[64]` be the central 8 × 8 pixels and `y[256]` the full 16 × 16 patch. Use ridge regression to predict `y` from `x`, then compose that linear map with the learned 16 × 16 filters. The result is a single 8 × 8 convolution with the old bias. No reconstruction step runs during training or inference.

Use `λ = 0.0001 × mean(diag(XᵀX))` with one row per patch in `X`. On the next 16 training spectra this gave 42.8% relative RMS error in the original convolution response before bias, compared with 76.7% for cropping. The filter norm is 8.02× the original. Rounding just the weights to fp16 added an error of 0.07% of the original response norm. Check the actual mixed-precision gradients on the assigned GPU. The stronger coefficient 0.01 gives 44.7% response error and 1.47× the original norm. Record a change of coefficient as a different initialization.

**Count the same targets.** The overlap and fitted models share 374 strict hits at 200. B alone recovers 94 and C alone 89. M04B0 reproduces C's target set. With the trained M03B weights the overlap change gains 147 and loses 142, with gains in four of eight spectra. The small net difference gives little evidence for switching a trained model's stride at inference.

### Dense border handling

The [grid probe](../../demonstrations/04_grid_probe.py) found **252 of 4,096** dense positions with zero priors under RF-DETR's normalized (0.01, 0.99) cutoff. This removes the entire outer ring. The trainer and the probes share [a single-scale version](../../milestone04/patches.py) which keeps every valid center and masks padding. The [CPU tests](../../tests/test_milestone04_probes.py) check all 4,096 centers and exact agreement with RF-DETR on the 32 × 32 grid including padding. M03 retains its original priors.

## Local and Colab queues

1. **Local** — M04A first. Probe M04B and M04C as a pair, independently of A. Run them sequentially on the same GPU if both fit. If either fails, move the pair to Colab. Keep all other attention settings fixed. A 4 × 4 window partition lowered B's forward count to 295.14 GFLOPs. Changing it needs a separate comparison.
2. **Colab** — start with M04D, which has the largest persistent state. Use a named CLI session and check the assigned GPU and free VRAM. The `--high-mem` option concerns host RAM. Use the same code, pinned [GPU environment](../../environments/gpu/pyproject.toml), fp16 training and microbatch as locally. If local and remote timings matter, benchmark the same model on both hosts.
3. **Per-host check** — follow the [M03 memory probe](../../milestone03/training.py) with disposable models and two successful AdamW steps on 200-peak scenes. Start at microbatch 2, then try 1 with accumulation to 16. Use a fresh free-memory reading per host. Try activation checkpointing if needed and record its use. Time one complete epoch including validation before estimating the job length.

### Colab handoff

The [run guide](04_training.md#colab-queue) gives the commands and backup options. The [launcher](../../milestone04/colab.py) creates a named session, uploads the [verified package](../../milestone04/transfer.py) and runs training with `colab exec --timeout 0`. The installed CLI's default 30 seconds without output is shorter than M03B's typical epoch.

The 162.6 MiB input package includes the starting checkpoint and just the 16 validation scenes from the 1.8 GiB evaluation cache. The VM generates training scenes from seeds. W&B stays disabled remotely. The launcher downloads a resumable state after each block of 25 epochs by default, then the best and last weights at completion. A single M04D FP32 weight file is about 578 MiB. Checkpoints travel in chunks with a digest check before replacement.

After releasing the VM, the local process replays the epoch curves to W&B and [evaluates](../../milestone04/evaluate.py) the last checkpoint on CPU using the original calibration, test and sine-bend splits. Local A–C use their training device for this step. For close comparisons, replay all checkpoints on the same device.

## Reproduce the CPU checks

From the repository root with the [M03B replay cache](03_results.md#reproduce-the-cpu-comparison) and M02 checkpoint available, run

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m demonstrations.04_grid_probe outputs/03_hotspots/batch.vx5hPO
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m demonstrations.04_encoder_budget
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m demonstrations.04_patch_start outputs/03_hotspots/batch.vx5hPO
```

The first command prints M03B's hotspot precision, recall and F1 at score ≥ 0.5, then occupancy, top-200 recall and window counts. The second saves [the measured costs and initialization differences](../../outputs/04_grid/encoder_budget.json). The third saves [the patch transfer comparison](../../outputs/04_grid/patch_start.json). All run on CPU without optimizer updates.
