# Which budget should a CNN match?

The [small CNNs](04_convolutional-encoders.md) ask how much can be achieved cheaply at stride 4. Their flat and partial U-Net versions compare **where to put two residual blocks** for almost the same forward cost. A win for either over the other says little about a CNN versus a transformer at equal resources.

For an architecture comparison, I would start with **equal parameters and equal counted training work per spectrum**, as close as we can get under a shared memory limit. Also keep a cheaper parameter-matched CNN. The second comparison tests whether spending more arithmetic on fine features actually buys us better trajectories.

## What can be matched?

These are [CPU measurements](../../demonstrations/04_matched_budgets.py) of the complete detector on one 512 × 512 spectrum with 200 targets. Each model reached the six-point loss with finite gradients. No weights were updated. The CNN rows describe possible experiments.

| Detector | Parameters, M | Forward GFLOPs | Training GFLOPs | Estimated state, MiB | Saved on CPU, MiB |
|---|---:|---:|---:|---:|---:|
| [M04K transformer](../../outputs/04_grid/conv_review/matches/M04K_checkpointed.json) | 29.526 | 2,930 | 12,733 | 451 | 910 |
| [Small partial U-Net](../../outputs/04_grid/conv_review/matches/small_checkpointed.json) | 7.272 | 36 | 123 | 111 | 303 |
| [Match parameters by widening](../../outputs/04_grid/conv_review/matches/parameter_checkpointed.json) | 29.523 | 427 | 1,662 | 450 | 512 |
| [Match forward work by widening](../../outputs/04_grid/conv_review/matches/forward_checkpointed.json) | 174.295 | 2,934 | 11,542 | 2,660 | 941 |
| [Match parameters and forward work](../../outputs/04_grid/conv_review/matches/joint_checkpointed.json) | 29.462 | 2,935 | 11,717 | 450 | 1,327 |
| [Match parameters and training work](../../outputs/04_grid/conv_review/matches/training_checkpointed.json) | 29.528 | 3,201 | 12,741 | 451 | 2,142 |

The [M04K reference](04_single-slot.md) has 23.162M backbone parameters. The small partial U-Net has 0.907M. The other 6.364M are shared by design. Nearly **74% of M04K's forward arithmetic** comes from the two matrix products inside encoder attention alone. Nine blocks operate on four windows of 4,097 tokens each, including a class token per window. Three blocks combine them into a sequence of 16,388. The class tokens leave before the detector. A convolution applies its weights at each output location. Attention also compares locations to each other. Matching weights therefore leaves a large gap in arithmetic.

In the diagram each stage gives channels × residual blocks at that stride. Every CNN keeps the [direct input connection and stride-4 fusion](04_convolutional-encoders.md#a-partial-u-net-for-the-512--512-detector) and the extra residual block after fusion.

```text
                               stride 1     stride 2     stride 4     stride 8      return
Small                              ·       →  32 ×  1  →   64 × 2  →   128 × 2  →  stride 4
Match parameters                   ·       → 176 ×  1  →  320 × 2  →   656 × 2  →  stride 4
Match forward by width             ·       → 440 ×  1  →  880 × 2  →  1760 × 2  →  stride 4
Match parameters + forward         ·       → 320 × 12  →   64 × 2  →   128 × 2  →  stride 4
Match parameters + training     192 × 5    → 240 ×  9  →  272 × 2  →   384 × 2  →  stride 4

Every detector    H [16384,256]  →  scores S [16384,1]  →  top 256  →  adjusted boxes r [256,4]
                  H + learned content c [256,256] + r    →  decoder  →  paths [256,6,2]
```

With [N = 16,384, K = 1 and Q = 256](../query-notation.md), using stride 1 or 2 **inside** a CNN does not create extra localization candidates. Moving blocks to finer maps increases the work done by each weight. The last two designs also change depth, spatial support and feature widths. They demonstrate feasible arithmetic budgets, with no evidence yet about which shape is best.

## Why measure memory separately?

**Estimated state** counts 16 bytes per trainable parameter for FP32 weights, gradients and two AdamW moments. **Saved on CPU** counts distinct non-parameter storage held by tensors saved for backward at the end of the FP32 forward pass. It excludes later temporary workspaces and says nothing directly about peak GPU allocation in mixed precision.

The parameter-matched CNN illustrates the trade. [Turning off residual checkpointing](../../outputs/04_grid/conv_review/matches/parameter.json) changes saved storage from about 512 to 1,134 MiB and reduces training arithmetic from 1,662 to 1,281 GFLOPs. The network has exactly the same weights and forward operations either way.

M04K's [actual CUDA probe](../../outputs/04_grid/batch.l1xAzR/probe_M04K.json) peaked at 1,708 MiB **reserved**, against a 2,026 MiB working limit based on free memory at launch. Its [first epoch](../../outputs/04_grid/batch.l1xAzR/M04K/history.json) recorded 1,544 MiB reserved during training. These numbers come from different phases. The launch limit can change on the 12 GB card. The 174M-parameter CNN would exceed that particular working limit on estimated state alone.

For a hardware comparison use the same available VRAM cap, device, precision, optimizer, microbatch of 1 and effective batch of 16. Measure peak allocated and reserved memory after optimizer state exists, including validation, plus spectra per second and wall time to a fixed validation quality. Use the best checkpointing strategy that fits for each model and recount the training work if it changes. Filling unused memory has no inherent benefit.

## How to compare accuracy

The existing M04K inherits a trained transformer from M04C. A randomly initialized CNN replacing that backbone has a learning disadvantage. Even the inherited heads may be better adapted to the transformer's features. For a clean architecture test start both models fresh, with identical initial shared heads and decoder, or give both comparable pretraining and count it. Keep scenes, optimizer update count, loss, grid and [query assignment](../query-notation.md) fixed. Allow the same validation tuning budget for each architecture.

Use strict hotspot F1, recovery of **both** late paths and false splitting of bright singles together. Report equal-exposure results, then the quality reached for equal wall time under the memory cap. Repeat close comparisons across seeds. An equal number of parameters controls model size, while different architectures still have different inductive biases.

## Reproduce the counts

From the repository root with the pinned environment and [M04C checkpoint](../../outputs/04_grid/batch.PfrNyv/M04C/last.pt) available, run

```bash
export CUDA_VISIBLE_DEVICES=""
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_matched_budgets
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_matched_budgets \
    --models parameter --no-checkpointing
```

Training work includes forward, loss, backward and recomputation. Each transformer block or residual block uses activation checkpointing in the main table. PyTorch's FLOP counter counts convolutions, matrix products and attention, including the flash-attention backward formula. A multiply-add counts as two operations. The count excludes data generation, optimizer steps and many pointwise, interpolation and sampling operations. The [earlier M04B–D budget](04_compute-and-colab.md) used math attention without checkpointing. Use the same probe for all rows in a new comparison.
