# M04K — does one localization candidate suffice at stride 4?

**Completed.** Use [M04K](../../outputs/04_grid/batch.l1xAzR/M04K/last.pt) as the simple baseline. [M04I](../../outputs/04_grid/batch.EhdZXd/M04I/last.pt) retains a small advantage in ordinary F1. See the [milestone recap](04_results.md), [C/I/K examples](../../outputs/04_grid/batch.l1xAzR/panels.pdf) and [validation curves](../../outputs/04_grid/batch.l1xAzR/pair_validation.png).

To reproduce the training, use the [M04K launcher](../../milestone04/train_single_slot.sh) from the repository root.

```bash
bash milestone04/train_single_slot.sh
```

Save the printed `outputs/04_grid/batch.XXXXXX/` path. W&B uses **M04K-pairs-fit-p4-s4-k1-q256** in the same `nmr-peak-trajectories-m04` project and `m04-close-pairs-512-v1` group as [M04I](../../outputs/04_grid/batch.EhdZXd/M04I/run.json). The metrics and score thresholds are unchanged.

## What changes?

M04I rarely selected the other three slots after training. The [frozen-model test](04_fine-grid-results.md#how-many-candidates-need-to-compete) restricted the ranking to slot 0. M04K asks whether those extra projections and scores help **during continuation training**.

Using the [query notation](../query-notation.md), N counts encoder tokens, K counts localization candidates per token, and Q counts decoder pairs. The feature width is 256. Shapes omit the batch dimension.

```text
             patch / stride     H [N,256]           scores S [N,K]       NK
M04I            4 / 4       →   [16384,256]    →    [16384,4]       65,536
M04K            4 / 4       →   [16384,256]    →    [16384,1]       16,384

S → global top Q → selected features → localization queries r [256,4]
H + learned content queries c [256,256] + r → decoder → paths [256,6,2]
```

Both runs start independently from [M04C epoch 100](../../outputs/04_grid/batch.PfrNyv/M04C/last.pt). The [model builder](../../milestone04/model.py) loads the full parent strictly, keeps the learned projection and classifier of slot 0, and removes slots 1–3 before creating the optimizer. Every localization query in K comes from a distinct encoder token. The same 4 × 4 filter fit, spatial priors, loss and decoder apply. The earlier M04C training used all four slots, so K tests removing them at the grid change. A full single-slot training history is a separate question.

The [M04K config](../../milestone04/configs/single_slot_512.yaml) pins the digest of the [common settings](../../milestone04/configs/continuation_512.yaml). It declares just the K variant. This keeps the resume files of G–J valid. K reuses I's [enriched training stream](04_timing-and-training.md#which-scenes-change) exactly, including indices 153600–204799, the ordinary half, early and late splits, and bright singles. It runs 100 epochs × 512 spectra, with a fresh AdamW optimizer, effective batch 16 and microbatch 1. The learning rate is 0.00005 for 50 epochs, then decays to 0.000005. The local memory probe uses only K, with encoder activation checkpointing as in the completed I run.

The [CPU budget check](../../demonstrations/04_conv_budget.py) verifies tensor-for-tensor equality of K and I after removing the three slots at epoch zero. It counts 29,525,918 parameters for K versus 29,724,836 for I. The 75% drop in candidate count saves only **0.22%** of counted forward arithmetic. Both still apply the transformer to all 16,384 tokens. See the [convolutional alternatives](04_convolutional-encoders.md).

## How to judge the result

Compare the final epoch at equal exposure. The queue includes I in the validation curves and the [automatic close-peak panels](04_training.md#automatic-close-peak-panels) when its saved run is available. The comparison panels also include C for context. Each run's own panel shows encoder estimates, decoded paths and the effect of scoring.

| Final checkpoint at score ≥ 0.5 | M04I | M04K |
|---|---:|---:|
| Strict hotspot F1 on 200-peak quadratic / sine spectra | 85.09% / 84.86% | 84.54% / 84.13% |
| Both strict late paths on 64 validation backgrounds | 15 | 15 |
| Both strict early paths on the same backgrounds | 44 | 46 |
| Two starts on 64 bright singles | 7 | 12 |

One pair moves the validation rate by 1.56 points. See the [larger comparison](04_results.md) on 256 separate backgrounds before interpreting a few changed cases. The [saved evaluation](../../outputs/04_grid/batch.l1xAzR/M04K/evaluation.json) also includes precision, recall and all-Q recall. One seed cannot resolve small training differences.

### Recovery and optional checks

For a quick CPU check use `CUDA_VISIBLE_DEVICES="" bash milestone04/train_single_slot.sh --smoke`. This checks two updates, short evaluation and the first panel page. Smoke runs use their own W&B preview settings with online logging disabled.

To resume a real run, use its existing directory in place of the example below. The rolling checkpoint is saved every five epochs. Rebuild the comparison after a direct resume.

```bash
batch=outputs/04_grid/batch.XXXXXX
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone04.train milestone04/configs/single_slot_512.yaml \
    --variant M04K --batch-dir "$batch" --resume
uv run --project environments/gpu --locked --no-sync python -m milestone04.compare \
    "$batch" --reference-run outputs/04_grid/batch.EhdZXd/M04I
```

For the optional full pair replay, reuse the existing I results and the frozen M04 inputs. This is a separate CPU job. Use the actual batch directory for `$batch`.

```bash
export CUDA_VISIBLE_DEVICES=""
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_predict \
    outputs/04_grid/batch.EhdZXd/M04I "$batch/M04K" --cases early late summed
uv run --project environments/gpu --locked --no-sync python -m milestone04.overlap_report \
    --models M04I M04K --cases early late summed --output "$batch/overlap"
```

The paired report includes K − I. For ordinary F1 by spectrum, include `"$batch/M04K"` with the other directories after `--extra` in the [grid reporting command](04_fine-grid-results.md#reproduce-the-grid-checks).
