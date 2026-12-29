# Milestone 04 — running the grid and GRU comparisons

For the **one-slot comparison with M04I**, run `bash milestone04/train_single_slot.sh`. The [M04K guide](04_single-slot.md) describes the matched starting weights, run name, automatic reports and recovery.

For the **late-split continuation**, run `bash milestone04/train_harder.sh` from the repository root. See the [M04I and M04J run guide](04_timing-and-training.md) for the controls, Colab fallback, extra validation curves and resume instructions. The queues below reproduce the original A–D experiments.

Run from the repository root with the [GPU uv environment](../rfdetr-gpu-environment.md) and the [M02 starting weights and frozen benchmark](../../milestone04/configs/grid_emission_512.yaml). The [experiment plan](04_grid-and-emission.md) describes the comparisons. The [cost notes](04_compute-and-colab.md) explain the two queues.

## Automatic close-peak panels

Every completed training run writes `panels.pdf` and `panel_predictions.npz` in its own run directory. Open [M04I's example](../../outputs/04_grid/batch.EhdZXd/M04I/panels.pdf) to see the three columns. Each column gets a fresh global one-to-one assignment, so the colored curves can come from different queries.

1. The encoder's auxiliary trajectory estimate on all Q selected localization candidates. [The decoder uses the adjusted boxes](../query-notation.md#what-happens-to-the-six-encoder-keypoints).
2. The decoder's final paths on all Q query pairs. The scores above this plot follow the blue and orange curves.
3. The final paths remaining at score ≥ 0.5.

The [fixed list](../../demonstrations/m04_pair_examples.py) has 12 pages, 48 rows and 46 distinct spectra. It includes coincident starts, changing gaps, crossings, two speeds and single-peak controls. Each plot shows one projection. Strict recovery still requires matching x and y at all six times. Full matches take precedence over start-only matches. With two predictions, blue is the one with the lower projected endpoint in that plot. Slots and scores follow blue, orange order. These selected examples illustrate behavior. Use the independent benchmark for rates.

The [panel code](../../milestone04/panels.py) reads the original frozen inputs when available and can regenerate the selected examples from their seeds on a fresh checkout. Training adds 46 single-spectrum forward passes after evaluation. It uses the weights already in memory and needs no extra training. M04 and M03 use the final weights. M02 uses its selected checkpoint, resizes the standard 512 px examples to the configured resolution and regenerates extra input channels when paired. M02 head B has only the two decoder columns.

An M04 batch with at least two completed panel caches also gets a [side-by-side PDF](../../outputs/04_grid/batch.EhdZXd/panels.pdf) and a [long PNG](../../outputs/04_grid/batch.EhdZXd/panel.png) from the scored outputs. For continuations the comparison includes the parent C when its checkpoint is available. The [comparison script](../../milestone04/compare.py) can replay the parent once on CPU if necessary. CUDA and CPU calculations can differ near ties. Each run's cache records the inference device, input digest and checkpoint digest.

Smoke checks use only the first page. An intermediate pause or `--validation-only` defers the report until final evaluation. The Colab queue runs this evaluation on the host. A separate `--best` evaluation keeps its report in the run's `best_evaluation/` directory.

To replot a finished M04 run or compare older runs, use the CPU command below. Supply one directory for a stage comparison. With several runs the command also builds their comparison. The first call replays missing predictions. Later calls check the digests and can reuse the cache. Use `--rebuild` after changing inputs or weights.

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m milestone04.panels outputs/04_grid/batch.PfrNyv/M04C \
    outputs/04_grid/batch.EhdZXd/M04{I,J} \
    --output outputs/04_overlap/m04-overlap-512-v1/last/continuation
```

## Local queue

```bash
bash milestone04/train_batch.sh
```

The [local launcher](../../milestone04/train_batch.sh) runs M04A → M04B → M04C sequentially under a fresh `outputs/04_grid/batch.XXXXXX/` directory. Keep the printed path. Each run starts from the same verified M02 A-single epoch 195 with fresh AdamW and sees the same 51,200 hotspot spectra. W&B defaults to online with offline fallback on connection failure. Set `WANDB_MODE=offline` to avoid a connection attempt or `WANDB_MODE=disabled` to keep only local reports.

M04A has its own memory probe. B and C share a second probe before B starts. Two successful AdamW steps on 200-peak fixtures must fit at microbatch 2 or 1. If both sizes fail, the trainer retries with encoder activation checkpointing. The effective batch stays at 16. The probes discard their weights. If the dense pair still fails, move both to the same Colab VM with `bash milestone04/train_colab.sh --dense`. A's directory is independent.

For **one local variant**, e.g. C, use

```bash
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone04.train milestone04/configs/grid_emission_512.yaml --variant M04C
```

The [separate large-model launcher](../../milestone04/train_large.sh) runs D on the current machine. Use it only when that GPU has enough free memory. For a small CPU check use `CUDA_VISIBLE_DEVICES="" bash milestone04/train_batch.sh --smoke` or `CUDA_VISIBLE_DEVICES="" bash milestone04/train_large.sh --smoke`. These use two updates, one validation spectrum per layout and one example per held-out condition. Their scores only check execution. Smoke tracking is disabled unless `WANDB_MODE=offline` is explicit.

## Colab queue

```bash
bash milestone04/train_colab.sh --dry-run
bash milestone04/train_colab.sh
```

The first command verifies the package locally without allocating anything. **The second requests a new T4 GPU session using your Colab CLI account.** This may spend compute units. Choose another available accelerator with e.g. `--gpu L4`. The default model is M04D. Keep the local terminal running. This queue can run at the same time as A–C.

The [Colab helper](../../milestone04/colab.py) sends source files, acquisition settings, the uv lock, benchmark manifest, verified checkpoint and 16 validation inputs. The fresh package is about 163 MiB. The VM generates training scenes from seeds. Credentials stay on the local machine. The CLI streams progress to the terminal. It keeps remote W&B disabled and logs the returned history locally once the VM is released. Use `WANDB_MODE=offline` for offline logging here too.

The helper downloads a verified recovery checkpoint every 25 epochs by default, then the best and last model weights at completion. For D these transfers total about 8 GiB before encoding. Set `--backup-every 50` for fewer transfers and a longer recovery interval. Files come back in 32 MiB pieces under `outputs/04_grid/colab.XXXXXX/`. The helper stops its own session on exit. If the local process is killed, check `colab sessions` and release the printed session name with `colab stop -s NAME`. Local CPU evaluation uses the original frozen calibration, test and sine-bend splits after the VM stops.

To continue from the latest verified download, substitute the actual path in `bash milestone04/train_colab.sh --resume outputs/04_grid/colab.XXXXXX`. Include `--dense` again for the dense pair. If interrupted before the first backup, only a fresh start is available locally.

## What appears in W&B?

The project is `nmr-peak-trajectories-m04` and the group is `m04-grid-emission-512-v1`. Run names begin with the variant ID. Preview runs use `m04-preview`. The [logger](../../milestone04/run_logging.py) retains M03's [motion, capacity and training curves](03_wandb.md#epoch-curves). Each validation point pools the eight hotspot spectra with 200 peaks each.

| Validation metric | Strict | Loose |
|---|---|---|
| Precision | `val/hotspot_precision_strict` | `val/hotspot_precision_loose` |
| Recall | `val/hotspot_recall_strict` | `val/hotspot_recall_loose` |
| F1 | `val/hotspot_f1_strict` | `val/hotspot_f1_loose` |

**These six curves use score ≥ 0.5.** The extra `val/hotspot_recall_strict_top200` rematches the 200 highest-confidence paths regardless of score. It uses the known scene count to diagnose ranking. Checkpoint selection still maximizes scored strict hotspot recall, then loose recall, then lower validation loss. The final held-out comparison uses epoch 100.

[Scoring](../../milestone04/metrics.py) assigns predicted and true paths one-to-one over each whole spectrum. All six positions must pass the gate. Strict allows (1.5, 3) native pixels in (x, y), loose allows (3, 6). A matched prediction takes its target's region. An unmatched prediction counts as a hotspot false positive if its first position falls inside either original ellipse. This handles peaks near boundaries and counts duplicates. We reconstruct the ellipses from the original seed and check target membership against the frozen mask.

Pool the counts across spectra before computing `precision = TP / (TP + FP)`, `recall = TP / (TP + FN)` and `F1 = 2 TP / (2 TP + FP + FN)`. With no predictions, precision is undefined and omitted from W&B. F1 is zero if there are targets. The existing `val/strict_fp_per_spectrum` and `val/loose_fp_per_spectrum` still cover the entire spectrum.

For orientation, replaying the **M03B epoch-100 CPU predictions** with these rules gives the following values at score ≥ 0.5.

| Validation gate | Hotspot precision | Hotspot recall | Hotspot F1 |
|---|---:|---:|---:|
| Strict | 55.19% | 42.66% | 48.12% |
| Loose | 90.90% | 70.35% | 79.32% |

Strict matched 436 of 1,022 targets with 354 false positives inside the ellipses. Strict recall at 200 was 46.58%. The [first CPU check](04_compute-and-colab.md#reproduce-the-cpu-checks) reproduces these numbers from the [M03B CPU cache](03_results.md#reproduce-the-cpu-comparison). CPU and GPU predictions can differ slightly.

## Outputs and recovery

A run such as `outputs/04_grid/batch.XXXXXX/M04B/` contains `history.json`, `run.json`, `logging.json`, `best.pt` and `last.pt`. Whole-spectrum precision, recall and F1 use the plain keys in each validation and held-out gate. The hotspot subset uses `inside_precision`, `inside_recall` and `inside_f1`. The held-out `evaluation.json` includes fixed-score, all-query, top-200 and calibrated results. The W&B summary uses separate strict and loose thresholds calibrated at 0.5 false positives per entire hotspot spectrum. Look at achieved false positives on test and shifted alongside precision and F1.

Local training saves a rolling `resume.pt` every ten epochs before completion. It includes the model, best weights, AdamW state, scaler, PyTorch random states and history. `--until-epoch 25` pauses at a chosen epoch. Resume a single interrupted run with the same variant, batch directory and config. Here and below replace the example batch paths with the actual printed paths.

```bash
uv run --project environments/gpu --locked --no-sync --with wandb==0.28.2 \
    python -m milestone04.train milestone04/configs/grid_emission_512.yaml \
    --variant M04B --batch-dir outputs/04_grid/batch.XXXXXX --resume
```

If the last weights are already saved, score them locally without training. Add `--best` to replay the validation-selected weights under the run's `best_evaluation/` subdirectory. The [comparison command](../../milestone04/compare.py) combines batches into one six-panel precision, recall and F1 figure. It requires the same config, mode and completed epoch.

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m milestone04.evaluate outputs/04_grid/batch.XXXXXX/M04B
uv run --project environments/gpu --locked --no-sync python -m milestone04.compare \
    outputs/04_grid/batch.XXXXXX outputs/04_grid/colab.YYYYYY --output outputs/04_grid/comparison
```
