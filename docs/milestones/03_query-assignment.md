# Milestone 03 — how much does the content query depend on rank?

Run M03D from the repository root with the usual [GPU environment](../rfdetr-gpu-environment.md). The [launcher](../../milestone03/train_random_content.sh) starts one training and creates a fresh directory under `outputs/03_hotspots/batch.*/M03D/`.

```bash
bash milestone03/train_random_content.sh
```

Add `--smoke` for one CPU optimizer update and a small frozen evaluation. Use `WANDB_MODE=offline` to skip the online connection. See the [W&B guide](03_wandb.md).

## What M03D changes

Using the [query notation](../query-notation.md), M03A pairs the localization query at rank $i$ with content query $c_i$. M03D uses

$$
q_i(x) = (c_{\pi_x(i)}, r_i(x)).
$$

Each training spectrum gets an independent permutation of the 256 learned content queries, sampled without replacement. A private random generator keeps the other training randomness separate. During evaluation the input array supplies a reproducible seed so reordering or repeating validation spectra leaves their permutations unchanged. Use [the evaluation entry point](../../milestone03/evaluation.py) for this convention when reloading a checkpoint.

The [decoder hook](../../milestone03/model.py) moves the six keypoint **embeddings** with their content query. The selected token order, learned box adjustment at rank $i$ and six initial keypoint **coordinates** stay fixed. Rank information can still enter through that box adjustment.

The [M03D config](../../milestone03/configs/random_content_512.yaml) repeats M03A's Milestone 02 epoch-195 starting checkpoint, fresh AdamW, 51,200 hotspot training scenes and keypoint weight 2.0. It keeps $N=1024$, $K=1$, $Q=256$, with two spectra per forward pass if memory permits and 16 spectra per update. It caps the memory probe at M03A's observed microbatch size.

## Does a trained M03A use rank?

**Frozen weights, no adaptation.** I replayed A's epoch-100 checkpoint on 32 test spectra with 200 peaks each. The two shuffle rows average four independent permutation seeds. Every selected proposal box stayed identical. These are CPU measurements of M03A. M03D will show whether training can adapt.

| Pairing | Strict at score ≥ 0.5 | Strict, all queries | Loose at score ≥ 0.5 |
|---|---:|---:|---:|
| Original rank | 41.0% | 42.1% | 75.7% |
| Shuffle within each group of 32 ranks | 40.8% | 41.9% | 75.7% |
| Shuffle across all 256 | 28.1% | 30.2% | 61.3% |

The same strict pattern appears on validation (39.3%, 39.3%, 28.2%) and sine bends (40.2%, 39.8%, 28.3%). Coarse rank matters. The exact order among neighbors looks less important. The starting checkpoint has already learned a ranked assignment, so compare M03D's adaptation curve with M03A through epoch 100.

## What about cloning?

The [M03E and M03F batch](03_shared-localization.md) tests this against B with four learned scores and ranked content. The checks below explain why a single repeated score could be misleading.

Randomizing content and allocating more than one decoder pair to a token answer different questions. A single high score can indicate a strong isolated peak. With four equal copies for **every** token before global selection, 256 places can go to only 64 tokens in the absence of ties between tokens. A penalty for later copies sets a tradeoff between unique locations and repeated attempts.

There is a useful signal in the raw encoder scores. The top 64 localization candidates of A came from patches accounting for 301 of the 420 source tokens where B recovered at least two distinct scored paths on the CPU test replay. Yet only 686 of those 2,048 patches contained two or more target box centers. Source tokens can predict outside their own patch. Both counts are proxies.

In a preliminary diagnostic I kept A's first 224 localization queries and repeated its first 32 once each with adjacent learned content queries. All 1,024 sibling pairs across the test set predicted paths within the strict tolerance of each other. Only seven pairs matched two distinct targets at the strict gate. The experiment also displaced 32 original queries. A fair comparison with B keeps B's learned allocation rule.

[Assignment plot](../../outputs/03_hotspots/batch.vx5hPO/analysis/query_assignment/assignment.png) · [Measurements](../../outputs/03_hotspots/batch.vx5hPO/analysis/query_assignment/assignment.json)

To reproduce the [CPU replay](../../demonstrations/03_query_assignment.py) from the repository root, run

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m demonstrations.03_query_assignment outputs/03_hotspots/batch.vx5hPO
```
