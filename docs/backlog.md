# Research backlog

Open experiments for future milestones. When an experiment runs, link its results here and record which question remains open.

## First priority · Does score rank matter for decoder content?

**Proposed for Milestone 05.** Can a selected candidate's own features replace learned content? If we use both, does it still help to assign learned embeddings by score rank?

In the [frozen M03A experiment](milestones/03_query-assignment.md#does-a-trained-m03a-use-rank), strict hotspot recall at score ≥ 0.5 was 41.0% with ranked content, 40.8% after shuffling within groups of 32 ranks and 28.1% after shuffling globally. The trained model uses coarse rank. Whether training can compensate for random assignment is a separate question. M03D tests that with one slot per token. Here we want to test it with M03B's four slots.

### Information flow

Use the [query notation](query-notation.md). M03B has $N=1024$ tokens, $K=4$ slots per token, $Q=256$ decoder pairs and feature width $D=256$. Let $i$ index the selected candidates in descending score order.

```text
Patch states x [N,D] → slot features h [N,K,D] → scores s [N,K]
                              │                       │
                              └──── gather by Top-Q(s) ┘
                                        ↓
                            selected features H [Q,D]
                                ├→ adjusted boxes → references r [Q,4]
                                ├→ six auxiliary keypoints [Q,6,2]
                                └→ shared projection W → input content z [Q,D]

Learned embeddings c [Q,D] and/or z [Q,D] → content u [Q,D]
                                            (u[i], r[i]) → decoder
```

The [decoder in the pinned version](query-notation.md#what-happens-to-the-six-encoder-keypoints) uses the four box coordinates. Conditioning it on the initial six points would introduce a separate model change.

### Five variants

| Variant | Initial content u[i] | What it tests |
|---|---|---|
| Ranked learned | `c[i]` | M03B control |
| Random learned | `c[π(i)]` | Can the decoder adapt without a stable content-to-rank assignment? |
| Input-dependent | `z[i]` | Can the selected feature replace learned content? |
| Hybrid ranked | `z[i] + c[i]` | Does ranked content add value to the selected feature? |
| Hybrid random | `z[i] + c[π(i)]` | Does the hybrid benefit depend on rank? |

Draw a fresh permutation π without replacement per training spectrum. Keep each feature attached to its own reference. Shuffling whole decoder pairs would preserve the association we want to test. As in M03D, move the learned keypoint embeddings with the learned content. Keep the rank-specific box adjustment fixed, so rank can still enter through localization.

### How to compare

1. Replay frozen M03B with ranked, within-block shuffled and globally shuffled content. Verify identical selected candidates and initial coordinates. This measures immediate reliance on rank.
2. Train the five variants on the same scenes with equal update budgets. For a controlled first comparison, freeze the M03B encoder, proposal heads and reference adjustments. Train the decoder and content components. Repeat randomized evaluations with several fixed permutation seeds.
3. Compare strict hotspot recall, recall at the calibrated false-positive budget, same-token duplicates and displacement error on common moving starts. Report moving start recall and invented stationary travel alongside the errors.

The key comparison is **hybrid ranked versus hybrid random**. If the learned-only rank advantage disappears in the hybrid pair, the selected features may already provide the information that rank supplied.
