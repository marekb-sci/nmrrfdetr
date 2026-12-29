# Localization candidates and content queries

For an input spectrum $x$, write the initial decoder query at rank $i$ as

$$
q_i(x) = (c_i, r_i(x)), \qquad i = 1, \ldots, Q.
$$

- The **content query** $c_i$ is a learned embedding (`query_feat[i]`). It starts with the same value for every spectrum.
- The **localization query** $r_i(x)$ is the spatial reference the decoder uses. In our pinned RF-DETR this is a selected box with a learned adjustment (`refpoint_embed[i]`).

The pair represents two inputs to the decoder. The content embedding and spatial reference enter separately.

### What happens to the six encoder keypoints?

The [proposal code](../milestone03/model.py) also passes a detached six-point trajectory estimate to the decoder as `init_kp_ref_xy`. In [the pinned decoder](https://github.com/roboflow/rf-detr/blob/b7c1d72626e8786ef02cc2fd28b4a7526baf0134/src/rfdetr/models/transformer.py#L1087) the argument must be present. Its values are unused. The decoder builds its spatial references from the adjusted boxes, with separate learned keypoint embeddings. The encoder paths still receive supervision and can shape the shared features during training.

The [M04 frozen-model check](../milestone04/grid_probe.py) sets just this argument to zero and checks exact equality of the final scores and paths. Keep this check when changing RF-DETR versions. In particular, the first column of an individual run's panel is an **auxiliary prediction**. Comparing it with the decoder indicates how well each head predicts the trajectory.

## From patches to decoder queries

Each of $N$ encoder tokens produces $K$ **localization candidates**, one per proposal slot. Each slot applies its own learned projection and classifier to the token. All $NK$ candidates compete in one global ranking. The model predicts boxes and keypoints for the top $Q$ candidates, then pairs the candidate ranked $i$ with $c_i$. The source patch for that embedding can change from spectrum to spectrum.

In [Milestone 03](../milestone03/configs/hotspots_512.yaml), the grid stays at $32 \times 32$, so $N = 1{,}024$.

| Run | Slots per token $K$ | Candidates $NK$ | Decoder pairs $Q$ |
|---|---:|---:|---:|
| M03A | 1 | 1,024 | 256 |
| M03B | 4 | 4,096 | 256 |
| M03C | 1 | 1,024 | 384 |

**M03B increases local capacity.** Up to four candidates from one patch can reach the decoder. See [`ParallelProposals.select()`](../milestone03/model.py).

**M03C increases global capacity.** It adds 128 learned content embeddings and selects 128 more localization candidates. Each patch can still contribute at most one.
