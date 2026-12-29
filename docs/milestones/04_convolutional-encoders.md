# Can a CNN give us a better grid for close peaks?

**First choice for a new backbone** — a small residual U-Net that stops its return path at stride 4. Keep a direct path from the input pixels and one coarser branch at stride 8. Compare it with a residual CNN that keeps the same grid throughout its main blocks. Those two use almost the same arithmetic. **ConvNeXt V2 Atto with lateral connections** is the standard baseline I would add first.

Open the [illustrated review](../../outputs/04_grid/conv_review/encoder_review.pdf) or go directly to the [spectra](../../outputs/04_grid/conv_review/patches.png), [frozen-model interventions](../../outputs/04_grid/conv_review/dependence.png) or [compute comparison](../../outputs/04_grid/conv_review/compute.png). The CNNs are [working prototypes](../../demonstrations/m04_convolutions.py). All passed a forward and loss/backward check in the detector on CPU. Their accuracy remains unknown. The [M04K training run](04_single-slot.md) uses the existing transformer.

## What should the convolutional encoder preserve?

Keep three choices separate.

1. **Output spacing.** A feature-map pixel becomes an encoder token. At stride 4 there are 16,384 distinct places to propose a peak. Each location can still regress a subpixel box anywhere nearby.
2. **Detail inside each cell.** A 4 × 4 mean retains one number. A learned 4 × 4 convolution can retain all 16 pixel values in different channels. Both operations can have stride 4.
3. **Context.** A token can see many cells through stacked convolutions or a coarser branch. Its receptive field can grow while the output spacing stays fixed.

These are different hypotheses for the [fine-grid result](04_fine-grid-results.md). [M04K can place two predictions in one cell](04_results.md#what-if-two-targets-occupy-one-cell) using two nearby tokens. In the [matched H/J swaps](04_results.md#where-does-the-decoder-use-spatial-detail), the finer localization queries transferred well and the benefit of the fine feature map depended on the decoder. I would give the stride-4 map to **both** the proposal heads and the decoder in the first CNN.

### Can the first convolution see a late split?

![A pair, a matched single, their signed difference and a block-averaged difference](../../outputs/04_grid/conv_review/patches.png)

In the original 256 overlap backgrounds, subtract the bright stationary single from the late pair before per-image normalization. The 198 neighbors and noise match. The difference contains nearby positive and negative lobes. Averaging over a block can cancel them. Represent each block by its mean and repeat that mean over its pixels. The [measurement](../../demonstrations/04_patch_information.py) is the fraction of the original squared difference that remains, computed per spectrum.

| Block width × height (x × y) | Median retained | Middle 50% |
|---|---:|---:|
| 8 × 8 | 1.3% | 0.6–2.4% |
| 4 × 4 | 21.8% | 11.1–40.4% |
| 2 × 4 | 34.9% | 20.6–52.7% |
| 4 × 2 | 55.4% | 44.4–65.9% |
| 2 × 2 | 77.1% | 73.1–78.9% |

This is a linear signal check. It measures neither learned feature pooling nor classification accuracy. In particular, it does not predict the loss from a max pool after a learned filter bank.

The trained filters tell a different part of the story. Our single input is copied to three channels. Sum the three kernels to obtain a 384 × p² matrix for each patch size p. The matrix has full column rank in **all three checkpoints**. For C, I and J, the ranks were 64, 16 and 64. On late spectrum #010, remove the bias from the first convolution and reconstruct each patch with the pseudoinverse. Relative RMS errors were 2.1 × 10⁻⁶, 2.4 × 10⁻⁷ and 7.7 × 10⁻⁷. The respective condition numbers were 791, 159 and 792. See [the recorded checks](../../outputs/04_grid/conv_review/patch_information.json).

So even C's first linear projection could represent the input almost exactly in this FP32 check. Subsequent normalization, attention, the ease of extracting relevant features and the number of spatial addresses all remain possible limitations. A CNN can cheaply preserve within-cell detail by rearranging the 16 values into 16 channels and carrying them around its nonlinear blocks. A 1 × 1 projection immediately after that rearrangement is algebraically equivalent to a non-overlapping patch convolution. **The additional connection to the last fusion step is the experiment.** Only the rearrangement itself is lossless.

## Does one axis need a finer map?

On the 512 grid the simulator's nominal linewidth spans roughly 2.77 native pixels in x and 6.78 in y. This converts the [input parameters](../../trajectory_acquisition.py) through [the acquisition grid](../../milestone02/data.py). Windowing also affects the observed line shape. The strict metric allows errors of 1.5 pixels along x and 3 along y. A square step in pixels has different implications for the two axes.

The [axis experiment](../../milestone04/axis_probe.py) freezes M04I after epoch 100. It was trained with K = 4. **All rows** here use its first slot only at inference. The first row is the unmodified slot-0 result. Each intervention changes one of the decoder inputs.

- **Limit candidates.** For each adjacent horizontal pair of tokens, keep the location with the stronger ranking score. This allows one candidate in each aligned 8 × 4 region. Refill the global top 256. For the y version, use vertical neighbors and 4 × 8 regions. The decoder sees the original feature map.
- **Smooth the decoder map.** Average pairs of adjacent features on one axis, then interpolate back to the original grid. The experiment checks exact equality of the 256 selected token IDs in rank order and of the adjusted boxes before decoding.

Use the [same 64 quadratic late splits](../../milestone04/pair_validation.py) as in validation, indices 1024 through 1150 in steps of two. For ordinary hotspots, use 32 additional quadratic validation spectra with 200 peaks each, seed 86129 and indices 100–131. The [results](../../outputs/04_grid/conv_review/axes.json) match predictions globally against all targets before counting hotspot hits or complete designated pairs. Each prediction must pass the strict gate at all six times. The figure uses all 256 predictions so a change of score alone cannot explain a loss.

![Ordinary recall and late splits with one input changed at a time](../../outputs/04_grid/conv_review/dependence.png)

| Frozen M04I, slot 0 | Hotspot recall, all Q | Recall, score ≥ 0.5 | Both late paths, all Q | Both, score ≥ 0.5 |
|---|---:|---:|---:|---:|
| Unchanged | 85.69% | 83.18% | 17/64 | 15/64 |
| Limit candidates along x | 82.93% | 79.43% | 15/64 | 14/64 |
| Limit candidates along y | 84.76% | 81.94% | 9/64 | 8/64 |
| Smooth decoder map along x | 70.72% | 67.86% | 6/64 | 6/64 |
| Smooth decoder map along y | 79.08% | 76.54% | 5/64 | 5/64 |

**Ordinary peaks depend more on detail along x in this model.** Before the cutoff, limiting candidates along x instead of y costs 1.83 recall points. Smoothing along x instead of y costs 8.36 points. Paired 95% intervals for the two losses are 1.16–2.45 and 7.22–9.44 points over 10,000 resamples of entire spectra.

**Late splits need both axes.** Restricting vertical neighbors cost eight of the original 17 successes. Restricting horizontal neighbors lost three and gained one. Smoothing either axis lost most pairs even with the same localization queries. The difference between smoothing x and y was just one pair, with a paired interval of −6.25 to +9.38 points. The small sample and single checkpoint leave plenty of uncertainty.

**Does the motion shrink even if the two starts survive?** Match starts across the original 256 predictions and keep those two query ranks fixed. The original finds both starts on 62 backgrounds. The median predicted final separation projected along the true split is 54.3% of the true gap. It falls to 39.7% after smoothing x and 32.8% after smoothing y.

On the 48 backgrounds where the very same ranks pass the start gate in all three views, those numbers are **59.7%, 37.3% and 31.8%**. Each smoothing direction produces a smaller gap on 44 of 48 backgrounds. This subset is selected for stable start predictions. It shows a loss in reconstructed motion even when the start location remains accurate. The [gap records](../../outputs/04_grid/conv_review/axes.json) store the original two ranks and the three gap ratios per spectrum.

![Three late splits with identical localization queries and different decoder maps](../../outputs/04_grid/conv_review/examples.png)

In the [selected examples](../../outputs/04_grid/conv_review/examples.png), #1032 fails after smoothing along y, #1046 after smoothing along x, and #1054 after either. For #1054 even confident predictions can become nearly stationary. The intervention changes feature statistics as well as spatial detail. Its size cannot tell us how a trained coarser decoder would do, or which rectangular grid will win. In particular, x was more important for ordinary decoder recall, while finer y retained more of the raw difference between a late pair and a bright single. They measure different things.

**Geometry alone gives a limited reason to double both dimensions.** Of the 4,054 ordinary hotspot targets, 288 have box centers sharing a 4 × 4 cell that would be alone at 2 × 2. The baseline already finds 194. Recovering all 94 misses in that group adds 2.32 percentage points. Other groups can benefit from better features or localization too. A 2 × 4 grid separates 194 centers, including 60 misses. A 4 × 2 grid separates 174, including 62 misses. The two sets overlap.

## Which standard architectures are relevant?

| Family | What to keep | Main concern here |
|---|---|---|
| [ResNet-18](https://arxiv.org/abs/1512.03385) | Simple residual blocks, reliable implementation and four stage outputs. The [standard stem](https://github.com/pytorch/vision/blob/v0.23.0/torchvision/models/resnet.py#L185-L188) uses a 7 × 7 stride-2 convolution followed by 3 × 3 stride-2 max pooling. | The earliest stride-4 output already follows a local maximum. The reference version also uses batch normalization. A useful later control changes just the stem. |
| [ConvNeXt V2 Atto](https://arxiv.org/abs/2301.00808) | The [reference implementation](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/models/convnextv2.py) starts with a learned 4 × 4 stride-4 convolution, then uses learned stride-2 transitions. The blocks use depthwise 7 × 7 filters, channel mixing and global response normalization. | No stem max pool. Much of its depth is at stride 16. Return features from all stages. Global response normalization gives global channel statistics, with limited spatial interaction across distant peaks. |
| [Feature Pyramid Network](https://arxiv.org/abs/1612.03144) | Project each stage to 64 channels and add upsampled coarse context to the finer stage. Our two standard prototypes only return the finest fused map to the detector. | Upsampling a stride-32 map alone would miss the direct path from fine features. Conventional multi-level detection would also change the number of candidates and decoder inputs. |
| [U-Net](https://arxiv.org/abs/1505.04597) | Concatenate fine and upsampled features, then learn how to combine them. One return step is enough for our initial comparison. | Full pixel-resolution reconstruction is unnecessary for continuous coordinate regression. The question is whether the fine skip and the coarse branch help. |
| [HRNet](https://arxiv.org/abs/1908.07919) | Keep a high-resolution branch active and repeatedly exchange information with a coarse branch. | Attractive if one fusion is insufficient. Repeated exchanges introduce more design choices and activation memory. |

An NMR-specific precedent is [DEEP Picker](https://www.nature.com/articles/s41467-021-25496-5), which combines one-dimensional predictions along rows and columns for 2D peak picking. Our targets are six positions from one processed acquisition. A possible later stem would use parallel horizontal and vertical filters followed by 2D mixing, keeping diagonal structure available to the decoder.

## A partial U-Net for the 512 × 512 detector

![Fine features, coarser context and the 16 original pixels per block feed one detector map](../../outputs/04_grid/conv_review/architecture.png)

The [implementation](../../demonstrations/m04_convolutions.py) consumes the same signed, normalized spectrum. The repeated copies in RF-DETR's input are identical, so the custom stem reads one. Feature shapes below use height × width × channels. Stride pairs in tables use **x × y**. In the [query notation](../query-notation.md), N is the number of map locations, K the slots per location and Q the 256 decoder pairs.

```text
X [512,512,1] → F₂ [256,256,32] → F₄ [128,128,64] → F₈ [64,64,128]
│                                      │                  │
│                                      │             1×1 to 64
│                                      │             upsample ×2
└→ pack 4×4 → P [128,128,16] ────────→ concatenate ←──────┘
                                        [128,128,144]
                                              ↓
                              1×1 to 64 → residual block → 1×1 to 256
                                              ↓
                                     H [16384,256]
                                       ├→ S [16384,K] → top Q → r [256,4]
                                       └→ decoder with (c,r) → paths [256,6,2]
```

The content queries c [256,256] remain learned by rank. The localization queries r are adjusted boxes. Each downsampling layer uses a learned filter with kernel size equal to stride, so the fine centers stay at 2, 6, …, 510. At strides 2, 4 and 8 use one, two and two residual blocks respectively, each with two 3 × 3 convolutions. [Group normalization](https://arxiv.org/abs/1803.08494) avoids dependence on other spectra in a microbatch of one. The final layer normalization matches the existing detector interface.

**Matched control.** The flat residual CNN replaces the stride-8 context branch by two more stride-4 blocks. Halving each map dimension and doubling channel width leaves the leading 3 × 3 convolution arithmetic unchanged. The deeper branch of the U-Net has more parameters and wider spatial support. Both models receive the same input pixels at fusion. Removing only this direct connection costs a separate, very cheap ablation. The branch is easy to inspect and costs 1,024 parameters and 0.034 forward GFLOPs.

There is a second architectural distinction worth tracking. A strided convolution with even kernel and no padding aligns with the cell centers used in [the grid priors](../../milestone04/patches.py). The standard padded ResNet stem samples a different phase. Keep the priors fixed in the baseline, and include translations across cell boundaries when investigating a ResNet deficit.

## What fits the detector?

The small prototypes below test how much a cheap encoder can do. For an architecture comparison with M04K, see the [parameter, training compute and memory comparisons](04_matched-budgets.md).

The [budget script](../../demonstrations/04_conv_budget.py) preserves RF-DETR's masks, position encoding, learned content, localization head and two decoder layers. The standard prototypes use TorchVision ResNet-18 and Transformers ConvNeXt V2 Atto with widths 40/80/160/320 and depths 2/2/6/2. Their pyramid uses lateral projections and nearest-neighbor upsampling. All CNNs end with the same residual refinement and projection. All use K = 1. The prototypes have fresh CNN weights.

| Complete detector | Stride x × y | N | Parameters, M | Backbone GFLOPs | Total forward GFLOPs |
|---|---:|---:|---:|---:|---:|
| M04I transformer, K = 4 | 4 × 4 | 16,384 | 29.72 | 2,909.5 | 2,936.2 |
| M04K transformer | 4 × 4 | 16,384 | 29.53 | 2,909.5 | 2,929.7 |
| ResNet-18 + pyramid | 4 × 4 | 16,384 | 17.69 | 22.2 | 42.4 |
| ConvNeXt V2 Atto + pyramid | 4 × 4 | 16,384 | 9.88 | 8.8 | 29.0 |
| Flat residual CNN | 4 × 4 | 16,384 | 6.79 | 15.6 | 35.8 |
| Partial U-Net without direct input | 4 × 4 | 16,384 | 7.27 | 15.9 | 36.1 |
| Partial U-Net with direct input | 4 × 4 | 16,384 | 7.27 | 16.0 | 36.2 |
| Same, rectangular grid | 2 × 4 or 4 × 2 | 32,768 | 7.27 | 29.2 | 60.1 |
| Same, dense grid | 2 × 2 | 65,536 | 7.26 | 55.6 | 108.1 |

[Full counts](../../outputs/04_grid/conv_review/budget.json) use PyTorch's FLOP counter on one 200-peak fixture with the CPU flash-attention formula included. A multiply-add counts as two operations. The detector total includes the backbone and projection. Other counted work includes the proposal and decoder matrix products. Elementwise work, interpolation, sampling, data generation, backward and optimizer costs are outside these numbers. Actual GPU speedups and memory limits remain unmeasured.

**The detector itself is a substantial cost once the transformer is gone.** At stride 4 the remainder after the backbone costs about 20.2 GFLOPs. At stride 2 it costs 52.5. Even with Q fixed, more sites feed the ranking and the decoder's feature projections. A single 256-channel FP16 map grows from 8 to 32 MiB before saved activations. A full stride-2 CNN is worth testing if the stride-4 baseline works. The CPU forward and backward checks reached the real six-point loss at all three map sizes.

## What should run first?

1. **Partial U-Net with the pixel connection vs flat residual CNN at stride 4.** Both retain the same fine features and raw input connection. Both use about 36 GFLOPs. This tests where to put two blocks of context. Remove the raw connection in a third run to check whether the network can learn everything it needs through the ordinary stem.
2. **ConvNeXt V2 Atto with lateral connections** is the standard reference. If it wins, check whether removing its deepest stages changes separation or primarily saves time. A ResNet-18 with the same pyramid is a useful second reference if there is interest in the stem. Compare its original and learned downsampling directly before attributing a difference to max pooling.
3. **Try the two rectangular grids together** on the best short encoder. A 2 × 4 grid and a 4 × 2 grid each double N for the same cost. They test which direction needs finer sampling. Follow with 2 × 2 to measure how much a second doubling buys. Compare equal exposure and equal wall time separately.
4. **Separate proposal spacing and decoder detail if the finer maps help.** Train a version with the finer map available only to the localization candidates, and one with it available only to the decoder. Keep Q fixed. Preserve the normalized coordinates of the adjusted boxes when changing the grid. The [four-coordinate attention code](https://github.com/roboflow/rf-detr/blob/b7c1d72626e8786ef02cc2fd28b4a7526baf0134/src/rfdetr/models/ops/modules/ms_deform_attn.py#L236-L240) scales the offsets by the box dimensions.

Use [M04K's one slot](04_results.md#what-does-one-slot-cost) throughout the CNN comparison. The table counts one. Hold the enriched stream, 256 decoder pairs, rank assignment and losses fixed. Reuse identical M04C weights for the heads and decoder across CNNs. Start each new encoder with fresh weights and give the backbone its own learning rate and warmup, selected on validation. **M04I and K inherit an already trained transformer.** They are practical references for accuracy. A fair test of architecture with fresh encoders also needs a freshly initialized transformer with the same inherited detector and comparable tuning.

Compare strict F1 and all-query recall in ordinary hotspots, both complete late paths, final separation, and two predicted starts on bright singles. Follow up on changes in precision with the calibrated false-positive comparison. Check new backgrounds and another training seed before promoting a small lead. Record actual memory, examples per second and time to the same validation quality. The CPU checks alone cannot tell us whether the local 12 GiB GPU will fit a given batch.

## Reproduce the review

Run from the repository root with the pinned environment installed. This uses the existing M04C, I and J final checkpoints and [M04 overlap inputs](../../outputs/04_overlap/m04-overlap-512-v1/inputs/). The [axis probe](../../milestone04/axis_probe.py) caches each spectrum's predictions under [the replay directory](../../outputs/04_grid/conv_review/replay/) and checks the checkpoint and rendered input digests before reuse. Use a fresh output directory when changing an intervention.

```bash
export CUDA_VISIBLE_DEVICES=""
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_conv_budget
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_patch_information \
    outputs/04_grid/batch.PfrNyv/M04C outputs/04_grid/batch.EhdZXd/M04{I,J}
uv run --project environments/gpu --locked --no-sync python -m milestone04.axis_probe \
    outputs/04_grid/batch.EhdZXd/M04I/last.pt --threads 5
uv run --project environments/gpu --locked --no-sync python -m demonstrations.04_conv_review
```

The [figure script](../../demonstrations/04_conv_review.py) writes a [five-page PDF](../../outputs/04_grid/conv_review/encoder_review.pdf) and separate PNGs. The CNN results here cover feasibility and compute. The [trained baseline](04_results.md) is the M04K transformer.
