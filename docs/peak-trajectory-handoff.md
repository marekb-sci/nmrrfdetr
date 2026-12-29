# 2D NMR spectra to peak trajectories

Start with the [Milestone 04 recap](milestones/04_results.md) and [six-model panels](../outputs/04_grid/batch.l1xAzR/recap/panels.pdf). **M04K is the baseline for new architectures.** It uses 4 × 4 patches at stride 4, one localization candidate per token and 256 decoder pairs. Keep M04I as the four-slot accuracy reference. The [single-slot comparison](milestones/04_single-slot.md), [frozen-model experiments](milestones/04_fine-grid-results.md) and [matched CNN budgets](milestones/04_matched-budgets.md) explain the choice.

The [Milestone 04 close-pair examples and results](milestones/04_overlapped-pairs.md) show how individual trajectories behave in a crowded region. The [grid and GRU comparison](milestones/04_grid-and-emission.md) and [training guide](milestones/04_training.md) cover the model variants and checkpoints.

For the earlier 512 px hotspot batch, see the [Milestone 03 launch instructions](milestones/03_motion-and-training.md#run-the-batch) and [W&B guide](milestones/03_wandb.md).

For the next training from the completed `wide_long` checkpoint, start with the [Milestone 02 continuation handoff](milestones/02_wide-long-handoff.md). It covers the checkpoint, results, monitoring, W&B, and launch template.

## Research question and conventions

Given one processed 2D spectrum, recover an unordered collection of peaks. Each peak has an ordered list of (x,y) coordinates at known times. The number of peaks varies. A stationary peak has a valid position at every time. The primary goal is to push the crowding limit. Increase overlap until a well-trained RF-DETR baseline fails, compare alternatives around that transition on fresh cases, and keep the baseline if it covers the physically relevant range.

Natural amplitude decay and apodization encode time. Trace the existing FID simulator and processing pipeline to establish how trajectory time maps to acquisition indices, which array dimension corresponds to each spectral axis, units, orientation, time grid, and the actual network input. Use a known working example. Preserve the acquisition physics and avoid applying relaxation twice. If a necessary acquisition convention is missing, complete the independent scene and target code first and identify the specific missing detail.

A proposed first trajectory family is p(u) = a + u*d + 4*u*(1-u)*b for normalized time u in [0,1]. Here a is the start, d is end-to-end displacement, and b is the midpoint departure from the straight chord. Small bends give slightly curved trajectories. Setting d=b=0 gives a stationary peak. Specify motions and separations in axis-specific physical or linewidth units. Train on sampled coordinates and reserve another smooth family for evaluation. Allow amplitude to vary independently of the coordinates. Start from the simulator's natural decay, then add controlled smooth amplitude modulation. Amplitude can remain simulator ground truth.

Generate paired single-channel and multichannel spectra from the same raw acquisition and noise realization. Channel one is the existing standard processing. Additional windows weight acquisition time differently. Keep grids aligned and split by underlying scene before producing channels and noise replicates. Use single-channel data as the default if it works near the crowding transition. Otherwise adopt multichannel and periodically repeat a comparison on the alternative input.

## First implementation task — one runnable example

The runnable example and its verification are documented in [Milestone 01](milestones/01_peak-trajectory-example.md).

1. Inspect repository instructions, dependencies and a working example. Locate FID synthesis, noise, apodization, transformation, label creation and dataset entry points. Reuse those components.
2. Implement three named, seeded scenes: a stationary peak, a nearly coincident pair with distinct curved trajectories, and a pair sharing a start and diverging late. Render through the existing pipeline. Save clean and noisy views and targets with shape [peaks, times, 2]. Record times, axis units, seed and processing settings.
3. Produce the paired single-channel and multichannel versions and a target overlay that distinguishes early and late times. Provide one reproducible command using repository conventions.
4. Run that command. Verify deterministic seeded reruns within the project's numerical tolerance, equality of the shared channel, the stationary label at every time, the specified endpoints and midpoint, and coordinate-to-image alignment using a known isolated peak.
5. Report changed files, rerun command, output locations, checks and any unverified acquisition assumptions. The first review should show spectra and labels. Model training belongs to the next task.

## Benchmark and later reference scenes

Extend the fixed collection with a stationary peak beside a moving one, reversed traversal, a weak third peak beside a strong pair with a paired absent control, and extreme crowding. Include exact coincidence with equal phase, line shape and decay versus one peak with summed amplitude as an ambiguity control in an additive acquisition. Keep named illustrative fixtures separate from randomized training and held-out evaluation.

Sweep local overlap at fixed count and global density at fixed spectrum size separately. Record concentration in one proposal cell, separation in linewidth units, overlap duration, amplitude ratio, total count and decoder query budget Q. Test dense regions well below Q. Translate clusters across patch boundaries. Train baselines on crowded examples before interpreting a limit.

Use one-to-one assignment over entire trajectories and preserve time order. Define per-axis tolerances and evaluate at a fixed false-positive rate per spectrum. Primary metric: fraction of clusters for which every true trajectory is recovered by a distinct prediction. Report per-time error, anchor-relative motion error, invented motion for stationary peaks, and error during the part where close trajectories diverge. Measure one-to-one proposal coverage before the decoder as well as final recovery.

## Detector experiments

| Head | Design |
| --- | --- |
| A. RF-DETR Keypoint | One peak class, surrogate box from trajectory extrema plus a fixed nonzero per-axis margin, and one keypoint per time. Record package revision, margin and query budget. |
| B. RF-DETR box + offset head | Keep RF-DETR box proposals, attention and box supervision. Read a reference-time position relative to the box center and offsets for the remaining times from the decoded object feature. This is the bridge baseline. |
| C. Box-free anchor + offsets | Replace box localization with a 2D reference-time anchor and peak objectness. Specify a spatial sampling scale for point-reference attention. Keep the trajectory readout comparable with B. |
| D. Ordered point references | Carry one position per time through the decoder. Sample spectrum features near each position and exchange evidence within the trajectory. Time embeddings distinguish initially coincident positions. Test a variant without a learned object-content embedding. |

For C and D, compare learned initial query content, projected selected-token content and their sum. Hold starting coordinates fixed. Compare ordinary one-candidate tokens with more total queries, finer patching, multiple parallel candidates per token from a linear projection, and a GRU or Mamba emitting sibling candidates. Rank token-slot candidates globally. Match the downstream decoder, total Q and number of emissions per token for the parallel versus recurrent comparison. Recurrence here enumerates peaks from a token. Each emitted peak still has its own time-ordered trajectory. Similar sibling anchors or features are valid.

Distinguish ordinary selection, oracle patch selection, and one oracle reference anchor per true peak including colliding peaks. Withhold offsets in the oracle tests. For training, evaluate auxiliary jittered GT anchors with known assignments, a separate reconstruction loss and attention masking to keep GT-derived data out of ordinary inference queries.

## Implementation order after the first example

[Milestone 02](milestones/02_crowding-benchmark.md) documents the benchmark, evaluation, and A/B training batch.

1. Implement trajectory evaluation and crowding sweeps. Train A and B on single-channel data. Locate the transition and check paired multichannel input.
2. Implement C and compare one versus four linear proposal slots per token, increased global Q and denser patching. Add proposal and oracle diagnostics.
3. Evaluate D, the content initializations, recurrent candidate emission and auxiliary GT training in controlled comparisons. Record configs, seeds, dataset and code revisions, latency and results in the repo.

The curve family, initial slot counts and first three fixtures are suggested starting choices. The target repository's acquisition conventions, configuration and hardware still need inspection.

