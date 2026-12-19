# Milestone 03 proposal — can we recover two paths from one patch?

The [next training batch and motion checks](03_motion-and-training.md) narrow this proposal to three detector runs. All three keep the existing losses and train on scenes with hotspots. The frozen score comparison below can use saved predictions and separate training examples independently of the detector runs.

Start with the trained 512 × 512 A-single model. Keep its six keypoints, boxes and decoder for the first comparison. Change **how many different peaks one token can propose**, then check whether the extra paths survive a realistic score cutoff. This moves the box-free head C later in the [original plan](../peak-trajectory-handoff.md). Changing both the proposal mechanism and the trajectory representation at once would make the result hard to interpret.

## What changed my mind

The [Milestone 02 comparison](02_crowding-benchmark.md#completed-512-px-channel-comparison) found good recovery on uniform scenes, an occupancy penalty inside hotspots and a large gain from supplying true box centers. Crowded cells also tend to contain closer neighbors. We can separate these effects by moving the **same observation** across the patch grid.

I replayed A-single epoch 195 on the frozen 200-peak hotspot scenes, 32 spectra per split. All figures below count peaks inside the ellipses after global one-to-one matching. Loose and strict require all six points within native (x, y) tolerances of (3, 6) and (1.5, 3) pixels respectively. The shifted split uses sine bends. Both splits get the same translation experiment.

### Does the grid matter for the same peak?

Translate each spectrum by (+8, +8) pixels, moving the noise with the signal. Undo the translation on predictions. Look at targets whose true box center is alone in a 16 × 16 cell in one view and shares a cell in the other. The nearest neighbors, motion and amplitudes stay fixed. All 256 queries are available in each view.

| Same targets, alone / sharing | Test, 1,332 peaks | Shifted, 1,381 peaks |
|---|---:|---:|
| Selected proposal center coverage, loose | 97.6% / 77.6% | 96.7% / 79.4% |
| Whole path, loose | 94.5% / 71.2% | 92.5% / 72.4% |
| Whole path, strict | 63.8% / 33.6% | 60.3% / 32.6% |

The loose test difference is 23.3 percentage points with a paired 95% bootstrap interval of 20.2–26.5 points. Across **all** test hotspot targets, 31.7% changed loose match status under the half-cell shift. Only 4.5% changed between (−8, −8) and (+8, +8), which preserve the same cell partition. Circular shifts keep the pixel values intact and no target wraps around. Edge context and absolute position still change. Patch encoding, proposal selection and decoding can all contribute.

### Do the two views contain complementary predictions?

Pool both sets of 256 queries and match once. The half-cell pair uses the original and (+8, +8) views. The full-cell control uses (−8, −8) and (+8, +8). Both cost two forward passes on one acquisition.

| Whole-path recall, loose / strict | Test, 4,091 peaks | Shifted, 4,078 peaks |
|---|---:|---:|
| Original view | 76.1% / 39.9% | 75.7% / 38.8% |
| Full-cell pool | 81.1% / 41.2% | 82.5% / 40.9% |
| Half-cell pool | 93.7% / 55.3% | 93.4% / 55.1% |

This measures available candidates. A pool can include duplicate guesses that happen to match two nearby truths within tolerance. It gives no rule to choose which paths to keep. In the [existing density-specific calibration](../../outputs/02_crowding/realistic_density_512/training.oPEp19/analysis/comparison_200_peaks.json), targeting 0.5 false positives per **200-peak hotspot spectrum** gave A-single just 11.2% loose test recall inside hotspots at 0.56 actual false positives per spectrum. The earlier pooled threshold gave 25.1% at 1.25. Score quality deserves its own experiment.

### How much motion does our metric require?

Replace each predicted path with its own constant position halfway between its minimum and maximum on each axis. Rematch globally. This uses only predictions. In a separate check, apply the same construction to truth to ask if any constant path could pass the gate.

| Test hotspot targets, one view | Loose | Strict |
|---|---:|---:|
| Ordered predictions | 76.1% | 39.9% |
| Same predictions flattened | 75.6% | 29.8% |
| Truth admits a constant solution | 100% | 69.3% |

The loose gate is useful for finding and counting peaks. It provides little evidence about time order here. At the strict gate, ordered predictions gain 10.1 points over flattening (95% interval 9.1–11.0). The shifted split gives gains of 0.4 and 10.9 points at the two gates. The model may use motion to estimate the center even when we flatten its output.

## Candidate experiments

1. **Test ranking with the detector frozen.** Fit a small predictor on fresh training scenes for the chance that a query wins a distinct whole-path match at each tolerance. Use decoder features, the peak score and distances to competing predictions. Label duplicates through one-to-one assignment. Compare with the native score on identical paths. Try a second version with cross-view agreement and a single global ranking of the pooled paths. Include the full-cell control and report results after limiting both pools to 256 candidates. A hard suppression radius could remove exactly the close pairs we want. Check weak-third-present and weak-third-absent scenes.
2. **Train the smallest informative comparison.** Start each run from the same A-single checkpoint, with the same fresh scene stream, effective batch, optimizer updates and validation rule. Run a continued one-slot control and four parallel proposal slots per token, both with 256 total decoder queries. Give slots distinct initial offsets and scores. Rank all token-slot pairs globally. Check how often slots 2–4 get selected and matched to different peaks, and how often two slots duplicate one peak. If extra slots never get selected, inspect supervision before concluding that one slot suffices.
3. **Separate local capacity from global capacity and patch resolution.** Include a one-slot, larger-query control (e.g. 384). If four free slots still miss peaks that the translated views recover, try four spatially anchored subcells per token on the same features. Compare against a finer or overlapping input grid if needed. A subcell head can change where proposals start while reusing the existing backbone. A finer input grid also changes what features the backbone can see. Track latency and peak memory on the 12 GB card.
4. **Follow the remaining error.** If starts are still poor, compare oracle selection among all predicted proposals with true start anchors, withholding later positions and true box sizes. The true box center used in Milestone 02 depends on the later path. If starts are good but strict motion fails, test a trajectory loss in physical units and the box-free head C. If several independent proposals keep collapsing onto one peak, compare parallel slots with a small recurrent emitter at the same slot and query counts.

One detail for head D is easy to miss. In the pinned RF-DETR implementation, Head A already predicts six encoder keypoints relative to each selected box and initializes keypoint references from them. Before building another decoder, try initializing all six at the same predicted center while preserving the time-specific queries. That isolates the value of distinct initial positions. See the [implementation audit reply](../audits/2026-12-11_rfdetr_implementation_reply.md) for the pinned revision and training differences.

## What would justify keeping a change?

- **Primary scientific result.** Add a designated pair to the 512 px hotspot layout, replacing two existing peaks to keep total count fixed. Hold the background, midpoint, motion law and noise fixed across a separation sweep. Repeat across grid positions. Measure both members recovered by distinct predictions with one assignment over all six times. The current [512 px generator](../../milestone02/realistic_density.py) gives every peak a separate group, so its per-peak results cannot answer this question. Require the wide control to pass 80% before reporting a crossing, and give the tested bracket on both curve families.
- **Motion.** Keep both gates. Report strict recovery on paths whose range exceeds twice the strict tolerance on either axis. Track endpoint displacement error on common start matches and invented displacement on stationary peaks. Include a reversed traversal with the same envelope and a shared-start late split. The [isolated-peak control](02_crowding-benchmark.md#isolated-peak-motion-control) already warns that late motion can be weak even with the correct forward model.
- **Usable predictions.** Calibrate each score and tolerance separately on independent hotspot calibration scenes at 0.5 false positives per spectrum. Show achieved rates and the recall curve around this budget. Retain the old pooled result for continuity. A gain in all-query coverage alone justifies studying selection. A practical improvement must survive scoring, preserve uniform-scene performance and avoid spurious splitting.
- **Confirmation.** Keep the frozen benchmark intact for comparison. Give new paired scenes and metrics their own IDs. Select variants on validation, compare on fresh scene seeds and repeat the winning comparison with another training seed. The exploratory intervals here resample whole spectra 10,000 times and hold the checkpoint fixed.

## Reproduce the CPU checks

From the repository root with the Milestone 02 environment, frozen benchmark cache and local checkpoint available, run

```bash
CUDA_VISIBLE_DEVICES="" uv run --project environments/gpu --locked --no-sync \
    python -m demonstrations.03_grid_and_motion \
    outputs/02_crowding/realistic_density_512/training.oPEp19/A_single/best.pt
```

The [CPU demo](../../demonstrations/03_grid_and_motion.py) writes [counts by spectrum and intervals](../../outputs/03_grid_and_motion/counts.json) and a [test comparison plot](../../outputs/03_grid_and_motion/grid_and_motion.png). Only the replay has been run. The proposed training comparisons are open.
