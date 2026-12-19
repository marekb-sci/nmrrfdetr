# Audit: Milestone 02 RF-DETR Implementation vs Original RF-DETR

- **Date:** 2026-12-06
- **Scope:** Static code audit of `milestone02/` against upstream **RF-DETR** (pinned revision `b7c1d72626e8786ef02cc2fd28b4a7526baf0134`, package `rfdetr==1.12.0.dev0`, and Robinson et al., 2025, arXiv:2511.09554), corroborated by read-only inspection of the trained Milestone 02 outputs in `outputs/02_crowding/`.
- **Code modified:** None (audit only).
- **Note on "DF-DETR" vs "RF-DETR":** This repository builds on Roboflow's **RF-DETR** (which descends from LW-DETR → Conditional DETR → **Deformable DETR**). The primary audit below compares `milestone02/` against original upstream **RF-DETR**. Section 6 additionally summarizes how RF-DETR Nano itself differs from original **Deformable DETR** (Zhu et al., ICLR 2021) in case "DF-DETR" also refers to that lineage.

---

## 1. Executive Summary

**Verdict: Partially consistent at the network-module level, but materially inconsistent with original RF-DETR in configuration, loss formulation, keypoint architecture, post-processing, and training recipe.**

- **What is consistent:** `milestone02/model.py` does not re-implement RF-DETR from scratch. It directly imports `RFDETRNanoConfig`, `build_model_from_config`, and `build_criterion_from_config` from the pinned upstream `rfdetr` package. The underlying `LWDETR` backbone (`dinov2_windowed_small`), C2f-style `MultiScaleProjector` (`P4`), two-stage proposal selection, `MSDeformAttn` deformable decoder (`dec_layers=2`, `hidden_dim=256`, `bbox_reparam=True`, `lite_refpoint_refine=True`), auxiliary/encoder supervision, and coordinate normalization conventions match upstream RF-DETR Nano.
- **Where it diverges critically from original RF-DETR:**
  1. **Group DETR is disabled (`group_detr=1` vs upstream default `13`)**, removing 13× one-to-many training supervision that RF-DETR relies on for convergence—especially important with a 2-layer decoder.
  2. **IoU-Aware BCE is disabled (`ia_bce_loss=False` vs upstream default `True`)**, falling back to plain `sigmoid_focal_loss` where poorly localized matches still get a `1.0` target score instead of an IoU-modulated target.
  3. **Trained 100% from scratch (`pretrain_weights=None`)**, and because `RFDETRNanoConfig` uses `patch_size=16` (not DINOv2's `14`) and `positional_encoding_size=16` (256 px, not 518 px), upstream `DinoV2` silently falls back to random initialization for the entire 12-layer ViT-S encoder as well.
  4. **Head A does not match upstream RF-DETR Keypoint:** It attaches GroupPose keypoints onto `RFDETRNanoConfig` + `TrainConfig` instead of `RFDETRKeypointPreviewConfig` + `KeypointTrainConfig` (`dec_layers=2` vs `4`, `patch_size=16` vs `12`, `resolution=256` vs `576`, `dual_projector=False` vs `True`, `cls_loss_coef=1.0` vs `2.0`, `keypoint_nll_loss_coef=0` vs `1.0`), and inference skips `PostProcess._apply_keypoint_trace_fusion`.
  5. **Head B is a custom non-upstream wrapper (`BoxOffsetDetector`)** with final-layer-only offset supervision (no auxiliary/encoder offset loss, no trajectory cost in the Hungarian matcher, unnormalized coordinate offsets, small relative loss weight) and a matcher forward hook that disables upstream `_match_many`.
  6. **The custom training loop (`milestone02/train.py`) omits almost the entire upstream RF-DETR optimization recipe:** no `get_param_dict` (layer-wise ViT LR decay, component LR decay, zero weight decay on norms/biases/embeddings/LayerScale), no LR schedule or warmup, no EMA (`use_ema=True` upstream), 10× looser gradient clipping (`1.0` vs `0.1`), FP16 + `GradScaler` instead of native BF16 on RTX 3060, `batch_size=2` (vs effective 16), and checkpoint selection by raw validation loss on 16 scenes rather than EMA task metrics.
  7. **Latent bug if aligned with upstream:** `criterion.eval()` is never called during validation; with `group_detr > 1` this will mismatch query counts and corrupt `num_boxes` during `validation_loss()`.

**Connection to current Milestone 02 results:** In `outputs/02_crowding/comparison.json`, **all four GPU runs (`A_single`, `A_paired`, `B_single`, `B_paired`) achieved `0.0` cluster recovery at every separation (even 3.0 linewidths) and only `0.8%–5.2%` peak recall**, despite `82%–97%` encoder proposal coverage. Read-only CPU inspection of `A_single/best.pt` and `B_single/best.pt` shows the models *do* find the peaks (e.g., 8 detections with score `> 0.5` on an 8-peak scene), but:
- Both heads severely underfit peak motion (`pred_disp ≈ 0.08–0.5 px` on peaks moving `3–5 px`), producing `2–4 px` late-time errors that fail the `1.5 px` tolerance; and
- Because `ia_bce_loss=False` (and for Head A, `keypoint_nll_loss_coef=0` + no trace fusion), those poorly localized peaks still receive `0.92–0.95` confidence, forcing score calibration (`≤ 0.5 FP/spectrum`) up to `threshold ≈ 0.94–0.96` and discarding nearly all peaks.

---

## 2. Side-by-Side Comparison Table

| Component | Original Upstream RF-DETR (`rfdetr` rev `b7c1d726`) | Milestone 02 (`milestone02/`) | Consistency |
|---|---|---|---|
| Core detector module | `LWDETR` (`rfdetr/models/lwdetr.py`) | Imported directly via `build_model_from_config` (`model.py:86`) | **Consistent** |
| Backbone architecture | `dinov2_windowed_small`, 12 ViT layers, `out_feature_indexes=[3,6,9,12]`, `num_windows=2` | Same (`RFDETRNanoConfig`) | **Consistent** |
| Neck / projector | `MultiScaleProjector`, `projector_scale=["P4"]`, LayerNorm (dual projector for Keypoint) | `projector_scale=["P4"]`, `dual_projector=False` for both A and B | **Consistent (B) / Divergent (A)** |
| Decoder architecture | `dec_layers=2` (Nano) / `4` (Keypoint), `hidden_dim=256`, `sa_nheads=8`, `ca_nheads=16`, `dec_n_points=2`, `two_stage=True`, `bbox_reparam=True`, `lite_refpoint_refine=True` | Same as Nano (`dec_layers=2`) for both A and B | **Consistent (Nano) / Divergent (Keypoint)** |
| Resolution / patch grid | Nano: `384×384`, `patch_size=16` (`24×24=576` tokens)<br>Keypoint: `576×576`, `patch_size=12` (`48×48=2304` tokens) | `256×256`, `patch_size=16` (`16×16=256` tokens, `16 px/cell`) | **Divergent** (coarser grid; `16 px` cell vs `4 px` stationary box) |
| Query budget | Nano: `num_queries=300`, `num_select=300`<br>Keypoint: `num_queries=100`, `num_select=100` | `num_queries=100`, `num_select=100` (`baselines.yaml:4`) | **Minor / deliberate** |
| Pretrained weights | Published RF-DETR checkpoint (`rf-detr-nano.pth` / `rf-detr-keypoint-preview-xlarge.pth`) or DINOv2 ViT-S (`patch_size=14`) | `pretrain_weights=None`; DINOv2 init skipped (`patch_size=16 != 14`, `256 != 518`) → **100% random init** | **Major divergence** |
| Group DETR | `group_detr=13` (`ModelConfig`, `config.py:720`) | `group_detr=1` (`model.py:72`) | **Major divergence** |
| Classification loss | `ia_bce_loss=True` (IoU-Aware BCE, `config.py:726`, `criterion.py:647-685`) | `ia_bce_loss=False` → plain `sigmoid_focal_loss` (`model.py:74`, `criterion.py:752-779`) | **Major divergence** |
| Keypoint head config (Head A) | `RFDETRKeypointPreviewConfig` + `KeypointTrainConfig`: `dual_projector=True`, `dual_projector_kp_only=True`, `dec_layers=4`, `cls_loss_coef=2.0`, `keypoint_nll_loss_coef=1.0` | `RFDETRNanoConfig` + `TrainConfig`: `dual_projector=False`, `dec_layers=2`, `cls_loss_coef=1.0`, `keypoint_nll_loss_coef=0` (`model.py:65-85`) | **Major divergence** |
| Keypoint post-processing (Head A) | `PostProcess._postprocess_keypoints` with uncertainty trace fusion (`trace_alpha=0.2`, `postprocess.py:422-508`) | Bypasses `PostProcess`; raw `pred_logits[:, :, 0].sigmoid()` (`train.py:234-236`) | **Major divergence** |
| Offset head (Head B) | Not in upstream RF-DETR | Custom `BoxOffsetDetector` pre-hook on `class_embed`, final layer only (`model.py:30-55, 107-130`) | **Custom extension** |
| Parameter groups & WD | `get_param_dict` (`param_groups.py`): differential LR for encoder (`1.5e-4 * 0.7^2 * 0.8^layer`), decoder (`1e-4 * 0.7`), heads (`1e-4`); `wd=0` on norms/biases/embeddings/`gamma` | Single flat `AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)` (`train.py:115-117`) | **Major divergence** |
| LR schedule & warmup | Managed `LambdaLR` (`step` or `cosine`) + optional linear warmup (`module_model.py:307-349`) | Constant LR (`2e-4`), no warmup, no decay (`train.py:115-117`) | **Major divergence** |
| EMA | `use_ema=True` (`ema_decay=0.993`, `ema_tau=100`); EMA weights evaluated & checkpointed (`callbacks/ema.py`) | No EMA (`train.py`) | **Major divergence** |
| Gradient clipping | `clip_max_norm=0.1` (`config.py:1494`) | `clip_grad_norm_(..., 1)` (`train.py:158-160`) | **Divergent (10× looser)** |
| Mixed precision | `amp_dtype="auto"` → `bf16-mixed` on Ampere+ (RTX 3060 is sm_86, native BF16; no `GradScaler`) (`config.py:270-296, 1331`) | Hardcoded `fp16` + `GradScaler(init_scale=1024)` (`train.py:118-119, 150`) | **Divergent** |
| Effective batch size | `batch_size=4`, auto-target effective `16` (`config.py:1234, 1261`) | `batch_size=2`, no grad accumulation (`baselines.yaml:9`) | **Divergent (8× smaller)** |
| Input normalization | RGB `[0,1]` with ImageNet mean/std (`datasets/transforms.py:50-56`); supports `num_channels != 3` in `inference.py:166-177` | Divide by channel-0 peak abs max (`[-1, 1]`-ish); single channel replicated 3× (`train.py:79-86`) | **Deliberate domain adaptation** |
| Multi-scale training | `multi_scale="per-batch"`, `expanded_scales=True` (`config.py:1295-1296`) | Fixed `256×256` (`train.py:87-94`) | **Deliberate domain adaptation** |
| Best checkpoint criterion | Validation mAP@50:95 / keypoint OKS AP on EMA weights (with `smooth_alpha=0.5`, `skip_best_epochs=10` for keypoints) | Raw validation loss on 16 scenes (`train.py:124, 190-196`) | **Divergent** |

---

## 3. Detailed Findings

### 3.1 High-Impact Deviations from Original RF-DETR

#### 1. `group_detr=1` disables Group DETR (`milestone02/model.py:72`)
- **Upstream RF-DETR:** `ModelConfig.group_detr = 13` (`rfdetr/config.py:720`). During training, `LWDETR` maintains 13 parallel query groups (`num_queries * 13` queries) with per-group two-stage selection (`Transformer._two_stage_group_selection`) and independent per-group Hungarian matching (`HungarianMatcher._assign_compact_cost_matrix`), while eval uses only group 0 (`[:self.num_queries]`). Group DETR v3 is a core mechanism of RF-DETR / LW-DETR for fast convergence with shallow decoders (`dec_layers=2`).
- **Milestone 02:** Hardcodes `group_detr=1` (`milestone02/model.py:72`). This cuts positive supervision per image by 13× and removes the multi-group training regularization that shallow-decoder DETR models depend on.

#### 2. `ia_bce_loss=False` disables IoU-Aware Classification (`milestone02/model.py:74`)
- **Upstream RF-DETR:** `ModelConfig.ia_bce_loss = True` (`rfdetr/config.py:726`). In `SetCriterion.loss_labels` (`rfdetr/models/criterion.py:647-685`), positive classification targets are modulated by predicted box IoU:
  $$t = \operatorname{clamp}\!\left(p^{\alpha} \cdot \mathrm{IoU}^{1-\alpha},\; 0.01\right)$$
  with negative weights $p^2$. This explicitly calibrates detection confidence to localization accuracy: poorly localized boxes receive lower scores than well-localized boxes.
- **Milestone 02:** Explicitly sets `ia_bce_loss=False` (`milestone02/model.py:74`), falling back to plain `sigmoid_focal_loss` (`criterion.py:752-779`) where every matched prediction gets binary target `1.0` regardless of box/trajectory error.
- **Observed consequence:** Under Milestone 02's strict fixed-FP calibration (`≤ 0.5 FP/spectrum` at `1.5 px` tolerance), poorly localized peaks still score `0.92–0.95` (see Section 5), pushing the calibrated threshold up to `~0.955` and suppressing true detections.

#### 3. Full Random Initialization of DINOv2 ViT-S Backbone (`milestone02/model.py:73`)
- **Upstream RF-DETR:** Published checkpoints (`rf-detr-nano.pth`, `rf-detr-keypoint-preview-xlarge.pth`) are pretrained on Objects365/COCO. When `pretrain_weights=None`, `build_model` sets `load_dinov2_weights = (args.pretrain_weights is None)` (`rfdetr/models/lwdetr.py:836`).
- **Milestone 02:** Passes `pretrain_weights=None` to `RFDETRNanoConfig` (`patch_size=16`, `positional_encoding_size=16`, implied resolution `256`). Inside `DinoV2.__init__` (`rfdetr/models/backbone/dinov2.py:162-181`), both checks `implied_resolution != 518` and `patch_size != 14` fire warnings and force `load_dinov2_weights = False`.
- **Consequence:** A 12-layer ViT-S (`dinov2_windowed_small`) + C2f projector + 2-layer deformable decoder is trained completely from scratch for only 30 epochs × 512 samples = 15,360 samples (7,680 steps) with `batch_size=2` and no warmup. Vision Transformers trained from scratch without warmup, LR decay, or EMA typically converge poorly, especially on fine sub-patch spatial features.

#### 4. Head A Mismatch with Upstream RF-DETR Keypoint (`milestone02/model.py:65-85`, `milestone02/train.py:230-236`)
Comparing Head A against `RFDETRKeypointPreviewConfig` (`rfdetr/config.py:1196-1215`) and `KeypointTrainConfig` (`rfdetr/config.py:1886-1920`):
- **Missing dual projector:** Upstream RF-DETR Keypoint sets `dual_projector=True` and `dual_projector_kp_only=True`, giving keypoint cross-attention its own `MultiScaleProjector` (`backbone.py:116-126`, `transformer.py:897-899`). Head A leaves `dual_projector=False`.
- **Shallower decoder & coarser spatial grid:** Upstream Keypoint uses `dec_layers=4`, `patch_size=12`, `resolution=576` (`48×48` feature grid). Head A inherits Nano's `dec_layers=2`, `patch_size=16`, and shrinks resolution to `256` (`16×16` grid).
- **Disabled NLL uncertainty head & bypassed `PostProcess`:** Upstream `KeypointTrainConfig` sets `keypoint_nll_loss_coef=1.0` and `cls_loss_coef=2.0`. Head A uses base `TrainConfig` (`cls_loss_coef=1.0`) and forces `keypoint_nll_loss_coef=0` (`model.py:84`). Channels `4:7` of `keypoint_embed` (the 3 Cholesky precision outputs) remain allocated in the model but receive zero gradient. At inference, `train.py:234-236` bypasses `PostProcess._postprocess_keypoints` (`postprocess.py:422-508`), which normally fuses detection confidence with predicted keypoint covariance trace (`trace_alpha=0.2`).
- **Note on keypoint L1 scaling with tiny surrogate boxes:** Upstream `compute_l1_keypoint_loss` (`rfdetr/models/heads/keypoints.py:278`) divides per-keypoint L1 error by `sqrt(box_area)`. Because a stationary peak's `BOX_MARGIN_XY = [2.0, 2.0]` produces a `4×4 px` box (`sqrt(area) = 4/256 = 0.015625`), Head A's keypoint L1 loss is effectively amplified by ~64× (matching OKS-like box-relative scaling), whereas moving peaks have larger boxes and proportionally smaller per-pixel L1 weight. This is upstream behavior, but its interaction with the 2 px margin is important to keep in mind.
- **Note on constant visibility targets:** `training_target` sets all 6 trajectory points to visibility `2` (`model.py:26`), while `keypoint_findable_loss_coef=1` and `keypoint_visible_loss_coef=1` remain active in both loss and matcher. These supervise trivial constant `1.0` targets; harmless once saturated, though they contribute to early matcher cost and loss scale.

#### 5. Custom Training Loop Drops Upstream Optimization Recipe (`milestone02/train.py:112-201`)
Upstream `RFDETRModelModule` (`rfdetr/training/module_model.py`, `param_groups.py`, `callbacks/ema.py`) uses a tightly tuned ViT+DETR training recipe; `milestone02/train.py` replaces it with a minimal loop that diverges on six axes:
1. **No `get_param_dict`:** Upstream applies `lr_encoder=1.5e-4`, `lr_component_decay=0.7` (`0.7^2` on encoder, `0.7` on decoder), `lr_vit_layer_decay=0.8`, and **sets `weight_decay=0.0` on `bias`, `norm`, `embeddings`, `pos_embed`, `rel_pos`, and `gamma` (DINOv2 LayerScale)** (`backbone.py:209-267`, `param_groups.py:99-157`). `train.py:115-117` uses a single flat `AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)` that decays LayerNorm, biases, positional embeddings, and LayerScale parameters.
2. **No LR warmup or decay schedule:** Upstream builds a step-level `LambdaLR` with warmup and step/cosine decay (`module_model.py:307-349`). `train.py` holds `lr=2e-4` constant for all 30 epochs.
3. **No EMA:** Upstream defaults to `use_ema=True` (`ema_decay=0.993`, `ema_tau=100`) and evaluates/checkpoints the EMA model (`module_model.py:1353-1387`, `callbacks/ema.py`). `train.py` has no EMA; combined with `batch_size=2` and constant `lr=2e-4`, weights oscillate across epochs (visible in `A_single/history.json`, where `validation_loss` bounces between `3.40` and `3.66` in epochs 20–30).
4. **10× looser gradient clipping:** Upstream uses `clip_max_norm=0.1` (`config.py:1494`). `train.py:158-160` clips at `1.0`.
5. **FP16 instead of native BF16:** Upstream `amp_dtype="auto"` checks compute capability `>= 8.0` (`config.py:270-296, 1331`) and selects `bf16-mixed` on the RTX 3060 (Ampere, sm_86), avoiding `GradScaler` and FP16 overflow in `bbox_reparam`'s `exp()`. `train.py:118-119, 150` forces `torch.float16` + `GradScaler`; `A_single/history.json` records 2 skipped updates in epoch 24.
6. **Tiny effective batch size & noisy checkpoint selection:** `baselines.yaml:9` uses `batch_size=2` with no gradient accumulation (using only `~599 MiB` of the 12 GiB RTX 3060 VRAM, vs upstream's target effective batch size `16`), and selects `best.pt` by raw loss on just `16` validation scenes (`baselines.yaml:7`) instead of EMA detection/trajectory metrics.

---

### 3.2 Head B Implementation Audit (`milestone02/model.py:30-55, 106-130`)

Head B (`BoxOffsetDetector`) is intentionally a custom bridge baseline, not an upstream RF-DETR head. Several implementation details make it structurally weaker and less aligned with RF-DETR's design than necessary:

1. **Final-layer-only offset supervision:** `BoxOffsetDetector.forward` hooks `self.detector.class_embed` and extracts only `inputs[0][-1]` (last decoder layer post-norm features, `[B, Q, 256]`). Intermediate decoder layers (`aux_outputs`) and encoder proposals (`enc_outputs`) receive no trajectory supervision, unlike upstream RF-DETR's box/mask/keypoint heads.
2. **Matcher ignores trajectory error:** `training_loss` runs `criterion(output, targets)` using only box + class matching cost, then reuses `assignments[0]` (final layer assignment) to supervise `anchor_error` and `offset_error`. For crowded pairs with overlapping surrogate boxes, the matcher cannot distinguish trajectories by motion direction or endpoints.
3. **Weak relative trajectory loss weight & no box-scale normalization:**
   - `anchor_error` and `offset_error` (`model.py:126-129`) take `.mean()` over all `(matched_peaks, times, 2)` in normalized `[0, 1]` coordinates and multiply by `10`.
   - A 2 px error (`2/256 = 0.0078`) contributes only `0.078` to the loss—dwarfed by multi-layer `loss_ce + 5*loss_bbox + 2*loss_giou` (total loss `~2.9–6.9`), and ~64× softer per pixel than Head A's `1/sqrt(area)`-normalized keypoint L1 on small boxes.
   - `offset_head` predicts raw image-normalized deltas rather than `ref_wh`-scaled deltas (`bbox_reparam` / `keypoint_embed` style).
4. **Matcher hook disables upstream `_match_many` fast path:** `criterion.matcher.register_forward_hook(...)` (`model.py:108`) causes `SetCriterion.forward` (`rfdetr/models/criterion.py:1332`) to set `fast_path_safe = False` and fall back to per-layer matcher calls. The captured `assignments[0]` *is* correctly the final decoder layer (`matched_outputs[0]` in `criterion.py:1311`), so assignment indexing is mathematically valid, just slower and coupled to internal hook behavior.
5. **Zero-target batch edge case:** `torch.cat([output["trajectory"][b, p] ...]).abs().mean()` (`model.py:117-129`) will produce `NaN` if a batch ever has 0 targets (currently prevented by dataset bounds `n >= 4`, but fragile).

---

### 3.3 Subtle / Latent Consistency Issues

1. **`criterion.eval()` is never called (`milestone02/train.py:98-109`):**
   - In upstream `RFDETRModelModule`, `self.criterion` is a submodule of the `LightningModule`, so `.eval()` toggles both `model` and `criterion`.
   - In `train.py`, `model` and `criterion` are standalone objects, and `validation_loss` calls only `model.eval()`.
   - Currently masked because `group_detr=1`. If `group_detr > 1` is enabled later, `model.eval()` outputs `num_queries` (1 group) while `criterion` (still in `.train()` mode) checks `self.group_detr` (`criterion.py:597, 1287`), crashing or mis-slicing the matcher and inflating `num_boxes` by `group_detr×`.
2. **Unused keypoint matcher coefficients on Head B (`milestone02/model.py:78-85`):**
   - `build()` passes `keypoint_l1_loss_coef=1`, `keypoint_findable_loss_coef=1`, `keypoint_visible_loss_coef=1` in `TrainConfig` even when `head == "B"`. Upstream `build_matcher` stores these on `criterion.matcher` (`matcher.py:1151-1153`), though `HungarianMatcher.forward` skips them because `"pred_keypoints"` is absent from Head B's output dict (`matcher.py:946`).
3. **`num_classes=1` → 2 output logits (`lwdetr.py:810`):**
   - Upstream `build_model` allocates `args.num_classes + 1 = 2` class logits (index `0` for class 0, index `1` unused background slot).
   - `milestone02/model.py:24` assigns label `0` to peaks, and `milestone02/train.py:235` reads `pred_logits[0, :, 0].sigmoid()`. This is consistent with upstream's `num_classes + 1` convention (and matches `_aggregate_keypoint_class_logits` in `lwdetr.py:426-451`), though note that two-stage proposal ranking (`transformer.py:744`) takes `max(-1)` over both slots.

---

### 3.4 What IS Consistent with Original RF-DETR

- **Exact upstream architecture & math:** `LWDETR`, `WindowedDinov2WithRegistersBackbone`, `MultiScaleProjector` (C2f + LayerNorm), `Transformer` / `TransformerDecoder` / `MSDeformAttn`, `SetCriterion`, and `HungarianMatcher` are used directly from upstream `rfdetr` (`b7c1d726`).
- **Two-stage & box parameterization:** `two_stage=True`, `bbox_reparam=True`, `lite_refpoint_refine=True`, `aux_loss=True` (supervising final layer, intermediate decoder layer `_0`, and `_enc`), and matcher/loss weights (`set_cost_class=2`, `set_cost_bbox=5`, `set_cost_giou=2`, `bbox_loss_coef=5`, `giou_loss_coef=2`, `focal_alpha=0.25`) all match upstream defaults (`rfdetr/models/_defaults.py`).
- **Coordinate conventions:** `training_target` (`model.py:19-27`) supplies normalized `(cx, cy, w, h)` boxes and normalized `(x, y, vis)` keypoints divided by `IMAGE_SIZE` (`256`), and `train.py:230-243` rescales predictions and `enc_outputs["pred_boxes"]` back by `IMAGE_SIZE`. This matches `rfdetr/datasets/transforms.py:92-100` and `rfdetr/models/postprocess.py:444-445`.
- **Single-channel input handling:** Replicating 1 channel to 3 and normalizing by channel-0 peak amplitude (`train.py:83-86`) is a reasonable domain-specific choice for signed NMR spectra trained from scratch (note: if pretrained RGB/DINOv2 weights are later enabled, ImageNet normalization or `num_channels` adaptation would need to be revisited).

---

## 4. Empirical Corroboration from Completed Milestone 02 Runs

Summary of the four completed GPU runs in `outputs/02_crowding/` (`30` epochs, `resolution=256`, `queries=100`, `batch_size=2`, `lr=2e-4`, RTX 3060):

| Run | Best Epoch | Train Loss (ep 1 → 30) | Best Val Loss | Calib Threshold (`≤0.5 FP`) | Test Local Peak Recall (0.25–3.0 LW) | Test Cluster Recovery (all levels) | Test Proposal Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_single` | 26 | 10.831 → 3.567 | 3.405 | **0.9553** | 1.6% – 3.5% | **0.0%** | 84.8% – 88.7% |
| `A_paired` | 30 | 11.210 → 3.609 | 3.508 | **0.9416** | 1.6% – 2.7% | **0.0%** | 82.4% – 87.9% |
| `B_single` | 29 | 6.908 → 2.975 | 2.843 | **0.9536** | 3.1% – 4.7% | **0.0%** | 85.2% – 86.3% |
| `B_paired` | 29 | 6.838 → 2.959 | 2.780 | **0.9571** | 1.6% – 3.1% | **0.0%** | 85.2% – 88.3% |

A read-only CPU forward pass of `A_single/best.pt` and `B_single/best.pt` on test scene `index=0` (`arm="local"`, `level=3.0` LW, 8 peaks) explains why recall collapses despite ~86% proposal coverage:

- **Peak detection itself is working:** Both `A_single` and `B_single` output `8` queries with score `> 0.5` on the 8-peak scene; for `A_single`, the top 8 queries map 1-to-1 to all 8 distinct ground-truth peaks (`nearest_GT_idx = [6, 5, 3, 2, 7, 4, 0, 1]`), and initial-time `t0` errors are mostly `0.2–1.1 px`.
- **Trajectory motion is severely underfit:** Ground-truth end-to-end peak displacements on that scene are `[0.33, 3.15, 3.88, 0.00, 2.08, 4.91, 0.00, 5.00] px`, whereas:
  - `A_single` predicts displacements `[0.36, 0.31, 0.13, 1.01, 1.37, 0.37, 0.07, 0.41] px` → late-time (`t5`) errors of `3.75–4.50 px` on moving peaks.
  - `B_single` predicts displacements `[0.99, 0.53, 0.08, 0.08, 0.08, 0.08, 0.08, 0.85] px` → late-time (`t5`) errors of `2.37–4.61 px` on moving peaks.
- **Uncalibrated scores kill recall:** Because `ia_bce_loss=False` (and Head A has no NLL/trace fusion), predictions with `2.7–4.0 px` max trajectory error still receive scores of **`0.921–0.954`** (virtually indistinguishable from stationary peaks with `0.22 px` error at `0.953`). Under the `1.5 px` admissibility gate, those high-scoring moving peaks count as false positives during calibration, pushing the score threshold above `0.95` and eliminating almost all detections.

This means the current `0.0%` cluster recovery in Milestone 02 reflects **under-trained, non-canonical RF-DETR baselines** rather than the true crowding transition of RF-DETR.

---

## 5. Note on Original Deformable DETR Lineage ("DF-DETR")

In case "DF-DETR" in the audit request also meant comparing against original **Deformable DETR** (Zhu et al., ICLR 2021), note that RF-DETR inherits `MSDeformAttn` and two-stage query proposals from Deformable DETR (via Conditional DETR and LW-DETR), but intentionally differs in several architectural ways:

| Aspect | Original Deformable DETR (2021) | RF-DETR Nano (`LWDETR`) used here |
|---|---|---|
| Backbone & encoder | ResNet-50 + 6-layer multi-scale deformable transformer encoder (`C3–C5` + `P6`, 4 levels) | Windowed DINOv2 ViT-S (12 layers) + single-scale `P4` C2f projector (no separate deformable encoder) |
| Decoder depth & points | 6 decoder layers, `dec_n_points=4`, `n_levels=4` | 2 decoder layers (`dec_layers=2`), `dec_n_points=2`, `n_levels=1` (`P4`) |
| Reference-point refinement | Iterative bounding-box refinement across decoder layers (`lite_refpoint_refine=False`) | Single-step lite reference refinement (`lite_refpoint_refine=True`, `transformer.py:1117-1122, 1167`) |
| Box parameterization | Additive logit-space delta `(delta + ref_unsigmoid).sigmoid()` | Multiplicative/exponential `bbox_reparam=True` (`cxcy = dx*w + cx`, `wh = exp(dw)*w`, `lwdetr.py:526-530`) |
| Classification loss | Sigmoid focal loss (`alpha=0.25, gamma=2`) | Upstream RF-DETR uses IA-BCE (`ia_bce_loss=True`); Milestone 02 disabled it, reverting to Deformable-DETR-style focal loss |
| One-to-many training | None (1-to-1 Hungarian only) | Upstream RF-DETR uses Group DETR (`group_detr=13`); Milestone 02 disabled it (`group_detr=1`) |

---

## 6. Recommended Alignment Checklist (For Next Iteration)

Ordered by expected impact on fidelity to original RF-DETR and resolving the Milestone 02 training collapse (no code has been changed in this audit):

1. **Re-enable RF-DETR's core training mechanisms in `milestone02/model.py`:**
   - Set `ia_bce_loss=True` (couples confidence scores to localization accuracy).
   - Set `group_detr=13` (and ensure `criterion.eval()` / `criterion.train()` is toggled alongside `model.eval()` / `model.train()`, and verify `queries * group_detr` fits VRAM).
2. **Adopt upstream RF-DETR optimization in `milestone02/train.py`:**
   - Use `rfdetr.training.param_groups.get_param_dict` (or at minimum zero weight decay on norms/biases/embeddings/LayerScale + differential encoder/decoder LRs).
   - Add linear warmup + cosine (or step) LR schedule.
   - Add EMA (`decay=0.993`, `tau=100`) and evaluate/checkpoint the EMA model.
   - Tighten gradient clipping to `clip_max_norm=0.1`.
   - Switch mixed precision from FP16 + `GradScaler` to `bf16` on RTX 3060 (native Ampere BF16).
   - Increase `batch_size` (e.g., 8 or 16, well within the 12 GiB RTX 3060 budget given current `~600 MiB` peak at `batch_size=2`) and/or increase training steps/epochs for from-scratch ViT convergence, or test pretrained RF-DETR / DINOv2 initialization.
3. **Align Head A with RF-DETR Keypoint (`RFDETRKeypointPreviewConfig` / `KeypointTrainConfig`):**
   - Enable `keypoint_nll_loss_coef=1.0`, `cls_loss_coef=2.0`, and use `PostProcess._apply_keypoint_trace_fusion` at evaluation.
   - Consider testing `dec_layers=4`, `dual_projector=True`, `dual_projector_kp_only=True`, and finer spatial resolution/patching (`patch_size=12` or `resolution=384+`) so small 4–8 px peak trajectories are not compressed inside a single `16×16` patch.
4. **Strengthen Head B for a fair comparison:**
   - Apply `offset_head` (and trajectory loss) to auxiliary decoder layers as well as the final layer, increase or normalize the trajectory loss weight to match box/keypoint loss scale, and handle empty-target batches safely.
5. **Improve validation & checkpoint selection:**
   - Increase `validation_samples` beyond `16` and select `best.pt` using peak/cluster recovery (or trajectory RMSE at a fixed FP budget) rather than raw validation loss.
