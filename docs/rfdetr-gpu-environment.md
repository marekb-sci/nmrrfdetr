# RF-DETR training environment and geometry pilot

The separate checkout at `/data_hdd/mbuk/nmr/projects/03_grzanie/rfdetr/rf-detr-nmr` developed a generated-data workflow with synthetic circles, rectangles and crosses. The overlap with this project is the RF-DETR implementation and the training environment. Milestone 02 already supplies the States FID simulator, time-ordered trajectories, surrogate boxes, offset head and NMR recovery metrics.

The checkout's changes from the upstream revision through `ae048c03` add a generated-data workflow, experiments and environment setup alongside the model code. The imported training builders and native keypoint head come from upstream revision `b7c1d72626e8786ef02cc2fd28b4a7526baf0134`. The GPU uv project pins that revision directly. [Upstream RF-DETR revision](https://github.com/roboflow/rf-detr/commit/b7c1d72626e8786ef02cc2fd28b4a7526baf0134)

The useful parts carried over are the CUDA 12.6 package pins and driver compatibility, tracking skipped FP16 updates, and reporting peak PyTorch GPU memory. Install the GPU environment with `uv sync --project environments/gpu --locked` from the repository root. Its dependencies and lock are independent of the root CPU environment. The lock targets Linux x86-64 and Python 3.12. It includes `torch-hungarian`, which provides the `torch_linear_assignment` module used by RF-DETR during training.

The lock passed `uv lock --check`. The pinned RF-DETR wheel built successfully, and all four milestone 02 CPU smoke runs passed using that RF-DETR source and the versions from the locked environment. A fresh sync requires package downloads because the sandbox cache lacked some CUDA wheels.

## What the source experiments verified

On the RTX 3060 with driver 560.35.03, the source checkout used PyTorch 2.8.0+cu126, torchvision 0.23.0+cu126 and Triton 3.4.0. Two geometry runs trained RF-DETR Small at 512 × 512 on 100–200 objects per image for 10 epochs of 64 images. Batch size was two with FP16. Each run completed 320 optimizer updates with no skips.

| Geometry mode | Validation loss, first to final | Peak allocated GPU memory |
| --- | --- | --- |
| Boxes | 8.0420 → 3.1316 | 1047.3 MiB |
| Keypoints | 18.9986 → 5.5482 | 1169.4 MiB |

These are execution checks from the source checkout's `TRAINING_RESULTS.md` at revision `ae048c03`. The geometry checkpoints and figures are still in that checkout. NMR accuracy and resource use will be measured with the current project's data and training batch. See [Milestone 02](milestones/02_crowding-benchmark.md) for the commands.
