# Milestone 01 — peak trajectory example

From the repository root, use uv to install the project dependencies into its own `.venv` and run the example. Python 3.12 is used below. The project requires Python 3.10 or later.

```bash
uv sync --python 3.12
uv run python -m demonstrations.01_peak_trajectories
```

You can run these commands directly from the project root without activating `.venv`. The demo runs on CPU, renders the three scenes, reads back the saved arrays, and checks them against an independent seeded rerender. Use `--output PATH` to choose another output directory.

The sandbox created the project-local `.venv` with Python 3.12.13. It could not reach PyPI to install dependencies. The example was verified with the installed `nmrheating` environment and the uv executable inside the local Snap installation. The tested offline command for this workspace was

```bash
UV_CACHE_DIR=/tmp/rfdetr-uv-cache MPLCONFIGDIR=/tmp/rfdetr-matplotlib \
VIRTUAL_ENV=/home/mbuk/miniconda3/envs/nmrheating \
/snap/astral-uv/current/bin/uv run --offline --no-sync --active python -m demonstrations.01_peak_trajectories
```

## What to open

Each folder under `outputs/01_peak_trajectories/` contains a local overlay of all six views, the source arrays, and metadata.

| Scene folder | What the labels show |
| --- | --- |
| `stationary_peak` | All six target times share the same position. |
| `nearly_coincident_curves` | Two distinct bent paths stay within one linewidth of each other using separation scaled by the two axis widths. |
| `shared_start_late_divergence` | Two paths share a start, then their separation grows as the square of the visible time fraction. |

- `overlay.png` shows clean and noisy rows with standard, early-weighted and late-weighted columns. Each color and marker identifies a target time. The solid and dashed lines link each peak's ordered targets. The panels share an intensity scale and use the original crop coordinates.
- `scene.npz` contains `clean_single`, `noisy_single` shaped `[1, 256, 256]` and `clean_multi`, `noisy_multi` shaped `[3, 256, 256]`. Images are real, float32 and in raw processed intensity units.
- `targets_xy_px` is shaped `[peaks, 6, 2]` in `(x column, y row)` order. `targets_f1_f2_hz` has the same shape in `(f1 indirect, f2 direct)` order. `target_amplitudes` records process-time amplitude before the FID damping.
- The same archive saves the clean and noisy FID pairs as `[cosine/sine, indirect increment, direct sample]` and includes the target times, scan times, evolution times, and cropped frequency axes. `metadata.json` logs the scene seed, trajectory parameters, array conventions, and processing settings.

These are fixed review fixtures with one noise realization per scene. Keep a scene's clean/noisy views and all channels together in any later split.

## Trace from acquisition to pixels

The reference notebook calls `CroppedNMRDataGenerator.generate_sample(n_peaks=3)`. Its hard-coded experiment YAML, normalizer and plotting package are external. I ran the same dataset entry point directly from the supplied [GLmix YAML](../../reference_code/spectra_generation/eth_exp_long_run-GLmix-gb3.yaml), using the included generator classes and the reference exponential and constant-amplitude models. At seed 700000 this yielded two complex `128 × 1024` FIDs, a real `256 × 1024` spectrum, and a `256 × 256` crop. The localization-only tuple contained the input image `[1, 256, 256]`, pixel and relative labels each `[3, 6]` (three flattened `row, column` pairs), and empty auxiliary features `[3, 0]`. For example, the first peak's three ordered crop positions were approximately `(72.342, 58.410)`, `(71.620, 54.953)` and `(70.317, 48.716)` in reference row/column order.

1. **Process time**. The modular simulator evaluates the process at `T[k] = k × 2.3 s`. The first eight individual scans are dummies. Visible increment `i` takes its cosine state from scan `8 + 2i` and its sine state from scan `9 + 2i`. The first and last visible times are 18.4 s and 604.9 s. The crop generator evaluates the curve at exact fractions of that interval, including between scans. The reference fractions are `0, 0.0625, 1`. The demo also samples `0.25, 0.5, 0.75`.
2. **FID synthesis and noise**. For indirect increment `i` and direct sample `j`, the respective evolution times are `t1 = i / 2191.06005859375` and `t2 = j / 9615.384765625` seconds. The FID uses the frequencies and amplitude evaluated at that scan's process time. The simulator applies calibrated Gaussian–Lorentzian damping once along each evolution dimension. The example uses target FWHM values of 29 Hz for f1 and 26 Hz for f2, with Gaussian fraction 0.5. It supplies smooth sigmoid amplitude gains separately, with a constant gain for the stationary peak. The reference YAML adds Gaussian noise to processed images. For this demonstration the existing simulator instead adds seeded complex Gaussian noise to the FID, so every processed channel sees the same noise realization. The demo fixes all phases at zero.
3. **Processing**. The reference processor interleaves States scans, applies direct-axis solvent filtering and a shifted sine bell, and uses a shifted inverse FFT with phasing and real extraction. It then joins cosine and sine into complex indirect time data, windows that axis, zero-fills it to 256, and takes the shifted inverse FFT, phase and real part. The standard shifted sine bell has `off=0.5, end=1, pow=1, c=0.5` on both axes. Both alternative channels start from the same direct-processed data and vary only the indirect window. The early window raises the standard sine bell to power 4. The late window uses `off=0.10, end=0.90, pow=3`, peaking halfway through the acquired increments. These are separately weighted whole spectra. Each indirect window value weights both States scans at an increment, and the original FID damping contributes to the effective weights.
4. **Image coordinates**. The transformed array starts at positive carrier-relative Hz on each axis and frequencies decrease with index. Rows are f1 and columns are f2. The crop starts at full-spectrum `(row=0, column=129)`. For each axis the mapper subtracts the first bin frequency, divides by the signed bin step of the processed grid, and subtracts the crop origin. The demo exports `(column, row)` as `(x, y)`, with integer coordinates at the centers of pixels. Render with `origin="upper"` to match the overlay. The reference config describes a max-height normalizer and a softmax preprocessor that supplies eight channels plus the original image to its legacy model. The saved inputs here use the dataset intensity scale, with one or three physical window channels.

The demo substitutes fixed curves `a + u*d + 4*u*(1-u)*b`, with parameters in carrier-relative Hz and `u` measured from the first to the last visible scan. Dummy scans hold the initial position. The midpoint is `a + d/2 + b`, and the final point is `a+d`. The shared-start scene sets `b=-d/4` for both peaks, yielding `a + u²*d`.

## Acceptance and physical assumptions

The command checks each saved scene for deterministic reruns at `rtol=1e-5, atol=1e-6` (the reference process-grid tolerance), bitwise equality of the shared standard channel, bitwise equality of the reference standard and split processing routes, target shape and time order, identical clean/noisy labels, the prescribed endpoints and midpoint, and crop-axis mapping. Two command invocations produced byte-identical arrays, metadata and overlays in the verified environment. The stationary label is exactly constant. The strongest clean standard pixel was `(121, 163)` for the label `(121.017, 163.051)`, within the half-pixel acceptance bound on both axes.

The synthetic timing is explicit in the code. Applying it to a measured spectrum requires the actual pulse-program scan order and timestamps relative to the heating or other process trigger. In particular, verify whether 2.3 s is the complete trigger-to-trigger spacing including pulses, t1, acquisition and any overhead, which eight dummy scans precede the visible data, and whether each cosine run immediately precedes its sine run. The simulator evaluates one process state per run and uses the phase convention in the supplied States code. The spectrometer's quadrature and phase-cycle settings are needed to verify any States-TPPI sign alternation or reordering in raw experimental data. Carrier frequencies, chemical-shift references and the experimental processing configuration are required to transfer these carrier-relative Hz and crop coordinates to experimental ppm axes.
