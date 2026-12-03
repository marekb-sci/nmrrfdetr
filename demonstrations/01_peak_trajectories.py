"""Generate three fixed trajectory scenes and check their saved examples."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml
from matplotlib import pyplot as plt

from reference_code.spectra_generation.torch_data_generator_v2 import (
    AcquisitionGrid,
    BaseTrajectory,
    CroppedNMRDataGenerator,
    FrequencyOffsets,
    ModularNMRSimulator,
    NMRDataGenerator,
    SigmoidAmplitude,
    SpectrumParametersSampler,
    SpectrumProcessor,
    frequency_axis,
    process_ft1_numpy,
    process_states_numpy,
)

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference_code/spectra_generation/eth_exp_long_run-GLmix-gb3.yaml"
FRACTIONS = (0.0, 0.0625, 0.25, 0.5, 0.75, 1.0)
LINEWIDTH = {"fwhm1": 29.0, "fwhm2": 26.0, "mix_gaussian": 0.5}
NOISE_STD = 0.22  # Per real/imaginary component of the acquired FID.
DIRECT_DEFAULTS = dict(p0=0.0, p0_sigma=0.0, p1=0.0, sol_fl=16, sol_fs=1, sin_pod=True)
INDIRECT_DEFAULTS = dict(p0_indirect=0.0, p1_indirect=0.0, normalize=False)
WINDOWS = {
    "standard": dict(off=0.5, end=1.0, pow=1.0, c=0.5),
    "early": dict(off=0.5, end=1.0, pow=4.0, c=0.5),
    "late": dict(off=0.10, end=0.90, pow=3.0, c=0.5),
}
RTOL, ATOL = 1e-5, 1e-6  # Same as reference process-grid validation.


@dataclass(frozen=True)
class Peak:
    start_hz: tuple[float, float]  # (f1, f2)
    displacement_hz: tuple[float, float]
    bend_hz: tuple[float, float]
    a0: float
    gain_drop: float


@dataclass(frozen=True)
class Scene:
    name: str
    seed: int
    peaks: tuple[Peak, ...]


SCENES = (
    Scene("stationary_peak", 700001, (Peak((-300, 2460), (0, 0), (0, 0), 1.0, 0.0),)),
    Scene(
        "nearly_coincident_curves",
        700002,
        (
            Peak((170, 2470), (22, 30), (2, -5), 1.0, 0.12),
            Peak((174, 2475), (24, 34), (-3, 4), 0.83, 0.20),
        ),
    ),
    Scene(
        "shared_start_late_divergence",
        700003,
        (
            Peak((-65, 2520), (34, 60), (-8.5, -15), 1.0, 0.22),
            Peak((-65, 2520), (-30, -60), (7.5, 15), 0.87, 0.08),
        ),
    ),
)


class QuadraticTrajectory(BaseTrajectory):
    def __init__(self, visible_start_s, visible_duration_s):
        super().__init__(amplitude_model=SigmoidAmplitude())
        self.start_s = visible_start_s
        self.duration_s = visible_duration_s

    def _compute_frequency_offsets(self, t, params):
        u = ((t - self.start_s) / self.duration_s).clamp(0, 1)
        d1, d2 = params["displacement_hz"]
        b1, b2 = params["bend_hz"]
        bend_weight = 4 * u * (1 - u)
        return FrequencyOffsets(u * d1 + bend_weight * b1, u * d2 + bend_weight * b2)


def fixed_peak_sampler(scene, model):
    """Supply named peaks in the reference dataset sampler's format."""
    starts = torch.tensor([peak.start_hz for peak in scene.peaks], dtype=torch.float32)
    deltas = torch.tensor(
        [peak.displacement_hz for peak in scene.peaks], dtype=torch.float32
    )
    bends = torch.tensor([peak.bend_hz for peak in scene.peaks], dtype=torch.float32)
    amplitudes = torch.tensor([peak.a0 for peak in scene.peaks])
    drops = torch.tensor([peak.gain_drop for peak in scene.peaks])

    def sample(n_peaks, generator=None):
        if n_peaks != len(scene.peaks):
            raise ValueError(f"{scene.name} requires {len(scene.peaks)} peaks")
        # The sampler API calls the base coordinates "steady" for exponential
        # trajectories. Here the base coordinates are at the first visible scan.
        return dict(
            positions_hz=starts.numpy(),
            f1_steady=starts[:, 0, None, None],
            f2_steady=starts[:, 1, None, None],
            a0=amplitudes[:, None, None],
            curve_params=dict(
                displacement_hz=deltas.T[:, :, None, None],
                bend_hz=bends.T[:, :, None, None],
            ),
            amplitude_params=dict(
                decay=drops[:, None, None],
                t0=model.start_s + 0.55 * model.duration_s,
                tau_a=0.12 * model.duration_s,
            ),
            peak_table={},
        )

    return sample


def reference_settings():
    crop = yaml.safe_load(REFERENCE.read_text())["data"]["train"]["dataset"]
    acquisition = crop["full_generator"]["simulator"]
    grid = {
        key: value for key, value in acquisition["grid"].items() if key != "_target_"
    }
    processor = acquisition["processor"]
    direct = DIRECT_DEFAULTS | {
        key: processor[key] for key in ("direct_pad_to_length", "apply_sol")
    }
    indirect = INDIRECT_DEFAULTS | {
        key: processor[key] for key in ("indirect_pad_to_length", "normalize")
    }
    return grid, acquisition["dummy_scans"], direct, indirect, crop


def render_scene(scene):
    grid_settings, dummy_scans, direct, indirect, crop = reference_settings()
    grid = AcquisitionGrid(**grid_settings)
    processor = SpectrumProcessor(**direct, **indirect, **WINDOWS["standard"])
    simulator = ModularNMRSimulator(grid, dummy_scans=dummy_scans, processor=processor)
    scan_times = simulator.required_process_time[0, :, 0]
    visible = scan_times[dummy_scans:]
    model = QuadraticTrajectory(visible[0].item(), (visible[-1] - visible[0]).item())
    sampler = fixed_peak_sampler(scene, model)
    origin = tuple(crop["crop_origin_px"])
    height, width = crop["crop_shape"]
    row, col = origin
    crop_slice = np.s_[row : row + height, col : col + width]
    arrays = {}
    for view, noise_std in (("clean", 0.0), ("noisy", NOISE_STD)):
        full = NMRDataGenerator(
            simulator,
            model,
            peak_sampler=sampler,
            spectrum_sampler=SpectrumParametersSampler(
                n_peaks=len(scene.peaks),
                noise_std=noise_std,
                **LINEWIDTH,
            ),
            output=("spectrum", "fid", "trajectories_raw"),
            dataset_length=1,
            seed=scene.seed,
        )
        dataset = CroppedNMRDataGenerator(
            full,
            crop_shape=(height, width),
            crop_origin_px=origin,
            constrain_peaks=False,
            target_time_fractions=FRACTIONS,
            localization_only=True,
        )
        sample = dataset.sample_at_index(0)
        standard = sample.spectrum.numpy()
        # FT2 is shared by all windows. The reference already computed the
        # standard channel; only the additional FT1 finishes are needed here.
        fid = sample.full_sample.fid
        ft1 = process_states_numpy(
            *fid, **direct, **WINDOWS["standard"], return_ft1=True
        )
        channels = [standard]
        for name in ("early", "late"):
            alternate = process_ft1_numpy(ft1, **indirect, **WINDOWS[name])
            channels.append(alternate.numpy()[crop_slice].astype(np.float32))
        arrays[f"{view}_single"] = standard[None]
        arrays[f"{view}_multi"] = np.stack(channels)
        arrays[f"{view}_fid"] = torch.stack(fid).numpy()
        # Audit that the reference route and the split FT2/FT1 route agree.
        split_standard = process_ft1_numpy(ft1, **indirect, **WINDOWS["standard"])
        np.testing.assert_array_equal(
            standard, split_standard.numpy()[crop_slice].astype(np.float32)
        )
        targets = sample.full_sample.trajectory_at_times(sample.target_times_s)
        labels = {
            "targets_xy_px": sample.positions_px.numpy()[..., ::-1].copy(),
            "targets_f1_f2_hz": torch.stack(
                (targets.f1[..., 0], targets.f2[..., 0]), dim=-1
            ).numpy(),
            "target_amplitudes": targets.amp[..., 0].numpy(),
            "target_times_s": sample.target_times_s.numpy(),
        }
        if view == "noisy":
            for key, value in labels.items():
                np.testing.assert_array_equal(arrays[key], value)
        arrays.update(labels)

    n_row, n_col = simulator.spectrum_shape
    arrays.update(
        f1_hz=frequency_axis(n_row, grid.sw1)[row : row + height],
        f2_hz=frequency_axis(n_col, grid.sw2)[col : col + width],
        target_time_fractions=np.array(FRACTIONS),
        states_scan_times_s=np.stack(
            [
                traj.time.flatten().numpy()
                for traj in sample.full_sample.trajectories_raw
            ]
        ),
        t1_evolution_s=grid.t1.flatten().numpy(),
        t2_evolution_s=grid.t2.flatten().numpy(),
    )
    metadata = {
        **asdict(scene),
        "reference_config": str(REFERENCE.relative_to(ROOT)),
        "acquisition_grid": grid_settings,
        "dummy_scans": dummy_scans,
        "visible_scan_indices": [dummy_scans, dummy_scans + 2 * grid.n1 - 1],
        "linewidth_calibration": LINEWIDTH,
        "amplitude_modulation": {
            "model": "sigmoid",
            "center_fraction": 0.55,
            "tau_fraction": 0.12,
        },
        "noise": {
            "source": "complex FID thermal noise",
            "component_std": NOISE_STD,
            "t1_gain_std": 0.0,
        },
        "direct_processing": {**direct, "window": WINDOWS["standard"]},
        "indirect_processing": indirect,
        "indirect_windows": WINDOWS,
        "channel_order": list(WINDOWS),
        "crop_origin_row_col_px": origin,
        "crop_shape_row_col_px": [height, width],
        "target_time_fractions": FRACTIONS,
        "target_times_s": arrays["target_times_s"].tolist(),
        "array_axes": {
            "inputs": ["channel", "f1 row", "f2 column"],
            "fid": ["cosine/sine", "indirect increment", "direct sample"],
            "targets_xy_px": ["peak", "time", "(x column, y row) in pixels"],
            "targets_f1_f2_hz": [
                "peak",
                "time",
                "(f1 indirect, f2 direct) in carrier-relative Hz",
            ],
        },
        "image_orientation": "Index zero is top/left. Both frequency axes decrease with index.",
        "versions": {
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "matplotlib": matplotlib.__version__,
        },
    }
    return arrays, metadata


def plot_scene(scene, arrays, output):
    """Use one intensity scale and one pixel extent for all views of a scene."""
    fig, panels = plt.subplots(
        2, 3, figsize=(11, 7.5), sharex=True, sharey=True, layout="constrained"
    )
    xy = arrays["targets_xy_px"]
    vlim = float(np.max(np.abs(arrays["clean_multi"])))
    colors = plt.get_cmap("plasma")(np.linspace(0.12, 0.80, len(FRACTIONS)))
    markers = ("o", "s", "^", "D", "v", "X")
    ink = ("#111111", "#227477")
    # Show the local neighborhood while keeping the original crop coordinates.
    center = (xy.min(axis=(0, 1)) + xy.max(axis=(0, 1))) / 2
    radius = np.maximum(6.0, np.ptp(xy, axis=(0, 1)).max() / 2 + 4)
    for row, view in enumerate(("clean", "noisy")):
        for col, channel in enumerate(WINDOWS):
            ax = panels[row, col]
            image = ax.imshow(
                arrays[f"{view}_multi"][col],
                origin="upper",
                interpolation="nearest",
                cmap="RdBu_r",
                vmin=-vlim,
                vmax=vlim,
            )
            for p, path in enumerate(xy):
                ax.plot(*path.T, color=ink[p], ls=("-", "--")[p], lw=1.0)
            for i, (color, marker) in enumerate(zip(colors, markers)):
                # Larger rings under later markers leave coincident times visible.
                ax.scatter(
                    *xy[:, i].T,
                    marker=marker,
                    s=90 - 12 * i,
                    facecolors="none",
                    edgecolors=[color],
                    linewidths=1.5,
                    zorder=3,
                    label=f"{FRACTIONS[i]:g}  ({arrays['target_times_s'][i]:.1f} s)",
                )
            ax.set_title(f"{view.capitalize()} · {channel}")
            ax.set_xlim(center[0] - radius, center[0] + radius)
            ax.set_ylim(center[1] + radius, center[1] - radius)
    panels[1, 1].set_xlabel("x · f2 crop column (pixels)")
    fig.supylabel("y · f1 crop row (pixels)")
    fig.suptitle(scene.name.replace("_", " ").capitalize())
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=6,
        title="Visible time fraction  (process time)",
    )
    fig.colorbar(image, ax=panels, shrink=0.75, label="Processed intensity")
    fig.savefig(output, dpi=155)
    plt.close(fig)


def check_scene(scene, arrays, metadata):
    xy, hz = arrays["targets_xy_px"], arrays["targets_f1_f2_hz"]
    assert xy.shape == hz.shape == (len(scene.peaks), len(FRACTIONS), 2)
    assert np.all(np.diff(arrays["target_times_s"]) > 0)
    for view in ("clean", "noisy"):
        single, multi = arrays[f"{view}_single"], arrays[f"{view}_multi"]
        assert single.shape == (1, *metadata["crop_shape_row_col_px"])
        assert multi.shape == (3, *single.shape[1:])
        np.testing.assert_array_equal(single, multi[:1])
        assert np.isfinite(multi).all()
        assert not np.allclose(multi[0], multi[1], rtol=RTOL, atol=ATOL)
        assert not np.allclose(multi[0], multi[2], rtol=RTOL, atol=ATOL)
        assert not np.allclose(multi[1], multi[2], rtol=RTOL, atol=ATOL)
    assert not np.allclose(
        arrays["clean_fid"], arrays["noisy_fid"], rtol=RTOL, atol=ATOL
    )

    for positions, peak in zip(hz, scene.peaks):
        start = np.array(peak.start_hz)
        delta = np.array(peak.displacement_hz)
        midpoint = start + delta / 2 + np.array(peak.bend_hz)
        np.testing.assert_allclose(
            positions[[0, FRACTIONS.index(0.5), -1]],
            [start, midpoint, start + delta],
            rtol=0,
            atol=2e-4,
        )

    # Independent mapping via the saved frequency axes, including the crop offset.
    for values, axis, index in (
        (hz[..., 0], arrays["f1_hz"], xy[..., 1]),
        (hz[..., 1], arrays["f2_hz"], xy[..., 0]),
    ):
        # The reference coordinate converter uses the first float32 bin step.
        expected = np.interp(values, axis[::-1], np.arange(len(axis))[::-1])
        np.testing.assert_allclose(index, expected, rtol=0, atol=0.005)

    states = arrays["states_scan_times_s"]
    tr = metadata["acquisition_grid"]["t_r"]
    np.testing.assert_allclose(
        states.T.flatten(),
        np.arange(states.size) * tr + metadata["dummy_scans"] * tr,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        arrays["target_times_s"],
        states[0, 0] + np.array(FRACTIONS) * (states[1, -1] - states[0, 0]),
        rtol=RTOL,
        atol=ATOL,
    )

    if scene.name == "stationary_peak":
        np.testing.assert_array_equal(
            xy[0], np.repeat(xy[0, :1], len(FRACTIONS), axis=0)
        )
        image = arrays["clean_single"][0]
        measured_xy = np.array(np.unravel_index(image.argmax(), image.shape)[::-1])
        error = np.abs(measured_xy - xy[0, 0])
        np.testing.assert_allclose(measured_xy, xy[0, 0], rtol=0, atol=0.5)
        print(
            f"  Isolated peak maximum {measured_xy.tolist()}, target {xy[0, 0].tolist()}, "
            f"absolute error {error.tolist()} px"
        )
    elif scene.name == "nearly_coincident_curves":
        separation = (hz[1] - hz[0]) / [LINEWIDTH["fwhm1"], LINEWIDTH["fwhm2"]]
        assert np.linalg.norm(separation, axis=-1).max() < 1
        assert np.unique(hz, axis=0).shape[0] == 2
    else:
        np.testing.assert_array_equal(hz[0, 0], hz[1, 0])
        separation = np.linalg.norm(hz[1] - hz[0], axis=-1)
        assert separation[FRACTIONS.index(0.25)] < 0.1 * separation[-1]
        assert separation[FRACTIONS.index(0.75)] < 0.6 * separation[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/01_peak_trajectories"
    )
    args = parser.parse_args()
    plt.switch_backend("Agg")
    torch.set_num_threads(1)
    for scene in SCENES:
        path = args.output / scene.name
        path.mkdir(parents=True, exist_ok=True)
        arrays, metadata = render_scene(scene)
        np.savez_compressed(path / "scene.npz", **arrays)
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        plot_scene(scene, arrays, path / "overlay.png")
        # Check the artifacts as consumed and compare them to an independent rerun.
        repeat, repeat_metadata = render_scene(scene)
        with np.load(path / "scene.npz") as saved:
            check_scene(scene, saved, metadata)
            assert set(saved.files) == repeat.keys()
            for name in saved.files:
                np.testing.assert_allclose(
                    saved[name], repeat[name], rtol=RTOL, atol=ATOL, err_msg=name
                )
        assert json.loads((path / "metadata.json").read_text()) == json.loads(
            json.dumps(repeat_metadata)
        )
        print(f"{scene.name}: acceptance checks passed, saved to {path}")


if __name__ == "__main__":
    main()
