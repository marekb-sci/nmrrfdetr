"""Generate deterministic crowding scenes through the reference States FID model."""

from dataclasses import dataclass

import numpy as np
import torch

from reference_code.spectra_generation.nmr_numpy import sin_pod
from reference_code.spectra_generation.torch_data_generator_v2 import (
    AcquisitionGrid,
    ModularNMRSimulator,
    PeakTrajectory,
    SpectrumProcessor,
    process_ft1_numpy,
    process_states_numpy,
)
from trajectory_acquisition import (
    FRACTIONS,
    LINEWIDTH,
    NOISE_STD,
    WINDOWS,
    reference_settings,
)

IMAGE_SIZE = 256
PATCH_SIZE = 16
SEPARATIONS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
COUNTS = (4, 8, 16, 24, 32, 48)
LOCAL_COUNT = 8
SPLITS = {
    "train": 0,
    "calibration": 1,
    "test": 2,
    "shifted": 3,
    "fixtures": 4,
    "validation": 5,
    "monitor": 6,
}


@dataclass
class Scene:
    start: np.ndarray  # f1, f2 in Hz
    displacement: np.ndarray
    bend: np.ndarray
    amplitude: np.ndarray
    gain_drop: np.ndarray
    groups: np.ndarray
    noise_seed: int
    family: str = "quadratic"

    def positions(self, u):
        u = np.asarray(u)[None, :, None]
        bend_weight = (
            4 * u * (1 - u) if self.family == "quadratic" else np.sin(np.pi * u)
        )
        return (
            self.start[:, None]
            + u * self.displacement[:, None]
            + bend_weight * self.bend[:, None]
        )

    def amplitudes(self, u):
        sigmoid = 1 / (1 + np.exp(-(np.asarray(u) - 0.55) / 0.12))
        return self.amplitude[:, None] * (1 - self.gain_drop[:, None] * sigmoid)


def indirect_tail_window(samples):
    """A sine bell with support on the final 30% of indirect increments."""
    phase = ((np.linspace(0, 1, samples) - 0.7) / 0.3).clip(0, 1)
    window = np.sin(np.pi * phase).astype(np.float32)
    window[phase == 0] = 0
    window[-1] = 0
    return window


class Spectra:
    """Render one acquisition with the standard window and optional paired windows."""

    def __init__(self, paired_late_view="late", *, crop_size=IMAGE_SIZE):
        settings, dummy, self.direct, self.indirect, crop = reference_settings()
        self.grid = AcquisitionGrid(**settings)
        self.crop_size = crop_size
        self.indirect["indirect_pad_to_length"] = max(
            self.indirect["indirect_pad_to_length"], crop_size
        )
        self.processor = SpectrumProcessor(
            **self.direct, **self.indirect, **WINDOWS["standard"]
        )
        self.simulator = ModularNMRSimulator(
            self.grid, dummy_scans=dummy, processor=self.processor
        )
        self.shape = self.simulator.spectrum_shape
        if not 0 < crop_size <= min(self.shape):
            raise ValueError(f"Crop side {crop_size} does not fit spectrum {self.shape}")
        origin = np.array(crop["crop_origin_px"]) - (crop_size - IMAGE_SIZE) // 2
        self.origin = origin.clip(0, np.array(self.shape) - crop_size)
        self.linewidth = np.array([LINEWIDTH["fwhm1"], LINEWIDTH["fwhm2"]])
        self.scan_times = self.simulator.required_process_time
        scans = self.scan_times.flatten().numpy()
        self.visible = (scans[dummy], scans[-1])
        self.u = ((scans - self.visible[0]) / (self.visible[1] - self.visible[0])).clip(
            0, 1
        )
        self.target_times_s = self.visible[0] + np.array(FRACTIONS) * (
            self.visible[1] - self.visible[0]
        )
        self.paired_late_view = paired_late_view
        if paired_late_view == "tail":
            tail = indirect_tail_window(self.grid.n1)
            late = sin_pod(np.ones(self.grid.n1), **WINDOWS["late"])
            self.tail = (tail * (np.linalg.norm(late) / np.linalg.norm(tail))).astype(
                np.float32
            )

    def hz(self, pixels_xy):
        return self.grid.pixels_to_frequencies(
            pixels_xy[..., ::-1] + self.origin, self.shape
        )

    def xy(self, hz):
        rc = self.grid.frequencies_to_pixels(hz, self.shape) - self.origin
        return rc[..., ::-1].copy().astype(np.float32)

    def render(self, scene, paired=False, noise_std=NOISE_STD):
        f1, f2 = torch.from_numpy(scene.positions(self.u).astype(np.float32)).unbind(-1)
        amp = torch.from_numpy(scene.amplitudes(self.u).astype(np.float32))
        trajectory = PeakTrajectory(
            f1[..., None], f2[..., None], amp[..., None], self.scan_times
        )
        output = ("spectrum", "fid") if paired else ("spectrum",)
        raw = self.simulator(
            trajectory,
            **LINEWIDTH,
            noise_std=noise_std,
            chunk_size=4,
            output=output,
            generator=torch.Generator().manual_seed(scene.noise_seed),
        )
        row, col = self.origin
        crop = np.s_[row : row + self.crop_size, col : col + self.crop_size]
        standard = raw["spectrum"].numpy()[crop]
        images = [standard]
        if paired:
            ft1 = process_states_numpy(
                *raw["fid"],
                **self.direct,
                **WINDOWS["standard"],
                return_ft1=True,
            )
            for name in ("early", self.paired_late_view):
                if name == "tail":
                    alternate = process_ft1_numpy(
                        ft1 * ft1.new_tensor(self.tail), **self.indirect, sin_pod=False
                    )
                else:
                    alternate = process_ft1_numpy(ft1, **self.indirect, **WINDOWS[name])
                images.append(alternate.numpy()[crop])
        targets = self.xy(scene.positions(FRACTIONS))
        if (targets < 0).any() or (targets > self.crop_size - 1).any():
            raise ValueError("A trajectory left the crop")
        return np.stack(images).astype(np.float32), targets


def rng_for(seed, split, index):
    return np.random.default_rng(np.random.SeedSequence([seed, SPLITS[split], index]))


def draw_scene(
    spectra,
    seed,
    split,
    index,
    arm=None,
    level=None,
    *,
    local_separations=SEPARATIONS,
    local_fraction=0.65,
):
    rng = rng_for(seed, split, index)
    if arm is None:
        arm = "local" if rng.random() < local_fraction else "density"
        level = rng.choice(local_separations if arm == "local" else COUNTS).item()
    n = LOCAL_COUNT if arm == "local" else int(level)
    # Jittered dispersed background. A single cell is reserved for the local pair.
    centers = np.array([(x, y) for x in range(24, 241, 30) for y in range(24, 241, 30)])
    selected = centers[rng.permutation(len(centers))[:n]].astype(float)
    start = spectra.hz(selected + rng.uniform(-5, 5, (n, 2)))
    displacement = rng.uniform(-1.25, 1.25, (n, 2)) * spectra.linewidth
    bend = rng.uniform(-0.4, 0.4, (n, 2)) * spectra.linewidth
    stationary = rng.random(n) < 0.2
    displacement[stationary] = 0
    bend[stationary] = 0
    amplitude = rng.uniform(0.35, 1.0, n)
    drops = rng.uniform(0.0, 0.25, n)
    groups = np.arange(n)
    if arm == "local":
        angle = rng.uniform(0, 2 * np.pi)
        axis = np.array([np.cos(angle), np.sin(angle)]) * spectra.linewidth
        # Translate the pair across proposal cells, including their boundaries.
        boundary = np.clip(PATCH_SIZE * np.round(selected[0] / PATCH_SIZE), 32, 224)
        center = boundary + rng.uniform(-8, 8, 2)
        start[:2] = spectra.hz(center) + np.array([-1, 1])[:, None] * (
            0.5 * float(level) * axis
        )
        displacement[0] = rng.uniform(-0.5, 0.5, 2) * spectra.linewidth
        displacement[1] = displacement[0] + 1.25 * axis
        bend[:2] = rng.uniform(-0.45, 0.45, 2) * spectra.linewidth
        groups[1] = 0
    scene = Scene(
        start,
        displacement,
        bend,
        amplitude,
        drops,
        groups,
        int(rng.integers(2**32)),
        "sine" if split == "shifted" else "quadratic",
    )
    return scene, arm, level


def describe(spectra, scene, arm, level, cell_size=PATCH_SIZE):
    fractions = np.linspace(0, 1, 257)
    path = scene.positions(fractions)
    anchor = spectra.xy(path[:, :1])[:, 0]
    cells = np.floor(anchor / cell_size).astype(int)
    _, occupancy = np.unique(cells, axis=0, return_counts=True)
    metadata = dict(
        arm=arm,
        level=level,
        peaks=len(path),
        proposal_cell_size_px=cell_size,
        max_peaks_in_cell=int(occupancy.max()),
        cluster_peaks_in_cell=int(1 + np.array_equal(cells[0], cells[1]))
        if arm == "local"
        else None,
    )
    if arm == "local":
        separation = np.linalg.norm((path[1] - path[0]) / spectra.linewidth, axis=-1)
        overlap_fraction = float(np.interp(1, separation, fractions))
        metadata.update(
            min_separation_linewidths=float(separation.min()),
            end_separation_linewidths=float(separation[-1]),
            overlap_fraction=overlap_fraction,
            overlap_seconds=overlap_fraction
            * float(spectra.visible[1] - spectra.visible[0]),
            amplitude_ratio=float(
                scene.amplitude[:2].min() / scene.amplitude[:2].max()
            ),
        )
    return metadata
