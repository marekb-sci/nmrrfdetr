"""Fit isolated trajectories with a known first position and the NMR simulator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

from milestone02.data import Spectra, indirect_tail_window
from milestone02.evaluation import TOLERANCE_XY
from reference_code.spectra_generation.nmr_numpy import sin_pod
from reference_code.spectra_generation.torch_data_generator_v2 import (
    PeakTrajectory,
    process_ft1_numpy,
    process_states_numpy,
)
from trajectory_acquisition import FRACTIONS, LINEWIDTH, NOISE_STD, ROOT, WINDOWS

ANCHOR_XY = (120.25, 122.40)
AMPLITUDE = 0.8
HALF_WIDTH = 18
# Each row contains (dx, dy) for the early and late parts of the motion.
CASES = {
    "stationary": ((0, 0), (0, 0)),
    "early": ((3.2, -2.4), (0, 0)),
    "late": ((0, 0), (3.2, -2.4)),
}
VIEWS = ("standard", "paired", "standard_and_tail", "complex_ft1")
MOTION_BOUNDS_PX = 6.0
LATE_START_GRID_PX = np.linspace(-6, 6, 9)
JAC_STEP_PX = 0.01


def motion_basis(fractions):
    """Two smooth ramps, one completed by 40% and one starting at 70%."""
    u = np.asarray(fractions)
    ramps = np.stack((u / 0.4, (u - 0.7) / 0.3), axis=-1).clip(0, 1)
    return ramps**2 * (3 - 2 * ramps)


def trajectory_xy(anchor, fractions, offsets):
    return np.asarray(anchor) + motion_basis(fractions) @ np.asarray(offsets).reshape(
        2, 2
    )


class IsolatedPeak:
    """One local fitting region and a shared reference acquisition."""

    def __init__(self, anchor):
        self.anchor = np.asarray(anchor)
        self.spectra = Spectra()
        full_col, full_row = np.floor(self.anchor + self.spectra.origin[::-1]).astype(
            int
        )
        self.rows = slice(full_row - HALF_WIDTH, full_row + HALF_WIDTH + 1)
        self.cols = slice(full_col - HALF_WIDTH, full_col + HALF_WIDTH + 1)
        indirect_samples = self.spectra.grid.n1
        self.tail = indirect_tail_window(indirect_samples)
        # The L2 norm normalizes the relative white-noise scale of the
        # windows. Channels from a common acquisition still share noise.
        self.window_norms = {
            name: float(np.linalg.norm(sin_pod(np.ones(indirect_samples), **window)))
            for name, window in WINDOWS.items()
        }
        self.window_norms["tail"] = float(np.linalg.norm(self.tail))

    def simulate(self, offsets, amplitude=1.0, noise_std=0.0, seed=0):
        """Return full complex direct-frequency by indirect-time data."""
        s = self.spectra
        # Derive the offset in Hz using the spectral grid, without rounding each
        # candidate position to a float32 pixel before taking finite differences.
        xy = trajectory_xy(self.anchor, s.u, offsets)
        f1, f2 = torch.from_numpy(s.hz(xy).T[:, None, :, None].copy())
        trajectory = PeakTrajectory(
            f1, f2, torch.full_like(f1, amplitude), s.scan_times
        )
        fid = s.simulator(
            trajectory,
            **LINEWIDTH,
            noise_std=noise_std,
            output="fid",
            generator=torch.Generator().manual_seed(seed),
        )
        return process_states_numpy(
            *(channel.numpy() for channel in fid),
            **s.direct,
            **WINDOWS["standard"],
            return_ft1=True,
        )

    def features(self, ft1, view):
        ft1 = ft1[self.cols]
        if view == "complex_ft1":
            return np.concatenate((ft1.real.ravel(), ft1.imag.ravel())).astype(float)
        names = {
            "standard": ("standard",),
            "paired": tuple(WINDOWS),
            "standard_and_tail": ("standard", "tail"),
        }[view]
        features = []
        for name in names:
            if name == "tail":
                result = process_ft1_numpy(
                    ft1 * self.tail,
                    **self.spectra.indirect,
                    sin_pod=False,
                )
            else:
                result = process_ft1_numpy(
                    ft1,
                    **self.spectra.indirect,
                    **WINDOWS[name],
                )
            features.append(result[self.rows].ravel() / self.window_norms[name])
        return np.concatenate(features).astype(float)


def fit(peak, observation, view):
    """Fit four motion coefficients and a nonnegative constant amplitude."""
    scale = np.linalg.norm(observation)
    model = None
    last = None

    def residual(offsets):
        nonlocal model, last
        if not np.array_equal(offsets, last):
            model = peak.features(peak.simulate(offsets), view)
            last = offsets.copy()
        gain = max(0.0, np.sum(model * observation) / np.sum(model**2))
        return (gain * model - observation) / scale

    def refine(objective, initial):
        def jacobian(offsets):
            base = objective(offsets)
            # A fixed step avoids float32 quantization near a zero offset.
            return np.column_stack(
                [
                    (objective(offsets + step) - base) / JAC_STEP_PX
                    for step in np.eye(len(offsets)) * JAC_STEP_PX
                ]
            )

        return least_squares(
            objective,
            initial,
            jac=jacobian,
            bounds=(-MOTION_BOUNDS_PX, MOTION_BOUNDS_PX),
            max_nfev=36,
            ftol=1e-8,
            xtol=1e-5,
            gtol=1e-9,
        )

    # Find the broad, early contribution first. Late indirect phases can
    # produce multiple minima, so look for promising starts in both axes.
    early = refine(lambda offsets: residual(np.r_[offsets, 0, 0]), np.zeros(2)).x
    candidates = [
        np.r_[early, x, y] for x in LATE_START_GRID_PX for y in LATE_START_GRID_PX
    ]
    best_starts = sorted(candidates, key=lambda x: np.linalg.norm(residual(x)))[:2]
    best_starts.append(np.r_[early, 0, 0])
    fits = [refine(residual, x) for x in best_starts]
    return min(fits, key=lambda result: result.cost)


def summarize(records):
    errors = np.array([record["max_error_xy_px"] for record in records])
    endpoint = np.array([record["endpoint_error_px"] for record in records])
    return {
        "scenes": len(records),
        "recovered": sum(record["recovered"] for record in records),
        "median_max_error_px": float(np.median(np.max(errors, axis=1))),
        "median_endpoint_error_px": float(np.median(endpoint)),
        "optimizer_converged": sum(record["converged"] for record in records),
        "at_motion_bound": sum(record["at_motion_bound"] for record in records),
    }


def run(replicates, seed):
    peak = IsolatedPeak(ANCHOR_XY)
    records = []
    for case, offsets in CASES.items():
        truth = trajectory_xy(peak.anchor, FRACTIONS, offsets)
        for replicate in range(-1, replicates):
            noise_std = 0.0 if replicate == -1 else NOISE_STD
            noise_seed = seed if replicate == -1 else seed + replicate
            # All views share exactly one simulated FID and noise realization.
            ft1 = peak.simulate(offsets, AMPLITUDE, noise_std, noise_seed)
            for view in VIEWS:
                result = fit(peak, peak.features(ft1, view), view)
                fitted = trajectory_xy(peak.anchor, FRACTIONS, result.x)
                max_error = np.abs(fitted - truth).max(axis=0)
                recovered = bool(np.all(max_error <= TOLERANCE_XY))
                if replicate == -1:
                    np.testing.assert_allclose(
                        fitted, truth, atol=0.10, rtol=0, err_msg=f"{case}, {view}"
                    )
                records.append(
                    {
                        "case": case,
                        "view": view,
                        "noise_std": noise_std,
                        "noise_seed": noise_seed,
                        "true_xy_px": truth.tolist(),
                        "fit_xy_px": fitted.tolist(),
                        "fit_offsets_xy_px": result.x.reshape(2, 2).tolist(),
                        "max_error_xy_px": max_error.tolist(),
                        "endpoint_error_px": float(
                            np.linalg.norm(fitted[-1] - truth[-1])
                        ),
                        "recovered": recovered,
                        "converged": bool(result.success),
                        "at_motion_bound": bool(
                            np.any(np.abs(result.x) > MOTION_BOUNDS_PX - 0.02)
                        ),
                        "relative_residual": float(np.linalg.norm(result.fun)),
                    }
                )
        print(f"Finished {case} ({replicates} noisy repeats per view)", flush=True)
    by_case = {
        case: {
            view: {
                condition: summarize(
                    [
                        row
                        for row in records
                        if row["case"] == case
                        and row["view"] == view
                        and bool(row["noise_std"]) == (condition == "noisy")
                    ]
                )
                for condition in ("clean", "noisy")
            }
            for view in VIEWS
        }
        for case in CASES
    }
    return {
        "anchor_xy_px": ANCHOR_XY,
        "time_fractions": FRACTIONS,
        "time_s": peak.spectra.target_times_s.tolist(),
        "noise_std_per_fid_component": NOISE_STD,
        "amplitude": AMPLITUDE,
        "fit_motion_bounds_px": MOTION_BOUNDS_PX,
        "late_start_grid_px": LATE_START_GRID_PX.tolist(),
        "motion_ramp_intervals": [[0, 0.4], [0.7, 1]],
        "window_normalization": peak.window_norms,
        "linewidth_calibration": LINEWIDTH,
        "roi_half_width_px": HALF_WIDTH,
        "tolerance_xy_px": TOLERANCE_XY,
        "summary": by_case,
        "fits": records,
    }


def plot(report, output):
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")
    fig, panels = plt.subplots(
        2, 3, figsize=(11, 6), sharex=True, sharey=True, layout="constrained"
    )
    anchor = np.array(report["anchor_xy_px"])
    colors = ("#386cb0", "#dd8452", "#2d936c", "#8d5fa8")
    labels = ("Standard", "Paired windows", "Standard + tail", "Complex indirect time")
    for col, case in enumerate(CASES):
        truth = trajectory_xy(anchor, FRACTIONS, CASES[case]) - anchor
        panels[0, col].set_title(case.capitalize())
        for axis in (0, 1):
            panel = panels[axis, col]
            panel.plot(FRACTIONS, truth[:, axis], "k.--", label="True path")
            for view, color, label in zip(VIEWS, colors, labels):
                noisy = [
                    np.array(row["fit_xy_px"])[:, axis] - anchor[axis]
                    for row in report["fits"]
                    if row["case"] == case and row["view"] == view and row["noise_std"]
                ]
                low, median, high = np.percentile(noisy, [25, 50, 75], axis=0)
                panel.plot(FRACTIONS, median, color=color, label=label)
                panel.fill_between(FRACTIONS, low, high, color=color, alpha=0.12)
            panel.axhline(0, color="0.8", lw=0.5, zorder=-1)
    panels[0, 0].set_ylabel("x displacement (px)")
    panels[1, 0].set_ylabel("y displacement (px)")
    panels[1, 1].set_xlabel("Visible time fraction")
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replicates", type=int, default=8, help="Independent FID noise draws per case"
    )
    parser.add_argument(
        "--seed", type=int, default=920100, help="Seed of the first noise draw"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/02_crowding/isolated_peak"
    )
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    torch.set_num_threads(1)
    report = run(args.replicates, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "fits.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(report, args.output / "trajectories.png")
    for case, views in report["summary"].items():
        for view, stats in views.items():
            noisy = stats["noisy"]
            print(
                f"{case:10s} {view:18s} {noisy['recovered']:2d}/{noisy['scenes']:<2d} "
                f"recovered, median endpoint error {noisy['median_endpoint_error_px']:.2f} px"
            )
    print(f"Reports in {args.output}")


if __name__ == "__main__":
    main()
