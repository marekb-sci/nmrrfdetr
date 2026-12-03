from __future__ import annotations

import math
from copy import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence as SequenceABC
from dataclasses import dataclass, field, fields
from typing import Any, Callable, NamedTuple, Optional, Sequence, Union

import numpy as np
from scipy.optimize import brentq
import torch
import torch.nn.functional as F
import torch.utils.data

from . import nmr_numpy
from . import noise as legacy_noise


# ==============================================================================
# 1. Trajectory Data Structures
# ==============================================================================

class TrajectoryOffsets(NamedTuple):
    """Combined offsets retained for the legacy trajectory helper API."""
    delta_f1: torch.Tensor
    delta_f2: torch.Tensor
    alpha: torch.Tensor


class FrequencyOffsets(NamedTuple):
    """Position changes independent of peak amplitude."""
    delta_f1: torch.Tensor
    delta_f2: torch.Tensor


class PeakTrajectory(NamedTuple):
    """Peak states and process times; simulation arrays use time axis 1."""
    f1: torch.Tensor
    f2: torch.Tensor
    amp: torch.Tensor
    time: torch.Tensor

    def time_slice(self, indices: slice) -> PeakTrajectory:
        """Select process times while keeping peak and time coordinates aligned."""
        axis = 0 if self.time.ndim == 1 else 1
        select = (slice(None),) * axis + (indices,)
        return PeakTrajectory(
            f1=self.f1[select],
            f2=self.f2[select],
            amp=self.amp[select],
            time=self.time[select],
        )


def _to_tensor(
    val: Any,
    ref: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Helper to convert scalar, sequence, or array to torch.Tensor."""
    target_device = device if device is not None else (ref.device if ref is not None else torch.device("cpu"))
    target_dtype = dtype if dtype is not None else (ref.dtype if ref is not None else torch.float32)
    if isinstance(val, torch.Tensor):
        return val.to(device=target_device, dtype=target_dtype)
    return torch.as_tensor(val, device=target_device, dtype=target_dtype)


def _prepare_param(
    val: Any,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Helper to convert scalar, sequence, or tensor into a (N_peaks, 1, 1) tensor."""
    if not isinstance(val, torch.Tensor):
        val = torch.as_tensor(val, device=device, dtype=dtype)
    else:
        if device is not None:
            val = val.to(device=device)
        if dtype is not None and val.dtype != dtype:
            val = val.to(dtype=dtype)
    if val.ndim == 0:
        val = val.view(1, 1, 1)
    elif val.ndim == 1:
        val = val.view(-1, 1, 1)
    elif val.ndim == 2:
        val = val.unsqueeze(-1)
    return val

def interleave_tensors(t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    """Interleave two tensors along the second dimension."""
    if t1.shape[0] != t2.shape[0] or t1.shape[2:] != t2.shape[2:]:
        raise ValueError("Input tensors must have the same batch size and trailing dimensions.")
    n1 = t1.shape[1]
    n2 = t2.shape[1]
    interleaved = torch.empty((t1.shape[0], n1 + n2) + t1.shape[2:], device=t1.device, dtype=t1.dtype)
    interleaved[:, ::2, ...] = t1
    interleaved[:, 1::2, ...] = t2
    return interleaved

def interleave_trajectories(traj1: PeakTrajectory, traj2: PeakTrajectory) -> PeakTrajectory:
    """Interleave cosine and sine channel trajectories."""
    f1 = interleave_tensors(traj1.f1, traj2.f1)
    f2 = interleave_tensors(traj1.f2, traj2.f2)
    amp = interleave_tensors(traj1.amp, traj2.amp)
    time = interleave_tensors(traj1.time, traj2.time)
    return PeakTrajectory(f1=f1, f2=f2, amp=amp, time=time)

# ==============================================================================
# 2. Acquisition Grid
# ==============================================================================

def frequency_axis(n: int, sw: float) -> np.ndarray:
    """Construct frequency axis in Hz with Bruker/standard NMR convention."""
    return -np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / sw)).astype(np.float32)

@dataclass
class AcquisitionGrid:
    """Spectral acquisition parameters and time grid tensors.

    Generates time coordinate tensors for 2D States-TPPI NMR simulation:
    - Tc: indirect cosine channel acquisition times, shape (1, n1, 1)
    - Ts: indirect sine channel acquisition times, shape (1, n1, 1)
    - time: visible Tc and Ts interleaved, shape (1, 2*n1, 1)
    - t1: indirect decay times (sampling increments), shape (1, n1, 1)
    - t2: direct decay times, shape (1, 1, n2)
    """
    n1: int = 64
    n2: int = 256
    sw1: float = 64.0
    sw2: float = 256.0
    t_r: Optional[float] = None
    device: Union[str, torch.device] = "cpu"
    dtype: torch.dtype = torch.float32

    _device: torch.device = field(init=False, repr=False)
    time: torch.Tensor = field(init=False)
    Tc: torch.Tensor = field(init=False)
    Ts: torch.Tensor = field(init=False)
    t1: torch.Tensor = field(init=False)
    t2: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        self._device = torch.device(self.device)
        if self.n1 <= 0 or self.n2 <= 0 or self.sw1 <= 0 or self.sw2 <= 0:
            raise ValueError("n1, n2, sw1, and sw2 must be positive")
        if self.t_r is None:
            self.t_r = 1.0 / (2.0 * self.n1)
        if self.t_r <= 0:
            raise ValueError("t_r must be positive")

        dt1 = 1.0 / float(self.sw1)
        dt2 = 1.0 / float(self.sw2)

        indices = torch.arange(self.n1, device=self._device, dtype=self.dtype)
        self.t1 = (indices * dt1).view(1, self.n1, 1)
        self.t2 = (torch.arange(self.n2, device=self._device, dtype=self.dtype) * dt2).view(1, 1, self.n2)
        time_indices = torch.arange(2 * self.n1, device=self._device, dtype=self.dtype)
        self.time = (time_indices * self.t_r).view(1, 2 * self.n1, 1)
        self.Tc = self.time[:, ::2, :]
        self.Ts = self.time[:, 1::2, :]

    @property
    def indirect_frequency_axis_hz(self) -> np.ndarray:
        return frequency_axis(self.n1, self.sw1)

    @property
    def direct_frequency_axis_hz(self) -> np.ndarray:
        return frequency_axis(self.n2, self.sw2)

    @property
    def indirect_frequency_step(self) -> float:
        axis = self.indirect_frequency_axis_hz
        return abs(float(axis[1] - axis[0]))

    @property
    def direct_frequency_step(self) -> float:
        axis = self.direct_frequency_axis_hz
        return abs(float(axis[1] - axis[0]))

    def to(self, device: Union[str, torch.device]) -> AcquisitionGrid:
        """Move grid tensors to another device."""
        dev = torch.device(device)
        self._device = dev
        self.device = str(dev)
        self.time = self.time.to(dev)
        self.Tc = self.time[:, ::2, :]
        self.Ts = self.time[:, 1::2, :]
        self.t1 = self.t1.to(dev)
        self.t2 = self.t2.to(dev)
        return self

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns time tensors (Tc, Ts, t1, t2)."""
        return self.Tc, self.Ts, self.t1, self.t2

    def pixels_to_frequencies(
        self,
        peak_positions_px: Union[np.ndarray, torch.Tensor],
        spectrum_shape: Optional[tuple[int, int]] = None,
    ) -> np.ndarray:
        """Convert pixel coordinates [row, col] to frequencies [f1_hz, f2_hz]."""
        if isinstance(peak_positions_px, torch.Tensor):
            positions = peak_positions_px.detach().cpu().numpy()
        else:
            positions = np.asarray(peak_positions_px, dtype=np.float32)

        n_row = spectrum_shape[0] if spectrum_shape is not None else self.n1
        n_col = spectrum_shape[1] if spectrum_shape is not None else self.n2
        axis1 = frequency_axis(n_row, self.sw1)
        axis2 = frequency_axis(n_col, self.sw2)

        step1 = float(axis1[1] - axis1[0])
        step2 = float(axis2[1] - axis2[0])
        f1 = float(axis1[0]) + positions[..., 0] * step1
        f2 = float(axis2[0]) + positions[..., 1] * step2
        return np.stack([f1, f2], axis=-1).astype(np.float32)

    def frequencies_to_pixels(
        self,
        peak_frequencies_hz: Union[np.ndarray, torch.Tensor],
        spectrum_shape: Optional[tuple[int, int]] = None,
    ) -> np.ndarray:
        """Convert frequencies [f1_hz, f2_hz] to pixel coordinates [row, col]."""
        if isinstance(peak_frequencies_hz, torch.Tensor):
            freqs = peak_frequencies_hz.detach().cpu().numpy()
        else:
            freqs = np.asarray(peak_frequencies_hz, dtype=np.float32)

        n_row = spectrum_shape[0] if spectrum_shape is not None else self.n1
        n_col = spectrum_shape[1] if spectrum_shape is not None else self.n2
        axis1 = frequency_axis(n_row, self.sw1)
        axis2 = frequency_axis(n_col, self.sw2)

        step1 = float(axis1[1] - axis1[0])
        step2 = float(axis2[1] - axis2[0])
        px1 = (freqs[..., 0] - float(axis1[0])) / step1
        px2 = (freqs[..., 1] - float(axis2[0])) / step2
        return np.stack([px1, px2], axis=-1).astype(np.float32)

    def frequencies_to_relative_positions(
        self,
        peak_frequencies_hz: Union[np.ndarray, torch.Tensor],
        spectrum_shape: Optional[tuple[int, int]] = None,
    ) -> np.ndarray:
        """Convert frequencies [f1_hz, f2_hz] to relative positions in [0, 1]."""
        if isinstance(peak_frequencies_hz, torch.Tensor):
            freqs = peak_frequencies_hz.detach().cpu().numpy()
        else:
            freqs = np.asarray(peak_frequencies_hz, dtype=np.float32)

        n_row = spectrum_shape[0] if spectrum_shape is not None else self.n1
        n_col = spectrum_shape[1] if spectrum_shape is not None else self.n2
        axis1 = frequency_axis(n_row, self.sw1)
        axis2 = frequency_axis(n_col, self.sw2)

        rel1 = (freqs[..., 0] - float(axis1[0])) / (float(axis1[-1]) - float(axis1[0]))
        rel2 = (freqs[..., 1] - float(axis2[0])) / (float(axis2[-1]) - float(axis2[0]))
        return np.stack([rel1, rel2], axis=-1).astype(np.float32)


# ==============================================================================
# 3. Trajectory Models (Pure functions & Callable classes)
# ==============================================================================

class BaseAmplitude(ABC):
    """Evaluate a dimensionless process-time gain; peak amplitude is a0 * gain.

    Parameters broadcast with t, just as trajectory parameters do. Simulation
    uses per-peak parameters shaped (n_peaks, 1, 1). This process-time gain is
    separate from the FID relaxation rates r1 and r2.
    """

    def __call__(self, t: torch.Tensor, params: Optional[Mapping[str, Any]] = None,
                 **kwargs: Any) -> torch.Tensor:
        merged = dict(params or {})
        merged.update(kwargs)
        return self._compute_gain(t, merged)

    @abstractmethod
    def _compute_gain(self, t: torch.Tensor, params: Mapping[str, Any]) -> torch.Tensor:
        raise NotImplementedError


class ConstantAmplitude(BaseAmplitude):
    """Keep the process-time amplitude equal to a0."""

    def _compute_gain(self, t, params):
        return torch.ones_like(t)


class ExponentialAmplitude(BaseAmplitude):
    """exp(-t/tau_a), or exp(-k_a*t) when a decay rate is supplied.

    tau_a takes precedence over k_a (alias decay_rate); default tau_a is 1.
    """

    def __init__(self, min_tau: float = 1e-6) -> None:
        self.min_tau = min_tau

    def _compute_gain(self, t, params):
        if "tau_a" in params or not any(k in params for k in ("k_a", "decay_rate")):
            tau = _to_tensor(params.get("tau_a", 1.0), ref=t).clamp_min(self.min_tau)
            return torch.exp(-t / tau)
        rate = _to_tensor(params.get("k_a", params.get("decay_rate", 0.0)), ref=t)
        return torch.exp(-rate * t)


class LinearAmplitude(BaseAmplitude):
    """clamp(1-k_a*t, min=0); decay_rate is an alias for k_a (default 0)."""

    def _compute_gain(self, t, params):
        rate = _to_tensor(params.get("k_a", params.get("decay_rate", 0.0)), ref=t)
        return torch.clamp(1.0 - rate * t, min=0.0)


class SigmoidAmplitude(BaseAmplitude):
    """1-decay*sigmoid((t-t0)/tau_a); defaults t0=0, tau_a=0.1, decay=0.5.

    a0 is the scale before the transition; gain at t=0 need not equal one.
    """

    def __init__(self, min_tau: float = 1e-6) -> None:
        self.min_tau = min_tau

    def _compute_gain(self, t, params):
        t0 = _to_tensor(params.get("t0", 0.0), ref=t)
        tau = _to_tensor(params.get("tau_a", 0.1), ref=t).clamp_min(self.min_tau)
        decay = _to_tensor(params.get("decay", 0.5), ref=t)
        return 1.0 - decay * torch.sigmoid((t - t0) / tau)


class BaseTrajectory:
    """Base class for trajectory generators.

    Position models implement ``_compute_frequency_offsets(t, params)``.
    An independent amplitude_model computes the process-time gain. Without
    one, legacy combined offsets retain the previous amplitude behavior.
    """
    def __init__(self, amplitude_model: Optional[BaseAmplitude] = None) -> None:
        self.amplitude_model = amplitude_model

    def _compute_frequency_offsets(self, t, params) -> FrequencyOffsets:
        # Compatibility for custom subclasses implementing the original API.
        offsets = self._compute_offsets(t, params)
        return FrequencyOffsets(offsets.delta_f1, offsets.delta_f2)

    def _compute_offsets(
        self,
        t: torch.Tensor,
        params: Mapping[str, Any],
    ) -> TrajectoryOffsets:
        raise NotImplementedError

    def __call__(
        self,
        t: torch.Tensor,
        params: Optional[Mapping[str, Any]] = None,
        *,
        f1_0: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
        f2_0: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
        a0: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
        amplitude_model: Optional[BaseAmplitude] = None,
        amplitude_params: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> PeakTrajectory:
        """Evaluate peak trajectory at given time coordinates.

        Args:
            t: Time tensor (e.g. 1D for inspection or (1, n1, 1) for simulation).
            params: Dictionary of trajectory curve parameters.
            f1_0: Steady indirect frequency for a decaying offset (default 0.0).
            f2_0: Steady direct frequency for a decaying offset (default 0.0).
            a0: Amplitude scale (default 1.0). This is the starting amplitude
                when the selected gain equals one at process time zero.
            amplitude_model: Optional override of the model on this trajectory.
            amplitude_params: Separate gain parameters. When omitted, use params
                for compatibility. An explicit empty mapping uses model defaults.
            **kwargs: Extra curve parameters merged into `params`.

        Returns:
            Timed PeakTrajectory with fields (f1, f2, amp, time).
        """
        merged_params: dict[str, Any] = {}
        if params is not None:
            merged_params.update(params)
        merged_params.update(kwargs)

        gain_model = (amplitude_model if amplitude_model is not None
                      else getattr(self, "amplitude_model", None))
        if gain_model is None:
            if amplitude_params is not None:
                raise ValueError("amplitude_params require an explicit amplitude_model")
            offsets = self._compute_offsets(t, merged_params)
            df1, df2, alpha = offsets
        else:
            df1, df2 = self._compute_frequency_offsets(t, merged_params)
            alpha = gain_model(t, merged_params if amplitude_params is None else amplitude_params)

        ref = df1 if isinstance(df1, torch.Tensor) else t
        f1_base = _to_tensor(f1_0 if f1_0 is not None else 0.0, ref=ref)
        f2_base = _to_tensor(f2_0 if f2_0 is not None else 0.0, ref=ref)
        a0_base = _to_tensor(a0 if a0 is not None else 1.0, ref=ref)

        f1 = f1_base + df1
        f2 = f2_base + df2
        amp = a0_base * alpha
        f1, f2, amp = torch.broadcast_tensors(f1, f2, amp)

        return PeakTrajectory(
            f1=f1,
            f2=f2,
            amp=amp,
            time=t,
        )


def exponential_trajectory(
    t: torch.Tensor,
    xi: Union[float, torch.Tensor] = 0.0,
    tau_f: Union[float, torch.Tensor] = 1.0,
    tau_a: Union[float, torch.Tensor] = 1.0,
    xi1: Union[float, torch.Tensor] = 0.0,
    min_tau: float = 1e-6,
) -> TrajectoryOffsets:
    """Exponential offsets measured from the process start (t=0).

    xi1 and xi are signed differences between the starting and steady
    frequencies. At t=0, f=f_steady+xi; as t grows, f approaches f_steady.
    alpha(t)=exp(-t/tau_a), so a0 is the starting amplitude.
    """
    df1, df2 = ExponentialTrajectory(min_tau)._compute_frequency_offsets(
        t, {"xi": xi, "xi1": xi1, "tau_f": tau_f}
    )
    alpha = ExponentialAmplitude(min_tau)(t, tau_a=tau_a)
    return TrajectoryOffsets(delta_f1=df1, delta_f2=df2, alpha=alpha)


class ExponentialTrajectory(BaseTrajectory):
    """Exponential frequency drift with a separately selectable amplitude model.

    Curve parameters expected in params:
        - xi or xi2: direct frequency shift amplitude
        - xi1: indirect frequency shift amplitude (optional, default 0)
        - tau_f: frequency drift timescale (tau)
        - tau_a: legacy amplitude timescale when amplitude_model is omitted
    """
    def __init__(self, min_tau: float = 1e-6,
                 amplitude_model: Optional[BaseAmplitude] = None) -> None:
        super().__init__(amplitude_model)
        self.min_tau = min_tau

    def _compute_frequency_offsets(self, t, params) -> FrequencyOffsets:
        tau = _to_tensor(params.get("tau_f", 1.0), ref=t).clamp_min(self.min_tau)
        gain = torch.exp(-t / tau)
        return FrequencyOffsets(
            _to_tensor(params.get("xi1", 0.0), ref=t) * gain,
            _to_tensor(params.get("xi", params.get("xi2", 0.0)), ref=t) * gain,
        )

    def _compute_offsets(
        self,
        t: torch.Tensor,
        params: Mapping[str, Any],
    ) -> TrajectoryOffsets:
        xi = params.get("xi", params.get("xi2", 0.0))
        xi1 = params.get("xi1", 0.0)
        tau_f = params.get("tau_f", 1.0)
        tau_a = params.get("tau_a", 1.0)
        return exponential_trajectory(
            t,
            xi=xi,
            tau_f=tau_f,
            tau_a=tau_a,
            xi1=xi1,
            min_tau=self.min_tau,
        )


def linear_trajectory(
    t: torch.Tensor,
    v1: Union[float, torch.Tensor] = 0.0,
    v2: Union[float, torch.Tensor] = 0.0,
    k_a: Union[float, torch.Tensor] = 0.0,
    decay_mode: str = "exp",
) -> TrajectoryOffsets:
    """Linear drift with exponential or linear amplitude attenuation.

    delta_f1(t) = v1 * t
    delta_f2(t) = v2 * t
    alpha(t) = exp(-k_a * t)  [if decay_mode == 'exp']
             = relu(1 - k_a * t) [if decay_mode == 'linear']
    """
    df1, df2 = LinearTrajectory()._compute_frequency_offsets(t, {"v1": v1, "v2": v2})
    if decay_mode == "linear":
        alpha = LinearAmplitude()(t, k_a=k_a)
    else:
        alpha = ExponentialAmplitude()(t, k_a=k_a)
    return TrajectoryOffsets(delta_f1=df1, delta_f2=df2, alpha=alpha)


class LinearTrajectory(BaseTrajectory):
    """Linear drift trajectory.

    Curve parameters:
        - v1: indirect drift velocity in Hz/s
        - v2: direct drift velocity in Hz/s
        - k_a: legacy amplitude decay rate
        - decay_mode: legacy 'exp' or 'linear' attenuation

    An explicit amplitude_model overrides the legacy attenuation settings.
    """
    def __init__(self, decay_mode: str = "exp",
                 amplitude_model: Optional[BaseAmplitude] = None) -> None:
        super().__init__(amplitude_model)
        self.decay_mode = decay_mode

    def _compute_frequency_offsets(self, t, params) -> FrequencyOffsets:
        return FrequencyOffsets(
            _to_tensor(params.get("v1", 0.0), ref=t) * t,
            _to_tensor(params.get("v2", params.get("velocity", 0.0)), ref=t) * t,
        )

    def _compute_offsets(
        self,
        t: torch.Tensor,
        params: Mapping[str, Any],
    ) -> TrajectoryOffsets:
        v1 = params.get("v1", 0.0)
        v2 = params.get("v2", params.get("velocity", 0.0))
        k_a = params.get("k_a", params.get("decay_rate", 0.0))
        mode = params.get("decay_mode", self.decay_mode)
        return linear_trajectory(t, v1=v1, v2=v2, k_a=k_a, decay_mode=mode)


def sigmoid_trajectory(
    t: torch.Tensor,
    delta_f2: Union[float, torch.Tensor] = 0.0,
    delta_f1: Union[float, torch.Tensor] = 0.0,
    t0: Union[float, torch.Tensor] = 0.0,
    tau_f: Union[float, torch.Tensor] = 0.1,
    tau_a: Union[float, torch.Tensor] = 0.1,
    decay: Union[float, torch.Tensor] = 0.5,
    min_tau: float = 1e-6,
) -> TrajectoryOffsets:
    """Smooth sigmoid drift transition."""
    df1, df2 = SigmoidTrajectory(min_tau)._compute_frequency_offsets(
        t, {"delta_f1": delta_f1, "delta_f2": delta_f2, "t0": t0, "tau_f": tau_f}
    )
    alpha = SigmoidAmplitude(min_tau)(t, t0=t0, tau_a=tau_a, decay=decay)
    return TrajectoryOffsets(delta_f1=df1, delta_f2=df2, alpha=alpha)


class SigmoidTrajectory(BaseTrajectory):
    """Sigmoid drift transition trajectory."""
    def __init__(self, min_tau: float = 1e-6,
                 amplitude_model: Optional[BaseAmplitude] = None) -> None:
        super().__init__(amplitude_model)
        self.min_tau = min_tau

    def _compute_frequency_offsets(self, t, params) -> FrequencyOffsets:
        t0 = _to_tensor(params.get("t0", 0.0), ref=t)
        tau = _to_tensor(params.get("tau_f", 0.1), ref=t).clamp_min(self.min_tau)
        gain = torch.sigmoid((t - t0) / tau)
        return FrequencyOffsets(
            _to_tensor(params.get("delta_f1", params.get("xi1", 0.0)), ref=t) * gain,
            _to_tensor(params.get("delta_f2", params.get("xi", 0.0)), ref=t) * gain,
        )

    def _compute_offsets(
        self,
        t: torch.Tensor,
        params: Mapping[str, Any],
    ) -> TrajectoryOffsets:
        df2 = params.get("delta_f2", params.get("xi", 0.0))
        df1 = params.get("delta_f1", params.get("xi1", 0.0))
        t0 = params.get("t0", 0.0)
        tau_f = params.get("tau_f", 0.1)
        tau_a = params.get("tau_a", 0.1)
        decay = params.get("decay", 0.5)
        return sigmoid_trajectory(
            t,
            delta_f2=df2,
            delta_f1=df1,
            t0=t0,
            tau_f=tau_f,
            tau_a=tau_a,
            decay=decay,
            min_tau=self.min_tau,
        )

class SteppedTrajectory(BaseTrajectory):
    def __init__(self, continuous_trajectory: BaseTrajectory, step_time: float,
                 amplitude_model: Optional[BaseAmplitude] = None):
        super().__init__(amplitude_model if amplitude_model is not None
                         else getattr(continuous_trajectory, "amplitude_model", None))
        if not math.isfinite(step_time) or step_time <= 0:
            raise ValueError("step_time must be finite and positive")
        self.continuous_trajectory = continuous_trajectory
        self.step_time = step_time

    def _compute_frequency_offsets(self, t, params) -> FrequencyOffsets:
        stepped_time = torch.floor(t / self.step_time) * self.step_time
        return self.continuous_trajectory._compute_frequency_offsets(stepped_time, params)

    def _compute_offsets(self, t, params):
        stepped_time = torch.floor(t / self.step_time) * self.step_time
        # Preserve continuous amplitude for the legacy combined-offset API.
        continuous_offsets = self.continuous_trajectory._compute_offsets(t, params)
        # for the stepped offsets, we evaluate the continuous trajectory at the stepped time
        stepped_offsets = self.continuous_trajectory._compute_offsets(stepped_time, params)
        return TrajectoryOffsets(stepped_offsets.delta_f1, stepped_offsets.delta_f2, continuous_offsets.alpha)


# ==============================================================================
# 4. 2D NMR FID Physics Simulator
# ==============================================================================

def calibrate_linewidth(
    fwhm_hz: float,
    mix_gaussian: float,
    n_points: int,
    spectral_width_hz: float,
    *,
    window: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """Return rates L, G in exp(-L*t - (G*t)**2) for a target absorptive FWHM.

    The Gaussian fraction sets the ratio of intrinsic Gaussian to total
    component widths. Multiplying the decays gives a Voigt profile before
    finite acquisition and apodization. Fit the combined width using the
    sampled, optionally windowed FID at zero frequency and at half the target
    width. This assumes an isolated stationary peak, before phase errors
    or solvent filtering.
    """
    if not math.isfinite(mix_gaussian) or not 0 <= mix_gaussian <= 1:
        raise ValueError("mix_gaussian must be finite and between 0 and 1")
    if (not math.isfinite(spectral_width_hz) or not math.isfinite(fwhm_hz)
            or not 0 < fwhm_hz < spectral_width_hz):
        raise ValueError("FWHM must be positive and smaller than the spectral width")
    if n_points < 2:
        raise ValueError("FWHM calibration requires at least two acquired points")
    t = np.arange(n_points, dtype=float) / spectral_width_hz
    window = np.ones(n_points) if window is None else np.asarray(window, dtype=float)
    if (window.shape != t.shape or not np.isfinite(window).all()
            or np.any(window < 0) or window[0] <= 0):
        raise ValueError("FWHM calibration needs a finite nonnegative window with a positive first point")

    # The real Fourier transform of a real decay is a cosine sum. Solving
    # S(FWHM / 2) - S(0) / 2 = 0 avoids a zero-filled FFT in every iteration.
    half_height_weights = window * (np.cos(math.pi * fwhm_hz * t) - 0.5)
    l_rate = math.pi * (1.0 - mix_gaussian)
    g_rate = math.pi * mix_gaussian / (2.0 * math.sqrt(math.log(2.0)))
    linear = l_rate * t
    quadratic = (g_rate * t) ** 2

    def half_height_residual(scale_hz: float) -> float:
        decay = np.exp(-scale_hz * linear - scale_hz**2 * quadratic)
        return float(half_height_weights @ decay)

    zero_decay = half_height_residual(0.0)
    if abs(zero_decay) <= 1e-12 * window.sum():
        return 0.0, 0.0
    if zero_decay > 0:
        raise ValueError(
            f"Requested FWHM {fwhm_hz:g} Hz is narrower than the acquisition "
            "and apodization allow"
        )
    # At this upper bound the decay is effectively just its first sample.
    scale_hz = brentq(half_height_residual, 0.0, 64.0 * spectral_width_hz)
    return scale_hz * l_rate, scale_hz * g_rate


class NMR2DFIDSimulator:
    """Physics engine simulating 2D States-TPPI NMR Free Induction Decay (FID).

    Decoupled from curve trajectories. Consumes evaluated trajectory frequency
    and amplitude tensors at indirect cosine (Tc) and sine (Ts) time steps.
    """
    def __init__(
        self,
        grid: AcquisitionGrid,
        dtype: torch.dtype = torch.complex64,
        noise_std: float = 0.0,
        t1_noise_level: float = 0.0,
        device: Optional[Union[str, torch.device]] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.grid = grid
        self.dtype = dtype
        self.noise_std = float(noise_std)
        self.t1_noise_level = float(t1_noise_level)
        self.device = torch.device(device if device is not None else grid.device)
        self.rdtype = torch.float32 if dtype == torch.complex64 else torch.float64
        self.generator = torch.Generator(device=self.device)
        if seed is not None:
            self.generator.manual_seed(seed)

    def _t1_noise_gain(self, level: Optional[float] = None,
                       generator: Optional[torch.Generator] = None) -> Optional[torch.Tensor]:
        eff_level = self.t1_noise_level if level is None else float(level)
        if eff_level <= 0.0:
            return None
        gen = self.generator if generator is None else generator
        return 1.0 + eff_level * torch.randn(
            (self.grid.n1, 1),
            generator=gen,
            device=gen.device,
            dtype=self.rdtype,
        ).to(self.device)

    def _thermal_noise(self, std: Optional[float] = None,
                       generator: Optional[torch.Generator] = None) -> torch.Tensor:
        eff_std = self.noise_std if std is None else float(std)
        if eff_std <= 0.0:
            return torch.zeros((self.grid.n1, self.grid.n2), dtype=self.dtype, device=self.device)
        gen = self.generator if generator is None else generator
        noise = torch.randn(
            (self.grid.n1, self.grid.n2, 2),
            generator=gen,
            device=gen.device,
            dtype=self.rdtype,
        ) * eff_std
        return torch.complex(noise[..., 0], noise[..., 1]).to(self.device)

    def _ensure_peak_shape(self, x: torch.Tensor, target_ndims: int = 3) -> torch.Tensor:
        """Ensure tensor has (N_peaks, dim1, dim2) layout."""
        x = x.to(device=self.device, dtype=self.rdtype)
        if x.ndim == 0:
            x = x.view(1, 1, 1)
        elif x.ndim == 1:
            x = x.view(-1, 1, 1)
        elif x.ndim == 2:
            x = x.unsqueeze(-1)
        while x.ndim < target_ndims:
            x = x.unsqueeze(0)
        return x

    def __call__(
        self,
        *args: Any,
        sum_peaks: bool = True,
        chunk_size: Optional[int] = None,
        add_noise: bool = False,
        r1_gaussian: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
        r2_gaussian: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Simulate States 2D FIDs.

        Supported call patterns:
        1. `sim(traj_c, traj_s, r1, r2)`
           where `traj_c` and `traj_s` are PeakTrajectory or (f1, f2, amp) tuples.
        2. `sim(f1_c=..., f1_s=..., f2_c=..., f2_s=..., amp_c=..., amp_s=..., r1=..., r2=...)`

        Optional Gaussian rates add an exp(-(r_gaussian*t)**2) factor
        to the existing exp(-r*t) envelope in the corresponding dimension.

        Returns:
            (fid_cos, fid_sin):
            - If `sum_peaks=True`, shapes are (n1, n2).
            - If `sum_peaks=False`, shapes are (N_peaks, n1, n2).
        """
        if len(args) >= 4:
            traj_c, traj_s, r1, r2 = args[:4]
            f1_c, f2_c, amp_c = traj_c[0], traj_c[1], traj_c[2]
            f1_s, f2_s, amp_s = traj_s[0], traj_s[1], traj_s[2]
        elif len(args) >= 2:
            traj_c, traj_s = args[:2]
            f1_c, f2_c, amp_c = traj_c[0], traj_c[1], traj_c[2]
            f1_s, f2_s, amp_s = traj_s[0], traj_s[1], traj_s[2]
            r1 = args[2] if len(args) > 2 else kwargs["r1"]
            r2 = args[3] if len(args) > 3 else kwargs["r2"]
        elif "traj_c" in kwargs and "traj_s" in kwargs:
            traj_c = kwargs["traj_c"]
            traj_s = kwargs["traj_s"]
            f1_c, f2_c, amp_c = traj_c[0], traj_c[1], traj_c[2]
            f1_s, f2_s, amp_s = traj_s[0], traj_s[1], traj_s[2]
            r1 = kwargs["r1"]
            r2 = kwargs["r2"]
        else:
            f1_c = kwargs["f1_c"]
            f1_s = kwargs["f1_s"]
            f2_c = kwargs["f2_c"]
            f2_s = kwargs["f2_s"]
            amp_c = kwargs["amp_c"]
            amp_s = kwargs["amp_s"]
            r1 = kwargs["r1"]
            r2 = kwargs["r2"]

        # Ensure shapes
        f1_c = self._ensure_peak_shape(f1_c, 3)
        f1_s = self._ensure_peak_shape(f1_s, 3)
        f2_c = self._ensure_peak_shape(f2_c, 3)
        f2_s = self._ensure_peak_shape(f2_s, 3)
        amp_c = self._ensure_peak_shape(amp_c, 3)
        amp_s = self._ensure_peak_shape(amp_s, 3)
        r1 = self._ensure_peak_shape(_to_tensor(r1, ref=f1_c), 3)
        r2 = self._ensure_peak_shape(_to_tensor(r2, ref=f1_c), 3)

        n_peaks = f1_c.shape[0]
        # Shared spectrum-level damping must also work when peaks are chunked.
        r1 = r1.expand(n_peaks, *r1.shape[1:])
        r2 = r2.expand(n_peaks, *r2.shape[1:])
        t1 = self.grid.t1.to(device=self.device, dtype=self.rdtype)
        t2 = self.grid.t2.to(device=self.device, dtype=self.rdtype)
        two_pi = 2.0 * math.pi

        def damping(r, r_gaussian, time):
            exponent = -r * time
            if r_gaussian is not None:
                gaussian = self._ensure_peak_shape(_to_tensor(r_gaussian, ref=r), 3)
                exponent = exponent - (gaussian * time).square()
            return torch.exp(exponent)

        env1 = damping(r1, r1_gaussian, t1)
        decay2 = damping(r2, r2_gaussian, t2)

        if chunk_size is None or chunk_size >= n_peaks:
            # Cosine channel
            c_mod = torch.cos(two_pi * f1_c * t1) * env1
            amp_cos = (c_mod * amp_c) * decay2
            phase_cos = (two_pi * f2_c) * t2
            fid_c = torch.polar(amp_cos, phase_cos)

            # Sine channel
            s_mod = torch.sin(two_pi * f1_s * t1) * env1
            amp_sin = (s_mod * amp_s) * decay2
            phase_sin = (two_pi * f2_s) * t2
            fid_s = torch.polar(amp_sin, phase_sin)

            if sum_peaks:
                fid_c = fid_c.sum(dim=0)
                fid_s = fid_s.sum(dim=0)
        else:
            if not sum_peaks:
                raise ValueError("chunk_size chunking requires sum_peaks=True")
            fid_c = torch.zeros((self.grid.n1, self.grid.n2), dtype=self.dtype, device=self.device)
            fid_s = torch.zeros((self.grid.n1, self.grid.n2), dtype=self.dtype, device=self.device)
            for start in range(0, n_peaks, chunk_size):
                end = min(start + chunk_size, n_peaks)
                c_env = env1[start:end]
                c_dec = decay2[start:end]

                c_mod = torch.cos(two_pi * f1_c[start:end] * t1) * c_env
                amp_cos = (c_mod * amp_c[start:end]) * c_dec
                phase_cos = (two_pi * f2_c[start:end]) * t2
                fid_c += torch.polar(amp_cos, phase_cos).sum(dim=0)

                s_mod = torch.sin(two_pi * f1_s[start:end] * t1) * c_env
                amp_sin = (s_mod * amp_s[start:end]) * c_dec
                phase_sin = (two_pi * f2_s[start:end]) * t2
                fid_s += torch.polar(amp_sin, phase_sin).sum(dim=0)

        eff_noise_std = kwargs.get("noise_std", self.noise_std)
        eff_t1_noise_level = kwargs.get("t1_noise_level", self.t1_noise_level)
        if add_noise or eff_noise_std > 0.0 or eff_t1_noise_level > 0.0:
            generator = kwargs.get("generator")
            gain = self._t1_noise_gain(eff_t1_noise_level, generator=generator)
            if gain is not None:
                fid_c = fid_c * gain
                fid_s = fid_s * gain
            if eff_noise_std > 0.0:
                fid_c = fid_c + self._thermal_noise(eff_noise_std, generator=generator)
                fid_s = fid_s + self._thermal_noise(eff_noise_std, generator=generator)

        return fid_c, fid_s


# ==============================================================================
# 5. Spectrum Processing Functions & Callable Processor
# ==============================================================================

def sin_pod(
    x: torch.Tensor,
    off: float = 0.5,
    end: float = 1.0,
    pow: float = 1.0,
    c: float = 0.5,
) -> torch.Tensor:
    """Sine-bell apodization window."""
    size = x.shape[-1]
    rdtype = x.real.dtype if x.is_complex() else x.dtype
    ramp = torch.linspace(off, end, size, device=x.device, dtype=rdtype)
    apod = torch.sin(math.pi * ramp).pow(pow)
    if x.is_complex():
        apod = apod.to(x.dtype)
    y = apod * x
    scale = torch.ones(size, device=x.device, dtype=y.dtype)
    scale[0] = c
    return y * scale


def zero_fill(x: torch.Tensor, pad_to: Optional[int]) -> torch.Tensor:
    """Zero-fill/pad the last dimension of tensor."""
    size = x.shape[-1]
    if pad_to is None:
        pad_to = 1 << (size - 1).bit_length()
    pad = pad_to - size
    if pad <= 0:
        return x
    return F.pad(x, (0, pad))


def inv_fft(x: torch.Tensor) -> torch.Tensor:
    """Inverse FFT shifted along the last dimension."""
    n = x.shape[-1]
    return torch.fft.fftshift(torch.fft.ifft(x, dim=-1), dim=-1) * n


def phase_shift(x: torch.Tensor, p0: float = 0.0, p1: float = 0.0) -> torch.Tensor:
    """Apply zero- and first-order phase correction along the last dimension."""
    size = x.shape[-1]
    rdtype = x.real.dtype if x.is_complex() else x.dtype
    n = torch.arange(size, device=x.device, dtype=rdtype)
    angle = math.radians(p0) + math.radians(p1) * n / size
    apod = torch.polar(torch.ones_like(angle), angle)
    return apod * x


def _moving_average(x_real: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    width = kernel.numel()
    pad = (width - 1) // 2
    original_shape = x_real.shape
    flattened = x_real.reshape(-1, 1, original_shape[-1])
    conv_kernel = kernel.view(1, 1, -1).to(flattened.dtype)
    convolved = F.conv1d(flattened, conv_kernel, padding=pad)
    convolved = convolved[..., : original_shape[-1]]
    return convolved.reshape(original_shape)


def sol(x: torch.Tensor, fl: int = 16, fs: int = 1) -> torch.Tensor:
    """Solvent suppression filter."""
    width = fl * 2 + 1
    rdtype = x.real.dtype if x.is_complex() else x.dtype
    if fs == 1:
        filt = torch.ones(width, device=x.device, dtype=rdtype)
    elif fs == 2:
        filt = torch.cos(math.pi * torch.linspace(-0.5, 0.5, width, device=x.device, dtype=rdtype))
    elif fs == 3:
        filt = torch.cos(math.pi * torch.linspace(-0.5, 0.5, width, device=x.device, dtype=rdtype)) ** 2
    else:
        raise ValueError("fs must be 1, 2 or 3")
    filt = filt / filt.sum()

    if x.is_complex():
        low = torch.complex(_moving_average(x.real, filt), _moving_average(x.imag, filt))
    else:
        low = _moving_average(x, filt)
    return x - low


def process_ft1_numpy(
    data: Union[np.ndarray, torch.Tensor],
    *,
    indirect_pad_to_length: Optional[int] = 256,
    p0_indirect: float = 0.0,
    p1_indirect: float = 0.0,
    sin_pod: bool = True,
    off: float = 0.5,
    end: float = 1.0,
    pow: float = 1.0,
    c: float = 0.5,
    normalize: bool = True,
    return_complex: bool = False,
) -> Union[np.ndarray, torch.Tensor]:
    """Finish a direct-processed spectrum with complex indirect time last.

    Input axes are (..., direct frequency, indirect time), with States channels
    already combined into complex values. Output axes are (..., f1, f2).
    Direct solvent filtering, windowing, Fourier transform and phasing have
    already happened and are never repeated here.
    """
    is_torch = isinstance(data, torch.Tensor)
    device = data.device if is_torch else None
    data = data.detach().cpu().numpy() if is_torch else np.asarray(data)
    if data.ndim < 2 or not np.iscomplexobj(data):
        raise ValueError('FT1 processing requires complex indirect time on the last axis')
    if sin_pod:
        data = nmr_numpy.sin_pod(data, off=off, end=end, pow=pow, c=c)
    if indirect_pad_to_length is not None:
        pad = indirect_pad_to_length - data.shape[-1]
        if pad > 0:
            data = np.pad(data, [(0, 0)] * (data.ndim - 1) + [(0, pad)])
    data = nmr_numpy.phase_shift(nmr_numpy.inv_fft(data), p0=p0_indirect, p1=p1_indirect)
    data = np.swapaxes(data, -1, -2)
    out = data if return_complex else data.real
    if normalize:
        maximum = np.maximum(np.max(np.abs(out), axis=(-2, -1), keepdims=True), 1e-12)
        out = out / maximum
    if is_torch:
        out = torch.from_numpy(np.ascontiguousarray(out)).to(device=device)
    return out


def process_states_numpy(
    fid_cos: Union[np.ndarray, torch.Tensor],
    fid_sin: Union[np.ndarray, torch.Tensor],
    *,
    indirect_pad_to_length: Optional[int] = 256,
    direct_pad_to_length: Optional[int] = 256,
    p0: float = 0.0,
    p0_sigma: float = 0.0,
    p1: float = 0.0,
    p0_indirect: float = 0.0,
    p1_indirect: float = 0.0,
    apply_sol: bool = False,
    sol_fl: int = 16,
    sol_fs: int = 1,
    sin_pod: bool = True,
    off: float = 0.5,
    end: float = 1.0,
    pow: float = 1.0,
    c: float = 0.5,
    max_indirect: Optional[int] = None,
    normalize: bool = True,
    return_complex: bool = False,
    return_ft1: bool = False,
) -> Union[np.ndarray, torch.Tensor]:
    """Convert raw 2D States FID pair into processed 2D spectrum using nmr_numpy."""
    is_torch = isinstance(fid_cos, torch.Tensor)
    device = fid_cos.device if is_torch else None

    fc = fid_cos.detach().cpu().numpy() if is_torch else np.asarray(fid_cos)
    fs = fid_sin.detach().cpu().numpy() if is_torch else np.asarray(fid_sin)

    if p0_sigma > 0.0:
        p0 = p0 + float(np.random.normal(0.0, p0_sigma))

    if max_indirect is not None:
        fc = fc[..., :max_indirect, :]
        fs = fs[..., :max_indirect, :]

    orig_shape = fc.shape
    n1, n2 = orig_shape[-2], orig_shape[-1]
    batch_dims = orig_shape[:-2]

    # Interleave cosine and sine along indirect axis (2 * n1, n2)
    interleaved_shape = batch_dims + (2 * n1, n2)
    interleaved = np.empty(interleaved_shape, dtype=fc.dtype)
    interleaved[..., 0::2, :] = fc
    interleaved[..., 1::2, :] = fs

    data = interleaved

    # 1. Direct dimension: solvent suppression
    if apply_sol:
        data = nmr_numpy.sol(data, fl=sol_fl, fs=sol_fs)

    # 2. Direct dimension: sine-bell window
    if sin_pod:
        data = nmr_numpy.sin_pod(data, off=off, end=end, pow=pow, c=c)

    # 3. Direct dimension: zero-fill
    if direct_pad_to_length is not None:
        direct_pad_len = direct_pad_to_length - data.shape[-1]
        if direct_pad_len > 0:
            pad_width = [(0, 0)] * (data.ndim - 1) + [(0, direct_pad_len)]
            data = np.pad(data, pad_width=pad_width, constant_values=0)

    # 4. Direct dimension: inverse FFT and phase shift
    data = nmr_numpy.inv_fft(data)
    data = nmr_numpy.phase_shift(data, p0=p0, p1=p1)
    data = data.real

    # 5. Swap direct and indirect axes: combine interleaved real states into complex
    data = np.swapaxes(data, -1, -2)
    data = nmr_numpy.real_to_complex(data)

    if return_ft1:
        if is_torch:
            data = torch.from_numpy(np.ascontiguousarray(data)).to(device=device)
        return data

    out = process_ft1_numpy(
        data, indirect_pad_to_length=indirect_pad_to_length,
        p0_indirect=p0_indirect, p1_indirect=p1_indirect,
        sin_pod=sin_pod, off=off, end=end, pow=pow, c=c,
        normalize=normalize, return_complex=return_complex,
    )

    if is_torch:
        out = torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32)).to(device=device)
    return out


# Alias for backward compatibility
process_states = process_states_numpy


class SpectrumProcessor:
    """Process 2D States FIDs, or finish FT1 with ``process_ft1``, via nmr_numpy.

    Uses tested nmr_numpy routines matching inference and experimental pipelines.
    Configurable via OmegaConf/Hydra.
    """
    def __init__(
        self,
        indirect_pad_to_length: Optional[int] = 256,
        direct_pad_to_length: Optional[int] = 256,
        p0: float = 0.0,
        p0_sigma: float = 0.0,
        p1: float = 0.0,
        p0_indirect: float = 0.0,
        p1_indirect: float = 0.0,
        apply_sol: bool = False,
        sol_fl: int = 16,
        sol_fs: int = 1,
        sin_pod: bool = True,
        off: float = 0.5,
        end: float = 1.0,
        pow: float = 1.0,
        c: float = 0.5,
        normalize: bool = True,
        return_complex: bool = False,
        normalizer=None,
        training: bool = False,
    ) -> None:
        self.indirect_pad_to_length = indirect_pad_to_length
        self.direct_pad_to_length = direct_pad_to_length
        self.p0 = p0
        self.p0_sigma = p0_sigma
        self.p1 = p1
        self.p0_indirect = p0_indirect
        self.p1_indirect = p1_indirect
        self.apply_sol = apply_sol
        self.sol_fl = sol_fl
        self.sol_fs = sol_fs
        self.sin_pod = sin_pod
        self.off = off
        self.end = end
        self.pow = pow
        self.c = c
        self.normalize = normalize
        self.return_complex = return_complex
        self.normalizer = normalizer
        self.train(training)

    def train(self, mode: bool = True):
        """Select normalization mode before generating data or starting workers."""
        if not isinstance(mode, bool):
            raise ValueError('training mode must be boolean')
        self.training = mode
        if isinstance(self.normalizer, torch.nn.Module):
            self.normalizer.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def __call__(
        self,
        fid_cos: Union[torch.Tensor, np.ndarray],
        fid_sin: Union[torch.Tensor, np.ndarray],
        *,
        max_indirect: Optional[int] = None,
        p0: Optional[float] = None,
        p1: Optional[float] = None,
        p0_indirect: Optional[float] = None,
        p1_indirect: Optional[float] = None,
        p0_sigma: Optional[float] = None,
    ) -> Union[torch.Tensor, np.ndarray]:
        """Process States FIDs into final 2D spectrum."""
        result = process_states_numpy(
            fid_cos,
            fid_sin,
            indirect_pad_to_length=self.indirect_pad_to_length,
            direct_pad_to_length=self.direct_pad_to_length,
            p0=self.p0 if p0 is None else p0,
            p0_sigma=self.p0_sigma if p0_sigma is None else p0_sigma,
            p1=self.p1 if p1 is None else p1,
            p0_indirect=self.p0_indirect if p0_indirect is None else p0_indirect,
            p1_indirect=self.p1_indirect if p1_indirect is None else p1_indirect,
            apply_sol=self.apply_sol,
            sol_fl=self.sol_fl,
            sol_fs=self.sol_fs,
            sin_pod=self.sin_pod,
            off=self.off,
            end=self.end,
            pow=self.pow,
            c=self.c,
            max_indirect=max_indirect,
            normalize=self.normalize and self.normalizer is None,
            return_complex=self.return_complex,
        )
        return self.normalizer(result) if self.normalize and self.normalizer is not None else result

    def process_ft1(
        self,
        data: Union[torch.Tensor, np.ndarray],
        *,
        p0_indirect: Optional[float] = None,
        p1_indirect: Optional[float] = None,
    ) -> Union[torch.Tensor, np.ndarray]:
        """Finish complex indirect time, then use the same full-field normalizer.

        Input axes are (..., direct frequency, indirect time). File layout and
        direct frequency grid conversion are handled by the inference loader.
        """
        result = process_ft1_numpy(
            data, indirect_pad_to_length=self.indirect_pad_to_length,
            p0_indirect=self.p0_indirect if p0_indirect is None else p0_indirect,
            p1_indirect=self.p1_indirect if p1_indirect is None else p1_indirect,
            sin_pod=self.sin_pod, off=self.off, end=self.end, pow=self.pow, c=self.c,
            normalize=self.normalize and self.normalizer is None,
            return_complex=self.return_complex,
        )
        return self.normalizer(result) if self.normalize and self.normalizer is not None else result

    def output_shape(self, grid: AcquisitionGrid) -> tuple[int, int]:
        """Compute the final (n_row, n_col) shape of the processed 2D spectrum."""
        n1 = self.indirect_pad_to_length if self.indirect_pad_to_length is not None else (1 << (grid.n1 - 1).bit_length())
        n2 = self.direct_pad_to_length if self.direct_pad_to_length is not None else (1 << (grid.n2 - 1).bit_length())
        return (int(n1), int(n2))


# ==============================================================================
# 7. Data Generator (Peak parameters sampling + NMR simulation)
# ==============================================================================

class ModularNMRSimulator:
    """Measure a precomputed process trajectory and process its visible FID.

    ``dummy_scans`` counts individual unobserved runs, not States pairs.
    The next 2*n1 trajectory entries become n1 visible cosine/sine pairs.

    Supported output tags:
    - 'trajectories_raw': tuple of visible (traj_c, traj_s)
    - 'trajectories': full timed process trajectory, including dummy scans
    - 'fid': tuple of (fid_cos, fid_sin)
    - 'spectrum': processed 2D spectrum
    """
    SUPPORTED_OUTPUTS: tuple[str, ...] = ("trajectories_raw", "trajectories", "fid", "spectrum")

    def __init__(
        self,
        grid: AcquisitionGrid,
        dummy_scans: int = 0,
        fid_simulator: Optional[NMR2DFIDSimulator] = None,
        processor: Optional[SpectrumProcessor] = None,
        output: Union[str, Sequence[str]] = "spectrum",
    ) -> None:
        if not isinstance(dummy_scans, int) or dummy_scans < 0:
            raise ValueError("dummy_scans must be a nonnegative integer")
        self.grid = grid
        self.dummy_scans = dummy_scans
        self.fid_simulator = fid_simulator or NMR2DFIDSimulator(grid)
        self.processor = processor or SpectrumProcessor()
        self.output = output

    @property
    def spectrum_shape(self) -> tuple[int, int]:
        """Final shape (n_row, n_col) of the processed 2D spectrum."""
        return self.processor.output_shape(self.grid)

    @property
    def required_process_time(self) -> torch.Tensor:
        """Run times from process start through the last visible States scan."""
        count = self.dummy_scans + 2 * self.grid.n1
        return (torch.arange(count, device=self.grid._device, dtype=self.grid.dtype) * self.grid.t_r).view(1, count, 1)

    def _visible_trajectories(self, trajectory: PeakTrajectory) -> tuple[PeakTrajectory, PeakTrajectory]:
        """Validate the external process grid and select measured States pairs."""
        time = trajectory.time
        expected_time = self.required_process_time
        if time.ndim != 3 or time.shape[0] != 1 or time.shape[2] != 1:
            raise ValueError("trajectory.time must have shape (1, n_scans, 1)")
        if not torch.is_floating_point(time):
            raise ValueError("trajectory.time must be floating point")
        if time.shape[1] < expected_time.shape[1]:
            raise ValueError(f"trajectory needs at least {expected_time.shape[1]} scans")
        if not torch.allclose(
            time[:, :expected_time.shape[1], :],
            expected_time.to(device=time.device, dtype=time.dtype),
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError("trajectory times must start at zero and advance by grid.t_r")
        if trajectory.f1.ndim != 3:
            raise ValueError("trajectory.f1 must have shape (n_peaks, n_scans, 1)")
        n_peaks = trajectory.f1.shape[0]
        for name in ("f1", "f2", "amp"):
            values = getattr(trajectory, name)
            if values.ndim != 3 or values.shape != (n_peaks, time.shape[1], 1):
                raise ValueError(f"trajectory.{name} must have shape (n_peaks, n_scans, 1)")
        visible = trajectory.time_slice(slice(self.dummy_scans, expected_time.shape[1]))
        return visible.time_slice(slice(None, None, 2)), visible.time_slice(slice(1, None, 2))

    def __call__(
        self,
        trajectory: PeakTrajectory,
        *,
        r1: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
        r2: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
        fwhm1: Optional[float] = None,
        fwhm2: Optional[float] = None,
        mix_gaussian: float = 0.0,
        max_indirect: Optional[int] = None,
        sum_peaks: bool = True,
        add_noise: bool = False,
        output: Optional[Union[str, Sequence[str]]] = None,
        **extra_kwargs: Any,
    ) -> Union[Any, dict[str, Any]]:
        """Run simulation pipeline and return requested output stage(s).

        Args:
            trajectory: Full timed process trajectory, including dummy scans.
            r1: Indirect exponential relaxation rates.
            r2: Direct exponential relaxation rates.
            fwhm1: Indirect target FWHM in Hz, as an alternative to r1.
            fwhm2: Direct target FWHM in Hz, as an alternative to r2.
            mix_gaussian: Shared Gaussian fraction for dimensions using FWHM.
            max_indirect: Maximum number of indirect increments to process.
            sum_peaks: Whether to sum contributions across peaks in FID.
            add_noise: Whether to add noise to FID simulation.
            output: Stage(s) to return. Supported tags:
                - 'trajectories_raw': tuple of (traj_c, traj_s)
                - 'trajectories': the full input process trajectory
                - 'fid': tuple of (fid_cos, fid_sin)
                - 'spectrum': processed 2D spectrum
                If a single string, returns that item directly.
                If a sequence of strings, returns a dict with {tag: value}.
                Defaults to 'spectrum' (or self.output).
            **extra_kwargs: Dynamic overrides for noise and phase processing:
                noise_std, t1_noise_level, p0, p1, p0_indirect, p1_indirect.
        """
        target_output = output if output is not None else self.output
        is_single_output = isinstance(target_output, str)
        requested_tags = [target_output] if is_single_output else list(target_output)

        for tag in requested_tags:
            if tag not in self.SUPPORTED_OUTPUTS:
                raise ValueError(
                    f"Unknown output tag '{tag}'. Supported tags are: {self.SUPPORTED_OUTPUTS}"
                )

        results: dict[str, Any] = {}

        for dim, rate, fwhm in ((1, r1, fwhm1), (2, r2, fwhm2)):
            if (rate is None) == (fwhm is None):
                raise ValueError(f"Specify exactly one of r{dim} and fwhm{dim}")
        if fwhm1 is None and fwhm2 is None and mix_gaussian != 0:
            raise ValueError("mix_gaussian requires fwhm1 or fwhm2")

        # Select visible runs. The preceding process states generate no FID.
        traj_c, traj_s = self._visible_trajectories(trajectory)
        if "trajectories_raw" in requested_tags:
            results["trajectories_raw"] = (traj_c, traj_s)
        if "trajectories" in requested_tags:
            results["trajectories"] = trajectory

        # 2. Simulate States FIDs (only if fid or spectrum is requested)
        needs_fid = "fid" in requested_tags or "spectrum" in requested_tags
        if needs_fid:
            gaussian_rates = {}
            if fwhm1 is not None:
                n1 = self.grid.n1
                if max_indirect is not None:
                    n1 = len(range(n1)[:max_indirect])
                r1, gaussian_rates["r1_gaussian"] = self._linewidth_rates(
                    fwhm1, mix_gaussian, n1, self.grid.sw1)
            if fwhm2 is not None:
                r2, gaussian_rates["r2_gaussian"] = self._linewidth_rates(
                    fwhm2, mix_gaussian, self.grid.n2, self.grid.sw2)
            dev, rdtype = self.grid.device, self.grid.dtype
            noise_std = extra_kwargs.get("noise_std", self.fid_simulator.noise_std)
            t1_noise_level = extra_kwargs.get("t1_noise_level", self.fid_simulator.t1_noise_level)
            fid_cos, fid_sin = self.fid_simulator(
                traj_c,
                traj_s,
                r1=_prepare_param(r1, dev, rdtype),
                r2=_prepare_param(r2, dev, rdtype),
                sum_peaks=sum_peaks,
                add_noise=add_noise,
                noise_std=noise_std,
                t1_noise_level=t1_noise_level,
                generator=extra_kwargs.get("generator"),
                **gaussian_rates,
            )
            if "fid" in requested_tags:
                results["fid"] = (fid_cos, fid_sin)

        # 3. Process into 2D spectrum (only if spectrum is requested)
        if "spectrum" in requested_tags:
            p0 = extra_kwargs.get("p0", None)
            p1 = extra_kwargs.get("p1", None)
            p0_indirect = extra_kwargs.get("p0_indirect", None)
            p1_indirect = extra_kwargs.get("p1_indirect", None)
            spectrum = self.processor(
                fid_cos,
                fid_sin,
                max_indirect=max_indirect,
                p0=p0,
                p1=p1,
                p0_indirect=p0_indirect,
                p1_indirect=p1_indirect,
                p0_sigma=extra_kwargs.get("p0_sigma"),
            )
            results["spectrum"] = spectrum

        if is_single_output:
            return results[target_output]
        return {tag: results[tag] for tag in requested_tags}

    def _linewidth_rates(self, fwhm, mix_gaussian, n_points, spectral_width):
        processor = self.processor
        window = None
        if processor.sin_pod and n_points > 0:
            window = nmr_numpy.sin_pod(
                np.ones(n_points), off=processor.off, end=processor.end,
                pow=processor.pow, c=processor.c,
            )
        return calibrate_linewidth(fwhm, mix_gaussian, n_points, spectral_width, window=window)


# ==============================================================================
# 8. Unified Random Parameter Distributions
# ==============================================================================

class Distribution(ABC):
    """Abstract base class for all parameter sampling distributions."""

    @abstractmethod
    def sample(
        self,
        size: Union[int, tuple[int, ...]] = (),
        generator: Optional[torch.Generator] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Sample values as a torch.Tensor."""
        pass

    def sample_scalar(self, generator: Optional[torch.Generator] = None) -> float:
        """Sample a single scalar float value."""
        return float(self.sample((), generator=generator, device="cpu", dtype=torch.float32).item())

    def __call__(
        self,
        size: Union[int, tuple[int, ...]] = (),
        generator: Optional[torch.Generator] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return self.sample(size, generator=generator, device=device, dtype=dtype)


class Uniform(Distribution):
    """Uniform distribution over [low, high)."""

    def __init__(self, low: float, high: float) -> None:
        self.low = float(low)
        self.high = float(high)

    def sample(
        self,
        size: Union[int, tuple[int, ...]] = (),
        generator: Optional[torch.Generator] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        s = (size,) if isinstance(size, int) else tuple(size)
        target_device = torch.device(device) if device is not None else None
        sample_device = generator.device if generator is not None else target_device
        rand = torch.rand(s, generator=generator, device=sample_device, dtype=dtype)
        if target_device is not None and rand.device != target_device:
            rand = rand.to(device=target_device)
        return self.low + (self.high - self.low) * rand


class LogUniform(Distribution):
    """Log-uniform (geometric/reciprocal) distribution: exp(Uniform(ln(low), ln(high)))."""

    def __init__(self, low: float, high: float) -> None:
        if low <= 0 or high <= 0:
            raise ValueError(f"LogUniform bounds must be positive, got low={low}, high={high}")
        self.low = float(low)
        self.high = float(high)
        self._log_low = math.log(self.low)
        self._log_high = math.log(self.high)

    def sample(
        self,
        size: Union[int, tuple[int, ...]] = (),
        generator: Optional[torch.Generator] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        s = (size,) if isinstance(size, int) else tuple(size)
        target_device = torch.device(device) if device is not None else None
        sample_device = generator.device if generator is not None else target_device
        rand = torch.rand(s, generator=generator, device=sample_device, dtype=dtype)
        if target_device is not None and rand.device != target_device:
            rand = rand.to(device=target_device)
        log_val = self._log_low + (self._log_high - self._log_low) * rand
        return torch.exp(log_val)


# Alias for LogUniform
Geometric = LogUniform


class Normal(Distribution):
    """Gaussian (Normal) distribution with optional truncation/clamping bounds."""

    def __init__(
        self,
        mean: float = 0.0,
        std: float = 1.0,
        low: Optional[float] = None,
        high: Optional[float] = None,
    ) -> None:
        self.mean = float(mean)
        self.std = float(std)
        self.low = float(low) if low is not None else None
        self.high = float(high) if high is not None else None

    def sample(
        self,
        size: Union[int, tuple[int, ...]] = (),
        generator: Optional[torch.Generator] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        s = (size,) if isinstance(size, int) else tuple(size)
        target_device = torch.device(device) if device is not None else None
        sample_device = generator.device if generator is not None else target_device
        randn = torch.randn(s, generator=generator, device=sample_device, dtype=dtype)
        if target_device is not None and randn.device != target_device:
            randn = randn.to(device=target_device)
        val = self.mean + self.std * randn
        if self.low is not None or self.high is not None:
            val = torch.clamp(val, min=self.low, max=self.high)
        return val


# Alias for Normal
Gaussian = Normal


class LogNormal(Distribution):
    """Log-Normal distribution: exp(Normal(mean, std)) with optional bounds."""

    def __init__(
        self,
        mean: float = 0.0,
        std: float = 1.0,
        low: Optional[float] = None,
        high: Optional[float] = None,
    ) -> None:
        self.mean = float(mean)
        self.std = float(std)
        self.low = float(low) if low is not None else None
        self.high = float(high) if high is not None else None

    def sample(
        self,
        size: Union[int, tuple[int, ...]] = (),
        generator: Optional[torch.Generator] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        s = (size,) if isinstance(size, int) else tuple(size)
        target_device = torch.device(device) if device is not None else None
        sample_device = generator.device if generator is not None else target_device
        randn = torch.randn(s, generator=generator, device=sample_device, dtype=dtype)
        if target_device is not None and randn.device != target_device:
            randn = randn.to(device=target_device)
        val = torch.exp(self.mean + self.std * randn)
        if self.low is not None or self.high is not None:
            val = torch.clamp(val, min=self.low, max=self.high)
        return val


class DiscreteUniform(Distribution):
    """Discrete uniform integer distribution in [low, high] inclusive."""

    def __init__(self, low: int, high: int) -> None:
        self.low = int(low)
        self.high = int(high)

    def sample(
        self,
        size: Union[int, tuple[int, ...]] = (),
        generator: Optional[torch.Generator] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.long,
    ) -> torch.Tensor:
        s = (size,) if isinstance(size, int) else tuple(size)
        target_device = torch.device(device) if device is not None else None
        sample_device = generator.device if generator is not None else target_device
        res = torch.randint(self.low, self.high + 1, s, generator=generator, device=sample_device, dtype=dtype)
        if target_device is not None and res.device != target_device:
            res = res.to(device=target_device)
        return res

    def sample_scalar(self, generator: Optional[torch.Generator] = None) -> int:
        gen_device = generator.device if generator is not None else None
        return int(torch.randint(self.low, self.high + 1, (1,), generator=generator, device=gen_device).item())


class LogDiscreteUniform(Distribution):
    """Log-discrete uniform integer distribution in [low, high] inclusive."""

    def __init__(self, low: int, high: int) -> None:
        if low <= 0 or high <= 0:
            raise ValueError(f"LogDiscreteUniform bounds must be positive, got low={low}, high={high}")
        self.low = int(low)
        self.high = int(high)
        self._log_low = math.log(self.low)
        self._log_high = math.log(self.high)

    def sample(
        self,
        size: Union[int, tuple[int, ...]] = (),
        generator: Optional[torch.Generator] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.long,
    ) -> torch.Tensor:
        s = (size,) if isinstance(size, int) else tuple(size)
        target_device = torch.device(device) if device is not None else None
        sample_device = generator.device if generator is not None else target_device
        rand = torch.rand(s, generator=generator, device=sample_device, dtype=torch.float32)
        log_val = self._log_low + (self._log_high - self._log_low) * rand
        val = torch.floor(torch.exp(log_val)).to(dtype=dtype)
        val = torch.clamp(val, min=self.low, max=self.high)
        if target_device is not None and val.device != target_device:
            val = val.to(device=target_device)
        return val

    def sample_scalar(self, generator: Optional[torch.Generator] = None) -> int:
        gen_device = generator.device if generator is not None else None
        rand = torch.rand((1,), generator=generator, device=gen_device, dtype=torch.float32)
        log_val = self._log_low + (self._log_high - self._log_low) * rand
        val = int(torch.floor(torch.exp(log_val)).item())
        return max(self.low, min(val, self.high))


class Choice(Distribution):
    """Categorical choice from predefined values with optional probabilities."""

    def __init__(
        self,
        values: Sequence[Any],
        p: Optional[Sequence[float]] = None,
    ) -> None:
        self.values = list(values)
        if p is not None:
            p_arr = np.asarray(p, dtype=np.float64)
            self.p = (p_arr / p_arr.sum()).tolist()
        else:
            self.p = None

    def sample(
        self,
        size: Union[int, tuple[int, ...]] = (),
        generator: Optional[torch.Generator] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        s = (size,) if isinstance(size, int) else tuple(size)
        total_num = math.prod(s) if s else 1
        is_numeric = all(isinstance(v, (int, float)) for v in self.values)
        indices = self._sample_indices(total_num, generator).cpu().numpy()
        if is_numeric:
            arr = np.array([self.values[i] for i in indices], dtype=np.float32).reshape(s)
            return torch.as_tensor(arr, device=device, dtype=dtype)
        else:
            return torch.as_tensor(indices.reshape(s), device=device, dtype=torch.long)

    def sample_scalar(self, generator: Optional[torch.Generator] = None) -> Any:
        idx = int(self._sample_indices(1, generator).item())
        return self.values[idx]

    def _sample_indices(self, count: int, generator: Optional[torch.Generator]) -> torch.Tensor:
        device = generator.device if generator is not None else "cpu"
        if count == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        probabilities = (torch.ones(len(self.values), device=device) if self.p is None
                         else torch.tensor(self.p, device=device))
        return torch.multinomial(probabilities, count, replacement=True, generator=generator)


class Constant(Distribution):
    """Constant (deterministic) value."""

    def __init__(self, value: float) -> None:
        self.value = float(value)

    def sample(
        self,
        size: Union[int, tuple[int, ...]] = (),
        generator: Optional[torch.Generator] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        s = (size,) if isinstance(size, int) else tuple(size)
        return torch.full(s, self.value, device=device, dtype=dtype)

    def sample_scalar(self, generator: Optional[torch.Generator] = None) -> float:
        return self.value


def parse_distribution(spec: Any, default_dist: str = "uniform") -> Distribution:
    """Parse a distribution specification into a Distribution object.

    Supported formats:
    - Distribution instance -> returned as is
    - scalar float/int -> Constant(val)
    - 2-element tuple/list of numbers [a, b]:
        - if default_dist == 'discrete_uniform': DiscreteUniform(a, b)
        - else: Uniform(a, b)
    - Mapping (dict or OmegaConf DictConfig):
        {'dist': 'uniform', 'low': a, 'high': b}
        {'dist': 'log_uniform', 'low': a, 'high': b}
        {'dist': 'geometric', 'low': a, 'high': b}
        {'dist': 'normal', 'mean': m, 'std': s}
        {'dist': 'gaussian', 'mean': m, 'std': s}
        {'dist': 'lognormal', 'mean': m, 'std': s}
        {'dist': 'discrete_uniform', 'low': a, 'high': b}
        {'dist': 'choice', 'values': [...], 'p': [...]}
        {'dist': 'constant', 'value': c}
    """
    if isinstance(spec, Distribution):
        return spec
    if isinstance(spec, (int, float)):
        return Constant(float(spec))
    if isinstance(spec, SequenceABC) and not isinstance(spec, (str, bytes)):
        seq = [float(v) if isinstance(v, (int, float)) else v for v in spec]
        if len(seq) == 2 and all(isinstance(v, (int, float)) for v in seq):
            if default_dist in ("discrete_uniform", "randint"):
                return DiscreteUniform(int(seq[0]), int(seq[1]))
            return Uniform(float(seq[0]), float(seq[1]))
        else:
            return Choice(seq)
    if isinstance(spec, Mapping):
        spec_dict = dict(spec)
        dist_type = spec_dict.pop("dist", spec_dict.pop("type", default_dist)).lower()
        if dist_type == "uniform":
            return Uniform(**spec_dict)
        elif dist_type in ("log_uniform", "geometric"):
            return LogUniform(**spec_dict)
        elif dist_type in ("normal", "gaussian"):
            return Normal(**spec_dict)
        elif dist_type in ("lognormal", "log_normal"):
            return LogNormal(**spec_dict)
        elif dist_type in ("discrete_uniform", "randint"):
            return DiscreteUniform(**spec_dict)
        elif dist_type in ("log_discrete_uniform", "log_randint"):
            return LogDiscreteUniform(**spec_dict)
        elif dist_type == "choice":
            return Choice(**spec_dict)
        elif dist_type == "constant":
            return Constant(**spec_dict)
        else:
            raise ValueError(f"Unknown distribution type: '{dist_type}'")
    raise TypeError(f"Cannot parse distribution from {type(spec)}: {spec}")


# ==============================================================================
# 9. Peak Parameters Sampler & Spectrum Sampler
# ==============================================================================

class CorrelatedPixelShifts:
    """Sample crowded continuous pixel shifts using the legacy Gaussian cloud rule.

    Bounds are half-open offsets from the spectrum center. Sigma and alpha may
    be scalars, ranges, or v2 distribution specifications.
    """

    def __init__(self, row_min: int, row_max: int, col_min: int, col_max: int,
                 sigma: Any = 5.0, alpha: Any = 10.0, minimal_distance: float = 1.0) -> None:
        if row_max <= row_min or col_max <= col_min:
            raise ValueError("Pixel shift bounds must have positive area")
        if minimal_distance < 0:
            raise ValueError("minimal_distance must be non-negative")
        self.row_min, self.row_max = row_min, row_max
        self.col_min, self.col_max = col_min, col_max
        self.sigma_dist = parse_distribution(sigma)
        self.alpha_dist = parse_distribution(alpha)
        self.minimal_distance = float(minimal_distance)

    def sample(self, n_peaks: int, generator: Optional[torch.Generator] = None) -> np.ndarray:
        if n_peaks < 0:
            raise ValueError("n_peaks must be non-negative")
        sigma = float(self.sigma_dist.sample_scalar(generator))
        alpha = float(self.alpha_dist.sample_scalar(generator))
        if not math.isfinite(sigma) or not math.isfinite(alpha) or sigma <= 0 or alpha < 0:
            raise ValueError("sigma must be finite and positive; alpha must be finite and non-negative")

        # Seed NumPy from the dataset generator so __getitem__(index) is repeatable.
        seed = int(torch.randint(0, 2**63 - 1, (), generator=generator).item())
        rng = np.random.default_rng(seed)
        rows, cols = int(np.ceil(self.row_max - self.row_min)), int(np.ceil(self.col_max - self.col_min))
        probabilities = np.ones((rows, cols), dtype=np.float64)
        row_grid, col_grid = np.ogrid[:rows, :cols]
        shifts = np.empty((n_peaks, 2), dtype=np.float64)

        for i in range(n_peaks):
            for _attempt in range(10_000):
                total = probabilities.sum()
                if total <= 0:
                    raise ValueError("No available pixels remain for the requested minimal_distance")
                index = rng.choice(rows * cols, p=(probabilities / total).ravel())
                row, col = divmod(int(index), cols)
                candidate = np.array([row + self.row_min, col + self.col_min]) + rng.uniform(-0.5, 0.5, size=2)
                if i and self.minimal_distance > 0:
                    if np.any(np.sum((shifts[:i] - candidate) ** 2, axis=1) < self.minimal_distance**2):
                        continue
                shifts[i] = candidate
                break
            else:
                raise ValueError("Could not place all peaks with the requested minimal_distance")

            center = candidate - [self.row_min, self.col_min]
            dist_sq = (row_grid - center[0]) ** 2 + (col_grid - center[1]) ** 2
            cloud = np.exp(-dist_sq / (2 * sigma**2))
            probabilities += alpha * cloud * (probabilities > 0)
            probabilities /= probabilities.mean()
            if self.minimal_distance > 0:
                threshold = max(0.0, self.minimal_distance - 0.707)
                probabilities[dist_sq < threshold**2] = 0
        return shifts.astype(np.float32)

    def __call__(self, n_peaks: int, generator: Optional[torch.Generator] = None) -> np.ndarray:
        return self.sample(n_peaks, generator=generator)


class GaussianSpectrumNoise:
    """Add image-domain Gaussian noise with one random scale per spectrum."""

    def __init__(self, noise_min: float = 0.0, noise_max: float = 0.05) -> None:
        if noise_min < 0 or noise_max < noise_min:
            raise ValueError("Require 0 <= noise_min <= noise_max")
        self.noise_min, self.noise_max = float(noise_min), float(noise_max)

    def __call__(self, spectrum: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        scale = self.noise_min + (self.noise_max - self.noise_min) * torch.rand((), generator=generator).item()
        noise = torch.randn(spectrum.shape, generator=generator, dtype=spectrum.dtype)
        return spectrum + scale * noise.to(spectrum.device)


class BaselineSpectrumNoise:
    """Add the legacy low-frequency sine/cosine baseline to one spectrum."""

    def __init__(self, intensity_min: float = 0.0, intensity_max: float = 0.05) -> None:
        if intensity_min < 0 or intensity_max < intensity_min:
            raise ValueError("Require 0 <= intensity_min <= intensity_max")
        self.intensity_min, self.intensity_max = float(intensity_min), float(intensity_max)

    def __call__(self, spectrum: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        draws = torch.rand(5, generator=generator).tolist()
        intensity = self.intensity_min + (self.intensity_max - self.intensity_min) * draws[0]
        freq_x, freq_y = 0.5 + 1.5 * draws[1], 0.5 + 1.5 * draws[2]
        phase_x, phase_y = 2 * math.pi * draws[3], 2 * math.pi * draws[4]
        height, width = spectrum.shape[-2:]
        x = torch.linspace(0, 1, width, device=spectrum.device, dtype=spectrum.dtype)
        y = torch.linspace(0, 1, height, device=spectrum.device, dtype=spectrum.dtype)
        baseline = torch.sin(2 * math.pi * freq_x * x + phase_x).unsqueeze(0)
        baseline = baseline * torch.cos(2 * math.pi * freq_y * y + phase_y).unsqueeze(1)
        return spectrum + intensity * baseline



class PeakParametersSampler:
    """Sample all peak-specific parameters in one module.

    The reference positions are steady positions for ExponentialTrajectory.

    Supports:
    1. Grid shifts generator (e.g. RandomShiftGenerator with minimal distance in pixels).
    2. Direct frequency distributions for f1 and f2.

    curve_params and amplitude_params are sampled independently per peak.
    Separate gain parameters are recorded as amplitude_<name> in peak_table.
    Override _sample_parameters to jointly sample arbitrary peak properties;
    __call__ derives positions and metadata from those draws. Shared r1/r2,
    noise, phase errors, and peak count belong to SpectrumParametersSampler.
    """

    def __init__(
        self,
        grid: AcquisitionGrid,
        *,
        f1_dist: Optional[Any] = None,
        f2_dist: Optional[Any] = None,
        shifts_generator: Optional[Any] = None,
        a0_dist: Any = (0.5, 2.0),
        curve_params: Optional[Mapping[str, Any]] = None,
        amplitude_params: Optional[Mapping[str, Any]] = None,
        spectrum_shape: Optional[tuple[int, int]] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.grid = grid
        self._user_set_spectrum_shape = spectrum_shape is not None
        self.spectrum_shape = tuple(spectrum_shape) if spectrum_shape is not None else (grid.n1, grid.n2)
        self.device = torch.device(device if device is not None else grid.device)
        self.dtype = dtype

        self.shifts_generator = shifts_generator
        self.f1_dist = parse_distribution(f1_dist) if f1_dist is not None else None
        self.f2_dist = parse_distribution(f2_dist) if f2_dist is not None else None

        if self.shifts_generator is None and self.f1_dist is None:
            margin1 = grid.sw1 * 0.15
            self.f1_dist = Uniform(-grid.sw1 / 2.0 + margin1, grid.sw1 / 2.0 - margin1)
        if self.shifts_generator is None and self.f2_dist is None:
            margin2 = grid.sw2 * 0.15
            self.f2_dist = Uniform(-grid.sw2 / 2.0 + margin2, grid.sw2 / 2.0 - margin2)

        self.a0_dist = parse_distribution(a0_dist)

        self.curve_distributions: dict[str, Distribution] = {}
        if curve_params is not None:
            for k, v in curve_params.items():
                self.curve_distributions[k] = parse_distribution(v)
        # None means legacy shared parameters; {} means independent defaults.
        self.amplitude_distributions = (
            None if amplitude_params is None else
            {k: parse_distribution(v) for k, v in amplitude_params.items()}
        )

    def __call__(
        self,
        n_peaks: int,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, Any]:
        """Sample all peak parameters for N peaks."""
        n_peaks = _validate_peak_count(n_peaks)

        sampled = self._sample_parameters(n_peaks, generator=generator)
        f1 = sampled["f1_steady"]
        f2 = sampled["f2_steady"]
        pos_hz = torch.stack((f1.flatten(), f2.flatten()), dim=-1).detach().cpu().numpy()
        pos_px = self.grid.frequencies_to_pixels(pos_hz, spectrum_shape=self.spectrum_shape)
        peak_table = {
            name: value.detach().flatten().cpu().numpy()
            for name, value in (("f1_steady", f1), ("f2_steady", f2), ("a0", sampled["a0"]))
        }
        peak_table.update(px_row=pos_px[:, 0], px_col=pos_px[:, 1])
        for name, value in sampled["curve_params"].items():
            peak_table[name] = value.detach().flatten().cpu().numpy()
        if sampled.get("amplitude_params") is not None:
            for name, value in sampled["amplitude_params"].items():
                peak_table[f"amplitude_{name}"] = value.detach().flatten().cpu().numpy()
        return dict(sampled, positions_px=pos_px, positions_hz=pos_hz, peak_table=peak_table)

    def _sample_parameters(self, n_peaks: int,
                           generator: Optional[torch.Generator] = None) -> dict[str, Any]:
        """Joint sampling hook; return (n_peaks, 1, 1) tensors and curve mappings.

        Required keys: f1_steady, f2_steady, a0, curve_params. Optional key:
        amplitude_params. Defaults are independent except when a correlated
        shifts_generator is configured. Subclasses may correlate any of these
        properties; positions and peak_table are constructed afterwards.
        """

        # 1. Steady positions for a decaying exponential process.
        if self.shifts_generator is not None:
            # Native samplers receive the per-item RNG; legacy callables remain supported.
            shifts = (self.shifts_generator.sample(n_peaks, generator=generator)
                      if isinstance(self.shifts_generator, CorrelatedPixelShifts)
                      else self.shifts_generator(n_peaks))
            if getattr(self.shifts_generator, "row_min", 0) < 0:
                pos_px = np.asarray(shifts, dtype=np.float32) + np.array(
                    [self.spectrum_shape[0] // 2, self.spectrum_shape[1] // 2], dtype=np.float32
                )
            else:
                pos_px = np.asarray(shifts, dtype=np.float32)
            pos_hz = self.grid.pixels_to_frequencies(pos_px, spectrum_shape=self.spectrum_shape)
            f1_steady_hz = torch.as_tensor(pos_hz[:, 0], device=self.device, dtype=self.dtype).view(n_peaks, 1, 1)
            f2_steady_hz = torch.as_tensor(pos_hz[:, 1], device=self.device, dtype=self.dtype).view(n_peaks, 1, 1)
        else:
            f1_t = self.f1_dist.sample(n_peaks, generator=generator, device=self.device, dtype=self.dtype)
            f2_t = self.f2_dist.sample(n_peaks, generator=generator, device=self.device, dtype=self.dtype)
            f1_steady_hz = f1_t.view(n_peaks, 1, 1)
            f2_steady_hz = f2_t.view(n_peaks, 1, 1)

        # 2. Peak amplitude scale (damping is shared by the spectrum).
        a0 = self.a0_dist.sample(n_peaks, generator=generator, device=self.device, dtype=self.dtype).view(n_peaks, 1, 1)

        # 3. Dynamic curve parameters
        curve_params_t: dict[str, torch.Tensor] = {}
        for k, dist in self.curve_distributions.items():
            curve_params_t[k] = dist.sample(n_peaks, generator=generator, device=self.device, dtype=self.dtype).view(n_peaks, 1, 1)
        amplitude_params_t = None
        if self.amplitude_distributions is not None:
            amplitude_params_t = {
                k: dist.sample(n_peaks, generator=generator, device=self.device,
                               dtype=self.dtype).view(n_peaks, 1, 1)
                for k, dist in self.amplitude_distributions.items()
            }

        return {
            "f1_steady": f1_steady_hz,
            "f2_steady": f2_steady_hz,
            "a0": a0,
            "curve_params": curve_params_t,
            "amplitude_params": amplitude_params_t,
        }


class BoundedExponentialPeakSampler(PeakParametersSampler):
    """Draw signed steady-minus-start shifts, then feasible steady positions.

    Both endpoints lie in frequency_limits_hz, so exponential interpolation
    with positive tau_f stays inside that envelope. Shift distributions must
    have finite support (uniform, constant, choice, or a bounded normal).
    Experiment ranges and acquisition dimensions belong in configuration.
    """

    def __init__(self, grid, *, frequency_limits_hz, delta_f1_dist,
                 delta_f2_dist, tau_f_dist=1.0, stationary_spectrum_probability=0.0,
                 stationary_peak_probability=0.0, **kwargs):
        super().__init__(grid, **kwargs)
        self.shift_distributions = [parse_distribution(delta_f1_dist),
                                    parse_distribution(delta_f2_dist)]
        self.tau_distribution = parse_distribution(tau_f_dist)
        self.frequency_limits_hz = np.asarray(frequency_limits_hz, dtype=float).copy()
        for probability in (stationary_spectrum_probability, stationary_peak_probability):
            if not 0 <= probability <= 1:
                raise ValueError('Stationary probabilities must lie in [0, 1]')
        self.stationary_spectrum_probability = stationary_spectrum_probability
        self.stationary_peak_probability = stationary_peak_probability
        self._validate_limits()

    def _validate_limits(self):
        limits = self.frequency_limits_hz
        if limits.shape != (2, 2) or not np.isfinite(limits).all():
            raise ValueError("frequency_limits_hz must contain finite [min, max] for f1 and f2")
        for bounds, distribution in zip(limits, self.shift_distributions):
            if isinstance(distribution, Constant):
                support = [distribution.value, distribution.value]
            elif isinstance(distribution, Choice):
                support = [min(distribution.values), max(distribution.values)]
            else:
                support = [getattr(distribution, 'low', None), getattr(distribution, 'high', None)]
            if any(value is None for value in support) or not np.isfinite(support).all():
                raise ValueError("Shift distributions must have finite support")
            if support[0] > support[1]:
                raise ValueError("Shift distribution bounds must be ordered")
            if bounds[1] - bounds[0] <= max(abs(value) for value in support):
                raise ValueError("Frequency limits are too narrow to retain the shift distributions")

    def with_frequency_limits(self, frequency_limits_hz):
        """Return a restricted sampler without changing the original sampler."""
        restriction = np.asarray(frequency_limits_hz, dtype=float)
        if restriction.shape != (2, 2) or not np.isfinite(restriction).all():
            raise ValueError("frequency_limits_hz must contain finite [min, max] for f1 and f2")
        result = copy(self)
        result.frequency_limits_hz = np.stack((
            np.maximum(self.frequency_limits_hz[:, 0], restriction[:, 0]),
            np.minimum(self.frequency_limits_hz[:, 1], restriction[:, 1])), axis=1)
        result._validate_limits()
        return result

    def _sample_parameters(self, n_peaks, generator=None):
        def draw(distribution):
            return distribution.sample(n_peaks, generator=generator,
                                       device=self.device, dtype=self.dtype).view(-1, 1, 1)

        stationary = None
        if self.stationary_spectrum_probability or self.stationary_peak_probability:
            whole_spectrum = torch.rand((), generator=generator).item() < self.stationary_spectrum_probability
            stationary = (torch.ones(n_peaks, dtype=torch.bool) if whole_spectrum else
                          torch.rand(n_peaks, generator=generator) < self.stationary_peak_probability)
            stationary = stationary.to(self.device).view(-1, 1, 1)
        steady, shifts = [], []
        for bounds, distribution in zip(self.frequency_limits_hz, self.shift_distributions):
            delta = draw(distribution)
            if stationary is not None:
                delta = delta.masked_fill(stationary, 0)
            lower = bounds[0] + delta.clamp_min(0)
            upper = bounds[1] + delta.clamp_max(0)
            steady.append(lower + draw(Uniform(0, 1)) * (upper - lower))
            shifts.append(delta)
        tau = draw(self.tau_distribution)
        if not torch.isfinite(tau).all() or torch.any(tau <= 0):
            raise ValueError("tau_f must be finite and positive")
        amplitude_params = (None if self.amplitude_distributions is None else
                            {name: draw(dist) for name, dist in self.amplitude_distributions.items()})
        return {"f1_steady": steady[0], "f2_steady": steady[1],
                "a0": draw(self.a0_dist),
                "curve_params": {"xi1": -shifts[0], "xi": -shifts[1], "tau_f": tau},
                "amplitude_params": amplitude_params}


class SharedEndpointExponentialPeakSampler(BoundedExponentialPeakSampler):
    """Correlate pairs at a finite time while retaining distinct movements.

    A fraction of peaks forms adjacent pairs sharing a frequency at
    shared_time_s (zero gives a shared start). Shift/tau draws use the bounded
    parent distributions, conditioned on min_start_separation_px. Shared
    coordinates are sampled from the intersection of both feasible envelopes.
    This conditions the movement distribution; it is a controlled stress test.
    """
    def __init__(self, grid, *, shared_time_s, paired_fraction=0.5,
                 min_start_separation_px=8.0, max_attempts=256, **kwargs):
        super().__init__(grid, **kwargs)
        if not np.isfinite(shared_time_s) or shared_time_s < 0:
            raise ValueError('shared_time_s must be finite and nonnegative')
        if not 0 <= paired_fraction <= 1 or not np.isfinite(min_start_separation_px) or min_start_separation_px < 0:
            raise ValueError('Require paired_fraction in [0,1] and nonnegative finite separation')
        if max_attempts < 1:
            raise ValueError('max_attempts must be positive')
        self.shared_time_s = float(shared_time_s)
        self.paired_fraction = float(paired_fraction)
        self.min_start_separation_px = float(min_start_separation_px)
        self.max_attempts = int(max_attempts)

    def __call__(self, n_peaks, generator=None):
        result = super().__call__(n_peaks, generator=generator)
        ids = np.full(n_peaks, -1, dtype=int)
        pairs = int(n_peaks * self.paired_fraction / 2)
        ids[:2*pairs] = np.repeat(np.arange(pairs), 2)
        result['peak_table']['shared_endpoint_pair_id'] = ids
        return result

    def _sample_parameters(self, n_peaks, generator=None):
        result = super()._sample_parameters(n_peaks, generator=generator)
        pixels_per_hz = result['a0'].new_tensor(
            [self.spectrum_shape[0]/self.grid.sw1, self.spectrum_shape[1]/self.grid.sw2])
        limits = result['a0'].new_tensor(self.frequency_limits_hz)
        for pair in range(int(n_peaks * self.paired_fraction / 2)):
            for _ in range(self.max_attempts):
                draw = super()._sample_parameters(2, generator=generator)
                curve = draw['curve_params']
                xi = torch.stack((curve['xi1'].flatten(), curve['xi'].flatten()), -1)
                decay = torch.exp(-self.shared_time_s/curve['tau_f'].flatten())[:, None]
                start_offsets = xi * (1-decay)
                steady_offsets = -xi * decay
                # When sharing the start, require different final/steady positions.
                motion = start_offsets if self.shared_time_s else steady_offsets
                separation = torch.linalg.vector_norm((motion[0]-motion[1])*pixels_per_hz)
                lower = (limits[:, 0] - torch.minimum(start_offsets, steady_offsets)).amax(0)
                upper = (limits[:, 1] - torch.maximum(start_offsets, steady_offsets)).amin(0)
                if separation >= self.min_start_separation_px and torch.all(upper > lower):
                    break
            else:
                raise ValueError('Cannot draw distinct shared-endpoint movements inside the envelope; '
                                 'reduce separation or broaden shift ranges')
            common = lower + torch.rand(2, generator=generator, device=self.device,
                                         dtype=self.dtype)*(upper-lower)
            steady = common + steady_offsets
            indices = slice(2*pair, 2*pair+2)
            result['f1_steady'][indices] = steady[:, 0, None, None]
            result['f2_steady'][indices] = steady[:, 1, None, None]
            for name in ('xi1', 'xi', 'tau_f'):
                result['curve_params'][name][indices] = curve[name]
        return result


class LegacyExponentialPeakSampler(PeakParametersSampler):
    """Map legacy crowded-config ranges to exponential trajectory parameters.

    The shift ranges are total movement during the visible acquisition, in
    processed-spectrum pixels. ``rate`` and ``decay`` use physical ranges from
    the legacy metadata; ``width_px`` is the direct linewidth in pixels.
    This mapping assumes no dummy scans, as in the crowded comparison config.
    Per-peak damping fields remain available to legacy standalone callers;
    NMRDataGenerator uses the shared rates from its spectrum sampler instead.
    """

    def __init__(
        self,
        grid: AcquisitionGrid,
        shifts_generator: Any,
        direct_shift_px: Any = (-5.0, 5.0),
        indirect_shift_px: Any = (-8.0, 8.0),
        rate: Any = (2.0, 10.0),
        decay: Any = (0.0, 0.7),
        width_px: Any = (0.7, 2.0),
        r1_dist: Any = 8.0,
        a0_dist: Any = (0.5, 2.0),
        spectrum_shape: Optional[tuple[int, int]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__(
            grid, shifts_generator=shifts_generator,
            a0_dist=a0_dist, spectrum_shape=spectrum_shape,
            device=device,
        )
        self.direct_shift_dist = parse_distribution(direct_shift_px)
        self.indirect_shift_dist = parse_distribution(indirect_shift_px)
        self.rate_dist = parse_distribution(rate)
        self.decay_dist = parse_distribution(decay)
        self.width_dist = parse_distribution(width_px)
        self.r1_dist = parse_distribution(r1_dist)

    def __call__(
        self,
        n_peaks: int,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, Any]:
        result = super().__call__(n_peaks, generator=generator)

        def draw(dist: Distribution) -> torch.Tensor:
            return dist.sample(n_peaks, generator=generator, device=self.device,
                               dtype=self.dtype).view(n_peaks, 1, 1)

        shift2_px = draw(self.direct_shift_dist)
        shift1_px = draw(self.indirect_shift_dist)
        rate = draw(self.rate_dist)
        decay = draw(self.decay_dist)
        width_px = draw(self.width_dist)
        result["r1"] = draw(self.r1_dist)
        result["peak_table"]["r1"] = result["r1"].flatten().cpu().numpy()
        if torch.any(rate <= 0) or torch.any((decay < 0) | (decay >= 1)) or torch.any(width_px <= 0):
            raise ValueError("rate and width_px must be positive; decay must be in [0, 1)")

        duration = (2 * self.grid.n1 - 1) * self.grid.t_r
        tau_f = 1.0 / rate
        denominator = torch.expm1(-duration / tau_f)
        xi = shift2_px * self.grid.direct_frequency_step / denominator
        xi1 = shift1_px * self.grid.indirect_frequency_step / denominator
        tau_a = -duration / torch.log((1.0 - decay).clamp_min(1e-3))
        result["r2"] = math.pi * width_px * self.grid.direct_frequency_step
        result["curve_params"] = {"xi": xi, "xi1": xi1, "tau_f": tau_f, "tau_a": tau_a}
        result["peak_table"]["r2"] = result["r2"].flatten().cpu().numpy()
        for name, value in result["curve_params"].items():
            result["peak_table"][name] = value.flatten().cpu().numpy()
        return result


def _validate_peak_count(value: Any) -> int:
    if isinstance(value, bool) or not math.isfinite(value) or value != int(value) or value <= 0:
        raise ValueError(f"n_peaks must be a positive integer, got {value}")
    return int(value)


class SpectrumParametersSampler:
    """Sample count, shared damping, noise and phase errors once per spectrum.

    Rates r1/r2 have units of inverse acquisition time and apply to every peak.
    Set fwhm1 and/or fwhm2 in Hz in place of the corresponding rate to use
    calibrated Gaussian–Lorentzian damping. mix_gaussian is shared across
    the configured FWHM dimensions (0 is Lorentzian, 1 is Gaussian).
    Phase errors are in degrees and are used only during spectrum processing.
    All parameters accept the same distribution specifications as peak draws.
    """

    def __init__(
        self,
        noise_std: Any = 0.0,
        t1_noise_level: Any = 0.0,
        p0: Any = 0.0,
        p1: Any = 0.0,
        p0_indirect: Any = 0.0,
        p1_indirect: Any = 0.0,
        max_indirect: Optional[Any] = None,
        n_peaks: Any = (2, 6),
        r1: Any = None,
        r2: Any = None,
        fwhm1: Any = None,
        fwhm2: Any = None,
        mix_gaussian: Any = 0.0,
    ) -> None:
        if isinstance(n_peaks, (int, float)):
            _validate_peak_count(n_peaks)
        self.noise_std_dist = parse_distribution(noise_std)
        self.t1_noise_level_dist = parse_distribution(t1_noise_level)
        self.p0_dist = parse_distribution(p0)
        self.p1_dist = parse_distribution(p1)
        self.p0_indirect_dist = parse_distribution(p0_indirect)
        self.p1_indirect_dist = parse_distribution(p1_indirect)
        self.max_indirect_dist = parse_distribution(max_indirect) if max_indirect is not None else None
        self.n_peaks_dist = parse_distribution(n_peaks, default_dist="discrete_uniform")
        for dim, rate, fwhm in ((1, r1, fwhm1), (2, r2, fwhm2)):
            if rate is not None and fwhm is not None:
                raise ValueError(f"Specify either r{dim} or fwhm{dim}")
        self.r1_dist = parse_distribution((2.0, 15.0) if r1 is None else r1) if fwhm1 is None else None
        self.r2_dist = parse_distribution((5.0, 25.0) if r2 is None else r2) if fwhm2 is None else None
        self.fwhm1_dist = parse_distribution(fwhm1) if fwhm1 is not None else None
        self.fwhm2_dist = parse_distribution(fwhm2) if fwhm2 is not None else None
        self.mix_gaussian_dist = parse_distribution(mix_gaussian)

    def __call__(self, generator: Optional[torch.Generator] = None, *,
                 n_peaks: Optional[int] = None, r1: Optional[float] = None,
                 r2: Optional[float] = None) -> dict[str, Any]:
        """Draw one experiment; supplied scalar overrides skip their draws."""
        params: dict[str, Any] = {
            "n_peaks": _validate_peak_count(self.n_peaks_dist.sample_scalar(generator)
                                            if n_peaks is None else n_peaks),
        }
        for dim, override, rate_dist, width_dist in (
            (1, r1, self.r1_dist, self.fwhm1_dist), (2, r2, self.r2_dist, self.fwhm2_dist),
        ):
            if width_dist is None:
                params[f"r{dim}"] = float(rate_dist.sample_scalar(generator) if override is None else override)
            else:
                if override is not None:
                    raise ValueError(f"Cannot override r{dim} when fwhm{dim} is configured")
                width = float(width_dist.sample_scalar(generator))
                if not math.isfinite(width) or width <= 0:
                    raise ValueError(f"fwhm{dim} must be finite and positive, got {width}")
                params[f"fwhm{dim}"] = width
        mix_gaussian = float(self.mix_gaussian_dist.sample_scalar(generator))
        if not math.isfinite(mix_gaussian) or not 0 <= mix_gaussian <= 1:
            raise ValueError("mix_gaussian must be finite and between 0 and 1")
        if "fwhm1" in params or "fwhm2" in params:
            params["mix_gaussian"] = mix_gaussian
        elif mix_gaussian != 0:
            raise ValueError("mix_gaussian requires fwhm1 or fwhm2")
        params.update({
            "noise_std": float(self.noise_std_dist.sample_scalar(generator)),
            "t1_noise_level": float(self.t1_noise_level_dist.sample_scalar(generator)),
            "p0": float(self.p0_dist.sample_scalar(generator)),
            "p1": float(self.p1_dist.sample_scalar(generator)),
            "p0_indirect": float(self.p0_indirect_dist.sample_scalar(generator)),
            "p1_indirect": float(self.p1_indirect_dist.sample_scalar(generator)),
        })
        if self.max_indirect_dist is not None:
            params["max_indirect"] = int(self.max_indirect_dist.sample_scalar(generator))
        else:
            params["max_indirect"] = None
        for name in ("r1", "r2", "noise_std", "t1_noise_level"):
            if name in params and (not math.isfinite(params[name]) or params[name] < 0):
                raise ValueError(f"{name} must be finite and non-negative, got {params[name]}")
        return params


# ==============================================================================
# 10. Data Generator & Sample Container
# ==============================================================================

class MixtureSpectrumParametersSampler:
    """Choose one acquisition-parameter component per spectrum with local RNG.

    Components share the SpectrumParametersSampler call contract; choosing one
    jointly preserves relationships between peak density, damping and phase.
    Component index is recorded in spectrum_params for sampling audits.
    """
    def __init__(self, components, probabilities=None):
        self.components = tuple(components)
        if not self.components or any(not callable(c) for c in self.components):
            raise ValueError('Provide callable spectrum sampler components')
        weights = torch.as_tensor(probabilities if probabilities is not None else [1]*len(self.components), dtype=torch.float64)
        if weights.shape != (len(self.components),) or not torch.isfinite(weights).all() or torch.any(weights < 0) or weights.sum() <= 0:
            raise ValueError('Mixture probabilities must be finite, nonnegative and nonempty')
        self.probabilities = weights/weights.sum()

    def __call__(self, generator=None, **overrides):
        index = int(torch.multinomial(self.probabilities, 1, generator=generator).item())
        return dict(self.components[index](generator=generator, **overrides), sampling_component=index)

@dataclass
class NMRSample:
    """Spectrum and process ground truth; positions are exponential steady anchors."""
    spectrum: torch.Tensor
    n_peaks: int
    peak_positions_px: np.ndarray
    peak_positions_hz: np.ndarray
    peak_params: dict[str, Any]
    fid: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    trajectories: Optional[PeakTrajectory] = None
    trajectories_raw: Optional[tuple[PeakTrajectory, PeakTrajectory]] = None
    spectrum_params: Optional[dict[str, Any]] = None
    dummy_scans: int = 0
    visible_scans: int = 0
    acquisition_grid: Optional[AcquisitionGrid] = None
    trajectory_model: Optional[BaseTrajectory] = None
    trajectory_parameters: Optional[dict[str, Any]] = None

    def trajectory_at_times(self, times_s) -> PeakTrajectory:
        """Evaluate the original model at exact times, including between scans."""
        if self.trajectory_model is None or self.trajectory_parameters is None:
            raise ValueError("Exact targets require the sampled trajectory model and parameters")
        reference = self.trajectory_parameters["f1_0"]
        times = torch.as_tensor(times_s, device=reference.device, dtype=reference.dtype)
        if times.ndim != 1 or not torch.isfinite(times).all():
            raise ValueError("times_s must be a finite one-dimensional sequence")
        return self.trajectory_model(times.view(1, -1, 1), **self.trajectory_parameters)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(f"Key '{key}' not in NMRSample")

    def keys(self) -> list[str]:
        return [f.name for f in fields(self) if getattr(self, f.name) is not None]

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.keys()}


class NMRDataGenerator(torch.utils.data.Dataset):
    """Modular 2D NMR synthetic data generator.

    Orchestrates:
    1. Sample spectrum parameters (n_peaks, shared damping, noise, phase errors)
    2. Sample all peak parameters in peak_sampler (independent by default)
    3. Generate a full trajectory using the chosen position and amplitude models
    4. Measure visible scans with shared damping and sampled FID noise
    5. Process the FID with sampled phase errors
    6. Optionally add image noise, normalize, and return NMRSample.

    Fully configurable via Hydra YAML. Compatible with PyTorch Dataset and DataLoader.
    Native image noise stages accept a single spectrum and a Torch generator.
    The image noise classes from ``nmrheating.noise`` are also accepted; they
    retain their NumPy global random state behavior.

    amplitude_model can be set here or on trajectory_model. Supply
    amplitude_params alongside curve_params (or on peak_sampler) to sample
    independent gain parameters. If omitted, gain parameters are read from
    curve_params for compatibility with existing configurations.

    Configure experiment distributions in spectrum_sampler and all peak
    distributions in peak_sampler. Legacy top-level n_peaks/r1_dist/r2_dist
    override the spectrum sampler, and r1/r2 are always shared by all peaks.
    Indexed native sampling, FID noise and phase errors use the item RNG.
    """

    def __init__(
        self,
        simulator: ModularNMRSimulator,
        trajectory_model: BaseTrajectory,
        n_peaks: Optional[Any] = None,
        peak_sampler: Optional[PeakParametersSampler] = None,
        spectrum_sampler: Optional[SpectrumParametersSampler] = None,
        noise_generator: Optional[Union[Callable, Sequence[Callable]]] = None,
        data_normalization_value: Optional[float] = None,
        output: Union[str, Sequence[str]] = ("spectrum", "fid", "trajectories"),
        dataset_length: int = 10_000,
        seed: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        add_channel_dim: bool = False,
        sample_to_output_function: Optional[Callable[[NMRSample], Any]] = None, # if None, returns a sequence of outputs for DataLoader
        amplitude_model: Optional[BaseAmplitude] = None,
        r1_dist: Optional[Any] = None,
        r2_dist: Optional[Any] = None,
        **peak_sampler_kwargs: Any,
    ) -> None:
        self.simulator = simulator
        self.trajectory_model = trajectory_model
        self.amplitude_model = amplitude_model
        # Top-level count/rate options remain accepted for existing YAMLs,
        # but their draws are now spectrum-wide and happen before peak draws.
        self.n_peaks_dist = (parse_distribution(n_peaks, default_dist="discrete_uniform")
                             if spectrum_sampler is not None and n_peaks is not None else None)
        self.r1_dist = (parse_distribution(r1_dist)
                        if spectrum_sampler is not None and r1_dist is not None else None)
        self.r2_dist = (parse_distribution(r2_dist)
                        if spectrum_sampler is not None and r2_dist is not None else None)
        self.output = output
        self.dataset_length = dataset_length
        self.seed = seed
        self.device = torch.device(device if device is not None else simulator.grid.device)
        self.add_channel_dim = add_channel_dim
        if noise_generator is None:
            self.noise_generators = ()
        elif callable(noise_generator):
            self.noise_generators = (noise_generator,)
        else:
            self.noise_generators = tuple(noise_generator)
        if any(not callable(noise) for noise in self.noise_generators):
            raise TypeError("Every noise generator must be callable")
        if data_normalization_value is not None and data_normalization_value <= 0:
            raise ValueError("data_normalization_value must be positive")
        self.data_normalization_value = data_normalization_value
        if (self.noise_generators or data_normalization_value is not None) and (
            "spectrum" not in ([output] if isinstance(output, str) else output)
        ):
            raise ValueError("Spectrum noise and normalization require 'spectrum' output")

        if peak_sampler is not None:
            self.peak_sampler = peak_sampler
            if not getattr(self.peak_sampler, "_user_set_spectrum_shape", False):
                self.peak_sampler.spectrum_shape = self.simulator.spectrum_shape
        else:
            peak_sampler_kwargs.setdefault("spectrum_shape", self.simulator.spectrum_shape)
            self.peak_sampler = PeakParametersSampler(
                grid=simulator.grid,
                device=self.device,
                **peak_sampler_kwargs,
            )

        self.spectrum_sampler = spectrum_sampler if spectrum_sampler is not None else SpectrumParametersSampler(
            n_peaks=(2, 6) if n_peaks is None else n_peaks,
            r1=(2.0, 15.0) if r1_dist is None else r1_dist,
            r2=(5.0, 25.0) if r2_dist is None else r2_dist,
            noise_std=simulator.fid_simulator.noise_std,
            t1_noise_level=simulator.fid_simulator.t1_noise_level,
            p0=(Normal(simulator.processor.p0, simulator.processor.p0_sigma)
                if simulator.processor.p0_sigma > 0 else simulator.processor.p0),
            p1=simulator.processor.p1,
            p0_indirect=simulator.processor.p0_indirect,
            p1_indirect=simulator.processor.p1_indirect,
        )
        if sample_to_output_function is None:
            self.sample_to_output_function = lambda sample: sample
        else:
            self.sample_to_output_function = sample_to_output_function
        self._generator = torch.Generator(device="cpu")
        if seed is not None:
            self._generator.manual_seed(seed)

    def generate_sample(
        self,
        n_peaks: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> NMRSample:
        """Generate a single simulated 2D NMR sample."""
        gen = generator or self._generator
        spectrum_overrides = {}
        if n_peaks is not None:
            spectrum_overrides["n_peaks"] = _validate_peak_count(n_peaks)
        elif self.n_peaks_dist is not None:
            spectrum_overrides["n_peaks"] = _validate_peak_count(self.n_peaks_dist.sample_scalar(gen))
        for name, dist in (("r1", self.r1_dist), ("r2", self.r2_dist)):
            if dist is not None:
                spectrum_overrides[name] = float(dist.sample_scalar(gen))
        spectrum_params = self.spectrum_sampler(generator=gen, **spectrum_overrides)
        n_peaks = _validate_peak_count(spectrum_params["n_peaks"])
        sampled_peaks = self.peak_sampler(n_peaks, generator=gen)

        # The process is generated independently of the NMR FID. It begins at
        # time zero and includes the unobserved scans before measurement.
        amplitude_kwargs = {}
        if self.amplitude_model is not None:
            amplitude_kwargs["amplitude_model"] = self.amplitude_model
        if sampled_peaks.get("amplitude_params") is not None:
            amplitude_kwargs["amplitude_params"] = sampled_peaks["amplitude_params"]
        trajectory = self.trajectory_model(
            self.simulator.required_process_time,
            sampled_peaks["curve_params"],
            f1_0=sampled_peaks["f1_steady"],
            f2_0=sampled_peaks["f2_steady"],
            a0=sampled_peaks["a0"],
            **amplitude_kwargs,
        )

        damping = {key: spectrum_params[key]
                   for key in ("r1", "r2", "fwhm1", "fwhm2", "mix_gaussian")
                   if key in spectrum_params}
        sim_out = self.simulator(
            trajectory,
            **damping,
            max_indirect=spectrum_params.get("max_indirect"),
            noise_std=spectrum_params.get("noise_std", 0.0),
            t1_noise_level=spectrum_params.get("t1_noise_level", 0.0),
            p0=spectrum_params.get("p0", 0.0),
            p1=spectrum_params.get("p1", 0.0),
            p0_indirect=spectrum_params.get("p0_indirect", 0.0),
            p1_indirect=spectrum_params.get("p1_indirect", 0.0),
            # Phase randomness was already sampled with the experiment.
            p0_sigma=0.0,
            output=self.output,
            generator=gen,
        )

        is_dict = isinstance(sim_out, dict)
        spectrum = sim_out["spectrum"] if is_dict and "spectrum" in sim_out else (sim_out if self.output == "spectrum" else None)
        fid = sim_out["fid"] if is_dict and "fid" in sim_out else (sim_out if self.output == "fid" else None)
        trajectories = trajectory
        trajectories_raw = sim_out["trajectories_raw"] if is_dict and "trajectories_raw" in sim_out else (sim_out if self.output == "trajectories_raw" else None)

        if spectrum is not None:
            for noise in self.noise_generators:
                if isinstance(noise, (legacy_noise.GaussianNoiseGenerator,
                                      legacy_noise.BaselineNoiseGenerator,
                                      legacy_noise.CombinedNoiseGenerator,
                                      legacy_noise.AdditivePeaksNoiseGenerator)):
                    # Existing noise.py generators expect a NumPy batch (B, H, W).
                    batch = spectrum.detach().cpu().numpy()[None].copy()
                    spectrum = torch.as_tensor(noise(batch)[0], device=spectrum.device,
                                               dtype=spectrum.dtype)
                else:
                    spectrum = noise(spectrum, generator=gen)
            if self.data_normalization_value is not None:
                max_abs = spectrum.abs().amax()
                if max_abs > 0:
                    spectrum = spectrum * (self.data_normalization_value / max_abs)
            if self.add_channel_dim and spectrum.ndim == 2:
                spectrum = spectrum.unsqueeze(0)

        # Compute peak pixel positions aligned with the actual processed spectrum shape
        spec_shape = spectrum.shape[-2:] if spectrum is not None else self.simulator.spectrum_shape
        pos_px = self.simulator.grid.frequencies_to_pixels(sampled_peaks["positions_hz"], spectrum_shape=spec_shape)

        peak_params = dict(sampled_peaks["peak_table"])
        # Repeat the shared damping settings in the per-peak target table.
        for dim in (1, 2):
            if f"fwhm{dim}" in damping:
                peak_params.pop(f"r{dim}", None)
        for name, value in damping.items():
            peak_params[name] = np.full(n_peaks, value, dtype=np.float32)
        peak_params["px_row"] = np.atleast_1d(pos_px[:, 0])
        peak_params["px_col"] = np.atleast_1d(pos_px[:, 1])
        peak_params["f1_start"] = trajectory.f1[:, 0, 0].detach().cpu().numpy()
        peak_params["f2_start"] = trajectory.f2[:, 0, 0].detach().cpu().numpy()

        return NMRSample(
            spectrum=spectrum,
            n_peaks=n_peaks,
            peak_positions_px=pos_px,
            peak_positions_hz=sampled_peaks["positions_hz"],
            peak_params=peak_params,
            fid=fid,
            trajectories=trajectories,
            trajectories_raw=trajectories_raw,
            spectrum_params=spectrum_params,
            dummy_scans=self.simulator.dummy_scans,
            visible_scans=2 * self.simulator.grid.n1,
            acquisition_grid=self.simulator.grid,
            trajectory_model=self.trajectory_model,
            trajectory_parameters=dict(params=sampled_peaks["curve_params"],
                                       f1_0=sampled_peaks["f1_steady"],
                                       f2_0=sampled_peaks["f2_steady"], a0=sampled_peaks["a0"],
                                       **amplitude_kwargs),
        )

    def __call__(self, n_peaks: Optional[int] = None) -> NMRSample:
        return self.generate_sample(n_peaks=n_peaks)
    
    def __getitem__(self, idx: int) -> NMRSample:
        gen = None
        if self.seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.seed + idx)
        sample = self.generate_sample(generator=gen)
        return self.sample_to_output_function(sample)

    def __len__(self) -> int:
        return self.dataset_length


def peak_positions_at_times(sample: NMRSample, times_s) -> torch.Tensor:
    """Exact continuous-time coordinates in full-spectrum (row, column) pixels."""
    trajectory = sample.trajectory_at_times(times_s)
    frequencies = torch.stack((trajectory.f1[..., 0], trajectory.f2[..., 0]), dim=-1)
    if sample.acquisition_grid is None or sample.spectrum is None:
        raise ValueError("Pixel targets require an acquisition grid and a spectrum")
    pixels = sample.acquisition_grid.frequencies_to_pixels(
        frequencies, spectrum_shape=sample.spectrum.shape[-2:])
    return torch.as_tensor(pixels, device=trajectory.f1.device, dtype=trajectory.f1.dtype)


@dataclass
class CroppedNMRSample:
    """A crop, exact targets (N, K, 2), and independently selected anchors."""
    spectrum: torch.Tensor
    positions_px: torch.Tensor
    anchor_positions_px: torch.Tensor
    target_times_s: torch.Tensor
    crop_origin_px: tuple[int, int]
    full_sample: NMRSample

    def as_training_tuple(self, *, localization_only=False):
        """Image, pixel positions, normalized positions, and auxiliary features.

        By default positions are anchors and features are 2*K time coordinates.
        With localization_only=True positions are flattened K-point coordinates
        and features have shape (N, 0). Times preserve their configured order,
        with row before column; independent anchors are used only by default.
        """
        scale = self.positions_px.new_tensor(self.spectrum.shape[-2:])
        image = self.spectrum.unsqueeze(0) if self.spectrum.ndim == 2 else self.spectrum
        if localization_only:
            return (image, self.positions_px.flatten(1),
                    (self.positions_px / scale).flatten(1), self.positions_px.new_empty((len(self.positions_px), 0)))
        return (image, self.anchor_positions_px, self.anchor_positions_px / scale,
                (self.positions_px / scale).flatten(1))


class CroppedNMRDataGenerator(torch.utils.data.Dataset):
    """Wrap a configured NMRDataGenerator with a crop and arbitrary time targets.

    Fractions refer to the interval from the first to last visible States scan.
    Their order is preserved and times are evaluated exactly with the original
    trajectory model. Finite fractions outside [0, 1] allow extrapolation.
    anchor_time_fraction defaults to the end of measurement independently of
    target_time_fractions. By default features contain 2*K time coordinates;
    localization_only=True instead returns them as positions with zero features.

    With constrain_peaks=True, the peak sampler must provide
    with_frequency_limits(limits), returning a sampler that keeps trajectories
    in the requested Hz envelope. Set False when a sampler is already bounded
    for the crop. Every sampled trajectory, target, and anchor is checked;
    peaks are never silently dropped. Acquisition and processing are preserved.
    """

    def __init__(self, full_generator: NMRDataGenerator, *, crop_shape=(256, 256),
                 crop_origin_px=(0, 0), margin_px=0.0,
                 target_time_fractions=(0.0, 0.25, 1.0), anchor_time_fraction=1.0,
                 constrain_peaks=True, localization_only=False):
        shape = np.asarray(full_generator.simulator.spectrum_shape)
        crop = np.asarray(crop_shape)
        origin = np.asarray(crop_origin_px)
        for value, name in ((crop, "crop_shape"), (origin, "crop_origin_px")):
            if value.shape != (2,) or not np.isfinite(value).all() or np.any(value != np.floor(value)):
                raise ValueError(f"{name} must be an integer (row, column) pair")
        if np.any(crop <= 0) or np.any(origin < 0) or np.any(origin + crop > shape):
            raise ValueError("Crop must lie inside the full spectrum")
        if not np.isfinite(margin_px) or margin_px < 0 or np.any(2 * margin_px >= crop - 1):
            raise ValueError("margin_px must leave a nonempty crop interior")
        fractions = np.asarray(target_time_fractions, dtype=float)
        if fractions.ndim != 1 or not len(fractions) or not np.isfinite(fractions).all():
            raise ValueError("target_time_fractions must be a nonempty finite sequence")
        if not np.isfinite(anchor_time_fraction):
            raise ValueError("anchor_time_fraction must be finite")
        self.crop_shape = tuple(int(x) for x in crop)
        self.crop_origin_px = tuple(int(x) for x in origin)
        self.margin_px = float(margin_px)
        self.target_time_fractions = tuple(float(x) for x in fractions)
        self.anchor_time_fraction = float(anchor_time_fraction)
        self.n_features = 2 * len(fractions)
        self.localization_only = bool(localization_only)
        if self.localization_only:
            self.n_features = 0
        self.full_generator = copy(full_generator)
        self.full_generator._generator = torch.Generator(device='cpu')
        self.full_generator._generator.set_state(full_generator._generator.get_state())
        if constrain_peaks:
            sampler = full_generator.peak_sampler
            if not callable(getattr(sampler, 'with_frequency_limits', None)):
                raise TypeError("Constrained cropping requires a peak sampler with with_frequency_limits")
            grid = full_generator.simulator.grid
            pixels = np.stack((origin + margin_px, origin + crop - 1 - margin_px))
            frequencies = grid.pixels_to_frequencies(pixels, spectrum_shape=tuple(shape))
            limits = np.stack((frequencies.min(0), frequencies.max(0)), axis=1)
            self.full_generator.peak_sampler = sampler.with_frequency_limits(limits)

    def _crop_sample(self, full_sample):
        visible = full_sample.trajectories.time[0, full_sample.dummy_scans:, 0]
        start, last = visible[0], visible[-1]
        fractions = visible.new_tensor(self.target_time_fractions)
        times = start + fractions * (last - start)
        anchor_time = start + self.anchor_time_fraction * (last - start)
        offset = visible.new_tensor(self.crop_origin_px)
        positions = peak_positions_at_times(full_sample, times) - offset
        anchors = peak_positions_at_times(full_sample, anchor_time.view(1))[:, 0] - offset
        frequencies = torch.stack((full_sample.trajectories.f1[..., 0],
                                   full_sample.trajectories.f2[..., 0]), dim=-1)
        recorded = full_sample.acquisition_grid.frequencies_to_pixels(
            frequencies[:, full_sample.dummy_scans:], spectrum_shape=full_sample.spectrum.shape[-2:])
        recorded = positions.new_tensor(recorded) - offset
        upper = positions.new_tensor(self.crop_shape) - 1 - self.margin_px
        for values in (recorded, positions, anchors):
            if not torch.isfinite(values).all() or torch.any(values < self.margin_px - 1e-4) or torch.any(values > upper + 1e-4):
                raise ValueError("Peak trajectories or requested targets lie outside the crop interior")
        row, col = self.crop_origin_px
        height, width = self.crop_shape
        spectrum = full_sample.spectrum[..., row:row + height, col:col + width].clone()
        return CroppedNMRSample(spectrum, positions, anchors, times,
                                self.crop_origin_px, full_sample)

    def generate_sample(self, n_peaks=None, generator=None):
        return self._crop_sample(self.full_generator.generate_sample(n_peaks, generator=generator))

    def sample_at_index(self, index):
        # Bypass any full-generator output adapter: cropping needs NMRSample.
        generator = None
        if self.full_generator.seed is not None:
            generator = torch.Generator(device='cpu').manual_seed(self.full_generator.seed + index)
        return self.generate_sample(generator=generator)

    def __getitem__(self, index):
        return self.sample_at_index(index).as_training_tuple(localization_only=self.localization_only)

    def __len__(self):
        return len(self.full_generator)


def set_dataset_normalization_mode(dataset, training: bool):
    """Set live processor modes through loaders/crops/subsets/concatenations.

    Cached tensors and legacy datasets have no live processor to switch. Call
    before DataLoader iteration: existing worker copies are not updated.
    """
    if not isinstance(training, bool):
        raise ValueError('training mode must be boolean')
    if hasattr(dataset, 'dataset'):
        set_dataset_normalization_mode(dataset.dataset, training)
    elif hasattr(dataset, 'datasets'):
        for child in dataset.datasets:
            set_dataset_normalization_mode(child, training)
    elif hasattr(dataset, 'full_generator'):
        set_dataset_normalization_mode(dataset.full_generator, training)
    elif hasattr(dataset, 'simulator'):
        processor = getattr(dataset.simulator, 'processor', None)
        if isinstance(processor, SpectrumProcessor):
            processor.train(training)
    return dataset


class SampleToBatchPositionsAsFeatures:
    def __init__(self, include_start=True, offsets=[0, 8, 16], include_end=True):
        self.offsets = offsets
        self.include_start = include_start
        self.include_end = include_end
        self.n_features = (len(offsets) + int(include_start) + int(include_end)) * 2

    def __call__(self, sample):
        batch_inputs = sample.spectrum.unsqueeze(0)  # Add batch and channel dimensions
        peaks_positions_batch = torch.from_numpy(sample.peak_positions_px)
        peaks_positions_batch_normalized = peaks_positions_batch / torch.tensor(sample.spectrum.shape[-2:], dtype=torch.float32)

        selected_indices = np.array(([0] if self.include_start else []) + [sample.dummy_scans + offset for offset in self.offsets] + ([-1] if self.include_end else []))
        relative_positions_f1_for_target = (sample.trajectories.f1[:, selected_indices] - _to_tensor(sample.peak_params["f1_steady"], ref=sample.trajectories.f1).reshape(-1, 1, 1))
        relative_positions_f2_for_target = (sample.trajectories.f2[:, selected_indices] - _to_tensor(sample.peak_params["f2_steady"], ref=sample.trajectories.f2).reshape(-1, 1, 1))
        relative_positions_for_target = torch.cat((relative_positions_f1_for_target, relative_positions_f2_for_target), dim=1).squeeze(-1)
        peaks_params_batch = relative_positions_for_target
        return batch_inputs, peaks_positions_batch, peaks_positions_batch_normalized, peaks_params_batch

class SampleToBatchKPositionsRelativeAsFeatures:
    def __init__(self):
        pass
    def __call__(self, sample):
        batch_inputs = sample.spectrum.unsqueeze(0)  # Add batch and channel dimensions
        peaks_positions_batch = _to_tensor(np.concatenate([
            sample.acquisition_grid.frequencies_to_pixels(
                torch.stack((sample.trajectories.f1[:, 0,0], sample.trajectories.f2[:, 0,0]), dim=-1).cpu(),
                spectrum_shape=sample.spectrum.shape[-2:]
                ),
            sample.peak_positions_px,
        ], axis=1), ref=sample.trajectories.f1)
        
        peaks_positions_batch_normalized = peaks_positions_batch / _to_tensor(list(sample.spectrum.shape[-2:]) * 2, ref=peaks_positions_batch)

        peaks_params_batch = peaks_positions_batch[:, 0:2] - peaks_positions_batch[:, 2:4]

        return batch_inputs, peaks_positions_batch, peaks_positions_batch_normalized, peaks_params_batch

class StackOrListCollate:
    def __init__(self, stack_indices=(0,), list_indices=(1, 2, 3)):
        self.stack_indices = stack_indices
        self.list_indices = list_indices

    def __call__(self, batch):
        stacked = [torch.stack([item[i] for item in batch], dim=0) for i in self.stack_indices]
        listed = [[item[i] for item in batch] for i in self.list_indices]
        return (*stacked, *listed)

    # @staticmethod
    # def collate_fn(batch: Sequence[(torch.Tensor, Any)]) -> dict[str, Any]:
    #     """Collate a batch of (spectrum, NMRSample) objects into a batch dict for DataLoader."""
    #     spectra = torch.stack([s[0] for s in batch], dim=0)
    #     return spectra, [s[1] for s in batch]

    # def generate_batch(self, batch_size: int) -> dict[str, Any]:
    #     """Generate a batch of samples."""
    #     samples = [self.generate_sample() for _ in range(batch_size)]
    #     return collate_nmr_samples(samples)


# def collate_nmr_samples(batch: Sequence[NMRSample]) -> dict[str, Any]:
#     """Collate a sequence of NMRSample objects into a batch dict for DataLoader."""
#     valid_spectra = [s.spectrum for s in batch if s.spectrum is not None]
#     spectra = torch.stack(valid_spectra, dim=0) if valid_spectra else None
#     return {
#         "spectra": spectra,
#         "samples": list(batch),
#     }
