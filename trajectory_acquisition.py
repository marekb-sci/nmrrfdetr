"""Reference acquisition settings shared by the trajectory milestones."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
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
