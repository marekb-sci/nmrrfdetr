"""Matched early/late pairs and bright single peaks on fresh validation backgrounds."""

import numpy as np
import torch

from milestone02.data import Spectra
from milestone02.evaluation import pairwise_cost
from milestone02.realistic_density import CROP_SIZE, infer
from milestone04.metrics import SCORE, TOLERANCES
from milestone04.overlap_metrics import match, split_fraction
from milestone04.overlap_scenes import pair_scene


def pair_samples(count):
    """Reuse the noise and neighbors across conditions. Keep sine motion for testing."""
    spectra = Spectra(crop_size=CROP_SIZE)
    for i in range(count):
        # Even indices select quadratic motion. The original panel used 0..255.
        index = 1024 + 2 * i
        yield {
            case: spectra.render(pair_scene(spectra, index, case))
            for case in ("early", "late", "summed")
        }


def pair_hits(paths, scores, truth, *, single=False):
    """Match globally. Duplicate a single target only to test for two start matches."""
    keep = np.flatnonzero(scores >= SCORE)
    tolerance = TOLERANCES["strict"]
    starts = truth[:, :1]
    if single:
        starts = np.concatenate((starts[:1], starts))
    ids, _ = match(*pairwise_cost(paths[:, :1], starts, tolerance), keep)
    two_starts = bool((ids >= 0).all())
    if single:
        return {"two_starts": two_starts}
    full, _ = match(*pairwise_cost(paths, truth, tolerance), keep)
    return {
        "two_starts": two_starts,
        "both_strict": bool((full >= 0).all()),
        "gap_ratio": float(split_fraction(paths[ids], truth)[-1])
        if two_starts
        else None,
    }


def summarize(rows):
    def rate(case, key):
        return float(np.mean([row[case][key] for row in rows]))

    gaps = [row["late"]["gap_ratio"] for row in rows if row["late"]["two_starts"]]
    return {
        "pair_early_both_strict": rate("early", "both_strict"),
        "pair_late_both_strict": rate("late", "both_strict"),
        "pair_late_two_starts": rate("late", "two_starts"),
        "pair_late_final_gap_ratio": float(np.median(gaps)) if gaps else None,
        "single_two_starts": rate("summed", "two_starts"),
    }


@torch.inference_mode()
def validate_pairs(model, device, samples):
    model.eval()
    rows = []
    for sample in samples:
        row = {}
        for case, (image, truth) in sample.items():
            paths, scores, _ = infer(model, "A", image, device)
            row[case] = pair_hits(paths, scores, truth, single=case == "summed")
        rows.append(row)
    return summarize(rows)
