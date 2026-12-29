"""Check the CPU scoring demo against the training evaluator."""

import unittest
from importlib import import_module
from types import SimpleNamespace

import numpy as np

from milestone02.evaluation import calibrate
from milestone03.metrics import path_metrics

demo = import_module("demonstrations.03_capacity_and_scoring")


def paths(xs):
    result = np.zeros((len(xs), 6, 2))
    result[:, :, 0] = np.asarray(xs)[:, None]
    return result


class ScoringTest(unittest.TestCase):
    def test_resampled_thresholds_match_original_calibration(self):
        # The first prediction can move to the second target when x=0 arrives.
        # Repeated draws include ties, and one scene has no false positives.
        data = {
            "paths": np.stack([paths([0.9, 0, 9]), paths([8, 8, 0]), paths([0, 2, 4])]),
            "truth": np.stack([paths([0, 2, 4])] * 3),
            "scores": np.array([[0.9, 0.8, 0.7], [0.85, 0.85, 0.7], [0.9, 0.6, 0.4]]),
        }
        ids = np.array([[0, 1, 2], [0, 0, 0], [1, 1, 2], [2, 2, 2]])
        expected = []
        for draw in ids:
            records = [
                SimpleNamespace(**{key: values[i] for key, values in data.items()})
                for i in draw
            ]
            expected.append(calibrate(records, tolerance=(1.1, 1.1))[0])
        actual = demo.resampled_cutoffs(data, (1.1, 1.1), ids)
        np.testing.assert_array_equal(actual, expected)

    def test_global_matching_precedes_hotspot_filter(self):
        # At score 0.5 the sole candidate is closer to the outside target.
        # Lowering the threshold recovers the inside peak and adds one duplicate.
        data = {
            "paths": paths([0.6, 0, 1.5])[None],
            "truth": paths([0, 1.5])[None],
            "scores": np.array([[0.9, 0.3, 0.4]]),
            "region": np.array([[False, True]]),
            "box_cell_occupancy": np.array([[2, 2]]),
        }
        record = SimpleNamespace(
            paths=data["paths"][0],
            scores=data["scores"][0],
            truth=data["truth"][0],
            metadata={"region": data["region"][0]},
        )
        tolerance = (1, 1)
        rows = demo.compare_selections(data, tolerance, {"lower": 0.3})
        for key, cutoff in (("score_0.5", 0.5), ("lower", 0.3)):
            expected = path_metrics([record], cutoff, tolerance)
            for field in ("inside_recall", "fp_per_spectrum", "motion_required_recall"):
                self.assertEqual(rows[key][field], expected[field])
        self.assertEqual(rows["score_0.5"]["inside_recall"], 0)
        self.assertEqual(rows["lower"]["inside_recall"], 1)
        self.assertEqual(rows["lower"]["duplicates_per_spectrum"], 1)
