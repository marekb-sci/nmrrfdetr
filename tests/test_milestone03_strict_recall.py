"""Strict misses, constant offsets and independent predictions across views."""

import unittest
from importlib import import_module

import numpy as np

demo = import_module("demonstrations.03_strict_recall")


def paths(xs):
    a = np.zeros((len(xs), 6, 2))
    a[:, :, 0] = np.asarray(xs)[:, None]
    return a


class StrictRecallTest(unittest.TestCase):
    def test_partition_includes_partial_matches_and_competing_targets(self):
        truth = paths([0, 1, 10, 20, 30, 40])
        predicted = paths([0, 10, 20, 30])
        predicted[2, -1, 1] = 4
        predicted[3, 3, 0] += 2
        outcomes, other = demo.diagnose(
            predicted, np.array([0.5, 0.4, 0.8, 0.7]), truth
        )
        expected = [
            "matched",
            "lost_assignment",
            "only_below_cutoff",
            "fails_at_last",
            "fails_earlier",
            "no_start",
        ]
        for i, key in enumerate(expected):
            np.testing.assert_array_equal(np.flatnonzero(outcomes[key]), [i])
        self.assertEqual(other["start_scored"].sum(), 3)
        self.assertEqual(other["through_5"].sum(), 2)
        self.assertEqual(other["all_queries"].sum(), 2)
        self.assertEqual(other["any_valid_query"].sum(), 3)

    def test_one_translation_must_satisfy_all_six_points(self):
        truth = paths([0, 10, 20])
        predicted = truth.copy()
        predicted[0, -1, 1] = 4  # One native y pixel is half a reference pixel.
        predicted[1, 0, 0] -= 1.5
        predicted[1, -1, 0] += 2  # Moving left would invalidate the start.
        predicted[2, -1, 0] += 2.1  # More than half a reference pixel outside.
        _, extra = demo.diagnose(predicted, np.ones(3), truth)
        np.testing.assert_array_equal(
            extra["last_failure_shiftable"], [True, False, False]
        )

    def test_merge_requires_agreement_through_the_endpoint(self):
        p, q = paths([1, 10, 20]), paths([2, 10])
        q[1, -1, 0] += 2
        merged, scores = demo.merge_views(
            (p, np.array([0.75, 0.9, 0.6])), (q, np.array([0.25, 0.8]))
        )
        np.testing.assert_allclose(merged[:, -1, 0], [1.25, 10, 20, 12])
        np.testing.assert_allclose(scores, [0.75, 0.9, 0.6, 0.8])

    def test_compare_each_peak_in_its_alone_and_shared_views(self):
        # x=6 becomes alone, x=20 starts alone. x=14 always shares a cell.
        row = {
            "truth": paths([6, 14, 20]),
            "occupancy": np.array([2, 2, 1]),
            "inside": np.ones(3, dtype=bool),
            "plus": paths([6, 14, 20]),
            "plus_scores": np.array([0.8, 0.7, 0.2]),
        }
        counts = demo.cell_switch(
            row, np.array([False, True, True]), np.ones(3, dtype=bool)
        )
        self.assertEqual(counts["targets"], 2)
        self.assertEqual(counts["scored_alone"], 2)
        self.assertEqual(counts["scored_shared"], 0)
        self.assertEqual(counts["all_shared"], 2)
