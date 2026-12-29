"""Small synthetic examples for the shared-start and ordinary peak diagnostics."""

import unittest
from importlib import import_module

import numpy as np

from milestone04.count_directions import timing_difference
from milestone04.count_results import (
    choose_cutoff,
    cost_changes,
    explain_misses,
    joint_outcomes,
    matched_controls,
    site_totals,
)
from milestone04.ordinary_counts import duplicate_counts, sites
from milestone04.overlap_report import paired_events
from milestone04.peak_counts import CUTOFFS, relative_motion, scene_rows


def path(x, end=None):
    a = np.zeros((6, 2))
    a[:, 0] = np.linspace(x, x if end is None else end, 6)
    return a


def outcomes(truth, predicted, scores, case="late"):
    rows = scene_rows(
        np.array(predicted), np.array(scores), np.array(truth), case, (0.0, 0.5)
    )
    return {(r["view"], r["cutoff"]): r for r in rows}


class SharedStartCounts(unittest.TestCase):
    def test_viewer_uses_only_unassigned_extras_on_one_true_peak(self):
        inspector = import_module("demonstrations.04_overlap_viewer")
        candidates = np.stack([path(x) for x in (10, 11, 10.1, 10.2)])
        picks = inspector.count_selections(
            candidates, np.array([0.95, 0.9, 0.3, 0.4]), candidates[:2], 1
        )
        self.assertEqual(picks["start_fixed"], [0])
        self.assertEqual(picks["extra_start_fixed"], [])
        self.assertEqual(picks["extra_strict_recall"], [3])
        self.assertEqual(picks["extra_loose_all"], [3, 2])

    def test_loose_full_paths_and_two_starts_are_different(self):
        truth = [path(10, 4), path(10, 16)]
        rows = outcomes(truth, [path(10, 6), path(10, 13)], [0.5, 0.9])
        self.assertEqual(rows["start_strict", 0.5]["hits"], 2)
        self.assertEqual(rows["path_strict", 0.5]["hits"], 0)
        self.assertEqual(rows["path_strict", 0.5]["displayed"], 2)
        self.assertEqual(rows["path_loose", 0.5]["hits"], 2)
        self.assertEqual(rows["path_loose", 0.5]["disjoint_loose"], 1)

    def test_two_queries_required_even_when_one_path_can_fit_both(self):
        rows = outcomes([path(10, 7), path(10, 13)], [path(10)], [0.9])
        row = rows["path_loose", 0.5]
        self.assertEqual((row["hits"], row["possible"]), (1, 0))
        self.assertEqual(row["disjoint_loose"], 0)
        self.assertEqual(row["disjoint_strict"], 1)

    def test_loose_duplicate_passes_position_but_has_no_relative_motion(self):
        truth = [path(10, 8), path(10, 12)]
        parallel = [path(9.5, 10), path(10.5, 11)]
        rows = outcomes(truth, parallel, [0.8, 0.9])
        loose = rows["path_loose", 0.5]
        self.assertEqual(loose["hits"], 2)
        self.assertAlmostEqual(loose["relative_motion"], 0.0)
        self.assertAlmostEqual(relative_motion(truth, truth), 1.0)
        self.assertAlmostEqual(relative_motion(truth[::-1], truth), -1.0)
        self.assertIsNone(relative_motion(truth, [path(10), path(10)]))
        self.assertEqual(site_totals([loose])["motion_half"], 0)

    def test_timing_control_checks_two_bends_with_one_assignment(self):
        targets = np.stack([path(10, 14), path(10, 14)])
        targets[0, 3, 0], targets[1, 3, 0] = 11, 13
        straight = np.stack([path(10, 14), path(10, 14)])
        straight[:, 3, 0] = 12
        hits = outcomes(targets, targets, [0.9, 0.9], "timing")
        ambiguous = outcomes(targets, straight, [0.9, 0.9], "timing")
        self.assertEqual(hits["path_strict", 0.5]["both_bends"], 1)
        self.assertEqual(ambiguous["path_strict", 0.5]["hits"], 2)
        self.assertEqual(ambiguous["path_strict", 0.5]["both_bends"], 0)

    def test_single_does_not_claim_a_neighbors_prediction(self):
        rows = outcomes(
            [path(12), path(13)], [path(12), path(12.1)], [0.8, 0.9], "summed"
        )
        row = rows["start_strict", 0.5]
        self.assertEqual(row["two_starts_warning"], 1)
        self.assertEqual((row["hits"], row["extras"], row["whole_fp"]), (1, 0, 0))

    def test_more_than_one_extra_and_missed_single(self):
        rows = outcomes([path(5)], [path(5)] * 3, [0.1, 0.2, 0.3], "summed")
        a, b = rows["start_strict", 0.0], rows["start_strict", 0.5]
        self.assertEqual((a["hits"], a["extras"]), (1, 2))
        self.assertEqual((b["hits"], b["misses"], b["extras"]), (0, 1, 0))
        totals = site_totals([a, b])
        self.assertEqual((totals["extras"], totals["extra_sites"]), (2, 1))

    def test_reassign_after_filtering_and_trace_original_rank(self):
        rows = outcomes(
            [path(10, 6), path(10, 14)], [path(10, 6), path(10, 14)], [0.4, 0.8]
        )
        raw, fixed = rows["path_loose", 0.0], rows["path_loose", 0.5]
        self.assertEqual(fixed["matched_ranks"], "2")
        self.assertEqual(raw["matched_ranks"], "1 2")
        self.assertEqual(explain_misses([fixed], [raw])["recovered_all_q"], 1)

    def test_background_competition_and_absent_second_output(self):
        truth = [path(5), path(5), path(6)]
        blocked = outcomes(truth, [path(5), path(6)], [1, 1])["start_strict", 0.5]
        impossible = outcomes(truth, [path(5)], [1])["start_strict", 0.5]
        rows = [blocked, impossible]
        summary = explain_misses(rows, rows)
        self.assertEqual(summary["blocked_by_background"], 1)
        self.assertEqual(summary["no_covering_outputs"], 1)

    def test_paired_events_are_oriented_first_minus_second(self):
        d = paired_events([1, 1, 0, 1], [1, 0, 1, 0])
        self.assertEqual((d["both"], d["first_only"], d["second_only"]), (1, 2, 1))
        self.assertEqual(d["delta_pp"], 25)
        with self.assertRaises(ValueError):
            paired_events([1], [0, 1])

    def test_exact_panel_pattern_excludes_zero_curves(self):
        examples = {"M04I": [1, 2, 0, 2], "M04J": [2, 1, 2, 2], "M04K": [1, 2, 1, 2]}
        rows = {k: [{"displayed": i} for i in v] for k, v in examples.items()}
        totals = joint_outcomes(rows, "displayed")
        self.assertEqual((totals["J_only"], totals["J2_I1_K1"]), (2, 1))
        self.assertEqual((totals["I_and_K_only"], totals["J1_I2_K2"]), (1, 1))
        self.assertEqual(totals["all_three"], 1)

    def test_clean_single_and_both_paths_require_the_same_background(self):
        cases = {
            "early": np.array([True, True, False, True]),
            "late": np.array([False, True, True, False]),
            "summed": np.array([True, True, False, False]),
        }
        row = next(matched_controls({("M04K", "path_loose", "all", 0.5): cases}))
        self.assertEqual((row["early_only"], row["late_only"]), (2, 1))
        self.assertEqual(row["early_and_clean_single"], 2)
        self.assertEqual(row["late_and_clean_single"], 1)
        self.assertEqual(row["early_minus_late_pp"], 25)

    def test_change_in_timing_by_direction_uses_separate_denominators(self):
        x = np.array([True, True, False, False, False])
        a = np.array([True, True, True, True, True])
        b = np.array([False, True, True, True, False])
        result = timing_difference(a, b, x)
        self.assertEqual((result["x_n"], result["y_n"]), (2, 3))
        self.assertAlmostEqual(result["difference_pp"], 50 - 100 / 3)


class OrdinaryCounts(unittest.TestCase):
    def test_mutual_pairs_require_two_inside_and_use_all_neighbors(self):
        positions = np.array([[x, 0] for x in (0, 0.25, 2, 2.4, 2.5, 6, 8, 8.1)])
        region = np.ones(8, bool)
        region[4] = False
        groups = sites(positions, region)
        np.testing.assert_array_equal(groups["025_050"], [[0, 1]])
        np.testing.assert_array_equal(groups["lt025"], [[6, 7]])
        np.testing.assert_array_equal(groups["isolated"], [[5]])
        self.assertEqual(groups["100_150"].shape, (0, 2))

    def test_duplicate_counted_once_and_only_if_eligible(self):
        cost = np.array([[0.7, 0.4], [0.5, 0.2], [1.1, 1.4]])
        valid = np.array([[True, True], [True, False], [False, False]])
        np.testing.assert_array_equal(
            duplicate_counts(cost, valid, np.arange(3)), [1, 1]
        )
        np.testing.assert_array_equal(
            duplicate_counts(cost, valid, np.array([2])), [0, 0]
        )

    def test_asymmetric_cost_and_conservative_tie(self):
        rows = [
            {"cutoff": 0.35, "misses": 1, "extras": 3},
            {"cutoff": 0.50, "misses": 2, "extras": 1},
        ]
        self.assertEqual(choose_cutoff(rows, 0.5), 0.50)
        self.assertEqual(choose_cutoff(rows, 0.25), 0.35)

    def test_test_spectra_cannot_choose_the_cutoff(self):
        groups = {}
        for split, best in (("calibration", 0.35), ("pooled", 0.5)):
            for t in CUTOFFS:
                # The calibrated rule deliberately does worse on held-out data here.
                groups["M04I", split, "spectrum", "start_strict", t] = [
                    (i, {"misses": int(t != best), "extras": 0}) for i in range(2)
                ]
        effect = next(cost_changes(groups))
        self.assertEqual(effect["cutoff"], 0.35)
        self.assertEqual(effect["calibration_agreement"], 1.0)
        self.assertEqual((effect["higher_cost"], effect["mean_saving"]), (2, -1.0))


if __name__ == "__main__":
    unittest.main()
