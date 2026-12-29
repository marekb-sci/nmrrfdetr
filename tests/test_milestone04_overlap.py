"""Known trajectories for the M04 designated-pair experiment. No trained models needed."""

import unittest

import numpy as np
import torch
from torch import nn

from demonstrations.m04_pair_plots import Prediction, displayed_ids, projection
from milestone02.data import Spectra
from milestone04.model import GridProposals
from milestone04.overlap_metrics import (
    bend_fractions,
    center_cells,
    score_scene,
    split_fraction,
    thresholds,
    two_possible,
)
from milestone04.overlap_predict import keep_first_slot
from milestone04.overlap_report import paired, paired_separation
from milestone04.overlap_scenes import CASES, WIDE, pair_scene
from trajectory_acquisition import FRACTIONS


def score(truth, paths, *, case="late", token=(6, 6), scores=(0.8, 0.5)):
    n = len(paths)
    return score_scene(
        paths,
        np.array(scores[:n]),
        center_cells(paths),
        np.array(token[:n]),
        np.arange(n),
        truth,
        {"strict": {"cutoff": 0.7}, "loose": {"cutoff": 0.9}},
        case=case,
        stride=8,
    )


class PairScenesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spectra = Spectra(crop_size=512)

    def test_matched_noise_count_background_phase_and_motion(self):
        for index in (0, 1, 23):
            cases = {
                name: pair_scene(self.spectra, index, name)
                for name in CASES
                if not name.startswith("original") or index % 2 == 0
            }
            late = cases["late"]
            self.assertEqual(len(late.start), 200)
            for scene in cases.values():
                self.assertEqual(scene.noise_seed, late.noise_seed)
                np.testing.assert_array_equal(
                    scene.positions(FRACTIONS)[-198:], late.positions(FRACTIONS)[2:]
                )
                np.testing.assert_array_equal(
                    scene.amplitudes(FRACTIONS)[-198:], late.amplitudes(FRACTIONS)[2:]
                )
            for name in ("early", "late", "random", "timing"):
                scene = cases[name]
                np.testing.assert_array_equal(scene.start[0], scene.start[1])
                self.assertFalse(np.array_equal(*scene.positions(FRACTIONS)[:2]))
            for name, distance in (("wide", 3.0), ("middle", 1.5), ("early", 0.0)):
                scene = cases[name]
                gap = (scene.start[0] - scene.start[1]) / self.spectra.linewidth
                self.assertAlmostEqual(np.linalg.norm(gap), distance)
                np.testing.assert_array_equal(scene.displacement, late.displacement)
            np.testing.assert_array_equal(cases["early"].bend[:2], -late.bend[:2])
            xy = self.spectra.xy(late.positions(FRACTIONS)[:2])
            self.assertTrue((np.ptp(xy, axis=1) > [3, 6]).any(axis=1).all())

    def test_wide_controls_hold_motion_fixed_and_match_the_midpoint(self):
        for case, control in WIDE.items():
            for index in (0, 2) if case == "original" else (0, 1):
                a = pair_scene(self.spectra, index, case)
                b = pair_scene(self.spectra, index, control)
                np.testing.assert_array_equal(a.displacement, b.displacement)
                np.testing.assert_array_equal(a.bend, b.bend)
                np.testing.assert_array_equal(a.amplitude, b.amplitude)
                np.testing.assert_allclose(a.start[:2].mean(0), b.start[:2].mean(0))
                paths = b.positions(np.linspace(0, 1, 257))
                distance = np.linalg.norm(
                    (paths[1] - paths[0]) / self.spectra.linewidth, axis=1
                )
                self.assertAlmostEqual(distance.min(), 3)

    def test_reverse_has_the_same_box_and_opposite_order(self):
        scene = pair_scene(self.spectra, 2, "reverse")
        u = np.linspace(0, 1, 101)
        np.testing.assert_allclose(
            scene.positions(u)[0], scene.positions(1 - u)[1], rtol=0, atol=1e-10
        )
        pair = self.spectra.xy(scene.positions(FRACTIONS)[:2])
        centers = center_cells(pair)
        np.testing.assert_allclose(*centers, atol=1e-4)
        swapped = pair.copy()
        swapped[:, 3:] = pair[::-1, 3:]
        self.assertEqual(score(pair, swapped, case="reverse")["strict_fixed"], 0)

    def test_one_line_preserves_amplitude_and_would_match_both(self):
        for index in (0, 3):
            scene = pair_scene(self.spectra, index, "timing")
            control = pair_scene(self.spectra, index, "one_line")
            self.assertEqual(len(control.start), 199)
            np.testing.assert_allclose(
                scene.amplitudes(FRACTIONS)[:2].sum(0), control.amplitudes(FRACTIONS)[0]
            )
            truth = self.spectra.xy(scene.positions(FRACTIONS)[:2])
            mean = self.spectra.xy(control.positions(FRACTIONS)[:1])
            copies = np.repeat(mean, 2, axis=0)
            row = score(truth, copies, case="timing")
            self.assertEqual(row["strict_fixed"], 2)
            self.assertFalse(row["strict_fixed_timing_possible"])
            self.assertFalse(row["disjoint"])
            np.testing.assert_allclose(row["strict_fixed_bend"], 0, atol=1e-4)
            np.testing.assert_allclose(bend_fractions(truth, truth).diagonal(), 1)
            exact = score(truth, truth[::-1], case="timing")
            self.assertEqual(exact["strict_fixed_ids"], [1, 0])
            np.testing.assert_allclose(exact["strict_fixed_bend"], [1, 1])
            self.assertTrue(exact["strict_fixed_timing_possible"])

    def test_stationary_single_reproduces_the_two_additive_signals(self):
        one = pair_scene(self.spectra, 4, "summed")
        pair = pair_scene(self.spectra, 4, "late")
        pair.displacement[:2] = 0
        pair.bend[:2] = 0
        # The input signals, other 198 targets and noise are identical.
        a, t = self.spectra.render(one)
        b, both = self.spectra.render(pair)
        np.testing.assert_allclose(a, b, atol=1e-6 * abs(a).max(), rtol=0)
        np.testing.assert_array_equal(t, both[1:])
        row = score(t, both[:2], case="summed")
        self.assertEqual(row["start_fixed"], 2)
        self.assertEqual(row["strict_fixed"], 1)
        self.assertEqual(row["strict_fixed_fp"], 1)


class PairScoreTest(unittest.TestCase):
    def setUp(self):
        u = np.array(FRACTIONS)
        offsets = (u**2)[:, None] * np.array([4.0, 0])
        self.truth = np.stack([256 - offsets, 256 + offsets])

    def test_two_paths_distinct_queries_and_shared_token(self):
        row = score(self.truth, self.truth[::-1])
        self.assertEqual(row["strict_fixed"], 2)
        self.assertEqual(row["strict_fixed_ids"], [1, 0])
        self.assertTrue(row["strict_fixed_same_token"])
        self.assertEqual(row["strict_fixed_slots"], [0, 1])
        self.assertEqual(row["strict_calibrated"], 1)
        self.assertEqual(row["loose_calibrated"], 0)
        self.assertTrue(row["disjoint"])
        self.assertTrue(row["both_require_motion"])
        other = score(self.truth, self.truth, token=(63, 64))
        self.assertFalse(other["strict_fixed_same_token"])
        self.assertEqual(other["strict_fixed_token_distance"], 63)
        self.assertEqual(score(self.truth, self.truth[:1])["strict_fixed"], 1)
        self.assertFalse(two_possible(np.ones((1, 2), dtype=bool)))
        self.assertTrue(two_possible(np.eye(2, dtype=bool)))

    def test_first_point_and_prefix_do_not_guarantee_final_recovery(self):
        paths = self.truth.copy()
        paths[:, -1] = paths[::-1, -1]
        row = score(self.truth, paths)
        self.assertEqual(row["start_fixed"], 2)
        self.assertEqual(row["through_5_fixed"], 2)
        self.assertEqual(row["strict_fixed"], 0)
        self.assertFalse(row["strict_all_possible"])
        np.testing.assert_allclose(
            split_fraction(self.truth[::-1], self.truth), np.array(FRACTIONS) ** 2
        )

    def test_assignment_includes_background_and_keeps_query_ids(self):
        third = self.truth[1:] + [0.5, 0]
        truth = np.concatenate((self.truth, third))
        predictions = np.concatenate((self.truth[:1], third, self.truth[1:]))
        row = score(truth, predictions, token=(4, 5, 6), scores=(0.8, 0.7, 0.1))
        self.assertTrue(row["strict_fixed_possible"])
        self.assertEqual(row["strict_fixed"], 1)
        self.assertEqual(row["strict_fixed_ids"], [0, -1])
        self.assertEqual(row["strict_all_ids"], [0, 2])
        self.assertEqual(row["strict_fixed_fp"], 0)
        self.assertEqual(row["strict_all_fp"], 0)

    def test_calibration_rejects_pair_test_cases(self):
        with self.assertRaises(ValueError):
            thresholds({"case": "late"})

    def test_paired_separation_requires_both_start_matches_in_both_views(self):
        u = np.asarray(FRACTIONS)
        early = [
            {
                "index": i,
                "family": "quadratic",
                "start_fixed": 2,
                "start_fixed_split": (2 * u - u**2).tolist(),
            }
            for i in range(2)
        ]
        late = [
            early[0] | {"start_fixed_split": (0.5 * u**2).tolist()},
            {"index": 1, "family": "quadratic", "start_fixed": 1},
        ]
        result = paired_separation(early, late)
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["larger_early_endpoint_gap"], 1)
        np.testing.assert_allclose(result["late"]["truth_median"], u**2)
        np.testing.assert_allclose(result["late"]["quartiles"][1], 0.5 * u**2)
        self.assertEqual(paired_separation(early[1:], late[1:]), {"n": 0})
        with self.assertRaises(ValueError):
            paired_separation(early, late[::-1])

    def test_paired_contrast_checks_background_order_and_handles_ties(self):
        def examples(values):
            return [
                {"index": i, "family": "sine", "strict_fixed": hits}
                for i, hits in enumerate(values)
            ]

        a = examples([2, 0, 2, 2])
        b = examples([1, 2, 2, 1])
        comparison = paired(a, b)
        self.assertEqual(comparison["delta_pp"], 25)
        self.assertEqual(comparison["first_only"], 2)
        self.assertEqual(comparison["second_only"], 1)
        self.assertIsNone(paired(a, a)["paired_95_pp"])
        with self.assertRaises(ValueError):
            paired(a, b[::-1])


class PairPlotsTest(unittest.TestCase):
    def test_curves_include_every_strict_match_and_no_missing_ids(self):
        def ids(full, start):
            return displayed_ids({"strict_fixed_ids": full, "start_fixed_ids": start})

        self.assertEqual(ids([8, 3], [9, 8]), [8, 3])
        self.assertEqual(ids([-1, 8], [8, 9]), [8, 9])
        self.assertEqual(ids([1], [1, 2]), [1, 2])
        self.assertEqual(ids([-1, -1], [7, -1]), [7])
        self.assertEqual(ids([-1, -1], [-1, -1]), [])

    def test_projection_handles_shared_endpoints_and_crossings(self):
        u = np.asarray(FRACTIONS)
        paths = np.full((2, len(u), 2), 256.0)
        paths[:, :, 1] += 8 * np.stack([u**2, 2 * u - u**2])
        values = projection(paths)(paths)
        np.testing.assert_allclose(values[:, (0, 3, 5)], [[0, 1, 4], [0, 3, 4]])
        paths[:, :, 1] = 256 + 8 * np.stack([1 - u, u])
        crossing = projection(paths)(paths)
        np.testing.assert_allclose(crossing[:, (0, 3, 5)], [[2, 0, -2], [-2, 0, 2]])
        paths.fill(256)
        np.testing.assert_array_equal(projection(paths[:1])(paths), 0)

    def test_source_labels_follow_the_plotted_query_order(self):
        pred = Prediction(
            {}, np.empty(0), np.array([63, 63, 64, 127]), np.array([0, 2, 1, 0]), 8
        )
        self.assertEqual(pred.sources([1, 0]), "Same token · slots 2, 0")
        self.assertEqual(pred.token_distance([0, 2]), 63)
        self.assertEqual(pred.token_distance([0, 3]), 1)
        self.assertIsNone(pred.token_distance([]))


class SlotControlTest(unittest.TestCase):
    def test_slot_zero_refills_ranks_from_distinct_tokens(self):
        base = nn.Module()
        base.bbox_reparam, base.group_detr, base.num_registers = True, 1, 0
        base.num_queries = 2
        base.enc_output = nn.ModuleList([nn.Identity()])
        base.enc_output_norm = nn.ModuleList([nn.Identity()])
        base.enc_out_class_embed = nn.ModuleList([nn.Linear(1, 1)])
        base.enc_out_bbox_embed = nn.ModuleList([nn.Linear(1, 4)])
        config = {
            "initial_offsets_px": [[0, 0], [1, 1], [-1, -1], [1, -1]],
            "extra_slot_logit_bias": 0.0,
            "gru_hidden": 0,
        }
        model = nn.Module()
        head = model.transformer = GridProposals(base, config)
        tokens = torch.tensor([[[1.0], [3.0], [2.0]]])
        priors = torch.ones(1, 3, 4)
        with torch.no_grad():
            for i, classifier in enumerate(head.enc_out_class_embed):
                classifier.weight.fill_(1)
                classifier.bias.fill_(-0.1 * i)
            original = head.select(tokens, priors)
            self.assertEqual(head.token_ids.tolist(), [[1, 1]])
            keep_first_slot(model)
            filtered = head.select(tokens, priors)
        self.assertEqual(head.token_ids.tolist(), [[1, 2]])
        self.assertEqual(head.slot_ids.tolist(), [[0, 0]])
        for before, after in zip(original, filtered):
            torch.testing.assert_close(before[:, 0], after[:, 0])
