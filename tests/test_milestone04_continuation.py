"""Run design, sampling and trajectory measurements without trained weights or CUDA."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from milestone02.data import Spectra
from milestone02.realistic_density import draw_scene_parameters, in_hotspots
from milestone03.training import HotspotScenes, NoBatchFits
from milestone04 import colab
from milestone04.close_pairs import SITES, ClosePairScenes, training_scene
from milestone04.config import CONTINUATION, choose_batch, initial_weights, read_config
from milestone04.pair_validation import pair_hits, pair_samples, summarize
from milestone04.patches import fitted_kernel, grid_priors
from milestone04.run_logging import CONTINUATION_GROUP, run_settings
from milestone04.train import learning_rate


class ContinuationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.common, cls.variants = read_config(CONTINUATION)
        cls.spectra = Spectra(crop_size=512)

    def test_controlled_runs_and_logging(self):
        old, _ = read_config()
        c = self.common
        self.assertEqual(
            c["first_train_index"],
            old["first_train_index"] + old["epochs"] * old["samples_per_epoch"],
        )
        for key in (
            "scene_seed",
            "train_peak_counts",
            "batch_size",
            "queries",
            "slots_per_token",
            "model_seed",
            "keypoint_loss_weight",
            "eval_data_sha256",
            "metric_id",
        ):
            self.assertEqual(c[key], old[key], key)
        self.assertFalse(c["paired"])
        self.assertEqual(c["init_epoch"], 100)
        specs = []
        for name, variant in self.variants.items():
            settings = run_settings(c | variant)
            self.assertEqual(settings["group"], CONTINUATION_GROUP)
            self.assertTrue(settings["name"].startswith(name + "-"))
            self.assertTrue(settings["name"].endswith("-k4-q256"))
            specs.append(
                (
                    name,
                    variant["patch_size_px"],
                    variant["stride_px"],
                    variant["close_sites"],
                )
            )
        self.assertEqual(
            specs,
            [
                ("M04G", 8, 8, 0),
                ("M04H", 8, 8, 4),
                ("M04I", 4, 4, 4),
                ("M04J", 8, 4, 4),
            ],
        )
        self.assertEqual(learning_rate(c, 50), c["learning_rate"])
        self.assertAlmostEqual(learning_rate(c, 75), 0.0000275)
        self.assertEqual(learning_rate(c, 100), c["final_learning_rate"])
        self.assertEqual(learning_rate(old, 100), old["learning_rate"])

    def test_parent_must_be_verified_and_complete(self):
        c = self.common
        saved = {"settings": c | {"variant": "M04C"}, "epoch": 100, "model": {}}
        with (
            patch("milestone04.config.sha256", return_value=c["init_sha256"]),
            patch("torch.load", return_value=saved),
        ):
            self.assertEqual(initial_weights(c), {})
            saved["epoch"] = 95
            with self.assertRaisesRegex(ValueError, "epoch 100"):
                initial_weights(c)
            saved["epoch"] = 100
            saved["settings"]["variant"] = "M04B"
            with self.assertRaisesRegex(ValueError, "M04C"):
                initial_weights(c)

    def test_even_and_odd_spectra(self):
        c = self.common
        ordinary = HotspotScenes(c, 0)
        control = ClosePairScenes(c | self.variants["M04G"], 0)
        enriched = [
            ClosePairScenes(c | self.variants[name], 0)
            for name in ("M04H", "M04I", "M04J")
        ]
        for index in (0, 1):
            original = ordinary[index]
            expected = enriched[0][index]
            for a, b in zip(original, control[index]):
                np.testing.assert_array_equal(a, b)
            for dataset in enriched[1:]:
                for a, b in zip(expected, dataset[index]):
                    np.testing.assert_array_equal(a, b)
            if index % 2:
                for a, b in zip(original, expected):
                    np.testing.assert_array_equal(a, b)
            else:
                self.assertFalse(np.array_equal(original[0], expected[0]))
                np.testing.assert_array_equal(original[1][8:], expected[1][8:])

    def test_planted_events_respect_geometry_and_timing(self):
        c = self.common | self.variants["M04I"]
        seen = set()
        gaps = []
        spectra = self.spectra
        for offset in range(0, 64, 2):
            index = c["first_train_index"] + offset
            scene, kinds = training_scene(spectra, c, index)
            original, _, centers, radii = draw_scene_parameters(
                spectra, c["scene_seed"], "train", index, len(scene.start), "hotspots"
            )
            self.assertEqual(scene.noise_seed, original.noise_seed)
            self.assertEqual(scene.family, "quadratic")
            self.assertTrue(
                in_hotspots(spectra.xy(scene.start[:8]), centers, radii).all()
            )
            self.assertEqual(len(kinds), 4)
            for (a, b), kind in zip(SITES, kinds):
                seen.add(kind)
                if kind == "single":
                    self.assertGreater(scene.amplitude[a], original.amplitude[a])
                    np.testing.assert_array_equal(scene.start[b], original.start[b])
                    continue
                gap = np.linalg.norm(
                    (scene.start[a] - scene.start[b]) / spectra.linewidth
                )
                gaps.append(gap)
                self.assertLessEqual(gap, 0.5)
                for i in (a, b):
                    d = scene.displacement[i]
                    progress = 0.5 + (scene.bend[i] @ d) / (d @ d)
                    low = 0.25 if kind == "late" else 0.65
                    self.assertTrue(low <= progress <= low + 0.10)
        self.assertEqual(seen, {"early", "late", "single"})
        self.assertEqual(min(gaps), 0.0)
        self.assertGreater(max(gaps), 0.4)

    def test_stride_four_centers_and_kernel(self):
        memory = torch.zeros(1, 128**2, 1)
        _, priors = grid_priors(memory, memory[..., 0].bool(), [(128, 128)])
        centers = priors[0, :, :2].reshape(128, 128, 2) * 512
        axis = torch.arange(2, 512, 4, dtype=centers.dtype)
        torch.testing.assert_close(centers[0, :, 0], axis)
        torch.testing.assert_close(centers[:, 0, 1], axis)
        original = torch.randn(4, 3, 8, 8)
        small = fitted_kernel(original, torch.eye(64, dtype=torch.float64), strength=0)
        torch.testing.assert_close(small, original[:, :, 2:6, 2:6])

    def test_fine_grids_share_one_probe_and_colab_config(self):
        with (
            TemporaryDirectory() as work,
            patch(
                "milestone04.config.probe_batch",
                side_effect=[NoBatchFits(), {"microbatch_size": 1, "trials": []}],
            ) as probe,
        ):
            for name in ("M04I", "M04J"):
                config = self.common.copy()
                choose_batch(config, self.variants, name, Path(work), None)
                self.assertTrue(config["activation_checkpointing"])
                self.assertEqual(config["accumulation_steps"], 16)
            self.assertEqual(probe.call_count, 2)
            self.assertEqual(list(probe.call_args.args[1]), ["M04I", "M04J"])
        with (
            patch.object(colab, "execute") as execute,
            patch.object(colab, "collect") as collect,
        ):
            colab.train_remote(
                "fake",
                Path("outputs/04_grid/colab.example"),
                "M04I",
                95,
                100,
                5,
                CONTINUATION,
            )
            command = execute.call_args.args[1]
            self.assertIn(str(CONTINUATION), command)
            self.assertIn("--resume", command)
            self.assertTrue(collect.call_args.kwargs["final"])

    def test_pair_validation_uses_fresh_matched_spectra(self):
        samples = next(pair_samples(1))
        early = samples["early"][1]
        late = samples["late"][1]
        single = samples["summed"][1]
        self.assertEqual(len(late), 200)
        self.assertEqual(len(single), 199)
        np.testing.assert_array_equal(late[2:], single[1:])
        np.testing.assert_array_equal(late[2:], early[2:])
        np.testing.assert_array_equal(late[:2, [0, -1]], early[:2, [0, -1]])
        self.assertFalse(np.array_equal(late[:2, 3], early[:2, 3]))

    def test_pair_validation_matches_all_background_targets_first(self):
        # Query 1 fits both the second peak and its neighbor exactly at the start.
        # Its full path is a closer match to the neighbor. Query 2 is below cutoff.
        truth = np.zeros((3, 6, 2))
        truth[:, :, 0] = [[0], [10], [10]]
        truth[2, -1, 0] = 11
        scores = np.array([0.9, 0.9, 0.49])
        row = pair_hits(truth[[0, 2, 1]], scores, truth)
        self.assertFalse(row["both_strict"])
        row = pair_hits(truth, np.zeros(3), truth)
        self.assertFalse(row["two_starts"])
        self.assertIsNone(row["gap_ratio"])

    def test_dual_starts_and_late_motion_are_distinct(self):
        steps = np.linspace(0, 5, 6) ** 2 / 5
        paths = np.zeros((2, 6, 2))
        paths[0, :, 0] = -steps
        paths[1, :, 0] = steps
        scores = np.array([0.5, 0.9])
        early = pair_hits(paths[::-1], scores, paths)
        late = pair_hits(paths / 2, scores, paths)
        single = pair_hits(paths, scores, np.zeros((1, 6, 2)), single=True)
        stats = summarize([{"early": early, "late": late, "summed": single}])
        self.assertEqual(stats["pair_early_both_strict"], 1)
        self.assertEqual(stats["pair_late_both_strict"], 0)
        self.assertEqual(stats["pair_late_two_starts"], 1)
        self.assertEqual(stats["single_two_starts"], 1)
        self.assertEqual(stats["pair_late_final_gap_ratio"], 0.5)
        missing = pair_hits(paths, np.array([0.49, 0.8]), paths)
        self.assertIsNone(
            summarize([{"early": early, "late": missing, "summed": single}])[
                "pair_late_final_gap_ratio"
            ]
        )
