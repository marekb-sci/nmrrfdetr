"""Small, deterministic controls for interpreting the frozen-model probes."""

import unittest
from importlib import import_module
from itertools import product
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from milestone04.grid_probe import (
    candidates,
    predict,
    smooth_memory,
    spatial_winners,
    thin_grid,
)
from milestone04.grid_results import (
    center_pairs,
    isolation,
    local_counts,
    local_report,
    matches,
    original,
    pair_counts,
    paired,
)


class GridProbeTest(unittest.TestCase):
    def test_one_phase_keeps_each_position_once(self):
        logits = torch.randn(2, 16, 1)
        masks = [thin_grid(logits, i).isfinite() for i in range(4)]
        self.assertTrue(torch.all(sum(masks) == 1))
        self.assertTrue(all(int(m.sum()) == 8 for m in masks))
        self.assertEqual(torch.where(masks[2][0, :, 0])[0].tolist(), [4, 6, 12, 14])

    def test_select_top_locations_per_cell_in_each_image(self):
        grid = torch.arange(16, dtype=torch.float32)
        logits = torch.stack([grid, -grid], dim=0).unsqueeze(-1)
        winners = spatial_winners(logits, 1).isfinite()[:, :, 0]
        self.assertEqual(torch.where(winners[0])[0].tolist(), [5, 7, 13, 15])
        self.assertEqual(torch.where(winners[1])[0].tolist(), [0, 2, 8, 10])
        self.assertEqual(int(spatial_winners(logits, 2).isfinite().sum()), 16)

    def test_hooks_do_not_accumulate(self):
        classifiers = nn.ModuleList([nn.Identity() for _ in range(4)])
        head = SimpleNamespace(enc_out_class_embed=classifiers)
        inputs = torch.randn(1, 16, 1)
        for mode, count in (("slot0", 16), ("best1", 4), ("best2", 8), (1, 16)):
            with candidates(head, mode):
                scores = torch.stack([layer(inputs) for layer in classifiers])
                self.assertEqual(int(scores.isfinite().sum()), count)
            for layer in classifiers:
                torch.testing.assert_close(layer(inputs), inputs)

    def test_smoothing_preserves_shape_and_dc(self):
        memory = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
        pooled = smooth_memory(memory)
        torch.testing.assert_close(
            pooled, memory.mean(1, keepdim=True).expand_as(memory)
        )

    def test_feature_map_carries_geometry_but_not_boxes_or_content(self):
        class Decoder(nn.Module):
            def forward(self, content, memory, **kwargs):
                self.content, self.memory, self.kwargs = content, memory, kwargs

        decoder = Decoder()

        def detector(side):
            cells = side**2
            decoder(
                torch.full((1, 1, 2), side),
                torch.ones(1, cells, 2),
                memory_key_padding_mask=torch.zeros(1, cells, dtype=torch.bool),
                pos=torch.zeros(1, cells, 2),
                level_start_index=torch.zeros(1, dtype=torch.long),
                spatial_shapes=torch.tensor([[side, side]]),
                spatial_shapes_hw=[(side, side)],
                valid_ratios=torch.ones(1, 1, 2),
                refpoints_unsigmoid=torch.full((1, 1, 4), side),
                tgt_keypoints=torch.full((1, 1, 6, 2), side),
            )
            result = {
                "pred_boxes": torch.zeros(1, 1, 4),
                "pred_logits": torch.zeros(1, 1, 1),
                "pred_keypoints": torch.zeros(1, 1, 6, 2),
            }
            return dict(result, enc_outputs=result)

        ids = torch.zeros(1, 1, dtype=torch.long)
        detector.transformer = SimpleNamespace(
            base=SimpleNamespace(decoder=decoder), token_ids=ids, slot_ids=ids
        )
        donor = {}
        predict(detector, 4, capture=donor)
        predict(detector, 2, feature_map=donor["feature_map"])
        self.assertEqual(decoder.memory.shape[1], 16)
        self.assertEqual(decoder.kwargs["memory_key_padding_mask"].shape[1], 16)
        self.assertEqual(decoder.kwargs["spatial_shapes_hw"], [(4, 4)])
        self.assertTrue((decoder.content == 2).all())
        self.assertTrue((decoder.kwargs["tgt_keypoints"] == 2).all())
        self.assertTrue((decoder.kwargs["refpoints_unsigmoid"] == 2).all())
        predict(detector, 2, boxes=donor["boxes"])
        self.assertEqual(decoder.memory.shape[1], 4)
        self.assertTrue((decoder.kwargs["refpoints_unsigmoid"] == 4).all())

    def test_decoder_swaps_change_one_source_at_a_time(self):
        probe = import_module("demonstrations.04_decoder_inputs")
        # A J decoder adds 1 hit, J boxes add 2, and a J map adds 4.
        hits = {
            sources: sum(2**i for i, name in enumerate(sources) if name == "M04J")
            for sources in product(probe.MODELS, repeat=3)
        }
        report = probe.summarize([(hits, 8), (hits, 12)])
        self.assertEqual(len(report["conditions"]), 8)
        self.assertEqual(len(report["J_minus_H"]), 12)
        for change in report["J_minus_H"]:
            factor = change["swap"]
            self.assertNotIn(factor, change)
            expected = {"decoder": 10, "boxes": 20, "feature_map": 40}[factor]
            self.assertAlmostEqual(change["delta_pp"], expected)

    def test_first_separation_is_nested(self):
        centers = np.array([[x, 1] for x in (0, 1, 2, 4, 8, 16)])
        np.testing.assert_array_equal(isolation(centers), [0, 0, 2, 4, 8, 16])

    def test_center_pairs_use_all_neighbors_and_require_both_in_hotspots(self):
        x = [0, 1, 8, 12, 16, 20, 21, 24, 28]
        centers = np.array([[i, 1] for i in x])
        inside = np.ones(len(x), bool)
        inside[[6, 8]] = False
        groups = center_pairs(centers, inside)
        np.testing.assert_array_equal(groups["shared_4"], [[0, 1]])
        # The 8 px cell starting at x=16 includes a third target outside the hotspot.
        np.testing.assert_array_equal(groups["separate_at_4"], [[2, 3]])

    def test_pair_counts_follow_original_ranks_after_cutoff(self):
        paths = np.full((1, 2, 6, 2), 80.0)
        paths[0, 1, :, 0] += 3
        data = {
            "paths": paths,
            "truth": paths,
            "box_centers": paths[:, :, 0],
            "proposals": paths[:, :, 0].copy(),
            "region": np.ones((1, 2), bool),
            "scores": np.array([[0.3, 0.9]]),
            "token": np.array([[5, 5]]),
            "slot": np.array([[2, 0]]),
        }
        counts = pair_counts(data)
        self.assertEqual(counts["shared_4", "scored"], [(0, 1, 0, 0, 0)])
        self.assertEqual(counts["shared_4", "all_queries"], [(1, 1, 1, 0, 1)])
        self.assertEqual(counts["separate_at_4", "all_queries"], [(0, 0, 0, 0, 0)])

    def test_two_tokens_can_propose_and_decode_into_the_same_cell(self):
        truth = np.full((1, 2, 6, 2), 81.0)
        truth[0, 1, :, 0] += 2
        data = {
            "paths": truth.copy(),
            "truth": truth,
            "box_centers": truth[:, :, 0],
            "proposals": truth[:, :, 0].copy(),
            "region": np.ones((1, 2), bool),
            "scores": np.array([[0.8, 0.9]]),
            "token": np.array([[2580, 2581]]),
            "slot": np.array([[0, 0]]),
        }
        key = ("shared_4", "scored")
        self.assertEqual(pair_counts(data)[key], [(1, 1, 0, 1, 1)])
        # A strict hit can still fall just outside the shared cell.
        for field in ("paths", "proposals"):
            data[field][0, 1, ..., 0] += 1
            self.assertEqual(pair_counts(data)[key], [(1, 1, 0, 1, 0)])
            data[field][0, 1, ..., 0] -= 1

    def test_whole_spectrum_matching_precedes_hotspot_scoring(self):
        truth = np.zeros((2, 6, 2))
        truth[1, :, 0] = 1
        found, misses = matches(truth[1:], truth)
        np.testing.assert_array_equal(found, [False, True])
        self.assertEqual(len(misses), 0)
        data = {
            "paths": np.stack([truth[1], truth[1] + 8, truth[0]])[None],
            "scores": np.array([[0.7, 0.6, 0.49]]),
            "truth": truth[None],
            "box_centers": truth[None, :, 0],
            "slot": np.zeros((1, 3), dtype=int),
            "region": np.array([[True, False]]),
            "predicted_region": np.ones((1, 3), dtype=bool),
        }
        row, _ = original(data)
        self.assertEqual((row["matched"], row["false_positives"]), (0, 1))

    def test_paired_contrast_pools_over_whole_spectra(self):
        first = np.array([[1, 1], [1, 3]])
        second = np.array([[0, 1], [1, 3]])
        draws = np.array([[0, 1], [1, 0]])
        row = paired(first, second, draws)
        self.assertEqual(row["delta_pp"], 25)
        self.assertEqual(row["paired_95_pp"], [25, 25])

    def test_limit_losses_are_grouped_by_true_occupancy(self):
        truth = np.full((5, 6, 2), 80.0)
        truth[:, :, 0] = np.array([80, 16, 20, 32, 34])[:, None]
        row = local_counts(
            {
                "truth": truth,
                "region": np.ones(len(truth), dtype=bool),
                "M04I_slot0_paths": truth,
                "M04I_best2_paths": truth,
                "M04I_best1_paths": truth[[0, 1, 3]],
            },
            "M04I",
        )
        summary = local_report([row], np.array([[0]]))
        self.assertEqual(summary["alone_8"]["recall"]["best1"], 1)
        self.assertEqual(summary["first_alone_4"]["best1_minus_slot0"]["delta_pp"], -50)
        self.assertEqual(summary["sharing_4"]["targets"], 2)
