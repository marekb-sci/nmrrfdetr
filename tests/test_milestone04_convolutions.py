"""Direction, cell alignment and detector shapes in the CPU encoder study."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from demonstrations.m04_convolutions import ShortEncoder, StandardPyramid, pack_pixels
from milestone04.axis_probe import (
    alone,
    blur,
    follow_starts,
    gap_summary,
    keep_stronger,
    measure,
    replay,
    summarize,
)
from milestone04.patches import grid_priors


class AxisProbeTest(unittest.TestCase):
    def test_replay_reuses_predictions_only_for_same_image_and_weights(self):
        image = np.zeros((1, 8, 8), dtype=np.float32)
        paths = np.arange(24).reshape(2, 6, 2)
        output = {"full": {"paths": paths, "scores": np.array([0.3, 0.9])}}
        with (
            TemporaryDirectory() as folder,
            patch("milestone04.axis_probe.outputs", return_value=output) as predict,
        ):
            path = Path(folder) / "scene.npz"
            replay(None, image, "weights", path)
            saved = replay(None, image, "weights", path)
            for name in ("paths", "scores"):
                np.testing.assert_array_equal(saved["full"][name], output["full"][name])
            with self.assertRaises(ValueError):
                replay(None, image + 1, "weights", path)
            with self.assertRaises(ValueError):
                replay(None, image, "other-weights", path)
            predict.assert_called_once()

    def test_limit_one_axis_at_a_time(self):
        increasing = torch.arange(16, dtype=torch.float32)
        logits = torch.stack([increasing, -increasing]).unsqueeze(-1)
        x = keep_stronger(logits, "x").isfinite().reshape(2, 4, 4)
        y = keep_stronger(logits, "y").isfinite().reshape(2, 4, 4)
        self.assertTrue(x[0, :, 1::2].all() and x[1, :, ::2].all())
        self.assertTrue(y[0, 1::2, :].all() and y[1, ::2, :].all())
        self.assertEqual((int(x.sum()), int(y.sum())), (16, 16))

    def test_blurring_x_leaves_y_alone(self):
        x = torch.arange(4).repeat(4)
        y = torch.arange(4).repeat_interleave(4)
        memory = torch.stack([x, y], dim=-1)[None].float()
        for axis, changed in (("x", 0), ("y", 1)):
            result = blur(memory, axis)
            torch.testing.assert_close(
                result[..., 1 - changed], memory[..., 1 - changed]
            )
            self.assertFalse(torch.equal(result[..., changed], memory[..., changed]))

    def test_geometry_counts_other_targets_as_neighbors(self):
        centers = np.array([[0, 0], [3, 0], [1, 2]])
        self.assertEqual(alone(centers, 2, 4).tolist(), [False, True, False])
        self.assertEqual(alone(centers, 4, 2).tolist(), [False, False, True])
        self.assertTrue(alone(centers, 2, 2).all())

    def test_paired_recall_and_both_path_gates(self):
        truth = np.repeat(np.array([[[3.0, 3.0]], [[8.0, 3.0]]]), 6, axis=1)
        correct = {"paths": truth, "scores": np.array([0.3, 1.0])}
        missed = {"paths": truth + 12, "scores": np.ones(2)}
        records = {
            "full": correct,
            "limit_x": missed,
            "limit_y": correct,
            "blur_x": correct,
            "blur_y": missed,
        }
        late = measure(records, truth, None)
        self.assertEqual(late["full"], {"late": [1, 1], "late_scored": [0, 1]})
        ordinary = measure(records, truth, np.ones(2, dtype=bool))
        self.assertEqual(ordinary["full"]["recall_scored"], [1, 2])
        report = summarize([ordinary, ordinary], "recall")
        self.assertEqual(report["limit_x_minus_y"]["delta_pp"], -100)
        self.assertEqual(report["blur_x_minus_y"]["delta_pp"], 100)

    def test_follow_starts_keeps_the_same_two_ranks_after_smoothing(self):
        truth = np.zeros((2, 6, 2))
        truth[:, -1, 0] = [-4, 4]
        paths = np.concatenate([truth, truth + 10])
        blurred = paths.copy()
        blurred[1] = truth[1] / 2
        # A third rank is a better match after smoothing. Ignore the replacement.
        blurred[2] = truth[1]
        rows = {
            "full": {"paths": paths},
            "blur_x": {"paths": blurred},
            "blur_y": {"paths": paths},
        }
        case = follow_starts(rows, truth)
        self.assertTrue(case["starts_retained"])
        self.assertEqual(case["blur_x"], 0.75)
        self.assertEqual(case["full"], 1.0)
        self.assertEqual(
            gap_summary([None, case])["blur_x"]["smaller_than_original"], 1
        )
        blurred[1, 0, 0] += 3
        self.assertFalse(follow_starts(rows, truth)["starts_retained"])
        paths[1, 0, 0] += 3
        self.assertIsNone(follow_starts(rows, truth))
        self.assertEqual(gap_summary([None]), {"pairs": 0})

    def test_packed_channels_are_exact_and_aligned(self):
        image = torch.arange(2 * 8 * 12).float().reshape(2, 1, 8, 12)
        torch.testing.assert_close(
            pack_pixels(image, (4, 4)), F.pixel_unshuffle(image, 4)
        )
        packed = pack_pixels(image, (2, 4))
        self.assertEqual(packed.shape, (2, 8, 2, 6))
        for dy in range(4):
            for dx in range(2):
                torch.testing.assert_close(
                    packed[:, 2 * dy + dx], image[:, 0, dy::4, dx::2]
                )
        # A learned non-overlapping patch filter is exactly a mixing of these channels.
        kernel = torch.randn(5, 1, 4, 2, dtype=torch.float64)
        actual = F.conv2d(packed.double(), kernel.reshape(5, 8, 1, 1))
        expected = F.conv2d(image.double(), kernel, stride=(4, 2))
        torch.testing.assert_close(actual, expected)

    def test_rectangular_priors_align_with_rectangular_cells(self):
        tokens = torch.zeros(1, 8, 256)
        _, boxes = grid_priors(tokens, torch.zeros(1, 8, dtype=torch.bool), [(2, 4)])
        centers = boxes[0, :, :2] * 8
        torch.testing.assert_close(
            centers[:, 0], torch.tensor([1.0, 3.0, 5.0, 7.0] * 2)
        )
        torch.testing.assert_close(centers[:, 1], torch.tensor([2.0] * 4 + [6.0] * 4))


@unittest.skipUnless(
    find_spec("rfdetr"), "CNN prototypes use the pinned RF-DETR environment"
)
class ConvShapeTest(unittest.TestCase):
    def test_short_encoders(self):
        for stride in ((4, 4), (2, 4), (4, 2), (2, 2)):
            model = ShortEncoder(stride_xy=stride)
            image = torch.randn(1, 1, 32, 32, requires_grad=True)
            (features,) = model(image.expand(-1, 3, -1, -1))
            self.assertEqual(features.shape, (1, 256, 32 // stride[1], 32 // stride[0]))
            features[:, 0].sum().backward()
            self.assertGreater(image.grad.norm(), 0)
        for model in (ShortEncoder(coarse=False), ShortEncoder(raw=False)):
            self.assertEqual(model(torch.randn(1, 3, 32, 32))[0].shape, (1, 256, 8, 8))

    def test_both_pyramids_return_one_fine_map(self):
        for name in ("resnet18", "convnextv2_atto"):
            model = StandardPyramid(name).eval()
            with torch.no_grad():
                (features,) = model(torch.randn(1, 3, 64, 64))
            self.assertEqual(features.shape, (1, 256, 16, 16))
