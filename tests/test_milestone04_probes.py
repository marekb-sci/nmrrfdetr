"""Small CPU checks for the Milestone 04 planning probes, independent of checkpoints."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import torch

from demonstrations.m04_patches import fitted_kernel, grid_priors


class PatchProbeTest(unittest.TestCase):
    def test_dense_priors_keep_the_outer_ring(self):
        memory = torch.ones(1, 4096, 2)
        mask = torch.zeros(1, 4096, dtype=torch.bool)
        tokens, priors = grid_priors(memory, mask, [(64, 64)], False)
        torch.testing.assert_close(tokens, memory)
        self.assertTrue((priors[..., 2:] > 0).all())
        centers = priors[0, :, :2].view(64, 64, 2) * 512
        axis = torch.arange(4, 512, 8, dtype=torch.float32)
        torch.testing.assert_close(centers[0, :, 0], axis)
        torch.testing.assert_close(centers[:, 0, 1], axis)

    @unittest.skipUnless(find_spec("rfdetr"), "RF-DETR is in the GPU environment")
    def test_coarse_priors_match_the_existing_detector_including_padding(self):
        from rfdetr.models.transformer import gen_encoder_output_proposals

        memory = torch.ones(2, 1024, 3)
        mask = torch.zeros(2, 32, 32, dtype=torch.bool)
        mask[1, 27:, :] = True
        mask[1, :, 25:] = True
        args = memory, mask.flatten(1), [(32, 32)], False
        torch.testing.assert_close(
            grid_priors(*args), gen_encoder_output_proposals(*args), atol=0, rtol=0
        )

    def test_filter_transfer_handles_predictable_outer_pixels(self):
        # The 64 center pixels vary independently. One outer pixel is twice
        # the value of the first center pixel, so its contribution is recoverable.
        patches = torch.zeros(256, 64, dtype=torch.float64)
        center = torch.arange(256).view(16, 16)[4:12, 4:12].flatten()
        patches[center] = torch.eye(64, dtype=torch.float64)
        patches[0, 0] = 2
        full = torch.zeros(1, 1, 16, 16)
        full[0, 0, 0, 0] = 3
        full[0, 0, 4, 4] = 1
        small = fitted_kernel(full, patches @ patches.T, strength=0)
        expected = torch.zeros(1, 1, 8, 8)
        expected[0, 0, 0, 0] = 7
        torch.testing.assert_close(small, expected)

    def test_top_200_matches_before_restricting_to_hotspots(self):
        demo = import_module("demonstrations.04_patch_start")
        # Only the last, low-ranked path could recover the second hotspot.
        paths = np.full((201, 6, 2), 100.0)
        paths[0] = 0
        paths[-1] = 20
        record = SimpleNamespace(
            paths=paths,
            scores=np.arange(201, 0, -1),
            truth=np.stack([np.full((6, 2), x) for x in (0, 1, 20)]),
            metadata={"region": np.array([False, True, True])},
        )
        np.testing.assert_array_equal(demo.strict_matches(record), [False, False])
        record.scores[-1] = 202
        np.testing.assert_array_equal(demo.strict_matches(record), [False, True])
