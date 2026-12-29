"""M03D randomizes content only and keeps M03A's comparison settings."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from milestone03.evaluation import prediction
from milestone03.model import RandomContentAssignment, build_detector
from milestone03.run_logging import run_settings
from milestone03.train import read_config
from milestone03.training import probe_batch

CONFIG = Path("milestone03/configs/random_content_512.yaml")


class RandomContentTest(unittest.TestCase):
    def test_literal_clone_probe_gives_two_contents_the_same_full_reference(self):
        demo = import_module("demonstrations.03_query_assignment")
        rank = torch.arange(256).reshape(1, 256, 1)
        kwargs = {
            "refpoints_unsigmoid": rank.repeat(1, 1, 4),
            "init_kp_ref_xy": rank.unsqueeze(-1).repeat(1, 1, 6, 2),
            "tgt_keypoints": rank.unsqueeze(-1).repeat(1, 1, 6, 2),
        }
        args, result = demo.clone_first_32(None, (rank, None), kwargs)
        torch.testing.assert_close(args[0], rank)
        torch.testing.assert_close(
            result["tgt_keypoints"][:, :, 0], rank.repeat(1, 1, 2)
        )
        for key in ("refpoints_unsigmoid", "init_kp_ref_xy"):
            first = result[key].reshape(256, -1)[:, 0]
            torch.testing.assert_close(first[:64:2], torch.arange(32))
            torch.testing.assert_close(first[1:64:2], torch.arange(32))
            torch.testing.assert_close(first[64:], torch.arange(32, 224))

    def test_controlled_run(self):
        baseline, original = read_config(CONFIG.with_name("hotspots_512.yaml"), False)
        config, variants = read_config(CONFIG, False)
        self.assertEqual(list(variants), ["M03D"])
        self.assertEqual(
            variants["M03D"], original["M03A"] | {"random_content_seed": 20703}
        )
        for key in baseline.keys() - {"config_sha256"}:
            self.assertEqual(config[key], baseline[key], key)
        settings = run_settings(config | variants["M03D"])
        self.assertEqual(settings["name"], "M03D-random-content-1slot-q256")
        self.assertEqual(settings["group"], run_settings(original["M03A"])["group"])
        with (
            patch("milestone03.training.HotspotScenes"),
            patch("milestone03.training.collate"),
            patch("torch.cuda.mem_get_info", return_value=(12 * 1024**3, 12 * 1024**3)),
            patch("torch.cuda.empty_cache"),
            patch("milestone03.training.measure_memory", return_value=1400),
        ):
            result = probe_batch(config, variants, None)
        self.assertEqual(result["microbatch_size"], 2)

    def test_each_spectrum_gets_a_permutation_and_keeps_its_coordinates(self):
        hook = RandomContentAssignment(20703)
        decoder = nn.Identity()
        content = torch.arange(16.0).reshape(2, 8, 1).requires_grad_()
        keypoints = content.detach().unsqueeze(2).repeat(1, 1, 6, 1).requires_grad_()
        memory, boxes, positions = object(), object(), object()

        def apply():
            return hook(
                decoder,
                (content, memory),
                {
                    "tgt_keypoints": keypoints,
                    "refpoints_unsigmoid": boxes,
                    "init_kp_ref_xy": positions,
                },
            )

        before = torch.random.get_rng_state()
        (shuffled, unchanged), kwargs = apply()
        order = shuffled.squeeze(-1).long() % 8
        torch.testing.assert_close(order.sort(1).values, torch.arange(8).expand(2, 8))
        self.assertFalse(torch.equal(order[0], order[1]))
        self.assertIs(unchanged, memory)
        self.assertIs(kwargs["refpoints_unsigmoid"], boxes)
        self.assertIs(kwargs["init_kp_ref_xy"], positions)
        kps = kwargs["tgt_keypoints"]
        torch.testing.assert_close(kps, shuffled.unsqueeze(2).expand_as(kps))
        (shuffled.sum() + kps.sum()).backward()
        torch.testing.assert_close(content.grad, torch.ones_like(content))
        torch.testing.assert_close(keypoints.grad, torch.ones_like(keypoints))
        state = hook.train_rng.get_state()
        decoder.eval()
        torch.testing.assert_close(apply()[0][0], apply()[0][0])
        torch.testing.assert_close(state, hook.train_rng.get_state())
        decoder.train()
        self.assertFalse(torch.equal(shuffled, apply()[0][0]))
        torch.testing.assert_close(before, torch.random.get_rng_state())

    @unittest.skipUnless(find_spec("rfdetr"), "Requires environments/gpu")
    @torch.inference_mode()
    def test_real_detector_keeps_the_ranked_localization_queries(self):
        config, variants = read_config(CONFIG, True)
        config.update(variants["M03D"])
        model, _, _ = build_detector(config)
        model.eval()
        captures = []

        def capture(_, args, kwargs):
            captures.append(
                (
                    args[0],
                    kwargs["tgt_keypoints"],
                    kwargs["refpoints_unsigmoid"],
                    kwargs["init_kp_ref_xy"],
                )
            )

        rng = np.random.default_rng(42)
        image = rng.normal(size=(1, 512, 512)).astype("float32")
        targets = np.full((1, 6, 2), 128, dtype="float32")
        sample = (image, targets, np.arange(1), np.array([True]), np.array([np.inf]))
        decoder = model.transformer.decoder
        with (
            decoder.register_forward_pre_hook(capture, with_kwargs=True, prepend=True),
            decoder.register_forward_pre_hook(capture, with_kwargs=True),
        ):
            original = prediction(model, config, sample)[1]
            prediction(model, config, (image * 2, *sample[1:]))
            repeated = prediction(model, config, sample)[1]
        plain, permuted = captures[:2]
        self.assertFalse(torch.equal(plain[0], permuted[0]))
        self.assertFalse(torch.equal(permuted[0], captures[3][0]))
        torch.testing.assert_close(permuted[0], captures[5][0])
        torch.testing.assert_close(
            model.transformer.keypoint_query_initializer(permuted[0]), permuted[1]
        )
        for index in (2, 3):
            torch.testing.assert_close(plain[index], permuted[index])
        np.testing.assert_array_equal(original.paths, repeated.paths)
        np.testing.assert_array_equal(original.scores, repeated.scores)
