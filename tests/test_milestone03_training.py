"""CPU checks for the batch, including a simulated 12 GiB memory probe."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from milestone02.evaluation import Prediction
from milestone02.model import build
from milestone03.compare import common_motion
from milestone03.evaluation import slot_report
from milestone03.model import ParallelProposals
from milestone03.train import read_config
from milestone03.training import HotspotScenes, probe_batch, update
from trajectory_acquisition import FRACTIONS

CONFIG = Path("milestone03/configs/hotspots_512.yaml")


class TrainingTest(unittest.TestCase):
    def test_batch_and_training_stream(self):
        config, variants = read_config(CONFIG, smoke=False)
        self.assertEqual(list(variants), ["M03A", "M03B", "M03C"])
        self.assertEqual(
            config["epochs"] * config["samples_per_epoch"] // config["batch_size"], 3200
        )
        self.assertEqual(config["train_peak_counts"], [100, 150, 200, 200])
        self.assertEqual(config["keypoint_loss_weight"], 2.0)
        with patch("milestone03.training.render", return_value=(None, None)) as render:
            for variant in variants.values():
                HotspotScenes(config | variant, epoch=0)[0]
            HotspotScenes(config, epoch=99)[511]
            HotspotScenes(config, epoch=0, probe=True)[0]
        scenes = [call.args[2:] for call in render.call_args_list]
        self.assertEqual(scenes[:3], [scenes[0]] * 3)
        self.assertEqual(scenes[0][:2], ("train", 102400))
        self.assertEqual(scenes[3][:2], ("train", 153599))
        self.assertEqual(scenes[4], ("fixtures", 0, 200, "hotspots"))
        self.assertTrue(all(scene[-1] == "hotspots" for scene in scenes))

    def test_shared_probe_retries_all_variants(self):
        config, variants = read_config(CONFIG, smoke=False)
        # A fits 16, B runs out of memory. All three must pass at 8.
        with (
            patch("milestone03.training.HotspotScenes"),
            patch("milestone03.training.collate"),
            patch("torch.cuda.mem_get_info", return_value=(12 * 1024**3, 12 * 1024**3)),
            patch("torch.cuda.empty_cache"),
            patch(
                "milestone03.training.measure_memory",
                side_effect=[9200, torch.cuda.OutOfMemoryError(), 5100, 5350, 5900],
            ),
        ):
            probe = probe_batch(config, variants, None)
        self.assertEqual(probe["microbatch_size"], 8)
        self.assertEqual(
            [row["variant"] for row in probe["trials"][-3:]], list(variants)
        )
        self.assertFalse(probe["trials"][1]["fits"])

    def test_accumulation_weights_by_target_count(self):
        # Exercise unequal numbers of targets with a small differentiable mean loss.
        class MeanLoss:
            def __init__(self):
                self.weight_dict = {"loss": 1.0}

            def __call__(self, predicted, targets):
                counts = [len(t["labels"]) for t in targets]
                return {
                    "loss": sum(p * n for p, n in zip(predicted, counts)) / sum(counts)
                }

        images = torch.zeros(2, 1, 512, 512)
        images[1] = 1
        paths = [np.zeros((n, 6, 2), dtype="float32") for n in (100, 200)]
        for size in (1, 2):
            model = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 1, bias=False)
            )
            nn.init.constant_(model[-1].weight, 1 / 3)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            loss, updated = update(
                model,
                MeanLoss(),
                {"device": "cpu", "microbatch_size": size},
                optimizer,
                scaler,
                images,
                paths,
            )
            self.assertTrue(updated)
            self.assertAlmostEqual(loss, 2 / 3, places=5)

    @unittest.skipUnless(find_spec("rfdetr"), "Requires environments/gpu")
    @torch.inference_mode()
    def test_one_slot_reproduces_native_decoder(self):
        torch.manual_seed(20702)
        model, _, _ = build("A", "cpu", 128, 16, keypoint_loss_weight=2.0)
        model.eval()
        image = torch.randn(1, 3, 128, 128)
        native = model(image)
        model.transformer = ParallelProposals(model.transformer, [[0, 0]], 0).eval()
        parallel = model(image)
        for key in ("pred_boxes", "pred_logits", "pred_keypoints"):
            torch.testing.assert_close(parallel[key], native[key])
            torch.testing.assert_close(
                parallel["enc_outputs"][key], native["enc_outputs"][key]
            )

    def test_global_selection_and_slot_gradients(self):
        base = nn.Module()
        base.bbox_reparam, base.group_detr, base.num_registers = True, 1, 0
        base.num_queries = 4
        base.enc_output = nn.ModuleList([nn.Linear(1, 1)])
        base.enc_output_norm = nn.ModuleList([nn.Identity()])
        base.enc_out_class_embed = nn.ModuleList([nn.Linear(1, 1)])
        base.enc_out_bbox_embed = nn.ModuleList([nn.Linear(1, 4)])
        for layer in (base.enc_output[0], base.enc_out_class_embed[0]):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(base.enc_out_bbox_embed[0].weight)
        nn.init.zeros_(base.enc_out_bbox_embed[0].bias)
        _, variants = read_config(CONFIG, smoke=False)
        offsets = variants["M03B"]["initial_offsets_px"]
        parallel = ParallelProposals(base, offsets, -5)
        # All four slots on a single strong token must beat every other token.
        tokens = torch.zeros(2, 1024, 1)
        tokens[0, 17] = tokens[1, 93] = 10
        _, boxes, logits = parallel.select(tokens, torch.zeros(2, 1024, 4))
        self.assertEqual(parallel.token_ids.tolist(), [[17] * 4, [93] * 4])
        for slots in parallel.slot_ids:
            self.assertEqual(sorted(slots.tolist()), [0, 1, 2, 3])
        torch.testing.assert_close(
            boxes[..., :2] * 512, torch.tensor(offsets).float()[parallel.slot_ids]
        )
        logits.sum().backward()
        for layer in [*base.enc_output, *base.enc_out_class_embed]:
            self.assertGreater(layer.weight.grad.norm().item(), 0)

    def test_duplicate_and_distinct_target_counts(self):
        centers = np.array([[12.0, 10.0], [22.0, 10.0]])
        truth = np.repeat(centers[:, None], len(FRACTIONS), axis=1)
        # Two hits and a duplicate from one token. A second token is filtered out.
        ids = [0, 1, 0, 1]
        record = Prediction(
            truth,
            truth[ids],
            np.array([0.9, 0.8, 0.7, 0.1]),
            np.arange(2),
            centers[ids],
            centers,
            {"token": np.array([6, 6, 6, 1]), "slot": np.array([0, 1, 2, 0])},
        )
        report = slot_report([record])
        self.assertEqual(report["selected_per_slot"], [2, 1, 1, 0])
        scored = report["scored_paths"]
        self.assertEqual(scored["duplicates_from_same_token"], 1)
        self.assertEqual(scored["tokens_by_distinct_matches_0_to_4"], [1, 0, 1, 0, 0])

    def test_motion_on_the_same_starts(self):
        with TemporaryDirectory() as directory:
            batch = Path(directory)
            for name in ("A", "B"):
                (batch / name).mkdir()
                errors = np.zeros((3, len(FRACTIONS), 2))
                errors[:, -1, 0] = [1, 9, 3]
                if name == "B":
                    errors[1] = np.nan
                np.savez(
                    batch / name / "test_motion.npz",
                    errors=errors,
                    moving=[True, True, False],
                    inside=[True, True, True],
                )
            result = common_motion(batch, ["A", "B"], "test")
        self.assertEqual(result["common_moving"], 1)
        self.assertEqual(result["A"]["moving_matches"], 2)
        self.assertEqual(result["B"]["moving_matches"], 1)
        self.assertEqual(result["A"]["common_endpoint_rmse_px"], 1)
        self.assertEqual(result["B"]["common_stationary_travel_p90_px"], 3)


if __name__ == "__main__":
    unittest.main()
