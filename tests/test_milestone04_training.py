"""Fast checks of the M04 controls, recurrence, memory selection and recovery."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn

from milestone02.train import make_optimizer
from milestone03.model import ParallelProposals
from milestone03.train import read_config as original_config
from milestone03.training import NoBatchFits
from milestone04.checkpoints import load_resume, restore, save, save_resume, weights
from milestone04.config import choose_batch, read_config
from milestone04.model import GridProposals
from milestone04.run_logging import run_settings


class TrainingTest(unittest.TestCase):
    def test_comparison_with_m03b(self):
        previous, old = original_config(
            Path("milestone03/configs/hotspots_512.yaml"), False
        )
        config, variants = read_config()
        for key in previous.keys() - {"metric_id", "config_sha256", "experiment_group"}:
            self.assertEqual(config[key], previous[key], key)
        for key, value in old["M03B"].items():
            self.assertEqual(config[key], value, key)
        self.assertEqual(list(variants), ["M04A", "M04B", "M04C", "M04D"])
        for name, variant in variants.items():
            settings = run_settings(config | variant)
            self.assertEqual(settings["project"], "nmr-peak-trajectories-m04")
            self.assertEqual(settings["group"], "m04-grid-emission-512-v1")
            self.assertTrue(settings["name"].startswith(f"{name}-"))
            self.assertTrue(settings["name"].endswith("-k4-q256"))
            self.assertEqual(
                run_settings(config | variant, preview=True)["group"], "m04-preview"
            )
        self.assertEqual(variants["M04C"]["transfer_ridge"], 1e-4)

    def test_only_the_dense_pair_shares_the_probe(self):
        config, variants = read_config()
        success = {"microbatch_size": 1, "trials": []}
        with (
            TemporaryDirectory() as path,
            patch(
                "milestone04.config.probe_batch",
                side_effect=[NoBatchFits(), success, success.copy(), success.copy()],
            ) as probe,
        ):
            batch = Path(path)
            dense = config.copy()
            choose_batch(dense, variants, "M04B", batch, None)
            self.assertEqual(dense["accumulation_steps"], 16)
            self.assertTrue(dense["activation_checkpointing"])
            choose_batch(config.copy(), variants, "M04C", batch, None)
            choose_batch(config.copy(), variants, "M04A", batch, None)
            choose_batch(config.copy(), variants, "M04D", batch, None)
            groups = [tuple(call.args[1]) for call in probe.call_args_list]
            self.assertEqual(
                groups, [("M04B", "M04C"), ("M04B", "M04C"), ("M04A",), ("M04D",)]
            )
            with self.assertRaises(ValueError):
                choose_batch(config | {"smoke": True}, variants, "M04B", batch, None)

    def test_gru_starts_as_parallel_then_learns_with_no_state_leak(self):
        config, variants = read_config()
        base = nn.Module()
        base.bbox_reparam, base.group_detr, base.num_registers = True, 1, 0
        base.enc_output = nn.ModuleList([nn.Linear(256, 256)])
        base.enc_output_norm = nn.ModuleList([nn.LayerNorm(256)])
        base.enc_out_class_embed = nn.ModuleList([nn.Linear(256, 1)])
        head = GridProposals(base, config | variants["M04A"])
        inputs = torch.randn(2, 4, 256)
        parallel = ParallelProposals.slot_features(head, inputs)
        actual = head.slot_features(inputs)
        torch.testing.assert_close(actual, parallel, atol=0, rtol=0)
        actual[-1].sum().backward()
        self.assertGreater(head.readout.weight.grad.norm(), 0)
        self.assertEqual(head.gru.weight_hh.grad.norm(), 0)
        with torch.no_grad():
            head.readout.weight.normal_(std=0.01)
        head.zero_grad()
        last = head.slot_features(inputs)[-1]
        last.sum().backward()
        self.assertGreater(head.gru.weight_hh.grad.norm(), 0)
        self.assertGreater(base.enc_output[0].weight.grad.norm(), 0)
        head.slot_features(torch.randn(1, 1, 256))
        torch.testing.assert_close(head.slot_features(inputs[:1])[-1], last[:1])

    def test_resume_restores_best_adam_moments_and_random_stream(self):
        config, _ = read_config(smoke=True)
        config.update(
            variant="M04A",
            wandb_mode="disabled",
            microbatch_size=1,
            accumulation_steps=1,
            activation_checkpointing=False,
        )
        model = nn.Linear(4, 1)
        optimizer, scaler = make_optimizer(model, config)
        with TemporaryDirectory() as path:
            output = Path(path)
            save(output / "best.pt", weights(model, config, 0))
            initial = model.weight.detach().clone()
            model(torch.ones(1, 4)).sum().backward()
            optimizer.step()
            save_resume(output, model, config, optimizer, scaler, [{"epoch": 1}])
            next_draw = torch.rand(3)
            save(output / "best.pt", weights(model, config, 1))
            restored = nn.Linear(4, 1)
            opt, grad_scaler = make_optimizer(restored, config)
            state = load_resume(output, config)
            history = restore(state, output, restored, opt, grad_scaler)
            self.assertEqual(history, [{"epoch": 1}])
            torch.testing.assert_close(next_draw, torch.rand(3))
            torch.testing.assert_close(
                initial,
                torch.load(output / "best.pt", weights_only=True)["model"]["weight"],
            )
            torch.testing.assert_close(restored.weight, model.weight)
            torch.testing.assert_close(opt.state_dict(), optimizer.state_dict())
            with self.assertRaises(ValueError):
                load_resume(output, config | {"variant": "M04B"})
