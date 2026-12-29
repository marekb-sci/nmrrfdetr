"""M04K uses M04I's recipe, with slot zero retained before the optimizer is made."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from milestone03.evaluation import prediction, slot_report
from milestone04.compare import compare
from milestone04.config import CONTINUATION, SINGLE_SLOT, choose_batch, read_config
from milestone04.model import GridProposals, keep_first_slot
from milestone04.panels import CACHE, model_label
from milestone04.run_logging import run_settings


class SingleSlotTest(unittest.TestCase):
    def test_only_the_slot_configuration_changes(self):
        old, high = read_config(CONTINUATION)
        new, low = read_config(SINGLE_SLOT)
        i = old | high["M04I"]
        k = new | low["M04K"]
        self.assertEqual(list(low), ["M04K"])
        self.assertEqual(k["base_sha256"], i["config_sha256"])
        for key in i.keys() - {
            "config_sha256",
            "slots_per_token",
            "initial_offsets_px",
        }:
            self.assertEqual(i[key], k[key], key)
        self.assertEqual(k["slots_per_token"], 1)
        self.assertEqual(k["initial_offsets_px"], [[0, 0]])
        self.assertEqual(run_settings(k)["name"], "M04K-pairs-fit-p4-s4-k1-q256")
        self.assertEqual(run_settings(k)["group"], run_settings(i)["group"])
        self.assertIn("K=1", model_label({"model": "M04K"}))
        with self.assertRaises(ValueError):
            run_settings(k | {"queries": 384})

    def test_shared_settings_are_pinned(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / SINGLE_SLOT.name
            path.write_bytes(SINGLE_SLOT.read_bytes())
            base = path.with_name(CONTINUATION.name)
            base.write_text(CONTINUATION.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "unchanged common settings"):
                read_config(path)
            base.write_bytes(CONTINUATION.read_bytes())
            path.write_text(path.read_text().replace("[[0, 0]]", "[[0, 0], [1, 1]]"))
            with self.assertRaisesRegex(ValueError, "offset per slot"):
                read_config(path)

    def test_memory_probe_uses_just_k_and_matches_i_checkpointing(self):
        config, variants = read_config(SINGLE_SLOT)
        with (
            TemporaryDirectory() as folder,
            patch(
                "milestone04.config.probe_batch", return_value={"microbatch_size": 1}
            ) as probe,
        ):
            choose_batch(config, variants, "M04K", Path(folder), None)
            self.assertEqual(list(probe.call_args.args[1]), ["M04K"])
            self.assertTrue(probe.call_args.args[0]["activation_checkpointing"])
            self.assertEqual(config["accumulation_steps"], 16)

    def test_removed_slots_leave_no_parameters_and_slot_zero_learns(self):
        config, variants = read_config(CONTINUATION)
        base = nn.Module()
        base.bbox_reparam, base.group_detr, base.num_registers = True, 1, 0
        base.num_queries = 4
        base.enc_output = nn.ModuleList([nn.Linear(8, 8)])
        base.enc_output_norm = nn.ModuleList([nn.LayerNorm(8)])
        base.enc_out_class_embed = nn.ModuleList([nn.Linear(8, 2)])
        base.enc_out_bbox_embed = nn.ModuleList([nn.Linear(8, 4)])
        model = nn.Module()
        head = model.transformer = GridProposals(base, config | variants["M04I"])
        first = base.enc_output[0], base.enc_out_class_embed[0]
        keep_first_slot(model)
        self.assertEqual((len(base.enc_output), len(head.enc_out_class_embed)), (1, 1))
        self.assertEqual(head.offsets.tolist(), [[0.0, 0.0]])
        self.assertEqual((base.enc_output[0], head.enc_out_class_embed[0]), first)
        self.assertIn("transformer.offsets", model.state_dict())
        tokens = torch.randn(1, 10, 8)
        _, boxes, logits = head.select(tokens, torch.ones(1, 10, 4))
        (boxes.sum() + logits.sum()).backward()
        self.assertEqual(head.token_ids.unique().numel(), 4)
        self.assertFalse(head.slot_ids.any())
        for layer in first:
            self.assertGreater(layer.weight.grad.norm(), 0)

    def test_one_slot_metadata_is_preserved_in_validation(self):
        paths = np.array([[[1.0, 1.0]], [[8.0, 8.0]]])
        record = SimpleNamespace(
            paths=paths,
            proposals=paths[:, 0],
            truth=paths,
            box_centers=paths[:, 0],
            scores=np.array([0.9, 0.1]),
            metadata={},
        )
        head = SimpleNamespace(
            token_ids=torch.tensor([[3, 10]]), slot_ids=torch.tensor([[0, 0]])
        )
        with patch("milestone03.evaluation.predict", return_value=(None, record)):
            _, result = prediction(
                SimpleNamespace(transformer=head), {"slots_per_token": 1}, None
            )
        stats = slot_report([result], 1)
        self.assertEqual(stats["selected_per_slot"], [2])
        self.assertEqual(
            stats["scored_paths"]["tokens_by_distinct_matches_0_to_1"], [1, 1]
        )
        self.assertEqual(stats["all_paths"]["matched_per_slot"], [2])

    def test_comparison_uses_i_only_after_completion(self):
        with (
            TemporaryDirectory() as folder,
            patch("milestone04.compare.plot"),
            patch("milestone04.panels.compare_runs") as panels,
        ):
            root = Path(folder)
            k, i = root / "new/M04K", root / "old/M04I"
            for run, recipe in ((k, SINGLE_SLOT), (i, CONTINUATION)):
                config, variants = read_config(recipe)
                config.update(
                    variants[run.name],
                    variant=run.name,
                    microbatch_size=1,
                    activation_checkpointing=True,
                    init_checkpoint=str(root / "absent"),
                )
                run.mkdir(parents=True)
                (run / "run.json").write_text(json.dumps({"config": config}))
                (run / CACHE).touch()
                history = [
                    {"epoch": 100, "best_epoch": 99, "curves": {}, "validation": {}}
                ]
                (run / "history.json").write_text(json.dumps(history))
            compare([k.parent], reference_run=i)
            panels.assert_not_called()
            (k / "evaluation.json").write_text('{"summary":{},"fixed_score_200":{}}')
            compare([k.parent], reference_run=i)
            panels.assert_called_once_with([i, k], k.parent, preview=False)
            config["config_sha256"] = "unrelated"
            (i / "run.json").write_text(json.dumps({"config": config}))
            with self.assertRaisesRegex(ValueError, "same config"):
                compare([k.parent], reference_run=i)
