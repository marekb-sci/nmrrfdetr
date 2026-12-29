"""M03E and M03F keep four scorers and one spatial reference per selected token."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from milestone03.model import ParallelProposals, build_detector, first_ranks
from milestone03.run_logging import run_settings
from milestone03.train import read_config

CONFIG = Path("milestone03/configs/shared_localization_512.yaml")


class SharedLocalizationTest(unittest.TestCase):
    def test_controlled_runs(self):
        baseline, original = read_config(CONFIG.with_name("hotspots_512.yaml"), False)
        config, variants = read_config(CONFIG, False)
        self.assertEqual(list(variants), ["M03E", "M03F"])
        self.assertEqual(config["max_microbatch_size"], 2)
        for key in baseline.keys() - {"config_sha256"}:
            self.assertEqual(config[key], baseline[key], key)
        for name, label in (("M03E", "shared-location"), ("M03F", "shared-projection")):
            variant = variants[name]
            self.assertEqual(
                variant,
                original["M03B"]
                | {
                    "shared_localization": True,
                    "shared_projection": name == "M03F",
                    "initial_offsets_px": [[0, 0]] * 4,
                },
            )
            settings = run_settings(config | variant)
            self.assertEqual(settings["name"], f"{name}-{label}-4scores-q256")
            self.assertEqual(settings["group"], run_settings(original["M03B"])["group"])

    def test_interleaved_winners_in_two_spectra(self):
        tokens = torch.tensor([[2, 0, 2, 1, 0], [1, 2, 2, 1, 1]])
        expected = torch.tensor([[0, 1, 0, 3, 1], [0, 1, 1, 0, 0]])
        torch.testing.assert_close(first_ranks(tokens, 4), expected)

    def test_matched_allocation_changes_only_the_required_winners(self):
        demo = import_module("demonstrations.03_allocation_control")
        scores = torch.tensor(
            [[8.0, 10.0, 9.0, 0.0], [5.0, 4.0, 7.0, 6.0], [2.0, 3.0, -1.0, 1.0]]
        )
        # Native top four have two distinct source tokens.
        original = demo.allocation_mask(scores, 2, queries=4)
        torch.testing.assert_close(original, scores >= 7)
        # The third token gets its best candidate, removing the weakest repeat.
        spread = demo.allocation_mask(scores, 3, queries=4)
        self.assertEqual(spread.nonzero().tolist(), [[0, 1], [0, 2], [1, 2], [2, 1]])
        with self.assertRaises(ValueError):
            demo.allocation_mask(scores, 1, queries=5)

    def test_best_monotone_allocation_can_change_clone_counts(self):
        demo = import_module("demonstrations.03_shared_localization")
        # Source tokens in score order have multiplicities 2, 1, 4, 1.
        # The best allocation is 2, 2, 2, 2 or 3, 2, 2, 1. Both move two pairs.
        row = demo.monotone_allocation(np.array([7, 1, 6, 6, 7, 3, 6, 6]))
        self.assertEqual(row["extra_pairs"], 4)
        self.assertEqual(row["minimum_reassigned"], 2)
        self.assertEqual(row["reassigned_with_same_histogram"], 3)
        ordered = demo.monotone_allocation(np.array([7, 1, 7, 3, 1, 7, 6, 7]))
        self.assertEqual(ordered["minimum_reassigned"], 0)
        self.assertEqual(ordered["reassigned_with_same_histogram"], 0)

    def test_repeat_order_and_multiplicity_are_separate_controls(self):
        demo = import_module("demonstrations.03_allocation_control")
        # Tokens 7, 1, 6, 3 first appear in this order and get 2, 1, 4, 1 pairs.
        tokens = np.array([7, 1, 6, 6, 7, 3, 6, 6])
        scores = torch.arange(32.0).reshape(8, 4)
        for keep_counts, expected in (
            (True, [7, 1, 6, 7, 6, 3, 6, 6]),
            (False, [7, 1, 6, 7, 1, 3, 7, 7]),
        ):
            plan = demo.rerank_repeats(scores, tokens, keep_counts=keep_counts)
            self.assertEqual(plan.isfinite().sum().item(), len(tokens))
            values, ids = plan.flatten().topk(len(tokens))
            torch.testing.assert_close(values, -torch.arange(8.0))
            self.assertEqual((ids // 4).tolist(), expected)
            # A token uses its own highest-scoring slots first.
            self.assertEqual((ids[:3] % 4).tolist(), [3, 3, 3])

    def test_comparison_counts_all_selected_tokens_before_score_filtering(self):
        demo = import_module("demonstrations.03_shared_results")
        # Two spectra select 512 candidates from 390 distinct source tokens.
        # Forty source tokens have no scored match and still count as selected.
        report = {
            "strict": {"inside_recall": 0.4},
            "loose": {"inside_recall": 0.7, "fp_per_spectrum": 3},
            "all_query_recall_loose": 0.8,
            "proposal_coverage": 0.9,
            "slots": {
                "selected_per_slot": [390, 52, 48, 22],
                "all_paths": {
                    "tokens_by_distinct_matches_0_to_4": [30, 329, 21, 10, 0],
                    "duplicates_from_same_token": 15,
                },
                "scored_paths": {
                    "tokens_by_distinct_matches_0_to_4": [40, 330, 17, 3, 0],
                    "matched_per_slot": [350, 10, 11, 2],
                    "duplicates_from_same_token": 5,
                },
            },
        }
        row = demo.measurements(report)
        self.assertEqual(row["extra_pairs_per_spectrum"], 61)
        self.assertAlmostEqual(row["extra_matches_per_extra_pair_scored"], 23 / 122)
        self.assertAlmostEqual(row["extra_matches_per_extra_pair_all"], 41 / 122)
        self.assertEqual(row["tokens_with_multiple_matches_per_spectrum"], 10)
        self.assertEqual(row["sibling_duplicates_per_spectrum"], 2.5)
        self.assertEqual(row["tokens_with_multiple_matches_all_per_spectrum"], 15.5)
        self.assertEqual(row["sibling_duplicates_all_per_spectrum"], 7.5)
        self.assertEqual(row["paths_kept_per_spectrum"], 189.5)

    def test_equal_output_comparison_pairs_the_same_spectra(self):
        scoring = import_module("demonstrations.03_capacity_and_scoring")
        # A gain of one in ten and two in twenty is ten points in every draw.
        rows = {
            "M03E": {"top_200": {"inside_hits_by_spectrum": [4, 9]}},
            "M03F": {"top_200": {"inside_hits_by_spectrum": [5, 11]}},
        }
        paired = scoring.paired_differences(
            rows, np.array([10, 20]), [("M03F", "M03E")]
        )
        diff = paired["M03F_minus_M03E"]["top_200"]
        self.assertEqual(diff["difference_pp"], 10)
        self.assertEqual(diff["interval_95_pp"], [10, 10])

    def test_sibling_score_filter_holds_original_assignment_fixed(self):
        demo = import_module("demonstrations.03_shared_results")
        # A low-scoring exact prediction wins before filtering. The scored
        # near miss could replace it if the remaining predictions were rematched.
        truth = np.array([[[0.0, 0.0]], [[4.0, 0.0]]])
        record = SimpleNamespace(
            paths=np.concatenate([truth, [[[4.2, 0.0]]]]),
            truth=truth,
            scores=np.array([0.9, 0.1, 0.8]),
            metadata={"token": np.array([4, 4, 4])},
        )
        counts = demo.sibling_matches([record], (1, 1))
        self.assertEqual(counts["extra_pairs"], 2)
        self.assertEqual(counts["extra_distinct_matches"], 1)
        self.assertEqual(counts["tokens_matching_multiple_targets"], 1)
        self.assertEqual(counts["still_multiple_at_score_0.5"], 0)
        self.assertEqual(counts["still_multiple_in_top_200"], 1)

    def test_all_scorers_train_even_when_their_geometry_is_shared(self):
        for shared_projection in (False, True):
            base = nn.Module()
            base.bbox_reparam, base.group_detr, base.num_registers = True, 1, 0
            base.num_queries = 4
            base.enc_output = nn.ModuleList([nn.Linear(1, 1, bias=False)])
            base.enc_output_norm = nn.ModuleList([nn.Identity()])
            base.enc_out_class_embed = nn.ModuleList([nn.Linear(1, 1)])
            base.enc_out_bbox_embed = nn.ModuleList([nn.Linear(1, 4)])
            model = ParallelProposals(
                base,
                [[0, 0]] * 4,
                -5,
                shared_localization=True,
                shared_projection=shared_projection,
            )
            self.assertEqual(len(base.enc_output), 1 if shared_projection else 4)
            # Slot four wins, but all four should use slot one's geometry.
            for i, layer in enumerate(base.enc_output):
                nn.init.constant_(layer.weight, i + 1)
            for i, head in enumerate(base.enc_out_class_embed):
                nn.init.constant_(head.weight, i + 1)
                nn.init.zeros_(head.bias)
            tokens = torch.tensor([[[0.0], [1.0]]])
            features, boxes, logits = model.select(tokens, torch.ones(1, 2, 4))
            self.assertEqual(model.slot_ids.tolist(), [[3, 2, 1, 0]])
            self.assertEqual(model.token_ids.tolist(), [[1, 1, 1, 1]])
            torch.testing.assert_close(features, torch.ones_like(features))
            torch.testing.assert_close(boxes[:, :1].expand_as(boxes), boxes)
            logits.sum().backward()
            for layer in [*base.enc_output, *base.enc_out_class_embed]:
                self.assertGreater(layer.weight.grad.norm().item(), 0)

    @unittest.skipUnless(find_spec("rfdetr"), "Requires environments/gpu")
    @torch.inference_mode()
    def test_same_winners_as_b_with_identical_box_and_keypoint_references(self):
        config, variants = read_config(CONFIG, True)
        _, baseline = read_config(CONFIG.with_name("hotspots_512.yaml"), True)
        images = torch.randn(2, 3, 512, 512, generator=torch.Generator().manual_seed(7))
        outputs = {}
        captured = {}

        def capture(_, args, kwargs):
            captured["content"] = args[0]
            captured["box"] = kwargs["refpoints_unsigmoid"]
            captured["positions"] = kwargs["init_kp_ref_xy"]

        for name, variant in {"M03B": baseline["M03B"], **variants}.items():
            torch.manual_seed(config["model_seed"])
            # Encourage sibling selection with random weights for the CPU check.
            settings = config | variant | {"extra_slot_logit_bias": 0}
            model, _, _ = build_detector(settings)
            model.eval()
            model.refpoint_embed.weight.normal_(std=0.1)
            proposals = model.transformer
            captured.clear()
            with proposals.base.decoder.register_forward_pre_hook(
                capture, with_kwargs=True
            ):
                result = model(images)
            tokens = proposals.token_ids
            parents = first_ranks(tokens, 1024)
            rows = torch.arange(len(images))[:, None]
            self.assertTrue((parents != torch.arange(256)).any())
            torch.testing.assert_close(
                captured["content"], model.query_feat.weight.expand(2, -1, -1)
            )
            outputs[name] = result
            if name == "M03B":
                winners = (tokens, proposals.slot_ids)
                self.assertFalse(
                    torch.equal(captured["box"], captured["box"][rows, parents])
                )
            else:
                torch.testing.assert_close((tokens, proposals.slot_ids), winners)
                for key in ("box", "positions"):
                    torch.testing.assert_close(
                        captured[key], captured[key][rows, parents]
                    )
                for key in ("pred_boxes", "pred_keypoints"):
                    values = result["enc_outputs"][key]
                    torch.testing.assert_close(values, values[rows, parents])
        for key in ("pred_boxes", "pred_keypoints", "pred_logits"):
            torch.testing.assert_close(outputs["M03E"][key], outputs["M03F"][key])
