"""Keep the small end-of-run replay aligned with the full designated-pair study."""

import json
import unittest
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from demonstrations.m04_pair_examples import PAGES, POSTER
from milestone02.density_benchmark import sha256
from milestone04.compare import compare
from milestone04.overlap_metrics import center_cells, score_scene
from milestone04.overlap_report import common_separation, differences
from milestone04.panels import (
    CACHE,
    CASES,
    compare_runs,
    prediction,
    read_cache,
    sample_digest,
)


class PanelTest(unittest.TestCase):
    def setUp(self):
        self.truth = np.full((3, 6, 2), 64.0)
        self.truth[0, :, 0] += np.arange(6)
        self.truth[1, :, 0] -= np.arange(6)
        self.truth[2] += 26
        self.sample = (np.zeros((1, 8, 8)), self.truth, "quadratic")
        self.data = {
            "paths": self.truth[[2, 1, 0]][None],
            "scores": np.array([[0.99, 0.49, 0.50]]),
            "initial": self.truth[[2, 2, 0]][None],
            "token": np.array([[70, 23, 24]]),
            "slot": np.array([[0, 0, 0]]),
            "stride": 4,
        }

    def test_examples_are_fixed_across_models(self):
        rows = [row for _, _, page in PAGES for row in page]
        self.assertEqual((len(PAGES), len(rows), len(CASES)), (12, 48, 46))
        self.assertTrue(all((case, i) in CASES for case, i, _ in POSTER))
        self.assertEqual(CASES[:4], [r[:2] for r in PAGES[0][2]])

    def test_full_matching_and_start_matching_agree_with_full_replay(self):
        for case in ("late", "summed"):
            truth = self.truth if case == "late" else self.truth[[0, 2]]
            sample = (self.sample[0], truth, "quadratic")
            paths = self.data["paths"][0]
            cutoffs = {gate: {"cutoff": 0.9} for gate in ("strict", "loose")}
            for stage, rule in (("decoded", "all"), ("scored", "fixed")):
                new = prediction(self.data, 0, sample, case, stage).row
                old = score_scene(
                    paths,
                    self.data["scores"][0],
                    center_cells(paths),
                    self.data["token"][0],
                    self.data["slot"][0],
                    truth,
                    cutoffs,
                    case=case,
                    stride=4,
                )
                for key in ("strict_fixed", "strict_fixed_ids", "start_fixed_ids"):
                    self.assertEqual(new[key], old[key.replace("fixed", rule)])

    def test_separate_matching_in_each_column(self):
        rows = [
            prediction(self.data, 0, self.sample, "late", stage).row
            for stage in ("initial", "decoded", "scored")
        ]
        self.assertEqual([r["strict_fixed"] for r in rows], [1, 2, 1])
        self.assertEqual(rows[2]["strict_fixed_ids"], [2, -1])

    def test_decoded_scores_follow_colors_and_explain_rounding(self):
        plots = import_module("demonstrations.04_overlap_panels")
        self.data["scores"][0, 1] = 0.4998
        decoded = prediction(self.data, 0, self.sample, "late", "decoded")
        fig, ax = plots.plt.subplots()
        try:
            plots.tracks(
                ax,
                decoded,
                lambda p: p[..., 0],
                self.truth[:2, :, 0],
                (55, 75),
                "fixed",
                show_scores=True,
            )
            self.assertEqual(ax.get_title(loc="right"), "Scores <0.50, 0.50")
        finally:
            plots.plt.close(fig)

    def test_cache_uses_the_same_checkpoint_and_inputs(self):
        samples = {("late", 5): self.sample}
        with TemporaryDirectory() as name:
            path = Path(name)
            checkpoint = path / "last.pt"
            checkpoint.write_bytes(b"unit test")
            np.savez(
                path / CACHE,
                case=["late"],
                index=[5],
                input_sha256=sample_digest(samples),
                checkpoint_sha256=sha256(checkpoint),
                **self.data,
            )
            with (
                patch("milestone04.panels.panel_samples", return_value=samples),
                patch("milestone04.panels.render") as render,
            ):
                compare_runs([path], path)
                render.assert_called_once()
            self.truth[0, 0, 0] += 1
            with self.assertRaisesRegex(ValueError, "inputs"):
                read_cache(path / CACHE, samples, checkpoint)
            checkpoint.write_bytes(b"new")
            with self.assertRaisesRegex(ValueError, "weights"):
                read_cache(path / CACHE, samples, checkpoint)

    def test_compare_gap_on_common_starts_only(self):
        def case(index, ratio, count=2):
            return {
                "index": index,
                "family": "sine",
                "start_fixed": count,
                "start_fixed_split": [0.0, ratio],
            }

        data = {
            "M04I": {"late": [case(1, 0.8), case(2, 0.1)]},
            "M04J": {"late": [case(1, 0.7), case(2, 0.6, 1)]},
        }
        summary = common_separation(data, "late")
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["median_gap_over_final_truth"]["M04I"], [0.0, 0.8])
        data["M04I"]["late"][0]["start_fixed"] = 1
        self.assertEqual(common_separation(data, "late")["n"], 0)

    def test_bright_single_comparison_counts_two_starts(self):
        row = {"index": 0, "family": "sine", "start_fixed": 1, "absent_strict_fixed": 0}
        data = {
            "M04I": {"summed": [row]},
            "M04J": {"summed": [row | {"start_fixed": 2}]},
        }
        delta = differences(data, ["summed"])["M04I-M04J"]["summed"]
        self.assertEqual(delta["start_fixed"]["second_only"], 1)
        self.assertEqual(delta["absent_strict_fixed"]["delta_pp"], 0)

    def test_batch_uses_verified_parent_after_both_reports_are_ready(self):
        with (
            TemporaryDirectory() as name,
            patch("milestone04.compare.plot"),
            patch("milestone04.panels.compare_runs") as panel,
            redirect_stdout(StringIO()),
        ):
            base = Path(name)
            parent = base / "M04C"
            parent.mkdir()
            weights = parent / "last.pt"
            weights.write_bytes(b"baseline")
            batch = base / "fine"
            history = [{"epoch": 100, "best_epoch": 95, "curves": {}, "validation": {}}]
            config = {
                "init_variant": "M04C",
                "init_checkpoint": str(weights),
                "init_sha256": sha256(weights),
                "smoke": False,
                "metric_id": "m04",
                "config_sha256": "hash",
                "microbatch_size": 1,
                "activation_checkpointing": False,
            }
            runs = [batch / model for model in ("M04I", "M04J")]
            for run in runs:
                run.mkdir(parents=True)
                (run / "history.json").write_text(json.dumps(history))
                (run / "run.json").write_text(
                    json.dumps({"config": config | {"variant": run.name}})
                )
            (runs[0] / CACHE).touch()
            compare([batch])
            panel.assert_not_called()
            (runs[1] / CACHE).touch()
            compare([batch])
            panel.assert_called_once_with([parent, *runs], batch, preview=False)
            weights.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "parent"):
                compare([batch])
