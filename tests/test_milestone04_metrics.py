"""One-to-one precision and F1, especially predictions near a hotspot boundary."""

import unittest
from types import SimpleNamespace

import numpy as np

from milestone02.data import Spectra
from milestone02.realistic_density import draw_scene
from milestone03.metrics import path_metrics as m03_metrics
from milestone04.metrics import (
    SCORE,
    TOLERANCES,
    calibrated_report,
    fixed_report,
    label_predictions,
    path_metrics,
    scores,
)
from milestone04.run_logging import epoch_curves, final_summary


def example():
    truth = np.zeros((3, 6, 2))
    truth[:, :, 0] = [[0], [20], [40]]
    paths = truth[[0, 0, 1, 2, 2]].copy()
    paths[2, -1, 0] += 2.5  # Only the last time fails the strict gate.
    paths[4, :, 0] += 10
    return SimpleNamespace(
        paths=paths,
        truth=truth,
        scores=np.array([0.5, 0.7, 0.9, 0.8, 0.6]),
        proposals=truth[:, 0],
        box_centers=truth[:, 0],
        metadata={
            "region": np.array([True, True, False]),
            # A prediction of an outside target starts just inside the boundary.
            "predicted_region": np.array([True, True, True, True, False]),
        },
    )


class PrecisionTest(unittest.TestCase):
    def test_hotspot_labels_follow_starts_and_check_the_frozen_mask(self):
        spectra = Spectra(crop_size=512)
        seed = 86129
        scene = {"split": "validation", "index": 0, "count": 200, "layout": "hotspots"}
        sample, inside, _ = draw_scene(spectra, seed, **scene)
        paths = np.zeros((200, 6, 2))
        paths[:, 0] = spectra.xy(sample.start)
        record = SimpleNamespace(paths=paths, metadata={"region": inside})
        scene["file"] = "validation/hotspots_200_000.npz"
        label_predictions(record, scene, seed, spectra)
        np.testing.assert_array_equal(record.metadata["predicted_region"], inside)
        record.metadata["region"] = ~inside
        with self.assertRaisesRegex(ValueError, "geometry disagrees"):
            label_predictions(record, scene, seed, spectra)

    def test_strict_and_loose_rematch_at_all_six_times(self):
        record = example()
        strict = path_metrics([record], SCORE, TOLERANCES["strict"])
        self.assertEqual(strict["inside_precision"], 1 / 3)
        self.assertEqual(strict["inside_recall"], 1 / 2)
        self.assertEqual(strict["inside_f1"], 2 / 5)
        self.assertEqual(strict["precision"], 2 / 5)
        self.assertEqual(strict["recall"], 2 / 3)
        self.assertEqual(strict["f1"], 4 / 8)
        self.assertEqual(strict["fp_per_spectrum"], 3)
        loose = path_metrics([record], SCORE, TOLERANCES["loose"])
        self.assertEqual(loose["inside_precision"], 2 / 3)
        self.assertEqual(loose["inside_recall"], 1)
        self.assertEqual(loose["inside_f1"], 4 / 5)
        for gate, row in [("strict", strict), ("loose", loose)]:
            old = m03_metrics([record], SCORE, TOLERANCES[gate])
            self.assertEqual(old, {key: row[key] for key in old})

    def test_pooled_counts_and_empty_predictions(self):
        empty = example()
        empty.scores[:] = 0
        row = path_metrics([empty], SCORE, TOLERANCES["strict"])
        self.assertIsNone(row["inside_precision"])
        self.assertEqual(row["inside_f1"], 0)
        self.assertIsNone(scores(0, 0, 0)["f1"])
        row = path_metrics([empty, example()], SCORE, TOLERANCES["strict"])
        self.assertEqual(row["inside_precision"], 1 / 3)
        self.assertEqual(row["inside_recall"], 1 / 4)
        self.assertEqual(row["inside_f1"], 2 / 7)
        self.assertEqual(row["fp_per_spectrum"], 1.5)
        curves = epoch_curves(fixed_report([empty], [empty]) | {"loss": 1})
        self.assertNotIn("val/hotspot_precision_strict", curves)
        self.assertEqual(curves["val/hotspot_f1_strict"], 0)
        self.assertEqual(curves["val/hotspot_recall_strict_top200"], 0.5)

    def test_global_confidence_ranking_before_region_counts(self):
        record = example()
        top = path_metrics([record], -np.inf, TOLERANCES["strict"], top_k=2)
        self.assertEqual(top["matched"], 1)
        self.assertEqual(top["inside_matched"], 0)
        self.assertEqual(top["inside_predictions"], 1)
        self.assertEqual(top["inside_f1"], 0)
        self.assertEqual(top["predictions"], 2)

    def test_wandb_names_and_locked_calibration(self):
        records = [example()]
        report = fixed_report(records, records)
        curves = epoch_curves(report | {"loss": 1})
        self.assertEqual(curves["val/hotspot_f1_strict"], 2 / 5)
        self.assertEqual(curves["val/hotspot_precision_loose"], 2 / 3)
        self.assertEqual(curves["val/hotspot_recall_strict_top200"], 1 / 2)
        calibration = example()
        calibration.scores[:] = [0.2, 0.75, 0.6, 0.8, 0.5]
        results = calibrated_report([calibration], records, records)
        summary = final_summary(results)
        for gate, tolerance in TOLERANCES.items():
            cutoff = results["calibration"][gate]["cutoff"]
            expected = path_metrics(records, cutoff, tolerance)
            for split in ("test", "shifted"):
                for metric in ("precision", "f1", "recall"):
                    self.assertEqual(
                        summary.get(f"{split}_calibrated/hotspot_{metric}_{gate}"),
                        expected[f"inside_{metric}"],
                    )
