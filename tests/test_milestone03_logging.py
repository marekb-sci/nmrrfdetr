"""Small CPU checks for the meaning of Milestone 03 charts."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from milestone02.evaluation import Prediction
from milestone03.metrics import calibrated_report, validation_report
from milestone03.run_logging import epoch_curves, final_summary, run_settings, start_run
from trajectory_acquisition import FRACTIONS


def example():
    # One moving hotspot peak, a stationary neighbor and one outside peak.
    truth = np.zeros((3, len(FRACTIONS), 2))
    truth[:, :, 0] = [[10], [50], [90]]
    truth[0, :, 1] = 8 * np.array(FRACTIONS)
    paths = truth.copy()
    paths[0, :, 0] += 1  # Constant translation cancels from the motion error.
    paths[0, -1, 1] -= 4  # Misses the strict y gate despite a correct start.
    paths[1, -1, 1] += 2
    paths[2, :, 0] += 10  # Outside the hotspot, still a false positive.
    centers = (truth.min(axis=1) + truth.max(axis=1)) / 2
    return Prediction(
        truth,
        paths,
        np.array([0.8, 0.9, 0.6]),
        np.arange(3),
        centers,
        centers,
        {"region": np.array([True, True, False])},
    )


class LoggingTest(unittest.TestCase):
    def test_connection_timeout_keeps_a_syncable_training_run(self):
        config = {
            "slots_per_token": 1,
            "queries": 256,
            "wandb_requested_mode": "online",
        }

        class CommError(Exception):
            pass

        run = Mock()
        init = Mock(side_effect=[CommError("DNS timed out"), run])
        sdk = SimpleNamespace(
            init=init, Settings=dict, errors=SimpleNamespace(CommError=CommError)
        )
        with patch.dict("sys.modules", wandb=sdk):
            self.assertIs(start_run(Path("."), config, mode="online"), run)
        online, offline = [call.kwargs for call in init.call_args_list]
        self.assertEqual(online["mode"], "online")
        self.assertEqual(offline["mode"], "offline")
        self.assertEqual(offline["config"]["wandb_mode"], "offline")
        self.assertEqual(offline["config"]["wandb_requested_mode"], "online")
        for field in ("project", "group", "name", "job_type", "tags"):
            self.assertEqual(online[field], offline[field])
        self.assertEqual(offline["job_type"], "training")
        self.assertEqual(offline["name"], "M03A-baseline-1slot-q256")
        run.define_metric.assert_any_call(
            "motion/*", step_metric="epoch", summary="none"
        )

    def test_explicit_offline_and_preview_never_connect(self):
        config = {"slots_per_token": 4, "queries": 256}
        for mode, preview in (("offline", False), ("online", True)):
            init = Mock()
            sdk = SimpleNamespace(init=init, Settings=dict)
            with patch.dict("sys.modules", wandb=sdk):
                start_run(Path("."), config, mode=mode, preview=preview)
            init.assert_called_once()
            self.assertEqual(init.call_args.kwargs["mode"], "offline")
            self.assertEqual(
                init.call_args.kwargs["name"].startswith("Preview-"), preview
            )

    def test_only_online_communication_failures_are_retried(self):
        config = {"slots_per_token": 1, "queries": 384}
        for mode, error in (
            ("online", ValueError("invalid config")),
            ("offline", TimeoutError()),
        ):
            init = Mock(side_effect=error)
            sdk = SimpleNamespace(
                init=init,
                Settings=dict,
                errors=SimpleNamespace(CommError=ConnectionError),
            )
            with patch.dict("sys.modules", wandb=sdk), self.assertRaises(type(error)):
                start_run(Path("."), config, mode=mode)
            init.assert_called_once()

    def test_motion_and_recall(self):
        record = example()
        report = validation_report([record], [record])
        curves = epoch_curves(report, 1.0)
        self.assertEqual(curves["motion/moving_start_recall"], 1)
        self.assertEqual(curves["motion/endpoint_rmse_px"], 2)
        self.assertEqual(curves["motion/bend_rmse_px"], 1)
        self.assertEqual(curves["motion/stationary_travel_p90_px"], 1)
        self.assertEqual(curves["motion/large_motion_recall_strict"], 0)
        self.assertEqual(curves["val/hotspot_recall_strict"], 0.5)
        self.assertEqual(curves["val/hotspot_recall_loose"], 1)
        self.assertEqual(curves["val/loose_fp_per_spectrum"], 1)
        self.assertEqual(curves["val/uniform_recall_strict"], 1 / 3)

    def test_missing_motion_is_not_perfect_motion(self):
        record = example()
        record.scores[:] = 0
        curves = epoch_curves(validation_report([record], [record]), 1.0)
        self.assertEqual(curves["motion/moving_start_recall"], 0)
        self.assertNotIn("motion/endpoint_rmse_px", curves)
        self.assertNotIn("motion/stationary_travel_p90_px", curves)

    def test_summary_uses_frozen_calibration(self):
        calibration, test = example(), example()
        test.scores[2] = 1  # One extra high-scoring false positive.
        report = calibrated_report([calibration], [test], [calibration])
        summary = final_summary(report)
        self.assertEqual(len(summary), 8)
        self.assertEqual(summary["test_calibrated/strict_fp_per_spectrum"], 1)
        self.assertEqual(summary["shifted_calibrated/strict_fp_per_spectrum"], 0)
        self.assertEqual(summary["test_calibrated/hotspot_recall_strict"], 0.5)
        self.assertEqual(summary["test_calibrated/hotspot_recall_loose"], 1)

    def test_run_names_and_curve_budget(self):
        variants = [(1, 256), (4, 256), (1, 384)]
        for letter, (slots, queries) in zip("ABC", variants):
            settings = run_settings({"slots_per_token": slots, "queries": queries})
            self.assertEqual(settings["project"], "nmr-peak-trajectories-m03")
            self.assertTrue(settings["name"].startswith(f"M03{letter}-"))
            self.assertIn(f"{slots}slot", settings["name"])
            self.assertTrue(settings["name"].endswith(f"q{queries}"))
        training = {
            "loss": 2,
            "skipped_updates": 0,
            "samples_per_second": 8,
            "gpu_peak_reserved_mib": 8192,
        }
        curves = epoch_curves(
            validation_report([example()], [example()]), 1.0, training
        )
        self.assertEqual(len(curves), 16)
        self.assertEqual(curves["train/peak_reserved_gib"], 8)
        for name in curves:
            self.assertRegex(name, r"^(train|val|motion|capacity)/[a-z0-9_]+$")


if __name__ == "__main__":
    unittest.main()
