"""Exercise file transfer and the CLI lifecycle with no network or remote session."""

import subprocess
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from milestone04 import colab, transfer


class ColabTest(unittest.TestCase):
    def test_wrong_resume_queue_does_not_allocate_a_vm(self):
        with (
            TemporaryDirectory(dir=".") as root,
            patch.object(colab, "OUTPUT", Path(root)),
            patch.object(colab, "cli") as cli,
            patch("sys.stderr", new_callable=StringIO) as error,
        ):
            batch = Path(root) / "colab.dense"
            (batch / "M04B").mkdir(parents=True)
            (batch / "M04B/run.json").write_text("{}")
            with (
                patch("sys.argv", ["colab", "--resume", str(batch)]),
                self.assertRaises(SystemExit),
            ):
                colab.main()
            self.assertIn("No M04D backup", error.getvalue())
            cli.assert_not_called()

    def test_round_trip_and_corrupt_part(self):
        with TemporaryDirectory() as work, patch.object(transfer, "PART_SIZE", 4096):
            root = Path(work)
            (root / "nested").mkdir()
            (root / "nested/model.pt").write_bytes(b"synthetic-checkpoint" * 2048)
            bundle = root / "transfer"
            parts = transfer.pack(root, ["nested/model.pt"], bundle)
            self.assertGreater(len(parts), 1)
            transfer.unpack(bundle, root / "restored")
            self.assertEqual(
                (root / "nested/model.pt").read_bytes(),
                (root / "restored/nested/model.pt").read_bytes(),
            )
            (bundle / parts[-1]).write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                transfer.unpack(bundle, root / "bad")
            self.assertFalse((root / "bad/nested/model.pt").exists())

    def test_stop_our_own_session_even_if_training_fails(self):
        with patch.object(colab, "cli") as cli:
            with (
                self.assertRaisesRegex(RuntimeError, "interrupted"),
                colab.runtime("T4") as session,
            ):
                raise RuntimeError("interrupted")
            self.assertTrue(session.startswith("m04-"))
            self.assertEqual(
                [c.args for c in cli.call_args_list],
                [(session, "new", "--gpu", "T4"), (session, "stop")],
            )

    def test_backups_and_resume_use_the_same_remote_directory(self):
        with (
            patch.object(colab, "execute") as execute,
            patch.object(colab, "collect") as collect,
        ):
            batch = Path("outputs/04_grid/colab.example")
            colab.train_remote("fake", batch, "M04D", 0, 3, 2)
            first, second = [c.args[1] for c in execute.call_args_list]
            self.assertIn(str(batch), first)
            self.assertIn("'--until-epoch', '2'", first)
            self.assertNotIn("--resume", first)
            self.assertIn("'--until-epoch', '3'", second)
            self.assertIn("--resume", second)
            self.assertIn("--validation-only", second)
            for cell in (first, second):
                self.assertIn('WANDB_MODE="disabled"', cell)
                self.assertIn('MPLBACKEND="Agg"', cell)
            self.assertEqual(
                [c.kwargs["final"] for c in collect.call_args_list], [False, True]
            )

    def test_transfer_retry_never_restarts_a_training_or_allocation(self):
        error = subprocess.CalledProcessError(1, ["colab"])
        with patch.object(subprocess, "run", side_effect=[error, None]) as run:
            colab.cli("fake", "download", "remote", "local")
            self.assertEqual(run.call_count, 2)
        for command in ("new", "exec"):
            with patch.object(subprocess, "run", side_effect=error) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    colab.cli("fake", command)
                self.assertEqual(run.call_count, 1)
