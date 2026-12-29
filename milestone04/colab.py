"""Run a named Colab CLI session from the repository root, backing up to this PC."""

import argparse
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from uuid import uuid4

from milestone02.density_benchmark import FrozenDensityBenchmark, sha256
from milestone03.train import write_json
from milestone04 import transfer
from milestone04.compare import compare
from milestone04.config import CONFIG, CONTINUATION, probe_group, read_config
from milestone04.evaluate import evaluate
from milestone04.run_logging import run_settings, start_run
from trajectory_acquisition import REFERENCE, ROOT

OUTPUT = Path("outputs/04_grid")
GPUS = ("T4", "L4", "G4", "A100", "H100")


def inputs(config, config_path=CONFIG):
    """Only sources, the pinned environment, initialization and frozen validation."""
    checkpoint = Path(config["init_checkpoint"])
    if sha256(checkpoint) != config["init_sha256"]:
        raise ValueError(f"Unexpected starting weights in {checkpoint}")
    paths = [
        config_path,
        checkpoint,
        Path(config["eval_data_manifest"]),
        Path("trajectory_acquisition.py"),
        REFERENCE.relative_to(ROOT),
        Path("environments/gpu/pyproject.toml"),
        Path("environments/gpu/uv.lock"),
    ]
    for folder in (
        "milestone02",
        "milestone03",
        "milestone04",
        "reference_code/spectra_generation",
    ):
        paths.extend(sorted(Path(folder).glob("*.py")))
    benchmark = FrozenDensityBenchmark(config)
    for scene, _ in benchmark.samples("validation", paired=False):
        paths.append(benchmark.directory / scene["file"])
    return paths


def cli(session, command, *args, code=None):
    # Only transfers can safely be retried. Never repeat allocation or training.
    attempts = 3 if command in ("upload", "download") else 1
    for attempt in range(attempts):
        try:
            subprocess.run(
                ["colab", command, "-s", session, *map(str, args)],
                input=code,
                text=True,
                check=True,
            )
            return
        except subprocess.CalledProcessError:
            if attempt + 1 == attempts:
                raise
            print(f"Retrying {command} in {session}", flush=True)


def execute(session, code):
    # The CLI starts each cell in /content. An epoch can take several minutes.
    cli(session, "exec", "--timeout", "0", code=code)


@contextmanager
def runtime(gpu):
    session = "m04-" + uuid4().hex[:10]
    print(f"Starting Colab {session} on {gpu}", flush=True)
    cli(session, "new", "--gpu", gpu)
    try:
        yield session
    finally:
        print(f"Releasing Colab {session}", flush=True)
        cli(session, "stop")


def upload(session, temporary):
    cli(session, "upload", "milestone04/transfer.py", "/content/m04_transfer.py")
    execute(session, "from pathlib import Path\nPath('incoming').mkdir(exist_ok=True)")
    for name in [*transfer.part_names(temporary), "manifest.json"]:
        cli(session, "upload", temporary / name, f"/content/incoming/{name}")
    execute(
        session,
        """
import shutil
import subprocess
import sys
import m04_transfer
m04_transfer.unpack("incoming", "rfdetr")
if not shutil.which("uv"):
    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)
subprocess.run(["uv", "sync", "--project", "environments/gpu", "--locked", "--python", "3.12"],
               cwd="rfdetr", check=True)
""",
    )


def collect(session, batch, name, final):
    # Keep one verified resume file on this PC until newer bytes are complete.
    items = ["history.json", "run.json", "logging.json"]
    items += ["best.pt", "last.pt"] if final else ["resume.pt"]
    files = [f"{name}/{item}" for item in items]
    probe = probe_group(name)
    files.append(f"probe_{probe}.json")
    execute(
        session,
        f"""
import m04_transfer
m04_transfer.pack({str(Path("rfdetr") / batch)!r}, {files!r}, "outgoing")
""",
    )
    with TemporaryDirectory(dir=batch) as temp:
        temp = Path(temp)
        cli(
            session,
            "download",
            "/content/outgoing/manifest.json",
            temp / "manifest.json",
        )
        for part in transfer.part_names(temp):
            cli(session, "download", f"/content/outgoing/{part}", temp / part)
        transfer.unpack(temp, temp / "verified")
        (batch / name).mkdir(exist_ok=True)
        for file in files:
            (temp / "verified" / file).replace(batch / file)
    print(f"Verified backup in {batch / name}", flush=True)


def train_remote(session, batch, name, start, epochs, interval, config_path=CONFIG):
    while start < epochs:
        end = min(start + interval, epochs)
        command = [
            "uv",
            "run",
            "--project",
            "environments/gpu",
            "--locked",
            "--no-sync",
            "python",
            "-u",
            "-m",
            "milestone04.train",
            str(config_path),
            "--variant",
            name,
            "--batch-dir",
            str(batch),
            "--until-epoch",
            str(end),
            "--validation-only",
            "--use-free-memory",
        ]
        if start:
            command.append("--resume")
        execute(
            session,
            f"""
import os
import subprocess
# Colab's inline Matplotlib backend belongs to the notebook environment.
env = dict(os.environ, WANDB_MODE="disabled", MPLBACKEND="Agg")
with subprocess.Popen({command!r}, cwd="rfdetr", text=True, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, env=env) as job:
    for line in job.stdout:
        print(line, end="", flush=True)
    if job.wait():
        raise RuntimeError(f"Training exited with code {{job.returncode}}")
""",
        )
        collect(session, batch, name, final=end == epochs)
        start = end


def finish_local(directory, mode):
    """Replay the returned curves to local W&B, then score all frozen splits on CPU."""
    metadata = json.loads((directory / "run.json").read_text())
    config = metadata["config"] | {
        "wandb_requested_mode": mode,
        "wandb_mode": mode,
        "host": "colab",
        "gpu": metadata["gpu"],
        "rfdetr_git_revision": metadata["rfdetr_git_revision"],
    }
    history = json.loads((directory / "history.json").read_text())
    with start_run(directory, config) as run:
        if run is not None:
            config["wandb_mode"] = "offline" if run.offline else "online"
            settings = run_settings(config)
            settings.update(run_id=run.id, run_directory=str(Path(run.dir).parent))
            write_json(directory / "logging.json", settings)
            for row in history:
                run.log({"epoch": row["epoch"], **row["curves"]})
        result = evaluate(directory)
        if run is not None:
            run.summary.update(result["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=GPUS, default="T4")
    queue = parser.add_mutually_exclusive_group()
    queue.add_argument(
        "--dense", action="store_true", help="Run B and C sequentially instead of D"
    )
    queue.add_argument(
        "--fine",
        action="store_true",
        help="Run M04I and M04J with extra late splits, stride 4",
    )
    parser.add_argument(
        "--backup-every",
        type=int,
        help="Epochs between downloads (5 for --fine, otherwise 25)",
    )
    parser.add_argument(
        "--resume", type=Path, help="The previous local Colab batch directory"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Verify inputs locally, without Colab"
    )
    args = parser.parse_args()
    mode = os.getenv("WANDB_MODE", "online")
    if mode not in ("online", "offline", "disabled"):
        parser.error("Set WANDB_MODE to online, offline or disabled")
    if args.backup_every is None:
        args.backup_every = 5 if args.fine else 25
    if args.backup_every <= 0:
        parser.error("Use a positive backup interval")
    config_path = CONTINUATION if args.fine else CONFIG
    config, _ = read_config(config_path)
    names = ("M04B", "M04C") if args.dense else ("M04D",)
    if args.fine:
        names = ("M04I", "M04J")
    files = []
    pending = {}
    batch = None
    if args.resume:
        batch = args.resume.resolve()
        if (
            not batch.is_dir()
            or batch.parent != OUTPUT.resolve()
            or not batch.name.startswith("colab.")
        ):
            parser.error("Use the Colab directory in outputs/04_grid")
        batch = batch.relative_to(Path.cwd())
        if not (batch / names[0] / "run.json").is_file():
            parser.error(
                f"No {names[0]} backup in {batch}. Check the path and queue flags"
            )
        files.extend(batch.glob("probe_*.json"))
    for name in names:
        start = 0
        if batch is not None and (batch / name).exists():
            run = json.loads((batch / name / "run.json").read_text())["config"]
            if run["config_sha256"] != config["config_sha256"] or run["smoke"]:
                parser.error("The previous batch used a different configuration")
            if (batch / name / "last.pt").is_file():
                continue
            files.append(batch / name / "resume.pt")
            start = json.loads((batch / name / "history.json").read_text())[-1]["epoch"]
        pending[name] = start
    if pending:
        files.extend(inputs(config, config_path))
        with TemporaryDirectory(dir=OUTPUT if OUTPUT.is_dir() else ".") as temp:
            temporary = Path(temp)
            parts = transfer.pack(".", files, temporary)
            size = sum(path.stat().st_size for path in files) / 1024**2
            print(
                f"{list(pending)} on {args.gpu} · {len(files)} files · {size:.1f} MiB in {len(parts)} parts",
                flush=True,
            )
            if args.dry_run:
                transfer.unpack(temporary, temporary / "check")
                print("Verified local package. No remote session or uploads.")
                return
            if batch is None:
                OUTPUT.mkdir(parents=True, exist_ok=True)
                batch = (
                    Path(mkdtemp(prefix="colab.", dir=OUTPUT))
                    .resolve()
                    .relative_to(Path.cwd())
                )
            print(f"Colab batch in {batch}", flush=True)
            with runtime(args.gpu) as session:
                upload(session, temporary)
                for name, start in pending.items():
                    train_remote(
                        session,
                        batch,
                        name,
                        start,
                        config["epochs"],
                        args.backup_every,
                        config_path,
                    )
    if not args.dry_run:
        for name in names:
            if not (batch / name / "evaluation.json").exists():
                finish_local(batch / name, mode)
            elif not all(
                (batch / name / file).is_file()
                for file in ("panels.pdf", "panel_predictions.npz")
            ):
                # Recover a downloaded run interrupted after ordinary evaluation.
                from milestone04.panels import compare_runs

                compare_runs([batch / name], batch / name)
        compare([batch])


if __name__ == "__main__":
    main()
