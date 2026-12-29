"""Replay only the fixed panel rows, independent of the full M04 overlap sweep."""

import argparse
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from zlib import crc32

import numpy as np
import torch
from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfPages

from demonstrations.m04_pair_examples import PAGES, POSTER
from demonstrations.m04_pair_plots import Prediction
from milestone02.data import Spectra
from milestone02.density_benchmark import sha256 as file_digest
from milestone02.evaluation import pairwise_cost
from milestone02.realistic_density import CROP_SIZE, prediction_arrays
from milestone02.train import prepare_images, trajectory_arrays
from milestone04.metrics import SCORE, TOLERANCES
from milestone04.overlap_metrics import match
from milestone04.overlap_scenes import (
    BLOCK,
    DATA_ID,
    ROOT,
    SINGLES,
    pair_scene,
    save_arrays,
)

# Rows on more than one page must reuse the same prediction.
CASES = list(dict.fromkeys((case, i) for _, _, rows in PAGES for case, i, _ in rows))
CACHE = "panel_predictions.npz"


def panel_samples(root=ROOT, cases=CASES, *, paired=False, late_view="late"):
    """Use the frozen blocks when available or render just these examples from seeds."""
    spectra = Spectra(late_view, crop_size=CROP_SIZE)
    samples = {}
    for case, index in cases:
        path = root / "inputs" / f"{case}_{index // BLOCK * BLOCK:04d}.npz"
        if path.exists() and not paired:
            with np.load(path) as data:
                if data["data_id"] != DATA_ID or data["case"] != case:
                    raise ValueError(f"Unexpected panel data at {path}")
                j = np.flatnonzero(data["index"] == index).item()
                sample = (
                    data["images"][j].copy(),
                    data["truth"][j].copy(),
                    str(data["family"][j]),
                )
        else:
            scene = pair_scene(spectra, index, case)
            sample = (*spectra.render(scene, paired=paired), scene.family)
        samples[case, index] = sample
    return samples


def sample_digest(samples):
    digest = sha256()
    for key, (image, truth, family) in samples.items():
        digest.update(str((key, family)).encode())
        digest.update(image.tobytes())
        digest.update(truth.tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def collect(model, config, samples, directory, checkpoint, epoch):
    """Cache only model outputs. Rebuild all assignments from the current gates."""
    model.eval()
    head = config["head"]
    view = "paired" if config["paired"] else "single"
    variant = config.get("variant", f"M02{head} {view}")
    resolution = config["resolution"]
    rows = []
    for i, (image, _, _) in enumerate(samples.values(), 1):
        if "random_content_seed" in config:
            model.content_assignment.eval_seed = (
                config["random_content_seed"] + 1 + crc32(np.ascontiguousarray(image))
            )
        inputs = prepare_images(
            torch.from_numpy(image[None]), resolution, config["device"]
        )
        out = model(inputs)
        paths, scores, centers = prediction_arrays(out, head, CROP_SIZE)
        if head == "A":
            initial, _ = trajectory_arrays(out["enc_outputs"], "A", CROP_SIZE)
        else:
            initial = np.empty((0, 6, 2))  # Head B only predicts paths after decoding.
        if hasattr(getattr(model, "transformer", None), "token_ids"):
            token = model.transformer.token_ids[0].cpu().numpy()
            slot = model.transformer.slot_ids[0].cpu().numpy()
        else:
            token = np.full(len(scores), -1)
            slot = np.zeros(len(scores), dtype=int)
        rows.append((paths, scores, centers, initial, token, slot))
        if i % 10 == 0 or i == len(samples):
            print(f"{variant} panel spectra {i}/{len(samples)}", flush=True)
    names = ("paths", "scores", "proposals", "initial", "token", "slot")
    arrays = {key: np.stack(items) for key, items in zip(names, zip(*rows))}
    save_arrays(
        directory / CACHE,
        **arrays,
        model=variant,
        epoch=epoch,
        resolution=resolution,
        stride=config.get("stride_px", 16),
        patch=config.get("patch_size_px", 16),
        device=config["device"],
        checkpoint_sha256=file_digest(checkpoint),
        input_sha256=sample_digest(samples),
        case=[key[0] for key in samples],
        index=[key[1] for key in samples],
    )


def read_cache(path, samples, checkpoint):
    with np.load(path) as data:
        if data["checkpoint_sha256"] != file_digest(checkpoint):
            raise ValueError(f"Different weights at {checkpoint}. Rebuild {path}")
        keys = list(zip(data["case"], data["index"], strict=True))
        if keys != list(samples) or data["input_sha256"] != sample_digest(samples):
            raise ValueError(f"Panel inputs have changed. Rebuild {path}")
        return dict(data)


def prediction(data, i, sample, case, stage):
    """Match the entire scene twice, once over all six times and once at the start."""
    _, truth, family = sample
    paths = data["initial" if stage == "initial" else "paths"][i]
    scores = data["scores"][i]
    keep = (
        np.flatnonzero(scores >= SCORE) if stage == "scored" else np.arange(len(paths))
    )
    tolerance = TOLERANCES["strict"]
    single = case in SINGLES
    full, _ = match(
        *pairwise_cost(paths, truth, tolerance), keep, size=1 if single else 2
    )
    starts = truth[:, :1]
    if single:
        starts = np.concatenate((starts[:1], starts))
    first, _ = match(*pairwise_cost(paths[:, :1], starts, tolerance), keep)
    row = {
        "family": family,
        "strict_fixed": int((full >= 0).sum()),
        "strict_fixed_ids": full.tolist(),
        "start_fixed_ids": first.tolist(),
    }
    return Prediction(
        row, paths, data["token"][i], data["slot"][i], int(data["stride"]), scores
    )


def model_label(data):
    model = str(data["model"])
    label = {
        "M04A": "GRU",
        "M04D": "large encoder",
        "M04G": "ordinary",
        "M04H": "pairs",
        "M04I": "4 px, stride 4, K=4",
        "M04K": "4 px, stride 4, K=1",
    }.get(model)
    if label is None:
        label = f"{data['patch']} px, stride {data['stride']}"
    return f"{model}   {label}"


def render(samples, runs, output, *, preview=False):
    """One run shows three processing stages. Multiple runs compare scored outputs."""
    plots = import_module("demonstrations.04_overlap_panels")
    pages = PAGES[:1] if preview else PAGES
    if len(runs) == 1:
        data = runs[0]
        n = data["scores"].shape[1]
        columns = {
            f"Encoder estimate   ·   all {n}": (data, "initial"),
            f"Decoder   ·   all {n}": (data, "decoded"),
            f"Decoder   ·   score ≥ {SCORE}": (data, "scored"),
        }
        if data["initial"].shape[1] == 0:
            del columns[f"Encoder estimate   ·   all {n}"]
        page_label = f"{data['model']}   ·   Epoch {data['epoch']}"
        if data.get("resolution", CROP_SIZE) != CROP_SIZE:
            page_label += f"   ·   {CROP_SIZE} → {data['resolution']} px"
        note = "Each column rematches independently."
    else:
        columns = {model_label(d): (d, "scored") for d in runs}
        if len(columns) != len(runs):
            raise ValueError("Compare one checkpoint per model")
        page_label = "Model comparison"
        note = f"Score ≥ {SCORE}."
    if preview:
        page_label = "Preview    " + page_label

    scenes = {}
    for i, (key, sample) in enumerate(samples.items()):
        image, truth, _ = sample
        case, _ = key
        predictions = {
            label: prediction(data, i, sample, case, stage)
            for label, (data, stage) in columns.items()
        }
        scenes[key] = image[0], truth[: 1 if case in SINGLES else 2], predictions

    output.mkdir(parents=True, exist_ok=True)
    path = output / "panels.pdf"
    temporary = path.with_suffix(".tmp.pdf")
    metadata = {
        "Title": f"Nearby peaks · {page_label}",
        "Subject": " / ".join(
            f"{d['model']} epoch {d['epoch']} ({d['device']})" for d in runs
        ),
    }
    with (
        rc_context({"pdf.fonttype": 42}),
        PdfPages(temporary, metadata=metadata) as pdf,
    ):
        for i, (heading, caption, rows) in enumerate(pages, 1):
            fig = plots.figure(
                None,
                columns,
                rows,
                heading,
                caption,
                f"{page_label}    /    {i} of {len(pages)}",
                samples=scenes,
                note=note,
                score_column=len(columns) - 2 if len(runs) == 1 else None,
            )
            pdf.savefig(fig, dpi=180)
            plots.plt.close(fig)
    temporary.replace(path)
    if len(runs) > 1 and not preview:
        fig = plots.figure(
            None,
            columns,
            POSTER,
            "How do the models separate nearby peaks?",
            "Each row uses the same spectrum for all models. White circles mark starts. LW means linewidths.",
            samples=scenes,
            note=note,
        )
        fig.savefig(output / "panel.png", dpi=168)
        plots.plt.close(fig)
    print(f"Saved {path}", flush=True)


def finish_run(model, config, directory, checkpoint, epoch):
    """Called after the final evaluation, while the evaluated weights are still loaded."""
    preview = config.get("smoke", False)
    samples = panel_samples(
        cases=CASES[:4] if preview else CASES,
        paired=config["paired"],
        late_view=config.get("paired_late_view", "late"),
    )
    collect(model, config, samples, directory, checkpoint, epoch)
    data = read_cache(directory / CACHE, samples, checkpoint)
    render(samples, [data], directory, preview=preview)


def compare_runs(directories, output, *, rebuild=False, preview=False, root=ROOT):
    """Render a batch from its small caches. Historical M04 runs can be replayed on CPU."""
    from milestone04.model import load_detector

    samples = panel_samples(root, cases=CASES[:4] if preview else CASES)
    runs = []
    for directory in directories:
        path = directory / CACHE
        checkpoint = directory / "last.pt"
        if rebuild or not path.exists():
            model, config = load_detector(checkpoint, "cpu")
            if config["smoke"] != preview:
                raise ValueError(f"Check the preview setting for {directory}")
            collect(
                model,
                config,
                samples,
                directory,
                checkpoint,
                config["checkpoint_epoch"],
            )
            del model
        data = read_cache(path, samples, checkpoint)
        if rebuild or len(directories) == 1 or not (directory / "panels.pdf").exists():
            render(samples, [data], directory, preview=preview)
        runs.append(data)
    if len(runs) > 1 or output != directories[0]:
        render(samples, runs, output, preview=preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--preview", action="store_true", help="Render smoke runs")
    parser.add_argument(
        "--rebuild", action="store_true", help="Refresh cached predictions on CPU"
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    output = args.output or (
        args.runs[0] if len(args.runs) == 1 else args.runs[0].parent
    )
    compare_runs(args.runs, output, rebuild=args.rebuild, preview=args.preview)
