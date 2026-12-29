"""Export a standalone, offline viewer of the actual M04 spectra and predictions."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from demonstrations.m04_pair_examples import comparison_pages
from demonstrations.m04_pair_plots import projection_axes
from milestone02.evaluation import pairwise_cost
from milestone03.metrics import SCORE, TOLERANCES
from milestone04.overlap_scenes import ROOT, SINGLES, blocks
from milestone04.peak_counts import assignment

WIDTH = 24  # 24 direct pixels and 48 indirect pixels at native sampling.


def nearest(paths, truth, keep):
    """Show up to two nearby guesses even when neither passes a gate."""
    distance = np.abs((paths[:, None, 0] - truth[None, :, 0]) / [1, 2])
    distance = distance.max(axis=-1).min(axis=1)
    ids = np.argsort(distance, kind="stable")
    return [int(i) for i in ids if keep[i] and distance[i] <= 6][:2]


def count_selections(paths, scores, truth, size):
    """Include the recall cutoff. For a single, show genuine unassigned extras."""
    picks = {}
    for window in ("start", "strict", "loose"):
        stop = 1 if window == "start" else None
        gate = "strict" if window == "start" else window
        cost, valid = pairwise_cost(paths[:, :stop], truth[:, :stop], TOLERANCES[gate])
        for rule, t in (("fixed", SCORE), ("recall", 0.35), ("all", 0)):
            if size == 2 and rule != "recall":
                continue  # These two assignments are in the overlap report already.
            ids, unused = assignment(cost, valid, np.flatnonzero(scores >= t))
            key = f"{window}_{rule}"
            picks[key] = [int(i) for i in ids[:size] if i >= 0]
            if size == 1:
                extra = unused[valid[unused, 0]]
                picks["extra_" + key] = extra[np.argsort(-scores[extra])].tolist()
    return picks


def model_view(data, i, row, truth, *, counts=False):
    paths, scores = data["paths"][i], data["scores"][i]
    selection = {
        key.removesuffix("_ids"): [q for q in values if q >= 0]
        for key, values in row.items()
        if key.endswith("_ids") and key != "proposal_ids"
    }
    selection["near_fixed"] = nearest(paths, truth, scores >= SCORE)
    selection["near_all"] = nearest(paths, truth, np.ones_like(scores, dtype=bool))
    if counts:
        selection.update(count_selections(paths, scores, data["truth"][i], len(truth)))
        selection["near_recall"] = nearest(paths, truth, scores >= 0.35)
    queries = {}
    for q in sorted({q for ids in selection.values() for q in ids}):
        queries[q] = [
            round(float(scores[q]), 4),
            int(data["token"][i, q]),
            int(data["slot"][i, q]),
            paths[q].astype(float).round(3).tolist(),
        ]
    return {"pick": selection, "queries": queries}


def assemble(root, weights, report, *, counts=False):
    models = list(report["models"])
    cases = report["models"][models[0]]["cases"]
    pages = comparison_pages("M04D" in models)
    output = {
        "models": models,
        "counts": counts,
        "scenes": {},
        "pages": [
            {"title": title, "rows": [(k, i) for k, i, _ in rows]}
            for title, _, rows in pages
        ],
    }
    for case, first in blocks(report["backgrounds"]):
        if case not in cases and case != "fixtures":
            continue
        label = f"{case}_{first:04d}"
        items = []
        size = 1 if case in SINGLES else 2
        with np.load(root / "inputs" / f"{label}.npz") as source:
            images, truth = source["images"][:, 0], source["truth"]
            reference = truth[:, :size]
            if case == "summed":
                # The single stationary peak has no direction. Use its moving control.
                with np.load(root / "inputs" / f"late_{first:04d}.npz") as pair:
                    reference = pair["truth"][:, :2]
            for i, index in enumerate(source["index"]):
                targets = truth[i, :size]
                origin, unit = projection_axes(reference[i])
                x, y = np.rint(targets.mean(axis=(0, 1))).astype(int)
                left, top = int(x - WIDTH // 2), int(y - WIDTH)
                crop = images[i, top : top + 2 * WIDTH, left : left + WIDTH]
                intensity = np.rint(127 * crop / np.max(abs(crop))).astype("int8")
                assert intensity.shape == (2 * WIDTH, WIDTH)
                items.append(
                    {
                        "id": int(index),
                        "axis": [origin.tolist(), unit.tolist()],
                        "family": str(source["family"][i]),
                        "origin": [left, top],
                        "width": WIDTH,
                        "image": base64.b64encode(intensity.tobytes()).decode(),
                        "truth": targets.astype(float).round(3).tolist(),
                    }
                )
        for name in models:
            directory = root / weights / name
            saved = json.loads(
                (directory / "measurements" / f"{label}.json").read_text()
            )
            with np.load(directory / f"{label}.npz") as raw:
                data = dict(raw)
            np.testing.assert_array_equal(truth, data["truth"])
            for i, row in enumerate(saved["rows"]):
                assert row["index"] == items[i]["id"]
                items[i][name] = model_view(
                    data, i, row, truth[i, :size], counts=counts
                )
        output["scenes"].setdefault(case, []).extend(items)
    return output


def export(root, directory, *, counts=False):
    report = json.loads((directory / "summary.json").read_text())
    payload = assemble(root, report["weights"], report, counts=counts)
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace(
        "/*DATA*/", json.dumps(payload, separators=(",", ":"), allow_nan=False)
    )
    path = directory / "inspect.html"
    path.write_text(page)
    print(f"Wrote {path} ({path.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--counts", action="store_true", help="Add score 0.35 and single-peak extras"
    )
    args = parser.parse_args()
    export(args.root, args.report or args.root / "last", counts=args.counts)
