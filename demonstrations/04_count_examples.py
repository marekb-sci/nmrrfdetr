"""Revisit the selected peak pairs with the original panel predictions."""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfPages

from demonstrations.m04_pair_plots import Prediction, displayed_ids
from milestone02.evaluation import pairwise_cost
from milestone03.metrics import SCORE, TOLERANCES
from milestone04.count_results import write_rows
from milestone04.overlap_metrics import match
from milestone04.panels import CACHE, panel_samples, prediction, read_cache
from milestone04.peak_counts import MODELS, VIEWS

PAGES = (
    (
        "Where J shows a second peak",
        [
            ("late", 10, "Late split"),
            ("random", 171, "One peak\nstays still"),
            ("random", 215, "Unequal\ndistances"),
            ("late", 0, "Late split"),
        ],
    ),
    (
        "Where the models agree or I and K find more",
        [
            ("early", 0, "Early split"),
            ("early", 1, "Early split"),
            ("late", 1, "Late split"),
            ("late", 144, "Late split"),
        ],
    ),
)
LABELS = {
    "M04I": "M04I    4 × 4   ·   4 slots",
    "M04J": "M04J    8 × 8   ·   4 slots",
    "M04K": "M04K    4 × 4   ·   1 slot",
}


def rematch(data, i, sample, case, cutoff):
    """Keep the original panel drawing rule. Reassign each of the four tests."""
    _, truth, family = sample
    paths, scores = data["paths"][i], data["scores"][i]
    keep = np.flatnonzero(scores >= cutoff)
    row = {"family": family}
    for view in VIEWS:
        window, gate = view.split("_")
        stop = 1 if window == "start" else None
        cost, valid = pairwise_cost(paths[:, :stop], truth[:, :stop], TOLERANCES[gate])
        ids, _ = match(cost, valid, keep)
        row[view] = int((ids >= 0).sum())
        row[view + "_scores"] = " ".join(f"{scores[j]:.6f}" for j in ids if j >= 0)
        if gate == "strict":
            key = "start" if window == "start" else "strict"
            row[key + "_fixed_ids"] = ids.tolist()
    row["strict_fixed"] = row["path_strict"]
    result = Prediction(
        row, paths, data["token"][i], data["slot"][i], int(data["stride"]), scores
    )
    if cutoff == SCORE:
        original = prediction(data, i, sample, case, "scored")
        if displayed_ids(row) != displayed_ids(original.row):
            raise ValueError("The original panel used different curves")
    return result


def titles(prediction, ids):
    row = prediction.row
    counts = f"{row['start_strict']}  /  {row['path_loose']}  /  {row['path_strict']}"
    scores = "   ".join(f"{prediction.scores[j]:.4f}" for j in ids)
    return counts, scores or "No curve"


def render(directories, output):
    samples = panel_samples()
    runs = {}
    for directory in directories:
        data = read_cache(directory / CACHE, samples, directory / "last.pt")
        runs[str(data["model"])] = data
    if set(runs) != set(MODELS):
        raise ValueError("Supply the M04I, M04J and M04K run directories")
    plots = import_module("demonstrations.04_overlap_panels")
    output.mkdir(exist_ok=True, parents=True)
    measurements = []
    with rc_context({"pdf.fonttype": 42}), PdfPages(output / "examples.pdf") as pdf:
        for cutoff in (SCORE, 0.35, 0.0):
            condition = f"Score ≥ {cutoff:.2f}" if cutoff else "All 256 queries"
            for title, rows in PAGES:
                scenes = {}
                for case, index, _ in rows:
                    key = case, index
                    i = list(samples).index(key)
                    image, truth, _ = samples[key]
                    results = {}
                    for model in MODELS:
                        result = rematch(runs[model], i, samples[key], case, cutoff)
                        results[model] = result
                        measurements.append(
                            {
                                "model": model,
                                "case": case,
                                "index": index,
                                "cutoff": cutoff,
                                "displayed": len(displayed_ids(result.row)),
                                **{
                                    k: v
                                    for k, v in result.row.items()
                                    if "_fixed" not in k
                                },
                            }
                        )
                    scenes[key] = image[0], truth[:2], results
                fig = plots.figure(
                    None,
                    list(LABELS.values()),
                    rows,
                    title,
                    "Counts at left    Strict starts  /  Loose paths  /  Strict paths       "
                    "Scores at right follow the blue and orange curves. All models use stride 4.",
                    f"{condition}    ·    {pdf.get_pagecount() + 1} of 6",
                    samples=scenes,
                    track_titles=titles,
                    footer="Curves follow strict path matches, then strict start matches. "
                    "Each count uses a separate assignment. Paths must pass on both axes at all six times.",
                )
                pdf.savefig(fig, dpi=180)
                if pdf.get_pagecount() == 1:
                    fig.savefig(output / "examples.png", dpi=150)
                plots.plt.close(fig)
    write_rows(output / "examples.csv", measurements)
    print(output / "examples.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.directories, args.output)
