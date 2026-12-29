"""Shared colors, query selection and coordinate conventions for the M04 plots."""

import json
from dataclasses import dataclass

import numpy as np

from milestone04.overlap_scenes import BLOCK, SINGLES

INK = "#172d43"
MUTED = "#49617a"
GRID = "#dce6eb"
BLUE = "#007398"
ORANGE = "#c65224"
MODELS = ("M04A", "M04B", "M04C")
LABELS = {
    "M03A": "One slot",
    "M03B": "Four slots",
    "M04A": "GRU",
    "M04B": "Overlap",
    "M04C": "Small patches",
    "M04D": "Large encoder",
}

SCALE = np.array([1.0, 0.5])  # Native input pixels to M01 reference pixels.


@dataclass
class Prediction:
    row: dict
    paths: np.ndarray
    token: np.ndarray
    slot: np.ndarray
    stride: int
    scores: np.ndarray | None = None

    def token_distance(self, ids):
        if len(ids) != 2 or min(self.token[ids]) < 0:
            return None
        cells = np.array(divmod(self.token[ids], 512 // self.stride))
        return int(np.ptp(cells, axis=1).max())

    def sources(self, ids):
        """Describe the encoder origins of the actual curves on the chart."""
        if len(ids) == 0:
            return "No start match"
        if len(ids) == 1:
            return f"One query · slot {self.slot[ids[0]]}"
        distance = self.token_distance(ids)
        if distance is None:
            return "Two queries"
        origin = {0: "Same token", 1: "Adjacent"}.get(
            distance, f"{distance} cells apart"
        )
        a, b = self.slot[ids]
        return f"{origin} · slots {a}, {b}"


def displayed_ids(row, rule="fixed"):
    """Show every full match, then fill missing curves from the start assignment."""
    # These are two independent global assignments, so one query can occur in both.
    ids = row[f"strict_{rule}_ids"] + row[f"start_{rule}_ids"]
    return list(dict.fromkeys(i for i in ids if i >= 0))[:2]


def read_scene(root, case, index, columns):
    """Map each column label to its cached replay directory below the data root."""
    first = index // BLOCK * BLOCK
    name = f"{case}_{first:04d}"
    with np.load(root / "inputs" / f"{name}.npz") as data:
        i = np.flatnonzero(data["index"] == index).item()
        image, truth = data["images"][i, 0].copy(), data["truth"][i]
    results = {}
    for label, relative_path in columns.items():
        directory = root / relative_path
        file = directory / "measurements" / f"{name}.json"
        saved = json.loads(file.read_text())
        row = saved["rows"][i]
        with np.load(directory / f"{name}.npz") as data:
            np.testing.assert_array_equal(data["truth"][i], truth)
            if (
                row["index"] != index
                or data["index"][i] != index
                or data["input_sha256"] != saved["input_sha256"]
            ):
                raise ValueError(f"Different input in {file}")
            results[label] = Prediction(
                row,
                data["paths"][i],
                data["token"][i],
                data["slot"][i],
                int(data["stride"]),
                data["scores"][i],
            )
    return image, truth[: 1 if case in SINGLES else 2], results


def projection_axes(truth):
    """Use one ground-truth direction for every model in a row.

    For a crossing use relative motion, even on parallel translated tracks.
    For equal displacements (different speeds), use the common chord.
    """
    movement = (truth[:, -1] - truth[:, 0]) * SCALE
    direction = movement[-1] - movement[0]
    if np.linalg.norm(direction) < 1e-4:
        direction = movement[0]
    if np.linalg.norm(direction) < 1e-4:
        direction = np.array([1.0, 0.0])
    unit = direction / np.linalg.norm(direction)
    origin = truth[:, 0].mean(axis=0)
    return origin, unit


def projection(truth):
    origin, unit = projection_axes(truth)

    def project(paths):
        return ((paths - origin) * SCALE) @ unit

    return project
