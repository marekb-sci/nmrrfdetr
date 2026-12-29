"""Bundle the M04 counts for local exploration without a server or model files."""

import argparse
import csv
import json
from pathlib import Path

from milestone04.count_results import FAMILIES
from milestone04.peak_counts import CUTOFFS, MODELS, VIEWS


def compact(row):
    """Keep the per-site denominators and the number of extra outputs distinct."""
    data = {
        key: int(row[key] or 0)
        for key in ("sites", "zero", "one", "two", "misses", "extras")
    }
    data["duplicates"] = int(row.get("extra_sites", row.get("sites_with_extras")) or 0)
    if row.get("both_bends"):
        data["bends"] = int(row["both_bends"])
    if row.get("motion_half"):
        data["motion"] = int(row["motion_half"])
    return data


def collect(directory):
    results = {}
    for source in ("sites", "ordinary"):
        with (directory / f"{source}.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["model"] not in MODELS:
                    continue
                if source == "sites":
                    family, case = row["subset"], row["case"]
                    if family not in FAMILIES:
                        continue
                else:
                    family = {
                        "calibration": "all",
                        "pooled": "all",
                        "test": "quadratic",
                        "shifted": "sine",
                    }[row["split"]]
                    case = (
                        "calibration" if row["split"] == "calibration" else row["group"]
                    )
                key = "/".join([case, family, row["view"], row["model"]])
                series = results.setdefault(key, [None] * len(CUTOFFS))
                i = CUTOFFS.index(float(row["cutoff"]))
                if series[i] is not None:
                    raise ValueError(f"Duplicated measurement for {key}")
                series[i] = compact(row)
    for key, series in results.items():
        if None in series or len({r["sites"] for r in series}) != 1:
            raise ValueError(f"Check score grid and denominators for {key}")
    for key in list(results):
        case, family, _, _ = key.split("/")
        for view in VIEWS:
            for model in MODELS:
                if f"{case}/{family}/{view}/{model}" not in results:
                    raise ValueError(
                        f"Incomplete data for {case} {family} {view} {model}"
                    )
    return {"steps": CUTOFFS, "models": MODELS, "rows": results}


def render(directory):
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(collect(directory), separators=(",", ":"), allow_nan=False)
    target = directory / "index.html"
    target.write_text(template.replace("/*DATA*/", data))
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
