"""Compare held-out single and paired runs near each single-channel transition."""

import argparse
import json
from pathlib import Path

RECOVERY_LEVEL = 0.8


def compare(directory):
    comparison = {}
    for head in ("A", "B"):
        flavors = (directory / f"{head}_single", directory / f"{head}_paired")
        runs = [
            json.loads((folder / "run.json").read_text())["config"]
            for folder in flavors
        ]
        if (
            {k: v for k, v in runs[0].items() if k != "paired"}
            != {k: v for k, v in runs[1].items() if k != "paired"}
        ) or [r["paired"] for r in runs] != [False, True]:
            raise ValueError(
                f"{head} comparison requires the same seeds and training settings"
            )
        single, paired = [
            json.loads((folder / "evaluation.json").read_text()) for folder in flavors
        ]
        comparison[head] = {}
        for split in ("test", "shifted"):
            s = [row for row in single["splits"][split] if row["arm"] == "local"]
            p = [row for row in paired["splits"][split] if row["arm"] == "local"]
            # Use neighboring tested separations which first bracket 80% recovery.
            bracket = next(
                (
                    (a["level"], b["level"])
                    for a, b in zip(s, s[1:])
                    if a["cluster_recovery"] < RECOVERY_LEVEL <= b["cluster_recovery"]
                ),
                None,
            )
            comparison[head][split] = {
                "single_transition_bracket_linewidths": bracket,
                "local_levels": [
                    {
                        "separation_linewidths": a["level"],
                        "single_cluster_recovery": a["cluster_recovery"],
                        "paired_cluster_recovery": b["cluster_recovery"],
                        "single_fp_per_spectrum": a["false_positives_per_spectrum"],
                        "paired_fp_per_spectrum": b["false_positives_per_spectrum"],
                    }
                    for a, b in zip(s, p, strict=True)
                ],
            }
    (directory / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compare(parser.parse_args().directory)


if __name__ == "__main__":
    main()
