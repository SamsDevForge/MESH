# SPDX-License-Identifier: Apache-2.0
"""Recompute selected pre-submission stress checks from the archived world scores."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from audit_results import M4, audit_bundle

RUNS = ("milestone4", "milestone4-budget", "milestone4-weak")
GENERATORS = ("reciprocal", "shared_context", "preference_trait")
MARGINS = (0.0, 0.0001, 0.001)


def review(root):
    for name in RUNS:
        directory = root / f"{name}-published"
        audit_bundle(directory, M4)
        worlds = {}
        with (directory / "world-scores.csv").open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                if float(row["noise"]) == 0.015 and row["generator"] in GENERATORS:
                    key = (row["generator"], row["family"], row["world"])
                    worlds.setdefault(key, {})[row["candidate"]] = float(row["census_mse"])
        for generator in GENERATORS:
            for leave_out in (False, True):
                groups = {}
                for (truth, family, _), scores in worlds.items():
                    if truth == generator and (not leave_out or family != "mixed_history"):
                        groups.setdefault(family, []).append(scores)
                rows = [row for family in groups.values() for row in family]
                gaps = np.array([min(loss for model, loss in scores.items() if model != "reciprocal")
                                 - scores["reciprocal"] for scores in rows])
                differences = {family: np.array([row["frequency_dependent"] - row["reciprocal"]
                                                 for row in family_scores])
                               for family, family_scores in groups.items()}
                draws = np.zeros(5000)
                rng = np.random.default_rng(6104)
                for group in differences.values():
                    draws += rng.choice(group, size=(len(draws), len(group)), replace=True).sum(axis=1)
                lower, upper = np.quantile(draws / len(rows), [0.025, 0.975])
                yield {
                    "run": name, "generator": generator, "worlds": len(rows),
                    "omit_mixed_history": leave_out,
                    **{f"sole_wins_margin_{margin:g}": int(np.sum(gaps > margin)) for margin in MARGINS},
                    "mean_gain_over_frequency": float(np.mean(np.concatenate(list(differences.values())))),
                    "ci95_low": lower, "ci95_high": upper,
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/local"))
    args = parser.parse_args()
    rows = iter(review(args.root))
    first = next(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=first.keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)
