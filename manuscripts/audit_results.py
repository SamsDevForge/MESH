# SPDX-License-Identifier: Apache-2.0
"""Verify published simulation bundles and extract the manuscript results."""

import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

S0 = "9fd64ae62fe5aea7fe363f3a06d52c7001b477d0"
PILOT = "1d770b96293f94a077668dd4efb998082d320f82"
M3 = "4f101ae2c2465b26db00cc3694af8d8d9f81ca6c"
M4 = "e497bcc5364e2c8ec22bfe9a38765b25ba8e0802"
M5 = "92cb3fe99164767bf5b7b3357c14b2f2e6d00b9f"
RUNS = {
    "s0-smoke": S0, "s0-sweep": S0, "exp04.1-pilot": PILOT, "milestone3": M3,
    "milestone4": M4, "milestone4-budget": M4, "milestone4-weak": M4, "milestone5": M5,
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as source:
        return sha256(source.read()).hexdigest()


def matches(actual, expected, label):
    if not isclose(float(actual), float(expected), rel_tol=1e-11, abs_tol=1e-12):
        raise ValueError(f"{label} changed: got {actual}, expected {expected}")


def check_files(root, mapping):
    for name, expected in mapping.items():
        if Path(name).name != name or sha(root / name) != expected:
            raise ValueError(f"checksum mismatch: {root / name}")


def audit_bundle(root, revision):
    manifest = load_json(root / "manifest.json")
    source = manifest["source"]
    if manifest["status"] != "complete" or manifest["failures"] or source["dirty"] is not False:
        raise ValueError(f"incomplete or dirty run: {root}")
    if source["revision"] != revision:
        raise ValueError(f"wrong source revision: {root}")
    hashes = manifest["sha256"]
    check_files(root, hashes)
    if (root / "figures" / "manifest.json").is_file():
        figures = root / "figures"
        figure_hashes = load_json(figures / "manifest.json")["sha256"]
        check_files(figures, figure_hashes)
        hashes = {**hashes, **{f"figures/{name}": digest for name, digest in figure_hashes.items()}}
    return {"source_commit": revision, "python": manifest["python"], "versions": manifest["versions"],
            "sha256": hashes}


def table(root, name, **filters):
    with (root / f"{name}.csv").open(newline="", encoding="utf-8") as source:
        return [row for row in csv.DictReader(source)
                if all(row[key] == str(expected) for key, expected in filters.items())]


def row(root, name, **filters):
    results = table(root, name, **filters)
    if len(results) != 1:
        raise ValueError(f"expected one row for {name} with {filters}, found {len(results)}")
    return results[0]


def values(record, *keys):
    return {key: float(record[key]) for key in keys}


def summarize(bundles):
    smoke, sweep = bundles["s0-smoke"], bundles["s0-sweep"]
    first = row(smoke, "trajectories", case="uncoupled", t=1)
    matches(first["p"], 0.275, "uncoupled population step")
    matches(first["e"], 0.65, "uncoupled evaluation step")
    grid = table(sweep, "stability-sensitivity")
    if any(record["stability"] != record["analytic_stability"] for record in grid):
        raise ValueError("sweep stability classifications disagree")
    mathematical = {"grid_rows": len(grid), "max_spectral_error": max(float(r["spectrum_error"]) for r in grid)}

    pilot = bundles["exp04.1-pilot"]
    exposure = {}
    for phase in ("post", "washout"):
        for learning in ("enabled", "frozen"):
            data = table(pilot, "paired-effects", learning=learning, phase=phase)
            result = row(pilot, "pilot-summary", learning=learning, phase=phase)
            matches(mean(float(r["paired_difference"]) for r in data), result["mean"], "exposure mean")
            exposure[f"{learning}_{phase}"] = values(result, "blocks", "mean", "ci95_low", "ci95_high")

    components = {}
    m3 = bundles["milestone3"]
    for generator in ("incentives_only", "redundant_score", "variable_evaluation"):
        data = table(m3, "s2-worlds", generator=generator)
        result = row(m3, "s2-summary", generator=generator, measure="paired_gain")
        matches(mean(float(r["paired_gain"]) for r in data), result["mean"], "decision gain")
        components[generator] = values(result, "mean", "ci95_low", "ci95_high")
    components["reversal_link"] = values(row(m3, "exp04.2-directional-summary",
                                            exposure="population_exposure", horizon=1,
                                            measure="signed_census_delta"), "mean", "ci95_low", "ci95_high")
    components["trajectory_gain"] = values(row(m3, "s3-paired-gain", generator="reciprocal",
                                                measure="trajectory_gain"), "mean", "ci95_low", "ci95_high")

    comparisons = {}
    for name in ("milestone4", "milestone4-budget", "milestone4-weak"):
        root = bundles[name]
        threshold = load_json(root / "configuration.json")["near_tie_mse"]
        world_scores = table(root, "world-scores")
        settings = load_json(root / "configuration.json")
        comparison = {"settings": settings, "measurement_profiles": {}}
        for noise in settings["probe_noise"]:
            profile = {}
            for generator in ("reciprocal", "shared_context", "preference_trait"):
                worlds = {}
                for r in world_scores:
                    if r["noise"] == str(noise) and r["generator"] == generator:
                        worlds.setdefault((r["family"], r["world"]), {})[r["candidate"]] = float(r["census_mse"])
                sole = sum(all(loss > candidates["reciprocal"] + threshold
                               for candidate, loss in candidates.items() if candidate != "reciprocal")
                           for candidates in worlds.values())
                expected = row(root, "recovery", noise=noise, generator=generator,
                               family="pooled", candidate="reciprocal")
                matches(sole, expected["sole_wins"], "sole recovery count")
                profile[generator] = {"worlds": len(worlds), "sole_wins": sole}
                if generator == "reciprocal":
                    gain = row(root, "paired-gains", noise=noise, generator=generator,
                               family="pooled", rival="frequency_dependent")
                    matches(mean(w["frequency_dependent"] - w["reciprocal"] for w in worlds.values()),
                            gain["mean_reciprocal_gain"], "flagship paired gain")
                    profile["gain_over_frequency"] = values(gain, "mean_reciprocal_gain", "ci95_low", "ci95_high")
            comparison["measurement_profiles"][str(noise)] = profile
        comparisons[name] = comparison

    m5 = bundles["milestone5"]
    lag = {}
    for regime, rate in (("positive", 0.08), ("positive", 0.45), ("strong_positive", 0.45)):
        record = row(m5, "lag-cases", initial=0.5, delay=4, duration=24, history="divergent",
                     regime=regime, learning_rate=rate)
        lag[f"{regime}_{rate}"] = {"settling": int(record["settled_long"]) if record["settled_long"] else None,
                                   "gap": float(record["end_gap"]),
                                   "distinct_stable_branches": record["different_stable_branches"] == "True"}
    lineage = {}
    for regime in ("benefit", "neutral", "cost"):
        result = row(m5, "lineage-rmst-contrasts", regime=regime, contrast="feedback_minus_ecology_only")
        populations = {(r["world"], r["arm"]): int(r["last_generation"]) for r in
                       table(m5, "lineage-outcomes", regime=regime)}
        delta = [last - populations[world, "ecology_only"] for (world, arm), last in populations.items()
                 if arm == "feedback"]
        matches(mean(delta), result["rmst_difference"], "paired restricted mean survival")
        lineage[regime] = values(result, "worlds", "rmst_difference", "ci95_low", "ci95_high")

    paths = table(m5, "perception-paths")
    for record in paths:
        expected = all(float(record[f"{metric}_lower"]) > float(record["threshold"])
                       for metric in ("rise", "dip", "recovery"))
        if expected != (record["joint_valley"] == "True"):
            raise ValueError("perception joint criterion changed")
    perception = {"threshold": float(paths[0]["threshold"]), "qualified": {}, "figure_paths": {},
                  "appraisal_vs_mismatch": {}}
    for context in (0, 1):
        scores = table(m5, "perception-heldout-loss", context=context)
        gain = row(m5, "perception-appraisal", context=context, baseline="mismatch")
        actual = {arm: mean(float(r["heldout_log_loss"]) for r in scores if r["model"] == arm)
                  for arm in ("mismatch", "appraisal")}
        matches(actual["mismatch"] - actual["appraisal"], gain["mean_appraisal_gain"], "appraisal gain")
        perception["appraisal_vs_mismatch"][str(context)] = values(
            gain, "mean_appraisal_gain", "ci95_low", "ci95_high")
        for model in ("monotonic", "mismatch", "appraisal"):
            selected = [r for r in paths if r["model"] == model and r["context"] == str(context)]
            perception["qualified"][f"{model}_{context}"] = [
                r["path"] for r in selected if r["joint_valley"] == "True"]
            if model != "monotonic":
                for record in selected:
                    if record["path"] in ("factorial_2143", "resemblance_only_2"):
                        columns = [f"{name}{i}" for name in ("x", "d", "affinity") for i in range(1, 5)]
                        perception["figure_paths"][f'{model}_{context}_{record["path"]}'] = values(record, *columns)
    return {"s0": mathematical, "exp04.1": exposure, "components": components, "exp04.2": comparisons,
            "lag": lag, "exp05.1": lineage, "exp06.1": perception}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/local"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bundles = {name: args.root / f"{name}-published" for name in RUNS}
    audit = {name: audit_bundle(bundles[name], commit) for name, commit in RUNS.items()}
    output = {"scope": "exploratory synthetic model results", "runs": audit, "results": summarize(bundles)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(output, sort_keys=True, allow_nan=False, indent=2) + "\n").encode("utf-8"))
    print(f"Verified {len(audit)} runs and recomputed core estimands: {args.out}")


if __name__ == "__main__":
    main()
