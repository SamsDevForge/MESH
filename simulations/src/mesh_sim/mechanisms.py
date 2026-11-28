# SPDX-License-Identifier: Apache-2.0
"""Reproducible S1–S3 pilot bundle and directional P04 intervention."""

from dataclasses import asdict, dataclass
from importlib import metadata
import platform
from time import perf_counter
import tomllib

import numpy as np
from scipy.stats import t as student_t

from .models.kirkpatrick import from_marginals, step, trait_equilibrium
from .models.mesh_r1 import finite
from .s1_learning import learning_rows
from .s2_decisions import behavior_study
from .s3_transmission import ARMS, reverse_effects, trajectory_predictions, transmission_world
from .study import checksum, source_metadata, write_csv, write_json


@dataclass(frozen=True)
class Mechanisms:
    seed: int
    worlds: int
    discovery_worlds: int
    agents: int
    generations: int
    encounters: int
    mutation_rate: float
    learning_rate: float
    initial_marker_frequency: float
    evaluation_weight: float
    ecology_strength: float
    viability_cost: float
    mate_preference: float
    recombination: float

    def __post_init__(self):
        counts = (self.seed, self.worlds, self.discovery_worlds, self.agents, self.generations,
                  self.encounters)
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("seed and counts must be nonnegative integers")
        if not 4 <= self.discovery_worlds <= self.worlds - 4:
            raise ValueError("use at least four independent worlds in each split")
        if self.agents < 4 or self.generations < 2 or self.encounters < 1:
            raise ValueError("use at least four agents, two generations, and one encounter")
        intervals = ((self.mutation_rate, 0, 1), (self.learning_rate, 0, 1),
                     (self.evaluation_weight, 0, 12), (self.ecology_strength, 0, 12),
                     (self.recombination, 0, 0.5))
        if any(not finite(value) or not low <= value <= high for value, low, high in intervals):
            raise ValueError("rates, weights, or recombination outside supported range")
        if not finite(self.initial_marker_frequency) or not 0.5 < self.initial_marker_frequency < 1:
            raise ValueError("initial_marker_frequency must be in (0.5, 1)")
        if not finite(self.viability_cost) or not 0 <= self.viability_cost < 1:
            raise ValueError("viability_cost must be in [0, 1)")
        if not finite(self.mate_preference) or not 1 <= self.mate_preference <= 100:
            raise ValueError("mate_preference must be in [1, 100]")


def comparator_checks():
    # Test the publication's equilibrium curve at an interior point, plus a
    # zero-selection linkage decay case whose four frequencies are exact.
    p_star = trait_equilibrium(0.5, 0.4, 3)
    state = from_marginals(p_star, 0.5)
    for _ in range(80):
        state = step(state, 0.4, 3, 0.25)
    linkage = step([0.5, 0, 0, 0.5], 0, 1, 0.5)
    return [
        {"check": "paper_eq2_trait", "expected": 0.625, "observed": float(state[2:].sum())},
        {"check": "paper_eq2_preference", "expected": 0.5, "observed": float(state[1::2].sum())},
        {"check": "random_mating_recombination_T1P1", "expected": 0.375, "observed": float(linkage[0])},
    ]


def summarize(rows, labels, fields):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in labels), []).append(row)
    for label, group in groups.items():
        for field in fields:
            values = np.array([row[field] for row in group])
            mean = float(np.mean(values))
            se = float(values.std(ddof=1) / np.sqrt(len(values)))
            width = float(student_t.ppf(0.975, len(values) - 1) * se)
            yield {**dict(zip(labels, label)), "measure": field, "worlds": len(values), "mean": mean,
                   "mc_se": se, "ci95_low": mean - width, "ci95_high": mean + width}


def paired_forecast_gains(forecast):
    scores = {(row["generator"], row["world"], row["forecaster"]): row for row in forecast}
    for (generator, world, forecaster), baseline in scores.items():
        if forecaster != "frequency_dependent":
            continue
        augmented = scores[generator, world, "evaluation"]
        yield {"generator": generator, "world": world,
               "one_step_gain": baseline["heldout_one_step_mse"] - augmented["heldout_one_step_mse"],
               "trajectory_gain": baseline["heldout_trajectory_mse"] - augmented["heldout_trajectory_mse"]}


def run_mechanisms(path, out):
    start = perf_counter()
    config = Mechanisms(**tomllib.loads(path.read_text(encoding="utf-8")))
    source = source_metadata()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "configuration.json", asdict(config))
    learning = list(learning_rows(config))
    behavior, decisions = behavior_study(config)
    transmission = [row for arm in ARMS for world in range(config.worlds)
                    for row in transmission_world(config, world, arm)]
    forecast = list(trajectory_predictions(config, transmission))
    reverse = list(reverse_effects(config, transmission))
    comparator = comparator_checks()
    for check in comparator:
        check["absolute_error"] = abs(check["observed"] - check["expected"])
    tables = {
        "s1-worlds": learning,
        "s1-summary": summarize(learning, ("arm", "cue_error", "environment"), (
            "sensitivity_end", "common_rearing_probe_change", "payoff_before", "payoff_after",
            "heldout_reward_brier", "heldout_response_mse", "heldout_intercept_mse")),
        "s2-decisions": decisions, "s2-worlds": behavior,
        "s2-summary": summarize(behavior, ("generator",), (
            "recognition_log_loss", "augmented_log_loss", "paired_gain", "recognition_brier",
            "augmented_brier", "recognition_signed_calibration_error", "augmented_signed_calibration_error",
            "frozen_action_change_rate", "shuffled_action_change_rate")),
        "s3-trajectories": transmission, "s3-heldout-forecasts": forecast,
        "s3-summary": summarize(forecast, ("generator", "forecaster"), (
            "heldout_one_step_mse", "heldout_trajectory_mse")),
        "s3-paired-gain": summarize(paired_forecast_gains(forecast), ("generator",),
                                    ("one_step_gain", "trajectory_gain")),
        "exp04.2-directional-worlds": reverse,
        "exp04.2-directional-summary": summarize(reverse, ("exposure", "horizon"), (
            "accept_rate_delta", "candidate_marker_delta", "parent_marker_delta", "census_delta",
            "signed_census_delta", "encounter_delta")),
        "comparator-checks": comparator,
    }
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    failures = []
    if any(check["absolute_error"] > 1e-10 for check in comparator):
        failures.append("Kirkpatrick analytic reference")
    null_behavior = [row for row in behavior if row["generator"] == "incentives_only"]
    if any(row["frozen_action_change_rate"] or row["shuffled_action_change_rate"] for row in null_behavior):
        failures.append("S2 incentives-only intervention")
    if config.evaluation_weight == 0 and any(row["census_delta"] for row in reverse):
        failures.append("zero-weight transmission control")
    write_json(out / "manifest.json", {
        "milestone": 3, "experiments": ["MESH-EXP01.1", "MESH-EXP02.1", "MESH-EXP03.1", "MESH-EXP04.2"],
        "evidence": "exploratory synthetic component checks and directional intervention",
        "source": source, "status": "failed" if failures else "complete", "failures": failures,
        "elapsed_seconds": round(perf_counter() - start, 6), "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in ("mesh-sim", "numpy", "scipy")},
        "sha256": {file.name: checksum(file) for file in sorted(out.iterdir())},
    })
    if failures:
        raise ValueError(f"milestone 3 control failed: {', '.join(failures)}")
