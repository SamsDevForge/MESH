# SPDX-License-Identifier: Apache-2.0
"""P04 generator-by-forecaster comparison on novel interventions."""

from dataclasses import asdict, dataclass, replace
from importlib import metadata
import platform
from time import perf_counter
import tomllib

import numpy as np

from .agent_pilot import stream
from .models.mesh_r1 import finite
from .reciprocal_fit import BOUNDS, fit_forecast, forecast
from .reciprocal_worlds import MODELS, generate, make_designs, observe
from .study import checksum, source_metadata, write_csv, write_json

TARGETS = ("census", "encounters", "probe")
RESULT_COLUMNS = tuple(f"{target}_mse" for target in TARGETS)


@dataclass(frozen=True)
class Comparison:
    seed: int
    agents: int
    encounters: int
    discovery_worlds_per_family: int
    test_worlds_per_family: int
    horizon: int
    score_horizons: list[int]
    mutation_rate: float
    generator_evaluation: float
    probe_noise: list[float]
    exposure_sample: int
    search_points: int
    refinement_budget: int
    probe_fit_weight: float
    near_tie_mse: float
    bootstrap_draws: int

    def __post_init__(self):
        counts = ((self.seed, 0), (self.agents, 4), (self.encounters, 1),
                  (self.discovery_worlds_per_family, 2), (self.test_worlds_per_family, 2),
                  (self.horizon, 4), (self.exposure_sample, 1), (self.search_points, 2),
                  (self.refinement_budget, 1), (self.bootstrap_draws, 100))
        if any(type(value) is not int or value < minimum for value, minimum in counts):
            raise ValueError("simulation counts must be integers within the protocol limits")
        if (not self.score_horizons
                or any(type(value) is not int or not 1 <= value <= self.horizon for value in self.score_horizons)
                or sorted(set(self.score_horizons)) != self.score_horizons):
            raise ValueError("score_horizons must be increasing within the forecast horizon")
        probability = (self.mutation_rate, *self.probe_noise, self.probe_fit_weight, self.near_tie_mse)
        if (not self.probe_noise or any(not finite(value) or not 0 <= value <= 1 for value in probability)
                or sorted(set(self.probe_noise)) != self.probe_noise):
            raise ValueError("probabilities and weights must be in [0, 1], with increasing probe noise")
        if not finite(self.generator_evaluation) or not -4 <= self.generator_evaluation <= 6:
            raise ValueError("generator_evaluation must be between -4 and 6")


def measure_worlds(config, designs):
    return {model: [generate(config, design, model) for design in designs] for model in MODELS}


def observation_rows(config, designs, worlds):
    for noise in config.probe_noise:
        for generator, histories in worlds.items():
            for design, (latent, process) in zip(designs, histories):
                observed = observe(config, design, latent, noise)
                for tick, ((context, exposure, social), actual, measurement) in enumerate(
                        zip(design.drivers, latent, observed)):
                    acceptance, parent_marker = process[tick] if tick < config.horizon else (None, None)
                    yield {"noise": noise, "generator": generator, "split": design.split,
                           "family": design.family, "world": design.world, "generation": tick,
                           "context": context, "scripted_exposure": exposure, "demonstrator_cue": social,
                           **{f"latent_{key}": value for key, value in zip(TARGETS, actual)},
                           **{f"observed_{key}": value for key, value in zip(TARGETS, measurement)},
                           "acceptance": acceptance, "transmitted_parent_marker": parent_marker}


def compare_worlds(config, designs, worlds):
    discovery = np.array([case.split == "discovery" for case in designs])
    drivers = np.stack([case.drivers for case in designs])
    testing = [case for case in designs if case.split == "test"]
    horizons = config.score_horizons
    fit_rows, prediction_rows, scores = [], [], []
    for noise in config.probe_noise:
        for generator, histories in worlds.items():
            measured = np.stack([observe(config, design, latent, noise)
                                 for design, (latent, _) in zip(designs, histories)])
            train, test = measured[discovery], measured[~discovery]
            observed_initial = test[:, 0, [0, 2]]
            for candidate in MODELS:
                trained = fit_forecast(config, candidate, train, drivers[discovery])
                prediction = forecast(config, candidate, trained.values, observed_initial, drivers[~discovery])
                coefficients = dict(zip(MODELS[candidate], trained.values))
                fit_rows.append({
                    "noise": noise, "generator": generator, "candidate": candidate,
                    "discovery_worlds": len(train), "parameters_fitted": len(trained.values),
                    "discovery_objective": trained.loss, "fit_evaluations": trained.evaluations,
                    "refinement_status": trained.refinement_status,
                    **{name: coefficients.get(name) for name in BOUNDS},
                })
                errors = (prediction[:, horizons] - test[:, horizons]) ** 2
                for design, actual, predicted, loss in zip(testing, test, prediction, errors):
                    identity = {"noise": noise, "generator": generator, "candidate": candidate,
                                "family": design.family, "world": design.world}
                    scores.append({**identity, **dict(zip(RESULT_COLUMNS, np.mean(loss, axis=0)))})
                    for horizon in horizons:
                        prediction_rows.append({
                            **identity, "horizon": horizon,
                            **{f"observed_{key}": value for key, value in zip(TARGETS, actual[horizon])},
                            **{f"predicted_{key}": value for key, value in zip(TARGETS, predicted[horizon])},
                        })
    return fit_rows, prediction_rows, scores


def group_scores(scores):
    groups = {}
    for score in scores:
        for family in (score["family"], "pooled"):
            key = (score["noise"], score["generator"], family)
            worlds = groups.setdefault(key, {})
            world = (score["family"], score["world"])
            worlds.setdefault(world, {})[score["candidate"]] = score
    return groups


def score_matrix(groups):
    for (noise, generator, family), worlds in groups.items():
        for candidate in MODELS:
            rows = [world[candidate] for world in worlds.values()]
            row = {"noise": noise, "generator": generator, "family": family, "candidate": candidate,
                   "worlds": len(rows), "parameters_fitted": len(MODELS[candidate])}
            for column in RESULT_COLUMNS:
                row[column] = float(np.mean([score[column] for score in rows]))
            yield row


def recovery(config, groups):
    """Ties within the practical margin count for each candidate involved."""
    margin = config.near_tie_mse
    for (noise, generator, family), worlds in groups.items():
        near = dict.fromkeys(MODELS, 0)
        strict = dict.fromkeys(MODELS, 0)
        ambiguous = 0
        for world in worlds.values():
            best = min(result["census_mse"] for result in world.values())
            tied = [candidate for candidate, result in world.items() if result["census_mse"] <= best + margin]
            ambiguous += len(tied) > 1
            for candidate in tied:
                near[candidate] += 1
            if len(tied) == 1:
                strict[tied[0]] += 1
        for candidate in MODELS:
            yield {"noise": noise, "generator": generator, "family": family,
                   "candidate": candidate, "worlds": len(worlds),
                   "sole_wins": strict[candidate], "within_margin": near[candidate],
                   "worlds_with_ties": ambiguous}


def lower_upper(draws, strata, rng):
    summed = np.zeros(draws)
    for values in strata.values():
        values = np.asarray(values)
        indices = rng.integers(len(values), size=(draws, len(values)))
        summed += values[indices].sum(axis=1)
    samples = summed / sum(map(len, strata.values()))
    return np.quantile(samples, [0.025, 0.975])


def paired_gains(config, groups):
    margin = config.near_tie_mse
    for group, ((noise, generator, family), worlds) in enumerate(groups.items()):
        for rival_index, rival in enumerate(MODELS):
            if rival == "reciprocal":
                continue
            strata = {}
            for (world_family, _), scores in worlds.items():
                gain = scores[rival]["census_mse"] - scores["reciprocal"]["census_mse"]
                strata.setdefault(world_family, []).append(gain)
            rng = stream(config.seed, 44, group, rival_index)
            lower, upper = lower_upper(config.bootstrap_draws, strata, rng)
            if lower > margin:
                interpretation = "reciprocal lower error"
            elif upper < -margin:
                interpretation = "rival lower error"
            elif lower >= -margin and upper <= margin:
                interpretation = "within practical margin"
            else:
                interpretation = "inconclusive at practical margin"
            yield {"noise": noise, "generator": generator, "family": family, "rival": rival,
                   "worlds": len(worlds), "mean_reciprocal_gain": sum(map(sum, strata.values())) / len(worlds),
                   "ci95_low": lower, "ci95_high": upper, "interpretation": interpretation}


def matched_pulse_rows(config, designs, worlds):
    """Contrast the novel exposure pulse with zero exposure intervention in the same world."""
    for index, design in enumerate(designs):
        if design.family != "exposure_pulse":
            continue
        drivers = design.drivers.copy()
        drivers[:, 1] = 0
        counterfactual = replace(design, drivers=drivers)
        pulse_direction = np.sign(design.drivers[0, 1])
        for generator, histories in worlds.items():
            treated = histories[index][0]
            control, _ = generate(config, counterfactual, generator)
            for tick, difference in enumerate((treated - control) * pulse_direction):
                yield {"generator": generator, "world": design.world, "generation": tick,
                       "pulse_direction": int(pulse_direction),
                       **{f"signed_{key}_change": value for key, value in zip(TARGETS, difference)}}


def pulse_summary(config, pulses):
    groups = {}
    for row in pulses:
        groups.setdefault((row["generator"], row["generation"]), []).append(row)
    for index, ((model, generation), worlds) in enumerate(groups.items()):
        for measure, key in enumerate(TARGETS):
            values = [row[f"signed_{key}_change"] for row in worlds]
            lower, upper = lower_upper(config.bootstrap_draws, {"exposure_pulse": values},
                                       stream(config.seed, 45, index, measure))
            yield {"generator": model, "generation": generation, "measure": key,
                   "worlds": len(values), "mean": float(np.mean(values)),
                   "ci95_low": lower, "ci95_high": upper}


def run_reciprocal(path, out, refinement_budget=None, generator_evaluation=None):
    start = perf_counter()
    config = Comparison(**tomllib.loads(path.read_text(encoding="utf-8")))
    if refinement_budget is not None:
        config = replace(config, refinement_budget=refinement_budget)
    if generator_evaluation is not None:
        config = replace(config, generator_evaluation=generator_evaluation)
    source = source_metadata()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "configuration.json", asdict(config))
    designs = make_designs(config)
    worlds = measure_worlds(config, designs)
    fits, predictions, scores = compare_worlds(config, designs, worlds)
    groups = group_scores(scores)
    matrix = list(score_matrix(groups))
    pulses = list(matched_pulse_rows(config, designs, worlds))
    pulse_statistics = list(pulse_summary(config, pulses))
    tables = {"observations": observation_rows(config, designs, worlds), "fits": fits,
              "predictions": predictions, "world-scores": scores, "score-matrix": matrix,
              "recovery": recovery(config, groups), "paired-gains": paired_gains(config, groups),
              "matched-pulse": pulses, "matched-pulse-summary": pulse_statistics}
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)

    failures = []
    if any(row["signed_census_change"] for row in pulses
           if row["generator"] != "reciprocal" or row["generation"] <= 1 or config.generator_evaluation == 0):
        failures.append("exposure-pulse census invariance or causal timing")
    if any(row["fit_evaluations"] > config.search_points + config.refinement_budget for row in fits):
        failures.append("calibration budget")
    numeric = [row[column] for row in scores for column in RESULT_COLUMNS]
    if not all(np.isfinite(numeric)):
        failures.append("nonfinite scores")
    if not failures:
        from .reciprocal_plots import render
        render(out, matrix, pulse_statistics, config.probe_noise[0])
    write_json(out / "manifest.json", {
        "milestone": 4, "experiment": "MESH-EXP04.2", "prediction": "MESH-H04.2",
        "proposition": "MESH-P04", "evidence": "synthetic model recovery",
        "source": source, "status": "failed" if failures else "complete", "failures": failures,
        "elapsed_seconds": round(perf_counter() - start, 6), "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in ("mesh-sim", "numpy", "scipy", "matplotlib")},
        "sha256": {file.name: checksum(file) for file in sorted(out.iterdir())},
    })
    if failures:
        raise ValueError(f"reciprocal comparison failed checks: {', '.join(failures)}")
