# SPDX-License-Identifier: Apache-2.0
"""S3 matched transmission pilots and the evaluation-to-population intervention."""

from dataclasses import replace

import numpy as np

from .agent_pilot import stream
from .core.agents import Population, candidate_pairs, encounter, reproduce
from .models.kirkpatrick import from_marginals, step

PAIRING = {
    "both_off": (False, False),
    "exposure_only": (True, False),
    "evaluation_only": (False, True),
    "reciprocal": (True, True),
}
ARMS = ("neutral", "ecology", "ecology_shuffled", "preference_trait", *PAIRING)


def initial_frequency(config, world):
    return config.initial_marker_frequency if world % 2 == 0 else 1 - config.initial_marker_frequency


def pairing_generation(config, population, generation, world, feedback, evaluation_enabled):
    n = population.size
    draws = stream(config.seed, 13, world, generation, 0).random((config.encounters, 5, n))
    candidate_rng = stream(config.seed, 13, world, generation, 1)
    rows, accepted, weights, opportunity = [], [], [], []
    learning_exposure = []
    for observation, action, resource, context, panel in draws:
        candidates = candidate_pairs(n, candidate_rng)
        markers = population.marker[candidates]
        panel_marker = markers if feedback else (panel < initial_frequency(config, world))
        # The same exogenous patch draws and candidate indices apply across paired arms.
        yields = np.where(context < 0.5, 0.75, 0.35)
        result = encounter(population, markers, yields, observation, action, resource, 0.05, 0,
                           config.evaluation_weight if evaluation_enabled else 0, 0.3)
        pairs = np.column_stack((np.arange(n), candidates))
        accepted.append(pairs[result.accepted])
        weights.append(1 + result.reward[result.accepted])
        rows.append(result)
        opportunity.append(markers)
        cue_for_learning = np.bitwise_xor(panel_marker, observation < 0.05)
        learning_exposure.append(panel_marker)
        updated = population.expectation + config.learning_rate * (cue_for_learning - population.expectation)
        population = replace(population, expectation=updated)
    pairs = np.concatenate(accepted)
    offspring = reproduce(population, config.mutation_rate, 0.5,
                          stream(config.seed, 13, world, generation, 2),
                          pairs=pairs, weights=np.concatenate(weights))
    return offspring.population, {
        "encounter_marker_frequency": float(np.mean(opportunity)),
        "learning_panel_frequency": float(np.mean(learning_exposure)),
        "mean_probe_contrast": float(np.mean(2 * population.sensitivity * (2 * population.expectation - 1))),
        "accept_rate": float(len(pairs) / (n * config.encounters)),
        "candidate_marker_accepted": float(population.marker[pairs[:, 1]].mean()),
        "transmitted_parent_marker": float(population.marker[offspring.parent].mean()),
        "resource_per_encounter": float(np.mean([row.reward for row in rows])),
        "accepted_encounters": len(pairs),
    }


def transmission_world(config, world, arm):
    initial = initial_frequency(config, world)
    size = config.agents
    n_ones = round(size * initial)
    marker = stream(config.seed, 13, world, 1000).permutation(
        np.repeat(np.array([0, 1], dtype=np.uint8), [size - n_ones, n_ones]))
    population = Population(marker, np.full(size, 0.5), np.full(size, 0.8))
    haplotypes = from_marginals(n_ones / size, 0.55)
    for generation in range(config.generations):
        # Half of the independent environments reverse viability at mid-run.
        context = -1 if (world // 2) % 2 and generation >= config.generations // 2 else 1
        rng = stream(config.seed, 13, world, generation, 2)
        preference = None
        linkage = None
        if arm == "preference_trait":
            p = float(haplotypes[2:].sum())
            preference = float(haplotypes[1::2].sum())
            linkage = float(haplotypes[3] - p * preference)
            probability = step(haplotypes, config.viability_cost, config.mate_preference,
                               config.recombination)
            mu = config.mutation_rate
            # The finite-population extension uses the same symmetric trait mutation.
            probability = (1 - mu) * probability + mu * probability[[2, 3, 0, 1]]
            haplotypes = rng.multinomial(size, probability / probability.sum()) / size
            next_p = float(haplotypes[2:].sum())
            extra = {}
        else:
            p = float(population.marker.mean())
            if arm in PAIRING:
                next_population, extra = pairing_generation(config, population, generation, world, *PAIRING[arm])
            else:
                weights = None
                if arm != "neutral":
                    label = population.marker if arm == "ecology" else stream(
                        config.seed, 13, world, generation, 3).permutation(population.marker)
                    weights = np.exp(context * config.ecology_strength * label)
                offspring = reproduce(population, config.mutation_rate, 0.5, rng, weights=weights)
                next_population = offspring.population
                extra = {"transmitted_parent_marker": float(population.marker[offspring.parent].mean())}
            next_p = float(next_population.marker.mean())
            population = next_population
        yield {
            "arm": arm, "world": world, "generation": generation, "ecology_direction": context,
            "p": p, "p_next": next_p, "phenotype_variance": p * (1 - p),
            "diversity": 2 * p * (1 - p), "preference_frequency": preference, "linkage": linkage,
            **{key: extra.get(key) for key in (
                "encounter_marker_frequency", "learning_panel_frequency", "mean_probe_contrast",
                "accept_rate", "candidate_marker_accepted", "transmitted_parent_marker",
                "resource_per_encounter", "accepted_encounters",
            )},
        }


def trajectory_predictions(config, rows):
    """Fit on discovery worlds and compare one-step and open-loop forecasts."""
    def feature(p, direction, probe, model):
        variance = p * (1 - p)
        ecology = variance * direction
        exposure = variance * (2 * p - 1)
        if model == "ecology":
            return [ecology]
        if model == "frequency_dependent":
            return [ecology, exposure]
        return [ecology, exposure, variance * probe]

    def baseline(p):
        return config.mutation_rate + (1 - 2 * config.mutation_rate) * p

    def forecast(p, direction, probe, model, slopes):
        estimate = baseline(p)
        if model != "neutral":
            estimate += feature(p, direction, probe, model) @ slopes[model]
        return float(np.clip(estimate, 0, 1))

    def rollout_probe(arm, p, initial):
        if arm not in PAIRING:
            return 0.0
        encounter_frequency = p if PAIRING[arm][0] else initial
        mean_cue = 0.05 + 0.9 * encounter_frequency
        memory = (1 - config.learning_rate) ** config.encounters
        mean_expectation = memory * 0.5 + (1 - memory) * mean_cue
        return 1.6 * (2 * mean_expectation - 1)

    for arm in ARMS:
        discovery = [row for row in rows if row["arm"] == arm and row["world"] < config.discovery_worlds]
        test = [row for row in rows if row["arm"] == arm and row["world"] >= config.discovery_worlds]
        model_names = ("neutral", "ecology", "frequency_dependent", "evaluation")
        slopes = {}
        y = [row["p_next"] - baseline(row["p"]) for row in discovery]
        for name in model_names[1:]:
            x = [feature(row["p"], row["ecology_direction"], row["mean_probe_contrast"] or 0, name)
                 for row in discovery]
            slopes[name] = np.linalg.lstsq(x, y, rcond=None)[0]
        for world in range(config.discovery_worlds, config.worlds):
            sequence = [row for row in test if row["world"] == world]
            for model in model_names:
                errors = []
                rollout_errors = []
                rollout = sequence[0]["p"]
                for row in sequence:
                    prediction = forecast(row["p"], row["ecology_direction"],
                                          row["mean_probe_contrast"] or 0, model, slopes)
                    probe = rollout_probe(arm, rollout, initial_frequency(config, world))
                    rollout = forecast(rollout, row["ecology_direction"], probe, model, slopes)
                    errors.append((prediction - row["p_next"]) ** 2)
                    rollout_errors.append((rollout - row["p_next"]) ** 2)
                yield {"generator": arm, "world": world, "forecaster": model,
                       "heldout_one_step_mse": float(np.mean(errors)),
                       "heldout_trajectory_mse": float(np.mean(rollout_errors))}


def reverse_effects(config, rows):
    index = {(row["world"], row["generation"], row["arm"]): row for row in rows if row["arm"] in PAIRING}
    horizons = sorted({0, config.generations // 2 - 1, config.generations - 1})
    for world in range(config.worlds):
        for generation in horizons:
            for loop, on, off in (("population_exposure", "reciprocal", "exposure_only"),
                                  ("fixed_exposure", "evaluation_only", "both_off")):
                treated = index[world, generation, on]
                control = index[world, generation, off]
                sign = 1 if initial_frequency(config, world) > 0.5 else -1
                yield {"world": world, "horizon": generation + 1, "exposure": loop,
                       "initial_marker_direction": sign,
                       "accept_rate_delta": treated["accept_rate"] - control["accept_rate"],
                       "candidate_marker_delta": treated["candidate_marker_accepted"] -
                       control["candidate_marker_accepted"],
                       "parent_marker_delta": treated["transmitted_parent_marker"] -
                       control["transmitted_parent_marker"],
                       "census_delta": treated["p_next"] - control["p_next"],
                       "signed_census_delta": sign * (treated["p_next"] - control["p_next"]),
                       "encounter_delta": treated["encounter_marker_frequency"] -
                       control["encounter_marker_frequency"]}
