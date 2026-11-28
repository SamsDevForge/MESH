# SPDX-License-Identifier: Apache-2.0
"""Matched interventions and independent finite-population generators for P04."""

from dataclasses import dataclass

import numpy as np

from .agent_pilot import stream
from .core.agents import Population, candidate_pairs, encounter, reproduce
from .models.kirkpatrick import from_marginals, step

MODELS = {
    "uncoupled": ("ecology",),
    "learning_only": ("ecology", "rate"),
    "fixed_evaluation": ("ecology", "evaluation"),
    "frequency_dependent": ("ecology", "evaluation", "rate"),
    "shared_context": ("ecology", "rate", "context_gain"),
    "cultural_learning": ("ecology", "evaluation", "rate", "social_gain"),
    "preference_trait": ("viability", "viability_context", "mate_preference", "recombination"),
    "reciprocal": ("ecology", "evaluation", "rate"),
}

GENERATOR_PARAMETERS = {
    "ecology": 0.58, "rate": 0.34, "context_gain": 0.40,
    "social_gain": 0.43, "viability": 0.21, "viability_context": 0.16,
    "mate_preference": 2.7, "recombination": 0.22,
}
CUE_ERROR = 0.05
SENSITIVITY = 0.8
INCENTIVE = 0.25
DISCOVERY = ("ambient", "mild_context", "mild_exposure", "mild_social")
TEST = ("new_ambient", "context_reversal", "exposure_pulse", "social_pulse", "mixed_history")


@dataclass(frozen=True)
class Design:
    split: str
    family: str
    world: int
    seed_key: tuple[int, int, int]
    initial_population: float
    initial_evaluation: float
    drivers: np.ndarray


def make_designs(config):
    designs = []
    for split_index, families in enumerate((DISCOVERY, TEST)):
        count = config.test_worlds_per_family if split_index else config.discovery_worlds_per_family
        for family_index, family in enumerate(families):
            for world in range(count):
                key = (split_index, family_index, world)
                rng = stream(config.seed, 40, *key)
                p0, e0 = rng.uniform(0.30, 0.70, 2)
                direction = 1 if world % 2 == 0 else -1
                drivers = np.zeros((config.horizon + 1, 3))
                drivers[:, 0] = rng.uniform(-0.16, 0.16, len(drivers))
                mid = config.horizon // 2
                stop = max(1, config.horizon // 4)
                if family == "mild_context":
                    drivers[:mid, 0] += direction * 0.34
                elif family == "mild_exposure":
                    drivers[:mid, 1] = direction * 0.34
                elif family == "mild_social":
                    drivers[:mid, 2] = direction * 0.34
                elif family == "context_reversal":
                    drivers[:mid, 0] = direction * 0.9
                    drivers[mid:, 0] = -direction * 0.9
                elif family == "exposure_pulse":
                    drivers[:stop, 1] = direction * 0.82
                elif family == "social_pulse":
                    drivers[1:1 + stop, 2] = direction * 0.87
                elif family == "mixed_history":
                    p0 = 0.5 + direction * rng.uniform(0.22, 0.32)
                    e0 = 0.5 - direction * rng.uniform(0.25, 0.37)
                    drivers[:stop, 1] = -direction * 0.68
                    drivers[mid:, 0] = direction * 0.72
                    drivers[stop:mid, 2] = direction * 0.81
                designs.append(Design("test" if split_index else "discovery", family, world, key,
                                      float(p0), float(e0), drivers))
    return designs


def exposure_probability(census, pulse):
    """Mix census encounters with a signed proportion of scripted tokens."""
    return (1 - abs(pulse)) * census + np.maximum(pulse, 0)


def mutate_haplotypes(state, rate):
    return (1 - rate) * state + rate * state[..., [2, 3, 0, 1]]


def pairing_offspring(config, marker, preference, context, ecology, evaluation, rng, reproduction):
    size = config.agents
    candidates = np.stack([candidate_pairs(size, rng) for _ in range(config.encounters)])
    focal = np.broadcast_to(np.arange(size), candidates.shape)
    population = Population(marker, preference, np.full(size, SENSITIVITY))
    yields = rng.uniform(0.35, 0.75, candidates.shape)
    result = encounter(population, marker[candidates], yields,
                       rng.random(candidates.shape), rng.random(candidates.shape),
                       rng.random(candidates.shape), CUE_ERROR, 0, evaluation, INCENTIVE)
    a, b = focal[result.accepted], candidates[result.accepted]
    # Finite-generation recruitment retains a random-pair fallback when no
    # pairs were accepted. The configured populations rarely reach that limit.
    if not len(a):
        offspring = reproduce(population, config.mutation_rate, 0.5, reproduction)
        return offspring.population.marker, 0.0, float(marker[offspring.parent].mean())
    pair_ecology = np.exp(0.5 * ecology * context * (marker[a] + marker[b]))
    weights = pair_ecology * (1 + result.reward[result.accepted])
    offspring = reproduce(population, config.mutation_rate, 0.5, reproduction,
                          pairs=np.column_stack((a, b)), weights=weights)
    return offspring.population.marker, float(result.accepted.mean()), float(marker[offspring.parent].mean())


def generate(config, design, model):
    """Return latent population, encounter and probe series, plus process outcomes."""
    initialize = stream(config.seed, 41, *design.seed_key, 0)
    n = config.agents
    size_ones = round(n * design.initial_population)
    marker = initialize.permutation(np.repeat(np.array([0, 1], dtype=np.uint8), [n - size_ones, size_ones]))
    evaluation = np.clip(design.initial_evaluation + initialize.normal(0, 0.05, n), 0, 1)
    haplotypes = initialize.multinomial(
        n, from_marginals(design.initial_population, design.initial_evaluation)) / n
    values = []
    process = []
    for tick, (context, exposure, social) in enumerate(design.drivers):
        if model == "preference_trait":
            p = float(haplotypes[2:].sum())
            e = float(haplotypes[1::2].sum())
        else:
            p, e = float(marker.mean()), float(evaluation.mean())
        q = float(exposure_probability(p, exposure))
        values.append((p, q, e))
        if tick == config.horizon:
            break
        rng = stream(config.seed, 41, *design.seed_key, 1, tick)
        reproduction = stream(config.seed, 41, *design.seed_key, 2, tick)
        learning = stream(config.seed, 41, *design.seed_key, 3, tick)
        params = GENERATOR_PARAMETERS
        if model == "preference_trait":
            cost = np.clip(params["viability"] + params["viability_context"] * context, 0, 0.95)
            offspring = step(haplotypes, cost, params["mate_preference"], params["recombination"])
            offspring = mutate_haplotypes(offspring, config.mutation_rate)
            haplotypes = reproduction.multinomial(n, offspring / offspring.sum()) / n
            process.append((None, None))
            continue
        coupling = config.generator_evaluation if "evaluation" in MODELS[model] else 0
        preference = np.full(n, p) if model == "frequency_dependent" else evaluation
        ecology = 1.05 if model == "shared_context" else params["ecology"]
        marker, accept_rate, parents = pairing_offspring(config, marker, preference, context, ecology,
                                                         coupling, rng, reproduction)
        process.append((accept_rate, parents))
        if model in ("reciprocal", "learning_only", "frequency_dependent"):
            target = CUE_ERROR + (1 - 2 * CUE_ERROR) * q
        elif model == "shared_context":
            target = 0.5 + params["context_gain"] * context
        elif model == "cultural_learning":
            target = 0.5 + params["social_gain"] * social
        else:
            continue
        sample = learning.binomial(config.encounters, target, n) / config.encounters
        evaluation = (1 - params["rate"]) * evaluation + params["rate"] * sample
    return np.asarray(values), process


def observe(config, design, latent, noise):
    """Use the same census, encounter survey and probe readout across rivals."""
    measurements = stream(config.seed, 42, *design.seed_key)
    observed = latent.copy()
    observed[:, 1] = measurements.binomial(config.exposure_sample, latent[:, 1]) / config.exposure_sample
    observed[:, 2] = np.clip(latent[:, 2] + noise * measurements.normal(size=len(latent)), 0, 1)
    return observed
