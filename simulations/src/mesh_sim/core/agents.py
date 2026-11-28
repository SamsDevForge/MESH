# SPDX-License-Identifier: Apache-2.0
"""State transitions for abstract haploid agents and binary encounters."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class Population:
    marker: np.ndarray
    expectation: np.ndarray
    sensitivity: np.ndarray

    @property
    def size(self):
        return len(self.marker)


@dataclass(frozen=True)
class Encounter:
    cue: np.ndarray
    discrepancy: np.ndarray
    evaluation: np.ndarray
    probability: np.ndarray
    accepted: np.ndarray
    reward: np.ndarray
    expectation_after: np.ndarray


def evaluate(cue, expectation, sensitivity):
    """Signed congruence with a learned Bernoulli expectation in [-1, 1]."""
    discrepancy = abs(cue - expectation)
    return sensitivity * (1 - 2 * discrepancy)


def encounter(population, marker, yield_probability, observation_draw, action_draw, yield_draw,
              cue_error, learning_rate, evaluation_weight, incentive):
    """Use pre-encounter expectations for all decisions before updating learning."""
    cue = np.bitwise_xor(marker, observation_draw < cue_error)
    discrepancy = abs(cue - population.expectation)
    evaluation = evaluate(cue, population.expectation, population.sensitivity)
    probability = expit(incentive + evaluation_weight * evaluation)
    accepted = action_draw < probability
    reward = accepted & (yield_draw < yield_probability)
    expectation_after = population.expectation + learning_rate * (cue - population.expectation)
    return Encounter(cue, discrepancy, evaluation, probability, accepted, reward, expectation_after)


def candidate_pairs(size, rng):
    """One distinct candidate per focal agent, drawn from the generation snapshot."""
    focal = np.arange(size)
    choices = rng.integers(0, size - 1, size=size)
    return choices + (choices >= focal)


@dataclass(frozen=True)
class Offspring:
    parent: np.ndarray
    pair_event: np.ndarray | None
    mutated: np.ndarray
    population: Population


def reproduce(population, mutation_rate, initial_expectation, rng, *, pairs=None, weights=None):
    """Sample a haploid parent per offspring, with optional pair eligibility."""
    pair_event = None
    if pairs is None:
        if weights is None:
            parent = rng.integers(0, population.size, size=population.size)
        else:
            parent = rng.choice(population.size, size=population.size, p=weights / weights.sum())
    else:
        if len(pairs) == 0:
            raise ValueError("fixed-size pairing reproduction requires an accepted encounter")
        pair_event = rng.choice(len(pairs), size=population.size, p=weights / weights.sum())
        parent = pairs[pair_event, rng.integers(0, 2, size=population.size)]
    mutated = rng.random(population.size) < mutation_rate
    marker = np.bitwise_xor(population.marker[parent], mutated)
    offspring = Population(marker, np.full(population.size, initial_expectation),
                           population.sensitivity[parent])
    return Offspring(parent, pair_event, mutated, offspring)
