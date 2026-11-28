# SPDX-License-Identifier: Apache-2.0
"""Calibrate competing P04 forecasts on a common observation scheme."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .agent_pilot import stream
from .models.kirkpatrick import batch_step
from .reciprocal_worlds import (
    CUE_ERROR, INCENTIVE, MODELS, SENSITIVITY, exposure_probability, mutate_haplotypes,
)

BOUNDS = {
    "ecology": (-1.4, 1.6), "evaluation": (-4.0, 6.0), "rate": (0.0, 0.85),
    "context_gain": (0.0, 0.49), "social_gain": (0.0, 0.49),
    "viability": (0.0, 0.7), "viability_context": (-0.4, 0.4),
    "mate_preference": (1.0, 5.0), "recombination": (0.0, 0.5),
}


@dataclass(frozen=True)
class Fit:
    values: np.ndarray
    loss: float
    evaluations: int
    refinement_status: str


def next_population(p, evaluation, context, ecology, sensitivity):
    """Expected inherited marker under independent candidate and focal draws."""
    viability = np.exp(0.5 * ecology * context)
    signal = sensitivity * SENSITIVITY * (2 * evaluation - 1)
    observe_one = expit(INCENTIVE + signal)
    observe_zero = expit(INCENTIVE - signal)
    accept_one = (1 - CUE_ERROR) * observe_one + CUE_ERROR * observe_zero
    accept_zero = (1 - CUE_ERROR) * observe_zero + CUE_ERROR * observe_one
    effective_ones = p * viability
    focal = effective_ones / ((1 - p) + effective_ones)
    candidate = accept_one * effective_ones / (accept_zero * (1 - p) + accept_one * effective_ones)
    return (focal + candidate) / 2


def forecast(config, model, values, initial, drivers):
    """Forecast open loop using only p/e at time zero and scheduled drivers."""
    parameters = dict(zip(MODELS[model], values))
    p, e = initial.T.copy()
    haplotypes = np.stack(((1 - p) * (1 - e), (1 - p) * e, p * (1 - e), p * e), axis=-1)
    result = np.empty((*drivers.shape[:2], 3))
    for tick, (context, pulse, social) in enumerate(drivers.transpose(1, 2, 0)):
        q = exposure_probability(p, pulse)
        result[:, tick] = np.stack((p, q, e), axis=-1)
        if tick == config.horizon:
            break
        if model == "preference_trait":
            cost = np.clip(parameters["viability"] + parameters["viability_context"] * context, 0, 0.95)
            haplotypes = batch_step(haplotypes, cost, parameters["mate_preference"],
                                    parameters["recombination"])
            haplotypes = mutate_haplotypes(haplotypes, config.mutation_rate)
            p, e = haplotypes[:, 2:].sum(axis=-1), haplotypes[:, 1::2].sum(axis=-1)
            continue
        evaluation = p if model == "frequency_dependent" else e
        transmitted = next_population(p, evaluation, context, parameters["ecology"],
                                      parameters.get("evaluation", 0))
        p = config.mutation_rate + (1 - 2 * config.mutation_rate) * transmitted
        if model in ("reciprocal", "learning_only", "frequency_dependent"):
            target = CUE_ERROR + (1 - 2 * CUE_ERROR) * q
        elif model == "shared_context":
            target = 0.5 + parameters["context_gain"] * context
        elif model == "cultural_learning":
            target = 0.5 + parameters["social_gain"] * social
        else:
            continue
        rate = parameters["rate"]
        e = (1 - rate) * e + rate * target
    return result


def design_grid(config, model):
    names = MODELS[model]
    bounds = np.asarray([BOUNDS[name] for name in names])
    lower, upper = bounds.T
    rng = stream(config.seed, 43, tuple(MODELS).index(model))
    cells = rng.permuted(np.tile(np.arange(config.search_points), (len(names), 1)), axis=1).T
    points = (cells + 0.5) / config.search_points
    candidates = lower + (upper - lower) * points
    candidates[0] = (lower + upper) / 2
    return candidates, tuple(map(tuple, bounds))


def fit_forecast(config, model, discovery, drivers):
    initial = discovery[:, 0, [0, 2]]
    candidates, bounds = design_grid(config, model)
    lower, upper = np.asarray(bounds).T

    def loss(values):
        # Powell's bounded line search can land a fraction of an ulp outside
        # a parameter boundary when converting back from the search direction.
        fit = forecast(config, model, np.clip(values, lower, upper), initial, drivers)
        squared = (fit[:, 1:] - discovery[:, 1:]) ** 2
        return float(np.mean(squared[..., 0]) + config.probe_fit_weight * np.mean(squared[..., 2]))

    losses = [loss(point) for point in candidates]
    index = int(np.argmin(losses))
    fit = minimize(loss, candidates[index], method="Powell", bounds=bounds,
                   options={"maxfev": config.refinement_budget, "xtol": 1e-5, "ftol": 1e-7})
    if fit.fun < losses[index]:
        values, best = np.clip(fit.x, lower, upper), float(fit.fun)
    else:
        values, best = candidates[index], losses[index]
    status = "converged" if fit.success else f"terminated: {fit.message}"
    return Fit(values, best, len(candidates) + fit.nfev, status)
