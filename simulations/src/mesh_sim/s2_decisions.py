# SPDX-License-Identifier: Apache-2.0
"""S2 held-out behavioral predictions and paired evaluation interventions."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .agent_pilot import stream
from .core.agents import evaluate


def fit_logit(x, y):
    """Fit both specifications with the same small ridge penalty."""
    def objective(beta):
        eta = x @ beta
        penalty = 1e-4 * beta
        penalty[0] = 0
        value = np.mean(np.logaddexp(0, eta) - y * eta) + 0.5 * (beta @ penalty)
        gradient = x.T @ (expit(eta) - y) / len(y) + penalty
        return value, gradient

    fitted = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS",
                      options={"gtol": 1e-8})
    if not fitted.success and np.linalg.norm(fitted.jac, np.inf) > 1e-6:
        raise ValueError(f"behavior fit failed: {fitted.message}")
    return fitted.x


def decision_world(config, world, generator):
    size = config.agents * config.encounters
    rng = stream(config.seed, 12, world)
    cue = rng.integers(0, 2, size)
    context = rng.integers(0, 2, size)
    expectation = rng.uniform(0, 1, size)
    incentive = rng.normal(0, 0.6, size)
    sensitivity = rng.uniform(0, 1, size)
    if generator == "redundant_score":
        sensitivity.fill(0.55)
    evaluation = evaluate(cue, expectation, sensitivity)
    probe = evaluation + rng.normal(0, 0.04, size)
    congruence = evaluate(cue, expectation, np.ones(size))
    baseline = np.column_stack((np.ones(size), cue, context, expectation, incentive, congruence))
    augmented = np.column_stack((baseline, probe))
    exogenous = -0.35 + 0.4 * cue - 0.25 * context + incentive
    channel = 0 if generator == "incentives_only" else config.evaluation_weight
    probability = expit(exogenous + channel * evaluation)
    draw = rng.random(size)
    actual = draw < probability
    frozen = draw < expit(exogenous)
    shuffled = draw < expit(exogenous + channel * rng.permutation(evaluation))
    return baseline, augmented, actual.astype(float), frozen, shuffled


def scores(x, beta, actual):
    eta = x @ beta
    probability = expit(eta)
    return (float(np.mean(np.logaddexp(0, eta) - actual * eta)),
            float(np.mean((probability - actual) ** 2)),
            float(np.mean(probability - actual)))


def behavior_study(config):
    observations = []
    results = []
    for generator in ("incentives_only", "redundant_score", "variable_evaluation"):
        trials = [decision_world(config, world, generator) for world in range(config.worlds)]
        train = trials[:config.discovery_worlds]
        y = np.concatenate([trial[2] for trial in train])
        recognition = fit_logit(np.concatenate([trial[0] for trial in train]), y)
        measured_affect = fit_logit(np.concatenate([trial[1] for trial in train]), y)
        for world, (base, augmented, actual, frozen, shuffled) in enumerate(trials):
            observations.append((generator, world, augmented, actual, frozen, shuffled))
            if world < config.discovery_worlds:
                continue
            a, a_brier, a_calibration = scores(base, recognition, actual)
            b, b_brier, b_calibration = scores(augmented, measured_affect, actual)
            results.append({"generator": generator, "world": world,
                   "recognition_log_loss": a, "augmented_log_loss": b, "paired_gain": a - b,
                   "recognition_brier": a_brier, "augmented_brier": b_brier,
                   "recognition_signed_calibration_error": a_calibration,
                   "augmented_signed_calibration_error": b_calibration,
                   "frozen_action_change_rate": float(np.mean(actual != frozen)),
                   "shuffled_action_change_rate": float(np.mean(actual != shuffled))})
    return results, decision_rows(observations, config.discovery_worlds)


def decision_rows(observations, discovery_worlds):
    for generator, world, predictors, actual, frozen, shuffled in observations:
        for index, (_, cue, context, expectation, incentive, congruence, probe) in enumerate(predictors):
            yield {"generator": generator, "world": world, "encounter": index,
                   "split": "discovery" if world < discovery_worlds else "heldout",
                   "cue": int(cue), "context": int(context), "expectation": expectation,
                   "incentive": incentive, "cue_expectation_congruence": congruence,
                   "evaluation_probe": probe, "action": int(actual[index]),
                   "action_frozen": int(frozen[index]), "action_shuffled": int(shuffled[index])}
