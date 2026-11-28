# SPDX-License-Identifier: Apache-2.0
"""S1 resource-learning and inherited-sensitivity pilot."""

import numpy as np
from scipy.special import expit

from .agent_pilot import stream
from .core.agents import evaluate

ARMS = {
    "random": (False, False),
    "recognition": (False, False),
    "learning": (True, False),
    "inherited": (False, True),
    "learning_inherited": (True, True),
}


def resource_panel(config, rng, cue_error, swap):
    """A patch class determines potential yield. A noisy cue predicts the class."""
    shape = (config.encounters, config.agents)
    patch = rng.integers(0, 2, size=shape)
    cue = np.bitwise_xor(patch, rng.random(shape) < cue_error)
    reward = rng.random(shape) < np.where(patch != swap, 0.85, 0.15)
    return cue, reward, rng.random(shape)


def resource_task(config, panel, associations, sensitivity, learning, random_choice=False):
    cue, reward, action_draw = panel
    belief = associations.copy()
    payoff = np.zeros(config.agents)
    prediction_loss, evaluation_mean = [], []
    agent = np.arange(config.agents)
    for observed, potential, draw in zip(cue, reward, action_draw):
        expected = belief[agent, observed]
        evaluation = evaluate(1, expected, sensitivity)
        probability = 0.5 if random_choice else expit(config.evaluation_weight * evaluation)
        accepted = draw < probability
        payoff += accepted * (potential - 0.4)
        prediction_loss.append(float(np.mean((expected - potential) ** 2)))
        evaluation_mean.append(float(np.mean(evaluation)))
        if learning:
            belief[agent, observed] += config.learning_rate * accepted * (potential - expected)
    return belief, payoff, float(np.mean(prediction_loss)), float(np.mean(evaluation_mean))


def learning_rows(config):
    for world in range(config.worlds):
        for scenario, cue_error in enumerate((0.05, 0.5)):
            for changing in (False, True):
                environments = [resource_panel(
                    config, stream(config.seed, 11, world, scenario, generation),
                    cue_error, int(changing and generation >= config.generations // 2),
                ) for generation in range(config.generations)]
                rearing = resource_panel(config, stream(config.seed, 11, world, scenario, 10000),
                                         cue_error, int(changing))
                heldout = resource_panel(config, stream(config.seed, 11, world, scenario, 10001),
                                         cue_error, int(changing))
                for arm, (learning, inherited) in ARMS.items():
                    initial = stream(config.seed, 11, world, 10002).choice([0.25, 0.9], config.agents)
                    sensitivity = initial.copy() if inherited else np.full(config.agents, 0.575)
                    starting_mean = float(sensitivity.mean())
                    prior = np.tile([0.3, 0.7] if arm != "random" else [0.5, 0.5],
                                    (config.agents, 1))
                    payoffs = []
                    for generation, panel in enumerate(environments):
                        _, payoff, _, _ = resource_task(config, panel, prior, sensitivity, learning,
                                                        arm == "random")
                        payoffs.append(float(payoff.mean() / config.encounters))
                        if inherited:
                            weights = np.exp(payoff / config.encounters)
                            parents = stream(config.seed, 11, world, generation, 10003).choice(
                                config.agents, config.agents, p=weights / weights.sum())
                            sensitivity = sensitivity[parents]
                    # Reset individual learning at birth and run the same common rearing design.
                    learned, _, _, _ = resource_task(config, rearing, prior, sensitivity, learning,
                                                      arm == "random")
                    _, _, brier, observed = resource_task(config, heldout, learned, sensitivity, False,
                                                          arm == "random")
                    comparison, _, _, _ = resource_task(config, rearing, prior, initial, learning,
                                                         arm == "random")
                    cue_prediction = evaluate(1, learned, sensitivity[:, None])
                    initial_prediction = evaluate(1, comparison, initial[:, None])
                    cue = heldout[0]
                    agent = np.arange(config.agents)
                    reference_response = cue_prediction[agent, cue]
                    # Fit cue means on discovery agents; hold out the remaining agents.
                    half = config.agents // 2
                    fitted = cue_prediction[:half].mean(axis=0)
                    response_error = np.mean((fitted[cue[:, half:]] - reference_response[:, half:]) ** 2)
                    intercept_error = np.mean((fitted.mean() - reference_response[:, half:]) ** 2)
                    yield {"world": world, "arm": arm, "cue_error": cue_error,
                           "environment": "change" if changing else "stable",
                           "sensitivity_start": starting_mean, "sensitivity_end": float(sensitivity.mean()),
                           "common_rearing_probe_change": float(
                               np.diff(cue_prediction - initial_prediction, axis=1).mean()
                           ) if inherited else 0.0,
                           "payoff_before": payoffs[config.generations // 2 - 1],
                           "payoff_after": payoffs[-1],
                           "heldout_reward_brier": brier, "heldout_evaluation_mean": observed,
                           "heldout_response_mse": float(response_error),
                           "heldout_intercept_mse": float(intercept_error)}
