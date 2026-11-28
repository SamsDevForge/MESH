# SPDX-License-Identifier: Apache-2.0
"""S7 frozen task evaluators on independent synthetic stimulus families."""

from itertools import permutations

import numpy as np
from scipy.special import expit

from .agent_pilot import stream
from .s2_decisions import fit_logit

LEVELS = np.array([0.125, 0.375, 0.625, 0.875])
SCORERS = ("monotonic", "mismatch", "appraisal", "illustrative")
CELLS = np.indices((2, 2, 4, 4)).reshape(4, -1).T
RENDERINGS = 18


def make_paths():
    paths = {f"factorial_{''.join(str(i + 1) for i in order)}": list(zip(range(4), order))
             for order in permutations(range(4))}
    for discrepancy in range(4):
        paths[f"resemblance_only_{discrepancy + 1}"] = [(index, discrepancy) for index in range(4)]
    paths["discrepancy_only"] = [(2, index) for index in range(4)]
    paths["constant"] = [(2, 1)] * 4
    return paths


def render_stimuli(rng, x, d, familiar, context, family):
    """Draw geometry, motion and independently measured task compatibility."""
    width, motion_bias = family
    size = len(x)
    visible_shape = x + rng.normal(0, width * (1 - 0.35 * familiar), size)
    velocity = rng.normal(0, 0.4, size)
    direction = rng.choice([-1, 1], size)
    paired_velocity = velocity + direction * d + rng.normal(
        motion_bias, 0.065 * (1 - 0.4 * familiar), size)
    compatibility = rng.uniform(0.12, 0.98, size)
    return visible_shape, abs(velocity - paired_velocity), familiar, context, compatibility


def outcome(rng, geometry_pass_probability, discrepancy, context, compatibility):
    """Ordinary task gates for alignment, motion, and optional replication."""
    geometry = rng.random(len(discrepancy)) < geometry_pass_probability
    motion = rng.random(len(discrepancy)) < 0.97 - 0.73 * discrepancy
    port = rng.random(len(discrepancy)) < compatibility
    return (geometry & motion & ((context == 0) | port)).astype(float)


def design_matrix(rendered, recognition, model):
    shape, mismatch, familiar, context, compatibility = rendered
    category = expit(recognition[0] + recognition[1] * shape)
    predictors = [np.ones(len(shape)), category, familiar, context]
    if model != "monotonic":
        predictors += [mismatch, mismatch * familiar]
    if model == "appraisal":
        predictors.append(context * compatibility)
    return np.column_stack(predictors)


def train_scoring(config, seed, run):
    """Fit recognition on labeled ordinary shapes and evaluation on task outcomes."""
    rng = stream(seed, 70, run)
    size = config.trials
    category = rng.integers(0, 2, size)
    # Ordinary exemplars cluster around two shapes and carry no test-path label.
    x = np.clip(rng.normal(0.28 + 0.44 * category, 0.16, size), 0, 1)
    d = rng.beta(2, 2, size)
    familiar, context = rng.integers(0, 2, (2, size))
    features = render_stimuli(rng, x, d, familiar, context, (0.085, 0))
    reward = outcome(rng, 0.34 + 0.55 * category, d, context, features[-1])
    recognition = fit_logit(np.column_stack((np.ones(size), features[0])), category)
    return recognition, {model: fit_logit(design_matrix(features, recognition, model), reward)
                         for model in SCORERS[:-1]}


def factorial_panel(seed, split, family, rendering):
    style_rng = stream(seed, 71, split, family)
    style = (float(style_rng.uniform(0.065, 0.135)), float(style_rng.uniform(-0.055, 0.055)))
    rng = stream(seed, 72, split, family, rendering)
    context, familiar, i, j = np.repeat(CELLS, RENDERINGS, axis=0).T
    x, d = LEVELS[i], LEVELS[j]
    rendered = render_stimuli(rng, x, d, familiar, context, style)
    # The validation task uses smooth variation in geometric alignment and the
    # same independent motion and replication processes as ordinary training.
    alignment = 0.34 + 0.55 * expit(9 * (x - 0.5))
    return rendered, outcome(rng, alignment, d, context, rendered[-1])


def affinity(rendered, recognition, fits):
    return [expit(design_matrix(rendered, recognition, model) @ fits[model]) - 0.30
            for model in SCORERS[:-1]]


def reference_geometry():
    x, d = LEVELS[CELLS[:, 2]], LEVELS[CELLS[:, 3]]
    return x - 0.9 * expit(14 * (x - 0.65)) * d


def bootstrap_indices(seed, runs, families, count, name):
    rng = stream(seed, 73, name)
    return (rng.integers(runs, size=(count, runs)),
            rng.integers(families, size=(count, families)))


def bootstrap_crossed(values, indices):
    ix, jx = indices
    return values[ix[:, :, None], jx[:, None, :]].mean(axis=(1, 2))


def valley_contrasts(profile):
    return np.stack((profile[..., 1] - profile[..., 0], profile[..., 1] - profile[..., 2],
                     profile[..., 3] - profile[..., 2]), axis=-1)


def validate_paths(surfaces, paths, threshold, indices):
    summaries = []
    for model_index, name in enumerate(SCORERS):
        for context in (0, 1):
            # Average independently balanced familiarity levels before judging each path.
            response = surfaces[:, :, model_index, context].mean(axis=2)
            profiles = np.stack([np.stack([response[..., i, j] for i, j in positions], axis=-1)
                                 for positions in paths.values()], axis=-2)
            contrasts = valley_contrasts(profiles)
            center = contrasts.mean(axis=(0, 1))
            resampled = bootstrap_crossed(contrasts, indices)
            # Simultaneous one-sided bands across every path and all three contrasts.
            width = float(np.quantile(np.max(center - resampled, axis=(1, 2)), 0.95))
            for index, (path, positions) in enumerate(paths.items()):
                estimates = center[index]
                lower = estimates - width
                summaries.append({"model": name, "context": context, "path": path,
                                  "kind": "factorial" if path.startswith("factorial_") else "control",
                                  "threshold": threshold, "rise": estimates[0], "dip": estimates[1],
                                  "recovery": estimates[2], "rise_lower": lower[0], "dip_lower": lower[1],
                                  "recovery_lower": lower[2], "joint_valley": bool(np.all(lower > threshold)),
                                  **{f"x{index + 1}": LEVELS[i] for index, (i, _) in enumerate(positions)},
                                  **{f"d{index + 1}": LEVELS[j] for index, (_, j) in enumerate(positions)},
                                  **{f"affinity{index + 1}": value for index, value in
                                     enumerate(profiles[:, :, index].mean(axis=(0, 1)))}})
    return summaries


def perception_study(config, seed, bootstrap_draws):
    trained = [train_scoring(config, seed, run) for run in range(config.training_runs)]
    calibration = []
    for family in range(config.discovery_families):
        a, _ = factorial_panel(seed, 0, family, 0)
        b, _ = factorial_panel(seed, 0, family, 1)
        for recognition, fits in trained:
            first = affinity(a, recognition, fits)[-1].reshape(len(CELLS), RENDERINGS).mean(axis=1)
            duplicate = affinity(b, recognition, fits)[-1].reshape(len(CELLS), RENDERINGS).mean(axis=1)
            calibration.append(float(np.mean(abs(first - duplicate))))
    threshold = max(0.015, float(np.quantile(calibration, 0.95)))

    shape = (config.training_runs, config.test_families)
    surfaces = np.empty((*shape, len(SCORERS), 2, 2, 4, 4))
    means = np.empty((*shape, 3, 2))
    rows, panels, surface_rows, independence = [], [], [], []
    geometry = reference_geometry()
    contexts = np.repeat(CELLS[:, 0], RENDERINGS)
    for family in range(config.test_families):
        rendered, actual = factorial_panel(seed, 1, family, 0)
        pearson = np.corrcoef(rendered[0], rendered[1])[0, 1]
        independence.append({"family": family, "factorial_cells": len(CELLS), "samples_per_cell": RENDERINGS,
                             "latent_shape_discrepancy_r": float(np.corrcoef(LEVELS[CELLS[:, 2]],
                                                                           LEVELS[CELLS[:, 3]])[0, 1]),
                             "observed_shape_discrepancy_r": float(pearson)})
        stimulus_means = [value.reshape(len(CELLS), RENDERINGS).mean(axis=1) for value in rendered]
        for cell, (context, familiar, i, j) in enumerate(CELLS):
            panels.append({"family": family, "context": context, "familiar": familiar,
                           "resemblance": LEVELS[i], "discrepancy": LEVELS[j],
                           "observed_shape": stimulus_means[0][cell],
                           "observed_discrepancy": stimulus_means[1][cell],
                           "measured_compatibility": stimulus_means[-1][cell],
                           "task_success": actual.reshape(len(CELLS), RENDERINGS).mean(axis=1)[cell]})
        for run, (recognition, fits) in enumerate(trained):
            results = affinity(rendered, recognition, fits)
            cell_means = [value.reshape(len(CELLS), RENDERINGS).mean(axis=1) for value in results]
            surfaces[run, family] = np.asarray([*cell_means, geometry]).reshape(len(SCORERS), 2, 2, 4, 4)
            for index, model in enumerate(SCORERS[:-1]):
                probability = np.clip(results[index] + 0.30, 1e-12, 1 - 1e-12)
                loss = -actual * np.log(probability) - (1 - actual) * np.log1p(-probability)
                for context in (0, 1):
                    value = float(loss[contexts == context].mean())
                    means[run, family, index, context] = value
                    rows.append({"training_run": run, "family": family, "model": model,
                                 "context": context, "heldout_log_loss": value})
            for index, model in enumerate(SCORERS):
                for context, familiar, i, j in CELLS:
                    surface_rows.append({"training_run": run, "family": family, "model": model,
                                         "context": context, "familiar": familiar, "resemblance": LEVELS[i],
                                         "discrepancy": LEVELS[j],
                                         "affinity": surfaces[run, family, index, context, familiar, i, j]})

    indices = bootstrap_indices(seed, *shape, bootstrap_draws, 0)
    paths = validate_paths(surfaces, make_paths(), threshold, indices)
    gains = []
    for context in (0, 1):
        for baseline in (0, 1):
            comparison = means[:, :, baseline, context] - means[:, :, 2, context]
            lower, upper = np.quantile(bootstrap_crossed(comparison, indices), [0.025, 0.975])
            gains.append({"context": context, "baseline": SCORERS[baseline],
                          "mean_appraisal_gain": float(comparison.mean()),
                          "ci95_low": lower, "ci95_high": upper})
    return {
        "perception-calibration": [{"draw": index, "mean_absolute_duplicate_difference": value,
                                    "valley_threshold": threshold} for index, value in enumerate(calibration)],
        "perception-training-fits": [
            {"training_run": run, "model": model,
             "recognition_intercept": recognition[0], "recognition_slope": recognition[1],
             "outcome_coefficients": parameters.tolist()}
            for run, (recognition, fits) in enumerate(trained) for model, parameters in fits.items()
        ],
        "perception-independence": independence,
        "perception-stimuli": panels, "perception-surfaces": surface_rows,
        "perception-paths": paths, "perception-heldout-loss": rows, "perception-appraisal": gains,
    }
