# SPDX-License-Identifier: Apache-2.0
"""Independent equilibrium, sensitivity and linear stability comparisons."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq, linear_sum_assignment
from scipy.special import expit

from .models.mesh_r1 import Scenario, simulate

ROOT_TOLERANCE = 1e-9
BOUNDARY_TOLERANCE = 1e-7
SENSITIVITY_STEP = 1e-6
PERTURBATION = 1e-7
PERTURBATION_STEPS = 5


def equilibrium_residual(model, p, e):
    return float(max(abs(p - expit(model.u + model.b * e)),
                     abs(e - expit(model.v + model.g * p))))


def equilibria(model):
    """Bracket roots on intervals separated by extrema of the fixed-point residual."""
    def evaluation(p):
        return expit(model.v + model.g * p)

    def mapped(e):
        return expit(model.u + model.b * e)

    def residual(p):
        return mapped(evaluation(p)) - p

    def slope_minus_one(p):
        # Work in log space to avoid saturation and overflow in products.
        e_logit = model.v + model.g * p
        p_logit = model.u + model.b * expit(e_logit)
        return (math.log(abs(model.b)) + math.log(abs(model.g))
                - np.logaddexp(0, e_logit) - np.logaddexp(0, -e_logit)
                - np.logaddexp(0, p_logit) - np.logaddexp(0, -p_logit))

    def slope_peak_sign(p):
        logit = model.v + model.g * p
        e = expit(logit)
        # The derivative of log(T') with respect to e is strictly decreasing.
        return -math.tanh(logit / 2) + model.b * e * expit(-logit) * (1 - 2 * mapped(e))

    cuts = [0.0, 1.0]
    if model.b and model.g and (model.b > 0) == (model.g > 0):
        peak = 0.0 if slope_minus_one(0) >= slope_minus_one(1) else 1.0
        if slope_peak_sign(0) * slope_peak_sign(1) < 0:
            peak = brentq(slope_peak_sign, 0, 1, xtol=1e-14)
        if slope_minus_one(peak) > 0:
            for edge in (0.0, 1.0):
                if slope_minus_one(edge) < 0:
                    cuts.append(brentq(slope_minus_one, min(edge, peak), max(edge, peak),
                                       xtol=1e-14))
    cuts.sort()
    values = [residual(point) for point in cuts]
    # A fold can touch zero at a turning point without changing sign.
    roots = [point for point, value in zip(cuts, values)
             if value == 0 or (0 < point < 1 and abs(value) <= 4 * np.finfo(float).eps)]
    for left, right, before, after in zip(cuts, cuts[1:], values, values[1:]):
        if (before < 0 < after or after < 0 < before):
            roots.append(brentq(residual, left, right, xtol=1e-14))
    unique = []
    for root in sorted(roots):
        if not unique or root - unique[-1] > 1e-12:
            unique.append(float(root))
    return [(p, float(evaluation(p))) for p in unique]


def jacobian(model, p, e):
    """Linearization in state order p[t], e[t], p[t-1], ..., p[t-d]."""
    matrix = np.zeros((2 + model.d, 2 + model.d))
    matrix[0, 0] = 1 - model.alpha
    matrix[0, 1] = model.alpha * model.b * p * (1 - p)
    matrix[1, 1] = 1 - model.beta
    matrix[1, model.d + 1 if model.d else 0] = model.beta * model.g * e * (1 - e)
    if model.d:
        matrix[2, 0] = 1
        for index in range(3, model.d + 2):
            matrix[index, index - 1] = 1
    return matrix


def characteristic_roots(model, gain):
    coefficients = np.pad(np.poly([1 - model.alpha, 1 - model.beta]), (0, model.d))
    coefficients[-1] -= model.alpha * model.beta * gain
    return np.roots(coefficients)


def stability_label(margin):
    if abs(margin) <= BOUNDARY_TOLERANCE:
        return "boundary"
    return "stable" if margin > 0 else "unstable"


@dataclass(frozen=True)
class Linearization:
    gain: float
    margin: float
    label: str
    analytic_label: str
    spectrum_error: float


def linearization(model, p, e):
    gain = (model.b * p * (1 - p)) * (model.g * e * (1 - e))
    matrix_roots = np.linalg.eigvals(jacobian(model, p, e))
    polynomial_roots = characteristic_roots(model, gain)
    distances = abs(matrix_roots[:, None] - polynomial_roots)
    rows, columns = linear_sum_assignment(distances)
    margin = float(1 - max(abs(matrix_roots)))
    if model.d:
        analytic_label = stability_label(1 - max(abs(polynomial_roots)))
    else:
        lower = 1 - 1 / model.alpha - 1 / model.beta
        # Use the same dimensionless spectral tolerance at the boundary. Away
        # from it the strict Schur inequalities give the independent label.
        analytic_label = "stable" if lower < gain < 1 else "unstable"
        if abs(margin) <= BOUNDARY_TOLERANCE:
            analytic_label = "boundary"
    return Linearization(float(gain), margin, stability_label(margin), analytic_label,
                         float(max(distances[rows, columns])))


def perturbation_error(model, p, e):
    # Centered perturbations isolate the derivative and work for complex modes.
    size = min(PERTURBATION, p / 2, (1 - p) / 2, e / 2, (1 - e) / 2)
    if size < 1e-10:
        return None
    history = (p,) * model.d
    above = simulate(Scenario(model, (*history, p + size), e, PERTURBATION_STEPS))
    below = simulate(Scenario(model, (*history, p - size), e, PERTURBATION_STEPS))
    numerical = np.stack((above.p - below.p, above.e - below.e), axis=1) / (2 * size)
    matrix = jacobian(model, p, e)
    state = np.eye(len(matrix))[0]
    linear = []
    for _ in numerical:
        linear.append(state[:2])
        state = matrix @ state
    return float(np.max(np.abs(numerical - linear)))
