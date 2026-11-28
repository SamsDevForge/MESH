# SPDX-License-Identifier: Apache-2.0
"""S5 matched separation and reunion in MESH-R1 and finite populations."""

from itertools import product

import numpy as np
from scipy.special import expit
from scipy.stats import binom

from .agent_pilot import stream
from .analysis import equilibria, equilibrium_residual, linearization
from .models.mesh_r1 import Intervention, Parameters, Scenario, simulate

REGIMES = {"positive": (2.5, 2.5), "strong_positive": (6, 6),
           "negative": (4, -4), "one_way": (0, 4)}
SHOCK_START = 8
SHOCK = 1.7


def time_below(gaps, tolerance):
    """First time within tolerance for all remaining observations."""
    outside = np.flatnonzero(np.asarray(gaps) > tolerance)
    last = int(outside[-1]) if len(outside) else -1
    return last + 1 if last + 1 < len(gaps) else None


def time_above(gaps, threshold):
    times = np.flatnonzero(gaps >= threshold)
    return int(times[0]) if len(times) else None


def stable_branch(model, p, e, branches, tolerance=1e-8):
    if equilibrium_residual(model, p[-1], e[-1]) > tolerance:
        return None
    if np.max(abs(p[-model.d - 1:] - p[-1])) > tolerance:
        return None
    for index, (p_star, e_star) in enumerate(branches):
        if max(abs(p[-1] - p_star), abs(e[-1] - e_star)) <= tolerance:
            if linearization(model, p_star, e_star).label == "stable":
                return index
    return None


def deterministic_study(config):
    summaries, trajectories, basins = [], [], []
    combinations = product(REGIMES, (0.08, 0.45), (0, 4), (8, 24), (0.25, 0.5, 0.75),
                           ("divergent", "identical"))
    for regime, rate, delay, duration, initial, history in combinations:
        b, g = REGIMES[regime]
        model = Parameters(-b / 2, -g / 2, b, g, 0.4, rate, delay)
        reunion = SHOCK_START + duration

        def run(sign):
            changes = (Intervention(SHOCK_START, model.u + sign * SHOCK, model.v),
                       Intervention(reunion, model.u, model.v))
            return simulate(Scenario(model, (initial,) * (delay + 1), initial,
                                     reunion + config.followup, changes))

        a, z = run(1), run(-1 if history == "divergent" else 1)
        p_gap, e_gap = abs(a.p - z.p), abs(a.e - z.e)
        combined = np.maximum(p_gap, e_gap)
        after = combined[reunion:]
        p_departure = time_above(p_gap[SHOCK_START:reunion + 1], config.departure)
        e_departure = time_above(e_gap[SHOCK_START:reunion + 1], config.departure)
        keys = {"regime": regime, "learning_rate": rate, "delay": delay,
                "duration": duration, "initial": initial, "history": history}
        branches = equilibria(model)
        branch_a = stable_branch(model, a.p, a.e, branches)
        branch_z = stable_branch(model, z.p, z.e, branches)
        summaries.append({**keys, "p_departure": p_departure, "e_departure": e_departure,
                          "evaluation_lag": None if None in (p_departure, e_departure)
                          else e_departure - p_departure,
                          "separation_area": float(np.trapezoid(after)),
                          "settled_short": time_below(after[:config.short_window + 1], config.tolerance),
                          "settled_long": time_below(after, config.tolerance),
                          "end_gap": float(after[-1]), "branch_a": branch_a, "branch_b": branch_z,
                          "different_stable_branches": (None not in (branch_a, branch_z)
                                                        and branch_a != branch_z)})
        # Retain every point for the declared reference slice and endpoints for the sweep.
        if initial == 0.5 and duration == 24 and delay == 4 and history == "divergent":
            for tick, (p_a, e_a, p_z, e_z) in enumerate(zip(a.p, a.e, z.p, z.e)):
                trajectories.append({**keys, "relative_time": tick - reunion, "p_a": p_a, "p_b": p_z,
                                     "e_a": e_a, "e_b": e_z, "gap": combined[tick]})

    for initial in (i / 20 for i in range(1, 20)):
        model = Parameters(-3, -3, 6, 6, 0.4, 0.45, 4)
        trajectory = simulate(Scenario(model, (initial,) * 5, initial, config.followup))
        branch = stable_branch(model, trajectory.p, trajectory.e, equilibria(model))
        basins.append({"initial": initial, "p_end": trajectory.p[-1], "e_end": trajectory.e[-1],
                       "stable_branch": branch})
    return summaries, trajectories, basins


def finite_study(config, seed):
    """Compare a matched finite process to an uncoupled drift reference."""
    reunion = SHOCK_START + 24
    horizon = reunion + config.followup
    rows = []
    for arm, regime in enumerate(("neutral_drift", "positive", "strong_positive")):
        p = np.full((2, config.finite_worlds), 0.5)
        e = p.copy()
        gaps = [np.zeros(config.finite_worlds)]
        rng = stream(seed, 50, arm)
        for tick in range(horizon):
            shift = np.array([[SHOCK], [-SHOCK]]) if SHOCK_START <= tick < reunion else 0
            if regime == "neutral_drift":
                # Independent drift after the shared start, with symmetric mutation.
                p = rng.binomial(config.finite_size, 0.01 + 0.98 * p) / config.finite_size
            else:
                b, g = REGIMES[regime]
                expected = 0.6 * p + 0.4 * expit(-b / 2 + b * e + shift)
                e = 0.55 * e + 0.45 * expit(-g / 2 + g * p)
                # Use the same sampling quantiles in the paired perturbation arms.
                p = binom.ppf(rng.uniform(1e-12, 1 - 1e-12, config.finite_worlds),
                              config.finite_size, 0.01 + 0.98 * expected) / config.finite_size
            gaps.append(np.max(abs(p - p[::-1]), axis=0))
        for world, gap in enumerate(np.array(gaps).T):
            after = gap[reunion:]
            rows.append({"regime": regime, "world": world, "gap_at_reunion": after[0],
                         "gap_short": after[config.short_window], "gap_end": after[-1],
                         "late_mean_gap": float(after[-config.short_window:].mean()),
                         "settled_long": time_below(after, config.tolerance)})
    return rows
