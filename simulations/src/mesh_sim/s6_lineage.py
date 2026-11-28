# SPDX-License-Identifier: Apache-2.0
"""S6 paired demographic histories and survivor-conditioned founder samples."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .agent_pilot import stream
from .reciprocal_study import lower_upper

REGIMES = {"benefit": (0.9, 0.025), "neutral": (0, 0), "cost": (0, 0.22)}
ARMS = ("ecology_only", "zero_feedback", "feedback")


@dataclass(frozen=True)
class Lineage:
    marker: np.ndarray
    sensitivity: np.ndarray
    expectation: float


def demographic_step(lineage, resources, capacity, arm, benefit, cost, draws):
    """One explicit mortality and recruitment update with no immigration."""
    n = len(lineage.marker)
    if not n:
        return lineage, 0, 0, 0
    signed = 4 * lineage.sensitivity * (2 * lineage.expectation - 1) if arm == "feedback" else 0
    cooperate = np.zeros(n, dtype=bool) if arm == "ecology_only" else draws[:n, 0] < expit(-0.6 + signed)
    cooperation = float(cooperate.mean())
    effective = resources * (1 + benefit * cooperation)
    share = effective / n
    availability = share / (share + 0.8)
    survival = np.clip(0.29 + 0.59 * availability - cost * cooperate, 0, 1)
    fertility = np.clip(0.12 + 0.73 * availability - 0.7 * cost * cooperate, 0, 1)
    alive = draws[:n, 1] < survival
    eligible = np.flatnonzero(alive & (draws[:n, 2] < fertility))
    survivors = int(alive.sum())
    slots = min(capacity - survivors, int(effective * 0.8))
    parents = eligible[np.argsort(draws[eligible, 3])[:slots]]
    mutated = draws[parents, 4] < 0.01
    marker = np.concatenate((lineage.marker[alive], np.bitwise_xor(lineage.marker[parents], mutated)))
    sensitivity = np.concatenate((lineage.sensitivity[alive], lineage.sensitivity[parents]))
    e = 0.7 * lineage.expectation + 0.3 * cooperation if arm == "feedback" else lineage.expectation
    return Lineage(marker, sensitivity, e), int(len(parents)), n - survivors, int(cooperate.sum())


def recovery(count, shock_start, shock_end, horizon):
    # The baseline is measured just before the first low-resource update.
    baseline = count[shock_start]
    if baseline == 0:
        return None, None
    reached = np.flatnonzero(np.asarray(count[shock_end:]) >= baseline)
    return (int(reached[0]), True) if len(reached) else (horizon - shock_end, False)


def simulate_lineages(config, seed):
    histories, outcomes = [], []
    start, stop = config.horizon // 4, config.horizon // 4 + 6
    second = 2 * config.horizon // 3
    for world in range(config.worlds):
        founder = stream(seed, 61, world)
        count = min(config.capacity, int(founder.integers(9, 22)))
        sensitivity_frequency, marker_frequency = founder.uniform(0.2, 0.8, 2)
        population = Lineage((founder.random(count) < marker_frequency).astype(np.uint8),
                             np.where(founder.random(count) < sensitivity_frequency, 0.85, 0.2),
                             float(founder.uniform(0.35, 0.7)))
        climate = stream(seed, 62, world)
        resources = climate.poisson(climate.uniform(14, 42), config.horizon)
        resources[start:stop] = climate.poisson(climate.uniform(0.7, 7), stop - start)
        resources[second:second + 5] = climate.poisson(climate.uniform(0.7, 8), 5)
        draws = stream(seed, 63, world).random((config.horizon, config.capacity, 5))
        for regime, (benefit, cost) in REGIMES.items():
            for arm in ARMS:
                current = population
                sizes = [count]
                extinct = False
                for tick, resource in enumerate(resources, start=1):
                    current, births, deaths, cooperation = demographic_step(
                        current, resource, config.capacity, arm, benefit, cost, draws[tick - 1])
                    size = len(current.marker)
                    if size != sizes[-1] + births - deaths:
                        raise ValueError("demographic event accounting failed")
                    histories.append({"world": world, "regime": regime, "arm": arm, "generation": tick,
                                      "resources": int(resource), "start_size": sizes[-1], "births": births,
                                      "deaths": deaths, "end_size": size, "cooperation": cooperation,
                                      "expectation": current.expectation})
                    sizes.append(size)
                    if size == 0:
                        extinct = True
                        break
                last = len(sizes) - 1
                recovered_after, recovered = recovery(sizes + [0] * (config.horizon - last),
                                                       start, stop, config.horizon)
                outcomes.append({"world": world, "regime": regime, "arm": arm, "last_generation": last,
                                 "extinct": extinct, "right_censored": not extinct, "founder_size": count,
                                 "founder_sensitivity": float(population.sensitivity.mean()),
                                 "founder_marker_frequency": float(population.marker.mean()),
                                 "end_size": sizes[-1], "first_shock_recovery_updates": recovered_after,
                                 "recovered_after_first_shock": recovered})
    return histories, outcomes


def summaries(config, outcomes, bootstrap_draws, seed):
    grouped = {(regime, arm): [row for row in outcomes if row["regime"] == regime and row["arm"] == arm]
               for regime in REGIMES for arm in ARMS}
    curves, persistence, contrasts = [], [], []
    for index, ((regime, arm), group) in enumerate(grouped.items()):
        time = np.array([row["last_generation"] for row in group])
        extinct = np.array([row["extinct"] for row in group])
        alive = ~extinct
        sensitivity = np.array([row["founder_sensitivity"] for row in group])
        marker = np.array([row["founder_marker_frequency"] for row in group])
        bootstrap = stream(seed, 64, index, 2).integers(len(group), size=(bootstrap_draws, len(group)))
        observed = alive[bootstrap]
        has_survivors = observed.any(axis=1)
        survivor_intervals = {}
        for label, trait in (("sensitivity", sensitivity), ("marker", marker)):
            if has_survivors.any():
                selected = trait[bootstrap[has_survivors]]
                membership = observed[has_survivors]
                shift = (selected * membership).sum(axis=1) / membership.sum(axis=1) - selected.mean(axis=1)
                lower, upper = np.quantile(shift, [0.025, 0.975])
            else:
                lower = upper = None
            survivor_intervals[f"survivor_{label}_ci95_low"] = lower
            survivor_intervals[f"survivor_{label}_ci95_high"] = upper
        recovery_observed = [row for row in group if row["recovered_after_first_shock"] is not None]
        persistence.append({"regime": regime, "arm": arm, "worlds": len(group),
                            "extinctions": int(extinct.sum()), "censored": int(alive.sum()),
                            "rmst": float(time.mean()),
                            "eligible_first_shock": len(recovery_observed),
                            "recoveries": sum(row["recovered_after_first_shock"] for row in recovery_observed),
                            "all_founder_sensitivity": float(sensitivity.mean()),
                            "surviving_founder_sensitivity": float(sensitivity[alive].mean()) if alive.any() else None,
                            "survivor_sensitivity_difference": float(
                                sensitivity[alive].mean() - sensitivity.mean()) if alive.any() else None,
                            "all_founder_marker": float(marker.mean()),
                            "surviving_founder_marker": float(marker[alive].mean()) if alive.any() else None,
                            "survivor_marker_difference": float(marker[alive].mean() - marker.mean())
                            if alive.any() else None,
                            "bootstrap_samples_with_survivors": int(has_survivors.sum()),
                            **survivor_intervals})
        for generation in range(config.horizon + 1):
            survived = (time > generation) | alive
            curves.append({"regime": regime, "arm": arm, "generation": generation,
                           "survival": float(survived.mean()),
                           "at_risk_before": int(np.sum(time >= generation)),
                           "extinctions": int(np.sum((time == generation) & extinct)),
                           "censored": int(np.sum((time == generation) & alive))})
        if arm == "feedback":
            for comparison, control_arm in enumerate(("zero_feedback", "ecology_only")):
                control = grouped[regime, control_arm]
                differences = time - np.array([row["last_generation"] for row in control])
                lower, upper = lower_upper(bootstrap_draws, {"matched": differences},
                                           stream(seed, 64, index, comparison))
                contrasts.append({"regime": regime, "contrast": f"feedback_minus_{control_arm}",
                                  "worlds": len(group), "rmst_difference": float(differences.mean()),
                                  "ci95_low": lower, "ci95_high": upper})
    return curves, persistence, contrasts
