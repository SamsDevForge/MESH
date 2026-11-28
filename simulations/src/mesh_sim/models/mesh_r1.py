# SPDX-License-Identifier: Apache-2.0
"""The synchronous MESH-R1 map and its optional observation model."""

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.special import expit


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class Parameters:
    u: float
    v: float
    b: float
    g: float
    alpha: float
    beta: float
    d: int

    def __post_init__(self):
        if not all(finite(value) for value in (self.u, self.v, self.b, self.g)):
            raise ValueError("u, v, b, and g must be finite numbers")
        if not all(finite(value) and 0 < value <= 1 for value in (self.alpha, self.beta)):
            raise ValueError("alpha and beta must be in (0, 1]")
        if type(self.d) is not int or self.d < 0:
            raise ValueError("d must be a nonnegative integer")


@dataclass(frozen=True)
class Intervention:
    """Change the context intercepts before the update from step t to t+1."""

    t: int
    u: float
    v: float

    def __post_init__(self):
        if type(self.t) is not int or self.t < 0 or not finite(self.u) or not finite(self.v):
            raise ValueError("interventions require a nonnegative step and finite intercepts")


@dataclass(frozen=True)
class Scenario:
    parameters: Parameters
    history: tuple[float, ...]
    e0: float
    horizon: int
    interventions: tuple[Intervention, ...] = ()
    sample_size: int | None = None
    seed: int | None = None

    def __post_init__(self):
        if len(self.history) != self.parameters.d + 1:
            raise ValueError("history must contain p[-d] through p[0]")
        if not all(finite(value) and 0 <= value <= 1 for value in (*self.history, self.e0)):
            raise ValueError("history and e0 must contain numbers in [0, 1]")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("horizon must be a positive integer")
        steps = [event.t for event in self.interventions]
        if steps != sorted(set(steps)) or any(step >= self.horizon for step in steps):
            raise ValueError("interventions must be ordered, unique, and within the updates")
        if self.sample_size is not None:
            if type(self.sample_size) is not int or not 1 <= self.sample_size <= np.iinfo(np.int64).max:
                raise ValueError("sample_size must be a positive 64-bit integer")
            if type(self.seed) is not int or self.seed < 0:
                raise ValueError("binomial observations require a nonnegative integer seed")
        elif self.seed is not None:
            raise ValueError("seed requires a sample_size")

    @property
    def final_parameters(self):
        if self.interventions:
            event = self.interventions[-1]
            return replace(self.parameters, u=event.u, v=event.v)
        return self.parameters


@dataclass(frozen=True)
class Trajectory:
    p: np.ndarray
    e: np.ndarray
    encounter_count: np.ndarray | None


def simulate(scenario):
    """Store negative-time exposure history separately from observed time steps."""
    model = scenario.parameters
    p = np.empty(scenario.horizon + model.d + 1)
    e = np.empty(scenario.horizon + 1)
    p[:model.d + 1] = scenario.history
    e[0] = scenario.e0
    u, v = model.u, model.v
    schedule = {event.t: (event.u, event.v) for event in scenario.interventions}
    for t in range(scenario.horizon):
        u, v = schedule.get(t, (u, v))
        index = t + model.d
        p[index + 1] = (1 - model.alpha) * p[index] + model.alpha * expit(u + model.b * e[t])
        e[t + 1] = (1 - model.beta) * e[t] + model.beta * expit(v + model.g * p[t])

    states = p[model.d:]
    counts = None
    if scenario.sample_size is not None:
        rng = np.random.default_rng(scenario.seed)
        counts = rng.binomial(scenario.sample_size, states)
    return Trajectory(states, e, counts)
