# SPDX-License-Identifier: Apache-2.0
"""Kirkpatrick (1982), Table 1 haploid trait–preference model."""

import numpy as np

# T1P1, T1P2, T2P1, T2P2. The trait is expressed only by sires.
TRAIT = np.array([0, 0, 1, 1])
PREFERENCE = np.array([0, 1, 0, 1])


def step(frequencies, viability_cost, preference, recombination):
    """Viability, normalized choice by dam genotype, then haploid recombination."""
    zygotes = np.asarray(frequencies, dtype=float)
    if (zygotes.shape != (4,) or not np.all(np.isfinite(zygotes))
            or np.any(zygotes < 0) or not np.isclose(zygotes.sum(), 1, rtol=0, atol=1e-12)):
        raise ValueError("four nonnegative haplotype frequencies must sum to one")
    if not (0 <= viability_cost < 1 and 1 <= preference < np.inf and 0 <= recombination <= 0.5):
        raise ValueError("use viability cost in [0,1), preference >= 1, and recombination in [0,0.5]")
    sires = zygotes * np.where(TRAIT, 1 - viability_cost, 1)
    weighted = sires * np.where(PREFERENCE[:, None] & TRAIT, preference, 1)
    matings = zygotes[:, None] * weighted / weighted.sum(axis=1, keepdims=True)
    inherited = (matings.sum(axis=0) + matings.sum(axis=1)) * ((1 - recombination) / 2)
    recombinant = np.zeros(4)
    for dam in range(4):
        for sire in range(4):
            share = recombination * matings[dam, sire] / 2
            recombinant[2 * TRAIT[dam] + PREFERENCE[sire]] += share
            recombinant[2 * TRAIT[sire] + PREFERENCE[dam]] += share
    return inherited + recombinant


def from_marginals(trait, preference):
    """Construct the linkage equilibrium state for the two supplied marginals."""
    return np.array([(1 - trait) * (1 - preference), (1 - trait) * preference,
                     trait * (1 - preference), trait * preference])


def trait_equilibrium(preference_frequency, viability_cost, preference):
    """Interior solution of Eq. 2, or a boundary root when selection is directional."""
    advantage = (1 - viability_cost) * (preference - 1)
    if not (0 < viability_cost < 1 and (1 - viability_cost) * preference > 1):
        raise ValueError("the equilibrium formula requires a nondegenerate preference–viability balance")
    return float(np.clip((preference_frequency * advantage / viability_cost - 1) /
                         (preference * (1 - viability_cost) - 1), 0, 1))
