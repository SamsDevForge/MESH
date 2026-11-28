# SPDX-License-Identifier: Apache-2.0
"""Kirkpatrick (1982), Table 1 haploid trait–preference model."""

import numpy as np

# T1P1, T1P2, T2P1, T2P2. The trait is expressed only by sires.
TRAIT = np.array([0, 0, 1, 1])
PREFERENCE = np.array([0, 1, 0, 1])
RECOMBINANT = 0.5 * (np.eye(4)[2 * TRAIT[:, None] + PREFERENCE]
                     + np.eye(4)[2 * TRAIT[None, :] + PREFERENCE[:, None]])


def step(frequencies, viability_cost, preference, recombination):
    """Viability, normalized choice by dam genotype, then haploid recombination."""
    zygotes = np.asarray(frequencies, dtype=float)
    if zygotes.shape != (4,):
        raise ValueError("four nonnegative haplotype frequencies must sum to one")
    return batch_step(zygotes, viability_cost, preference, recombination)


def batch_step(zygotes, viability_cost, preference, recombination):
    """Apply the same published recurrence to an array of state vectors."""
    if (zygotes.ndim < 1 or zygotes.shape[-1] != 4 or not np.all(np.isfinite(zygotes))
            or np.any(zygotes < 0) or not np.allclose(zygotes.sum(axis=-1), 1, rtol=0, atol=1e-12)):
        raise ValueError("four nonnegative haplotype frequencies must sum to one")
    cost = np.asarray(viability_cost)
    if not (np.all((0 <= cost) & (cost < 1)) and 1 <= preference < np.inf and 0 <= recombination <= 0.5):
        raise ValueError("use viability cost in [0,1), preference >= 1, and recombination in [0,0.5]")
    sires = zygotes * np.where(TRAIT, 1 - cost[..., None], 1)
    weighted = sires[..., None, :] * np.where(PREFERENCE[:, None] & TRAIT, preference, 1)
    matings = zygotes[..., :, None] * weighted / weighted.sum(axis=-1, keepdims=True)
    inherited = (matings.sum(axis=-2) + matings.sum(axis=-1)) * ((1 - recombination) / 2)
    recombinant = np.einsum("...ij,ijk->...k", matings, RECOMBINANT)
    return inherited + recombination * recombinant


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
