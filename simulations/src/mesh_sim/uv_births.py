# SPDX-License-Identifier: Apache-2.0
"""Birth cohorts and auditable individual histories for repeated introductions."""

import numpy as np

from .agent_pilot import stream


HISTORY_FIELDS = ("individual", "species", "born", "died", "parent", "origin", "contemporary",
                  "illnesses", "conflicts")
COHORT_MEASURES = ("survival_ticks", "direct_offspring", "lineage_ticks", "lineage_present",
                   "illnesses", "conflicts")


class BirthRegistry:
    def __init__(self, config, world, chance, followup):
        self.seed = config.seed
        self.world = world
        self.chance = chance
        self.followup = followup
        self.cutoff = config.ticks - followup
        self.species_size = config.slots_per_species
        self.size = 3 * self.species_size
        self.individual = np.arange(self.size)
        self.origin = np.full(self.size, -1)
        space = (config.ticks + 1) * self.size
        self.born = np.full(space, -1)
        self.born[:self.size] = 0
        self.died = np.full(space, -1)
        self.parent = np.full(space, -1)
        self.origins = np.full(space, -1)
        self.contemporary = np.full(space, -1)
        self.illnesses = np.zeros(space, dtype=int)
        self.conflicts = np.zeros(space, dtype=int)

    def step(self, tick, death, parents, babies, acquired, fight):
        age = tick - self.born[self.individual]
        at_risk = age <= self.followup
        self.illnesses[self.individual[acquired & at_risk]] += 1
        self.conflicts[self.individual[fight & at_risk]] += 1
        self.died[self.individual[death]] = tick

        newborns = tick * self.size + babies
        self.born[newborns] = tick
        self.parent[newborns] = self.individual[parents]
        self.origin[babies] = self.origin[parents]
        if tick <= self.cutoff and len(babies) > 1 and self.chance:
            # A fixed draw schedule by tick and slot keeps innovations paired where possible.
            rank, mutation, direction = stream(self.seed, 827, self.world, tick).random((3, self.size))
            eligible = babies[self.origin[babies] < 0]
            for species in range(3):
                group = eligible[eligible // self.species_size == species]
                group = group[np.argsort(rank[group])]
                for first, second in group[:len(group) // 2 * 2].reshape(-1, 2):
                    if mutation[first] < self.chance:
                        focal, peer = (first, second) if direction[first] < 0.5 else (second, first)
                        self.origin[focal] = tick * self.size + focal
                        self.contemporary[self.origin[focal]] = tick * self.size + peer
        self.origins[newborns] = self.origin[babies]
        self.individual[babies] = newborns

    def rows(self):
        individuals = np.flatnonzero(self.born >= 0)
        species = individuals % self.size // self.species_size
        return np.column_stack((individuals, species, self.born[individuals], self.died[individuals],
                                self.parent[individuals], self.origins[individuals], self.contemporary[individuals],
                                self.illnesses[individuals], self.conflicts[individuals])).tolist()


def cohort_outcomes(histories, horizon, followup):
    """Reconstruct outcomes using birth, death and descent records."""
    indexed = {row[0]: row for row in histories}
    end = {row[0]: horizon + 1 if row[3] < 0 else row[3] for row in histories}
    lineage_end = end.copy()
    offspring = {individual: 0 for individual in indexed}
    for individual, species, born, _, parent, origin, _, _, _ in reversed(histories):
        if parent >= 0:
            parent_row = indexed[parent]
            if (parent_row[1] != species or parent_row[2] >= born or end[parent] <= born
                    or (origin != individual and parent_row[5] != origin)):
                raise ValueError("Invalid parent or origin at birth")
            lineage_end[parent] = max(lineage_end[parent], lineage_end[individual])
            offspring[parent] += born <= parent_row[2] + followup
    for focal in histories:
        individual, species, born, _, _, origin, peer, _, _ = focal
        if peer < 0:
            continue
        contemporary = indexed[peer]
        if origin != individual or born + followup > horizon or contemporary[1:3] != [species, born] or contemporary[5] >= 0:
            raise ValueError("Invalid introduction match at birth")
        for role, row in (("introduced", focal), ("contemporary", contemporary)):
            subject, _, birth, _, _, _, _, illnesses, conflicts = row
            last = lineage_end[subject]
            yield dict(pair=individual, individual=subject, role=role, born=birth,
                       survival_ticks=min(followup, end[subject] - birth),
                       direct_offspring=offspring[subject], lineage_ticks=min(followup, last - birth),
                       lineage_present=int(last > birth + followup), illnesses=illnesses, conflicts=conflicts)
