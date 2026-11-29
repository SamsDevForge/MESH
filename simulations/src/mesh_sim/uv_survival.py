# SPDX-License-Identifier: Apache-2.0
"""EXP06.3: selection on an introduced near-match response in a toy ecology."""

from dataclasses import asdict, dataclass
from importlib import metadata
import platform
import tomllib

import numpy as np

from .agent_pilot import stream
from .study import checksum, source_metadata, write_csv, write_json


SETTINGS = {"neither": (False, False), "disease": (True, False),
            "conflict": (False, True), "both": (True, True)}
APPROACH = np.array([0.40, 0.62, 0.80, 0.90])
# Cumulative probabilities of distant, intermediate, and near appearance.
LOOK_CDF = np.array([[0.01, 0.05, 0.17], [0.03, 0.17, 0.89], [0.65, 0.90, 0.98]])
MEASURES = ("survival_ticks", "direct_offspring", "lineage_ticks", "lineage_present",
            "new_illnesses", "conflicts", "safe_contacts")


@dataclass(frozen=True)
class Ecology:
    look_cdf: tuple = tuple(map(tuple, LOOK_CDF))
    shared_birth_budget: int | None = None
    safe_contact_bonus: float = 0.32
    conflict_probability: float = 0.36
    conflict_within_species: bool = False

    def __post_init__(self):
        cuts = np.asarray(self.look_cdf)
        if (cuts.shape != (3, 3) or not np.all((0 <= cuts) & (cuts <= 1))
                or np.any(np.diff(cuts, axis=1) < 0)):
            raise ValueError("Each of the three appearance distributions requires three ordered cutoffs")
        if self.shared_birth_budget is not None and (
                type(self.shared_birth_budget) is not int or self.shared_birth_budget < 0):
            raise ValueError("shared_birth_budget must be a nonnegative integer")
        if not 0 <= self.safe_contact_bonus <= 0.92 or not 0 <= self.conflict_probability <= 1:
            raise ValueError("Ecology probabilities are out of range")
        if type(self.conflict_within_species) is not bool:
            raise ValueError("conflict_within_species must be a boolean")


REFERENCE = Ecology()


@dataclass(frozen=True)
class Config:
    seed: int
    worlds: int
    ticks: int
    slots_per_species: int
    mutation_chance: float
    near_match_penalty: float
    bootstrap_draws: int

    def __post_init__(self):
        for name, low in (("seed", 0), ("worlds", 2), ("ticks", 1),
                          ("slots_per_species", 2), ("bootstrap_draws", 100)):
            value = getattr(self, name)
            if type(value) is not int or value < low:
                raise ValueError(f"{name} must be an integer of at least {low}")
        if self.slots_per_species % 2:
            raise ValueError("slots_per_species must be even for sibling pairs")
        for name in ("mutation_chance", "near_match_penalty"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite probability")


def approach(look, carrier, warning, penalty, *, near_cue=None, caution_scale=None):
    if caution_scale is not None:
        base = np.clip(APPROACH[look] - 0.32 * warning, 0, 1)
        return base * np.where(carrier, caution_scale, 1)
    near = look == 2 if near_cue is None else near_cue
    return np.clip(APPROACH[look] - penalty * (carrier & near) - 0.32 * warning, 0, 1)


@dataclass(frozen=True)
class Encounter:
    look: np.ndarray
    near_cue: np.ndarray
    warning: np.ndarray
    peer: np.ndarray
    possible: np.ndarray
    designated: np.ndarray
    willing: np.ndarray
    contact: np.ndarray


def founder_roles(config, world):
    rng = stream(config.seed, 810, world)
    pairs = 3 * config.slots_per_species // 2
    selected = np.flatnonzero(rng.random(pairs) < config.mutation_chance)
    focal = 2 * selected + rng.integers(2, size=len(selected))
    roles = np.full(2 * pairs, "other", dtype="U7")
    roles[focal], roles[focal ^ 1] = "focal", "sibling"
    return roles


def matches(alive, species, eligible, parent_rank, slot_rank, resource_budget):
    """Recruit into conspecific vacancies, subject to the shared resource pool."""
    parents, newborns = [], []
    for group in range(3):
        local = species == group
        adults = np.flatnonzero(local & eligible)
        spaces = np.flatnonzero(local & ~alive)
        count = min(len(adults), len(spaces))
        parents.extend(adults[np.argsort(parent_rank[adults])[:count]])
        newborns.extend(spaces[np.argsort(slot_rank[spaces])[:count]])
    parents = np.asarray(parents, dtype=int)
    newborns = np.asarray(newborns, dtype=int)
    funded = np.argsort(parent_rank[parents])[:resource_budget]
    return parents[funded], newborns[funded]


def simulate(config, world, setting, variant, *, caution_scale=None, cue_schedule=None, trace=None,
             ecology=REFERENCE, registry=None, species_events=True):
    disease, conflict = SETTINGS[setting]
    roles = founder_roles(config, world)
    n = len(roles)
    slots = np.arange(n)
    species = slots // config.slots_per_species
    label = slots.copy()  # founder of each occupant's clonal lineage
    alive = np.ones(n, dtype=bool)
    original = alive.copy()
    designated_labels = roles == "focal"
    implanted = designated_labels & variant
    rng = stream(config.seed, 811, world)
    ill = (rng.random(n) < 0.10) & disease
    condition = rng.random(n) < 0.07
    counts = {name: np.zeros(n, dtype=int) for name in MEASURES}
    events = []
    look_cdf = np.asarray(ecology.look_cdf)
    budget = max(1, n // 12) if ecology.shared_birth_budget is None else ecology.shared_birth_budget
    # Each tick consumes the same slot-indexed draws in every paired arm and setting.
    for tick in range(1, config.ticks + 1):
        (pair_rank, look_draw, danger_draw, threat_signal, illness_signal, consent_draw,
         transfer, clear_draw, onset_draw, consequence_draw, death_draw, birth_draw,
         parent_rank, slot_rank) = rng.random((14, n))
        if registry is None:
            counts["survival_ticks"] += original
            counts["lineage_ticks"] += np.bincount(label[alive], minlength=n) > 0
        ordered = np.argsort(pair_rank).reshape(-1, 2)
        peer = np.empty(n, dtype=int)
        peer[ordered[:, 0]], peer[ordered[:, 1]] = ordered[:, 1], ordered[:, 0]
        possible = alive & alive[peer]
        same = species == species[peer]
        # Species 0 and 1 resemble each other more often than either resembles species 2.
        kind = np.where(same, 0, np.where((species != 2) & (species[peer] != 2), 1, 2))
        look = (look_draw[:, None] >= look_cdf[kind]).sum(axis=1)
        look = np.where(condition[peer] & (look == 3), 2, look)
        pair_index = np.minimum(slots, peer)
        danger = conflict & (~same | ecology.conflict_within_species) & (
            danger_draw[pair_index] < ecology.conflict_probability)
        warning = (danger & (threat_signal < 0.60)) | (ill & (illness_signal < 0.55))[peer]
        near_cue = look == 2 if cue_schedule is None else cue_schedule[tick - 1] == 2
        designated = designated_labels[label] if registry is None else registry.origin >= 0
        willing = consent_draw < approach(look, designated & variant, warning, config.near_match_penalty,
                                          near_cue=near_cue, caution_scale=caution_scale)
        contact = possible & willing & willing[peer]
        if trace is not None:
            trace.append(Encounter(look, near_cue, warning, peer, possible, designated, willing, contact))
        fight, safe = contact & danger, contact & ~danger
        acquired = disease & contact & ~ill & ill[peer] & (transfer < 0.30)
        cleared = ill & (clear_draw < 0.18)
        independent_onset = alive & ~condition & (onset_draw < 0.015)
        later_onset = cleared & ~condition & ~independent_onset & (consequence_draw < 0.10)
        if registry is None:
            counts["conflicts"] += original & fight
            counts["safe_contacts"] += original & safe
            counts["new_illnesses"] += original & acquired

        start = alive.copy()
        was_ill, had_condition = ill.copy(), condition.copy()
        death = alive & (death_draw < 0.055 + 0.18 * fight + 0.10 * ill + 0.015 * condition)
        alive &= ~death
        eligible = alive & (birth_draw < 0.08 + ecology.safe_contact_bonus * safe)
        parents, babies = matches(alive, species, eligible, parent_rank, slot_rank, budget)
        if registry is not None:
            registry.step(tick, death, parents, babies, acquired, fight)
        else:
            counts["direct_offspring"][parents] += original[parents]
            original &= alive
        next_ill = (ill & ~cleared) | acquired
        next_condition = condition | independent_onset | later_onset
        ill = alive & next_ill
        condition = alive & next_condition
        alive[babies] = True
        label[babies] = label[parents]
        if not species_events:
            continue
        carriers = implanted[label] if registry is None else (registry.origin >= 0) & variant
        for group in range(3):
            local = species == group
            def total(mask):
                return int(np.count_nonzero(mask & local))
            births = int(np.count_nonzero(species[babies] == group))
            end = total(alive)
            if end != total(start) + births - total(death):
                raise ValueError("Species demographic accounting failed")
            events.append(dict(tick=tick, species=group, start=total(start), end=end,
                               births=births, deaths=total(death), opportunities=total(possible),
                               contacts=total(contact), conflicts=total(fight), safe_contacts=total(safe),
                               healthy_near=total(possible & (look == 2) & ~was_ill[peer]),
                               ill_typical=total(possible & (look == 3) & was_ill[peer]),
                               safe_refusals=total(possible & ~danger & ~willing),
                               ill_start=total(was_ill), acquisitions=total(acquired),
                               recoveries=total(cleared), ill_deaths=total(death & next_ill), ill_end=total(ill),
                               independent_onsets=total(independent_onset), post_illness_onsets=total(later_onset),
                               condition_start=total(had_condition), condition_deaths=total(death & next_condition),
                               condition_end=total(condition),
                               carriers_end=total(alive & carriers)))

    if registry is not None:
        return events, []
    desc = np.bincount(label[alive], minlength=n)
    counts["lineage_present"] = (desc > 0).astype(int)
    founders = [dict(founder=i, species=int(species[i]), family=i // 2, role=str(roles[i]),
                     carrier=int(implanted[i]), alive_at_end=int(original[i]), lineage_size=int(desc[i]),
                     **{key: int(values[i]) for key, values in counts.items()}) for i in range(n)]
    return events, founders


def estimate(values, indices):
    if not len(values):
        return dict(mean=None, ci95_low=None, ci95_high=None)
    low, high = (None, None)
    if len(values) >= 2:
        low, high = np.quantile(values[indices].mean(axis=1), (0.025, 0.975))
    return dict(mean=values.mean(), ci95_low=low, ci95_high=high)


def contrasts(config, founders):
    worlds, intervals = [], []
    indices = None
    for setting in SETTINGS:
        blocks = {}
        for row in founders:
            if row["setting"] == setting and row["role"] != "other":
                group = blocks.setdefault(row["world"], {})
                group.setdefault((row["arm"], row["role"]), []).append([row[m] for m in MEASURES])
        for world, group in blocks.items():
            means = {key: np.mean(value, axis=0) for key, value in group.items()}
            focal = means["variant", "focal"] - means["baseline", "focal"]
            sibling = means["variant", "sibling"] - means["baseline", "sibling"]
            for index, measure in enumerate(MEASURES):
                worlds.append(dict(world=world, setting=setting, measure=measure,
                                   pairs=len(group["variant", "focal"]), focal_change=focal[index],
                                   sibling_adjusted=focal[index] - sibling[index]))
        # Same world indices in each setting and for all metrics.
        if len(blocks) >= 2:
            indices = stream(config.seed, 812).integers(len(blocks), size=(config.bootstrap_draws, len(blocks)))
        for measure in MEASURES:
            selected = [r for r in worlds if r["setting"] == setting and r["measure"] == measure]
            for contrast in ("focal_change", "sibling_adjusted"):
                values = np.array([r[contrast] for r in selected])
                intervals.append(dict(setting=setting, measure=measure, contrast=contrast, worlds=len(values),
                                      worlds_generated=config.worlds, **estimate(values, indices)))
    pressures = []
    for measure in MEASURES:
        paired = {}
        for row in worlds:
            if row["measure"] == measure:
                paired.setdefault(row["world"], {})[row["setting"]] = row["focal_change"]
        cells = {s: np.array([w[s] for w in paired.values()]) for s in SETTINGS}
        effects = {"disease_at_no_conflict": cells["disease"] - cells["neither"],
                   "conflict_at_no_disease": cells["conflict"] - cells["neither"],
                   "interaction": cells["both"] - cells["conflict"] - cells["disease"] + cells["neither"]}
        for effect, values in effects.items():
            pressures.append(dict(measure=measure, effect=effect, worlds=len(values), **estimate(values, indices)))
    return worlds, intervals, pressures


def run_study(path, out):
    config = Config(**tomllib.loads(path.read_text(encoding="utf-8")))
    source = source_metadata()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "configuration.json", asdict(config))
    events, founders = [], []
    for world in range(config.worlds):
        for setting in SETTINGS:
            for arm in ("baseline", "variant"):
                event_rows, founder_rows = simulate(config, world, setting, arm == "variant")
                keys = dict(world=world, setting=setting, arm=arm)
                events.extend({**keys, **r} for r in event_rows)
                founders.extend({**keys, **r} for r in founder_rows)
    worlds, intervals, pressures = contrasts(config, founders)
    write_csv(out / "species-events.csv", events)
    write_csv(out / "founders.csv", founders)
    write_csv(out / "summary.csv", intervals)
    write_csv(out / "pressure-effects.csv", pressures)
    if worlds:
        write_csv(out / "world-contrasts.csv", worlds)
    else:
        (out / "world-contrasts.csv").write_bytes(b"world,setting,measure,pairs,focal_change,sibling_adjusted\n")
    write_json(out / "manifest.json", {
        "experiment": "MESH-EXP06.3", "evidence": "exploratory synthetic pilot",
        "status": "complete", "failures": [], "source": source, "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in ("mesh-sim", "numpy")},
        "config_sha256": checksum(path), "sha256": {p.name: checksum(p) for p in sorted(out.iterdir())},
    })
