# SPDX-License-Identifier: Apache-2.0
"""Seeded agent trace and exploratory MESH-EXP04.1 intervention."""

from dataclasses import asdict, dataclass, replace
from importlib import metadata
from pathlib import Path
import platform
from time import perf_counter
import tomllib

import numpy as np
from scipy.stats import t as student_t

from .core.agents import Population, candidate_pairs, encounter, evaluate, reproduce
from .models.mesh_r1 import finite
from .study import checksum, source_metadata, write_csv, write_json


@dataclass(frozen=True)
class Pilot:
    seed: int
    blocks: int
    agents: int
    initial_marker_ones: int
    initial_expectation: float
    sensitivity: float
    cue_error: float
    learning_rate: float
    evaluation_weight: float
    incentive: float
    mutation_rate: float
    exposure_steps: int
    low_ones: int
    high_ones: int
    washout_steps: int
    neutral_replicates: int
    trace_agents: int
    trace_steps: int
    patch_yields: list[list[float]]

    def __post_init__(self):
        counts = (self.seed, self.blocks, self.agents, self.initial_marker_ones,
                  self.exposure_steps, self.low_ones, self.high_ones, self.washout_steps,
                  self.neutral_replicates, self.trace_agents, self.trace_steps)
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("seed, counts, and steps must be nonnegative integers")
        if self.blocks < 2 or self.agents < 2 or not 0 < self.initial_marker_ones < self.agents:
            raise ValueError("use at least two blocks and both markers in the initial population")
        if not 0 < self.low_ones < self.high_ones < self.exposure_steps:
            raise ValueError("both exposure panels must contain both markers, with low_ones < high_ones")
        if self.washout_steps < 2 or self.washout_steps % 2:
            raise ValueError("the balanced washout requires a positive even step count")
        if self.neutral_replicates < 2 or self.trace_agents < 2 or self.trace_steps < 1:
            raise ValueError("use at least two neutral replicates and a nonempty pairing trace")
        if not self.patch_yields or any(len(context) != 2 for context in self.patch_yields):
            raise ValueError("each context requires yields for two patches")
        probabilities = (self.initial_expectation, self.sensitivity, self.cue_error, self.learning_rate,
                         self.mutation_rate, *(p for row in self.patch_yields for p in row))
        if any(not finite(p) or not 0 <= p <= 1 for p in probabilities):
            raise ValueError("probabilities, expectation, and sensitivity must lie in [0, 1]")
        if not all(finite(value) for value in (self.evaluation_weight, self.incentive)):
            raise ValueError("evaluation weight and incentive must be finite")


def stream(seed, *key):
    return np.random.default_rng(np.random.SeedSequence([seed, *key]))


def initialize(config, size, ones, rng):
    marker = rng.permutation(np.repeat(np.array([0, 1], dtype=np.uint8), [size - ones, ones]))
    return Population(marker, np.full(size, config.initial_expectation),
                      np.full(size, config.sensitivity))


def environment(config, size, steps, rng):
    patches = rng.integers(0, 2, size=(steps, size))
    contexts = np.arange(steps) % len(config.patch_yields)
    yields = np.asarray(config.patch_yields)[contexts[:, None], patches]
    return contexts, patches, yields


def panel(config, size, steps, key):
    """Share encounter order, contexts, and draws across comparison arms."""
    context, patch, yields = environment(config, size, steps, stream(config.seed, *key, 0))
    ranks = stream(config.seed, *key, 1).permuted(
        np.broadcast_to(np.arange(steps)[:, None], (steps, size)), axis=0)
    draws = stream(config.seed, *key, 2).random((steps, 3, size))
    return context, patch, yields, ranks, draws


def visit(config, population, marker, yields, draws, rate):
    return encounter(population, marker, yields, *draws, config.cue_error, rate,
                     config.evaluation_weight, config.incentive)


def expose(config, population, design, ones, rate):
    _, _, yields, ranks, draws = design
    for tick in range(len(ranks)):
        marker = (ranks[tick] < ones).astype(np.uint8)
        result = visit(config, population, marker, yields[tick], draws[tick], rate)
        population = replace(population, expectation=result.expectation_after)
    return population


def probe_rows(block, slot, arm, learning, phase, population):
    cue0 = evaluate(0, population.expectation, population.sensitivity)
    cue1 = evaluate(1, population.expectation, population.sensitivity)
    return [{
        "block": block, "slot": slot, "arm": arm, "learning": learning, "phase": phase,
        "agent": agent, "probe_context": 0, "census_marker": int(population.marker[agent]),
        "expectation": population.expectation[agent], "sensitivity": population.sensitivity[agent],
        "probe_cue_0": cue0[agent], "probe_cue_1": cue1[agent],
        "cue_contrast": cue1[agent] - cue0[agent],
    } for agent in range(population.size)]


def exposure_pilot(config):
    records = []
    paired = []
    for block in range(config.blocks):
        assignment = stream(config.seed, 1, block, 0).permutation(["low", "high"])
        common = panel(config, config.agents, 2, (1, block, 1))
        shifted = panel(config, config.agents, config.exposure_steps, (1, block, 2))
        washout = panel(config, config.agents, config.washout_steps, (1, block, 3))
        changes = {}
        for slot, arm in enumerate(assignment):
            starting = initialize(config, config.agents, config.initial_marker_ones,
                                  stream(config.seed, 1, block, 4, slot))
            baseline = expose(config, starting, common, 1, config.learning_rate)
            ones = config.low_ones if arm == "low" else config.high_ones
            for name, rate in (("enabled", config.learning_rate), ("frozen", 0)):
                post = expose(config, baseline, shifted, ones, rate)
                final = expose(config, post, washout, config.washout_steps // 2, rate)
                means = {}
                for phase, population in (("baseline", baseline), ("post", post), ("washout", final)):
                    rows = probe_rows(block, slot, str(arm), name, phase, population)
                    records.extend(rows)
                    means[phase] = np.mean([row["cue_contrast"] for row in rows])
                for phase in ("post", "washout"):
                    changes[str(arm), name, phase] = means[phase] - means["baseline"]
        for name in ("enabled", "frozen"):
            for phase in ("post", "washout"):
                low, high = (changes[arm, name, phase] for arm in ("low", "high"))
                paired.append({"block": block, "learning": name, "phase": phase,
                               "low_change": low, "high_change": high, "paired_difference": high - low})
    return records, paired


def pilot_summary(paired):
    for name in ("enabled", "frozen"):
        for phase in ("post", "washout"):
            values = np.array([row["paired_difference"] for row in paired
                               if row["learning"] == name and row["phase"] == phase])
            mean = float(values.mean())
            se = float(values.std(ddof=1) / np.sqrt(len(values)))
            width = float(student_t.ppf(0.975, len(values) - 1) * se)
            yield {"learning": name, "phase": phase, "blocks": len(values), "mean": mean,
                   "mc_se": se, "ci95_low": mean - width, "ci95_high": mean + width}


def pairing_trace(config):
    size = config.trace_agents
    population = initialize(config, size, size // 2, stream(config.seed, 2, 0))
    ctx, patches, yields = environment(config, size, config.trace_steps, stream(config.seed, 2, 1))
    pairing = stream(config.seed, 2, 2)
    draws = stream(config.seed, 2, 3).random((config.trace_steps, 3, size))
    events = []
    pairs = []
    eligible_events = []
    weights = []
    for tick in range(config.trace_steps):
        candidates = candidate_pairs(size, pairing)
        marker = population.marker[candidates]
        result = visit(config, population, marker, yields[tick], draws[tick], config.learning_rate)
        for agent, candidate in enumerate(candidates):
            event_id = tick * size + agent
            accepted = bool(result.accepted[agent])
            if accepted:
                pairs.append((agent, candidate))
                eligible_events.append(event_id)
                weights.append(1 + int(result.reward[agent]))
            events.append({
                "event_id": event_id, "generation": 0, "tick": tick, "focal": agent,
                "candidate": candidate, "focal_marker": population.marker[agent],
                "encountered_marker": marker[agent], "context": ctx[tick], "patch": patches[tick, agent],
                "cue": result.cue[agent], "expectation_before": population.expectation[agent],
                "discrepancy": result.discrepancy[agent], "evaluation": result.evaluation[agent],
                "accept_probability": result.probability[agent], "accepted": accepted,
                "resource_probability": yields[tick, agent], "potential_resource_draw": draws[tick, 2, agent],
                "resource_realized": int(result.reward[agent]),
                "expectation_after": result.expectation_after[agent],
            })
        population = replace(population, expectation=result.expectation_after)
    offspring = reproduce(population, config.mutation_rate, config.initial_expectation,
                          stream(config.seed, 2, 4), pairs=np.asarray(pairs), weights=np.asarray(weights))
    births = [{
        "generation": 1, "offspring": index, "pair_event_id": eligible_events[offspring.pair_event[index]],
        "haploid_parent": int(parent), "parent_marker": population.marker[parent],
        "mutation": bool(offspring.mutated[index]), "offspring_marker": offspring.population.marker[index],
        "offspring_sensitivity": offspring.population.sensitivity[index],
        "offspring_expectation": offspring.population.expectation[index],
    } for index, parent in enumerate(offspring.parent)]
    census = [{"generation": 0, "agents": size, "census_marker_frequency": float(population.marker.mean()),
               "encounter_marker_frequency": float(np.mean([row["encountered_marker"] for row in events]))},
              {"generation": 1, "agents": size,
               "census_marker_frequency": float(offspring.population.marker.mean()),
               "encounter_marker_frequency": None}]
    return events, births, census


def neutral_check(config):
    world = initialize(config, config.agents, config.initial_marker_ones, stream(config.seed, 3, 0))
    rng = stream(config.seed, 3, 1)
    p = float(world.marker.mean())
    samples = np.array([reproduce(world, 0, config.initial_expectation, rng).population.marker.mean()
                        for _ in range(config.neutral_replicates)])
    moments = []
    for name, values, truth in (("mean_frequency", samples, p),
                                ("variance_about_known_mean", (samples - p) ** 2,
                                 p * (1 - p) / config.agents)):
        observed = float(values.mean())
        se = float(values.std(ddof=1) / np.sqrt(len(values)))
        moments.append({"moment": name, "theory": truth, "observed": observed, "mc_se": se,
                        "within_4_mc_se": abs(observed - truth) <= 4 * se})
    return ({"replicate": index, "marker_frequency": value} for index, value in enumerate(samples)), moments


def run_pilot(config_path: Path, out: Path):
    start = perf_counter()
    config = Pilot(**tomllib.loads(config_path.read_text(encoding="utf-8")))
    source = source_metadata()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "configuration.json", asdict(config))
    events, births, census = pairing_trace(config)
    probes, pairs = exposure_pilot(config)
    neutral, moments = neutral_check(config)
    tables = {
        "encounters": events, "offspring": births, "census": census, "probes": probes,
        "paired-effects": pairs, "pilot-summary": pilot_summary(pairs),
        "neutral-replicates": neutral, "neutral-moments": moments,
    }
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    failures = []
    if any(row["paired_difference"] != 0 for row in pairs if row["learning"] == "frozen"):
        failures.append("frozen-learning negative control")
    if not all(row["within_4_mc_se"] for row in moments):
        failures.append("neutral Wright–Fisher moments")
    write_json(out / "manifest.json", {
        "experiment": "MESH-EXP04.1", "prediction": "MESH-H04.1", "proposition": "MESH-P04",
        "evidence": "exploratory synthetic implementation check", "source": source,
        "versions": {name: metadata.version(name) for name in ("mesh-sim", "numpy", "scipy")},
        "python": platform.python_version(), "platform": platform.platform(),
        "elapsed_seconds": round(perf_counter() - start, 6),
        "failures": failures, "status": "failed" if failures else "complete",
        "sha256": {path.name: checksum(path) for path in sorted(out.iterdir())},
    })
    if failures:
        raise ValueError(f"pilot checks failed: {', '.join(failures)}")
