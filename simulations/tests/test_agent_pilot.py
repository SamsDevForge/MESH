import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import numpy as np
import pytest

from mesh_sim.agent_pilot import Pilot, exposure_pilot, neutral_check, pairing_trace, panel
from mesh_sim.core.agents import Population, encounter, reproduce

CONFIG = Path(__file__).parents[1] / "configurations" / "exp04.1-pilot.toml"


@pytest.fixture
def config():
    return Pilot(**tomllib.loads(CONFIG.read_text(encoding="utf-8")))


def test_encounter_uses_previous_expectation_and_independent_resource_draw():
    marker = np.array([1, 1], dtype=np.uint8)
    prior = Population(marker, np.array([0.2, 0.8]), np.ones(2))
    event = encounter(prior, marker, np.array([0.7, 0.7]), np.ones(2), np.zeros(2),
                      np.array([0.6, 0.6]), 0, 0.5, 1, 0)
    np.testing.assert_array_equal(prior.expectation, [0.2, 0.8])
    np.testing.assert_allclose(event.evaluation, [-0.6, 0.6])
    assert event.probability[0] < 0.5 < event.probability[1]
    np.testing.assert_array_equal(event.accepted, [True, True])
    np.testing.assert_array_equal(event.reward, [True, True])
    np.testing.assert_allclose(event.expectation_after, [0.6, 0.9])


@pytest.mark.parametrize("mutation", [0, 1])
def test_haploid_inheritance_and_learning_reset_at_mutation_endpoints(mutation):
    population = Population(np.array([0, 1, 0], dtype=np.uint8), np.array([0.1, 0.3, 0.8]),
                            np.array([0.25, 0.5, 0.75]))
    offspring = reproduce(population, mutation, 0.5, np.random.default_rng(19))
    np.testing.assert_array_equal(offspring.population.marker,
                                  np.bitwise_xor(population.marker[offspring.parent], mutation))
    np.testing.assert_array_equal(offspring.population.sensitivity, population.sensitivity[offspring.parent])
    np.testing.assert_array_equal(offspring.population.expectation, [0.5] * 3)


def test_pairing_trace_replays_and_every_birth_uses_an_accepted_pair(config):
    encounters, births, census = pairing_trace(config)
    assert (encounters, births, census) == pairing_trace(config)
    assert len(encounters) == config.trace_agents * config.trace_steps
    assert len(births) == census[0]["agents"] == census[1]["agents"] == config.trace_agents
    assert all(event["focal"] != event["candidate"] for event in encounters)
    assert any(not event["accepted"] for event in encounters)
    for birth in births:
        event = encounters[birth["pair_event_id"]]
        assert event["accepted"]
        assert birth["haploid_parent"] in (event["focal"], event["candidate"])
        marker = event["focal_marker"] if birth["haploid_parent"] == event["focal"] else event["encountered_marker"]
        assert birth["offspring_marker"] == marker ^ birth["mutation"]
    assert census[1]["census_marker_frequency"] == np.mean([birth["offspring_marker"] for birth in births])


def test_balanced_histories_and_expected_probe_contrast(config):
    tiny = replace(config, agents=4, initial_marker_ones=2, blocks=3, cue_error=0,
                   learning_rate=1, exposure_steps=4, low_ones=1, high_ones=3)
    _, _, _, ranks, _ = panel(tiny, tiny.agents, tiny.exposure_steps, (1, 0, 2))
    np.testing.assert_array_equal((ranks < tiny.low_ones).sum(axis=0), np.ones(4))
    np.testing.assert_array_equal((ranks < tiny.high_ones).sum(axis=0), np.full(4, 3))
    probes, paired = exposure_pilot(tiny)
    for row in probes:
        assert row["probe_cue_1"] == pytest.approx(-row["probe_cue_0"])
        assert row["cue_contrast"] == pytest.approx(2 * tiny.sensitivity * (2 * row["expectation"] - 1))
    for row in paired:
        if row["learning"] == "frozen" or row["phase"] == "washout":
            assert row["paired_difference"] == 0
    assert any(row["paired_difference"] > 0 for row in paired)
    for block in range(tiny.blocks):
        assert {(row["slot"], row["arm"]) for row in probes if row["block"] == block} in (
            {(0, "low"), (1, "high")}, {(0, "high"), (1, "low")})


def test_neutral_moments_match_wright_fisher_reference(config):
    draws, moments = neutral_check(config)
    assert len(list(draws)) == config.neutral_replicates
    assert [row["theory"] for row in moments] == [0.5, 0.0025]
    assert all(row["within_4_mc_se"] for row in moments)


def test_agent_pilot_cli_writes_indexed_outputs(tmp_path):
    out = tmp_path / "exp04"
    subprocess.run([sys.executable, "-m", "mesh_sim", "agent-pilot", "--config", str(CONFIG),
                    "--out", str(out)], check=True)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["experiment"] == "MESH-EXP04.1"
    assert "encounters.csv" in manifest["sha256"]
    with (out / "pilot-summary.csv").open(newline="") as source:
        effects = {(row["learning"], row["phase"]): float(row["mean"])
                   for row in csv.DictReader(source)}
    assert effects["enabled", "post"] > effects["enabled", "washout"] > 0
    assert effects["frozen", "post"] == effects["frozen", "washout"] == 0
