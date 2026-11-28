import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import numpy as np
import pytest

from mesh_sim.mechanisms import Mechanisms, comparator_checks
from mesh_sim.models.kirkpatrick import from_marginals, step
from mesh_sim.s1_learning import resource_task
from mesh_sim.s2_decisions import behavior_study, decision_world
from mesh_sim.s3_transmission import transmission_world


@pytest.fixture
def config():
    path = Path(__file__).parents[1] / "configurations" / "milestone3.toml"
    return Mechanisms(**tomllib.loads(path.read_text(encoding="utf-8")))


def test_kirkpatrick_equilibrium_and_recombination():
    assert all(abs(row["expected"] - row["observed"]) < 1e-12 for row in comparator_checks())
    np.testing.assert_allclose(step([0.5, 0, 0, 0.5], 0, 1, 0.5), [0.375, 0.125, 0.125, 0.375],
                               rtol=0, atol=1e-12)


def test_kirkpatrick_no_preference_viability_and_fixed_trait():
    state = from_marginals(0.5, 0.6)
    result = step(state, 0.4, 1, 0.25)
    expected = 0.5 * (0.5 + 0.5 * 0.6 / (0.5 + 0.5 * 0.6))
    np.testing.assert_allclose(result, from_marginals(expected, 0.6), atol=1e-12)
    np.testing.assert_allclose(step([0.4, 0.6, 0, 0], 0.4, 3, 0.25), [0.4, 0.6, 0, 0], atol=1e-12)


def test_learning_uses_chosen_outcomes_and_prior_is_unchanged(config):
    tiny = replace(config, agents=4, encounters=2, learning_rate=0.5)
    cue = np.zeros((2, 4), dtype=int)
    potential = np.array([[True, True, True, True], [False, False, False, False]])
    draw = np.array([[0.0, 0.9, 0.0, 0.9], [0.9, 0.9, 0.9, 0.9]])
    prior = np.full((4, 2), 0.5)
    learned, payoff, _, _ = resource_task(tiny, (cue, potential, draw), prior, np.ones(4), True)
    np.testing.assert_allclose(learned[:, 0], [0.75, 0.5, 0.75, 0.5], atol=1e-12)
    np.testing.assert_allclose(learned[:, 1], 0.5, atol=1e-12)
    np.testing.assert_allclose(payoff, [0.6, 0, 0.6, 0], atol=1e-12)
    np.testing.assert_allclose(prior, 0.5, atol=1e-12)


def test_zero_action_link_never_changes_matched_s2_actions(config):
    _, _, actual, frozen, shuffled = decision_world(config, 0, "incentives_only")
    np.testing.assert_array_equal(actual, frozen)
    np.testing.assert_array_equal(actual, shuffled)


def test_heldout_fits_and_independent_probe_control(config):
    rows, _ = behavior_study(config)
    assert {row["world"] for row in rows} == set(range(config.discovery_worlds, config.worlds))
    outcomes = {name: np.mean([row["paired_gain"] for row in rows if row["generator"] == name])
                for name in ("incentives_only", "redundant_score", "variable_evaluation")}
    assert outcomes["variable_evaluation"] > 0.01
    assert abs(outcomes["incentives_only"]) < 0.002
    assert abs(outcomes["redundant_score"]) < 0.002


@pytest.mark.parametrize("off_parameter", ["evaluation_weight", "learning_rate"])
def test_zero_channel_transmission_replays_exact_counterfactual(config, off_parameter):
    switched_off = replace(config, generations=3, **{off_parameter: 0})
    linked = list(transmission_world(switched_off, 0, "reciprocal"))
    control = list(transmission_world(switched_off, 0, "exposure_only"))
    assert len(linked) == len(control) == 3
    for actual, matched in zip(linked, control):
        assert {**actual, "arm": matched["arm"]} == matched


def test_mechanisms_cli_writes_genuinely_heldout_scores(tmp_path, config):
    values = {**vars(config), "worlds": 8, "discovery_worlds": 4, "agents": 12, "generations": 4}
    cfg = tmp_path / "small.toml"
    cfg.write_text("".join(f"{name} = {value}\n" for name, value in values.items()), encoding="utf-8")
    result = tmp_path / "run"
    subprocess.run([sys.executable, "-m", "mesh_sim", "mechanisms", "--config", str(cfg),
                    "--out", str(result)], check=True)
    manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert "s3-paired-gain.csv" in manifest["sha256"]
    with (result / "s3-heldout-forecasts.csv").open(newline="") as file:
        scored = list(csv.DictReader(file))
    assert {int(row["world"]) for row in scored} == {4, 5, 6, 7}
    assert len({row["generator"] for row in scored}) == 8
    assert all(0 <= float(row["heldout_trajectory_mse"]) <= 1 for row in scored)
