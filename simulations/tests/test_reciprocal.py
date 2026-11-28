import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tomllib
from types import SimpleNamespace

import numpy as np
import pytest

from mesh_sim.models.kirkpatrick import batch_step, step
from mesh_sim.reciprocal_fit import fit_forecast, forecast, next_population
from mesh_sim.reciprocal_study import Comparison, group_scores, recovery
from mesh_sim.reciprocal_worlds import DISCOVERY, MODELS, TEST, generate, make_designs, observe


@pytest.fixture
def config():
    path = Path(__file__).parents[1] / "configurations" / "milestone4.toml"
    return Comparison(**tomllib.loads(path.read_text(encoding="utf-8")))


def test_batch_preference_trait_matches_scalar_recurrence():
    start = np.array([[0.1, 0.2, 0.2, 0.5], [0.6, 0, 0.4, 0]])
    costs = [0.4, 0.1]
    actual = batch_step(start, costs, 3, 0.25)
    expected = [step(row, cost, 3, 0.25) for row, cost in zip(start, costs)]
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(actual.sum(axis=-1), 1, atol=1e-14, rtol=0)
    np.testing.assert_allclose(step([0.5, 0, 0, 0.5], 0, 1, 0.5), [0.375, 0.125, 0.125, 0.375])


def test_discovery_and_held_out_drivers_and_seeds_are_disjoint(config):
    designs = make_designs(config)
    assert {design.family for design in designs if design.split == "discovery"} == set(DISCOVERY)
    assert {design.family for design in designs if design.split == "test"} == set(TEST)
    assert len({design.seed_key for design in designs}) == len(designs)
    mild = max(abs(case.drivers[:, 1]).max() for case in designs if case.split == "discovery")
    pulse = min(abs(case.drivers[:, 1]).max() for case in designs if case.family == "exposure_pulse")
    assert pulse > mild > 0


def test_matched_exposure_pulse_cannot_change_census_before_evaluation(config):
    design = next(case for case in make_designs(config) if case.family == "exposure_pulse")
    drivers = design.drivers.copy()
    drivers[:, 1] = 0
    control = replace(design, drivers=drivers)
    for model in MODELS:
        with_pulse, _ = generate(config, design, model)
        no_pulse, _ = generate(config, control, model)
        np.testing.assert_array_equal(with_pulse[:2, 0], no_pulse[:2, 0])
        if model != "reciprocal":
            np.testing.assert_array_equal(with_pulse[:, 0], no_pulse[:, 0])
        if model in ("reciprocal", "learning_only", "frequency_dependent"):
            assert with_pulse[1, 2] > no_pulse[1, 2]
        else:
            np.testing.assert_array_equal(with_pulse[:, 2], no_pulse[:, 2])


def test_measurement_precision_is_separate_from_population_process(config):
    case = make_designs(config)[0]
    trajectory, _ = generate(config, case, "reciprocal")
    exact = observe(config, case, trajectory, 0.0)
    noisy = observe(config, case, trajectory, 0.1)
    np.testing.assert_array_equal(exact[:, :2], noisy[:, :2])
    np.testing.assert_array_equal(exact[:, 2], trajectory[:, 2])
    assert np.any(exact[:, 2] != noisy[:, 2])


def test_forecast_feedback_channels_and_calibration_budget(config):
    config = replace(config, search_points=4, refinement_budget=14)
    drivers = np.zeros((2, config.horizon + 1, 3))
    drivers[1, 0, 1] = 0.9
    initial = np.full((2, 2), 0.5)
    truth = forecast(config, "reciprocal", [0, 3.2, 0.34], initial, drivers)
    no_action_link = forecast(config, "learning_only", [0, 0.34], initial, drivers)
    assert truth[1, 1, 2] > truth[0, 1, 2]
    assert truth[1, 1, 0] == truth[0, 1, 0]
    assert truth[1, 2, 0] > truth[0, 2, 0]
    np.testing.assert_array_equal(no_action_link[0, :, 0], no_action_link[1, :, 0])
    p = np.array([0, 0.1, 0.6, 1])
    np.testing.assert_allclose(next_population(p, 0.9, 1, 0, 0), p, atol=1e-14)
    fit = fit_forecast(config, "reciprocal", truth, drivers)
    assert len(fit.values) == len(MODELS["reciprocal"])
    assert config.search_points < fit.evaluations <= config.search_points + config.refinement_budget
    assert np.isfinite(fit.loss)


def test_recovery_counts_practical_ties(config):
    scores = [{"noise": 0, "generator": "shared_context", "family": "test", "world": 0,
               "candidate": model, "census_mse": 0.01 if model in ("shared_context", "reciprocal") else 0.02}
              for model in MODELS]
    tied = [row for row in recovery(config, group_scores(scores)) if row["family"] == "pooled"]
    assert not any(row["sole_wins"] for row in tied)
    assert {row["candidate"] for row in tied if row["within_margin"]} == {"shared_context", "reciprocal"}


def test_calibration_roundoff_at_recombination_boundary(config, monkeypatch):
    drivers = np.zeros((2, config.horizon + 1, 3))
    initial = np.array([[0.6, 0.5], [0.8, 0.4]])
    parameters = [0.21, 0.16, 2.7, 0]
    truth = forecast(config, "preference_trait", parameters, initial, drivers)

    def rounded_candidate(objective, start, **options):
        rounded = np.array([*parameters[:-1], -1.0842021724855044e-19])
        return SimpleNamespace(fun=objective(rounded), x=rounded, success=True, nfev=1)

    monkeypatch.setattr("mesh_sim.reciprocal_fit.minimize", rounded_candidate)
    fitted = fit_forecast(config, "preference_trait", truth, drivers)
    assert fitted.values[-1] == pytest.approx(0, abs=0)
    assert fitted.loss == pytest.approx(0, abs=1e-16)


def test_reciprocal_cli_scores_every_candidate_on_same_worlds(config, tmp_path):
    values = {**vars(config), "agents": 20, "encounters": 2, "horizon": 4, "score_horizons": [1, 4],
              "test_worlds_per_family": 2, "discovery_worlds_per_family": 2, "probe_noise": [0.015],
              "search_points": 3, "refinement_budget": 5, "bootstrap_draws": 100}
    cfg = tmp_path / "small.toml"
    cfg.write_text("".join(f"{name} = {value}\n" for name, value in values.items()), encoding="utf-8")
    out = tmp_path / "result"
    subprocess.run([sys.executable, "-m", "mesh_sim", "reciprocal", "--config", str(cfg),
                    "--out", str(out)], check=True)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert "model-recovery.pdf" in manifest["sha256"]
    with (out / "world-scores.csv").open(newline="") as file:
        scores = list(csv.DictReader(file))
    groups = group_scores([{**row, "census_mse": float(row["census_mse"])} for row in scores])
    assert len(scores) == len(MODELS) ** 2 * len(TEST) * 2
    assert all(set(world) == set(MODELS) for group in groups.values() for world in group.values())
