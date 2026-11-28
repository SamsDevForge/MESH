import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from mesh_sim.extensions import Demography, Lag
from mesh_sim.s5_lag import deterministic_study, time_below
from mesh_sim.s6_lineage import Lineage, demographic_step, recovery, simulate_lineages, summaries
from mesh_sim.s7_perception import (
    CELLS, LEVELS, bootstrap_crossed, factorial_panel, make_paths, valley_contrasts,
)


def test_staying_within_tolerance_requires_no_later_departure():
    assert time_below([0.10, 0.01, 0.06, 0.01, 0.0], 0.015) == 3
    assert time_below([0.10, 0.01, 0.06], 0.015) is None
    assert time_below([0.0, 0.0], 0.015) == 0


def test_reunion_controls_and_distinct_stable_basins():
    cases, _, basins = deterministic_study(Lag(150, 30, 0.015, 0.05, 2, 20))
    assert all(row["settled_long"] == 0 and row["end_gap"] == 0
               for row in cases if row["history"] == "identical")
    assert any(row["different_stable_branches"] for row in cases if row["regime"] == "strong_positive")
    assert basins[0]["stable_branch"] != basins[-1]["stable_branch"]
    assert basins[9]["stable_branch"] is None


def test_demography_birth_death_trace_and_absorbing_extinction():
    founder = Lineage(np.array([1, 0], dtype=np.uint8), np.array([0.8, 0.2]), 0.5)
    draws = np.array([[0.0, 0.0, 0.0, 0.10, 0.9], [0.0, 1.0, 0.0, 0.05, 0.9]])
    next_state, births, deaths, _ = demographic_step(founder, 5, 5, "ecology_only", 0, 0, draws)
    assert births == deaths == 1
    np.testing.assert_array_equal(next_state.marker, [1, 1])
    np.testing.assert_array_equal(next_state.sensitivity, [0.8, 0.8])
    extinct, births, deaths, _ = demographic_step(founder, 0, 5, "ecology_only", 0, 0, np.ones((2, 5)))
    assert (len(extinct.marker), births, deaths) == (0, 0, 2)
    assert demographic_step(extinct, 200, 5, "feedback", 1, 0, np.zeros((2, 5)))[0] is extinct


def test_recovery_uses_pre_shock_size_and_preserves_censoring():
    assert recovery([8, 10, 4, 3, 7, 10], 1, 3, 5) == (2, True)
    assert recovery([8, 10, 4, 3, 7, 0], 1, 3, 5) == (2, False)
    assert recovery([0, 0, 0, 0], 1, 2, 3) == (None, None)


def test_neutral_demography_pairs_and_final_time_classification():
    configuration = Demography(8, 24, 30)
    events, outcomes = simulate_lineages(configuration, 4050)
    assert all(row["start_size"] + row["births"] - row["deaths"] == row["end_size"]
               for row in events)
    curves, _, contrasts = summaries(configuration, outcomes, 100, 4050)
    assert all(row["rmst_difference"] == 0 for row in contrasts if row["regime"] == "neutral")
    terminal = [row for row in curves if row["generation"] == configuration.horizon]
    for row in terminal:
        assert row["survival"] == row["censored"] / configuration.worlds


def test_stimulus_grid_and_joint_contrasts():
    counts = np.bincount(CELLS[:, 2] * 4 + CELLS[:, 3])
    np.testing.assert_array_equal(counts, [4] * 16)
    assert abs(np.corrcoef(LEVELS[CELLS[:, 2]], LEVELS[CELLS[:, 3]])[0, 1]) < 1e-14
    rendered, actual = factorial_panel(4050, 1, 0, 0)
    assert len(rendered[0]) == len(actual)
    assert abs(np.corrcoef(rendered[0], rendered[1])[0, 1]) < 0.10
    paths = make_paths()
    assert len({tuple(path) for name, path in paths.items() if name.startswith("factorial")}) == 24
    np.testing.assert_allclose(valley_contrasts(np.array([0.1, 0.4, 0.2, 0.6])), [0.3, 0.2, 0.4])
    np.testing.assert_array_equal(valley_contrasts(np.ones(4)), np.zeros(3))
    np.testing.assert_array_equal(bootstrap_crossed(np.array([[1, 2], [3, 4]]),
                                                  (np.array([[0, 1]]), np.array([[0, 1]]))), [2.5])


def test_extensions_cli_delivers_each_study_and_offline_viewer(tmp_path):
    config = tmp_path / "smoke.toml"
    config.write_text("""
seed = 4050
bootstrap_draws = 100
[lag]
followup = 20
short_window = 5
tolerance = 0.015
departure = 0.05
finite_worlds = 4
finite_size = 30
[lineage]
worlds = 6
horizon = 24
capacity = 35
[perception]
training_runs = 2
trials = 200
discovery_families = 2
test_families = 2
""", encoding="utf-8")
    out = tmp_path / "run"
    subprocess.run([sys.executable, "-m", "mesh_sim", "extensions", "--config", str(config),
                    "--out", str(out)], check=True)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["studies"] == ["S5", "S6", "S7"]
    assert "MESH-EXP06.2" in manifest["synthetic_preparation"]
    for name in ("lag-reunion.pdf", "lineage-survival.pdf", "perception-surfaces.pdf", "perception-viewer.html"):
        assert name in manifest["sha256"]
    with (out / "perception-paths.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 4 * 2 * 30
    assert all(row["joint_valley"] == "False" for row in rows if row["path"] == "constant")
    assert "__MESH_PATHS__" not in (out / "perception-viewer.html").read_text(encoding="utf-8")
