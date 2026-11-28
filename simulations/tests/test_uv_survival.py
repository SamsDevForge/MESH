import csv
from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from mesh_sim.study import checksum
from mesh_sim.uv_survival import Config, SETTINGS, approach, contrasts, matches, simulate


PILOT = Config(63041, 3, 16, 12, 0.5, 0.46, 100)


def test_response_curve_and_ordinary_warning():
    looks = np.arange(4)
    base = approach(looks, False, False, 0.46)
    carrier = approach(looks, True, False, 0.46)
    assert np.all(np.diff(base) > 0)
    assert carrier[0] < carrier[1] > carrier[2] < carrier[3]
    np.testing.assert_equal(carrier[[0, 1, 3]], base[[0, 1, 3]])
    np.testing.assert_allclose(approach(looks, True, True, 0.46), carrier - 0.32)


@pytest.mark.parametrize("setting", SETTINGS)
def test_paired_neutral_expression_and_sham_siblings(setting):
    config = replace(PILOT, near_match_penalty=0)
    baseline, sham = simulate(config, 0, setting, False)
    variant, carriers = simulate(config, 0, setting, True)
    assert any(row["carrier"] for row in carriers)
    for left, right in zip(baseline, variant, strict=True):
        assert left["carriers_end"] == 0
        assert {**left, "carriers_end": right["carriers_end"]} == right
    for left, right in zip(sham, carriers, strict=True):
        assert left["carrier"] == 0
        assert {**left, "carrier": right["carrier"]} == right
        if right["role"] == "focal":
            sibling = carriers[right["founder"] ^ 1]
            assert (sibling["family"], sibling["species"], sibling["role"]) == (
                right["family"], right["species"], "sibling")


@pytest.mark.parametrize("setting", SETTINGS)
def test_factorial_switches_health_and_demographic_accounting(setting):
    events, founders = simulate(PILOT, 1, setting, True)
    disease, conflict = SETTINGS[setting]
    for row in events:
        assert row["start"] + row["births"] - row["deaths"] == row["end"]
        assert row["ill_start"] + row["acquisitions"] - row["recoveries"] - row["ill_deaths"] == row["ill_end"]
        assert (row["condition_start"] + row["independent_onsets"] + row["post_illness_onsets"]
                - row["condition_deaths"]) == row["condition_end"]
        assert row["contacts"] == row["safe_contacts"] + row["conflicts"] <= row["opportunities"]
        assert row["acquisitions"] <= row["contacts"]
        if not disease:
            assert row["ill_start"] == row["acquisitions"] == row["post_illness_onsets"] == 0
        if not conflict:
            assert row["conflicts"] == 0
    assert sum(r["independent_onsets"] for r in events) > 0
    assert sum(r["healthy_near"] for r in events) > 0
    if disease:
        assert sum(r["ill_typical"] for r in events) > 0
    for group in range(3):
        last = events[-3 + group]
        family = [r for r in founders if r["species"] == group]
        assert sum(r["lineage_size"] for r in family) == last["end"]
        assert sum(r["lineage_size"] * r["carrier"] for r in family) == last["carriers_end"]
        assert all(r["survival_ticks"] <= r["lineage_ticks"] <= PILOT.ticks for r in family)


def test_shared_budget_is_allocated_across_species():
    alive = np.tile([True, False], 3)
    species = np.repeat(np.arange(3), 2)
    ranks = np.array([0.8, 0, 0.1, 0, 0.3, 0])
    adults, young = matches(alive, species, alive, ranks, ranks, 2)
    np.testing.assert_equal(adults, [2, 4])
    np.testing.assert_equal(young, [3, 5])


def test_zero_mutations_is_an_observed_world_with_undefined_contrast():
    config = replace(PILOT, mutation_chance=0)
    for setting in SETTINGS:
        assert simulate(config, 1, setting, True) == simulate(config, 1, setting, False)
    worlds, intervals, effects = contrasts(config, [])
    assert worlds == []
    assert all(r["worlds"] == 0 and r["mean"] is None for r in intervals + effects)


def test_cli_outputs_and_replay(tmp_path):
    config = tmp_path / "pilot.toml"
    config.write_text("seed=2\nworlds=3\nticks=5\nslots_per_species=6\nmutation_chance=1\n"
                      "near_match_penalty=0.46\nbootstrap_draws=100\n", encoding="utf-8")
    def run(out):
        return subprocess.run([sys.executable, "-m", "mesh_sim", "uv-survival", "--config", str(config),
                               "--out", str(out)], capture_output=True, text=True)
    outputs = [tmp_path / name for name in ("a", "b")]
    for out in outputs:
        result = run(out)
        assert result.returncode == 0, result.stderr
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["status"] == "complete" and manifest["config_sha256"] == checksum(config)
        assert all(checksum(out / f) == h for f, h in manifest["sha256"].items())
        with (out / "world-contrasts.csv").open(newline="") as inp:
            estimates = list(csv.DictReader(inp))
        changes = {s: np.mean([float(r["focal_change"]) for r in estimates if r["setting"] == s
                               and r["measure"] == "survival_ticks"]) for s in SETTINGS}
        with (out / "pressure-effects.csv").open(newline="") as inp:
            interaction = next(r for r in csv.DictReader(inp)
                               if r["measure"] == "survival_ticks" and r["effect"] == "interaction")
        assert float(interaction["mean"]) == pytest.approx(changes["both"] - changes["disease"]
                                                           - changes["conflict"] + changes["neither"])
    for name in manifest["sha256"]:
        assert checksum(outputs[0] / name) == checksum(outputs[1] / name)
    assert run(outputs[0]).returncode != 0
