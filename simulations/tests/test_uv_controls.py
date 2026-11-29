from dataclasses import replace

import numpy as np
import pytest

from mesh_sim.uv_controls import ARMS, calibration, evaluate, shuffle_schedule, summarize
from mesh_sim.uv_survival import Config, approach, simulate


PILOT = Config(63042, 3, 8, 8, 0.5, 0.46, 100)


def test_discovery_matches_expected_mutual_contact_and_preserves_monotonic_caution():
    matched = calibration(PILOT)
    caution = approach(np.arange(4), True, False, 0.46, caution_scale=matched["caution_scale"])
    valley = approach(np.arange(4), True, False, 0.46)
    assert 0 < matched["caution_scale"] < 1
    assert abs(matched["expected_caution_contact"] - matched["expected_valley_contact"]) <= matched["absolute_tolerance"]
    assert np.all(np.diff(caution) > 0)
    assert valley[0] < valley[1] > valley[2] < valley[3]


def test_shuffling_preserves_each_slots_cues_and_pairing():
    base, shuffled = [], []
    simulate(PILOT, 0, "both", False, trace=base)
    schedule = shuffle_schedule(base, PILOT.seed, 0)
    looks = np.stack([event.look for event in base])
    np.testing.assert_equal(np.sort(looks, axis=0), np.sort(schedule, axis=0))
    assert not np.array_equal(looks, schedule)
    simulate(PILOT, 0, "both", True, cue_schedule=schedule, trace=shuffled)
    for tick, (reference, actual) in enumerate(zip(base, shuffled, strict=True)):
        np.testing.assert_equal(actual.peer, reference.peer)
        np.testing.assert_equal(actual.near_cue, schedule[tick] == 2)


def test_identical_decision_rules_yield_identical_paired_outcomes():
    config = replace(PILOT, near_match_penalty=0)
    matched = calibration(config)
    assert matched["caution_scale"] == 1
    worlds, _, _ = evaluate(config, matched["caution_scale"])
    raw, summary = summarize(config, worlds)
    assert len({row["arm"] for row in worlds}) == len(ARMS)
    assert all(row["difference"] == 0 for row in raw)
    assert all(row["mean"] == 0 for row in summary)


def test_no_designated_opportunities_rejects_calibration():
    with pytest.raises(ValueError, match="no designated contact opportunities"):
        calibration(replace(PILOT, mutation_chance=0))
