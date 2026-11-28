from dataclasses import replace
import math

import numpy as np
import pytest

from mesh_sim.analysis import equilibria, equilibrium_residual, linearization, perturbation_error
from mesh_sim.models.mesh_r1 import Intervention, Parameters, Scenario, simulate


def test_exact_uncoupled_solution():
    scenario = Scenario(Parameters(0, 0, 0, 0, 0.25, 0.5, 0), (0.2,), 0.8, 12)
    trajectory = simulate(scenario)
    assert (trajectory.p[1], trajectory.e[1]) == pytest.approx((0.275, 0.65), abs=1e-12, rel=0)
    t = np.arange(scenario.horizon + 1)
    np.testing.assert_allclose(trajectory.p, 0.5 - 0.3 * 0.75 ** t, atol=1e-12, rtol=0)
    np.testing.assert_allclose(trajectory.e, 0.5 + 0.3 * 0.5 ** t, atol=1e-12, rtol=0)


def test_delay_reads_asymmetric_history_and_propagates_pulse():
    model = Parameters(0, -1, 0, 2, 1, 1, 2)
    reference = simulate(Scenario(model, (0.2, 0.7, 0.5), 0.5, 4))
    pulse = simulate(Scenario(model, (0.2, 0.7, 0.9), 0.5, 4))
    assert tuple(reference.e[:3]) == pytest.approx((0.5, 1 / (1 + math.exp(0.6)),
                                                    1 / (1 + math.exp(-0.4))))
    np.testing.assert_array_equal(reference.e[:3], pulse.e[:3])
    assert pulse.e[3] == pytest.approx(1 / (1 + math.exp(-0.8)))
    np.testing.assert_array_equal(reference.p[1:], pulse.p[1:])
    changed_e = simulate(Scenario(model, (0.2, 0.7, 0.5), 0.9, 4))
    np.testing.assert_array_equal(reference.p, changed_e.p)


def test_zero_g_preserves_evaluation_when_population_changes():
    scenario = Scenario(Parameters(-1, 0, 2, 0, 1, 1, 0), (0.2,), 0.8, 4)
    original = simulate(scenario)
    changed = simulate(replace(scenario, e0=0.5))
    shifted = simulate(replace(scenario, history=(0.9,)))
    assert original.p[1] == pytest.approx(1 / (1 + math.exp(-0.6)))
    assert changed.p[1] == pytest.approx(0.5)
    np.testing.assert_array_equal(original.e, shifted.e)


def test_intervention_updates_context_before_step_and_exposure_history_stays_intact():
    model = Parameters(0, -1, 0, 2, 1, 1, 2)
    scenario = Scenario(model, (0.5,) * 3, 0.5, 9, (Intervention(3, 2, -1),))
    trajectory = simulate(scenario)
    np.testing.assert_array_equal(trajectory.p[:4], 0.5)
    assert trajectory.p[4] == pytest.approx(1 / (1 + math.exp(-2)))
    np.testing.assert_array_equal(trajectory.e[:7], 0.5)
    assert trajectory.e[7] > 0.5


@pytest.mark.parametrize("b,g", [(6, 6), (6, -6), (-6, 6), (-6, -6), (0, -6), (6, 0)])
def test_bounded_states_and_centered_equilibrium(b, g):
    model = Parameters(-b / 2, -g / 2, b, g, 0.13, 0.97, 3)
    centered = simulate(Scenario(model, (0.5,) * 4, 0.5, 28))
    np.testing.assert_allclose(centered.p, 0.5, atol=1e-14)
    np.testing.assert_allclose(centered.e, 0.5, atol=1e-14)
    moving = simulate(Scenario(model, (0, 1, 0.7, 0.1), 1, 140))
    assert np.all((0 <= moving.p) & (moving.p <= 1))
    assert np.all((0 <= moving.e) & (moving.e <= 1))


def test_binomial_sampling_replays_without_affecting_latent_states():
    scenario = Scenario(Parameters(-2, -1, 3, 2, 0.25, 0.5, 0), (0.2,), 0.8, 50)
    raw = simulate(scenario)
    observed = replace(scenario, sample_size=40, seed=42)
    first = simulate(observed)
    np.testing.assert_array_equal(first.p, raw.p)
    np.testing.assert_array_equal(first.e, raw.e)
    np.testing.assert_array_equal(first.encounter_count, simulate(observed).encounter_count)
    assert np.all((0 <= first.encounter_count) & (first.encounter_count <= 40))
    assert not np.array_equal(first.encounter_count, simulate(replace(observed, seed=43)).encounter_count)


def test_three_equilibrium_branches_and_attractors():
    model = Parameters(-3, -3, 6, 6, 0.25, 0.5, 0)
    roots = equilibria(model)
    assert len(roots) == 3
    assert roots[1] == pytest.approx((0.5, 0.5))
    assert [linearization(model, *root).label for root in roots] == ["stable", "unstable", "stable"]
    for start, expected in zip((0.2, 0.8), (roots[0], roots[-1])):
        result = simulate(Scenario(model, (start,), start, 200))
        assert equilibrium_residual(model, *expected) < 1e-12
        assert (result.p[-1], result.e[-1]) == pytest.approx(expected, abs=1e-9, rel=0)
    assert equilibria(replace(model, d=7)) == roots


@pytest.mark.parametrize("b,g,d,label", [(2, 2, 0, "stable"), (4, 4, 0, "boundary"),
                                         (6, 6, 0, "unstable"), (12, -12, 0, "unstable"),
                                         (8, -8, 0, "stable"), (8, -8, 4, "unstable")])
def test_stability_and_local_perturbation(b, g, d, label):
    model = Parameters(-b / 2, -g / 2, b, g, 0.25, 0.5, d)
    result = linearization(model, 0.5, 0.5)
    assert result.label == result.analytic_label == label
    assert result.spectrum_error < 1e-9
    assert perturbation_error(model, 0.5, 0.5) < 1e-7


@pytest.mark.parametrize("overrides", [{"alpha": 0}, {"beta": float("nan")}, {"d": True},
                                       {"b": float("inf")}, {"d": -1}])
def test_invalid_model_coefficients(overrides):
    with pytest.raises(ValueError):
        replace(Parameters(0, 0, 0, 0, 1, 1, 0), **overrides)


@pytest.mark.parametrize("overrides", [{"history": ()}, {"history": (1.01,)}, {"e0": True},
                                       {"horizon": 0}, {"sample_size": 1}, {"seed": 0},
                                       {"interventions": (Intervention(5, 0, 0),)}])
def test_invalid_scenario(overrides):
    with pytest.raises(ValueError):
        replace(Scenario(Parameters(0, 0, 0, 0, 1, 1, 0), (0.2,), 0.8, 5), **overrides)
