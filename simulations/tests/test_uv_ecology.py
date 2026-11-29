import numpy as np

from mesh_sim.uv_births import BirthRegistry, cohort_outcomes
from mesh_sim.uv_ecology import run_followup, survival_decision
from mesh_sim.uv_ecology_audit import audit
from mesh_sim.uv_survival import Config, Ecology, simulate


def test_new_origins_use_same_species_birth_pairs():
    config = Config(2, 2, 6, 4, 0.08, 0.46, 100)
    registry = BirthRegistry(config, 0, chance=1, followup=3)
    dead = np.zeros(12, dtype=bool)
    dead[[2, 3, 6, 7]] = True
    registry.step(1, dead, np.array([0, 1, 4, 5]), np.array([2, 3, 6, 7]), dead & False, dead & False)
    outcomes = list(cohort_outcomes(registry.rows(), 6, 3))
    assert len(outcomes) == 4
    assert len({row["pair"] for row in outcomes}) == 2
    assert all(row["survival_ticks"] == 3 for row in outcomes)
    assert all(row["born"] == 1 and row["lineage_present"] for row in outcomes)


def test_parent_death_stops_individual_survival_and_descendants_extend_lineage():
    records = [[0, 0, 0, -1, -1, -1, -1, 0, 0], [1, 0, 0, -1, -1, -1, -1, 0, 0],
               [5, 0, 1, 3, 0, 5, 6, 1, 0], [6, 0, 1, -1, 1, -1, -1, 0, 1],
               [9, 0, 2, -1, 5, 5, -1, 0, 0]]
    introduced, control = cohort_outcomes(records, 6, 4)
    assert introduced["survival_ticks"] == 2 and introduced["direct_offspring"] == 1
    assert introduced["lineage_ticks"] == 4 and introduced["lineage_present"]
    assert control["survival_ticks"] == 4 and control["direct_offspring"] == 0


def test_zero_recruitment_budget_and_decision_margins():
    config = Config(11, 2, 6, 6, 0.08, 0.46, 100)
    events, _ = simulate(config, 0, "both", True, ecology=Ecology(shared_birth_budget=0))
    assert all(event["births"] == 0 for event in events)
    for (low, high), expected in (((0.3, 0.5), "favorable"), ((-0.5, -0.3), "harmful"),
                                  ((-0.2, 0.1), "negligible"), ((0.1, 0.3), "unresolved"),
                                  ((None, None), "unresolved")):
        assert survival_decision(dict(ci95_low=low, ci95_high=high), 0.25) == expected


def test_followup_reconstructs_both_modes(tmp_path):
    path = tmp_path / "followup.toml"
    path.write_text("""[discovery]
seed = 5
worlds = 3
[evaluation]
seed = 6
worlds = 3
ticks = 8
slots_per_species = 32
mutation_chance = 0.5
near_match_penalty = 0.46
bootstrap_draws = 100
[design]
repeat_chance = 1.0
repeat_followup = 3
survival_margin = 0.25
target_mcse = 0.10
[[ecologies]]
name = "reference"
repeated = true
""", encoding="utf-8")
    out = tmp_path / "run"
    run_followup(path, out)
    audit(out)
