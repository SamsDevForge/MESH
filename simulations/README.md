# Computational research

S0 implements and numerically verifies the aggregate MESH-R1 equations associated with P04. The [experiment registry](experiments.md) defines the proposed scientific tests. The [implementation plan](implementation-plan.md) specifies the milestones.

## Run S0

Use Python 3.12 from the repository root. In a virtual environment, run:

```sh
python -m pip install -e "./simulations[dev]"
python -m pytest simulations/tests
python -m mesh_sim run --config simulations/configurations/s0-smoke.toml --out results/local/s0-smoke
python -m mesh_sim analyze --run results/local/s0-smoke
python -m mesh_sim run --config simulations/configurations/s0-sweep.toml --out results/local/s0-sweep
python -m mesh_sim analyze --run results/local/s0-sweep
python -m mesh_sim demo
```

Open the local address printed by the demo. It illustrates the same aggregate dynamics as the command line. To repeat a run, choose a fresh output directory. To change a case, copy the smoke configuration and edit the overrides. Supply `d + 1` exposure history values in chronological order. An intervention at time `t` changes the intercepts from the update `t → t+1` onward. Optional binomial observations use a named sample size and seed. The sweep config inherits the smoke cases and increases the coupling grid resolution.

The run writes `trajectories.csv`, `comparisons.csv`, `equilibria.csv`, and `stability-sensitivity.csv`. It also records the resolved inputs, package versions, source revision and file hashes, and mathematical tolerances. Analysis verifies the input hashes and renders six PNGs and six PDFs in the run's `figures/` directory. The spectral comparison pairs eigenvalues from the augmented Jacobian and the characteristic polynomial. Sensitivity checks near folds and perturbations near machine-precision state bounds are flagged in the comparison table. Plot and table interpretation is recorded in the [S0 results index](../results/README.md).

## Next milestone

Milestone 2 starts with a seeded encounter trace in an abstract population. Define the synthetic marker, pre-action probe, and update schedule before implementing the first exposure-history intervention for EXP04.1. Use the tests for neutral inheritance and frozen learning specified in the plan before fitting reciprocal models.

Separate exploratory model development from confirmatory experiments. Use abstract nonhuman systems and independent ecological variables; never use real human identities or conditions as undesirable targets. Compare existing models, allow null and adverse effects, and report failures. Commit configuration, seeds, environment, code revision and analysis. The uncanny valley is not a required output of the foundational model.
