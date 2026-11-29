# Computational research

S0 implements and numerically verifies the aggregate MESH-R1 equations associated with P04. The [experiment registry](experiments.md) defines the proposed scientific tests. The [simulation design](implementation-plan.md) describes the milestones and controls. The [original simulation proposal](https://github.com/SamsDevForge/MESH/blob/2103e2cbbbcf370bf1a0fe34b8abcca2d618f1c0/simulations/README.md) is preserved in Git history.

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

## Run the agent pilot

Milestone 2 adds an encounter-to-offspring trace, a Wright–Fisher neutral control, and the exploratory EXP04.1 exposure intervention. [Pilot protocol and output schema](protocols/exp04.1-pilot.md)

```sh
python -m mesh_sim agent-pilot --config simulations/configurations/exp04.1-pilot.toml --out results/local/exp04.1-pilot
```

## Run the component studies

Milestone 3 adds the S1–S3 component studies, the Kirkpatrick two-locus comparator, and the evaluation-to-population intervention for EXP04.2. [Study protocols and artifact index](protocols/milestone3.md)

```sh
python -m mesh_sim mechanisms --config simulations/configurations/milestone3.toml --out results/local/milestone3
```

## Run the reciprocal comparison

Milestone 4 compares eight forecast structures against eight synthetic generators on unseen interventions and two levels of probe precision. [Comparison protocol and artifact index](protocols/milestone4.md)

```sh
python -m mesh_sim reciprocal --config simulations/configurations/milestone4.toml --out results/local/milestone4
python -m mesh_sim reciprocal --config simulations/configurations/milestone4.toml --refinement-budget 320 --out results/local/milestone4-budget
python -m mesh_sim reciprocal --config simulations/configurations/milestone4.toml --refinement-budget 320 --generator-evaluation 0.45 --out results/local/milestone4-weak
```

## Run the extension studies

For the separate multispecies experiment on heritable near-match avoidance, run the pilot with the following command. The [S8 protocol](protocols/uv-survival.md) defines the paired worlds, four environmental settings and outcome measures.

```sh
python -m mesh_sim uv-survival --config simulations/configurations/uv-survival-pilot.toml --out results/local/uv-survival-pilot
```

To compare the valley rule with contact-matched general caution and shuffled cues, run the [behavioral controls](protocols/uv-survival.md#behavioral-controls).

```sh
python -m mesh_sim uv-survival-controls --config simulations/configurations/uv-survival-controls.toml --out results/local/uv-survival-controls
```

## Run the ecological follow-up

The [follow-up protocol](protocols/uv-ecology-followup.md) specifies six ecologies and tests repeated introductions in two of them. Run the simulation and the independent audit from the repository root.

```sh
python -m mesh_sim uv-survival-ecology --config simulations/configurations/uv-ecology-followup.toml --out results/local/uv-ecology-followup --workers 6
python -m mesh_sim uv-survival-audit --run results/local/uv-ecology-followup
```

Milestone 5 studies lag and divergence, lineage persistence, and nonlinear responses to independently varied resemblance and discrepancy. [Extension protocols](protocols/milestone5.md)

```sh
python -m mesh_sim extensions --config simulations/configurations/milestone5.toml --out results/local/milestone5
```

Open `perception-viewer.html` directly from the output folder to inspect the held-out paths, task contexts, and evaluation rules. The viewer works offline. The [computational audit](../research-notes/computational-audit.md) describes the verified bundles and figures used in the manuscripts.

Separate exploratory model development from confirmatory experiments. Use abstract nonhuman systems and independent ecological variables; never use real human identities or conditions as undesirable targets. Compare existing models, allow null and adverse effects, and report failures. Commit configuration, seeds, environment, code revision and analysis. The uncanny valley is not a required output of the foundational model.
