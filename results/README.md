# Results

## S0 · MESH-R1 mathematical verification

S0 is associated with MESH-P04 and precedes the intervention and predictive tests in MESH-EXP04.1 and MESH-EXP04.2. The smoke and sweep configurations reproduce the numerical tables and figures with the commands in the [simulation README](../simulations/README.md). Local bundles are written to `results/local/`. The bundle records the configuration, tables, figure hashes, and verification tolerances. The [mathematical framework](../framework/mathematical-framework.md) documents the fixed-point calculations.

The uncoupled case has the reference first step `p=0.275`, `e=0.65`. The centered strong positive feedback case has an unstable central equilibrium and two stable outer equilibria. In the centered case `b=8, g=-8, α=0.25, β=0.5`, the equilibrium is locally stable at zero delay and unstable at four updates of delay. These are numerical checks of the stated aggregate equations. The registered experiment results will require their own protocols, measurements, comparators, and uncertainty estimates.

When experiments exist, retain configurations, seeds, source commit, environment information, raw outputs, analysis scripts and processed figures. Document failed runs, uncertainty, and negative findings. Distinguish simulated evidence from human or animal observations.


For each registered experiment, add its ID, linked prediction and proposition, exact source commit, configuration, raw data, and analysis location.
