# Results

## S0 · MESH-R1 mathematical verification

S0 is associated with MESH-P04 and precedes the intervention and predictive tests in MESH-EXP04.1 and MESH-EXP04.2. The smoke and sweep configurations reproduce the numerical tables and figures with the commands in the [simulation README](../simulations/README.md). Local bundles are written to `results/local/`. The bundle records the configuration, tables, figure hashes, and verification tolerances. The [mathematical framework](../framework/mathematical-framework.md) documents the fixed-point calculations.

The uncoupled case has the reference first step `p=0.275`, `e=0.65`. The centered strong positive feedback case has an unstable central equilibrium and two stable outer equilibria. In the centered case `b=8, g=-8, α=0.25, β=0.5`, the equilibrium is locally stable at zero delay and unstable at four updates of delay. These are numerical checks of the stated aggregate equations. The registered experiment results will require their own protocols, measurements, comparators, and uncertainty estimates.

## EXP04.1 · Synthetic exposure pilot

In 20 paired blocks, the high-minus-low exposure effect on the cue evaluation contrast averaged 1.290 model units immediately after the exposure intervention (95% interval 1.257–1.323) and 0.216 after eight balanced washout encounters (0.211–0.222). The effect was zero with learning frozen. The contrast compares the evaluation of cue 1 against cue 0, so a change across exposure arms can exceed one unit. These estimates measure the response of the specified learning and evaluation equations. [Pilot protocol](../simulations/protocols/exp04.1-pilot.md)

The agent trace records the encounter, action, ecological outcome, and selected parent for each birth. The separate 2,000-replicate neutral check estimated a mean offspring frequency of 0.50146 and variance about the reference mean of 0.0025026, close to the Wright–Fisher values 0.5 and 0.0025. Run the versioned configuration to recover the checked tables and a provenance manifest in `results/local/exp04.1-pilot/`. [Run command](../simulations/README.md)

When experiments exist, retain configurations, seeds, source commit, environment information, raw outputs, analysis scripts and processed figures. Document failed runs, uncertainty, and negative findings. Distinguish simulated evidence from human or animal observations.


For each registered experiment, add its ID, linked prediction and proposition, exact source commit, configuration, raw data, and analysis location.
