# EXP04.1 exposure-history pilot

**Status** · Exploratory synthetic implementation check for MESH-H04.1 and MESH-P04. The score and learning equations below supply the expected relationship. The pilot estimates its size and variability under a specified measurement design. [Experiment registry](../experiments.md) · [Implementation plan](../implementation-plan.md)

## Agent model

Each agent carries a binary haploid marker, a scalar expectation for observing cue 1, and a sensitivity in [0,1]. Each encounter presents a marker observed through a symmetric cue-flip process. Discrepancy is the absolute difference between the observed cue and the pre-encounter expectation. Evaluation is sensitivity multiplied by one minus twice the discrepancy. A logistic policy combines an incentive with the evaluation. Independent patch and yield draws determine the potential resource outcome, which is realized when the agent accepts. After the action, the expectation moves a fixed fraction toward the cue.

The seeded trace runs one generation. Each tick samples a candidate from the current generation excluding the focal agent. A focal agent's acceptance creates a pair event that qualifies for reproduction. Each offspring samples an accepted event with weight one plus its realized resource reward, then inherits the marker and sensitivity of one member chosen uniformly. Marker mutation flips the inherited bit with the configured probability. Individual expectation resets at birth. In the neutral reference, sampling one parent uniformly for each offspring gives the haploid Wright–Fisher expectation and variance. The trace and the exposure intervention use separate random streams.

## Exposure intervention

| Design element | Specification |
|---|---|
| Initialization and assignment | Twenty independent blocks. Each has two independently shuffled 100-agent populations with the same census marker frequency of 0.5. Randomize the high and low exposure histories to the two slots within each block |
| Familiarization and treatment | Present both markers once before the baseline probe. Then present 24 externally scheduled encounters per agent, with marker 1 in 6 encounters in the low arm and 18 in the high arm. Both panels include both familiar cues, with the same exposure count, order-ranking draws, patch draws, and context schedule |
| Measurement | At baseline, post-exposure, and after eight balanced washout encounters, score the same two noiseless cues in fixed probe context 0. Probes record evaluation in model units and leave learning, actions, and resource accounting untouched |
| Control | Replay each treatment from its own baseline with learning frozen during treatment and washout. The same exposure panels, resource schedules, and probes apply |
| Primary estimand | High-minus-low difference in change from baseline in the contrast between evaluations of cue 1 and cue 0, averaged across independent blocks. The individual signed evaluation is in [−1,1] |
| Analysis | Average within populations before pairing within blocks. Report block means, the Monte Carlo standard error, and a descriptive 95% t interval. Measure the same contrast after washout. Agent counts within a population contribute measurement precision within that replicate |

With active learning, more exposure to cue 1 makes evaluation of cue 1 more positive relative to cue 0. With frozen learning, each population's pre-action probe score remains unchanged. The pilots use one observation and evaluation model and a common initial sensitivity. Future work will compare alternative models with their own independently specified evaluation measurements.

## Outputs

- `encounters.csv`, `offspring.csv`, and `census.csv` trace the pairing generation and connect each offspring to its accepted encounter and haploid parent.
- `probes.csv` records pre-action cue responses. `paired-effects.csv` and `pilot-summary.csv` report contrasts by block and in aggregate.
- `neutral-replicates.csv` and `neutral-moments.csv` compare 2,000 independent offspring populations to the expected Wright–Fisher moments.
- `configuration.json` and `manifest.json` record seeds, model settings, source file hashes, and checksums.

The checked-in configuration fixes a reproducible exploratory run. The pilot estimates can inform the margins, sample size, and protocol for a later comparison using fresh scenarios. [Pilot command](../README.md)
