# Component studies and reciprocal-link intervention

The versioned pilot uses 24 independently seeded worlds with 120 agents, 24 generations, and eight encounters per generation. Where a model is fitted across worlds, worlds 0–11 are discovery and worlds 12–23 are held out. Estimates and descriptive 95% t intervals use worlds as the replicate. Counts, mechanism parameters, and the discovery split are exploratory settings. [Experiment registry](../experiments.md) · [Run command](../README.md)

## EXP01.1 · Learning and inherited sensitivity

Each encounter draws a patch class, a noisy cue, and a potential reward. Rich and poor patches have reward probabilities 0.85 and 0.15. The cue is flipped with probability 0.05 or 0.50. In changing environments the two patch classes exchange payoffs after 12 generations. Fixed recognition uses cue-conditioned priors of 0.30 and 0.70. When learning is enabled, an agent updates its cue-conditioned association only after an accepted encounter. An accepted encounter costs 0.40 reward units. The reproduction weight is an exponential function of average net payoff. Sensitivity is inherited in the arms with standing variation, and associations reset at each birth.

Compare random decisions, fixed recognition, learning, inherited sensitivity, and learning plus inherited sensitivity. At the endpoint, use standardized rearing and a new probe panel shared across arms to measure change in the relative evaluation of the two cues. Compare cue-specific evaluation predictions with an intercept-only prediction on held-out agents. Score probability forecasts against independently drawn held-out resource outcomes using Brier loss. The model supplies a signed evaluation function and examines how its use changes.

## EXP02.1 · Behavioral mediation

Fit a logistic model using cue, pre-action expectation, context, incentives, and the cue-by-expectation congruence term. The augmented model adds a noisy independent readout of pre-action evaluation. The three generators are incentives-only, evaluation with constant sensitivity, and evaluation with independently varying sensitivity. Constant sensitivity makes the latent evaluation recoverable from the congruence term already available to the baseline. Both models use the same small ridge penalty and discovery worlds.

Score paired differences in held-out log loss, Brier loss, and signed calibration error. Replay each decision with the same action draw while setting the evaluation input to zero or redistributing it within the world. The replay estimates how often actions change under the intervention, including settings where the evaluation remains predictable from simpler inputs.

## EXP03.1 · Trait transmission and comparative forecasts

Track census marker frequency, binary-marker variance and diversity, exposure frequency, and selected parentage where available. Compare neutral inheritance, marker-dependent ecological selection, randomly shuffled ecological labels, conventional preference–trait coevolution, and four crossed exposure and evaluation channels. In the ecological arm, half the worlds reverse the viability effect at the midpoint. In the pairing arms, patch yields come from an independent resource process. A synthetic marker's commonness carries no direct ecological value.

Fit mutation-adjusted neutral, ecological, frequency-dependent, and evaluation-augmented forecasts within each generator's discovery data. Score mean squared census-frequency error on held-out worlds. The repeated one-step evaluation forecast sees each generation's pre-birth probe. The open-loop rollout starts with the initial census, receives the scheduled ecology, and computes a mean-field probe forecast from the declared exposure design. Report these two scores separately. They are diagnostics within known designs. The flagship comparison requires model recovery across independent, previously unseen interventions.

## EXP04.2 · Intervention on evaluation use

Compare clones of each initial world with the evaluation term enabled or severed, under population-sampled exposure and under an independent exposure panel held at the initial frequency. The same encounter indices, cue noise, potential resource yields, and action uniforms apply across paired worlds. Encountered compositions may diverge once the arm changes who reproduces. Record the effects on acceptance, candidate composition among accepted encounters, transmitted parent composition, and offspring census at generations 1, 12, and 24. Align the signed census contrast with the initially common marker so effects in worlds initialized at opposite frequencies can be averaged. The forward exposure-to-evaluation intervention is specified in the [EXP04.1 pilot protocol](exp04.1-pilot.md).

## Conventional preference–trait comparator

The deterministic transition implements the four haplotypes in Kirkpatrick's Table 1. Male viability acts on the trait allele, preference acts only through normalized mate probabilities, and the offspring inherits a haplotype after recombination. The deterministic reference uses neither mutation nor finite-population sampling. It reproduces an interior point of Eq. 2 at trait frequency 0.625 and preference frequency 0.5. Independent fixtures also check viability-only selection, fixation, and decay of linkage disequilibrium when selection is absent. The S3 generator adds multinomial sampling and symmetric mutation at the marker locus explicitly. [Kirkpatrick (1982)](https://doi.org/10.1111/j.1558-5646.1982.tb05003.x)

## Artifact index

| File | Contents |
|---|---|
| `s1-worlds.csv`, `s1-summary.csv` | Sensitivity, reward and evaluation predictions by environment and cue reliability |
| `s2-decisions.csv`, `s2-worlds.csv`, `s2-summary.csv` | Discovery and held-out decision records, paired scores, and intervention effects |
| `s3-trajectories.csv`, `s3-heldout-forecasts.csv`, `s3-summary.csv`, `s3-paired-gain.csv` | World trajectories, held-out forecast scores, and paired gains over frequency-dependent forecasts |
| `exp04.2-directional-worlds.csv`, `exp04.2-directional-summary.csv` | Directional interventions by world and horizon |
| `comparator-checks.csv` | Reference values, computed values, and numerical errors |
| `configuration.json`, `manifest.json` | Settings, software versions, source hashes, run status, and file hashes |
