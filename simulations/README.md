# Computational research plan

Implementation intentionally pending. This document defines scientific questions and safeguards, not a validated model.

## Four work packages

| Package | Question | Outputs |
| --- | --- | --- |
| A: evolutionary emergence | Can heritable perceptual sensitivity evolve without a direct reward for aversion? | Sensitivity trajectories, costs, uncertainty, matched controls |
| B: phenotypic selection | How can ordinary preference and ecological processes change abstract variant frequencies? | Frequency trajectories, diversity, neutral controls |
| C: lineage persistence | Can differences in abstract ecological and behavioural processes affect persistence and survivor-conditioned observations? | Demographic trajectories, extinction censoring, survivor vs baseline distributions |
| D: uncanny curve | Can an independently evolved evaluator produce nonlinear affinity on held-out synthetic stimuli? | Curves, valley depth/location/recovery, comparison with simpler models |

Use hypothetical nonhuman agents and synthetic stimuli. No real human syndromes, disabilities, ethnic groups, or other identities are to be represented as undesirable traits or targets for exclusion. Do not design or optimize mechanisms for eliminating people or restricting reproduction. Historical violence is discussed descriptively in the hypothesis, not implemented as a human-targeted strategy.

## Comparators

M0 random mating and genetic drift; M1 ordinary ecological selection; M2 koinophilia and sexual preference; M3 abstract threat avoidance; M4 perceptual mismatch; M5 social interaction effects; M6 combined framework. These are proposed labels, not finalized models. Include negative controls, ablations, environmental variation, and conditions where cooperation and diversity matter.

## Methodology

Start with minimal conceptual experiments, verify invariants and stochastic reproducibility, then scale only after profiling and convergence checks. Earlier proposed ranges were 500–10,000 agents per population, 1,000–10,000 generations, 100–1,000 repetitions per configuration, and multiple environments. These are uncalibrated computational targets, not a power analysis or required sample sizes.

Record source revision, random seeds, configurations, dependency versions, and raw outputs. Separate model development from held-out evaluation. Preregister primary outcomes, comparisons and stopping criteria. Estimate uncertainty across independent lineages or trials, not correlated agent observations; report effect sizes, confidence intervals, multiple-testing treatment, sensitivity analyses, and counterexamples. In persistence studies account for censoring and shared environmental/ancestral effects.

Do not hardcode a valley, assume rarity predicts risk, directly reward aversion, or impose a fixed population size for extinction studies. Simulations establish conditional plausibility only, not historical causation.

## Suggested tools

Python, NumPy, SciPy, Numba if profiling justifies it, matplotlib, and optional notebooks/Mesa. A user interface is secondary to the reproducible engine. No dependencies or software architecture have been finalized.

