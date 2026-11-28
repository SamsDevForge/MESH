# Experiment registry

The registry defines the research tests. Exploratory runs verify the aggregate equations, check the directional interventions, and compare the mechanisms on novel synthetic perturbations. Extensions test lag, demographic persistence, and synthetic affinity. [S0 mathematical verification](README.md) · [EXP04.1 pilot](protocols/exp04.1-pilot.md) · [Component studies](protocols/milestone3.md) · [Reciprocal comparison](protocols/milestone4.md) · [Extension studies](protocols/milestone5.md)

| Experiment | Prediction | Matched comparison and primary outcome |
|---|---|---|
| MESH-EXP01.1 | H01.1 | Compare independently specified learning and inherited evaluation models; held-out response prediction |
| MESH-EXP02.1 | H02.1 | Compare recognition/context-only and affect-augmented decision models; out-of-sample predictive accuracy |
| MESH-EXP03.1 | H03.1 | Compare established abstract preference–trait and ecological baselines to candidate model; held-out distribution trajectories |
| MESH-EXP04.1 | H04.1 | Independently alter exposure composition of synthetic stimuli; measure later evaluation, controlling for novelty and context |
| MESH-EXP04.2 | H04.2 | Matched reciprocal model, one-way models and existing coevolutionary models; held-out trajectory error and parameter complexity |
| MESH-EXP05.1 | H05.1 | Abstract demographic models with matched ecological scenarios; persistence distributions, censoring and confounders |
| MESH-EXP06.1 | H06.1 | Independent synthetic resemblance/discrepancy paths; preregistered dip/recovery criterion versus monotonic or mismatch-only models |
| MESH-EXP06.2 | H06.2 | Synthetic stimuli and independently defined contextual appraisal in appropriate adult research; incremental held-out predictive value; ethics approval before participant work |
| MESH-EXP06.3 | Exploratory extension of P05 and P06 | Paired multispecies worlds with an introduced near-match response and four conflict/illness settings. Compare founder survival, offspring and lineage persistence. [S8 protocol](protocols/uv-survival.md) |

## Protocol completion template

For each ID record: proposition/prediction; scientific question; model and comparator; assumptions and provenance; independent variables; outcomes and effect thresholds; sample size/power; seeds and replication unit; exclusion/stopping criteria; planned statistical analysis; software version and source path; configuration; raw data; analysis and figure paths; interpretation (support / contradiction / inconclusive); limitations.

No numerical thresholds have yet been selected. Report uncertainty across independent repetitions rather than pseudoreplicated agents. Use preregistration, sensitivity checks, held-out evaluation, model comparison at matched complexity and negative controls. Distinguish model sufficiency from historical causal evidence. Avoid assigning desirability or biological risk from rarity.

![Traceability diagram](../figures/10-experimental-architecture.svg)


## Refinement of EXP04.1 and EXP04.2

MESH-R1 is a reduced illustrative aggregate model, not the biological simulation. Before implementation, specify the neutral exposure statistic and independent evaluation measurement, time unit, context intervention, and sampling plan. For H04.1, vary exposure under matched present context and measure subsequent evaluation and uncertainty. For H04.2, compare models with fixed or one-way expectations, shared context, conventional reciprocal preference–trait and cultural learning, and a coupled candidate. Assess held-out perturbation response, error and model complexity; identify both links, not merely fit aggregate trajectories. Estimate sensitivity to delays, initial conditions and stochastic observation error. A fitted R1 alone does not establish selection, and no model should infer fitness from rarity.
