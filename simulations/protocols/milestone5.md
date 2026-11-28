# Lag, persistence, and synthetic perception

Three exploratory studies extend the verified models through separate interventions. The versioned configuration records the model horizons, independent replication counts, and uncertainty settings. [Run command](../README.md) · [Experiment registry](../experiments.md)

## S5 · Lag and divergence

In MESH-R1, matched populations share an initial state and start eight updates before either pulse. Opposite intercept changes begin at update 8, last 8 or 24 updates, and then return to the same environment. Cross four coupling regimes, two learning rates, delays of zero and four, and three shared starts. Repeat with identical histories. The max absolute difference across exposure and evaluation defines separation. The lag is the difference between the first threshold crossings, measured only while the environments differ. The default crossing threshold is 0.05.

At reunion, compute integrated separation and the first point from which the remaining observed gap stays within 0.015. Repeat this calculation through 60 and 480 updates. Blank settling times mean the observation window ends while a gap remains or reappears. Call distinct basins only after identifying two stable equilibria for the same final model, checking the endpoint residual and delayed history, and finding that the trajectories converge to different branches. The separate basin sweep starts 19 populations at equal exposure and evaluation values under one unchanged parameter set.

In a finite version, replace the expected census update with a binomial draw over 160 marker states, with symmetric mutation. The paired perturbation arms share the sampling quantiles. The uncoupled neutral reference draws independent Wright–Fisher histories from an identical starting frequency. The aggregate stochastic results describe finite population process noise. [MESH-R1 equations](../../framework/mathematical-framework.md)

## S6 · Lineage persistence

Simulate 160 independently seeded blocks with matched founders, resource availability, and random streams in all feedback arms. Each block experiences two low-resource shocks. Adults draw survival and recruitment separately. Survival and recruitment depend on resource availability per capita and, when present, an individual cooperation cost. Benefits multiply available resources by one plus the regime's benefit coefficient times the fraction cooperating. Newborn slots are limited by resources, available parents, and capacity. Newborns inherit a neutral marker and sensitivity, with symmetric marker mutation. Migration is zero and an extinct lineage stays at size zero.

The ecology-only arm omits cooperation. The zero-feedback arm cooperates at a fixed propensity. The feedback arm modifies the propensity using inherited sensitivity and a learned expectation of previous cooperation. Run three regimes with paired benefit and cost coefficients of (0.90, 0.025), (0, 0), and (0, 0.22). The neutral regime isolates demography from cooperation, so matching random draws should give identical size trajectories.

Use extinction time censored administratively at generation 72 to compute restricted mean survival time. The contrast is paired by founder and shock block. Report survival curves, the number right-censored, and the share that regain their pre-shock abundance after the first shock among lineages alive at shock entry. Founder comparisons contrast the original trait distribution of all founders with the founders of lineages present at the horizon. Bootstrap independent blocks for intervals. Survivor-conditioned intervals use resamples containing at least one survivor and report how many such resamples exist.

## S7 · Synthetic affinity and task appraisal

Each training run fits category recognition on ordinary labeled shapes. The outcome evaluators then learn from task success with separate stochastic gates for geometric alignment and motion stability. A synthetic replication task uses an additional compatibility gate. The observed compatibility measurement is a property of the task interface and exists independently of affinity and the eventual pass draw. Category-only prediction sees recognition, familiarity, and task context. Perceptual mismatch adds observed motion discrepancy and its familiarity interaction. Appraisal adds the task-specific compatibility term. After training, freeze the models and measure affinity as predicted task success minus a constant engagement cost of 0.30.

Allocate independent discovery families and held-out families. Within a family, cross four resemblance levels, four motion discrepancy levels, two familiarity levels, and two task contexts with 18 renderings per cell. Record both latent and realized shape–discrepancy correlations. Use the complete set of 24 discrepancy orders across four ascending resemblance regions. Include four fixed-discrepancy paths, one fixed-resemblance path, and a constant stimulus. Training receives neither test paths nor valley labels. The manuscript’s explicit response surface is an illustrative comparator in its own units. [MESH-UV manuscript](../../manuscripts/mesh-uv/index.qmd)

Set the minimum meaningful effect to the larger of 0.015 and the 95th percentile of discovery-family mean absolute differences between duplicate rendered panels. Freeze that threshold before scoring the held-out families. For each learned evaluation and task context, require the lower simultaneous confidence limit to exceed the threshold for the initial rise, central dip, and recovery. Use the maximum centered deviation across all paths and all three contrasts within that model and context. Resample independent training runs and stimulus families on separate axes. Report the predictor-specific held-out log loss and the paired benefit of adding compatibility. The replication task provides synthetic preparation for EXP06.2. Adult appraisal, reproductive relevance, and human-affinity measurements remain separate empirical questions.

## Reproducible artifacts

| Study | Outputs |
|---|---|
| Lag and divergence | Factorial case summaries, reference trajectories, basin endpoints, finite-population worlds, and the reunion figure |
| Lineage persistence | Event counts, extinction and recovery outcomes, survival curves, founder distributions, paired survival-time contrasts, and the survival figure |
| Synthetic perception | Training coefficients, discovery calibration, balanced stimulus observations, family-level held-out loss, response surfaces, path-level confidence limits, and the offline path viewer |

The bundle records source revision and hashes, resolved settings, input seeds, dependency versions, and checksums of CSV, PNG, PDF, and HTML outputs.
