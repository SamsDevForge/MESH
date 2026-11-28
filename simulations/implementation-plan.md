# MESH simulation implementation plan

This plan documents the design of S0–S7 from research revision `78222dc`. S0 verifies the numerical implementation of MESH-R1. The central scientific comparison tests whether the P04 design can distinguish reciprocal feedback, one-way learning, and apparent association caused by shared context. The repository's proposition, prediction, and experiment IDs identify scientific claims. [Mathematical framework](../framework/mathematical-framework.md) · [Experiment registry](experiments.md) · [Prediction registry](../framework/predictions.md) · [Run commands](README.md)

## Execution order

| Milestone | Work | Evidence needed to proceed |
|---|---|---|
| 1. Verify the mathematics | S0, a small command-line runner, reference calculations, and figures | Reproduce the numerical fixtures and stability checks below from a clean checkout |
| 2. Trace one encounter end to end | Minimum agent, environment, inheritance, and observation code from S1–S3. Pilot the exposure intervention in S4 | Replay a seeded population and trace an encounter from observation through action to an offspring record. Pass the neutral and no-learning checks |
| 3. Test the component mechanisms | Complete S1–S3. Implement and verify the published preference–trait comparator. Complete both directional interventions for S4 | Recover known effects in positive controls and quantify spurious effects and uncertainty in negative controls |
| 4. Run the flagship comparison | S4, including rival data generators, held-out interventions, and sensitivity analysis | A reproducible comparison for each generator, including ties, failures, and conditions where the mechanisms cannot be distinguished |
| 5. Extend the model | S5 after S4. S6 after demographic event accounting works. S7 can begin once S1/S2 expose a trained evaluator that can be frozen and tested | A separate protocol, control, and result bundle for each extension |
| 6. Report | Reproduce selected runs, finalize analysis and figures, and link findings to the registry | A reader can trace each claim to the exact protocol, inputs, code, raw output, and uncertainty estimate |

Start S4 early by building its smallest exposure intervention. Complete its scientific comparison after the agent mechanisms and the conventional baseline have passed their own tests. A valid null or adverse result completes a milestone. An implementation error calls for a repair and rerun. An inability to distinguish two mechanisms is a result worth reporting.

## 1. S0 — MESH-R1 mathematical verification

Implement the synchronous updates in double precision. Both updates read the previous state. Supply the entire initial exposure history from time `-d` through zero and an initial evaluation value. Define one time step as a model update. Use a numerically stable logistic function.

```text
p[t+1] = (1-alpha) * p[t] + alpha * sigmoid(u + b * e[t])
e[t+1] = (1-beta)  * e[t] + beta  * sigmoid(v + g * p[t-d])
```

Expose `u, v, b, g, alpha, beta, d`, initial history, horizon, and optional intervention schedule in a config. Validate finite inputs, states in [0,1], rates in (0,1], and a nonnegative integer delay. Keep latent states separate from optional binomial encounter observations with a specified sample size. The sampling layer must leave the latent trajectory unchanged.

| Verification case | Independent expected result |
|---|---|
| Exact uncoupled step | With `u=v=b=g=0`, `alpha=0.25`, `beta=0.5`, `p0=0.2`, and `e0=0.8`, the next state is `(0.275, 0.65)`. At any time each deviation from 0.5 decays by its own factor `(1-rate)^t` |
| Direction and delay | Zero each coupling separately, then perturb its input. Check which output changes and the first affected time step. For a pulse applied to `p[0]`, the first direct evaluation response is at `e[d+1]`. Include an asymmetric initial history to catch indexing errors |
| Equilibria | Setting `u=-b/2` and `v=-g/2` gives an exact equilibrium at `(0.5,0.5)` for every allowed rate and delay with constant equilibrium history. Compare a separate root solver's residuals with forward iterations in attracting cases. Scan multiple starts and branches for strong coupling |
| Stability | Compute `K=b*g*p*(1-p)*e*(1-e)` at each equilibrium. At zero delay compare numerical eigenvalues against `1-1/alpha-1/beta < K < 1`. With delay, compare the augmented Jacobian spectrum to the roots of the manuscript's characteristic polynomial. Use small local perturbations as a third check. Flag boundary cases separately |
| Sensitivity and bounds | Check bounds across sign combinations and unequal rates. Compare the analytic equilibrium response `dp*/du = p*(1-p*)/(1-K)` with a central difference on the same regular branch. Exercise positive, negative, zero, and saturated coupling. Treat `abs(b*g)<16` as a sufficient uniqueness condition |

Start with an absolute tolerance of `1e-12` for the one-step fixture and a residual tolerance of `1e-9` for well-conditioned roots. Log tolerance, step size, horizon, distance to the stability boundary, and convergence status. A finite-horizon endpoint is only labeled an equilibrium after a residual check. The numbers displayed in the pasted demonstrations lack a full parameter and history specification. Use the explicit fixtures above as regression targets.

**Deliverables.** Save time series, equilibrium branches, phase portraits, stability diagrams, sensitivity heatmaps, delay-response plots, and a table of analytical and numerical differences. Include one stable case, one unstable equilibrium, one delayed case, and both one-way ablations. After the headless runner passes, add a small interactive demonstration for the two couplings, rates, delay, and history. Display all defaults, including the intercepts. Verify a selected point against the same runner. Describe the figures as mathematical verification associated with P04.

## 2. Shared engine and measurements

Use one Python package within `simulations/`. The following are proposed paths to create as each milestone needs them.

| Path | Responsibility |
|---|---|
| `simulations/pyproject.toml`, `simulations/src/mesh_sim/` | Installable package, module entry point, config validation, and run metadata |
| `simulations/src/mesh_sim/models/` and `simulations/src/mesh_sim/core/` | R1 and comparator implementations. Shared encounter sampling, observation, learning, decision, inheritance, and demographic updates |
| `simulations/configurations/` and `simulations/protocols/` | Versioned smoke, pilot, and confirmatory settings. One protocol per registered experiment, with cross-references for shared work |
| `simulations/analysis/` and `simulations/tests/` | Scoring, plotting, independent reference calculations, mechanism tests, and end-to-end smoke tests |
| `results/` | Per-experiment result index and reproducible bundles following the repository's existing conventions |

Target Python 3.12 to match the repository workflow. Start with NumPy, SciPy, Matplotlib, and pytest. Align shared dependencies with the figure generator and record a reproducible environment. CSV and JSON suffice for S0. Add Parquet for large event tables when S1–S4 need it. Add Numba only for a measured bottleneck and compare accelerated output to the reference implementation. An interactive viewer or notebook reads saved outputs or calls the tested model functions. The command line remains sufficient to reproduce every research figure.

**First agent model.** Use a neutral synthetic marker with two values, imperfect observation, two abstract resource patches, and a context-dependent resource schedule. Define patch yields and encounter sampling separately from marker prevalence. Initially use a simple haploid transmission rule with a specified mutation probability. Record any extension needed by a published genetic comparator, including recombination and the joint trait–preference distribution. These are pilot choices open to replacement before confirmatory runs.

Give each agent a finite number of encounters. In the S1 resource task, accepting an encounter exposes the agent to that patch's independently drawn yield. In the S3/S4 pairing task, accepting an encounter can form a pair. Sample offspring from formed pairs under the declared resource and inheritance rules. A neutral marker can then change in frequency through pair formation even when it has no effect on patch yield. Record the pairs that were available as well as the pairs that formed. This makes the encounter opportunity, decision, and transmission effects separately observable.

| Quantity | Operational measurement in the pilot |
|---|---|
| Population and exposure | Record census marker frequency and the frequency actually encountered by focal agents. Use externally scheduled exposure panels for interventions. Biased encounters can make the two frequencies differ |
| Expectation and discrepancy | Store each agent's pre-encounter predicted cue distribution and the discrepancy of a noisy observation from it. Record context and familiarity separately |
| Evaluation | Obtain a pre-action signed response on a fixed panel of synthetic probes with learning disabled and no feedback to the live agent. Record latent sensitivity and the observable probe readout separately. Specify any rescaling to R1's [0,1] interval |
| Behavior and consequences | Log the perceived cue, pre-action state, decision probability, realized action, and independently generated resource outcome. Record realized offspring and parentage at the reproduction step. Keep probe trials out of fitness accounting |
| Clocks and transmission | Update individual learning between encounters, inherited parameters at generation boundaries, and social information on a declared schedule in cultural-learning arms. Record what resets or is inherited for newborns |

**Update order.** Draw the environment and encounters → observe noisy cues → retrieve the previous expectation and measure evaluation → sample an action → draw the ecological outcome → update learning → perform any scheduled reproduction, inheritance, and demographic events → record census state. Save phase and time indices. Snapshot interacting agents before updating them, or explicitly model and test asynchronous ordering. Keep shared environmental shocks and sampling randomness on separate seeded streams.

**Engine checks.** Verify population counts, parentage, mutation endpoints, deterministic replay, and absence of information from future observations. In a neutral fixed-size haploid Wright–Fisher control without mutation or migration, the next-generation frequency has expectation `p` and variance `p*(1-p)/N`. Compare ensembles to those moments with Monte Carlo uncertainty. Freeze learning and verify repeated exposure leaves learned state unchanged. Force identical actions in agents with different evaluations and verify the outcome distribution agrees under matched ecology. Use tiny explicit event traces to debug failures.

## 3. Experiment specifications

### S1 — Emergence of evaluation · P01 / MESH-EXP01.1

Compare random choice, fixed recognition, learned expectations, heritable sensory or sensitivity parameters alone, and learning plus heritable variation. Cross cue reliability with stable and changing resource regimes. Fitness accrues from independent resource outcomes. Freeze evaluators at checkpoints and present the same held-out panels to each arm. Use a common rearing environment for offspring and reset individual learning to distinguish inherited changes from exposure history.

Primary outcome is held-out evaluation-response prediction across exposure or inheritance conditions. Also report sensitivity, cue-prediction accuracy, decision costs, and changes across generations. Include an uninformative-cue regime and a regime with heritability switched off. Name the capacities supplied by the programmer and the response property measured after learning or selection. If a response function is supplied, the claim concerns change in its sensitivity or use.

### S2 — Behavioral mediation · P02 / MESH-EXP02.1

On matched encounters, forecast approach or choice using recognition, expectation, context, and incentives. Compare against the same predictors plus the independently recorded pre-action evaluation. Use held-out log loss and report calibration. Run a matched intervention that freezes or randomizes the evaluation input while preserving cues and incentives. Include worlds where incentives alone determine the action and worlds with a known evaluation contribution.

Deliver paired changes in predictive loss and action probabilities, alongside cases where the evaluation readout is redundant or noisy. An internal variable that fully defines the action would make prediction trivial. Keep the fitted models restricted to the stated observable measurements.

### S3 — Phenotypic dynamics · P03 / MESH-EXP03.1

Follow the synthetic marker under drift, ecological selection, ordinary preference–trait dynamics, and evaluation-mediated behavior. Vary inheritance, mutation, and ecological conditions independently. Use identical starting frequencies and matched environmental schedules. Include random mating and a shuffled marker–ecology relationship. Log the realized path from action to parentage to offspring frequency.

Primary outcome is held-out trait-frequency trajectory error over prespecified generations. Also report diversity, phenotypic variance, and between-replicate variability. Deliver neutral-moment checks and a control where behavioral exposure shifts while the inherited frequency stays constant in expectation. Keep census distributions and encounter distributions in each result.

### S4 — Reciprocal evolution · P04 / MESH-EXP04.1 and MESH-EXP04.2

| Test | Intervention | Primary comparison |
|---|---|---|
| Exposure → evaluation, EXP04.1 | Randomize prior exposure composition across independently initialized populations. Match exposure count, current probe, familiarity controls, and immediate context. Measure before, after, and after a fixed washout | Between-arm difference in change in pre-action probe evaluation, with a frozen-learning control |
| Evaluation → future composition, part of EXP04.2 | Randomly enable or sever the evaluation input to the decision rule in paired worlds. Hold initial population, encounter opportunities, incentives, and exogenous ecology matched. Let later exposure and census composition evolve | Effect on actions, then on parentage, later census frequency, and encountered frequency at prespecified horizons |
| Incremental prediction, EXP04.2 | Fit models during discovery. Test on unseen context changes, exposure interventions, histories, and replicate seeds | Paired held-out trajectory loss on the same observable target, horizons, and scales across all models |

Implement both links off, each one-way arm, and both links on. Include a shared-context-only generator, a conventional reciprocal preference–trait model, a frequency-dependent preference model, and a cultural-learning comparator. For the conventional comparator, a two-locus implementation following Kirkpatrick is a concrete starting point. Document the mapping from its states, inheritance, and preference assumptions to the synthetic population. Reproduce a published limiting case or independently computed recurrence before comparison. [Kirkpatrick, 1982](https://doi.org/10.1111/j.1558-5646.1982.tb05003.x) · [Repository comparison of prior theories](../literature/originality-assessment.md)

Use a generator-by-fitted-model matrix. Generate data independently under each major rival as well as under MESH, and fit every candidate to every generator. Give competitors the same observed information, training data, tuning budget, forecast horizon, and environmental inputs. Report parameter counts and losses by generator. A practical primary score is mean squared error of forecast census marker frequency averaged over fixed horizons within each replicate. Probe prediction and encounter-frequency loss are secondary. Publish how often MESH appears to win in shared-cause and conventional worlds, and when near-equivalent models tie. Results on synthetic worlds establish which mechanisms these experiments can distinguish under their assumptions.

### S5 — Lag and divergence · P04 / extension of EXP04.1 and EXP04.2

Start matched populations in a shared state, expose them to different histories, then reunite them under a common environment. Cross the perturbation duration and sign with learning rate, feedback strength, and delay. Compare with one-way learning, neutral divergence, and identical-history controls. Measure response lag relative to the known perturbation time, integrated separation after reunion, and time to a prespecified tolerance.

Extend the follow-up window and repeat from different starting states. Check whether apparent persistence resolves under longer follow-up, stochastic drift, or slow learning. For claims of multiple attracting states in a deterministic reduction, demonstrate distinct basins under identical final parameters. Label unresolved convergence at the horizon explicitly.

### S6 — Lineage persistence · P05 / MESH-EXP05.1

Introduce explicit births and deaths, finite resources, demographic randomness, and optional cooperation. Track independently founded lineages under matched ecological shocks. Begin with zero migration and absorbing extinction. In migration scenarios, specify the distinction between local disappearance, recolonization, and termination of a lineage before running. Record initial conditions and the last observation for every lineage.

Primary outcome is the difference in restricted mean persistence time through a fixed horizon. Report survival curves, right-censoring, recovery after shocks, and the difference between the initial marker or sensitivity distribution of all founders and of founders whose lineages survive. Compare zero feedback, ecology-only, and feedback arms where cooperation can carry benefits or costs. Check event accounting and fixtures with known extinction or censoring times. If lineages share an environment or ancestry, account for that grouping in the uncertainty analysis.

### S7 — Uncanny valley emergence · P06 / MESH-EXP06.1 and synthetic preparation for MESH-EXP06.2

Train category recognition on ordinary synthetic exemplars, then freeze the evaluator. Generate held-out stimulus families that vary resemblance, within-category discrepancy, familiarity, and context independently. For example, a category's overall shape can vary independently of the consistency between two moving features. Record realized cue distributions and check that the generator preserves the intended independent variation. Balance test conditions across families and use paths chosen before inspecting responses.

Compare monotonic affinity, perceptual mismatch or expertise alone, and independently specified appraisal channels. In a synthetic reproductive-context arm, define relevance through the task assigned to the observer and measure it independently of affinity. Measure the held-out incremental contribution of that channel. The registry's human adult appraisal question remains an empirical study with its own measurements and review requirements.

Predefine four ordered resemblance regions for a path and the three signed contrasts for initial rise, dip, and recovery. Set minimum effect sizes and joint uncertainty criteria on discovery data before opening the test families. Include paths designed to vary only resemblance or only discrepancy, and constant or monotonic negative controls. Deliver response surfaces, path-level contrasts, null paths, and uncertainty by stimulus family and independent training run. Keep the manuscript's explicit affinity equation as a descriptive comparator. Train agents from ordinary task outcomes without a valley term in rewards, stimulus selection, or model selection. A small viewer can show held-out paths alongside the explicitly labeled mathematical illustration. [MESH-UV manuscript](../manuscripts/mesh-uv/index.qmd)

## 4. Protocols, replication, and evidence

For each experiment, fill an ADEMP record covering aims, data-generating mechanisms, estimands, methods, and performance measures. Record the unit, intervention, comparator, primary horizon, and the smallest effect that matters in its natural units. Use an ODD description for the shared agent model, including scheduling, initialization, inputs, and submodels. Each experiment can describe its departures from that shared model. [Morris, White, and Crowther on ADEMP](https://doi.org/10.1002/sim.8086) · [Grimm et al. on ODD](https://doi.org/10.18564/jasss.4259)

1. **Separate exploration and confirmation.** Split by independent worlds, interventions, or stimulus families. Splitting rows from one trajectory leaks information. Reserve test scenarios and seeds before tuning. Freeze the observation scheme, fitting budget, comparator list, effect thresholds, exclusions, analysis, and stopping rule before confirmatory runs. If the protocol changes, version it and reserve a fresh test set.
2. **Budget using pilot uncertainty.** Start agent smoke tests with tens of individuals and a few ticks. A development pilot can use 100–500 individuals, 100–500 generations where relevant, and 10–20 independent worlds. Measure runtime, peak memory, and bytes per replicate first. For a paired mean difference with pilot standard deviation `s`, a target Monte Carlo standard error `m` gives a first replication estimate of `ceil((s/m)^2)`. Use design-specific calculations for power, rare events, or censored outcomes. The larger ranges in the proposal are candidate scales.
3. **Pair and resample at the right level.** Share exogenous worlds across model arms and keep learning, reproduction, observation, and stimulus streams distinct. Bootstrap paired independent worlds for trajectory contrasts. For S7 account for training runs and stimulus families. Report effect estimates, uncertainty intervals, and Monte Carlo error. Predeclare the primary contrast and the treatment of multiple secondary tests.
4. **Classify outcomes in advance.** For predictive gain define `loss(comparator) - loss(candidate)` so the sign is unambiguous. Compare its uncertainty interval with a prespecified meaningful margin and equivalence region. Record superiority, practically equivalent performance, a contrary result, or insufficient precision as warranted. Report each rival's outcome and false discoveries in null worlds. Give the author the pilot estimates and units needed to select consequential scientific margins. S0 engineering tolerances can be set immediately.
5. **Keep evidence traceable.** Save experiment and model IDs, code revision and dirty-tree status, dependency versions, full config and hash, seed derivation, units, run status, runtime, and environment. Keep raw and derived tables separately, plus the analysis command, plots, and a short interpretation. Key runs by config, code, replicate, and scenario. Write a completion marker only after outputs validate. Retries reproduce an interrupted replicate and preserve earlier failures. Index artifacts and checksums in the results registry, including null outcomes. [Results conventions](../results/README.md) · [Evidence classes](../framework/evidence.md)

**Interpretation at release.** Agreement with R1's equations verifies an implementation. Recovery of a mechanism in synthetic worlds establishes conditional sufficiency and identifies where the design has power. Additional predictive value for a biological system would require independently collected observations of exposure, evaluation, action, and later composition, with competing models scored on held-out perturbations or populations. Keep that empirical question open when writing the simulation conclusions. [Foundational manuscript](../manuscripts/mesh-foundations/index.qmd)
