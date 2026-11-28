# MESH: provisional reciprocal mathematical framework

The equations below are proposed structural models, not a completed or validated theory.

## General state dynamics

Let P_t denote population phenotype/genotype distributions, E_t distributions of evaluative mechanisms and expectations, and C_t environmental/social context. At a conceptual level:

```math
P_{t+1}=\Phi(P_t,E_t,C_t),\qquad E_{t+1}=\Psi(E_t,P_t,C_t).
```

The two equations alone assert a possible coupling, not a novel mathematical result. For explanatory and predictive use, distinguish genetic evaluation parameters G_t, individual learned expectations L_t, cultural information K_t, environment C_t, and demographic state N_t. Joint distributions may be needed: marginal phenotype and preference frequencies can omit correlations.

### Four scales

1. Perception: independent observations, recognition, context-conditioned expectation and discrepancy; affect is a distinct response.
2. Behaviour: context-specific decisions depend on affect, information, incentives and costs; observed actions need not map deterministically from affect.
3. Population: inheritance, variation, demographic processes, learning and cultural transmission change distributions; expose agents to sampled population characteristics rather than a fixed species-wide norm.
4. Macroevolution: explicit demographic histories, environmental variation, persistence and lineage-level sampling. Avoid inferring extinction from individual fitness alone.

Genetic, individual-learning and cultural updates operate on separate clocks. Context may be endogenous where behaviour changes exposures; exogenous ecological variation and stochasticity must also be represented.

### Dynamics and comparisons

For a differentiable deterministic reduction, local stability at an equilibrium can be investigated using the block Jacobian J = [[Phi_P, Phi_E], [Psi_P, Psi_E]]. A stable discrete-time equilibrium requires all eigenvalues to have modulus less than one (in the linearized, hyperbolic case). Off-diagonal blocks represent cross-dependence. Their presence does not establish biological feedback; estimate or justify them independently. Stochastic, nonlinear and demographic models require separate analyses.

Compare the coupled model with fixed expectations, learning-only, conventional preference–trait coevolution, frequency-dependent selection, and gene–culture models. Distinguish lack of fit from non-identifiability; test held-out predictions and ablations. A null or destabilizing coupling must be possible.

## Decision-making under uncertainty

A simple binary risk-decision model compares expected costs of a false alarm versus a missed event. Under zero cost for correct decisions and calibrated posterior probability q, the lower expected-cost cautious action is selected when q exceeds C_FP/(C_FP+C_FN). This is a generic signal-detection result, not specific evidence for MESH. Define costs and ecological outcomes independently; subjective unfamiliarity is not a risk estimate. Include benefits of interaction, uncertainty and other response options as appropriate.

## MESH-UV: two-dimensional response surface

The earlier one-dimensional model becomes a specialized application. Independently define resemblance x, discrepancy d relative to an observer's learned category and context c, baseline affinity F, and evaluation-channel activations R_j. A candidate descriptive surface is

```math
A(x,d,c)=F(x,c)-\sum_j k_j R_j(x,c) D_j(d,c).
```

Here j indexes independently defined reproductive, social, threat and perceptual channels; coefficients are not empirical estimates. A single reproductive channel recovers the earlier candidate. Different stimulus paths d(x) may produce different curves; a valley is not mathematically guaranteed. Explicit activation functions can describe a valley but are not independent evidence that it evolved. An emergent model must not encode the target curve in its reward, stimuli or fitness.

## Preserved earlier MESH-UV mathematical notes

### Original formulation

No equation in this document is validated or finalized.

## Affinity and reproductive evaluation

Let x ∈ [0,1] represent resemblance to a conspecific, F(x) baseline familiarity or affinity, R(x) activation of reproductive evaluation, D(x) perceived discrepancy and k ≥ 0 sensitivity.

```math
A(x)=F(x)-kR(x)D(x)
```

A candidate activation function is:

```math
R(x)=\frac{1}{1+e^{-a(x-t)}}
```

Here t is the activation threshold and a its steepness. The product of rising evaluation and discrepancy that falls near a consistent conspecific can yield a dip. This is an illustrative curve-generating formulation, not independent evidence of emergence.

The derivative is A'(x)=F'(x)-k[R'(x)D(x)+R(x)D'(x)]. A local minimum requires a change from negative to positive slope; a preceding local maximum is required to demonstrate the initial rise and dip. Neither is guaranteed for arbitrary functions.

## Alternative model

A generalized evaluation system could include distinct social, reproductive and threat-related responses, plus perceptual mismatch. These alternatives must be compared on held-out stimuli; a reproduction-specific model is not assumed to be necessary. A conspecific classifier should be calibrated independently of affinity.

## Evolutionary and population modelling boundaries

Represent genotype, phenotype, environment and learned perceptual expectations separately. Heritable sensitivity may vary continuously and incur ordinary behavioural costs. Do not directly reward the presence of aversion or treat unusualness as intrinsic fitness. Independently define environmental processes, stochastic inheritance, mutation, and ecological outcomes. For demographic analysis, use explicit births and deaths rather than a fixed population size that precludes extinction.

The target response must not be encoded into an agent's reward, fitness, or stimulus generator. A fitted sigmoid model can serve as a descriptive comparator, but emergence requires independent training/evolution and testing.

## Operational outcomes

- Sensitivity distribution and its change through generations.
- Perceptual response vs resemblance on held-out, independently generated synthetic stimuli.
- Valley depth, location, and recovery relative to adjacent resemblance levels, with uncertainty.
- Allele/phenotype frequency trajectories and diversity in abstract populations.
- Demographic persistence and survivor-conditioned distributions.

Distinguish negative affect, disgust, fear, familiarity and attractiveness; these are not interchangeable measurements. Causal mechanisms are underdetermined by the curve alone.


## Notation and inference conventions

P is a population state, not necessarily a scalar; E is an evaluation-state distribution; C is context; B is behaviour; A is affect. Use superscripts or explicit indices to distinguish learned, cultural and genetic components. Time steps must specify developmental, generational or demographic units. The derivative and Jacobian conditions in this document are mathematical deductions conditional on differentiability and model form, not evidence of the proposed biological processes.

![Feedback schematic](../figures/05-population-feedback.svg)

A scientific model must define causal links, state spaces, measurement processes, and identifiability conditions before parameter fitting. A scalar affinity model is not the general MESH model. The application-specific illustrative surface is documented in [MESH-UV](../applications/mesh-uv/README.md).
