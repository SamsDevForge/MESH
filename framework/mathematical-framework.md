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

## Explicit bounded reciprocal model (MESH-R1)

This is a reduced dynamical model of aggregate states, independent of MESH-UV. It is not an inheritance model or a model of the fitness of human phenotypes. Let \(p_t\in[0,1]\) be an independently measured normalized population/exposure statistic for an abstract system (e.g. the composition of encountered neutral features), and \(e_t\in[0,1]\) an aggregate evaluation statistic measured separately from action. A time step is fixed within a study; its biological duration is not assumed. Context is held constant for the following deductions.

Define \(S(z)=1/(1+\exp(-z))\). For finite \(u,v,b,g\), rates \(0<\alpha,\beta\leq1\), and integer delay \(d\geq0\), consider

\[
p_{t+1}=(1-\alpha)p_t+\alpha S(u+b e_t),
\qquad
e_{t+1}=(1-\beta)e_t+\beta S(v+g p_{t-d}).
\]

Here \(u,v\) represent context and background processes, \(b,g\) are signed aggregate response coefficients, and \(\alpha,\beta\) describe rates of relaxation. The rates do not directly encode selection coefficients. The first link summarizes an effective state response; it must eventually be derived or estimated from independently specified ecological, transmission and behavioural processes. Neither coefficient is assumed positive. Set initial histories \(p_{-d},\ldots,p_0,e_0\) inside the unit interval. Convexity of each update and \(0<S<1\) imply boundedness by induction. The model imposes no target optimum, assigns no intrinsic disadvantage to rarity and contains no demographic or mortality mechanism.

### Equilibria and weak coupling

At a fixed point \(p^*=S(u+b e^*)\) and \(e^*=S(v+g p^*)\); the delay and rates do not change these equations. Substitution gives the continuous self-map \(T(p)=S(u+bS(v+gp))\). Since \(T(0)>0\) and \(T(1)<1\), at least one equilibrium exists. Since \(S'\le 1/4\), \(|T'|\le |bg|/16\). Thus \(|bg|<16\) is sufficient for a unique equilibrium by contraction of this scalar fixed-point map; it is not asserted to be a necessary condition or a proof of global stability for every delayed dynamical system.

Write \(s_p=p^*(1-p^*)\), \(s_e=e^*(1-e^*)\), and \(K=bg s_p s_e\), the local loop gain. On a regular equilibrium branch \(K\ne1\), implicit differentiation with respect to \(u\) at fixed other parameters gives

\[
\frac{\partial p^*}{\partial u}=\frac{s_p}{1-K},\qquad
\frac{\partial e^*}{\partial u}=\frac{g s_e s_p}{1-K}.
\]

Positive loop gain below one amplifies the local equilibrium response relative to holding the second state fixed; negative gain attenuates it. The formula is local, not a statement about fitness. Near \(K=1\) the derivative may become large and linear inference may fail. If \(b=0\) or \(g=0\) the reciprocal loop vanishes even if one-way effects persist. Saturation (\(s_p\) or \(s_e\) small) also reduces local gain.

### Local stability without delay

For \(d=0\), perturbations around an interior equilibrium have Jacobian

\[
J=\begin{pmatrix}1-\alpha&\alpha b s_p\\
\beta g s_e&1-\beta\end{pmatrix}.
\]

The characteristic polynomial is \(\lambda^2-\tau\lambda+\Delta\), where
\(\tau=2-\alpha-\beta\) and \(\Delta=(1-\alpha)(1-\beta)-\alpha\beta K\).
The strict real-coefficient quadratic Schur conditions are

\[
1-\tau+\Delta=\alpha\beta(1-K)>0,
\]
\[
1+\tau+\Delta=4-2\alpha-2\beta+\alpha\beta(1-K)>0,
\]
\[
1-\Delta=\alpha+\beta-\alpha\beta+\alpha\beta K>0.
\]

For the allowed rates these reduce to \(1-1/\alpha-1/\beta<K<1\). Strict inequalities imply local asymptotic stability; equality needs nonlinear or higher-order analysis, and an eigenvalue outside the unit disk implies instability. Oscillation or overshoot is possible, not guaranteed, for negative feedback; the discriminant \(\tau^2-4\Delta\) distinguishes real from complex-conjugate linear modes. Positive feedback need not be unstable and negative feedback need not be stable.

### Delay, history and stochasticity

For \(d\ge1\), eliminating the two linearized state amplitudes gives the characteristic equation

\[
\lambda^d[\lambda-(1-\alpha)][\lambda-(1-\beta)]-\alpha\beta K=0.
\]

Its roots (with multiplicity) determine local stability of the augmented history state. A delay changes the spectrum without changing the fixed-point equation. A small learning rate or delay can produce lag between observations and evaluation after a context shift; the magnitude and sign must be calculated for a defined perturbation. A different starting state can change the transient; persistent path dependence requires multiple attracting states or other memory, not merely slow convergence. Multiple equilibria are possible in a saturating map but are not inferred from the existence of a single unstable fixed point.

A possible stochastic observation model is \(\widehat p_t=M_t/m_t\), with \(M_t\mid p_t\sim\mathrm{Binomial}(m_t,p_t)\) for independently sampled abstract encounters and known sample size \(m_t\). Then \(E[\widehat p_t\mid p_t]=p_t\) and \(\mathrm{Var}(\widehat p_t\mid p_t)=p_t(1-p_t)/m_t\). This models sampling noise, not genetic drift. Process stochasticity, demographic events and inheritance require separate state transitions; confidence intervals must distinguish measurement noise from process noise. Model identification requires independent temporal observations of both states and controlled exposure or context variation; joint trajectories alone do not establish causal direction.

### Interpretation and limits

R1 supplies conditional mathematical deductions about aggregate feedback, not evidence that affect influences biological selection. Its form overlaps generic reciprocal dynamical systems. Frequency dependence may enter through the exposure statistic, but a biological frequency-dependent selection model requires explicit transmission and fitness mechanisms. No extinction or divergence result follows solely from R1. To connect it to P04, independently measure the mediating affect/behaviour link and compare R1 with one-way, shared-context and established coevolutionary models using held-out perturbations. To connect it to P03 or P05, independently justify the ecological and inheritance or demographic link rather than interpreting a scalar statistic as genetic or population fitness.

**Boundary conditions:** no heritable variation implies no inferred genetic transmission from this loop; purely learned evaluation may still change behaviour or exposure. Random mating removes a mate-preference route but not all ecological or social routes. Solitary systems can support exposure–evaluation feedback without conspecific affiliation. No evaluative capacity or no consequential behavioural link makes that route absent. Rapid external context change can dominate the loop; near-zero coupling can be scientifically negligible. These are limits, not exceptions added to save the hypothesis.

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
