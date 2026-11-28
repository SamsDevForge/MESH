# Provisional mathematical framework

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
