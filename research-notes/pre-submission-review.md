# Simulation robustness and limitations

These checks use the exploratory simulation evidence at [d518880](https://github.com/SamsDevForge/MESH/commit/bdd9db1287c9c331f52b281d132b7bd134e13108).

## Findings and disposition

| Finding | Disposition |
|---|---|
| The mixed-history intervention contributed disproportionately to the pooled P04 gain | Recomputed from the original world scores. Added the excluded-family result to the foundations draft |
| Sole-win counts depend on the census-error margin, especially under weak feedback or shared context | Reported the sensitivity below. Carry the margin forward as an exploratory simulation convention |
| Counts of qualifying UV paths describe overlapping sequences on a common factorial grid | Clarified that the inference resamples stimulus families and training runs. The 24 paths provide a descriptive denominator |
| Infant looking time, ratings of facial distortions, and trained responses to novel objects measure different outcomes | Clarified the prior-art paragraph and added the DOI and issue for the facial distortion study |
| The UV compatibility gain responds to a gate specified in the synthetic task | Keep it as a demonstration of incremental prediction in that generator. Independent adult appraisal measures are the subject of EXP06.2 |
| The lineage results reverse sign across ecological regimes and control arms | Retain both comparators in review. Restricted mean survival is measured through generation 72 and depends on the simulated resources, births, deaths, and cooperation costs |

## P04 stress checks

The supplemental audit holds the archived fits fixed, uses the reference measurement noise of 0.015, and recomputes census-error differences from archived world-level predictions. The gain is the frequency-dependent forecast's MSE minus the reciprocal forecast's MSE. Omitting mixed history is a post hoc sensitivity analysis. Its bootstrap resamples worlds within the remaining intervention families.

| Generator and analysis | Worlds | Sole wins at margin 0 | At 0.0001 | At 0.001 | Mean gain over frequency dependence |
|---|---:|---:|---:|---:|---:|
| Reference reciprocal, all families | 120 | 98 | 98 | 98 | 0.09569 |
| Reference reciprocal, excluding mixed history | 96 | 74 | 74 | 74 | 0.04284 |
| Weak reciprocal, all families | 120 | 35 | 32 | 23 | 0.00161 |
| Reference shared context, all families | 120 | 18 | 11 | 5 | −0.00103 |
| Reference preference–trait, all families | 120 | 1 | 1 | 0 | 0.00476 |

The last row's gain compares with frequency dependence. The sole-win count compares with every forecaster, including the conventional preference–trait model appropriate to that generator. Recovery varies with testing design, grouping assumptions, and decision margin. A biological study will require a prospectively justified margin and an independently measured evaluation process.

```sh
python manuscripts/review_robustness.py --root results/local
```

The script verifies the original bundle checksums before reading scores. The [computational audit](computational-audit.md) supplies the source revisions and reconstruction commands.

## Prior art checked

- The foundational drafts distinguish preference–trait coevolution, frequency-dependent mating, and cultural niche construction from the additional measured intermediary proposed in P04. This is a targeted comparison. Broad originality and exhaustiveness still require an independent literature assessment. [Lande](https://doi.org/10.1073/pnas.78.6.3721) · [Kirkpatrick](https://doi.org/10.1111/j.1558-5646.1982.tb05003.x) · [Otto, Servedio, and Nuismer](https://doi.org/10.1534/genetics.107.084418) · [Laland, Odling-Smee, and Feldman](https://doi.org/10.1046/j.1420-9101.2001.00262.x)
- Perceptual consistency, experience with faces, and training on novel object categories provide empirical alternatives worth testing. Looking-time outcomes in infancy and adult ratings answer different questions. Laue's article provides a conceptual antecedent for a reproductive appraisal account. [MacDorman and Chattopadhyay](https://doi.org/10.1016/j.cognition.2015.09.019) · [Lewkowicz and Ghazanfar](https://doi.org/10.1002/dev.20583) · [Diel and Lewis on facial distortion](https://doi.org/10.1167/jov.22.4.14) · [Diel and Lewis on learned expertise](https://doi.org/10.1371/journal.pone.0273861) · [Laue](https://doi.org/10.3390/mti1010002)

