# EXP06.3 · Ecological sensitivity and repeated introductions

The follow-up compares near-match avoidance with contact-matched general caution
and a shuffled cue in the existing three-species model. The [original protocol](uv-survival.md)
defines the encounter rules, ordinary warnings, synthetic illness and inherited
response. The [versioned settings](../configurations/uv-ecology-followup.toml)
fix the ecologies, seeds, endpoints, and precision target.

## Ecologies

Each row changes one feature of the reference ecology. All six cross the four
pressure settings with baseline, valley, caution, and shuffled-cue arms.
The illness process uses the same abstract transition rules in every row.

| Ecology | Change from reference | Introduction schedules |
|---|---|---|
| Reference | Original appearance, recruitment and 24-tick follow-up | Pulse and repeated |
| Convergent appearance | Both kinds of interspecies pairing more often produce near-matches | Pulse |
| Cue-independent conflict | Each pair has the same 0.24 conflict probability, irrespective of species or cues. This includes conspecific pairs and approximates the reference marginal hazard in the initial population | Pulse and repeated |
| Scarce recruitment | The shared budget supports at most four births per tick | Pulse |
| Lower safe-contact benefit | The increase in recruitment eligibility from safe contact falls from 0.32 to 0.16 | Pulse |
| Longer follow-up | The horizon increases from 24 to 40 ticks | Pulse |

The domestic-hen experiments count aggression or pecks received by birds with
altered cues. EXP06.3 measures survival and reproduction of simulated
individuals whose own approach rule changes. The two comparisons assign the
behavior and its consequences to different roles in the interaction. [Animal experiments](../../literature/review.md#cue-dependent-social-responses-in-animals)

In each ecology and schedule, 32 discovery worlds determine the general-caution
scale by matching the expected mutual contact rate of the valley rule. The
scale stays fixed across the four pressure settings in 320 separate evaluation
worlds. Arms and ecologies use the same world seed block. A pilot standard
deviation of 1.449 ticks across paired worlds implied 210 eligible worlds at
the 0.10-tick Monte Carlo standard error target. The larger generated sample
allows for empty cohorts. Report achieved precision even where the design
misses its target.

## Cohort definitions

For the pulse, designated founders enter at tick zero. For repeated
introductions, consider batches of conspecific newborns with noncarrier
parents after each birth update through tick 12. Randomly pair eligible
newborns within that species and tick. Each pair has a chance of 0.08 of
contributing one randomly designated origin and one matched contemporary.
Both clocks start at birth. Each origin has a unique individual ID, and its
descendants inherit that origin. The same draw schedule assigns sham labels
in the baseline. Follow both individuals through age 12 and retain extinct
lineages. This sampling design describes lineages that arise among paired
births. Earlier behavior can change who is born and eligible in each arm.

The primary endpoint is restricted individual survival in ticks. Birth and
death records also identify direct offspring, lineage persistence through
the census, and the time at risk for illness and conflict counts per 100
person-ticks. Lineage persistence counts the origin's entire descendant
subtree. An individual's lineage can remain present after that individual dies.

## Paired comparisons

Pulse contrasts compare the mean outcomes of designated founders in matched
worlds. Repeated contrasts subtract the arm's contemporary mean from its
origin mean before comparing arms within a world. The repeated comparison
is conditional on eligible births in both arms. It can reflect a change in
the composition of the sampled birth cohorts.

Estimate valley minus caution as the primary comparison. Also report valley
minus baseline, caution minus baseline, and valley minus shuffled. Compute
illness and conflict contrasts with the other pressure absent and compute
their interaction as both plus neither minus the two single-pressure cells.
Use only worlds observed in all pressure cells required by the contrast.
Resample whole worlds to obtain pointwise 95% percentile intervals.

Use 0.25 ticks as the survival decision margin across ecologies and schedules.
An interval entirely above or below the two limits classifies the effect as
favorable or harmful respectively. An interval inside the limits classifies
it as negligible. The other intervals are unresolved. These are thresholds
on the synthetic time scale. The intervals describe uncertainty across
generated worlds.

## Reproduction and audit

The [run commands](../README.md#run-the-ecological-follow-up) generate cohort
records, world-by-arm means, paired contrasts, summaries, calibrations, and
the source manifest. Repeated schedules also record every individual's birth,
death, parent, origin, and contemporary IDs in compressed life tables. The
audit independently traverses descendants, reconstructs the reported paired
and factorial effects, and verifies file checksums.
