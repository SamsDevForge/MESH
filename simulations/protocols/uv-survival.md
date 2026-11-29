# S8 · Does near-match avoidance improve survival?

MESH-EXP06.3 connects the synthetic perception and lineage studies. The pilot asks whether a rare, inherited dip in approach toward near-matching individuals changes lifespan, reproduction, or lineage persistence in a world containing three synthetic species. The response shape is supplied at introduction. Its demographic consequences follow from encounters. S7 addresses a different question about how a response shape can arise during learning. [S6 and S7 protocols](milestone5.md)

## Paired worlds and founding cohort

The pilot generates 48 independent worlds and follows each through 24 model ticks. Each starts with 16 neutral parent families per species. Each family contributes two newborn siblings to the founding cohort and the parental generation exits. Independently for each family, an 8% draw designates one randomly selected sibling as a potential new carrier. The baseline records the designation as a sham label. In the variant the designated sibling expresses the trait, which passes to its clonal descendants. Introductions occur in one pulse. Worlds without an introduction are retained.

Run both arms in each of four settings with disease and conflict independently on or off. Within a world, arms and settings share families, slot pairing schedules, initial health draws, and event draws. An empty slot removes an encounter opportunity. Independent noncontagious conditions remain possible in every setting.

## Encounters, illness, and competition

Each tick assigns each slot one random partner. Approach requires consent from both occupants. Each perceives the partner as distant, intermediate, near, or typical. Two species resemble one another more often than either resembles the third. All four resemblance levels can occur for each type of pairing. With no ordinary warning, baseline approach probabilities are 0.40, 0.62, 0.80, and 0.90. The carrier's near-match probability is 0.34. Its other three probabilities equal the baseline. Both arms subtract 0.32 for an ordinary danger or visible illness warning, with probabilities bounded to the unit interval.

Illness is a binary toy state. It can pass during an accepted encounter in which one partner begins the tick ill. Recovery, mortality effects, and imperfect visibility use dimensionless model probabilities. A separate persistent condition can arise spontaneously or following recovery. It can alter perceived appearance even in a healthy partner. Illness and this condition are cleared at birth. The two diagnostics `healthy_near` and `ill_typical` count opportunities that expose the limits of appearance as a cue.

Conflict potential occurs only between species when that setting is enabled. An accepted conflict raises mortality risk for both participants. A safe contact increases eligibility to reproduce. Surviving eligible parents compete for conspecific vacancies and a shared resource pool that supports at most eight births per tick at the pilot size. Random parent priorities allocate scarce births across species. Demography uses single-parent inheritance, overlapping cohorts, and zero immigration. The recorded time unit is one model tick.

Each step uses the initial encounter and health state for decisions, evaluates conflict and illness acquisition on accepted contacts, samples recovery and condition onset, then determines mortality and recruitment. Death ends the original individual's follow-up even if its slot is immediately refilled. Each newborn keeps its parent's founder lineage ID. The [simulator](../src/mesh_sim/uv_survival.py) specifies every fixed draw and update probability. The [configuration](../configurations/uv-survival-pilot.toml) sets the seed, horizon, population size, introduction chance, response amplitude, and resampling count.

## Outcomes and inference

The primary endpoint is **restricted founder survival**. Count ticks alive at the start of each update, up to 24. For each eligible world, average across designated founders and subtract the baseline mean from the variant mean. Give each eligible world equal weight. This estimates expressing the trait in an introduced cohort under the paired ecology, including effects transmitted through other agents. Report the number of eligible and generated worlds. For an empty cohort the carrier estimate is undefined.

Secondary outcomes are direct offspring, restricted lineage persistence in ticks, lineage presence at the horizon, new illness episodes, conflict encounters, and safe contacts. The latter three count events during each founder's observed life. They depend on time alive. Report them alongside survival. A sibling-adjusted contrast subtracts the corresponding change among the focal founders' noncarrier siblings. These siblings can experience changes in their shared environment.

Use a paired percentile bootstrap of independent worlds with 2,000 draws. Preserve each world's four settings. Report illness and conflict effects on the trait contrast with the other pressure off, plus the joint interaction (both minus disease only minus conflict only plus neither). Intervals are descriptive for this exploratory configuration. A survival improvement and a reduction in offspring can coexist. Lineage presence at tick 24 is a separate result.

## Output tables

| File | Unit and contents |
|---|---|
| `species-events.csv` | World × setting × arm × species × tick. Census, births, deaths, contact and warning-related opportunities, conflicts, illness transitions, independent and post-illness condition onsets, and carrier counts. Contact totals count participating individuals |
| `founders.csv` | All founders, including unselected siblings and worlds without mutants. IDs, species, family, designation, expression, original survival, offspring, exposures, and final lineage size |
| `world-contrasts.csv` | Within-world comparisons for each outcome and setting, including the number of matched pairs |
| `summary.csv`, `pressure-effects.csv` | Equal-world means, eligible worlds and paired intervals for each comparison |
| `configuration.json`, `manifest.json` | Resolved settings, source revision, environment, and file hashes |

The pilot models an imposed behavioral rule in an invented ecology. Interpretation concerns conditional survival and reproduction of that rule within this model. Independent appearance, conflict, reproductive, and health measurements would be needed to test a biological account.

## Behavioral controls

The [control configuration](../configurations/uv-survival-controls.toml) uses 24 discovery worlds and 96 independent evaluation worlds. The four arms are baseline, near-match avoidance, general caution, and shuffled near-match avoidance. All four use the pilot's health rules and encounter schedules. The discovery panel records potential contacts involving designated lineages in baseline worlds across the four pressure settings. For each potential contact, multiply the two modeled probabilities of approach to get the expected probability of mutual contact. Choose one scale that multiplies every carrier's ordinary approach probability in the caution arm. The scale must match the mean expected mutual contact under the valley rule to within `1e-10` on the discovery panel. Use the same scale for all four evaluation settings.

The shuffled arm permutes baseline resemblance labels across ticks within each observer slot, preserving the label counts for that slot over the complete schedule. The shuffled label determines whether the carrier applies the dip. The observer's actual resemblance assessment still governs ordinary approach. All arms use the same partner schedule and ordinary warnings. The shuffle applies to slots that can contain different individuals over time. Mortality and recruitment can change which scheduled encounters occur. The output reports how often the dip coincided with an actual near-match on realized opportunities.

The evaluation records all worlds, including those with zero introductions. Its primary contrast pairs valley and general caution by world for restricted founder survival. The valley-to-shuffle contrast tests whether the location of the dip matters. Report direct offspring, lineage presence, conflict encounters, illness episodes, and realized mutual contact alongside survival. Each summary gives equal weight to eligible worlds and uses a percentile bootstrap over those worlds. Differences between the realized contact rates are reported separately because changed demography and encounter histories can shift those rates after calibration.

`world-arms.csv` gives world-level counts and means. `heldout-response.csv` gives opportunity, willingness, and mutual-contact counts by actual resemblance level. `founders.csv` records the original designated individuals in each matched arm. `paired-contrasts.csv` and `summary.csv` record differences and intervals. `calibration.json` records the frozen scale and both expected discovery contact rates.
