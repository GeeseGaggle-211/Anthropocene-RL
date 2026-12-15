# Forecasting the effect of staffing and upkeep

## Design before the new fits

The [service interventions](THREE_GRAPH_SERVICES.md) include towns
where withdrawing stewards changes deaths despite a fixed food
receipt. The [repeated tests](THREE_GRAPH_DEPLOYMENT.md) demonstrate
that population losses can be large in later economies. The native
outlook supplies material production bands. It does not combine the
resulting capital with staff to estimate the service a proposal
can provide.

Use the 320 fitting decisions and 240 inspection decisions of the
service experiment unchanged. This is a follow-up on known examples,
including the less familiar Archipelagos and the latest two decision
ages. Preserve the full proposals and active prices. Change only what
the scorer can see. No change to the game, supervision, action set,
loss, training duration or identities. Keep matched fits 73 and 79
and inspect stream 83 after fitting.

### Public inputs

For every proposed economic plan combine current population, civic
complexity and stratification, water service, installed capital, prior
mortality rates, staffing, requested work and scheduled years. Use
the [public observations](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L302-L360)
and coefficients fixed for this opening configuration
[here](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Resources/AnnualLandFoodOpeningConfig.json#L570-L614).
No private conditions, realized production, counterparties, future
water or population, or hypothetical simulation query.

* Estimate staffing pressure as a function of size and institutional
  structure using the [scaling law](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L644-L712)
  with neutral alignment friction and no accounting discount. Ignore
  changes of institution within the interval.
* Depreciate standing capital over the announced horizon. Credit at
  most its wear for maintenance and include the estimated new
  construction. Mark missing service and rate records separately.
  Compute the smaller of staffing and civic capital coverage, and
  sanitation capital coverage times the current water ratio.
  Approximate crowding and disease pressure by rescaling lagged
  annual rates with the change in [mitigation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L757-L815).
  Bucket the resulting estimates. These are fallible physical hints.
  They assume stable hazards and do not forecast the number of
  survivors or the legal feasibility of the plan.
* Compare the previous service inputs alone and with the ordinary
  native bands against three versions of this projection. **Requested**
  credits all requested work. **Projected** limits each contribution by
  the corresponding public production midpoint. **Shuffled** supplies
  the Projected rows permuted within each opening among proposals
  with the same plan count, keeping the original proposal and
  observations intact. This negative control preserves the multiset
  of forecast values but breaks their link to the proposed work.
  It may map identical forecasts to one another.

All three additions occupy the otherwise inactive forecast inputs of
the same service network. Keep the service features, architecture,
optimizer, width, supervision, initializations and sample order fixed.
Train graph, flat and combined with their absolute and dedicated
opportunity readouts, alongside conditional mean, neighbors, ridge,
interaction ridge and trees. Also use the public hazard estimate alone
in the paired service contrasts. Keep native and the fixed scripts.

### Evaluation

Measure first population selection, weighting once by opening and once
by opening residents. Report the complete proposal set including
moves, and separately the pairs changing staff or maintenance. Compare
the direct population prediction with the sum of predicted births,
negative deaths and net arrivals using the same trained readout. A
common intercept drops out of the ranking. Record realized food and
second population for the chosen order. Measure the error in predicted
*changes* for the paired edits and distinguish absent alternatives,
ties and both directions of material differences. Score the original
first-food preference on the same models separately. The hypothesis
is that service capacity can sharpen a personnel decision even if a
general commodity forecast cannot. These diagnostics cannot select
an encoder, validate a reward or establish transfer to new histories.

## What changed after fitting

**The forecast helped estimate a particular cost more reliably than
it helped choose an entire order.** Of 4,408 distinct submissions
within openings, 3,188 contained one economic plan. The rest contained
none. Crediting projected instead of requested work changed 555
feature rows. Permuting the projected rows changed 2,012. The amount
of information actually altered matters in both comparisons.

### Staff and maintenance only

This additional analysis uses the [earlier factorial comparison](THREE_GRAPH_RETURN_AUDIT.md#stewardship-and-upkeep)
with the same inspections, 1,411 distinct orders and tie rule.
It asks which of the proposed mixes of stewards, farmers and upkeep
would leave the most people after one decision. Only 35 of the 240
openings support all 20 different proposals. At 111, at least two
submissions differ. The remaining 129 offer a single distinct
submission, including 69 with no economic plan. First population
varies across the grid at 86 openings representing 191,657 of the
224,797 opening residents (85.3%).
It varies by over one point at 76 openings. Current service inputs
remain visible in every column. Ordinary adds the existing native
output and gap bands. The next three columns fill those slots instead
with the corresponding capacity estimate. Numbers are percentage points
of population missed relative to the best available proposal, weighted
by the opening population. The final column weights openings equally.
Each fit chooses before averaging results across the two initializations.

| Predictor | Services | Ordinary | Requested | Projected | Shuffled | Projected, equal |
|---|---:|---:|---:|---:|---:|---:|
| Graph cost | 0.292 | 1.237 | 0.231 | 0.296 | 0.186 | 0.150 |
| Graph absolute | 1.118 | 1.106 | 0.272 | 0.853 | 1.960 | 0.239 |
| Flat cost | 0.185 | 0.341 | 0.121 | 0.113 | 0.147 | 0.069 |
| Flat absolute | 0.466 | 1.318 | 0.399 | 0.402 | 0.611 | 0.134 |
| Combined cost | 0.300 | 1.142 | 0.235 | 0.186 | 0.281 | 0.083 |
| Combined absolute | 1.842 | 6.932 | 1.954 | 1.620 | 2.025 | 0.427 |
| Trees | 0.185 | 0.447 | 0.214 | 0.152 | 0.206 | 0.081 |
| Interaction | 0.193 | 0.258 | 0.159 | 0.144 | 1.867 | 0.086 |
| Ridge | 0.120 | 0.263 | 0.153 | 0.181 | 0.389 | 0.197 |
| Nearest | 0.680 | 0.692 | 1.021 | 1.021 | 2.581 | 0.449 |

The cost predictors with the new projected inputs improved on the
ordinary commodity bands in all six paired fits. They improved on the
existing service inputs alone in four, and on the shuffled inputs in
four. Graph cost with the projection missed .172 and .421 points.
With shuffled estimates it missed .133 and .239. Shuffling can
alter training with redundant inputs. It leaves the original public
staffing, capital and proposal information in place.

The **standalone pressure calculation** responded to the scripts in
86 openings. Its loss was .163 points crediting the requests, .168 with
projected work, and 12.345 after shuffling. This narrow control ranks
orders by change in crowding and disease pressure per local resident.
It has no prediction for the other camps linked to an owner, or for
a move instead of a work program. Its accuracy is ordinal. It
cannot measure calibrated owner population or serve as a general
controller.

### Choosing a whole program

Open the menu to all the programs from the [service experiment](THREE_GRAPH_SERVICES.md),
including movement and orders without projects. Reuse exactly the
same fitted scores. The first five columns have the same definition
as above but a higher ceiling and the original sampler's first maximum
tie rule. Equal gives the projected column with equal opening weights.
In the last two columns use the same fitted projected networks, choosing
by their demographic accounts or by food instead of their direct
population prediction. All columns still measure **population missed**.

| Predictor | Services | Ordinary | Requested | Projected | Shuffled | Equal | Accounts | By food |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph cost | 1.622 | 2.816 | 1.522 | 1.672 | 1.525 | 3.219 | 1.697 | 19.437 |
| Graph absolute | 4.044 | 2.663 | 3.814 | 5.962 | 6.129 | 4.155 | 6.266 | 23.335 |
| Flat cost | 1.535 | 1.951 | 1.457 | 1.377 | 1.436 | 2.715 | 2.169 | 10.688 |
| Flat absolute | 1.829 | 5.032 | 3.039 | 2.546 | 2.276 | 3.164 | 2.948 | 15.988 |
| Combined cost | 1.469 | 2.359 | 1.452 | 1.266 | 2.119 | 2.378 | 1.861 | 19.691 |
| Combined absolute | 3.942 | 8.356 | 4.286 | 3.748 | 4.055 | 3.553 | 3.637 | 14.254 |
| Trees | 1.122 | 1.941 | 1.183 | 1.049 | 1.273 | 2.713 | 1.049 | 14.283 |
| Interaction | 2.517 | 4.478 | 2.358 | 2.284 | 5.044 | 2.705 | 2.284 | 18.001 |
| Ridge | 1.977 | 1.759 | 2.110 | 2.226 | 2.200 | 4.105 | 2.226 | 19.829 |
| Nearest | 1.739 | 1.734 | 1.841 | 1.842 | 3.386 | 4.161 | 1.850 | 16.530 |

In three of six neural cost fits the correct estimate beat the shuffle.
The two combined fits improved by 1.537 and .170 points. Both graph
fits lost ground. The direct score and the sum of the demographic
components chose different proposals in 96–122 of 240 openings
across these six fits. Combining components supplied no consistent
advantage. Linear averages and sums nearly commute in simple controls.
Differences within an opening were below .000003 between these scores
after removing their offset for neighbors, ridge and trees. Tiny
differences break near ties. Treat those accounting comparisons as
numerical sensitivity only.

The projected tree had 28 exact ties for first. Its selection gave
.99682 first population per opening resident, or .99696 averaging
ties. For the conditional mean with 123 ties those figures were
.78015 and .86022. The projected neural cost fits had at most one
exact tie each. First food divides actual first receipts by opening
need as in the service study. Closing population includes the common
second decision.

| Projected, choosing first population | First population | First food | Closing population | Loss at 42 and 62, points | Earlier loss | Archipelagos loss |
|---|---:|---:|---:|---:|---:|---:|
| Graph cost | .99059 | 1.07092 | 1.00516 | .901 | 3.231 | 1.130 |
| Flat cost | .99354 | 1.08267 | 1.00837 | .888 | 2.365 | .859 |
| Combined cost | .99466 | 1.07959 | 1.00635 | .941 | 1.923 | .702 |
| Trees | .99682 | 1.09006 | 1.00588 | .605 | 1.946 | .663 |
| Retain staff and upkeep | .97193 | 1.09130 | 1.00342 | | | |
| Native | 1.01313 | 1.08544 | 1.06142 | | | |

Native has its own choices. Perfect first population selection on
these proposals reached 1.00731 weighted by opening residents, and
1.13657 per decision against native's 1.14051. These means allow a
gain at one opening to compensate for a loss at another. The 60 later
openings contribute 150,397 of 224,797 opening residents. The 80
Archipelagos decisions overlap both age groups.

### Paired interventions

An edit counts once if the programs differ. Plus and minus count
gains and losses over .01 first population per opening person. Ties
give half credit, with predicted differences within $10^{-7}$ treated
as ties. The tie count refers to the projected pressure rule on those
material cases. Fixed is the better constant direction in hindsight,
an indication of class imbalance. The remaining cells are percentage
correct on material cases. Neural rows use the projected cost fits.

| Edit | Distinct | Plus / minus | Pressure ties | Fixed | Pressure | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Withdraw Stewards | 86 | 0 / 74 | 0 | 100.0 | 100.0 | 96.6 | 99.3 | 100.0 | 100.0 |
| Cut Half | 86 | 0 / 66 | 1 | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 | 100.0 |
| Add Six Points | 111 | 20 / 2 | 7 | 90.9 | 84.1 | 90.9 | 90.9 | 88.6 | 95.5 |
| Add Three Points | 111 | 20 / 2 | 7 | 90.9 | 84.1 | 97.7 | 93.2 | 97.7 | 90.9 |
| Upkeep | 86 | 32 / 0 | 2 | 100.0 | 96.9 | 90.6 | 100.0 | 95.3 | 100.0 |
| Civic | 86 | 27 / 1 | 9 | 96.4 | 83.9 | 87.5 | 96.4 | 91.1 | 92.9 |
| Sanitation | 35 | 9 / 0 | 1 | 100.0 | 94.4 | 100.0 | 100.0 | 100.0 | 88.9 |
| Work | 142 | 84 / 15 | 36 | 84.8 | 72.7 | 82.8 | 68.2 | 70.7 | 74.7 |
| Upkeep Without Stewards | 86 | 33 / 0 | 29 | 100.0 | 56.1 | 63.6 | 80.3 | 92.4 | 72.7 |

For example, withdrawing all stewards hurt on all 74 material cases.
Correct signs alone provide weak evidence of learning how much it
costs. **Mean absolute error on the size of the withdrawal effect**
uses all 86 distinct pairs, even cases with no effect. Each opening
counts once, unlike the population-weighted comparison in the
earlier study. Units are percentage points.

| Predictor | Services | Ordinary | Requested | Projected | Shuffled |
|---|---:|---:|---:|---:|---:|
| Graph cost | 6.995 | 9.537 | 5.655 | 5.798 | 8.056 |
| Flat cost | 7.001 | 9.176 | 5.796 | 5.668 | 6.939 |
| Combined cost | 7.916 | 11.337 | 6.202 | 5.843 | 7.626 |
| Trees | 4.261 | 4.444 | 4.121 | 4.034 | 4.271 |
| Predict zero change | 23.945 | 23.945 | 23.945 | 23.945 | 23.945 |

All six neural fits improved against the shuffle here. The shuffle
breaks alignment with both staff and projected work. Crediting
requested work instead changes the pressure difference in only
21 of 86 withdrawal pairs. There is little evidence of added
value from estimating repairs within this particular comparison.
For paying upkeep, three of six fits improved over the shuffle.
Keep the public
pressure estimate as a testable input and measure errors on each
margin separately. There is no evidence here for automatically
retaining stewards, preferring one encoder, or replacing the learned
workforce allocation.

### Reproduction

Start with the original [service observations and fits](THREE_GRAPH_SERVICES.md)
in `$lab/live` and their published `services.npz`. Use a fresh directory
for new results. The first scoring pass checks every pre-existing
first population prediction and both kinds of selected order.

```bash
tg=anthropocene_rl.three_graph
mkdir -p "$lab/service-returns"
python -m "$tg.service_returns" "$lab/service-returns"
python -m "$tg.service_return_scores" "$lab/service-returns" reference
python -m "$tg.service_return_scores" "$lab/service-returns" new
python -m "$tg.service_return_report" "$lab/service-returns" --out "$out"
python -m pytest tests/test_service_returns.py tests/test_service_probe.py
```

The [archive](../evidence/three-graph-elder/opportunity/service-returns.npz)
holds the predictions and interventions. The [report](../evidence/three-graph-elder/opportunity/service-returns.json)
contains both tie rules, every paired comparison, the direct and
component estimates, and the food and population comparisons for
all 81 predictors. The tests check the supplemental grid against all
33 overlapping scores from the earlier audit.
