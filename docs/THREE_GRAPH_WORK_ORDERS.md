# Does the value of a worker follow the work order?

## Why test changes between two active plans?

In the [crew experiment](THREE_GRAPH_CREW.md) a preliminary check of
the 144 held trading towns found a striking asymmetry. Moving the
same workers between occupations changed first food in 143 towns.
Removing the work list left at least one common best food assignment
in all 144. For production labor over two turns, 142 towns needed a different best
assignment after cancellation. An estimator could detect that work
was present without understanding any particular request. The
following additional test was specified after that observation and
before making the new interventions.

## Held interventions

Keep the original crew size, source, eligible jobs, production amounts
and other decisions in those towns and the three held map panels. Use
the same enrollment rule and record every absent opportunity. In the
focal camp only, vary the submitted work list. Use the full list, the
empty list, the full list in reverse priority, and two lists made from
alternating positions of the longest even prefix in its original order.
For instance the first and third items compete with the second and
fourth in a list of five. Keep each item's amount, route and target
intact. All other plans, economic instructions, fishing and livestock
controls, prices and movement stay in place. Use the same continuation
and verify the first two conditions against the original receipts.

Compare the originally inspected full versus empty contrast with two
additional tests on those same worlds. Swapping priority keeps all
amounts and the set of tasks fixed. Swapping the two subsequences
changes tasks while matching list length. Count when the decision is
informative, including how often no common best occupation exists,
and the price of using the same job under both conditions. Ties split
equally. Evaluate movement of *this specific crew* with the actual
bids held fixed. A general-purpose controller could choose another
program.

## Models and controls

Use the frozen pooled graph, flat and combined actors, each with the
same two starts as the union study. Compare both their original scores
and a dedicated supervised readout fitted to **only** the paired
original and canceled transfers from 73 and 79. No optimization on
the new priority and subsequence interventions or on 83. Keep the
original eight passes, AdamW learning rate, minibatch order across
readouts, candidate scope and 26 physical units. Keep actor weights
frozen throughout. These are additional estimates for a planner
given proposed work. The [direct draw test](THREE_GRAPH_CREW.md)
determines whether the actor can use a forecast during generation.

Compare four amounts of information given to the transfer readout.

1. Current public state, source and destination occupations, current and
   proposed workforce and size of the transfer. No other proposal terms.
2. The proposed order as encoded by the original forecaster, including
   the work, prices and other controls.
3. The same features and direct links from the recipient occupation to
   requested work. Obtain the links from public eligibility, consumption
   and yield relations. Include the amount and priority of assigned,
   supplying and competing tasks. No simulated production, privileged
   stock or fulfillment.
4. The same measurements as in the third treatment, averaged over the
   available occupations in the camp. This preserves workload and pays
   the same hidden-layer cost while obscuring job-specific links.

Keep simpler controls. Include unchanging scores, average effects per
occupation, a same-role workload rule, regularized regression, trees
and the original pooled controls. Compare the job-specific links and
averaged measurements for the simple fits too. All comparisons must
use the same public openings, alternatives and future measurements.
Give each eligible opening equal influence. Retain ties and cases
where transfers do nothing in overall costs. Measure each treatment's
mean absolute error in centered responses, realized loss when choosing
a job, success on priority and task reversals and false reversals on
stable preferences. Report the size and frequency of the effect,
especially for production and infrastructure labor, food, fish, animal
products, trade and people.

Treat the paired new alternatives as a test of a change in the
distribution of proposed actions. The worlds have been inspected
before. Do not infer a policy gain, select an architecture or tune on
these examples.

The original `industry` and `sites` fields sum worker intervals
over both turns. Infrastructure labor is a subset of production labor.
These totals include follow-up work by the common continuation.
The [production receipt study](THREE_GRAPH_DELIVERY.md) asks which
submitted goods, construction and repairs workers actually delivered.

## Result

The [original transfer forecasts](THREE_GRAPH_CREW.md) and this study
agree on all eligible crews and outcomes in their shared conditions.
Training used 552 openings. All 315 eligible inspection openings had
at least two tasks. There were 4,046 submitted tasks in their original
lists. The other 69 openings lacked a transferable crew. Five work
conditions across 3,386 occupations yield 16,930 scored combinations.
A repeated submission needs only one simulation. Role order breaks
ties randomly with the same order for both sides. All percentages
average each fit's decisions separately.

### How often did the best worker actually change?

Each cell counts openings where no optimal occupation on one side
is optimal on the other, allowing $10^{-7}$ for ties. The [crew
comparison](THREE_GRAPH_CREW.md#results-on-specified-transfers)
defines the physical units. People and food without a qualifier
refer to the two-decision horizon. The gathering account combines
aquatic sources and party forage here.

| Intervention | Industry | Sites | First food | First people | Food | Non-slaughter | People | Fish | Gather | Products | Land | Innovation | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cancel | 198 | 158 | 0 | 6 | 39 | 39 | 21 | 7 | 24 | 1 | 30 | 1 | 1 |
| Priority | 89 | 113 | 1 | 14 | 34 | 35 | 30 | 8 | 29 | 2 | 37 | 1 | 1 |
| Substitution | 134 | 96 | 1 | 5 | 36 | 35 | 15 | 8 | 25 | 0 | 25 | 2 | 0 |

### Allocating labor to production

For each intervention, loss is production labor missed across the
two decisions, measured in worker intervals per 1,000 units of
opening consumption over the interval. Lower is better. Hit counts
the percentage choosing correctly on *both* sides of the 198, 89
and 134 reversals respectively. False is the percentage changing
to a different choice and missing an optimum on at least one side,
where a common best exists and both sides are sensitive. There
were 195 such stable priority and 144 stable substitution pairs.
Harmless moves between tied best jobs are excluded from false changes.

| Predictor | Cancel loss | Priority loss | Substitution loss | Cancel hit | Priority hit | Substitution hit | Priority false | Substitution false |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero | 21.13 | 35.76 | 33.66 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Role | 14.47 | 21.82 | 26.07 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Workload | 10.92 | 15.66 | 11.70 | 2.8 | 4.5 | 4.5 | 15.4 | 21.9 |
| Trees averaged | 10.17 | 16.86 | 19.06 | 7.6 | 2.2 | 4.5 | 15.4 | 48.6 |
| Trees local | 10.35 | 16.78 | 16.04 | 7.1 | 2.2 | 5.2 | 22.6 | 48.6 |
| Ridge local | 10.64 | 16.95 | 18.55 | 0.5 | 2.2 | 6.0 | 44.6 | 62.5 |
| Prior trees | 9.39 | 13.49 | 11.00 | 3.5 | 0.0 | 4.5 | 4.5 | 34.3 |
| Prior graph cost | 13.02 | 19.53 | 19.70 | 0.3 | 0.0 | 0.0 | 0.3 | 2.8 |
| Prior flat cost | 10.39 | 14.21 | 13.05 | 0.3 | 1.1 | 1.9 | 12.3 | 27.4 |
| Prior combined cost | 10.11 | 14.01 | 12.26 | 0.5 | 2.2 | 0.4 | 10.8 | 20.5 |
| Graph state | 12.75 | 18.91 | 24.09 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Graph order | 12.38 | 18.83 | 23.86 | 4.3 | 0.0 | 0.4 | 0.3 | 7.6 |
| Graph local | 12.48 | 18.90 | 15.62 | 1.8 | 0.0 | 5.2 | 17.7 | 44.8 |
| Graph averaged | 12.60 | 19.12 | 23.80 | 3.5 | 2.2 | 1.1 | 21.5 | 22.6 |
| Flat state | 13.34 | 19.77 | 23.95 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Flat order | 12.94 | 19.67 | 21.58 | 2.3 | 0.6 | 0.4 | 13.3 | 32.3 |
| Flat local | 12.22 | 18.44 | 15.81 | 2.8 | 2.8 | 6.0 | 24.9 | 58.7 |
| Flat averaged | 12.43 | 18.95 | 20.42 | 3.5 | 0.6 | 1.9 | 23.8 | 31.6 |
| Combined state | 12.84 | 18.51 | 22.69 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Combined order | 13.02 | 19.84 | 23.42 | 2.3 | 0.6 | 3.0 | 11.3 | 28.8 |
| Combined local | 11.95 | 18.43 | 15.50 | 1.0 | 2.2 | 5.2 | 25.9 | 53.8 |
| Combined averaged | 12.65 | 19.81 | 24.01 | 3.0 | 0.0 | 3.0 | 26.2 | 29.2 |

Only the first comparison uses the types of lists used in fitting.
The two harder changes reveal several things.

* Job-specific links made little difference to average loss on
  priority reversal. The graph readout with those links never
  chose correctly on both sides of the 89 reversals. Flat and
  combined scored 2.8% and 2.2%. Of those 89, 47 were towns and
  42 were on maps, including 18 on Archipelagos.
* The same three predictors found 5.2%, 6.0% and 5.2% of the
  substitution reversals, while making costly changes in 44.8%,
  58.7% and 53.8% of stable cases. The latter conditional rates
  do not measure the severity of each loss.
* A clairvoyant predictor limited to the same role in both conditions
  would miss .782 per 1,000 for priority and 2.554 for substitution,
  compared with 35.760 and 33.659 uniformly. Many switches are
  physically small. There is still substantial error in which jobs
  are generally worth staffing even when order changes little.

### Changing the target

Within the original versus reversed lists, physical loss multiplied
by 1,000 for readability. Use the units of each individual column of
the preceding switch table. Uniform breaks every score tie equally.
Fixed is the minimum loss for a common job in hindsight. Each model
sees the actual proposed order. The prior tree was fitted to the
original pooled programs. The local tree was fitted to transfers.

| Measure | Uniform | Fixed | Graph local | Flat local | Combined local | Trees local | Prior trees |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sites | 11.569 | 0.210 | 0.975 | 0.783 | 0.878 | 0.657 | 0.903 |
| First people | 20.742 | 0.220 | 7.121 | 6.317 | 6.283 | 6.452 | 10.770 |
| People | 28.368 | 1.262 | 19.317 | 20.106 | 21.237 | 17.949 | 16.311 |
| First food | 122.337 | 0.001 | 27.164 | 13.327 | 14.502 | 12.827 | 75.467 |
| Fish | 15.239 | 0.071 | 2.950 | 3.673 | 3.184 | 2.957 | 13.971 |
| Products | 11.730 | 0.039 | 1.473 | 1.160 | 0.939 | 0.483 | 7.221 |
| Trades | 23.190 | 3.175 | 25.397 | 23.016 | 26.984 | 28.571 | 21.060 |

Mean absolute error on centered responses across all five lists,
again multiplied by 1,000. Each eligible opening has equal weight.
Zero is a real benchmark when many transfers deliver the same
outcome. The workload rule has no physical forecast to calibrate.

| Method | Industry | Sites | First food | First people | Fish | Products | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero | 10.802 | 1.711 | 40.054 | 6.213 | 3.271 | 1.961 | 10.297 |
| Role | 12.038 | 2.166 | 36.708 | 8.439 | 4.079 | 3.079 | 14.188 |
| Trees local | 8.307 | 1.506 | 31.088 | 8.657 | 3.504 | 2.124 | 15.758 |
| Prior trees | 9.623 | 1.500 | 45.848 | 6.911 | 3.942 | 2.168 | 18.381 |
| Prior graph cost | 10.845 | 1.773 | 45.772 | 7.245 | 4.213 | 2.075 | 12.641 |
| Graph local | 8.821 | 1.859 | 33.641 | 10.640 | 4.326 | 3.320 | 17.290 |
| Flat local | 9.062 | 1.961 | 28.705 | 10.801 | 4.524 | 3.349 | 17.435 |
| Combined local | 8.972 | 1.926 | 29.407 | 10.778 | 4.382 | 3.413 | 17.256 |

The three local heads improved on zero for first food and production
labor. They missed it for first population, fish, animal products
and trades. Choosing an occupation by its relative score can still
work when magnitudes are poorly calibrated. Trade prices are active
but fixed in this comparison. Only one priority reversal directly
concerned the count of deliveries. See the [specific order receipts](THREE_GRAPH_DELIVERY.md)
and [public job forecasts](THREE_GRAPH_WORK_OUTLOOK.md) before
interpreting extra worker intervals as extra production.

### Reproduction

Use the [crew transfers and pooled policies](THREE_GRAPH_CREW.md#replaying-the-estimates).
Retain detailed receipt collection for the maps. The subsequent
delivery test adds the detailed town and fit records separately.

```bash
tg=anthropocene_rl.three_graph
mkdir -p "$lab/work"
python -m "$tg.work_order_collect" "$lab/work" --probe "$probe" --shapes Towns
python -m "$tg.work_order_collect" "$lab/work" --probe "$probe" --shapes Continents Pangaea Archipelagos --supplies
python -m "$tg.work_order_data" "$lab/work"
python -m "$tg.work_order_data" "$lab/work" --held
for s in 73 79
do
    python -m "$tg.work_order_probe" "$lab/work" --seed "$s"
done
python -m "$tg.work_order_report" "$lab/work" --out "$out"
python -m pytest tests/test_work_orders.py
```

The [forecasts](../evidence/three-graph-elder/opportunity/work-orders.npz)
and [report](../evidence/three-graph-elder/opportunity/work-orders.json)
retain individual fits, centered errors, comparison groups and
checksums of the original transfers.
