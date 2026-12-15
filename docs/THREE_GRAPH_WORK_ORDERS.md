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
