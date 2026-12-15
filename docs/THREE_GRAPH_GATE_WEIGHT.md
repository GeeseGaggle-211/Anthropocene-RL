# Is the initial choice of staying underweighted?

## Diagnostic before reweighting

A settlement can dispatch people or move instead of setting its
workforce. In the [anchored fit](THREE_GRAPH_WORKFORCE_PRIOR.md)
a direct order often did so. The owner-level training objective
in [the prototype](../src/anthropocene_rl/three_graph/proposal_probe.py)
divides the negative log likelihood by the number of stochastic
choices on the sampled path. Call that number $n$. A plan with
twenty more price terms then contributes a smaller coefficient
to the choice of the initial mode. This weighting is a plausible
source of bias even with the best of the sampled proposals as teacher.

Reconstruct the exact winning latent in the [pooled fit](THREE_GRAPH_UNION.md).
Count settlement decisions with both a live economic option and
another legal ordinary mode. Compare the observed frequencies
with those seen through weights $1/n$. At a fixed support set and
a constant predictor the optimum is

$$
p_m=\frac{\sum_i w_i\,1[m_i=m]}{\sum_i w_i}.
$$

The effect changes if many settlements share a proposal. Keep
the whole owner's $n$ in the first weighting. A lone option has
no decision term. Include all party and collateral price draws in
$n$ but exclude them from the count of settlement mode decisions.

Fit a small residual head on each frozen pooled model. Change only
the ordinary mode probabilities at these decisions. Add the same
offset to every destination within a mode. Cancel that offset
exactly in the decoder's conditional control logits. Verify with
likelihood replay. Neither menus nor assignment rules change.

* Compare the original weighting, rescaled to unit mean, with
  equal votes per deciding settlement. Include the two simple
  empirical frequency controls. Use the same labels, batches,
  initialization, architecture, optimizer and number of passes.
* Test an explicit opening ledger with every owned settlement,
  then an auxiliary readout predicting first people and food,
  final people, exchange and infrastructure labor by mode from
  the same training data. Test a learned link from the predictions
  into the mode logits and silence it at fixed weights. The data
  are averages over the available exploration profiles that chose
  each mode. Some modes were unobserved in a given opening. Mask
  these **only in the target**. This is a conditional forecast of
  program outcomes under the exploration distribution. Work,
  prices and even other camps can change with the mode.
* Before any training, freeze the inspections at 83. Keep the two
  earlier fit streams and initializations 73 and 79. Use eight passes,
  32 settlements per batch, AdamW at .003. Preserve the original
  public queries and keyed draws. Compare actual submissions,
  service, workforce, first and second population and exchange.
  Include the original underlying policies and simple pooled
  controls. This tests an adaptation of a real action head without
  a winner-takes-all planner. No change to the native simulator or
  the exact summed likelihood used for replay.

This does not presume moving is wrong. The [earlier mobility
intervention](THREE_GRAPH_MOBILITY.md) reduced population at
some early starts. A correction in conditional frequency need
not correct physical outcomes.

## What the fitted policies saw

The 640 training openings had **552** settlement mode choices with
an economic option and at least one other mode. The teacher is the
sampled program maximizing first residents and then food, with the
earlier deterministic tie rule. The inspector at 83 has 315 such
decisions across 384 openings. Count an active settlement separately
even if it shares an owner. Do not treat all 552 as independent games.

| Fit | Dispatch | Economy | Move | Economy fraction | Effective fraction with inverse length |
|---|---:|---:|---:|---:|---:|
| Continents | 17 | 78 | 21 | 67.2% | 11.9% |
| Pangaea | 17 | 82 | 17 | 70.7% | 13.2% |
| Trading towns | 0 | 288 | 32 | 90.0% | 31.0% |
| All | 34 | 448 | 70 | 81.2% | 19.9% |

The average number of scored draws in the winning owner's
program was 5.82 for dispatch, **100.41 for economy**, and
5.83 for moving. In a mean of per-program mean log probabilities,
the many choices inside an economic plan therefore reduced the
weight on choosing the economy in the first place. This is the
coefficient on one log-probability term, before network derivatives,
clipping, and optimizer state. The measured coefficient demonstrates
the objective distortion. It does not identify every cause of a
bad workforce or a lost village.

## What the correction changed

At inspection, the economic mode won **245 of 315** comparable
choices (77.8%). Here are mean predicted probabilities and the
teacher's negative log likelihood across all three modes in nats.
Each pair of starts gets equal weight. The two frequency controls
use the training votes conditional on the legal support. They give
an unobserved legal category a mass of one millionth of a vote,
and never add an unavailable mode.

| Adaptation | Graph probability | Flat probability | Combined probability | Graph loss | Flat loss | Combined loss |
|---|---:|---:|---:|---:|---:|---:|
| Fitted pooled baseline | .301 | .301 | .359 | 1.121 | 1.183 | .985 |
| Inverse length frequency | .211 | .211 | .211 | 1.406 | 1.406 | 1.406 |
| Equal frequency | .783 | .783 | .783 | .615 | .615 | .615 |
| Learned, inverse length | .216 | .426 | .246 | 1.417 | 1.218 | 1.437 |
| Learned, equal | .779 | .827 | .803 | .602 | .694 | .602 |
| Equal plus ledger | .796 | .825 | .818 | .629 | .707 | .637 |
| Plus physical predictions | .794 | .817 | .799 | .617 | .651 | .620 |
| Explicit return link | .790 | .815 | .794 | .618 | .652 | .621 |
| Same fit, link muted | .783 | .818 | .793 | .605 | .625 | .598 |

The matched learned weighting comparison keeps both initializations,
frozen representations, widths, offsets and sample orders paired.
The main change came from the weight. The direct link is inserted
only at the ordinary categorical draw. This realizes a constant
shift to all destinations of the same mode, without changing the
shared row used for work, crew size, price and other conditional
choices. The [replay test](../tests/test_gate_weight.py) compares
each remaining conditional term in the original trace. The independent
frequency control uses the same lower-level learned actor, so its
eventual economic outcome can differ across architectures.

On the unfamiliar Archipelagos map 62.5% of inspected teachers ran
the economy. The equal-weight learned heads predicted 75.3%, 76.5%
and 74.2% for graph, flat and combined. The return link moved these
to 68.6%, 70.0% and 66.0%, respectively. Muting the link at fixed
weights improved the teacher likelihood in all three models on that
map and in the overall comparison. Matching a class frequency and
assigning high likelihood to the right individual choices differ.

### Conditional forecasting

Average absolute error of centered physical effects over 797
observed mode entries on decisions with at least two observed
modes. Center over those observed modes for grading. An unobserved
legal choice stays eligible at inference. The two amounts of food
and infrastructure work use the [existing physical
normalization](../src/anthropocene_rl/three_graph/landscape_data.py#L61-L92).
Infrastructure is labor over both decisions divided by exposure.
Exchange is a count of external transactions.

| Linked policy | First residents | First food | Final residents | Exchange | Infrastructure |
|---|---:|---:|---:|---:|---:|
| Predict no change | .0817 | .3352 | .1091 | .1168 | .00229 |
| Graph | .0547 | .2811 | .0775 | .1424 | .00152 |
| Flat | .0530 | .3150 | .0786 | .1424 | .00149 |
| Combined | .0535 | .3001 | .0774 | .1412 | .00148 |

The structured return heads learned a useful population and food
contrast. They missed the zero baseline on exchange. They predict
a mixture of staffing, prices and work under each of the sampled
modes. Separate price interventions have a cleaner interpretation.

See [the report](../evidence/three-graph-elder/opportunity/gate-weight.json)
and [the per-decision predictions](../evidence/three-graph-elder/opportunity/gate-weight.npz).
Recompute the report from the arrays with `gate_report.summary`.

## Crossing the decision to trade and the inventory units

After examining the first town returns under the literal decoder,
check every adapted policy on the same four price interpretations
as the [fresh price study](THREE_GRAPH_PRICE_UNITS.md). The three
joint policies submitted both wood and food schedules to food sellers
5, 6 and 6 times out of 36. Equal weighting on the upper choice raised
the counts to 21, 23 and 19. None of the six policies imported food
at the original units. Include all 48 adapted policies and the prior
68 proposers. Use the same 144 openings, two starts per method and all
originally drawn terms. In particular keep the price gates and floors.
For each architecture and rule, compare with the original policy and
a constant frequency gate. Look for changes in schedule availability,
realized food, wood cost, consumption and population. Check all goods
and report paired differences. This is follow-up exploration on the
same towns. Increased spending or more trades alone cannot establish
better decisions.

### Observed exchanges

[The crossed bids](../evidence/three-graph-elder/opportunity/gate-prices.json)
keep each sampled program fixed while prices are reinterpreted. “Active”
counts draws with a trade in any of the 144 towns under the original
prices, out of 288 after pooling the two starts. The remaining columns
cover the 18 food suppliers with the wider inventory scale and the
current marginal value together. The totals here sum separate
counterfactuals. They do not share a common stock.

| Actor | Active | Food purchases / 36 | Imported on 73 | Imported on 79 | Paid wood |
|---|---:|---:|---:|---:|---:|
| Original graph | 20 | 0 | 0 | 0 | 0 |
| Graph, equal | 40 | 7 | 14.07 | 82.86 | 207.2 |
| Graph, linked | 47 | 8 | 14.07 | 102.99 | 251.0 |
| Original flat | 16 | 0 | 0 | 0 | 0 |
| Flat, equal | 45 | 8 | 14.05 | 87.02 | 209.0 |
| Flat, linked | 50 | 8 | 14.05 | 87.02 | 209.0 |
| Original combined | 20 | 0 | 0 | 0 | 0 |
| Combined, equal | 39 | 7 | 0 | 78.16 | 151.4 |
| Combined, linked | 44 | 7 | 0 | 78.16 | 151.4 |

Changing only the upper choice kept imports at zero for each row
under literal pricing. Changing only prices kept the original three
neural policies at zero too. The combination restored purchases.
The fixed frequency policies produced **the same imported totals**
as the linked policies for each architecture and each start with both
price changes. Exposure to a settlement's economy and the units
of its prices matter here. Most of the measured quantities came
from 79. Consumption fell by less than .01 across the 36 food
positions for each corrected row when repriced, despite spending wood.

Recreate after the town drafts with `price_collect` on the gate
directory, using `--probe "$probe" --direct --seeds 83 --local-drafts`
and then `gate_prices` against the [stored original](../evidence/three-graph-elder/opportunity/inventory-fresh.npz).
Its [arrays](../evidence/three-graph-elder/opportunity/gate-prices.npz)
keep 6,912 adapted draws, their four paired resolutions, both starts
and the original gates. Paired interaction estimates subtract the change
with the original actor from the change with the adapted actor.

### Test before examining the choice corrections in scarcity

Take the 48 [reserve stress cases](THREE_GRAPH_FOOD_RISK.md), the
same three opening stocks, both new hidden asks and six price
interpretations. Reuse all the original proposers and add all 48 gate
adaptations. Hold sampling keys fixed across reserve siblings. Track
how often the Elder manages the town and publishes food and wood
together. Compare quantities imported, payment and consumption by
reserve level. Count switches toward and away from management and
publication within a matched root. More spending when hungry could
come from price curvature alone. Check active decisions before changing
price units. No fit or actor access to the new asks.

The linked forecast and the unconstrained shift are affine functions
of the same embedding. Their sum can be folded into one affine map
for inference. Muting the forecast term measures reliance on it in
that parameterization. It cannot establish a capacity advantage,
causal reasoning or that the forecasts are necessary. Publication in
the price sweep requires Wood plus the offered good. That good is Food
on the reserve panel. The pressure test counts shifts in consumption
larger than one physical unit, compared with the 1e-5 tolerance in
the first reserve test.

### A more active Elder can still miss an emergency

In 48 paired villages with two initializations per village, increasing
the weight of the first decision moved all three policies into the
settlement economy much more often. But almost the same decisions
occurred when food reserves were ample. **At most one of 96 paired
draws per architecture** switched into economic management on account
of low reserves with the linked policy. One combined draw published
both schedules only at low reserves and two only with ample reserves.
The graph had one and zero such draws, the flat model zero and one.

| Policy | Managed, low / ample | Food and wood prices, low / ample | Low imports | Ample imports | Low wood paid | Low unmet need |
|---|---:|---:|---:|---:|---:|---:|
| Graph original | 39 / 39 | 24 / 24 | 5.04 | 5.57 | 5.08 | 52.67 |
| Graph frequency | 88 / 88 | 55 / 55 | 12.61 | 13.45 | 13.11 | 47.78 |
| Graph linked | 93 / 92 | 57 / 56 | 12.83 | 13.57 | 13.33 | 47.36 |
| Flat original | 29 / 29 | 15 / 16 | 3.88 | 3.98 | 4.18 | 71.38 |
| Flat frequency | 88 / 88 | 52 / 53 | 12.11 | 12.93 | 13.15 | 53.06 |
| Flat linked | 92 / 92 | 55 / 56 | 12.82 | 13.69 | 13.74 | 55.10 |
| Combined original | 43 / 43 | 22 / 24 | 4.75 | 5.88 | 5.00 | 61.98 |
| Combined frequency | 88 / 88 | 49 / 51 | 10.94 | 12.42 | 11.57 | 48.51 |
| Combined linked | 92 / 91 | 51 / 52 | 11.16 | 12.61 | 11.79 | 48.09 |
| Pooled ridge | 64 / 65 | 42 / 43 | 12.02 | 12.07 | 13.21 | 73.40 |
| Pooled trees | 81 / 81 | 53 / 53 | 14.59 | 14.69 | 16.08 | 70.76 |
| Previous staffing | 94 / 94 | 60 / 60 | 16.41 | 16.48 | 18.13 | 67.10 |

The counts precede the price intervention. Amounts are physical means
over two resolutions, both latent starts and both supplier asks under
the two price adjustments together. Compare only the price change
with explicitly declining barter for the very same learned orders.
No linked draw at any reserve gained or lost more than a unit of
consumption. Additional imports arrive after much of the loss.
The frequency-only control recovers most of the change in unmet need
and sometimes does better. At low stock the flat linked model missed
49.64 units on start 73 and 60.57 on 79. The two starts disagree
on how it compares with the original graph model. Forecasts trained
on general exploratory orders have yet to demonstrate sensitivity
to the **specific** urgent decision. The [herd test](THREE_GRAPH_RELIEF.md)
varies a possible source of immediate food directly.

Run `gate_pressure` on the pressure directory in order with `draft`,
`settle`, then `report` after the prior reserve study. Supply
`--probe` for the first two. The [arrays](../evidence/three-graph-elder/opportunity/gate-pressure.npz)
and [report](../evidence/three-graph-elder/opportunity/gate-pressure.json)
include both starts, all six price cases and the actions that differ.

## One fresh order on the full mixed inspection set

We also tested the changes on all 384 [inspection decisions](THREE_GRAPH_UNION.md)
with each frozen actor submitting a new order. The results in this
section measure linked residents after the common continuation divided
by initial population. Weight decisions equally in the left set of
columns. Weight them by opening people on the right. The latter
favors large settlements. These are paired averages over the same
two initializations, with all legal movement, labor, trade and project
choices still available.

| Mode distribution | Graph | Flat | Combined | Graph weighted by people | Flat weighted by people | Combined weighted by people |
|---|---:|---:|---:|---:|---:|---:|
| Pooled original | 1.1589 | 1.1662 | 1.1622 | .9545 | .9406 | .9301 |
| Residual, original inverse count | 1.1789 | 1.1728 | 1.1788 | .9918 | .9759 | .9881 |
| Residual, equal | 1.1541 | 1.1642 | 1.1575 | .9165 | .9173 | .9055 |
| Ledger | 1.1556 | 1.1632 | 1.1548 | .9197 | .9161 | .9089 |
| Auxiliary forecast | 1.1583 | 1.1647 | 1.1584 | .9309 | .9231 | .9135 |
| Linked forecast | 1.1590 | 1.1655 | 1.1589 | .9311 | .9247 | .9162 |
| Same weights, link muted | 1.1571 | 1.1619 | 1.1575 | .9273 | .9214 | .9099 |
| Frequency only | 1.1414 | 1.1406 | 1.1399 | .9234 | .8835 | .8919 |
| Inverse-count frequency | 1.1474 | 1.1339 | 1.1452 | .9592 | .8555 | .8919 |

Native achieved 1.2078 and 1.0580 for the two weightings. Pooled
trees achieved 1.1837 and .9930. The linked correction increased
the share of opening residents covered by explicit management plans
from 24.9%, 24.8%, 29.3% to 63.5%, 65.6%, 64.1%. Deliveries rose
from .096, .106 and .112 to .169, .172 and .154 per decision. Unmet
food also rose from 14.96%, 15.78% and 15.68% to 15.90%, 16.75% and
16.86%. The simple frequency control covered about 62% of residents.
Better access to a labor or price choice cannot by itself guarantee a
good allocation.

This is a different population from the urgent household test. Applying
the linked correction helped slightly relative to the same weights with
the link suppressed but failed to close the overall gap. An inverse
count residual did better on this aggregate measure while managing
even fewer people than the original graph and combined policies.
That observation warrants the [full likelihood comparison](THREE_GRAPH_LIKELIHOOD.md)
and [repeated test](THREE_GRAPH_DEPLOYMENT.md). Avoid selecting a
weighting on these exploratory outcomes.

See the [summary](../evidence/three-graph-elder/opportunity/gate-play.json)
and [per-order measurements](../evidence/three-graph-elder/opportunity/gate-play.npz).
After collecting the mixed gate draws run
`python -m anthropocene_rl.three_graph.gate_report "$lab/gate" --direct --out "$out"`.
