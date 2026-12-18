# Can a different bid avert a shortage?

## Protocol before generating the decisions

The [participation audit](THREE_GRAPH_PARTICIPATION.md) produced
23 food deliveries across 648 exploratory programs with a food supplier.
Those 23 deliveries changed inventories. None changed food eaten within
that two-decision comparison. Those households started with substantial
food reserves. Stress the forecast and the controller separately.

Use the [mixed economy](THREE_GRAPH_UNION.md) on the direct engine.
Draw 48 additional inspection roots from stream 83, balanced across
the six species and two mixtures. Include the technology combinations
from Mix, Fusion and Frontier, varied initial workforces, local food,
fishery access, field quality, livestock and grazing. The buyer has
wood. The seller has plentiful plant food and little wood. Keep both
in ordinary player slots. Use the same three independent comparisons
within each opening.

* Vary the buyer's initial plant reserves between .15, 1.25 and
  six times its nominal need for the first turn. Zero initial animal
  and aquatic food in each sibling. Retain the herds and all native
  options to slaughter, fish, gather, farm, buy and sell.
* Resolve the identical publication against two new, hidden valuations
  at the seller. Give the seller a marginal value for food of .35 or
  2.2 per unit of wood at the opening inventories. The existing trade
  engine determines whether they agree and the realized exchange rate.
  No actor sees the seller decision. Require initial state, requested
  work and first demographic results to match between asks.
* Keep all controls outside trade unchanged, including movement,
  submitted investment order, workforce, management and livestock.
  Resolve the following alternatives once per distinct order.

| Publication | Interpretation |
|---|---|
| Original | Use the unmodified submitted values |
| Both | Apply the [wider curve and opening-value interpretation](THREE_GRAPH_PRICE_UNITS.md) to the same published schedules |
| Closed | Explicitly withhold wood and food using zero value and a high reserve on both |
| Provisional | Omit the two terms. This gives the simulator's provisional builders a chance to set each one. |
| Modest | Publish explicit demand for food at .8 wood per food at opening |
| Strong | Publish explicit demand at 4 wood per food at opening |

In the last two cases, publish the same exponential shapes as in the
controlled history study, a reserve of zero on wood and protection
against exporting food. These are fixed, active bids without knowledge
of the current ask. Do not give their chosen volumes to the actor.
Apply changes only to a submitted economic plan. An order without
one remains in the data and has identical price alternatives.
A missing actor schedule does **not** guarantee a closed market.
The simulator can derive a provisional curve or leave the good unpriced
([Trade.cs, lines 688–708](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Trade.cs#L688-L708)).
The closed comparison intervenes only in ordinary barter with this
supplier. Livestock and grazing transactions are separate.

## Frozen comparisons

1. Score the twelve complete exploratory draws in each opening.
   Reuse the [inventory forecasters](THREE_GRAPH_PRICE_UNITS.md) without
   adaptation. Compare the three architectures, both initializations,
   the simpler controls and fixed rules. Each selects a price intervention
   at fixed non-price controls. With the same scores measure selection of
   a whole program. Include a control which can only bid strongly.
2. Obtain fresh orders from the four curricula and simple policies in
   the [union study](THREE_GRAPH_UNION.md). Use the same timing,
   permissions, budget and decoder. Compare direct behavior, results
   with an inventory interpretation and scope to improve the outcome
   through price alone. Keep this separate from evaluation of forecasts.
3. Resolve native decisions under both supplier strategies. Do not
   condition actors, rankings or the baseline on the actual response.
   Continue all branches with ordinary native play for the second
   decision. Treat two decisions as a short diagnostic. Nothing here
   measures the long-run value of building a buffer.

Report realized imports and payment, consumption, unmet need,
population change and mastery. In addition to physical metrics,
compare choices under consumed food less .25 units per wood paid.
This is an illustrative accounting exercise. A zero payment charge
isolates consumption. The new labels are held entirely outside training.
For each quantity $y$ report the gap between a clairvoyant decision
and the best single choice without the current supplier response,

$$
\tfrac12 \sum_{s=1}^2 \max_i y_{is}
  - \max_i \tfrac12 \sum_{s=1}^2 y_{is}.
$$

Use the second term to assess the extra loss of each feasible ranking.
Compute at fixed staffing and across the whole catalog. Average over
proposals and training starts within the economic opening. Never
treat different stocks, hidden asks or branches as independent evidence.
These local diagnostics do not select models, transforms or a welfare
objective.

## Results on the exploratory orders

**Paying for food rarely changed consumption soon enough.** The
strong bid produced 1,797 settlements with a delivery across
3,456 proposal and supplier combinations. In 1,714 of those the
difference in food eaten from withholding exchange was at most
$10^{-6}$. More was eaten in 39 and less in 44. The closing
population was higher in three and lower in none. The two asks,
12 proposals and three reserve levels per root share a history.
A delivery count here counts a branch with a delivery once.

| Initial plant food | Native unmet need | Withhold exchange | Strong bid | Strong deliveries | More eaten | More residents |
|---|---:|---:|---:|---:|---:|---:|
| .15 times first need | 2.51 | 71.011 | 71.008 | 605 | 4 | 2 |
| 1.25 times first need | 1.08 | 1.645 | 1.645 | 627 | 35 | 1 |
| Six times first need | 1.06 | 1.646 | 1.646 | 565 | 0 | 0 |

The first three numeric columns give mean unmet food over both
resolutions per focal opening. The remaining columns count events
among 1,152 branch outcomes in each row. Original prices averaged
9.59 food received at 10.81 wood paid across the full comparison.
The two changes to curve interpretation together gave 15.26 at
16.49. The modest bid gave 18.49 at 10.17 and the strong bid 20.76
at 21.80. The provisional treatment settled no trades here.

The low-stock households make the distinction especially clear.
Against a mean 379.840 consumed with trade withheld and 379.844
with the strong bid, even perfect selection of the best of six
publications for each submitted workforce could deliver only 379.844.
Choosing both program and publication could reach 424.321.
Native reached 453.203. Exchange first clears during the continuation.
That timing, native continuation policy, large slaughter flows and
inherited shortages limit the interpretation. These figures leave
open the value of deliveries in later decisions.

### Transfer from ordinary towns

Use only the [inventory fits](THREE_GRAPH_PRICE_UNITS.md) with their
original scaling. Rank by predicted food eaten or by food eaten
less .25 times the payment. Average tied maximizers before averaging
starts. Loss is relative to the best action averaged over the two
supplier responses on the same opening. The column for price alone
holds each non-price order fixed. The last two columns permit the
forecaster to choose the entire program in the proposed menu.

| Current inventory features | Net loss, price alone | Net loss, full menu | Consumption loss, full menu |
|---|---:|---:|---:|
| Mean | 2.469 | 23.035 | 13.234 |
| Nearest | 2.153 | 14.415 | 14.388 |
| Ridge | .201 | 12.892 | 13.375 |
| Interaction | .247 | 11.845 | 13.486 |
| Trees | .063 | 15.874 | 13.083 |
| Graph, ordinary / cost | .000 / .305 | 10.687 / 12.882 | 10.643 / 11.826 |
| Flat, ordinary / cost | 1.204 / .458 | 16.855 / 14.662 | 15.604 / 13.219 |
| Combined, ordinary / cost | 1.504 / .263 | 14.852 / 13.955 | 13.484 / 13.043 |

The net price-only objective is nearly degenerate. Always withholding
exchange attains zero loss to displayed precision. No hidden-ask
advantage appeared on that metric. The full-menu reference is 444.300
for both quantities after rounding. The unrestricted native plan
averaged 454.214 eaten. Interpreting a low price loss as general
negotiating skill would be a mistake. The
[exploratory archive](../evidence/three-graph-elder/opportunity/risk.npz)
and [tables](../evidence/three-graph-elder/opportunity/risk.json) also
retain the ordinary observation treatments and the separate asks.

## Individual policies facing changes in reserves

Each [fresh request](../evidence/three-graph-elder/opportunity/risk-fresh.npz)
uses a fixed sampling key across all reserve levels of one root.
Resolve both seller terms on the same publication. These are
arithmetic means across the 48 roots, both asks and two starts
for each sampler, using 96 policy draws and 192 resolutions per
row per reserve level. Native has a single policy. The table
covers the first two decisions. Missing food is the sum of positive
unmet requirements. Wood paid refers to barter transactions.

| Original sampler | Imports at .15 | Imports at 6 | Wood at .15 | Consumed at .15 | Missing at .15 |
|---|---:|---:|---:|---:|---:|
| Native | 14.05 | 13.61 | 19.57 | 453.20 | 2.51 |
| Pooled graph | 5.53 | .84 | 6.68 | 399.44 | 52.67 |
| Pooled flat | 4.18 | .36 | 4.97 | 380.28 | 71.38 |
| Pooled combined | 5.82 | .70 | 6.78 | 389.93 | 61.98 |
| Pooled mean | 18.15 | 2.60 | 22.35 | 389.66 | 61.55 |
| Pooled neighbors | 17.65 | 2.44 | 21.53 | 384.31 | 66.91 |
| Pooled ridge | 12.45 | 1.73 | 15.46 | 377.83 | 73.40 |
| Pooled interaction | 15.68 | 1.42 | 19.20 | 379.46 | 71.31 |
| Pooled trees | 15.65 | 1.84 | 19.22 | 380.48 | 70.76 |
| Previous | 18.17 | 2.64 | 22.43 | 383.97 | 67.10 |
| Equal | 18.70 | 2.49 | 22.87 | 340.61 | 109.36 |

For graph, flat and combined the two [inventory corrections](THREE_GRAPH_PRICE_UNITS.md)
together gave **5.04, 3.88 and 4.75** imported in low reserves
and **5.57, 3.98 and 5.88** with ample reserves. The original
curves preserved a useful response to starting stock. Extra trade
in a rich village provides a poor reason to change price units.
In the low stock panel, 32 of the 3,264 direct positions across all
68 controllers gained consumption above $10^{-5}$ averaged over
the two asks by switching from withholding to a strong bid.
See the [gate comparison](THREE_GRAPH_GATE_WEIGHT.md) for actual
changes of publication decisions and the [herd interventions](THREE_GRAPH_RELIEF.md)
for a way to address the opening deficit.

Reproduce with `food_risk` stages `draft` and `fresh` on the risk
directory with `--probe "$probe"` after the four curricula, then
`food_risk_report` with `--direct`. Recompute all
[summary values](../evidence/three-graph-elder/opportunity/risk-fresh.json)
from the released arrays using `test_published_risk`.
