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
