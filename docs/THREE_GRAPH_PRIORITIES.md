# Does a requested economic priority change the Elder's order?

## Diagnostic plan before the additional source replays

The [mixed curriculum](THREE_GRAPH_UNION.md) ranks first population
and then first food when choosing the imitation example. Exchange
first clears on the following decision. A cheap or expensive price
cannot distinguish two teachers with the same first results. The
[food ledger](THREE_GRAPH_HARVEST.md) also shows why a change in
production can be hard to identify from aggregate food alone.

Test **one supervised actor with different public requests**. Ask for
one physical outcome at a time at the same opening. Keep the simulator,
action permissions and obligations unchanged. A priority here is
an experimental question asked of a model. It creates no new gameplay
objective or observation of future state and supplies no PPO reward.

### The eight requests

| Priority | Quantity used for the teacher |
|---|---|
| Residents | First closing population including daughters, per opening resident |
| Crop | Cultivation |
| Land gathering | Resident gathering on land |
| Lake gathering | Aquatic gathering |
| Marine gathering | Marine gathering |
| Fishing | Fishing and FisheryHarvest, separate from passive aquatic food |
| Animal products | Animal Product, excluding slaughter |
| Exchange | Settled external trade records, irrespective of commodity and price |

Sum food per source over the same two decisions as the mixed study.
Normalize each by demand at the opening population over elapsed time.
Keep the native continuation including changes of population and
work. A priority over both decisions can change the preferred opening
through that continuation. The number of trade records is a measure
of access to the exchange mechanism. It says nothing about whether
the price justifies the payment.

Reconcile every source with production, overflow and the original
receipts, including hunting, incidental party forage and slaughter.
In the earlier 26 measurements `land` combines crop and terrestrial
resident gathering. The `gather` field combines party forage and
both aquatic sources. These definitions follow
[the engine's demographic aggregates](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L1777-L1793).
The new split uses the underlying transfer kinds as well. It keeps
all three passive sources visible to the experiment even where there
is no separate action for them.

### Same public teacher support, new goal codes

Use all 640 original fitting menus and 384 inspection menus on the
direct engine with ordinary trading slots in the towns. Include all
original exploration profiles and keep exact latent choices. Require
the extra native instrument to reproduce the old outcomes. Grade
actions on public information alone. Keep a separate count of
openings with any difference in the requested quantity, teachers
which change with the goal, and those where the goal cannot be met.
An insensitive sampled menu is weak evidence about the economy.

For each request choose the most productive submitted plan on that
measure, resolving ties by first residents, first food and the same
keyed order as in the earlier imitation comparison. Retain unchanged
choices in training and in aggregate results. Use a cyclic schedule
with a keyed starting position for each fitting opening. Across eight
passes each opening appears once with each request. Keep paired
initializations 73 and 79, inspection on 83, and the same minibatches
and optimizer settings as the mixed fits. The eight requests were
fixed by coverage of exchange, continuity and the food sources.
No loss weight is selected on the held cases.

### Compare forecasting and direct control

Freeze the graph, flat and combined pooled actors. Give each a new
small state projection and an adjustment shared by candidate rows,
with zero initial change to the controller's logits. Use each actor's
own candidate representation, the projected public state and a
learned embedding of a supplied goal vector. Preserve availability,
active-head order, all latent distributions, apportionment, price
curves and work priority. A preference for a source can influence a
worker draw but cannot tell the game which harvest must occur.

Also predict levels and centered effects for the eight quantities
from the same state projection and the frozen proposed-plan features.
Use only the fitting labels for scale. Compare three paths.

* **Blind** receives the average request vector regardless of the
  example. All three losses train the shared state projection.
* **Conditional** gets the real one-hot request, with the same losses.
* **Separate** gets the same request, with the contrast head trained
  on a detached state projection. The ordinary level loss still
  reaches the projection. Separate any gradient clipping across
  these parameter groups.

The forecasts themselves receive no request vector. They must
predict all eight quantities. Score the same held exploratory orders
and a separate four-draw test on the [fresh catalogs](THREE_GRAPH_SAMPLING.md).
Use the original public mean, neighbors, ridge, interaction and tree
controls for prediction. For direct simple controls fit the five
existing proposal classifiers separately for each request. Retain
the earlier pooled draws, previous allocation, equal allocation
and full native response. Each control that selects a profile receives
a fresh conditional realization of it. Compare exactly one direct
sample per task, policy and initialization against common neighbors.
Use identical random keys across goals within a start. Do not
introduce search or feed any realized preference back into sampling.

At inspection only add two mixtures, one with equal weights over the
three resident gathering sources and one splitting weight between
fishing and managed animal products. For neural models supply the
corresponding convex combination of request codes. Compare this
against a lottery over the individual requests for every model,
including the simpler controls. No mixed-request labels in training.

### Measures

Give each opening equal weight and retain the paired starts.
For each goal compare the measured outcome requesting it with the
average under other requests and the blind model on the same state.
Report changes in instructions and outcome, gains and losses, people
and food foregone, differences by panel and active opportunity counts.
For menus report the loss to the best available program separately
for each physical objective with tied scores split equally. Track
a conditional forecast gradient separately from the ability to
generate a relevant action. A positive result on this diagnostic
does not establish that the resulting controller can choose a
social objective or sustain it over generations.
