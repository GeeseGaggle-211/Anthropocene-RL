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

## Which instructions can change an outcome?

The 640 fitting openings contained 7,657 distinct programs. The
table counts openings. Positive means at least one order produced
something in that account. Variable requires the range across
orders to exceed $10^{-7}$. The last column counts changes of the
teacher's sampling profile relative to the residents teacher.
The same profile can produce more than one distinct order.

| Goal | Positive | Variable | Different profile |
|---|---:|---:|---:|
| Residents | 640 | 304 | 0 |
| Crop | 532 | 532 | 436 |
| Land gathering | 639 | 638 | 553 |
| Lake gathering | 166 | 166 | 143 |
| Marine gathering | 342 | 342 | 284 |
| Fishing | 510 | 510 | 419 |
| Animal products | 424 | 405 | 328 |
| Trade records | 319 | 317 | 255 |

## Choosing between complete orders

At each of 384 inspection openings offer one new proposal from each
of the three pooled neural actors and one from the tree proposer.
Use a common sampling key within each initialization. Keep repeat
draws. Each scorer sees the same four programs. Use the dedicated
cost head from each conditional adapter, choosing separately for each
quantity. The score of an order is a prediction before resolution.

Variable measures the share with an average span greater than
$10^{-7}$ across the two starts. Best is the mean amount available
with hindsight. The other columns measure the amount **missed**
relative to Best, averaging exact prediction ties. Smaller is
better. Food is divided by the demand of the opening population
over the two decisions. Residents are per opening resident. Trade
is a count. No single order need reach all of the listed maxima.

| Goal | Variable | Best | Uniform loss | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|---:|---:|---:|
| Residents | 49.0% | 1.0619 | 0.0384 | 0.0150 | 0.0150 | 0.0161 | 0.0147 |
| Crop | 76.6% | 0.3692 | 0.0565 | 0.0211 | 0.0136 | 0.0112 | 0.0153 |
| Land gathering | 94.0% | 0.3990 | 0.0509 | 0.0231 | 0.0252 | 0.0188 | 0.0194 |
| Lake gathering | 26.8% | 0.0424 | 0.0113 | 0.0065 | 0.0079 | 0.0059 | 0.0068 |
| Marine gathering | 55.2% | 0.1300 | 0.0191 | 0.0083 | 0.0096 | 0.0069 | 0.0082 |
| Fishing | 74.7% | 0.1702 | 0.0438 | 0.0047 | 0.0326 | 0.0125 | 0.0310 |
| Animal products | 49.0% | 0.0868 | 0.0099 | 0.0104 | 0.0071 | 0.0074 | 0.0056 |
| Trade records | 16.9% | 0.1927 | 0.0723 | 0.0273 | 0.0295 | 0.0234 | 0.0130 |

The combined model missed less crop and passive gathering than the
other two neural scorers. Trees led on trade count and animal products.
The graph scorer did worse than uniform selection for animal products
and particularly well for active fishing. The underlying receipts
include the native continuation. These are rankings of entire orders,
so a forecast can use correlations with decisions other than the
one suggested by the name of the goal.

### Where does the fishing result hold?

These figures use the same units as the fishing row above. The first
five rows keep the same four proposers and change the sample or
the weights. The remaining rows change where the orders come from.
Previous [samples around](../src/anthropocene_rl/three_graph/anchored_play.py#L36-L44)
a smoothed version of the previous workforce. Its
[prior](../src/anthropocene_rl/three_graph/anchored_collect.py#L72-L111)
also considers earlier work. The four simpler sources are Previous, trees, interaction
ridge and nearest. The last two rows use a different random key
for each source and rotate who gets which key, averaging all four
rotations. They reuse the same openings and orders.

| Source of options | Uniform loss | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|---:|
| All four, common key | 0.0438 | 0.0047 | 0.0326 | 0.0125 | 0.0310 |
| Towns | 0.0718 | 0.0070 | 0.0760 | 0.0251 | 0.0756 |
| Generated maps | 0.0270 | 0.0034 | 0.0066 | 0.0050 | 0.0042 |
| Archipelagos | 0.0327 | 0.0039 | 0.0078 | 0.0050 | 0.0036 |
| Resident weights | 0.0137 | 0.0022 | 0.0104 | 0.0046 | 0.0085 |
| Four graph | 0.0516 | 0.0102 | 0.0424 | 0.0287 | 0.0346 |
| Four flat | 0.0715 | 0.0111 | 0.0562 | 0.0370 | 0.0489 |
| Four combined | 0.0651 | 0.0128 | 0.0504 | 0.0302 | 0.0415 |
| Four trees | 0.0476 | 0.0265 | 0.0266 | 0.0230 | 0.0285 |
| Four previous | 0.0517 | 0.0207 | 0.0133 | 0.0128 | 0.0163 |
| Four simple sources | 0.0326 | 0.0058 | 0.0136 | 0.0086 | 0.0136 |
| Exploration menus | 0.1269 | 0.0297 | 0.0532 | 0.0484 | 0.0499 |
| Mixed, four key rotations | 0.0680 | 0.0136 | 0.0505 | 0.0338 | 0.0428 |
| Simple, four key rotations | 0.0617 | 0.0227 | 0.0255 | 0.0238 | 0.0262 |

On the mixed common-key menu the graph's losses were .0045 and
.0050 for the two initializations. Averaging the two losses within
each opening, graph beat trees on 143 openings and lost on 60,
counting differences under $10^{-7}$ as ties. The action-stratified
mean, nearest, ridge and interaction controls lost .0440, .0360,
.0257 and .0252. Training graph without a request code gave .0050.
The advantage therefore also occurs without learning to interpret
which goal is requested.

The advantage over trees was concentrated in the 144 constructed
towns. They account for 98% of the net gain with equal opening
weights. The ten strongest graph wins account for half the net
gain. Trees lost slightly less on Archipelagos. On four proposals
anchored to previous staffing, flat and combined did better than graph.
The importance of the proposer limits what this result says about
the choice of architecture.

Two further checks use the 768 individual menus from 384 openings
times two starts. The graph without a request code chose exactly
the same set of top programs as the conditional graph in 755,
including all 288 in towns. Also, 311 menus contained duplicate
programs. Giving every distinct top program one vote yielded fishing
losses of .00475, .03248, .01251 and .03080 for graph, flat, combined
and trees. The ranking pattern survived. The test below asks
whether the actor can produce such orders on demand.

## Follow-up specified after the direct fishing comparison

The graph obtained more fishing output when the request changed.
Most of that gain occurred when **neither** matched order contained a
new staffing plan. Several decisions changed together. Can the gain
be localized to orders given to a settlement, to parties already in
the field, or to changes of policy? This is an exploratory follow-up
on the same data. It cannot confirm the architecture ranking.

Keep all six neural adapters that accept a request and all five
simple controllers, both initializations and 384 openings. Compare
the fishing request at each opening to each of the seven other pure
requests. Do not give extra weight to a pair that can be changed.
Freeze the opening, neighbor orders, rights, ongoing obligations,
weather stream and native continuation. Resolve all eight combinations
of three sets of instructions.

* The **settlement** block includes whole management plans, with
  assignments, work lists, prices, fishing grounds and herds, or
  the actual alternative such as moving to a destination or
  dispatching a party. Keep the conditional decisions together.
* The **party** block contains all orders and foraging settings for
  existing parties. The party block can affect more than fishing.
* The **policy** block consists of civic focus, fission policy and
  immigration policy. Keep the original decision subjects.

Require that taking all blocks from either donor reproduces the
original request. Deduplicate by the full program. Reuse observed
outcomes of unchanged submissions, with an independent replay check
at every opening. Resolve previously unseen combinations through
the existing native validator. No repair or likelihood credit.
The crossed programs need not be likely under either donor's
action distribution.

Average the marginal contribution of each block over the six orders
of exchanging them. Also show the effects when moving that block
first and last. Require exact decomposition of each matched outcome
up to numerical tolerance. Measure both decisions' fishing output,
first population, total food received, closing population and
deliveries. Report changes of location, party orders and workforce
plans separately. These are short interventions on particular
programs. They do not establish the desirability of a move, an
expedition or an economic system over generations.
