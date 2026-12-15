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

## Can the actor generate an order for the goal?

Yes, to different degrees. Each row below gives the **actual
amount** when requesting the named quantity. The last four
columns show the gain relative to asking the same model for each
of the other seven goals with the same opening and random key,
averaged over alternatives, openings and starts. Variable counts
the original exploration menus with a meaningful spread. Those
menus do not limit the direct sampler. All 384 openings count,
including the ones with a constant exploration outcome. The three
neural columns use the conditional variant.

| Goal | Variable | Native | Graph | Flat | Combined | Trees | Gain graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| residents | 213 | 1.0925 | 1.0170 | 1.0182 | 1.0122 | 1.0369 | 0.0228 | 0.0121 | 0.0139 | 0.0261 |
| crop | 297 | 0.4010 | 0.3083 | 0.2990 | 0.2986 | 0.3664 | 0.0516 | 0.0354 | 0.0458 | 0.0716 |
| terrestrial | 380 | 0.3240 | 0.4114 | 0.3913 | 0.4057 | 0.4008 | 0.0615 | 0.0327 | 0.0505 | 0.0724 |
| lake | 109 | 0.0423 | 0.0355 | 0.0277 | 0.0266 | 0.0447 | 0.0052 | 0.0007 | 0.0014 | 0.0154 |
| marine | 226 | 0.1093 | 0.1143 | 0.1090 | 0.1146 | 0.1279 | 0.0071 | 0.0030 | 0.0080 | 0.0233 |
| fishing | 308 | 0.0981 | 0.1651 | 0.1182 | 0.1241 | 0.1499 | 0.0463 | 0.0080 | 0.0190 | 0.0449 |
| products | 203 | 0.0811 | 0.0816 | 0.0819 | 0.0826 | 0.0904 | 0.0023 | 0.0011 | 0.0032 | 0.0137 |
| exchange | 147 | 0.0703 | 0.1185 | 0.1081 | 0.1224 | 0.1979 | 0.0086 | 0.0013 | 0.0128 | 0.0430 |

The conditional graph, flat and combined controllers each raised
their requested quantity in 15 of 16 comparisons of means by goal
and initialization. The exception was one exchange comparison for
graph and flat and one lake comparison for combined. The five
simple controllers did so in 16 of 16 each. These comparisons
reuse worlds and the same teachers. They demonstrate response to
a request, with no claim that the model knows which goal is best.

The first residents objective illustrates the distinction. Asking
for population helped the graph by .0228 relative to its other
instructions. Yet its 1.0170 fell below 1.0201 from the earlier
pooled actor and 1.0925 from native. Flat and combined also fell
below their previous pooled actors. Trade count increased under
an exchange request, but on that goal several simple controllers
achieved more than twice the native count. The count ignores
quantity and terms.

### All direct comparators

Each goal-aware entry uses the corresponding **different**
instruction in each column. Fixed controllers use the same order
across columns. Joint is the earlier pooled actor, blind sees no
goal code, and separate detaches the contrast loss as described
above. Neither the mean controller nor trees have to synthesize a
neural request vector. They classify an exploration profile for
the requested goal, then the sampler realizes the order. Results
are in physical units per initial person or normalized to need
as above, except exchange, which is a count.

| Controller | People | Crop | Land | Lake | Marine | Fishing | Products | Exchange |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 1.0925 | 0.4010 | 0.3240 | 0.0423 | 0.1093 | 0.0981 | 0.0811 | 0.0703 |
| previous | 0.9961 | 0.3332 | 0.3148 | 0.0351 | 0.1100 | 0.0804 | 0.0764 | 0.1953 |
| equal | 0.9335 | 0.2542 | 0.2626 | 0.0260 | 0.0880 | 0.0706 | 0.0695 | 0.1927 |
| graph joint | 1.0201 | 0.3231 | 0.3448 | 0.0362 | 0.1125 | 0.1418 | 0.0767 | 0.0964 |
| flat joint | 1.0190 | 0.2916 | 0.3568 | 0.0267 | 0.1078 | 0.1171 | 0.0804 | 0.1055 |
| combined joint | 1.0181 | 0.3047 | 0.3519 | 0.0300 | 0.1125 | 0.1268 | 0.0749 | 0.1120 |
| graph blind | 0.9846 | 0.2423 | 0.3643 | 0.0318 | 0.1078 | 0.1226 | 0.0800 | 0.1133 |
| flat blind | 1.0071 | 0.2652 | 0.3632 | 0.0271 | 0.1067 | 0.1138 | 0.0805 | 0.1081 |
| combined blind | 1.0033 | 0.2542 | 0.3665 | 0.0246 | 0.1047 | 0.1084 | 0.0807 | 0.1081 |
| graph separate | 1.0169 | 0.3070 | 0.4116 | 0.0356 | 0.1150 | 0.1657 | 0.0813 | 0.1159 |
| graph conditional | 1.0170 | 0.3083 | 0.4114 | 0.0355 | 0.1143 | 0.1651 | 0.0816 | 0.1185 |
| flat separate | 1.0214 | 0.3052 | 0.3974 | 0.0277 | 0.1084 | 0.1262 | 0.0819 | 0.1133 |
| flat conditional | 1.0182 | 0.2990 | 0.3913 | 0.0277 | 0.1090 | 0.1182 | 0.0819 | 0.1081 |
| combined separate | 1.0129 | 0.2991 | 0.4066 | 0.0274 | 0.1135 | 0.1255 | 0.0819 | 0.1198 |
| combined conditional | 1.0122 | 0.2986 | 0.4057 | 0.0266 | 0.1146 | 0.1241 | 0.0826 | 0.1224 |
| mean | 1.0129 | 0.3631 | 0.4066 | 0.0449 | 0.1193 | 0.1484 | 0.0845 | 0.2031 |
| nearest | 1.0237 | 0.3630 | 0.3896 | 0.0427 | 0.1269 | 0.1524 | 0.0804 | 0.2122 |
| ridge | 1.0175 | 0.3443 | 0.3630 | 0.0371 | 0.1193 | 0.1385 | 0.0804 | 0.2031 |
| interaction | 1.0084 | 0.3490 | 0.3747 | 0.0378 | 0.1197 | 0.1381 | 0.0840 | 0.1992 |
| trees | 1.0369 | 0.3664 | 0.4008 | 0.0447 | 0.1279 | 0.1499 | 0.0904 | 0.1979 |

### Mixed requests

With no mixed training examples, compare an equal-weight input
against the expected result of randomly asking for one constituent
goal. The first mixture averages the three gathering sources. The
second averages fishing and animal products. A dash marks a policy
without a mixed input. The small signed differences include
reversals, so these tests do not demonstrate reliable interpolation.

| Controller | Gathering lottery | Mixed | Fishing and products lottery | Mixed |
|---|---:|---:|---:|---:|
| graph conditional | 0.1726 | 0.1756 | 0.1106 | 0.1121 |
| flat conditional | 0.1701 | 0.1716 | 0.0978 | 0.0982 |
| combined conditional | 0.1711 | 0.1689 | 0.0978 | 0.0970 |
| graph separate | 0.1734 | 0.1754 | 0.1104 | 0.1115 |
| flat separate | 0.1713 | 0.1721 | 0.1003 | 0.0985 |
| combined separate | 0.1709 | 0.1704 | 0.0975 | 0.0981 |
| trees | 0.1724 | — | 0.1104 | — |
| mean | 0.1701 | — | 0.0973 | — |
| nearest | 0.1696 | — | 0.1087 | — |
| ridge | 0.1638 | — | 0.1038 | — |
| interaction | 0.1629 | — | 0.1031 | — |

### From a fishing request to a different order

Positive and Negative compare each direct fishing request with
the expected result of asking for another goal at the **same**
opening and initialization, out of 768. Orders and Staffing
measure the share of 5,376 individual paired requests that differed.
The last three columns report the actual amount when asking for
fishing. Archipelagos is a subset of maps.

| Controller | Gain | Positive | Negative | Orders | Staffing | Maps | Towns | Archipelagos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| graph separate | 0.0487 | 452 | 74 | 77.6% | 23.0% | 0.1323 | 0.2213 | 0.1514 |
| graph conditional | 0.0463 | 451 | 75 | 77.6% | 22.6% | 0.1315 | 0.2211 | 0.1433 |
| flat separate | 0.0153 | 265 | 98 | 64.5% | 21.6% | 0.1184 | 0.1391 | 0.1260 |
| flat conditional | 0.0080 | 238 | 99 | 58.9% | 20.6% | 0.1077 | 0.1356 | 0.1145 |
| combined separate | 0.0204 | 311 | 119 | 69.7% | 22.8% | 0.1270 | 0.1232 | 0.1345 |
| combined conditional | 0.0190 | 304 | 126 | 69.4% | 23.8% | 0.1287 | 0.1164 | 0.1423 |
| mean | 0.0529 | 456 | 137 | 95.9% | 63.8% | 0.1583 | 0.1321 | 0.1721 |
| nearest | 0.0478 | 460 | 110 | 83.1% | 61.8% | 0.1496 | 0.1572 | 0.1619 |
| ridge | 0.0365 | 415 | 147 | 80.7% | 61.5% | 0.1420 | 0.1327 | 0.1578 |
| interaction | 0.0331 | 412 | 149 | 81.3% | 62.9% | 0.1395 | 0.1358 | 0.1478 |
| trees | 0.0449 | 474 | 102 | 82.3% | 55.5% | 0.1511 | 0.1480 | 0.1629 |

The graph gained .0434 and .0492 in the two starts. The mean
control had a larger average change in response to the request,
starting from different behavior on other goals. The graph
produced more fish than trees overall, driven by the constructed
towns. On maps the mean controller and trees both produced more.
A high ranking on the common four-order test was insufficient
to establish a strong actor.

**Other changes under the same fishing request** are differences
from the same seven alternative instructions. First and closing
population use the initial population as denominator. Food, meat
from slaughter, crop and terrestrial gathering use demand over
both decisions. Shortfall is unmet food relative to actual
requirements. Negative shortfall is an improvement.

| Controller | First people | Closing | Food | Meat | Shortfall | Crop | Land | Exchange |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| graph conditional | 0.0298 | 0.0130 | 0.0221 | -0.0257 | -0.0259 | 0.0568 | -0.0519 | -0.0138 |
| flat conditional | 0.0172 | 0.0084 | -0.0060 | -0.0228 | -0.0167 | 0.0414 | -0.0306 | -0.0136 |
| combined conditional | 0.0295 | 0.0215 | -0.0251 | -0.0461 | -0.0221 | 0.0492 | -0.0359 | -0.0273 |
| trees | 0.0031 | -0.0296 | -0.0603 | -0.0289 | -0.0123 | 0.0296 | -0.0818 | -0.0478 |

The conditional graph issued no new management plan on either
side of 4,039 of 5,376 pairs. Those comparisons contributed
.04110 to the total gain of .04632, or 88.7%. More than one
block of instructions changed in 1,926 pairs. Both facts
come from [the submitted orders](../evidence/three-graph-elder/opportunity/priority-paths.json).
Neither alone separates movement, staffing, orders for existing
parties and civic choices. No new plan can still mean continuing
work by people already assigned to it.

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

## What actually changed the fishing return?

**Movement drove the effect in towns. Orders to existing parties
accounted for most of it on generated maps.** The change in catch
under the graph's fishing instruction provides little evidence that
it learned to assign the workforce better.

The [native comparisons](../evidence/three-graph-elder/opportunity/fishing-orders.json)
cover $384 \times 2 \times 7 \times 11 = 59{,}136$ pairs. The
473,088 combinations include many repeats. After reusing the direct
submissions, 14,604 distinct additional programs remained. We
submitted these and 384 reference replays. The native probe accepted
all 14,988. Each reference reproduced the original execution and
both decisions' receipts. Both endpoints matched the original
physical results for every pair.

First and Second split the additional fish by decision, dividing
each by **the same demand over both decisions**. The three columns
after Gain split that same gain by which instructions caused it.
For a set $S$ of blocks from the fishing order, let $y(S)$ be the
return with all other blocks from the alternative. For each of
the six permutations $p$ of the three blocks, $S_p(b)$ contains
the blocks preceding $b$. The reported amount is

$$
\phi_b=\frac{1}{6}\sum_p
  [y(S_p(b)\cup\{b\})-y(S_p(b))].
$$

The three amounts sum to the difference for every outcome on every
pair before rounding. This splits interactions between the orders.
It conditions on a given opening and the same continuation rule.
What the next native Elder actually does can change.

| Controller | First | Second | Gain | Settlement | Party | Policy |
|---|---:|---:|---:|---:|---:|---:|
| graph separate | 0.03627 | 0.01243 | 0.04870 | 0.02541 | 0.02319 | 0.00010 |
| graph conditional | 0.03486 | 0.01146 | 0.04632 | 0.02500 | 0.02126 | 0.00006 |
| flat separate | 0.01144 | 0.00385 | 0.01529 | 0.00464 | 0.01057 | 0.00009 |
| flat conditional | 0.00460 | 0.00340 | 0.00799 | 0.00281 | 0.00505 | 0.00013 |
| combined separate | 0.01675 | 0.00361 | 0.02036 | 0.00117 | 0.01919 | -0.00001 |
| combined conditional | 0.01575 | 0.00330 | 0.01905 | -0.00206 | 0.02108 | 0.00002 |
| mean | 0.03202 | 0.02092 | 0.05295 | 0.03298 | 0.01999 | -0.00002 |
| nearest | 0.03504 | 0.01272 | 0.04776 | 0.03206 | 0.01575 | -0.00005 |
| ridge | 0.02784 | 0.00866 | 0.03650 | 0.01871 | 0.01781 | -0.00003 |
| interaction | 0.02183 | 0.01129 | 0.03312 | 0.01663 | 0.01653 | -0.00005 |
| trees | 0.03264 | 0.01223 | 0.04488 | 0.02938 | 0.01554 | -0.00004 |

### How the location affects the explanation

| Domain and controller | Gain | Settlement | Party | Policy |
|---|---:|---:|---:|---:|
| towns graph conditional | 0.04566 | 0.04566 | 0.00000 | 0.00000 |
| towns flat conditional | -0.00500 | -0.00500 | 0.00000 | 0.00000 |
| towns combined conditional | -0.01997 | -0.01997 | 0.00000 | 0.00000 |
| towns mean | 0.01632 | 0.01632 | 0.00000 | 0.00000 |
| towns trees | 0.02589 | 0.02589 | 0.00000 | 0.00000 |
| maps graph conditional | 0.04672 | 0.01260 | 0.03402 | 0.00010 |
| maps flat conditional | 0.01579 | 0.00750 | 0.00809 | 0.00020 |
| maps combined conditional | 0.04246 | 0.00869 | 0.03373 | 0.00004 |
| maps mean | 0.07493 | 0.04298 | 0.03198 | -0.00003 |
| maps trees | 0.05627 | 0.03147 | 0.02486 | -0.00006 |
| Archipelagos graph conditional | 0.05400 | 0.01018 | 0.04347 | 0.00035 |
| Archipelagos flat conditional | 0.01452 | 0.00822 | 0.00594 | 0.00036 |
| Archipelagos combined conditional | 0.04788 | 0.00721 | 0.04056 | 0.00012 |
| Archipelagos mean | 0.07999 | 0.04608 | 0.03401 | -0.00011 |
| Archipelagos trees | 0.05662 | 0.03213 | 0.02467 | -0.00018 |

* **Towns.** In 445 of 2,016 comparisons for the conditional graph,
  both settlement orders moved the same settlement and only the
  destination differed in that block. Those pairs contributed
  .03783 of the .04566 gain, or 82.9%. Changing the kind of order
  contributed .00663 across 170 pairs. Changing one management
  plan to another contributed .00120 across 554. These amounts
  use all pairs in the denominator.
* **Maps.** The party block contributed .03402 of .04672, or
  72.8%. Its contribution from the 575 pairs with a change in
  explicit `Fish` instructions was .03404. Other party decisions
  can also change in those pairs. The mean controller and trees
  had larger overall gains here, as well as larger absolute catches.
  Archipelagos belongs to this map sample.
* **Population weighting.** Weighting each opening by its residents
  gives gains of .01128, .00356 and .00396 for conditional graph,
  flat and combined, versus .01925 for mean and .01841 for trees.
  The typical opening and the typical resident see different gains.

The next table uses the conditional graph. First exchanged and Last
exchanged change just that block from the alternative when none or
both of the other blocks have been exchanged. Difference averages
the absolute difference of those two effects across pairs. The
last four columns show the same block's average contribution to
other physical changes. Closing measures people after two decisions.

| Block | First exchanged | Share | Last exchanged | Difference | First residents | Closing | Food | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Settlement | 0.02460 | 0.02500 | 0.02539 | 0.00378 | 0.02604 | 0.00832 | 0.00737 | -0.01376 |
| Party | 0.02089 | 0.02126 | 0.02164 | 0.00346 | 0.00433 | 0.00575 | 0.01497 | 0.00000 |
| Policy | 0.00005 | 0.00006 | 0.00008 | 0.00032 | -0.00055 | -0.00105 | -0.00024 | 0.00000 |

The settlement changes also cost .01376 trades on average. To
attribute a gain to adding a fisher, hold mode, destinations,
work list and party orders fixed and compare explicit assignments.
The [occupation tests](THREE_GRAPH_WORK_OUTLOOK.md) study that
narrower question. This crossover gives the total effect of intact
blocks, including downstream changes in the village.

## Reproduction

The [three priority archives](../evidence/three-graph-elder/opportunity/priorities.json)
record the source hashes. The [order labels](../evidence/three-graph-elder/opportunity/priority-paths.npz)
and [crossed requests and outcomes](../evidence/three-graph-elder/opportunity/fishing-orders.npz)
support verification with the two test files below. The latter
archive stores request fingerprints and indices, with outcomes for
each distinct submission. Raw orders can be regenerated through
[goal_play](../src/anthropocene_rl/three_graph/goal_play.py) and
[fishing_orders](../src/anthropocene_rl/three_graph/fishing_orders.py).

For native regeneration start with the [pooled fit](THREE_GRAPH_UNION.md#reproduction)
including its anchored map archives and the [four fresh draws](THREE_GRAPH_SAMPLING.md#replay).
Enable `--food` when generating both sets of direct orders. Use the
same CapitalProbe against [simulator 0f021ff](https://github.com/GeeseGaggle-211/Anthropocene/tree/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2).
Set `lab` to the working directory containing `anchor`, `common` and
`redraw`, `out` to a writable directory containing `union.npz` and
`redraw.npz`, and `probe` to the DLL. Use fresh output names.

```bash
m=anthropocene_rl.three_graph
p="$lab/priorities"
q="$lab/routes"
mkdir -p "$p" "$q"
python -m "$m.union_collect" "$p" --probe "$probe" --food
python -m "$m.anchored_collect" "$p" --probe "$probe" --food
for s in 73 79
do
    python -m "$m.goal_probe" "$p" --seed "$s"
done
python -m "$m.goal_play" "$p"
python -m "$m.union_collect" "$p" --probe "$probe" --direct --seeds 83 \
    --town-source "$lab/common" --food --shapes Towns Continents Pangaea Archipelagos
for mode in menu fresh direct
do
    python -m "$m.goal_score" "$p" "$mode" --out "$out"
done
python -m "$m.goal_report" "$p" --out "$out"
python -m "$m.priority_paths" "$p" --out "$out"
python -m "$m.fishing_orders" "$q"
python -m "$m.union_collect" "$q" --probe "$probe" --direct --seeds 83 \
    --town-source "$lab/common" --food --shapes Towns Continents Pangaea Archipelagos
python -m "$m.fishing_order_report" "$q" --out "$out"
python -m pytest -q tests/test_priorities.py tests/test_fishing_orders.py
```
