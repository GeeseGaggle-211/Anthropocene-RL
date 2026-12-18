# Pricing the opening inventory

## Protocol after checking controller participation

Restoring [ordinary trade eligibility](THREE_GRAPH_PARTICIPATION.md)
restored deliveries in eight commodity groups on the first 50 training
opens. The same 600 requests produced no food delivery. Opening food
often exceeds the scale of the sampled value curve by a large factor.
A high value at an empty store can be almost zero at the current stock.

Use the [mixed panel](THREE_GRAPH_UNION.md) with ordinary trading
slots. Keep every actual staffing, destination, claim, production,
civic, animal and expedition choice. Keep every price gate and floor.
In an additional **research-only** proposal path compare four
interpretations of the same price draws. For each published schedule
the direct actor currently supplies a value $V$ at zero inventory,
a quantity $N>0$ and $K=1$. For $Q$ units of opening inventory,
$M(Q)=V\exp(-Q/N)$ before native adjustments. Obtain $Q$ only from
the public commodity's Draws relations and owned account balances.
Sum all three food accounts and share the position for the two clothing
substitutes. No partner information or future inventory enters this
calculation.

A skipped price leaves the provisional curve builder available to
the simulator. References to opening a price below describe the actor's
gate for submitting a schedule. See the [explicit closure control](THREE_GRAPH_FOOD_RISK.md)
for the distinction between omission and a request declining barter.

| Interpretation | Published scale | Published value at zero |
|---|---:|---:|
| Original | $N$ | $V$ |
| Wider curve | $N+Q$ | $V$ |
| Current marginal value | $N$ | $V\exp(\min(16,Q/N))$ |
| Both changes | $N+Q$ | $V\exp(Q/(N+Q))$ |

Record how frequently the numerical cap of 16 binds. The last
interpretation has a log correction below one and no need for a cap.
All four are deterministic functions of a common sampled latent
action. Compare them as prospective decoders, without altering the
original actor or replay scores. The simulator observes the requested
schedule and remains free to withhold deliveries, substitute goods or
clear at a different point after the next settlement.

Collect one complete grid for every original exploration proposal in
the 320 fit and 144 inspection towns. Resolve duplicates once. Preserve
literal replay equality and verify identical results at the publication
date. Distinguish a foregone opportunity from a bad price. Separately
compare all fresh held orders from the four curricula. No retraining
of those policies and no assistance from the counterparty.

Fit additional public forecasts of quantities delivered by good,
wood paid and physical outcomes. Compare graph, flat and combined,
two paired initializations, eight passes and the simpler controls.
Use the same work and price candidates for each predictor. Include a
diagnostic that makes current marginal values explicit to the
opportunity head. The contrast of interest is a price change within
one original request. Assess price choices over the whole menu as a
separate decision. A price decision with no open schedules should tie.
Keep the packet's supply good and strategy hidden. Forecast all goods.

Measure delivery frequency, actual imported and exported quantities,
food consumed, technology and population. Rank price programs on
units delivered minus the cost of wood, with alternative accounting
charges of .25, .75 and 1.5 units per wood. Show results by supplied
commodity. These numbers provide common comparisons within a good.
They are arbitrary evaluation weights with no claim to welfare
equivalence across goods. The forecasts do not train on the scalar
scores. No production repricing, posttraining or selection on this
small inspection stream.

## What changed for the same workforce?

Across 144 held towns and 12 exploration profiles each, the four
interpretations gave 6,288 distinct native programs. The changes
affected deliveries at 312 of 1,728 profile positions, consumption at
103, population at five and mastery counts at three. The numerical
cap on the marginal interpretation would bind on 277 of 12,525
schedules. Both the wood schedule and the actually supplied good had
an explicit price on 1,056 profiles.

The following totals are for the 18 **food suppliers** only, hence 216
profile positions. Every column changes only the buyer's interpretation
of the same price draws. The branches share the same opening resources.
They are alternative possibilities, so these are sums for comparisons,
not one harvest.

| Interpretation | Profiles trading | Deliveries | Imported food | Paid wood | Eaten over both turns |
|---|---:|---:|---:|---:|---:|
| Original | 4 | 5 | 40.81 | 45.99 | 134699.59 |
| Wider curve | 40 | 49 | 624.12 | 874.61 | 134699.58 |
| Current marginal value | 24 | 24 | 313.20 | 315.19 | 134699.59 |
| Both changes | 55 | 69 | 785.17 | 1175.29 | 134699.57 |

Opening stocks were substantial in these cases. Increasing the
propensity to buy could consume a lot of wood with little immediate
change in nutrition. The [food stress test](THREE_GRAPH_FOOD_RISK.md)
examines scarce reserves explicitly. Across **all** goods, the two
changes together added some trade to 66 profiles and removed it
from 91. The main effect varied by commodity.

## What did the price prediction learn?

The [specialized head](../src/anthropocene_rl/three_graph/inventory_probe.py)
is trained to predict centered physical quantities across a whole
decision and within the four prices for one proposed program. The
optional additional inputs are publication, log marginal bid at the
current stock, log pressure $\log(1+Q/N)$ and whether the opening
stock exceeds the floor. For the neural models these enter a small
residual network on the dedicated path. They can influence the
ordinary path indirectly during joint training. The buyer sees all
its own schedules. The supplier's new offer stays hidden.

For each program choose the price interpretation maximizing predicted
units received less the listed charge per wood. The first three
columns give mean loss to the best of four in the same program. The
last gives loss when also selecting the program at .75. Average exact
ties equally for this table. The [numerical comparison](../evidence/three-graph-elder/opportunity/inventory.json)
also records the original deterministic first-tie rule, including
its advantage or disadvantage for heavily tied controls. The mean
with that rule gives .751 at .75 since it reuses the literal price.

| Score used | .25 | .75 | 1.50 | Whole order at .75 |
|---|---:|---:|---:|---:|
| Uniform draw | .591 | .449 | 1.344 | 1.755 |
| Always original | .485 | .751 | 2.258 | — |
| Always wider | .415 | .447 | 1.602 | — |
| Always current marginal | .836 | .234 | .439 | — |
| Always both | .629 | .365 | 1.077 | — |
| Neighbors with stock terms | .523 | .370 | 1.034 | 2.117 |
| Ridge with stock terms | .201 | .279 | .572 | 1.498 |
| Interaction with stock terms | .236 | .275 | .532 | 1.332 |
| Trees with stock terms | .409 | .338 | .813 | 1.374 |
| Graph | .384 | .237 | .439 | 1.605 |
| Flat | .487 | .301 | .439 | 1.388 |
| Combined | .485 | .273 | .458 | 1.385 |
| Graph with stock terms | .190 | .290 | .430 | 1.322 |
| Flat with stock terms | .248 | .279 | .452 | 1.295 |
| Combined with stock terms | .218 | .267 | .436 | 1.386 |

At the low wood charge, explicit stock terms improved the dedicated
graph, flat and combined losses and the regression controls were
competitive. At .75 a fixed interpretation was hard to beat. The
attainable value across complete orders at .75 was 1.526. The losses
in the final column use up much of this opportunity. Changing the
evaluation weight can reverse the comparison. No wood charge is a
measured exchange rate or a training target. The [supplier swap](THREE_GRAPH_GOODS.md)
checks how these decisions respond to the original good distribution.

## Can repricing rescue a freely drawn order?

[Fresh orders](../evidence/three-graph-elder/opportunity/inventory-fresh.json)
use the same 144 towns and 68 proposers. Across 9,792 positions, four
interpretations produced 15,774 distinct submissions. Imported food
totaled 0, 753.19, 32.38 and 2,747.83 in table order. Total trades
in any good went down with the fourth rule, from 1,452 positions
trading to 1,332. The curve changed recorded consumption above 1e-5 at
570 positions and population at 47. The archived consumption values
use float32. Around 560, one step is about .000061. The count reflects
rounded readings and small differences can disappear. Average consumption
went from 560.182 to 560.179. An import alone says little about need.

Consider only the 18 food suppliers. Combine the two starts to give
36 new draws per method. Count the presence of an explicit price at
least once in a draw, before changing its interpretation. Food under
the fourth rule is summed over alternative worlds. The native policy
imported 12.17 over its single pass through the 18 openings.

| Pooled proposal | Any price | Food price | Food and wood | Food received with both changes |
|---|---:|---:|---:|---:|
| Graph | 9 | 8 | 5 | 0 |
| Flat | 11 | 9 | 6 | 0 |
| Combined | 11 | 9 | 6 | 0 |
| Mean | 36 | 29 | 25 | 127.10 |
| Neighbors | 35 | 28 | 24 | 139.44 |
| Ridge | 30 | 25 | 23 | 116.90 |
| Interaction | 28 | 23 | 20 | 92.16 |
| Trees | 28 | 22 | 19 | 99.44 |
| Repeat staffing | 35 | 28 | 24 | 122.79 |
| Equal staffing | 35 | 28 | 24 | 129.78 |

None of these three neural proposals received food under **any**
of the four rules. They rarely submitted both schedules. Omission
can leave provisional trading available, and even publishing both
schedules cannot guarantee a counterparty. This points to the
[choice to run the economy](THREE_GRAPH_GATE_WEIGHT.md) as another
place to investigate. These runs do not identify the causal effect
of the earlier choice. The simple controls use a different proposal
mechanism. Recreate the counts with `goods == "Food"` from the
[fresh arrays](../evidence/three-graph-elder/opportunity/inventory-fresh.npz),
matching `drafts` to each method and both starts. In `details`, column
zero counts schedules and columns two and three indicate food and
wood. Reproduce after the mixed drafts with `price_collect` using
`--seeds 83 --direct` and the probe path, then `inventory_report`
using `--direct` in the same units directory.
