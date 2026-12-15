# Before a settlement can assign its workforce

## Protocol before generating the individual decisions

At the earliest [repeated starts](THREE_GRAPH_FORECAST_PLAY.md)
33 of 48 players had no opportunity for an economic plan. They
still had residents. The [native capability check](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L362-L368)
requires a resident camp with agriculture, husbandry or fishing
enabled. A party can fish even where there is no plan to project.
This also matters at pretraining time.

In the [earlier menu comparison](THREE_GRAPH_PREVIEW.md), 88 of 640
fitting openings contained **no** plan to project in any program.
First food varied in all 88. First unmet demand varied in 49 and
first population in 14. The corresponding counts for inspection
were 69 of 384 openings, 69, 40 and 13, using a spread above
$10^{-7}$. The measurement asks what the teacher can distinguish.
An identical population result can hide a different harvest.

Can we reveal more of the opportunity by describing the land and
water accessible from a proposed destination? Can the Elder distinguish
the contribution of one party from a change in the village order?
This is a supervised diagnostic within existing seed, optimizer and
hardware limits. It keeps both generators and all weights in the
repeated experiment frozen.

### Native interventions

Use the first three dates of the existing procedural sample, after
0, 3 and 7 decisions. Keep the same ten focal owners per date per
map, the same simultaneous opponents, same public observation and
same native continuation as the pooled experiment. Use model and
world streams 73 and 79 on Continents and Pangaea for fitting.
Inspect 83 on those shapes and on Archipelagos. This gives 120
fitting and 90 inspection openings. Also keep cases where the
settlement can make plans, including its commercial and maintenance
choices. The repeated starts at turn 6 do not enter fitting.

For one comparison hold the party orders constant. Vary the home
decision over staying, each offered move, and minimum, middle and
maximum legal dispatch where available. For staying use a public
continuation where the economy has opened, and ordinary inaction
elsewhere. In the second comparison hold the settlement and every
other party fixed. For each existing party vary all offered ordinary
orders and destinations, including fishing, return, prospecting
and incidental foraging settings where legal. Do not synthesize
absent sites. Keep civic choices and starting obligations fixed.
Deduplicate whole requests without dropping repeated alternatives
from the decisions where they apply. Replay a known control at each
opening. Require native acceptance and the same reference outcome
at every opening. Do not give invalid or repaired program credit.

### Inputs and supervision

Keep the graph, flat MLP, combined, mean, nearest, ridge,
interaction ridge, extra trees and uniform comparison. Retain
the original pooled encoders and the public settlement forecasts.
Use three nested public views.

1. Reuse the quantities and public projections of the earlier
   preview comparison.
2. Add information about the actual destination and nearby public
   resources of each subject in the order. Use observed bands and
   known connectivity. Preserve missing observations. Track
   staffing, party size, task and carried goods.
3. Also express rough food availability relative to consumption
   and labor, keeping a simple public estimate as an independent
   control. Label approximations and keep them out of the engine.
   Never evaluate a trial settlement or import future climate, hidden
   competition, other players' proposals or the native choice.

For each view, compare practice on the original 640 menus with
practice including the new distinct programs at the 120 relevant
openings. Retain the rest of the economy, including the original
trading town and advanced technology observations. Match input
width and initialization across the new fits. Use the same optimizer,
updates, opening shuffle and auxiliary objectives as the linked
policy in the forecast study. Additional programs change both
exposure and the distribution of the labels. This is not a test
of an equal number of program examples.

### What would be convincing?

Score the new decisions at inspection in physical units. For each
choice give the best offered outcome in hindsight, span,
foregone food per unit of opening demand, missed population per
opening resident and the gap to the native response. Keep original
and new cases distinct. Aggregate parties within their opening.
Report the influence of one party separately from a move of the
home, and the conditional choice between destinations separately
from staying. Contrast the two trained policy questions with the
dedicated difference readouts. Measure transfer to the earlier
complete programs, including decisions outside these dates.
Test whether a numerical change in predicted output reaches a
different choice. The physical questions disagree. None is a new
posttraining reward. Estimates from this reused inspection stream
cannot select a model or establish readiness.

### A reproducible rough estimate

The [estimator](../src/anthropocene_rl/three_graph/movement_features.py)
receives only the public view, the submitted orders and their public
plan outlooks. For each home or party it records origin, destination,
fishing target, known routes to the home, party provisions, selected
task, intended headcount, nearby settlement counts and visible one-hop
land, lake and marine resources. The numerical vector pools homes
and parties separately, weighted by their opening populations.
It costs 192 features per program. It can lose distinctions between
two small parties. Neither subject IDs nor catalog positions become
numerical inputs. Unknown tiles have a presence indicator of zero.
Summed indicators count visible neighbors.

To make the estimate explicit, take midpoints $m$ of the five
[visible bands](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Resources/AnnualLandFoodOpeningConfig.json#L272-L287)
bounded by 0, .03, .25, .5, .8 and 1. Over $I$ scheduled base
intervals, estimate tile supply as

$$S=70m(\text{food})+30I m(\text{productivity}).$$

The units follow the [public tile observations](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Agents.cs#L85-L92).
For a camp without a submitted economic plan, sum these quantities
over each visible resource type at and beside the proposed site.
Exclude ocean and elevation levels at least 10 from this
approximation. With $n$ residents, after subtracting a dispatch,
apply a fraction
$\min(1,(1-.78^I)n/24)$, then cap the total at $1.8nI$ and prorate
by resource type. These are based on the [configured rates](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Resources/AnnualLandFoodOpeningConfig.json#L201-L215)
and [gathering requests](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L633-L674).
For a submitted plan take its public midpoint for food once.
An explicit return to a stationary home is a separate feature.
[Native reintegration follows production](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnResolver.cs#L199-L221),
so the camp cannot spend returning labor immediately.

For a party of size $p$, estimate a [fishing claim](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L356-L370)
of $\min(S,2.6pI)$ at its target. Treat a known hunter path of cost
at most three to its home as supplied. Else limit the estimated
catch to the unused portion of 2.5 times scheduled party consumption.
Include rough [local foraging](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L421-L433)
by a disconnected party up to the lowest of tile supply, $pI$ and
uncovered consumption after carried provisions. Count exposure to
a hunt without assuming the kill succeeds. Sum income and compute
a nonnegative gap after public food stocks and remaining parties'
opening provisions. Expose 15 log-scaled amounts divided by opening
need before applying $\log(1+x)$.

This estimate ignores simultaneous depletion, failed moves, hidden
competition, animal movement, actual regeneration, disconnected
delivery and new parties' economic behavior. It can double count
a contested site. It can treat provisions far from camp as
available locally. [Native supply](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Logistics.cs#L9-L29)
checks reachability from camp with passability rules. The estimate
uses visible weighted edges from the party. It omits the carrying
floor and the expedition bonus, and discounts a forage request
for carried food where native demand does not. It predicts no
births, deaths, slaughter, trades
or capital. Score its own food, food excluding slaughter and gap
as simple controls. No order is masked by it.

### Matched fitting and measurement

* Keep [the prior forecaster](THREE_GRAPH_PREVIEW.md) at eight
  epochs and eight openings per update. Append the same 207 input
  columns plus their contrasts to the explicit continuation in all
  arms. Zero both groups in the prior view, then reveal the local
  features, then the 15 projections too. The matching applies to
  these new fits. The earlier study used a narrower layer.
* Fit 43 physical outcomes, their differences and four policy
  questions using the same 640 openings in every cell. The five
  simple estimators learn six physical contrasts together, adding
  food excluding slaughter and unmet demand to those four.
  Lower unmet demand is preferable. No policy logit is trained for
  the last two questions. The policy and the margin readout can
  disagree even on the first four.
* Score the highest-ranked order, averaging the realized outcomes
  of exact top ties. Also measure the exact expectation under each
  learned categorical distribution. For a maximizing question
  regret is the best actual answer on the menu less the answer
  obtained. Reverse this difference for a minimum. Use the current
  menu mean to center both predictions and outcomes when measuring
  error on differences. Do not turn the population and food
  quantities into one score.
* For the two full-program transfer comparisons, restore the
  earlier 384 original menus and the alternatives from 116
  proposal sources with the same public continuation. Exclude
  a continuation added only for computing differences from the
  set that can win. In the individual-party comparisons, average
  parties within the same opening first. Native can change the
  whole order and is a reference for that reason. It is not a
  feasible optimum over a single subject.

### Corrections before comparing held choices

The independent review caught two problems. The initial rough
estimate counted intended returns too soon. We regenerated the
public features and repeated the original projected fits using
the corrected chronology. We checked the other columns against
their earlier values. The expanded practice fits use the corrected
estimate throughout. No result from the earlier version is pooled
with this comparison.

The two collectors can serialize a party's instruction before or
after the camp's instruction. For matching only, sort simultaneous
instructions by subject and kind. Preserve construction priorities,
prices and routes in their original order. Check equality of
duplicate labels, native work, economic accounts, public forecasts,
food sources and actual inputs before reusing the earlier index.
Allow only small floating point differences in frozen neural
embeddings. Serialize and execute the original request unchanged.
The control may duplicate a group option. Its index cannot
create an extra training example. See the
[deduplication and timing tests](../tests/test_movement_returns.py).

### Can the readout tell two orders apart?

Before scoring held choices, add an input check for the shared
failure hypothesis. For each neural fit, group alternatives with
**identical** inputs to the first trainable layer, including its
normalization and clipping. Compare the best observed outcome
with the largest average outcome of any such group, using the
smallest for unmet demand. A head treating identical rows equally
cannot improve on this second quantity in expectation. Also
count where the entire menu looks identical despite different
outcomes. Record the partitions independently of any label.

This gives the minimum regret attributable to exact collisions
under uniform ties. It is optimistic. Two rows separated by one
floating point bit count as distinguishable. A small bound cannot
establish that learning is easy. No neural architecture, example,
checkpoint, input or loss is selected based on this diagnostic.

## Reproduction

Prepare the [public forecast study](THREE_GRAPH_PREVIEW.md), including
the live, anchored, reviewed and fresh mixed orders. For the
additional transfer check, prepare the [joint starts and scored
submissions](THREE_GRAPH_FORECAST_PLAY.md#reproduction-and-version-checks)
and the visible files and fingerprint map from the
[rival comparison](THREE_GRAPH_RIVALS.md) through
`rival_collect prepare`. The rest of that rival matrix is not
needed here. Use the matching host executable with the opening
saves. Use the newer diagnostic [CapitalProbe](https://github.com/GeeseGaggle-211/Anthropocene-RL/tree/d2ace5588e020283c5135b06977a0f0552021928/tools/CapitalProbe)
for the native preview collector. Run on one CPU thread per
process as in the earlier studies. Reuse the working directory
for the input files. New scores and reports require unused output
names.

```bash
tg=anthropocene_rl.three_graph
dir="$lab/mobile"
mkdir -p "$dir"
python -m "$tg.movement_collect" "$dir" --probe "$probe" --seeds 73 79
python -m "$tg.movement_data" "$dir" old-fit
python -m "$tg.movement_data" "$dir" fit
for practice in same extra
do
    for s in 73 79
    do
        python -m "$tg.movement_probe" "$dir" "$practice" --seed "$s"
    done
done
python -m "$tg.movement_collect" "$dir" --probe "$probe" --seeds 83
for mode in old-held wide held
do
    python -m "$tg.movement_data" "$dir" "$mode"
done
python -m "$tg.movement_transfer" "$dir" --out "$out"
for practice in same extra
do
    python -m "$tg.movement_probe" "$dir" "$practice" --evaluate --opening
done
python -m "$tg.movement_choices" "$dir" --out "$out"
python -m "$tg.movement_report" --out "$out"
```

Omit the `movement_transfer` step and `--opening` if reproducing
only the original and intervention menus. The
[collector](../src/anthropocene_rl/three_graph/movement_collect.py)
binds each ordinary order to a specific subject. The
[materializer](../src/anthropocene_rl/three_graph/movement_data.py)
verifies the old responses. The [probe](../src/anthropocene_rl/three_graph/movement_probe.py)
uses the same fitting records and both seeds for each treatment.
The [archiver](../src/anthropocene_rl/three_graph/movement_choices.py)
records every maximizing set as packed bits, the physical outcomes,
predictions' equivalence classes, per-decision prediction errors
and outcomes under the categorical distributions. The
[report](../src/anthropocene_rl/three_graph/movement_report.py)
recomputes the realized top choices, bounds and aggregates without
a model or simulator. To independently regenerate numerical errors
and probability expectations from raw scores, retain the local fit
directory or repeat the fitting commands.

## How much signal was available?

The additional 120 fitting openings are part of the original
640. Across them the collector submitted 9,823 orders including
controls. Pooling two equivalent controls left 9,821. Another
185 were already present in the earlier menus, including 18
matches after ordering simultaneous instructions by subject.
The union contains **27,170 programs**, up from 17,534. The
expanded fitting set adds 9,636 choices without adding a world.
Every adapter sees 1,830 inputs and has 272,210 trainable
parameters. The 36 adapters vary the two practice sets, three
public views, three frozen encoders and two initializations.

At inspection, 5,636 submissions reduced to 5,632 after combining
equivalent controls. Of those, 137 matched earlier orders including
16 reordered ones. The union has **15,919 programs** including
5,495 new ones. We score the 10,424 original programs separately.
The 13,175 options in the broad transfer test are a third menu.

The table counts single-subject decisions with more than
$10^{-7}$ spread in the specified physical outcome. A row counts
each decision once. The subsets of an order overlap. A settlement
decision includes its moves and dispatches, and a party decision
can include several fishing sites. The last column uses one more
decision under the common native handback.

| Inspection decision | Cases | First population differs | First food differs | First unmet demand differs | Second population differs |
|---|---:|---:|---:|---:|---:|
| Settlement | 90 | 43 | 90 | 88 | 56 |
| Move destination | 90 | 6 | 19 | 9 | 18 |
| Dispatch size | 90 | 43 | 90 | 88 | 56 |
| Existing party | 92 | 26 | 90 | 59 | 52 |
| Fishing site | 79 | 7 | 56 | 27 | 22 |
| Hunt | 90 | 25 | 85 | 58 | 49 |
| Travel without hunting | 92 | 8 | 22 | 22 | 39 |

Among owners without an economic plan, changing the fishing site
affected food in 37 of 56 cases, immediate population in two and
second population in 11. On this same set of owners, choosing
where to move the camp affected food in 14 of 69 cases and
immediate population in three. None of the corresponding 88
fitting comparisons varied immediate population. A model could
learn a preference on those three inspection cases by transfer,
but it gets no such contrast in the matching fitting subset.
Differences among the full choices of action can still be large.
The [paired supervision study](THREE_GRAPH_CONDITIONAL_RETURNS.md)
directly tests whether exposing those smaller comparisons helps.
