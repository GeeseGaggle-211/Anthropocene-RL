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

## What helped the Elder choose?

**More information about the destination and more practice with
individual orders helped all six neural fits choose food-producing
orders for existing parties.** The two changes worked differently.
When we held the public forecasts fixed, extra examples improved
both catch and total food on fishing orders. Adding only the
estimated returns to the original location features reduced catch
in all six fits. Their objective was all food received. A party
can forage while fishing.

Use the [decision report](../evidence/three-graph-elder/opportunity/movement-returns.json)
and its [input classes and outcomes](../evidence/three-graph-elder/opportunity/movement-returns.npz).
The next four tables give **first food missed per 100 units of
opening need** unless noted. Lower is better. Each opening has
equal weight. Where several parties contributed, they share the
opening's weight. The same question is asked of every program
within a row. The last two rows of the first table include the
144 trading towns and all 240 map openings. A town can produce
many times its own requirement, including by slaughtering animals.

### Separate information from practice

Here the policy chooses its highest logit. Each column averages
the three architectures and two initializations. Prior includes
the original public plan projection. Local adds subject and
location features. Projected adds estimated food and gaps.
The first three columns use the original fitting examples. The
last three include individual orders.

| Question | Prior | Local | Projected | Extra, prior | Extra, local | Extra, projected |
|---|---:|---:|---:|---:|---:|---:|
| Settlement | 1.529 | 1.217 | 0.598 | 1.770 | 1.207 | 0.835 |
| Move destination | 1.704 | 1.145 | 0.372 | 1.825 | 1.097 | 0.615 |
| Dispatch size | 0.136 | 0.163 | 0.000 | 0.333 | 0.267 | 1.239 |
| Existing party | 14.807 | 13.682 | 13.378 | 14.674 | 11.911 | 10.837 |
| Fish order | 4.543 | 4.165 | 3.998 | 4.326 | 2.682 | 1.977 |
| Hunt order | 24.577 | 17.160 | 17.278 | 23.275 | 15.574 | 13.944 |
| Travel without hunting | 3.076 | 1.225 | 0.350 | 3.018 | 1.860 | 0.687 |
| Original orders | 138.651 | 134.422 | 137.624 | 129.866 | 119.598 | 130.918 |
| 116 sources | 120.826 | 120.891 | 125.203 | 117.857 | 121.236 | 116.899 |

* With expanded practice, adding projections to local inputs
  improved all six fits for existing parties, Fish, Hunt and
  travel. With projections fixed, adding practice improved all
  six fits for existing parties, Fish and Hunt. It helped just
  one of six on travel and one of six on where to move home.
  Some dispatch choices got worse.
* On the unfamiliar Archipelagos map shape, the full change
  reduced loss on existing parties from 13.08 to 8.19 and on
  Fish from 4.58 to .68. All six paired fits improved on both.
  These are **17 openings** on a single path. Among the 37
  openings with fishing choices but no workforce plan across
  all three shapes, loss fell from 3.96 to 1.35.
* With the full view and practice, the interaction regression
  did better on all actions for the same party than any one
  neural average. On Hunt all three neural averages beat trees.
  On Fish all three lost to trees. The simple calculation made
  no error on dispatch here. None of these comparisons holds
  fixed the amount of food the best program could produce
  across different questions.

| Question | Graph | Flat | Combined | Uniform | Calculation | Mean | Nearest | Ridge | Interaction | Trees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Settlement | 0.908 | 0.928 | 0.670 | 21.228 | 0.641 | 1.102 | 1.090 | 0.872 | 1.252 | 0.639 |
| Move destination | 0.374 | 0.949 | 0.524 | 1.819 | 0.609 | 1.819 | 1.103 | 0.710 | 0.492 | 0.545 |
| Dispatch size | 2.843 | 0.875 | 0.000 | 48.082 | 0.000 | 5.017 | 3.169 | 0.000 | 0.000 | 0.000 |
| Existing party | 11.215 | 10.745 | 10.551 | 35.209 | 11.907 | 34.562 | 13.206 | 10.198 | 10.033 | 11.522 |
| Fish order | 2.104 | 1.803 | 2.024 | 5.877 | 2.277 | 5.877 | 3.403 | 1.743 | 2.271 | 1.708 |
| Hunt order | 13.678 | 14.312 | 13.843 | 25.143 | 22.360 | 25.143 | 18.655 | 23.384 | 17.179 | 15.331 |
| Travel without hunting | 0.566 | 0.865 | 0.629 | 3.291 | 0.081 | 3.291 | 0.153 | 0.073 | 0.006 | 0.091 |

### Telling the orders apart

The flat encoder gave only 24.6 distinct input vectors per 100
alternative Fish orders on average within a choice, rising to
73.5 with the local information. The minimum corresponding loss
from identical inputs fell from 2.68 to .24. On Hunt the same
bound fell from 23.28 to .31. Projecting the local quantities
did not further separate these inputs. On both tasks the graph
and combined embeddings distinguished all rows numerically under
both views. **The graph still missed 6.25 on Fish with the
original view**, compared with 3.34 flat. Preserving a difference
between sites does not show that its economic importance was
learned. A small numerical difference may itself be noise.

One such effect arose in scoring. For two Pangaea Hunt orders,
identical inputs led to food logits of 3.42715549 and 3.42715573.
An evaluation of the two rows one at a time gave identical
scores. We traced the first discrepancy to the final linear
map from predicted returns to action logits. Small differences
also occurred in some of the simpler controls. Treating these as
preferences produced **120 policy maxima above the equal-input
bound**, counting each decision, fit and question separately.
59 were on Hunt and 30 on Fish. The restricted choices overlap.

For the two offline studies, [pool the scores](../src/anthropocene_rl/three_graph/score_precision.py)
by exact input before finding maxima or calculating probabilities.
Use the normalized and clipped input for each neural fit and the
corresponding public covariates for the simple regressors. Average
in double precision. Reject larger discrepancies. Never pool
different inputs because their scores are close. The public
formula already ties equal inputs. Keep the actual maxima and
categorical expectations alongside the adjusted ones.

* No adjusted maximum exceeded the bound. Across 1,391 choice
  sets, the largest score adjustment was below .000001. The
  largest change in a policy expectation was below .00000003
  in the target's units. A maximum could change substantially.
  The original food gain on Fish was 2.581 and became 2.566.
  The [tests](../tests/test_forecast_evidence.py) check the
  bound, changes in expectation and cross-study menus.
* We left deployed orders and the earlier archived studies
  intact. A sensitivity check on the prior 8,994 joint-opening
  proposals found no changed maxima among the 84 controllers.
  It found no change to the linked policies' or trees' greedy
  first-population outcomes in the earlier widest-menu comparison.
  A few other maxima on those menus were sensitive. Exact
  probabilities and actual requests should be preserved in a
  learner's replay. A post hoc tie correction cannot supply the
  likelihood of the order originally submitted.

### Forecast error and acting on a forecast

Here each pair compares the prior inputs and practice with the
expanded projected treatment. The error is mean absolute error
in predicting food relative to the mean of this decision's
options, from the dedicated advantage output. The other three
pairs measure missed food. Margin picks the highest predicted
advantage, policy picks the highest logit and sample integrates
all choices using the categorical probabilities.

| Question | Error before | After | Margin before | After | Policy before | After | Sample before | After |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Settlement | 18.754 | 21.668 | 7.195 | 5.992 | 1.529 | 0.835 | 4.180 | 2.615 |
| Move destination | 5.191 | 11.903 | 1.481 | 1.017 | 1.704 | 0.615 | 1.846 | 1.319 |
| Dispatch size | 23.466 | 18.808 | 15.174 | 10.086 | 0.136 | 1.239 | 13.825 | 8.293 |
| Existing party | 14.672 | 16.052 | 16.778 | 14.736 | 14.807 | 10.837 | 17.507 | 15.257 |
| Fish order | 6.128 | 6.870 | 4.355 | 2.893 | 4.543 | 1.977 | 5.754 | 4.466 |
| Hunt order | 8.250 | 9.756 | 24.379 | 18.736 | 24.577 | 13.944 | 25.054 | 21.603 |
| Travel without hunting | 2.306 | 4.616 | 3.284 | 1.289 | 3.076 | 0.687 | 3.287 | 1.496 |

On Fish, the top choice improved while the numerical error
worsened. Sampling captured only 1.29 of the 2.57 improvement
in the top choice. The minimum probability of different top
choices between the two fits, using the most favorable possible
pairing of ties, was 78.0% for Fish and 81.7% for all party
decisions. Even a good ordering can spread too much probability
over inferior actions.

### Did choosing better fishing orders improve the catch?

This is an **exploratory breakdown** motivated by the small change
in recorded catch. A [Fish instruction](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ActionContract.cs#L104-L112)
can specify both a party destination and a water target. The
[food ledger](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L1785-L1792)
counts fishing and resident fishery output together. Foraging
includes food collected by [disconnected parties](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L422-L427).
Gathering here sums the three separate terrestrial, lake and
marine accounts. These are totals for the owner. They can
include responses elsewhere in the village to a changed claim.

On 1,160 orders from 79 party decisions at 49 openings, all changes
in first food reconcile to these sources. No hunting, slaughter,
crop, animal products or harvest overflow contributed to the
difference. The estimates below are **gains** per 100 units of
need. The first four columns use maximum logits. The last two
integrate the actual range of possible policy choices.

| Intervention | Food | Fishing | Foraging | Gathering | Sample food | Sample fishing |
|---|---:|---:|---:|---:|---:|---:|
| Add locations to original examples | 0.378 | -0.109 | 0.289 | 0.197 | 0.284 | 0.191 |
| Add projections to original locations | 0.167 | -1.751 | 1.742 | 0.177 | 0.200 | -0.297 |
| Add practice with projections fixed | 2.021 | 1.891 | -0.017 | 0.147 | 0.805 | 0.107 |
| Add locations to expanded examples | 1.644 | 0.241 | 0.987 | 0.416 | 0.742 | 0.323 |
| Add projections to expanded locations | 0.705 | -0.378 | 1.015 | 0.067 | 0.362 | -0.461 |
| All three changes | 2.566 | 0.031 | 2.013 | 0.521 | 1.288 | 0.002 |

With projections fixed, added practice increased catch **in all
six fits**. With both inputs and examples changed, the increase
in catch survived only in the two graph fits. Party foraging
accounted for **78.5%** of the average combined food gain. It
changed in ten of the 79 decisions. The four largest contributing
openings supplied 1.93 of the 2.01 units of foraging gain. This
concentration matters when extrapolating to other maps.

The table separates the combined change by architecture and by
the component that can vary. Hold the exact destination instruction
fixed and compare water targets, or hold the water target fixed
and compare destination instructions. Retain only groups with
alternatives. Average groups within parties, then parties within
openings. The first two numbers are food missed, followed by gains.

| Choice | Model | Missed before | Missed after | Food gain | Fishing | Gathering | Foraging |
|---|---|---:|---:|---:|---:|---:|---:|
| Both | Graph | 6.253 | 2.104 | 4.149 | 1.664 | 0.558 | 1.928 |
| Both | Flat | 3.335 | 1.803 | 1.532 | -0.987 | 0.439 | 2.081 |
| Both | Combined | 4.040 | 2.024 | 2.015 | -0.583 | 0.567 | 2.032 |
| Both | Mean | 4.543 | 1.977 | 2.566 | 0.031 | 0.521 | 2.013 |
| Water only | Graph | 2.624 | 1.192 | 1.432 | 1.323 | 0.109 | 0.000 |
| Water only | Flat | 1.269 | 0.987 | 0.282 | 0.186 | 0.096 | 0.000 |
| Water only | Combined | 1.598 | 0.959 | 0.639 | 0.456 | 0.183 | 0.000 |
| Water only | Mean | 1.830 | 1.046 | 0.784 | 0.655 | 0.129 | 0.000 |
| Destination only | Graph | 0.923 | 0.658 | 0.265 | -0.161 | 0.007 | 0.419 |
| Destination only | Flat | 0.700 | 0.641 | 0.060 | -0.435 | 0.021 | 0.474 |
| Destination only | Combined | 0.967 | 0.599 | 0.367 | -0.098 | 0.007 | 0.459 |
| Destination only | Mean | 0.863 | 0.633 | 0.231 | -0.232 | 0.012 | 0.450 |

There are 297 groups comparing water targets and 371 comparing
destination instructions. These are conditional comparisons with
different options. Their effects do not sum to the original one.
All three architecture averages increased catch with the destination
held fixed. Allowing the destination to change reversed the catch
effect for two of them.

#### Omitted destination versus staying on the current tile

An order with no destination and one naming the current tile
can describe the same physical position. The engine can still
[use the presence of a movement request](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Logistics.cs#L56-L70).
We found 254 such pairs with the same water target across 67
parties. All 43 recorded outcomes agreed to within $10^{-7}$ here.
Do not make them interchangeable in the simulator on this basis.

Restricting the comparison to one instruction per physical pair
leaves 906 alternatives, 237 sets that change water and 259 that
change position. In the last group only 13 sets changed food.
When the omitted destination is retained, the food gain is
2.451, including 1.859 foraging and .082 fishing. Keeping the
explicit form instead gives 2.557, 2.013 and .021 respectively.
The main result survives this check. Both forms remained legal
throughout fitting, inspection and play.

The [breakdown](../evidence/three-graph-elder/opportunity/fishing-outcomes.json)
and [source-level data](../evidence/three-graph-elder/opportunity/fishing-outcomes.npz)
can be regenerated after the movement report with
`python -m "$tg.fishing_outcomes" "$lab/mobile" --out "$out"`.
The [analysis](../src/anthropocene_rl/three_graph/fishing_outcomes.py)
checks the request identities, the harvest balance and the
original decision probabilities' expected food. None of these
extra outcomes enters an observation.

### Transfer to complete economic orders

The following table switches to **actual quantities, higher is
better for the stated question**. The Elder chooses separately
for each row. Count first people per 100 initial people, first
food per 100 units of need, new project types with positive first
output per 100 openings and trades with outsiders over two decisions
per 100 openings.
Native can choose outside the test menu. Best is the highest
available outcome for that one question in hindsight. Before
and after are the same two treatments as above. The architecture
and tree columns use the expanded projected inputs. Sample is
the six-fit mean for the latter treatment.

| Menu and goal | Native | Best | Before | After | Graph | Flat | Combined | Trees | Sample |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original · Population | 109.25 | 109.63 | 107.98 | 107.84 | 107.92 | 107.71 | 107.89 | 107.96 | 106.97 |
| Original · Food | 215.00 | 353.49 | 214.84 | 222.57 | 240.05 | 212.95 | 214.72 | 337.75 | 217.22 |
| Original · Capital | 113.02 | 96.88 | 83.07 | 83.46 | 82.55 | 83.72 | 84.11 | 84.38 | 72.95 |
| Original · Trades | 7.03 | 66.15 | 49.18 | 50.26 | 51.04 | 50.65 | 49.09 | 49.48 | 40.56 |
| 116 sources · Population | 109.25 | 108.43 | 103.58 | 104.39 | 104.41 | 104.33 | 104.44 | 105.19 | 103.58 |
| 116 sources · Food | 215.00 | 378.00 | 257.17 | 261.10 | 268.98 | 260.21 | 254.10 | 356.49 | 252.26 |
| 116 sources · Capital | 113.02 | 78.65 | 58.94 | 56.99 | 58.85 | 55.60 | 56.51 | 62.24 | 44.42 |
| 116 sources · Trades | 7.03 | 42.19 | 26.02 | 27.73 | 27.60 | 27.08 | 28.52 | 27.86 | 24.55 |

The larger set has different sources and omits the compulsory
reference for computing differences when it was not proposed.
It need not contain every original order. On this menu every
paired fit improved its trade count and none improved its capital
count. The average population gain over the prior was .81 per 100.
The best available capital outcome was still far below native.
More project types or more trades do not necessarily improve welfare.

Food performance also depends on the economy. On the 240 map
openings, food missed fell from 7.35 to 5.45 on original orders,
against 6.59 for trees. On orders from 116 sources the corresponding
figures were 14.06 to 12.31 against 10.84. In the 144 towns, the
latter loss went from 298.78 to 291.22 against 39.27. The higher
averages in towns deserve separate attention. On the original
orders, slaughter accounted for 7.23 of the 7.73 average food gain
across all openings. Read [consumption and reserves](THREE_GRAPH_PREVIEW.md#same-programs-four-physical-questions)
alongside any objective that can increase production by drawing
down a herd.
