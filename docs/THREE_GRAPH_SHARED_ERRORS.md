# Are the same economic decisions difficult for all three models?

**Even switching among the six actors with hindsight leaves about
half the loss.** On the 116-source menu the six linked actors missed
4.93 people per 100 relative to the best proposal. Choosing the
best actor after seeing all six outcomes still missed 2.54.
Adding tree predictions to this hindsight comparison reduced the
loss to 1.48. Differences between architectures and between
initializations were very similar on this question. See the
[native shortfall](#what-part-of-the-native-shortfall-could-a-better-scorer-recover)
for the separate contribution of missing proposals.

Similar averages can come from different mistakes. Check errors
opening by opening before attributing a common shortfall to
pretraining. This is a descriptive follow-up on the existing
inspection results. The aggregate performance of each fit is
already known. There is no training, tuning or model selection.

## What would count as a shared error?

Use the same offered programs, physical outcomes and selection rule
for all six actors. Each decision has its own best offer for each
question. Reverse the sign of unmet demand so that a larger value
is always better. For decision $i$, encoder $a$ and initialization
$s$, let $y$ be the physical outcome and let $\pi$ distribute mass
equally over an actor's highest scoring offers.

$$
L_{ias}=\max_j y_{ij} - \sum_j \pi_{iasj} y_{ij},\qquad
G_i=\operatorname{mean}_{a,s}L_{ias},\qquad
H_i=\min_{a,s}L_{ias}.
$$

* $G$ is the average decision loss across six actors. $H$ is
  the loss that remains even if someone who knows the outcomes
  could pick a different one of those actors **at every decision**.
  Report the ratio of weighted totals $\sum wH/\sum wG$ wherever
  the denominator is positive. Choosing among predictors with
  hindsight is a bound, never a deployable policy.
* A tied maximum can contain a good order and a bad one. Count
  both the decisions where all six lose in expectation over ties
  and the stricter cases in which **none of their maximizing
  sets contains a best order**. Count only spreads or losses
  exceeding $10^{-7}$ for incidence. Keep unthresholded physical
  differences in averages.
* Compare the common loss with what survives adding the extra
  trees choices, then all five simple controls. In both cases
  the hindsight comparison can retain a neural result. Compare
  these bounds with the actual loss of a single tree ensemble.
* Use pairs of the same size to compare changes of architecture
  and initialization. Average the absolute gap between architectures
  at each fixed seed over the three unordered pairs and both seeds.
  Separately average the absolute difference between seeds within
  each architecture. These are physical differences on individual
  decisions. They include optimization variability and interactions
  between inputs and fitting. They do not estimate population
  variances.
* For complete orders also report the native shortfall clipped
  separately at each opening. If the best program is below native,
  even a perfect scorer cannot recover the difference. Split the
  average deficit into this unavailable part, the extra deficit
  shared by all six, and the remaining recoverable amount under
  hindsight. Clip each order's deficit to zero before averaging
  tied orders. Never add the native response to the menu.

## Comparisons fixed before computing these intersections

Use the original and wide menus at 384 openings from the
[forecast study](THREE_GRAPH_PREVIEW.md) for each public view and
the connected and silenced predictors. Compare all four goals.
Repeat with the [movement models](THREE_GRAPH_MOVEMENT_RETURNS.md)
at all six combinations of practice and visibility, including
decisions for one settlement or party. Repeat the six questions
of the [conditional lesson](THREE_GRAPH_CONDITIONAL_RETURNS.md) for
both treatments. Use the audited tie sets of each study. Compare
the same simple predictors with the corresponding public inputs.
Controls for the connected and muted models have the preview inputs.

Give openings equal weight, splitting their vote equally across
eligible parties. Separate maps and towns on whole programs.
Absolute losses use the units in the original reports. No aggregation
across goals, menus or units. Exact categorical expectations of the
six actors are a second calculation, with the controls still choosing
their highest scores. Use the top choices for the matched comparison
between neural and simple predictors. Repeated play produces different
states after the first order and is assessed separately.

## First population on the wide menu

Of the 384 openings, 211 offered more than one first population
outcome. In the linked condition none of the six top sets
contained a best order at 98 of those openings. Of these, 96
were on maps. The **same** 98 hard cases cannot be inferred
from the ledger count of 98. Counts alone do not track the
identity of a decision.

For each method, count decisions where all six incur a loss
(All miss) and where no top set includes any best offer (None).
Report mean and common loss in people per 100 initial people.
Share is the common fraction. Trees is an independent predictor.
The next two columns keep the smallest loss at each opening among
the six, adding trees or all five controls. The final two columns
measure the differences between pairs of architectures and seeds
defined above. Larger differences do not imply better results.

| Treatment | All miss | None | Mean | Common | Share | Trees | Add trees | Add five | Across models | Across seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 76 | 76 | 4.377 | 1.241 | 28.4% | 3.538 | 1.130 | 0.972 | 3.362 | 3.194 |
| Ledger | 98 | 98 | 4.517 | 2.217 | 49.1% | 3.460 | 1.499 | 1.306 | 2.676 | 2.220 |
| Outlook | 86 | 86 | 5.506 | 2.487 | 45.2% | 3.656 | 1.519 | 1.206 | 3.292 | 2.859 |
| Preview | 100 | 100 | 5.101 | 2.718 | 53.3% | 3.416 | 1.523 | 1.291 | 2.547 | 2.414 |
| Linked | 98 | 98 | 4.929 | 2.545 | 51.6% | 3.416 | 1.483 | 1.246 | 2.512 | 2.481 |
| Muted | 101 | 101 | 6.502 | 2.881 | 44.3% | 3.416 | 1.303 | 1.092 | 4.130 | 3.593 |
| Original practice · prior | 99 | 99 | 4.846 | 2.429 | 50.1% | 3.307 | 1.385 | 1.232 | 2.696 | 2.250 |
| Original practice · local | 94 | 94 | 4.648 | 2.176 | 46.8% | 2.944 | 1.359 | 1.168 | 2.448 | 2.717 |
| Original practice · projected | 92 | 92 | 4.570 | 1.780 | 39.0% | 2.605 | 1.146 | 0.978 | 2.751 | 2.708 |
| Extra practice · prior | 92 | 92 | 4.411 | 1.983 | 45.0% | 2.810 | 1.279 | 1.077 | 2.398 | 2.305 |
| Extra practice · local | 92 | 92 | 4.357 | 2.056 | 47.2% | 3.103 | 1.108 | 0.943 | 2.416 | 2.570 |
| Extra practice · projected | 87 | 87 | 4.036 | 1.954 | 48.4% | 3.238 | 1.229 | 1.121 | 2.263 | 2.258 |
| Six questions · pooled | 84 | 84 | 3.759 | 1.737 | 46.2% | 3.039 | 1.164 | 1.009 | 2.230 | 2.080 |
| Six questions · subject | 83 | 83 | 3.726 | 1.664 | 44.6% | 3.039 | 1.054 | 0.956 | 2.162 | 2.356 |

The first block changes public state and the connection to
predicted returns. The second block changes the number of
practice orders and the representation of locations. Its prior
already has the economic forecasts. It includes the corrected
[returning labor schedule](THREE_GRAPH_MOVEMENT_RETURNS.md).
The last two rows add two questions and use the same expanded
practice set and projected inputs. Compare rows within each
experiment to isolate the intended change.

### Do the hard cases move?

We followed up the counts by matching the decisions before
and after each change. Both counts openings where none of the
six top sets contains an optimum in either condition. Recovered
counts those that now have at least one optimum in a top set.
New counts the opposite. The three quantities on the right use
**all** openings. They are the mean positive reduction in common
loss, mean positive increase and mean of the smaller common loss
on the same opening. The first and last sum to the previous
common loss. The second and last sum to the new one.

| Comparison | Both | Recovered | New | Reduced by | Increased by | Remains in both |
|---|---:|---:|---:|---:|---:|---:|
| plain → preview | 64 | 12 | 36 | 0.156 | 1.633 | 1.086 |
| plain → linked | 64 | 12 | 34 | 0.189 | 1.493 | 1.052 |
| preview → linked | 90 | 10 | 8 | 0.572 | 0.399 | 2.146 |
| muted → linked | 86 | 15 | 12 | 0.766 | 0.429 | 2.115 |
| original prior → original projected | 85 | 14 | 7 | 0.828 | 0.180 | 1.600 |
| original projected → extra projected | 80 | 12 | 7 | 0.254 | 0.428 | 1.527 |
| original prior → extra prior | 89 | 10 | 3 | 0.508 | 0.062 | 1.921 |
| extra prior → extra projected | 78 | 14 | 9 | 0.322 | 0.294 | 1.661 |
| original prior → extra projected | 81 | 18 | 6 | 0.664 | 0.190 | 1.764 |
| pooled → subject | 77 | 7 | 6 | 0.262 | 0.189 | 1.475 |

Greater visibility and explicit practice address different
decisions. Adding local conditions and projections to the
original practice set recovered 14 shared misses and introduced
seven others. Adding practice to *that* representation recovered
12 and introduced seven. Some decisions changed back on the
second comparison, so these counts do not add. On this last comparison average
loss fell while common loss rose. The remaining mistakes became
more alike or more costly. Over the complete change the net
reduction of twelve shared misses came from 18 recoveries and
six new misses.

## What part of the native shortfall could a better scorer recover?

The first two columns apply the same overlap calculation to
expected losses under categorical sampling relative to the
best offer. **Only the remaining columns use native as the
reference.** Those columns use the highest scoring orders and
[positive shortfalls](THREE_GRAPH_SHORTFALL.md) per opening.
Unreachable is the shortfall of the best offered order. Shared
extra is the lowest deficit across the six after deducting
unreachable. Varies is the difference between their mean deficit
and the lowest one. These three add to the mean native deficit
within rounding. Trees and Add five are deficits against native.

| Treatment | Sample mean | Sample common | Mean native deficit | Unreachable | Shared extra | Varies | Trees | Add five |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 5.268 | 3.342 | 6.363 | 3.109 | 0.550 | 2.705 | 5.423 | 3.467 |
| Preview | 5.870 | 4.252 | 7.123 | 3.109 | 1.821 | 2.193 | 5.412 | 3.763 |
| Linked | 5.329 | 3.891 | 6.987 | 3.109 | 1.670 | 2.208 | 5.412 | 3.742 |
| Muted | 7.101 | 5.270 | 8.542 | 3.109 | 2.185 | 3.248 | 5.412 | 3.715 |
| Original practice · prior | 5.297 | 3.918 | 6.874 | 3.109 | 1.561 | 2.204 | 5.382 | 3.684 |
| Original practice · projected | 5.050 | 3.307 | 6.585 | 3.109 | 0.924 | 2.552 | 4.705 | 3.478 |
| Extra practice · prior | 5.110 | 3.695 | 6.477 | 3.109 | 1.151 | 2.218 | 4.864 | 3.580 |
| Extra practice · projected | 4.851 | 3.375 | 6.116 | 3.109 | 1.123 | 1.884 | 5.205 | 3.629 |
| Six questions · pooled | 4.408 | 3.099 | 5.828 | 3.109 | 0.876 | 1.844 | 5.095 | 3.518 |
| Six questions · subject | 4.377 | 2.990 | 5.809 | 3.109 | 0.871 | 1.830 | 5.095 | 3.492 |

For the linked fits, 3.11 of the 6.99 average population
deficit is unavailable. Another 1.67 is shared across all six
and 2.21 depends on which one acts. Even with every control
available in hindsight the deficit is 3.74. With the extra
practice and projected inputs it is 3.63. The extra controls
therefore demonstrate real differences in what the same visible
information can teach, within the limit of the programs offered.

## Does the result carry over to other questions?

Linked refers to the first forecast study. Movement uses extra
practice with projections. Subject uses the six-question version
with conditional practice. Original means the original menu at
all 384 openings. All other rows use 116 sources. Varies counts
openings with a physical contrast. None is the stricter count
above. Food is first receipts per 100 units of initial need,
capital counts distinct new project types with positive output in
the first decision per 100 openings. Trades are exchanges with
outside camps over two decisions per 100 openings. Unmet is excess
first shortfall per 100 units of initial need. Later population
follows the common second decision.

| Case | Varies | None | Mean | Common | Share | Trees | Add trees | Add five |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linked · Population on maps | 172 | 96 | 7.878 | 4.066 | 51.6% | 5.411 | 2.368 | 1.989 |
| Linked · Population in towns | 39 | 2 | 0.015 | 0.009 | 60.8% | 0.091 | 0.009 | 0.009 |
| Linked · Original · population | 218 | 62 | 1.796 | 0.709 | 39.5% | 2.408 | 0.512 | 0.324 |
| Linked · Food on maps | 228 | 126 | 14.963 | 6.866 | 45.9% | 10.933 | 4.140 | 3.270 |
| Linked · Food in towns | 144 | 83 | 289.912 | 89.852 | 31.0% | 70.381 | 27.714 | 10.694 |
| Linked · Capital | 209 | 28 | 20.443 | 8.073 | 39.5% | 15.642 | 5.208 | 3.296 |
| Linked · Trades | 101 | 20 | 14.887 | 5.469 | 36.7% | 12.240 | 4.688 | 2.153 |
| Movement · Population on maps | 172 | 85 | 6.447 | 3.121 | 48.4% | 5.119 | 1.960 | 1.787 |
| Movement · Population in towns | 39 | 2 | 0.017 | 0.009 | 55.6% | 0.103 | 0.009 | 0.009 |
| Movement · Original · population | 218 | 60 | 1.797 | 0.742 | 41.3% | 1.672 | 0.501 | 0.315 |
| Movement · Food on maps | 228 | 109 | 12.307 | 5.771 | 46.9% | 10.843 | 3.078 | 2.618 |
| Movement · Food in towns | 144 | 73 | 291.218 | 89.301 | 30.7% | 39.271 | 13.861 | 4.026 |
| Movement · Capital | 209 | 28 | 21.658 | 8.333 | 38.5% | 16.406 | 5.990 | 4.066 |
| Movement · Trades | 101 | 20 | 14.453 | 6.771 | 46.8% | 14.323 | 4.427 | 2.110 |
| Subject · Population on maps | 172 | 82 | 5.953 | 2.658 | 44.6% | 4.798 | 1.682 | 1.526 |
| Subject · Population in towns | 39 | 1 | 0.015 | 0.007 | 45.2% | 0.109 | 0.007 | 0.007 |
| Subject · Original · population | 218 | 49 | 1.619 | 0.590 | 36.5% | 1.811 | 0.445 | 0.324 |
| Subject · Food on maps | 228 | 105 | 12.488 | 5.624 | 45.0% | 9.988 | 3.820 | 2.914 |
| Subject · Food in towns | 144 | 74 | 301.485 | 128.253 | 42.5% | 41.683 | 14.144 | 4.109 |
| Subject · Capital | 209 | 27 | 18.707 | 8.854 | 47.3% | 14.323 | 6.771 | 5.128 |
| Subject · Trades | 101 | 16 | 15.148 | 5.729 | 37.8% | 12.760 | 3.646 | 1.954 |
| Subject · Later population | 260 | 126 | 8.531 | 4.149 | 48.6% | 6.729 | 3.217 | 2.692 |
| Subject · Unmet | 342 | 144 | 5.899 | 1.798 | 30.5% | 4.705 | 1.564 | 1.228 |

The shape of the economy matters. Town first population varies
little in magnitude. Trees lose more on that question in towns
but make much better choices about town food. The food differences
are large enough that even a perfect choice among the six subject
actors still misses 128.25 there, against 41.68 for trees alone.
This is a useful case for checking learned accounts of
[slaughter and herd holdings](THREE_GRAPH_PREVIEW.md#same-programs-four-physical-questions).
The maxima are computed separately for each question. A single
program reached all four original maxima within $10^{-7}$ at
149 of the 384 openings. None did so in the 41 cases where all
four physical outcomes varied.

### Why we distinguish ties from misses

On the 79 Fish decisions, 56 had a difference in first food.
The coarse prior put little information about destinations into
some predictors. A wide tie often included an optimal order
somewhere. Providing location information broke many of those
ties. Total loss fell after the combined change, but the loss
shared by the six actors rose.

| First food on Fish orders | All miss | None | Mean | Common | Share | Trees | Add trees | Add five |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original practice · prior | 24 | 5 | 4.543 | 0.951 | 20.9% | 3.752 | 0.951 | 0.791 |
| Original practice · projected | 29 | 27 | 3.998 | 2.122 | 53.1% | 2.979 | 1.412 | 0.849 |
| Extra practice · prior | 20 | 5 | 4.326 | 0.659 | 15.2% | 3.481 | 0.498 | 0.425 |
| Extra practice · projected | 29 | 25 | 1.977 | 1.313 | 66.4% | 1.708 | 0.482 | 0.182 |

Use the [fishing breakdown](THREE_GRAPH_MOVEMENT_RETURNS.md)
to separate catch from foraging. The outcome here is the owner's
food. Being able to place a high-yield order somewhere in a
large tie does not show that the model can distinguish it.

## Audit and limits

These comparisons use one reused inspection stream. Both seeds
see the same openings. Common errors can reflect missing state,
an inadequate target, few examples, shared model components or
a failure of the current optimization. The pairs do not identify
the cause. In particular, comparing a flat encoder with the graph
encoder here leaves a shared scoring design in place.

Recompute the [report](../evidence/three-graph-elder/opportunity/shared-errors.json)
from the published arrays with the [analysis](../src/anthropocene_rl/three_graph/shared_errors.py).
The [tests](../tests/test_shared_errors.py) check independent
aggregates against the four preceding reports and a synthetic
example with equal average losses and no common error. The first
four fields in the report apply to the visibility and movement
experiments. All six apply to the conditional experiment.

```bash
out=evidence/three-graph-elder/opportunity
work=$(mktemp -d)
cp "$out"/{preview,forecast-fresh,movement-returns,conditional-returns}.npz "$work/"
python -m anthropocene_rl.three_graph.shared_errors --out "$work"
cmp "$work/shared-errors.json" "$out/shared-errors.json"
python -m pytest tests/test_shared_errors.py
```

The commands use a temporary copy of the inputs from the
[archive](../evidence/three-graph-elder/opportunity). The tests
also check the published copy in place.
