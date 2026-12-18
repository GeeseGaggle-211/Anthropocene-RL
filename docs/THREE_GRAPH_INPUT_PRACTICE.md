# Can the Elder learn what a cut in tool orders costs?

## Protocol before generating new edits

In the [first experiment](THREE_GRAPH_TEXTILE_INPUTS.md), none of the
fitting programs lacked hand-tool orders. Every neural model struggled
to estimate what happened on removal, even when choosing good workers.
Is this a gap in the types of decisions practiced, a gap in the target,
or a consequence of the frequency of unchanged outcomes?

This diagnostic adds training interventions, keeping the original
491 fitting openings on streams 73 and 79 and the 275 inspection
openings on 83. Inspect full removal on those same openings again.
Also collect an **unseen size of edit**, reducing the order to one
quarter of its original amount. The quarter orders never enter
training, statistics or a choice of settings. The original inspection
openings and full cancellations have already been examined.
Interpolation of a scalar amount may differ from learning that
a prerequisite no longer participates. Do not count cases from one
opening as independent worlds. No tuning, selection or new reward.

### Comparisons

* Preserve the original crew menu and all other heads including trade.
  For fitting collect the order without HandTools for every crew, and
  repeat the unchanged proposal for verification. At inspection add
  the quarter orders with the item in its original position. Bind the
  public forecast at every crew. Require full original request,
  price, population, execution and funding parity at the reference.
* Keep the same three frozen state encoders, both initializations,
  role inputs, request, bands and capacity views. Use the same
  number of optimizer steps, batch order and openings. Report the
  change in label volume. Reproduce the **intact** fit. In **exposed**
  give both lists equal weight in each update to the same level,
  centered level and dedicated labor opportunity losses. In **paired**
  add the squared error on the difference in level predictions
  between the two lists for the same role. Scale both targets in
  training units. These two fits see identical labels.
* Separately predict the signed change in the fulfilled fraction
  directly. Compare squared and absolute error objectives. Use
  both public proposals, sharing the opening and providing the
  initial inputs and signed difference. This comparison changes
  representation and target together. Repeat with zero and with
  the public midpoint difference as the initial answer, adding
  a learned correction. Never use the realized intact amount to
  score the edited plan. Direct effects answer a specific physical
  question. They are not general scores for an arbitrary program.
* Keep a zero-change estimate, the native midpoint, the optimistic
  calculation, and mean, nearest, ridge, role interactions and
  trees. Evaluate simple regressors both on the enlarged level
  dataset and directly on the change. Keep observation and target
  scaling on fitting examples. No model sees the technology state
  by inference from a postdecision outcome.

### Measurements

The common target is the change in first cloth output divided by
the unchanged cloth request. Weight each opening equally, splitting
its weight over eligible crews. Measure absolute error and root mean
square error, and decompose absolute error into contributions from
changed and unchanged outcomes. Report the two directions separately
and compare with a tie or constant direction. Keep physical-unit
checks and the separate town, generated map and Archipelagos results.
Report cost of choosing between submitting and cutting an order in
units of cloth only, splitting ties. Keep the original comparison
of ranking workers under each intervention for the level fits.
Separate insufficient opportunity to change output from errors on
active choices. Zero outcomes are informative. A quarter order can
be sufficient to deliver everything the original order would have
delivered. No result on this pretraining target determines whether
the village should give up other resources for cloth.

### Measurement checks before fitting

The quarter order retains its position. Cancellation removes that
entry, changing some later ranks. The task therefore tests an unseen
edit type as well as an unseen relative amount. An absolute amount
can occur elsewhere. The direct training comparisons always present
the intact order first. Measure spurious changes when comparing each
intact program with itself, and the absolute sum of scores when
exchanging the order of a pair. Compare the quarter prediction
against three quarters of the predicted removal effect for the
same crew. This control uses only predictions.

The intact heads use the original scaling. For exposed and paired
use the union of the two fitting lists, with the same scaling and
labels. The extra pair loss reweights an existing difference since
the mean of two squared errors equals the squared mean error plus
one quarter of the squared difference. The direct inputs use the
fitting distribution of the intact vector and its signed change.
Use one common scale from fitting fraction changes for both direct
objectives and anchors. An anchor of the public midpoint always
provides a projection, including in the request view. Cap each
public midpoint by its own request before subtraction.

Limit predicted fractions to the interval from zero to one before
subtracting levels, and direct changes to the interval from minus
one to one. Report how often the latter clips. Use the resulting
change consistently for direction, error and choice. Exclude
realized levels from clipping. Keep the dedicated labor scores
within one list, since they can have different offsets across
lists. Check changes that leave the public production band fixed
separately.

### A check on signed changes before fitting

Keep the original direct answer primary. Test two algebraic checks
on exactly the same predictions for every model. A signed change
$D(a,b)$ should vanish for an unchanged order and negate on
exchanging the two orders. Compare the original estimate with
$D(a,b)-D(a,a)$ and with $(D(a,b)-D(b,a))/2$. Apply the checks
before clipping the resulting difference to the feasible range.
Both use a second forecast call, with no additional observations or
training. A difference of two level predictions already satisfies
both identities. A direct model was given no reverse pairs during
fitting. A second call in that direction could make its answer
worse. These checks can detect dependence on the order in which
the proposals are presented, even when a direct head has very low
average error.

## Can practice close the gap?

Yes for a particular kind of forecast. **Predicting the change
directly with absolute loss and a public projection beat predicting
zero in all six fits**, including when the original tool order was
reduced to a quarter. With just the requested quantities and no
initial estimate, that same method lost to zero. The public midpoint
alone still had smaller average absolute error than the paired neural
means in the primary comparison. The decision also depends on how
ties are handled.

The 1,680 fitting crews now supply 3,360 levels instead of 1,680.
In the new paired labels, removing hand tools decreased cloth output
229 times, increased it 53 times and left it unchanged 1,398 times.
The original predictions on both inspection lists replayed exactly.
The test includes 122 town and 153 generated map openings, with
50 of the latter on Archipelagos.

| Inspection edit | Crews | Less cloth | More cloth | Unchanged | Changed with unchanged public band |
|---|---:|---:|---:|---:|---:|
| Remove | 986 | 180 | 26 | 780 | 127 |
| Keep one quarter | 986 | 26 | 27 | 933 | 27 |

Here and below a change has to exceed .00001 physical units for
the counts. Use the actual unrounded output for errors. Each
opening gets one vote, shared by its crew alternatives.

### Size of the effect and cost of the decision

All columns use percentage points of the cloth request. The first
three columns are removal and the last three are quarter orders.
Choice is the loss against submitting whichever of the two lists
actually made more cloth, splitting prediction ties equally. A
decision can have a very low loss even when the effect estimate is
poorly calibrated. Only the sign affects this binary choice.

The fitted rows here use the public capacity estimates as well
as the bands. The five simple models correct the midpoint
difference. Intact, exposed and paired subtract predicted
fulfillment fractions. Direct starts the difference at zero.
Correct starts at the public difference. Square and absolute
describe the training loss. Each neural row averages the three
representations and both initializations.

| Estimate | Remove MAE | RMSE | Choice | Quarter MAE | RMSE | Choice |
|---|---:|---:|---:|---:|---:|---:|
| No change | 3.898 | 14.036 | 1.949 | 1.699 | 9.742 | 0.849 |
| Midpoint | 2.884 | 10.736 | 0.783 | 1.063 | 6.678 | 0.233 |
| Optimistic | 3.999 | 14.163 | 0.956 | 1.624 | 8.853 | 0.623 |
| mean | 3.565 | 10.746 | 0.085 | 1.938 | 6.775 | 0.162 |
| nearest | 4.340 | 10.886 | 0.486 | 1.964 | 6.718 | 0.176 |
| ridge | 13.660 | 16.641 | 0.672 | 46.854 | 49.644 | 0.666 |
| interaction | 18.921 | 24.119 | 1.056 | 59.887 | 66.677 | 0.780 |
| trees | 3.891 | 10.484 | 0.112 | 2.725 | 6.751 | 0.114 |
| Intact | 5.616 | 11.700 | 0.993 | 1.813 | 7.279 | 0.282 |
| Exposed | 4.513 | 10.395 | 0.505 | 1.733 | 6.667 | 0.198 |
| Paired | 4.624 | 10.308 | 0.480 | 1.750 | 6.678 | 0.260 |
| Direct square | 3.999 | 10.414 | 0.457 | 2.193 | 7.178 | 0.170 |
| Direct absolute | 3.375 | 10.593 | 0.671 | 1.371 | 7.072 | 0.237 |
| Correct square | 3.724 | 10.328 | 0.296 | 2.114 | 6.902 | 0.154 |
| Correct absolute | 3.030 | 10.311 | 0.560 | 1.220 | 6.523 | 0.163 |

The simple mean adjustment was enough to change many decisions.
Ridge and the interaction model extrapolated poorly to the unseen
quantity. The report records clipping for each predictor. Among
the original intact estimates, all 36 neural differences across
views, quantity definitions and seeds were worse than zero on
removal. More examples helped. Increasing the squared weight on
the difference between levels added little in these fits.

| Model | Remove MAE | Choice | Quarter MAE | Choice |
|---|---:|---:|---:|---:|
| graph direct absolute | 3.513 | 1.013 | 1.316 | 0.331 |
| graph correct square | 3.639 | 0.283 | 2.239 | 0.190 |
| graph correct absolute | 3.097 | 0.511 | 1.263 | 0.134 |
| flat direct absolute | 3.360 | 0.538 | 1.416 | 0.243 |
| flat correct square | 3.885 | 0.385 | 2.207 | 0.121 |
| flat correct absolute | 2.988 | 0.750 | 1.205 | 0.194 |
| combined direct absolute | 3.253 | 0.463 | 1.381 | 0.138 |
| combined correct square | 3.649 | 0.219 | 1.897 | 0.150 |
| combined correct absolute | 3.005 | 0.419 | 1.193 | 0.163 |

Without an initial answer, direct absolute error averaged 4.921 and
3.614 with request inputs only, 3.455 and 1.404 with bands and
3.375 and 1.371 with capacity. All six fits beat zero on each edit
for both richer inputs. With capacity and squared corrections,
all six beat the midpoint's split-tie **choice** loss on both edits.
That did not extend to the quarter order's absolute error. The
public midpoint missed 23.76 and 4.10 units of cloth on average.
The absolute correction missed 24.98 and 4.88.

### How much can a tie rule explain?

After seeing how well a constant correction did, we measured the
same predictions with two deterministic tie rules. These are
sensitivity checks on an already inspected sample. Nothing was
refit. A tie uses the same physical tolerance as above.

| Decision rule | Remove loss | Quarter loss |
|---|---:|---:|
| Always keep the full order | 1.076 | .901 |
| Always cut | 2.822 | .798 |
| Midpoint, keep on tie | .085 | .120 |
| Midpoint, split on tie | .783 | .233 |
| Midpoint, cut on tie | 1.481 | .346 |

The public midpoint tied on 895 removals. Of these, 122 reduced
production and five increased it. On the quarter orders it tied
956 times, masking 18 decreases and nine increases. The fitted
mean correction of about −.92 percentage points broke the removal
ties toward keeping tools. It left every non-tied removal decision
unchanged. On quarter orders it also reversed two positive
projections. Always retaining the original order on a public tie
beat every neural squared correction with capacity on removal
and four of six on quarter orders. This control tests **cloth
alone**. It assigns no value to retained tools, supplies saved,
or other goods. It would be a poor justification for adding
automatic labor or cancellation rules to gameplay.

### Where the error comes from

The first two numeric columns for each edit add to MAE up to
rounding. They are weighted contributions from crews where output
changed or held still. Up and down are percentages of correct
directions within the two groups with actual gains and losses,
with half credit for ties.

| Method | Changed | Still | Up | Down | Quarter changed | Still | Up | Down |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No change | 3.898 | 0.000 | 50.000 | 50.000 | 1.699 | 0.000 | 50.000 | 50.000 |
| Midpoint | 2.644 | 0.240 | 85.326 | 66.812 | 0.984 | 0.079 | 75.789 | 66.489 |
| trees | 2.569 | 1.323 | 78.261 | 94.251 | 0.913 | 1.811 | 64.211 | 93.617 |
| Intact | 3.197 | 2.420 | 85.054 | 56.925 | 1.224 | 0.589 | 77.368 | 55.585 |
| Exposed | 2.702 | 1.811 | 83.605 | 78.179 | 1.102 | 0.631 | 71.754 | 86.702 |
| Paired | 2.717 | 1.907 | 82.971 | 80.096 | 1.103 | 0.647 | 65.351 | 83.245 |
| Direct square | 2.829 | 1.170 | 69.203 | 84.669 | 1.145 | 1.047 | 70.877 | 75.532 |
| Direct absolute | 3.001 | 0.374 | 60.688 | 79.936 | 1.188 | 0.183 | 65.439 | 71.454 |
| Correct square | 2.686 | 1.038 | 78.623 | 86.063 | 1.005 | 1.109 | 73.158 | 77.128 |
| Correct absolute | 2.596 | 0.434 | 82.065 | 81.359 | 0.969 | 0.251 | 70.877 | 72.872 |

The absolute correction reduced false changes dramatically relative
to subtracting intact forecasts. Its improvement in the changed
cases was smaller. For removals with a fixed public band, the
absolute contribution fell from 4.112 to 1.688 points. On quarter
orders it went from .963 to .585. The public band can miss a real
dependency and a model can still benefit from seeing it.

| MAE by panel | Remove towns | Maps | Archipelagos | Quarter towns | Maps | Archipelagos |
|---|---:|---:|---:|---:|---:|---:|
| Midpoint | 1.169 | 4.251 | 2.086 | 1.062 | 1.063 | 0.960 |
| trees | 1.380 | 5.894 | 4.530 | 1.248 | 3.902 | 3.978 |
| Intact | 2.396 | 8.184 | 7.383 | 1.764 | 1.852 | 1.682 |
| Correct square | 1.731 | 5.313 | 3.626 | 1.570 | 2.548 | 2.212 |
| Correct absolute | 1.225 | 4.469 | 2.715 | 1.118 | 1.301 | 1.106 |

### Two checks on consistency

Self is the predicted absolute change for the same program twice.
Sum is the mean absolute sum of the two directions. Reverse gives
MAE after antisymmetrizing the predictions. Center gives MAE after
subtracting the predicted self change. Scaled uses three quarters
of the predicted removal effect to predict the quarter edit.

| Model | Self | Sum | Reverse | Center | Quarter sum | Reverse | Center | Scaled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Midpoint | 0.000 | 0.000 | 2.884 | 2.884 | 0.000 | 1.063 | 1.063 | 1.979 |
| trees | 1.861 | 4.666 | 3.540 | 3.856 | 4.023 | 1.223 | 1.125 | 3.061 |
| Direct square | 1.131 | 4.388 | 3.521 | 3.550 | 3.057 | 1.388 | 1.381 | 2.747 |
| Direct absolute | 0.155 | 2.885 | 3.275 | 3.337 | 1.124 | 1.295 | 1.255 | 2.424 |
| Correct square | 1.137 | 2.875 | 3.153 | 3.354 | 2.312 | 1.220 | 1.204 | 2.836 |
| Correct absolute | 0.178 | 1.148 | 2.830 | 2.968 | 0.401 | 1.073 | 1.073 | 2.229 |

Taking both directions of the absolute correction gave 2.830
points on removal, slightly below the midpoint's 2.884. It still
missed more on quarter orders. A direct signed head can depend on
which order it sees first. A consistent difference of two learned
levels satisfies both identities but can be much less accurate.
These are distinct checks to retain in future pretraining.

Finally, choosing the workforce **within** a given order is a
different problem. The dedicated labor head with capacity lost
.797, .432 and .515 points on full, removed and quarter orders
when trained on intact lists. With exposure to cancellation it
lost .788, .428 and .447. Adding the pair loss gave .833, .475
and .467. The midpoint lost 1.339, .620 and 1.237. The choice
of crew can improve without identifying the effect of canceling
a tool order at fixed staffing.

See the [full results](../evidence/three-graph-elder/opportunity/tool-cuts.json)
and [estimates and receipts](../evidence/three-graph-elder/opportunity/tool-cuts.npz)
for all 273 changes and 140 crew rankers. Rows include simple
controls reused across views, so these counts do not represent
independent models.

## Reproduction

After [the original textile comparison](THREE_GRAPH_TEXTILE_INPUTS.md),
use a fresh directory for this extension. The analysis reads the
original textile archive to verify the unchanged inputs and outcomes.

```bash
tg=anthropocene_rl.three_graph
x="$lab/cuts"
for s in 73 79 83
do
    python -m "$tg.tool_cuts" "$x" --probe "$probe" --seed "$s"
done
python -m "$tg.tool_cut_data" "$x" fit
python -m "$tg.tool_cut_data" "$x" held
for s in 73 79 controls
do
    python -m "$tg.tool_cut_probe" "$x" "$s"
done
python -m "$tg.tool_cut_report" "$x"
python -m pytest -q tests/test_tool_cuts.py
```
