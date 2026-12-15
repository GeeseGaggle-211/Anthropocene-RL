# Can the same forecaster improve an actual herd order?

## Specify a transfer check before fitting the household estimators

The [food and herd experiment](THREE_GRAPH_RELIEF.md) supplies a
small catalog of workforce transfers. A model can benefit from
a forecast on that catalog yet be useless when given its own prior
decisions. The [supplier experiment](THREE_GRAPH_GOODS.md) already
shows how a competent price predictor can coexist with a poor
proposal. Test the missing step at the herd head.

### Keep the order

Use all 48 inspection starts at three stock levels, the same paired
seller asks, 73 and 79 actor initializations, and the original posted
price units. Freeze the existing pooled direct actors from graph,
flat and combined, the five simple predictors, previous and equal
staffing, and the three linked-gate variants. Use their already
submitted requests, without inspecting the effects to select cases.

When economic management is active, vary only the explicit herd target.
Keep the original target including targets above the opening herd,
an unset target and nonnegative multiples of an eighth of the herd
rounded down, from zero to the opening count. This grid adds intermediate
quantities absent **as fractions** from the training catalog. Rounding
and the original order can still coincide with an edit. Deduplicate
identical requests within each choice set. A mobile decision has just
the original request and contributes zero gain from changing this
head. Include it in the population comparison. Report activity and
choice over the edited cases separately.

Keep the original sampling, workforce, breeding, fishing, claims,
commerce, construction, movement, expeditions and other plans intact.
Every branch must pass the native validation and replay checks.
No change in Elder authority, no automatic repair and no backpropagation
through the simulation. Original counts outside the fitting range are
a transfer case and the requests keep the full count. The rough proxy
uses a nonnegative estimate of stock above the target. A target higher
than the opening herd therefore receives the same rough hint as a
target equal to that herd, while the explicit ledger retains the
requested count. A reference with the target unset uses
the exact same program in every other respect.

Centering on the submitted workforce instead of the continuing
workforce also changes an input to the neural readout. Independent
review identified this while collection was still running. Score a
second copy of every neural readout with the original public
continuation as the reference, marked `common_`. Match the full public
view and the frozen encoder state, and change only the baseline used
for the differences. Keep the same priced proposals in both menus.
Simple controls receive no reference vector. Report above-herd,
unset and in-range original targets separately.

### Predict before scoring

Use all previous public treatments and all simple, dedicated and shared
forecasts, with the same weights, preprocessing and cross-fitted rough
returns. Regressions and tree predictors can be reconstructed from
the identical fit data. No optimization on these cases. Scores
compare proposed targets only within a given order. The same target
must be chosen under both hidden asks. Average exact ties among distinct
programs. Retain both outcomes independently. The direct decoder
remains the baseline. This experiment supplies a choice at one
conditional head, outside the direct policy's likelihood.

Compare all predictors on all proposers, including each neural
model's own submissions and matched initialization. Report actual
unmet demand, animals, imports, payment and later effects. Show loss
to the best tested target and improvement over the original order
under all three animal retention charges. Distinguish the value of
access to more quantities from the ability to choose among them.
Compare the original, automatic, coarser and expanded alternatives
and the native reference. Show both reserve extremes and mixed herds
separately. Treat losses as physical sensitivity checks. The opening
states were used for other diagnostic comparisons, and the original
draws and proposals share their training histories. This cannot
establish a welfare function, long-term viability or a model ranking.

The tables use the exact tie average for each decision. Better and
worse count the sign of that average change compared with the submitted
order, with a 1e-7 tolerance. A meeting of the tie average with the
baseline may conceal opposite changes among individual tied actions.
The unconditional native comparison gives each opening equal weight.
The active-only comparison weights its native reference by the number
of proposals choosing economic management there. Per-proposer averages
match the model start of each predictor to that of the proposer.
The `total_missing` measure includes both turns. The one-turn and
two-turn animal counts use end-of-turn stock.

## Inspection results

Replayed 144 matched openings from 48 original starts, with 3,744
submitted orders and 23,881 distinct requests after deduplication within
each opening. Both hidden asks were resolved independently. Of the
3,744 submissions, 796 took a mobile action. The remaining 2,948 included
2,213 unset targets, 305 above the herd and 430 at or below it. The
corresponding counts admitting a strictly better edit under **some**
retention charge were 577, 78 and 400. In the last group the average
initial unmet share was already .00293. A .25 charge raised the
best tested retained share from .508 to .972, with .00292 unmet.
Better decisions can mean keeping more animals.

### Change one quantity in a whole order

The table averages over all 1,248 low-reserve submissions, including 258
with no editable target. The score is minus unmet need as a fraction of
opening need plus .25 times remaining herd as a fraction of the initial
herd. The native planner can change the whole order. The two hindsight
bounds each choose a single target across both asks with the rest of
the submitted order fixed. Volumes are physical units per draw. Missing
over two turns includes the first. The imports and payments are from
the following exchange.

| Selection | First missing share | Retained share | Score gain | Imports | Wood | Two-turn missing |
|---|---:|---:|---:|---:|---:|---:|
| Submitted | .2615 | .9429 | 0 | 13.30 | 16.28 | 65.92 |
| Unset where active | .2903 | 1.0000 | −.0145 | 15.05 | 18.50 | 72.93 |
| Uniform distinct | .1083 | .6379 | .0769 | 5.25 | 6.10 | 27.06 |
| Graph forecast cost | .1625 | .8592 | .0781 | 9.20 | 10.82 | 37.81 |
| Flat forecast cost | .1794 | .8954 | .0703 | 10.39 | 12.18 | 44.94 |
| Combined forecast cost | .1994 | .9104 | .0540 | 11.33 | 13.66 | 49.01 |
| Forecast trees | .0753 | .8522 | .1635 | 7.42 | 7.89 | 17.86 |
| Direct rough calculation | .0653 | .8916 | .1834 | 7.16 | 7.76 | 16.20 |
| Best coarse | .0615 | .8473 | .1762 | 7.05 | 7.83 | 15.14 |
| Best tested | .0605 | .9120 | .1933 | 8.64 | 9.74 | 14.94 |
| Native, all heads | .0023 | .7630 | .2143 | 14.05 | 19.57 | 2.51 |

The rough calculation subtracts projected extra carcass food from
the public shortage estimate and charges projected herd depletion.
It uses the same cross-fitted signal as the neural forecast treatments.
It delivers .0217 more score with the extra quantities available. The
corresponding changes for graph, flat and combined cost heads were .0024,
.0132 and .0095. The score gain from access to intermediate quantities
depends on the selector. The original learned policy heads given the
same forecast gained .0596, .0511 and .0296 over the unedited order.
The dedicated readouts improved on each, but uniform choice already
makes a substantial gain at this charge by giving up many more animals.

| Score gain, low reserves | Charge .05 | Charge .25 | Charge 1 | Starts 73 / 79 at .25 | Opening gains / losses at .25 |
|---|---:|---:|---:|---|---|
| Graph forecast cost | .1682 | .0781 | .0305 | .0661 / .0901 | 35 / 6 |
| Flat forecast cost | .1607 | .0703 | .0288 | .1084 / .0321 | 40 / 4 |
| Combined forecast cost | .1003 | .0540 | .0317 | .1075 / .0005 | 39 / 4 |
| Forecast trees | .1863 | .1635 | .0284 | .1647 / .1623 | 46 / 1 |
| Rough calculation | .1939 | .1834 | .1490 | .1839 / .1829 | 47 / 1 |

Opening comparisons average the 26 draws within the same start first.
Paired starts here vary both the original proposals and the predictor.
At .25 the plain cost gains were .0045, −.0145 and −.0147. Adding the
ledger alone gave −.0092, .0035 and .0046. Adding the official outlook
raised these to .0504, .0192 and .0162. The final rough estimate improved
all three means. Centering on continuing work instead of the submitted
work still gave gains of .0618, .0331 and .0366. Neither the absolute
gap to simple arithmetic nor sensitivity to the reference disappeared.

### Where a head can intervene

Each row uses its own 96 low-reserve draws. The predictor is the
original pooled relief model of the corresponding architecture and
initialization in both rows, including the linked proposals. Here
the entries are first missing shares under the .25 comparison. A row
includes the orders in which the policy chose to move instead. The
linked actors come from the earlier gate intervention, which changes
the upstream policy. Comparing them with pooled actors does not isolate
the causal effect of forcing a gate.

| Proposer | Editable | Submitted | Own outlook cost | Own forecast cost | Rough | Best tested |
|---|---:|---:|---:|---:|---:|---:|
| Pooled graph | 39 | .1962 | .1570 | .1685 | .1184 | .1184 |
| Pooled flat | 29 | .2954 | .3005 | .2650 | .2237 | .2232 |
| Pooled combined | 43 | .2514 | .2640 | .2325 | .1637 | .1632 |
| Linked graph | 93 | .1830 | .1215 | .1114 | .0099 | .0036 |
| Linked flat | 92 | .2123 | .2242 | .1592 | .0232 | .0146 |
| Linked combined | 92 | .1903 | .2146 | .1522 | .0138 | .0076 |

The graph's additional hint worsened the missing share on its own
pooled orders. The improvement across all donors is not universal.
Minimizing the missing share **alone** at the editable pooled orders
gives .00298, .00328 and .00306 for graph, flat and combined. Including
inactive orders raises those minima to .11842, .22317 and .16317.
Almost the entire remaining gap in the pooled bounds comes from those
inactive orders. On the linked proposals the all-draw food minima are
.00304, .01413 and .00676. The .25 objective in the table also values
animals. The difference in minima cannot tell us what those villages
would have done if they had stayed. In the 312 mixed-herd low-reserve draws, submitted
and best tested missed .2540 and .0503. At ample reserves across all
1,248 orders both missed .0030 and herd retention rose from .9438
to 1.0000. Across all three stocks the original missed .0892, the
three neural forecast costs .0562, .0618 and .0685, the rough
calculation .0238, the best tested .0222 and the native planner
.0023. The native reference retained .7630. These are conditional
two-turn probes on a selected population. There is no evidence here
about lifetime welfare or independent generalization.

### Reproduction

After the relief, risk and gate archives exist, use `target_collect`
for the paired native orders, then `target_data` and `target_report`
on the targets folder. The [compact table](../evidence/three-graph-elder/opportunity/target-transfer.json)
retains all selectors for pooled and low-reserve cases. To re-create
all subgroups without checkpoints use the
[physical results and choice sets](../evidence/three-graph-elder/opportunity/target-transfer.npz).

```python
from anthropocene_rl.three_graph import target_report as t

data = t.r.r.arrays(t.r.r.OUTPUT / "target-transfer.npz")
details = t.report(data)
print(details["groups"]["mixed_low"]["selected"]["graph_preview_cost"])
```
