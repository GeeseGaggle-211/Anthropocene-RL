# Is the magnitude of an action forecast useful?

## Diagnostic plan

On the [supply audit](THREE_GRAPH_RETURN_AUDIT.md), estimating a
quarter-unit loss from competition gave the joint heads identical
decisions to a binary warning. Simply prioritizing the target could
beat both. Revisit the [unequal work orders](THREE_GRAPH_ORDER_BOOK.md)
where two jobs have value. This is an extension on inspected worlds.
It cannot select an architecture or change the rules of the economy.

Use each unmodified full-book backbone at each paired initialization.
Freeze the graph, flat and combined networks. Save their state,
proposed action and the two public recipe summaries *before* their
final heads. Require both sets of original forecasts on the held pairs
to reproduce the archived contrasts. All data retain the original
price controls, workforce, projects, extraction and other work.
The paired alternatives differ only in the ordering of two jobs.
They must actually be proposed for this particular comparison to
be available. It does not address proposal generation.

### Information treatments

The same small shared readout evaluates each order. The five views
have identical widths. Unavailable inputs are zero. Feature scaling
uses the fitting streams only. Do not include the map, intervention,
pair index, scale convention, chosen priority, future stock, realized
benefit, hidden work limits, native agency or optimizer seed as input.

1. Use the frozen features alone.
2. Expose the public ledger for both named jobs. Include quantity
   and base labor, their ratios, public input obligations, labor,
   promised upstream supply and earlier uses.
3. Also provide the **direction** of each projected change in
   coverage when switching the pair.
4. Keep direction and add absolute change rounded to quarters.
5. Keep direction and give continuous estimated magnitude.

Compute separate estimates of literal non-substitutable material
and eligible labor coverage from each actual request. Assume upstream
requests succeed and earlier jobs use all requested inputs. For
eligible professions, approximate labor by summing their residual
capacity. Agreements between worker types can lead to double
counting of prior requests. Ignore substitution groups and tool
conversion in this proxy. Keep an optimistic default for a missing
requirement, preserve numerical missingness in the ledger, and
use the lesser of estimated material and labor coverage as a third
forecast. These are imperfect estimates. No proxy masks a request,
assigns workers or controls the game.

### Outcomes and falsification

Use the original training worlds at 73 and 79. For each architecture,
view and paired initialization use eight passes, paired rows in
shared order and AdamW at .003. Predict both actual fill fractions,
the first food receipt and exchange count. Supervise levels and
centered advantages. Retain the ordinary and dedicated readouts,
the original controls, uniform, fixed direction, requested unit and
labor ratios, literal projected coverage and simple regressions
using the numerical features. Report all treatments. The two
neural initializations include different frozen encoder weights.

Use 83 solely for inspection. Integrate missed weighted fill over
the full interval of relative values. Also report the physical
effect error, choices under equal values, reversals as the quantity
changes and comparisons involving fishing and herding equipment.
Retain the original context checks for irrelevant and economically
consequential work. Compare rough against direction only and continuous
against rough, on the same alternatives, including per-replica
and per-opening changes. Count strictly differing inputs and selected
orders. Count direct changes to the predicted advantage when replacing
only the magnitude at inference, keeping trained weights fixed.
A network may use a signal without improving its decisions. All
returns here are short-horizon measurements of specified goods,
with no PPO update, objective selection or gameplay change.

## What happened

The original six full-book checkpoints reproduced both saved
contrasts exactly. There were 2,784 fitting pairs from 232 openings
and 2,052 inspection pairs from 171. All 30 new fits completed.
Report mean lost fill times 1,000, using the [same integral over
relative values](THREE_GRAPH_ORDER_BOOK.md) for each comparison.
Lower is better. The last two columns remove the magnitude at inference
on the corresponding weights.

| Readout | Frozen | Ledger | Direction | Rough | Continuous | Mute rough | Mute continuous |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph, levels | 14.616 | 9.972 | 11.289 | 10.563 | 11.056 | 10.516 | 11.020 |
| Flat, levels | 12.025 | 9.979 | 9.936 | 9.336 | 9.381 | 8.990 | 9.060 |
| Combined, levels | 11.064 | 10.325 | 10.332 | 10.397 | 10.512 | 10.524 | 10.702 |
| Graph, cost | 8.803 | 8.946 | 8.833 | 9.068 | 9.091 | 9.126 | 9.096 |
| Flat, cost | 9.449 | 6.942 | 6.964 | 7.607 | 7.652 | 7.405 | 7.468 |
| Combined, cost | 8.154 | 7.274 | 7.418 | 7.963 | 8.100 | 8.001 | 8.194 |

The dedicated head's direction-to-rough changes by start were
−1.936 and +2.407 graph, +.493 and +.792 flat, +.443 and +.648
combined. The graph estimate changed sign between starts. In all
six cost readouts, removing the rough magnitude changed the predicted
advantage on all 271 pairs with at least one nonzero magnitude. Only
9–22 equal-value decisions per readout changed, including transitions
to or from ties. Input sensitivity and useful extra precision differ.

Restrict the fixed-weight analysis to the 271 nonzero rounded signals.
Restoring magnitude after muting changes cost by −1.535 / +.652 graph,
−.429 / +3.484 flat and −1.274 / +.698 combined on the two starts.
Every pair of starts disagrees on the sign. The other 1,781 pairs
are unchanged at fixed weights. On those same 1,781, fitting from
scratch with direction versus with quarters changes cost by
−1.803 / +2.727, +.583 / +.386 and +.519 / +.500 respectively.
Refitting can move decisions even when there is no extra test-time
signal. The saved `rough_to_mute_rough` comparison runs in the
opposite direction to restoring the magnitude.

The best tested-in-hindsight **fixed rule by this measure** was the
quantity ratio at 4.573. Labor ratio scored 13.980, always first
19.534 and uniform 53.459. The literal joint forecast scored 46.289,
its direction 48.205 and quarter increments 45.877. With the rough
columns, nearest scored 32.854, ridge 10.362 and trees 11.420.
The prior individual tree baseline scored 7.845. The original
full-book dedicated graph, flat and combined scores were 5.462,
11.866 and 10.630. Those were trained with their own heads and
cannot be treated as identical training with a different input.
The new treatment did not give a general advantage over the
original models or simple controls.

Independent replay found small floating point differences on 54 pairs
where at least one literal change should be tied at the declared
$10^{-7}$ tolerance. The original comparator scores of 47.695 and
49.591 used raw values. Apply the input tolerance before scoring all
three literal rules. Keep the raw estimates for inspection. The fits,
neural choices and quarter rule are unchanged.

### Which expenditures were missed?

Flag an effect if either completion fraction changes by more than
.05. The literal capacity signal detects only 106 of 564 effects.
Of 1,488 quiet comparisons, it flags 108. At least one component
changes directionally in 314 pairs. Of the 271 with rounded magnitude,
213 include an intermediate level. The following overlapping slices
are defined by the original recipe links. A shared profession is
an eligibility overlap. It does not establish which constraint bound.

| Jobs | Pairs | Actual changes | Detected | False alarms |
|---|---:|---:|---:|---:|
| Overlapping professions | 1,608 | 551 | 106 | 101 |
| Other professions | 444 | 13 | 0 | 7 |
| Shared material | 534 | 156 | 86 | 51 |
| Disjoint material | 1,518 | 408 | 20 | 57 |
| Fishing or herding tools | 552 | 137 | 3 | 18 |

Among equipment comparisons, the neural cost scores for direction
versus quarters were 9.2 to 9.9 graph, 7.7 to 7.5 flat and 9.0 to 9.1
combined. On capital they were 7.5 to 6.6, 6.8 to 7.0 and 6.0 to 6.4.
At equal values and a .01 minimum effect, 43 of 1,026 size comparisons
reversed the preferred order. The respective cost heads recognized
both sides on 36.0%, 58.1% and 50.0% with direction and on 45.3%,
52.3% and 39.5% with quarters. The quantity rule got 88.4%.
Near-tie sensitivity and opportunity costs over other values
explain why the graph reversal count can improve while its loss rises.

All actual changes in the first food label were zero. Predicting zero
for the other program's completion change gave .0690 absolute error
and for exchanges .0102. The three rough cost heads had respective
errors .1082/.0378, .1031/.0372 and .1036/.0349. A useful priority
decision can coexist with a poorly calibrated numerical forecast.
The data motivate checking actual labor, goods delivered and foregone
outputs separately. They do not establish a need for a new encoder.

### Reproduction

Use the same native inputs and six frozen encoders as the order book.
The work folder below is a sibling of `live`. Each command writes new
files and fails on a duplicate output.

```bash
module=anthropocene_rl.three_graph
work=artifacts/three_graph/opportunity/order-forecast
mkdir -p "$work"
for part in fit held; do
    python -m "$module.order_forecast_data" "$work" --split "$part"
done
for seed in 73 79; do
    python -m "$module.order_forecast_probe" "$work" --seed "$seed"
done
python -m "$module.order_forecast_report" "$work"
python -m pytest -q tests/test_order_forecast.py
```

The [tables](../evidence/three-graph-elder/opportunity/order-forecast.json)
include each curve, contrast, start and context. Replay the
[paired predictions](../evidence/three-graph-elder/opportunity/order-forecast.npz)
against [the original pairs](../evidence/three-graph-elder/opportunity/order-book.npz)
with `order_forecast_report.report`. For the coverage slices compare
`abs(literal).max(-1) > .05` against the same test on the signed
difference in the first two truth fields. Use `crew`, `shared` and
the two tool masks in `order_book_report.levels`.
