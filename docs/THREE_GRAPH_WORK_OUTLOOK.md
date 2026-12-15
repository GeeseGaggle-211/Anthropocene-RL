# What could this crew deliver?

## Protocol before collecting these forecasts and fitting more orders

The [production receipts](THREE_GRAPH_DELIVERY.md) show very weak
transfer to a reversal of the same list. The estimator in
[the game](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L206-L290)
already estimates the materials and labor spent by earlier tasks.
Two questions follow. Can this public estimate tell the Elder which
occupation gains from a transfer? Does explicitly practicing changes
of priority and composition help at the same times?

Keep the 552 fitting and 315 inspection openings, the exact accepted
standalone programs and the same first-turn delivery targets. Include
the no-transfer option. Hold the proposed prices, other decisions and
other settlements in each submitted program fixed. Train with 73 and
79 only. Preserve the previous 83 observations and orders for scoring
only. This is a diagnostic on previously examined inspection states.
The examples within each town or world are related.

### Change the material visible before action selection

Query the existing public production and shortfall bands on the
focal settlement for each proposed program. Do this on detached
state before submitting any program for resolution. Require the
same public view, repeat a query at the end of the batch and check
that its reply is unchanged. Consume only the public estimate,
request amounts, job identities and earlier public features.
Keep the same per-occupation predictors, with three alternatives.

* Supply zeros in the additional positions.
* Supply forecast bands by good, capped against the amount ordered,
  and aggregate indicators of production and fulfillment.
* Use the same estimates as an initial numerical answer and fit
  the correction. The public outlook does not provide worker
  intervals. Start that prediction from zero.

For the fixed rule, compute the fraction delivered at the midpoint
of each produced band, capped at one. Use the same fraction for
ordinary and kiln-fired pots if both were requested because the
outlook combines their production. Compare all three neural
representations against the rule, the previous simple controls and
simple regression and tree fits with access to the forecast. Use the
same optimizer, number of updates, role groupings, widths and order
of batches within the new comparisons.

### Change which actions receive supervision

Cross each visibility condition with two sources of practice.

1. Full list and cancellation as before.
2. The same two lists plus a deterministic shuffle of each fitting
   list and its first half, rounded down. Only the fitting examples
   receive this extra supervision. Include short lists and exact
   ties. Resolve the accepted programs with the normal native
   simulation and match the original receipts and observations for
   the first two lists before using the additional outcomes. The
   additional cases change the number of labels per update.

Score both on the same original five lists on 83. Use the loss in
request equivalents from choosing an occupation on the original
versus reversed lists and on the two equally sized substitutions.
Report correct reversals, false switches, ties, predictions of
the centered effect, actual filled jobs and infrastructure separately.
Require the same frequency of genuine reversals across conditions.
The last pair has very few unambiguous changes on maps. Keep the
town and map breakdown visible. None of these tests updates the
shared action sampler or specifies the utility of an order.

### Review before fitting these heads

Include a fourth condition between zero and forecast. Reveal
the active request flag, log requested quantity and total requested
on the account for each good, leaving all projected quantities
zero. This isolates the value of the forecast from the value of
restating the order. The two endpoints of a produced band and of
a shortfall band are divided by the total ordered on that account
and clipped to [0, 1]. Shortfall also considers underlying demand.
It can differ from the part of the specific order left unfilled.
Only the produced midpoint enters the arithmetic baseline.

## What changed the choice of occupation?

**Both the public estimates and the extra practice helped.** Each
test offered the same 3,386 staffing options across 315 openings.
The original lists contained 4,046 jobs. For every occupation,
calculate the fraction delivered
of each requested job, cap each fraction at one, and sum. The
table measures how much of that sum the selected occupation lost
relative to the best available. Each opening has equal weight.
Average both lists and the two initializations. Lower is better.

The first four numbers compare original and reversed priority.
The last four compare disjoint replacements. Within each set,
base retains the earlier job links, request adds amounts,
bands adds the outlook, and correction learns the remaining
difference from the midpoint. Fit uses full and empty lists.
Expanded adds a permutation and a partial list. The zero columns
in the base condition increase the input width relative to the
[earlier study](THREE_GRAPH_DELIVERY.md). Use this table for
matched initialization comparisons.

| Model and practice | Base | Request | Bands | Correction | Base | Request | Bands | Correction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| graph fit | 0.2515 | 0.2937 | 0.1255 | 0.0987 | 0.1520 | 0.2013 | 0.0344 | 0.0279 |
| graph expanded | 0.2310 | 0.2010 | 0.0949 | 0.0674 | 0.1239 | 0.1033 | 0.0297 | 0.0236 |
| flat fit | 0.3078 | 0.2652 | 0.1305 | 0.0989 | 0.1681 | 0.1853 | 0.0364 | 0.0281 |
| flat expanded | 0.2020 | 0.1833 | 0.0880 | 0.0698 | 0.1279 | 0.1157 | 0.0277 | 0.0237 |
| combined fit | 0.3208 | 0.2778 | 0.1243 | 0.1012 | 0.1668 | 0.1916 | 0.0361 | 0.0309 |
| combined expanded | 0.2143 | 0.1675 | 0.1025 | 0.0721 | 0.1143 | 0.1071 | 0.0307 | 0.0218 |
| trees fit | 0.2386 | 0.2430 | 0.1555 | 0.0811 | 0.1490 | 0.1521 | 0.0912 | 0.0276 |
| trees expanded | 0.1690 | 0.1713 | 0.1102 | 0.0655 | 0.1138 | 0.1158 | 0.0648 | 0.0274 |
| ridge fit | 0.3230 | 0.3284 | 0.2086 | 0.0891 | 0.2440 | 0.2420 | 0.0927 | 0.0292 |
| ridge expanded | 0.2742 | 0.2742 | 0.1805 | 0.0677 | 0.2356 | 0.2356 | 0.0791 | 0.0325 |

For each comparison, adding practice reduced loss in all 24
matched neural fits. Adding bands to requests helped in all 12
comparisons across practice sets. Learning a correction reduced
loss again in all 12. These counts describe consistency on the
same sample. Expanding practice doubled the number of supervised
lists in an update. It cannot separate label count and diversity.
The plain public midpoint lost .1099 and .0369 respectively.
A uniform draw lost .9243 and .5914.

### Can it tell when the better job changes?

Split ties using the same random priority across the two lists.
Correct means picking an optimal occupation on both sides of a
genuine reversal. False counts switches with at least one costly
choice when a common optimum existed and both lists had some
consequence for staffing. The denominators are 85 reversals and
129 stable cases for priority, then 117 and 36 for replacements.
Towns and maps report loss in request equivalents on **all**
openings in that group. Filled counts fully delivered jobs missed.
Sites counts request equivalents missed on infrastructure. The
last two columns in each group use the corresponding predictions
to make their own decisions. The learned rows use expanded practice
and correction.

| Priority | Correct | False | Towns | Maps | Filled | Sites |
|---|---:|---:|---:|---:|---:|---:|
| workload | 1.2% | 17.1% | 1.1019 | 0.1936 | 0.6444 | 0.1831 |
| midpoint | 46.2% | 21.0% | 0.0313 | 0.1760 | 0.3075 | 0.0217 |
| graph | 40.6% | 26.0% | 0.0291 | 0.0996 | 0.1341 | 0.0216 |
| flat | 40.6% | 26.4% | 0.0287 | 0.1044 | 0.1262 | 0.0166 |
| combined | 39.4% | 26.7% | 0.0307 | 0.1069 | 0.1357 | 0.0176 |
| trees | 48.2% | 22.5% | 0.0269 | 0.0980 | 0.1714 | 0.0135 |
| ridge | 47.1% | 18.6% | 0.0196 | 0.1082 | 0.1540 | 0.0183 |

| Replacements | Correct | False | Towns | Maps | Filled | Sites |
|---|---:|---:|---:|---:|---:|---:|
| workload | 6.0% | 30.6% | 0.5736 | 0.0368 | 0.3437 | 0.1239 |
| midpoint | 73.1% | 43.3% | 0.0335 | 0.0398 | 0.2037 | 0.0060 |
| graph | 67.9% | 48.6% | 0.0275 | 0.0204 | 0.0627 | 0.0038 |
| flat | 66.2% | 45.8% | 0.0295 | 0.0188 | 0.0667 | 0.0032 |
| combined | 65.8% | 48.6% | 0.0276 | 0.0169 | 0.0675 | 0.0031 |
| trees | 74.4% | 38.9% | 0.0243 | 0.0300 | 0.0778 | 0.0038 |
| ridge | 70.9% | 41.7% | 0.0273 | 0.0370 | 0.0921 | 0.0045 |

The neural corrections gave up less output on average than the
midpoint but switched correctly less often. On the original list,
mean absolute error in the effect of staffing relative to the
opening's average was .0756 for the midpoint and .0939, .0978
and .0969 for graph, flat and combined. The gain from optimizing
the highest scoring occupation can coexist with worse estimates for
all the other occupations. Only two replacement reversals occurred
on maps.

### What the forecast missed

On the full order the outlook missed 43 of 228 openings where
staffing changed the sum of request fractions. It predicted a
difference on two where the result stayed fixed. On reversed orders
the counts were 53 of 238 and four. Among the 160 map openings
requesting cloth, the average fraction delivered was .372 and the
forecast was .096. The estimate missed 30 of 37 staffing responses
there. Across maps and towns together it missed zero of 109 for
herding tools and one of 91 for fishing tools. Most such cases
were in towns. Recording the material and source of a forecast
allows the learner to identify where that forecast is weak.
The [tool cancellation study](THREE_GRAPH_INPUT_PRACTICE.md)
checks a change in inputs at fixed staffing.

The [report](../evidence/three-graph-elder/opportunity/work-outlook.json)
and [arrays](../evidence/three-graph-elder/opportunity/work-outlook.npz)
retain all initializations, centered forecasts and references to
the original delivery receipts.

## Replay

After the [delivery example](THREE_GRAPH_DELIVERY.md#replay), use
the same probe with the public forecast operation enabled.

```bash
p=artifacts/three_graph/opportunity/fulfillment
m=anthropocene_rl.three_graph
mkdir -p "$p"
python -m "$m.work_queries" "$p" forecast --probe "$PROBE"
python -m "$m.work_queries" "$p" settle --probe "$PROBE"
for kind in fit held expanded
do
    python -m "$m.work_bands" "$p" "$kind"
done
for kind in fit expanded
do
    for s in 73 79 controls
    do
        python -m "$m.work_marginal" "$p" "$kind" "$s"
    done
done
python -m "$m.work_outlook_report" "$p"
python -m pytest -q tests/test_work_outlook.py
```
