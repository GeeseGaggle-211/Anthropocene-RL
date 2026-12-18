# Can a farm and herd forecaster transfer to uneven fields?

## Diagnostic plan before collection

In the [field test](THREE_GRAPH_FIELD_FORECAST.md) giving the
forecaster histograms of public bands and their products with
proposed staffing helped substantially. But the means available
in the summary almost always identified the histogram, and the
farmed area was uniform in the two quantities we changed. Test
which part of the representation helps, and whether the result
survives a redistribution of the same physical production potential.

Use 16 new openings from inspection stream 83 after 19,315,213
draws. Use both trade goods, the existing species rotation including
mixed herds and Dairying on or off, fishing and farming equipment,
the 16 orders with three bids each and a fixed standing supplier.
Keep the six cultivated cells, current intensity, capital, total
edible food and potential fixed within a comparison. Give each
cell 208, 256 or 320 units of potential in the uniform case. Compare
it with multipliers 1/8, 1/4, 1/2, 1, 13/8 and 5/2, and with those
multipliers in reverse spatial order. The multipliers sum to six.
Keep 5% as current edible stock. Use 20 and 620 nonfarm pasture in
alternating pairs of starts. This is a change to diagnostic fixtures.
No changes to the agricultural, labor, trade or animal rules.

Resolve all 48 alternatives plus the native opening, twice in time,
and query public bands first. The order, profile index, physical
potential and paired outcomes are withheld from the predictors.
Preserve the original 60 learned comparison heads and all simple
comparators. Fit two additional paired conditions to the original
1,536 training openings per architecture and initialization, each
with the original schedule and zeros in the omitted slots.

* Give the summary the 35 land counts without the job products.
* Give it the 50 marginal count × staffing products alone. These
  products can themselves convey counts whenever labor is present.

Separate explicit binning and multiplication in these two comparisons.
Neither condition removes the frozen state embedding. Also score
the earlier 2,048 physical states with these weights. Verify that
restoring the original heads reproduces the original input scores.

Report the two-job and full menu gaps, food consumed and foregone,
livestock, bid loss and the effect of holding destination fixed. Check
whether the changes in production opportunity are predicted when
the average quality of the land changes and when only its distribution
or placement changes. Report the number of informative comparisons
and economic starts, including pairs indistinguishable on the public
record. Compare constant actions and the public edible-band rule too.
These tests reuse a generator and two initializations. This protocol
cannot support readiness, tuning, or an encoder selection.

On review before collection, assign all actions to the same ordinary
player slot with normal trade access. Compare full automation with
an automated first action followed by the same second-turn script
as for the direct orders. Retain the ordinary supplier throughout.

## What changed on the original grid

Report harvest foregone using the paired relative head. Average
the two initializations of each architecture. The first three
columns refer to additions to the same summary. The last column
counts correct choices on both sides of a switch among 184 clear
reversals when using products alone. For a **clear prediction**
we also require a predicted margin above one unit on both sides.
The switch columns in both tables apply this stricter test.

| Encoder | Counts | Products | Both | Products, correct switch |
|---|---:|---:|---:|---:|
| Graph | 4.26 | 2.00 | 1.77 | 35.3% |
| Flat | 4.56 | 3.02 | 2.77 | 32.6% |
| Combined | 5.25 | 2.69 | 2.64 | 35.3% |

In all six paired fits explicit multiplication beat counts alone.
A product is also informative about its factors. This isolates
a useful way of presenting information to a small head, without
identifying whether the encoder can learn the same relation.

## New starts near the change of occupation

There are 576 states, including 572 distinct public queries. Each
of 16 starts contributes two species panels, two dairy conditions,
three land layouts and three potentials. Of 384 adjacent comparisons
of potential within a layout, 84 on ten starts changed the better
job by margins of more than one unit on both sides. As potential
increased, all 84 went from herding away to farming at home. Another 273
retained the better job at those margins. The others were close.
Loss uses all 576 states. Correct and false switches use those
two decisive subsets. Fields includes both groups of features.

| Model | Summary loss | Counts | Products | Fields | Fields, correct switch | Fields, false switch |
|---|---:|---:|---:|---:|---:|---:|
| Graph | 4.71 | 6.09 | 4.73 | 4.68 | 5.95% | 3.3% |
| Flat | 10.84 | 12.77 | 11.14 | 11.01 | 4.17% | 4.4% |
| Combined | 10.82 | 12.84 | 10.34 | 11.24 | 4.17% | 7.7% |

Plain trees lost 4.57 and clearly caught 9.52% of the switches. Trees
with Fields lost 4.13 and clearly caught 7.14%. Requiring only the
correct signs on those 84 pairs, the rates were 5.95%, 5.36%, 4.76%,
19.05% and 9.52% for graph, flat, combined, plain trees and Fields
trees. The edible-band rule and always
moving to distant pasture each missed 14.20. Always farming missed
39.55. Adding the native outlook to Fields yielded 6.41, 9.80 and
7.47 lost units. Even on the uniform subset, the Fields models
clearly caught only 2.5, 2.5 and zero of 23 switches on average. These
starts, spacing between potentials, trade access and pasture mix
also differ from the earlier grid. The whole drop cannot be
attributed to varying terrain.

Holding the pasture destination fixed isolates the workforce change.
Both destinations gave 83 clear true reversals. With the home claim
the rates of clear correct switches were 6.02%, 6.63% and 7.23%
respectively. With the distant claim they were 6.63%, 6.63% and
4.22%. Most switches were missed even with the claim fixed.

### Moving productivity between fields

Each comparison holds total initial potential and stock fixed over
192 pairs. Uniform to concentrated changed the preferred job in
14 clear cases on six starts. Uniform to reversed changed it in
eight on three. Reversing a concentration changed it in 13 on four.
The last comparison always preserved the edible histogram and
always changed the productivity histogram. Productivity also depends
on local conditions. All clear switches in these comparisons could
be distinguished by the two public means.

In 44 concentrated versus reversed pairs those means and all inputs
to the flat summary for the two jobs at three prices were identical.
In 28 they matched across the whole menu too. The true job advantage
moved by 4.83 units on average in absolute value. It moved by over
one in 32 pairs. **None of the 44 switched by clear margins.** They
test how much a return changes. They cannot demonstrate successful
reversal of a decision hidden by the summary.

| Fields | Mean absolute predicted change | Error in change | Direction correct on 32 |
|---|---:|---:|---:|
| Graph | 9.08 | 9.51 | 68.8% |
| Flat | 7.31 | 8.13 | 68.8% |
| Combined | 8.80 | 7.96 | 76.6% |

Predicting zero change gives 4.83 error. The learned response
frequently went in the right direction and was too large.

### Choosing among all 16 programs

The following table uses the two-turn harvest excluding slaughter.
The best program averaged over prices produced 1,084.09. Price
loss is measured separately as in the [original comparison](THREE_GRAPH_CROSSOVER.md).
The last four columns average the chosen program over its prices.

| Selector | Harvest | Foregone | Bid loss | Eaten | Missing | Slaughter | Animals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph Fields | 1,002.79 | 81.30 | .85 | 549.68 | 2.52 | 0 | 40.10 |
| Flat Fields | 1,031.88 | 52.21 | .80 | 549.68 | 2.52 | 15.63 | 39.74 |
| Combined Fields | 1,032.38 | 51.71 | .52 | 549.68 | 2.52 | 0 | 39.73 |
| Plain trees | 1,051.93 | 32.16 | 1.57 | 549.68 | 2.52 | 7.67 | 40.55 |
| Native, common second action | 933.45 | — | — | 550.54 | 2.16 | 3.42 | 39.60 |
| Native both decisions | 783.36 | — | — | 550.80 | 1.91 | 13.11 | 39.51 |

Here native means economy automation. AI movement and policy orders
are absent from this fixture. The shared second decision script uses
the resulting state, including traction, so the actual second orders
can differ. Automation can choose orders outside the menu. A larger harvest
and fewer missed meals can favor different orders. No posttraining
value or inference about survival follows from this criterion.

## Reproduction

Start with the [original field runs](THREE_GRAPH_FIELD_FORECAST.md#replay).
Use a fresh folder and a CapitalProbe with the uneven field fixture.

```bash
m=anthropocene_rl.three_graph
p=artifacts/three_graph/opportunity
mkdir -p "$p/uneven"
for s in 73 79; do
    python -m "$m.field_probe" "$p/field" --components "$p/uneven" --seed "$s"
done
python -m "$m.uneven_fields" "$p/uneven" grid
dotnet "$PROBE" --uneven-fields 83 16 | gzip -1 > "$p/uneven/83.gz"
python -m "$m.uneven_fields" "$p/uneven" load
python -m "$m.uneven_fields" "$p/uneven" controls
python -m "$m.uneven_report" "$p/uneven"
python -m pytest -q tests/test_uneven_fields.py
```

The [component report](../evidence/three-graph-elder/opportunity/field-components.json)
and [scores](../evidence/three-graph-elder/opportunity/field-components.npz)
extend the original grid. The [new report](../evidence/three-graph-elder/opportunity/uneven-fields.json)
and [arrays](../evidence/three-graph-elder/opportunity/uneven-fields.npz)
retain the native results, forecasts, layout assignments and
matched comparison inputs. Switch counts are related observations
within these 16 starts.
