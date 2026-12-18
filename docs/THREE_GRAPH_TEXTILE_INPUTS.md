# Does the next weaver need another toolmaker?

## Protocol before the new forks and fits

One of the previously examined [crew choices](THREE_GRAPH_WORK_OUTLOOK.md)
has no projected cloth production at any labor allocation. It did
produce cloth. Both output and hand tools changed together. This
motivates two additional checks on the same observations. The
follow-up is exploratory. It cannot turn an inspected example into
a new validation set.

Use the original fitting streams 73 and 79 and inspection stream 83.
Take the [work order](THREE_GRAPH_WORK_ORDERS.md) cases which offer a
transfer and request **both** HandTools and Cloth at that camp.
Select using only the public opening and the proposed program. Keep the
donor and all offered Weaver, Toolmaker and Craftsperson destinations,
including unavailable alternatives in the coverage accounting. If only
the donor is available we can still measure the effect of the request.
Keep every selected town, including zero responses, with all trade
heads and standing terms as submitted.

### Physical interventions

Use the previously resolved full lists. For inspection only, rerun
the original staffing at each opening for parity and drop just the
HandTools request at each of the selected allocations. Keep Tools
and existing stock, so improvement from either remains possible.
Also omit just Cloth with the original staffing. No change to the
relative order or quantity of any remaining work. Measure the first
receipt for the focal camp, the other outputs and the effect on food,
trade and people. Use the native opponents and common second step.
The HandTools intervention measures the net effect of the order.
It can also free labor and inputs for other work.

### Public return estimates

Forecast all these requests on detached state. Measure the published
Cloth production midpoint, the available tool service, feedstock
and an optimistic estimate. The latter caps production by the
request, visible tools plus projected tool output, staffing times
duration and estimated plant availability before meals. It ignores
competition for inputs and offers no guarantee of completion.
Use the complete upstream work list, price and staffing information
only where present before execution. Keep the observations separate
from the funding records and never issue the estimates as orders.

Train only on intact programs. Compare forecast heads on the
previously frozen graph, flat and combined **state** representations
with the same public proposal quantities. Compare with mean,
nearest, ridge, interaction and tree controls. Cross an order-only
view, public bands and the additional capacity estimate. Retain the
two matched initializations and a within-opening opportunity loss.
Ask for first-turn fulfillment fractions and production quantities.
Measure labor choice on the intact and altered lists and error in
the predicted same-labor response to omitting HandTools. Report
the result of ranking by the two physical estimates themselves.
The edited lists may be far outside the fitting data. No entry in a
neural input may depend on the result of omitting an order.

These interventions test missed complementarities and substitutions
in a particular input chain. They do not define an Elder objective
or select a model. The actor keeps the entire workforce choice.
The new tools, cloth and equipment all consume actual native inputs.

## What the production system actually did

### A 266-resident example

At decision 18 on Continents, owner 10 had 248 gatherers at the
focal camp. The order requested 730.04 hand tools and 219.05
cloth. The public accounts showed three weavers, one toolmaker,
one craftsperson, effectively no opening tools, 2,313 plant food
and 58.44 cloth. Keep the proposed crew or move 53 gatherers to
one eligible job. Keep other assignments and prices fixed. First
food is the owner's raw amount, and people include daughters.

| Destination | Public cloth band | Estimated capacity | Made hand tools | Made cloth | First food | First people | Next people |
|---|---|---:|---:|---:|---:|---:|---:|
| Retain gatherers | 0–0 | 48 | 33.838 | 33.838 | 32,948 | 330 | 490 |
| Weaver | 0–0 | 48 | 33.838 | 33.838 | 25,965 | 330 | 490 |
| Toolmaker | 0–0 | 48 | 56.228 | 56.228 | 25,965 | 336 | 497 |
| Craftsperson | 0–0 | 48 | 56.228 | 56.228 | 25,965 | 336 | 497 |

Omit only the hand-tool order and **all four** crews produce
less than a billionth of a unit of cloth. Each consumes the
remaining service from about $2.50 \times 10^{-10}$ ordinary tools.
First food is unchanged within each pair. Each crew now
ends with 321 and then 480 residents. Omit cloth instead with
the original crew and the village still makes 33.838 hand tools,
ending with 321 and then 480 residents. None of these orders
settled a trade. The funded amounts in the toolmaker and weaver
attempts accounted for the outputs in the table, even on the
last row. That row describes a transfer to craftspeople. It does
not imply they personally made the additional tools. These are
net effects, including changes in competing demand and subsequent
demography.

The [recipe](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L331-L335)
uses plant food and equipment. The [tool account](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L99-L133)
can use new hand tools. The [public projection](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L149-L161)
debits meals before [crafting](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L219-L279).
The plant food account in this example projected 8,192–16,384 made,
16,384–32,768 required and zero closing balance. Under the gameplay
kernel, [planning](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnPlanning.cs#L708-L725)
and [execution](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L873-L892)
can protect committed clothing feedstock ahead of meals. The
difference in timing is one reason to audit the forecast. The
paired intervention tests the consequence of the order. It
does not identify a unique internal explanation.

### Coverage and data checks

From 640 fitting openings with 552 possible transfers, 491 requested
both goods. They provided 1,680 intact staffing cases. From 384
inspection openings with 315 possible transfers, 275 requested both,
giving 986 cases per order list. We reran one unchanged program per
opening and required an exact match before using the new labels.
The other 40 eligible crews remain outside this question. We never
pretend that a missing job or transfer is free.

[Every profession is registered](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L410-L424).
The `enabled` field controls whether the role can be assigned.
A pre-fit review found an earlier feature had checked for the
profession's presence. We discarded those inputs, regenerated all
forecasts and checked that the flag agreed with the public menu on
all 766 openings, including 375 fitting and 224 inspection openings
with a Weaver option. Only the availability indicator changed across
3,927 query rows. The common production and crew outcomes stayed fixed.

For this calculation $D$ is the announced duration in days. The public
capacity estimate is the minimum of the order, $(D/91.25)(W+C/4)$
for $W$ enabled weavers and $C$ craftspeople, available
tool service and plant supply. Tool service uses opening hand tools
plus four times ordinary tools plus the projected service output
midpoint. Plant supply uses opening plants plus the midpoint of
gross plant production. See the [fixed coefficients](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Resources/AnnualLandFoodOpeningConfig.json#L18-L45)
and [feature implementation](../src/anthropocene_rl/three_graph/textile_forecasts.py).
This estimate omits copper tool service, ignores competing uses
of inputs and uses bucketed projections. It underestimated
actual output by more than .00001 units in 65 intact and 36 edited
inspection cases. Both the ordinary forecast and this approximation
are advisory.

### When the same order helps or competes

| Inspection group | Openings | Staffing cases | Less cloth without hand-tool order | More | Same | Changes missed by cloth midpoint |
|---|---:|---:|---:|---:|---:|---:|
| Towns | 122 | 447 | 4 | 22 | 421 | 3 |
| Continents | 54 | 187 | 66 | 2 | 119 | 44 |
| Pangaea | 49 | 176 | 63 | 2 | 111 | 49 |
| Archipelagos | 50 | 176 | 47 | 0 | 129 | 31 |
| Total | 275 | 986 | 180 | 26 | 780 | 127 |

Counts treat changes within .00001 units as unchanged. A missed
change here means the raw cloth production midpoint was exactly
the same. A differing midpoint might still give the wrong direction.
Among towns, in all 22 gains the original order had used craftsperson
labor to make hand tools. Those gains occurred at 16 openings.
On the three maps, removing the same order reduced output in
176 cases, including 83 where output fell to .00001 units or below. A generic instruction
to favor tools or to cancel them would miss real opportunities.

## What the models inferred

**All neural estimates of the difference lost to predicting zero,
even as the level forecasts improved.** Of the 275 inspection openings,
78 had any effect. The optimal crews with and without the hand-tool
order had no overlap at just one opening. Choosing a crew is therefore
a poor proxy for learning whether to submit this order.

The columns below use the fraction of the cloth request and give
each opening one vote, divided equally among its available crews.
Intact and edited measure mean absolute prediction errors in
percentage points. Effect applies that measure to the difference
between *predicted* fulfillment on the two lists at identical
staffing. It does not give the learner the original receipt.
The next two columns give direction accuracy in percent on 180
staffing cases with a loss and 26 with a gain, counting a predicted
tie as half. They weight staffing cases equally. The last pair
measures percentage points of cloth missed by selecting the
highest-scoring occupation, splitting exact score ties equally.

| View | Intact | Edited | Effect | Loss direction | Gain direction | Intact choice | Edited choice |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph request | 15.67 | 15.88 | 5.32 | 64.9 | 51.0 | 1.416 | 1.013 |
| Graph bands | 10.89 | 9.72 | 5.06 | 68.8 | 80.8 | 0.914 | 0.362 |
| Graph capacity | 10.50 | 9.14 | 5.20 | 67.6 | 85.6 | 0.766 | 0.439 |
| Flat request | 16.56 | 16.56 | 5.59 | 23.9 | 65.4 | 1.191 | 0.968 |
| Flat bands | 11.55 | 9.99 | 5.16 | 54.2 | 86.5 | 0.758 | 0.382 |
| Flat capacity | 11.52 | 9.72 | 5.70 | 49.2 | 86.5 | 0.741 | 0.377 |
| Combined request | 16.28 | 15.98 | 6.03 | 21.1 | 58.7 | 1.337 | 0.842 |
| Combined bands | 11.68 | 10.59 | 5.48 | 56.8 | 87.5 | 0.905 | 0.466 |
| Combined capacity | 11.90 | 10.35 | 5.95 | 49.9 | 86.5 | 0.883 | 0.480 |
| Trees request | 16.80 | 18.02 | 5.34 | 55.3 | 73.1 | 2.026 | 0.900 |
| Trees bands | 10.92 | 11.48 | 5.03 | 75.0 | 86.5 | 0.998 | 0.512 |
| Trees capacity | 10.52 | 11.14 | 4.95 | 76.9 | 86.5 | 1.254 | 0.362 |
| Interaction request | 21.82 | 22.85 | 30.44 | 95.8 | 15.4 | 0.404 | 0.769 |
| Interaction bands | 20.19 | 20.61 | 20.95 | 90.6 | 28.8 | 0.588 | 0.745 |
| Interaction capacity | 17.25 | 17.86 | 18.98 | 91.7 | 23.1 | 0.645 | 0.927 |
| Ridge request | 43.00 | 36.25 | 21.64 | 83.1 | 19.2 | 20.108 | 18.718 |
| Ridge bands | 24.46 | 21.95 | 20.00 | 93.1 | 63.5 | 8.808 | 9.947 |
| Ridge capacity | 23.70 | 21.92 | 19.46 | 93.1 | 69.2 | 7.402 | 9.023 |
| Nearest request | 18.22 | 19.17 | 6.01 | 55.0 | 46.2 | 1.428 | 0.890 |
| Nearest bands | 15.91 | 16.53 | 5.99 | 71.4 | 42.3 | 1.023 | 0.641 |
| Nearest capacity | 15.86 | 16.23 | 5.92 | 72.5 | 44.2 | 0.979 | 0.630 |
| Mean | 32.53 | 32.70 | 3.90 | 50.0 | 50.0 | 21.861 | 20.130 |
| Midpoint | 18.80 | 16.73 | 2.88 | 66.1 | 86.5 | 1.339 | 0.620 |
| Optimistic | 23.32 | 21.10 | 4.00 | 83.3 | 46.2 | 10.966 | 8.583 |

The neural choice columns use a dedicated cost head. The other
neural columns use the absolute prediction. The request view
includes stocks, public state and proposed staffing, job quantities
and ranks. Bands adds all eight endpoints for each of seven
associated accounts. Capacity adds the simple calculation above.
The optimistic row uses only that calculation. Joint tree
and neural training both standardize the two targets from fitting
data. Levels are clipped to the physical request for error
measurement. Scores are ranked before clipping. No training list
dropped either item.

The second readout predicts log quantity. For errors, invert that
transform before subtracting measured quantities. Its effect error
with capacity inputs was 4.80, 4.46 and 4.62 percentage points for
graph, flat and combined. Even the smallest error across the 36
neural comparisons of two initializations, three encoders, three
views and two targets was 4.14. Predicting no change missed 3.90
points, and the ordinary midpoint missed 2.88. The latter stayed
unchanged often enough to be a competitive estimator on this mixture.

### Selecting staff

The following losses use the capacity view for all fitted predictors.
First compare the two output targets over all 275 starts. Then break
out the fraction target by source. Each pair of columns uses first
the intact order and then the order without HandTools. Units are
percentage points of the original cloth request missed by the
selected crew. The mean row is equivalent to uniform selection.
Keeping the original allocation missed 30.26 and 28.15 points.

| Selector | Fraction | Edited | Log quantity | Edited | Towns | Edited | Maps | Edited |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph absolute | 0.74 | 0.44 | 1.00 | 0.36 | 0.00 | 0.00 | 1.32 | 0.79 |
| Graph cost | 0.77 | 0.44 | 0.89 | 0.36 | 0.00 | 0.00 | 1.38 | 0.79 |
| Flat absolute | 0.87 | 0.40 | 0.85 | 0.74 | 0.00 | 0.00 | 1.56 | 0.72 |
| Flat cost | 0.74 | 0.38 | 0.83 | 0.50 | 0.00 | 0.00 | 1.33 | 0.68 |
| Combined absolute | 0.99 | 0.47 | 1.24 | 0.63 | 0.00 | 0.00 | 1.79 | 0.84 |
| Combined cost | 0.88 | 0.48 | 0.87 | 0.45 | 0.00 | 0.00 | 1.59 | 0.86 |
| Trees | 1.25 | 0.36 | 1.18 | 0.40 | 0.00 | 0.00 | 2.25 | 0.65 |
| Interaction | 0.65 | 0.93 | 1.79 | 1.21 | 0.00 | 0.53 | 1.16 | 1.24 |
| Ridge | 7.40 | 9.02 | 5.68 | 7.73 | 13.90 | 19.14 | 2.22 | 0.95 |
| Nearest | 0.98 | 0.63 | 1.21 | 0.65 | 0.15 | 0.43 | 1.64 | 0.79 |
| Mean | 21.86 | 20.13 | 21.86 | 20.13 | 45.98 | 43.90 | 2.63 | 1.18 |
| Midpoint | 1.34 | 0.62 | 1.34 | 0.62 | 0.41 | 0.40 | 2.08 | 0.79 |
| Optimistic | 10.97 | 8.58 | 10.97 | 8.58 | 21.94 | 18.45 | 2.22 | 0.71 |

In towns the transfer could change cloth in 96 intact and 97 edited
menus. On the maps it could do so in just 34 and 16. With equal
opening weights, raw first cloth production on maps averaged 436.54
intact and 388.32 without hand tools. In towns it went from 1.857
to 2.014. Across the maps the reduction coincided with .657
percentage points fewer first residents and .162 points fewer
closing residents. Removing cloth at unchanged staffing had a
different effect, 1.819 and .868 points fewer residents. Hand tool
output was unchanged on average by that edit. None of these figures
assigns social value to making more cloth.

### Reproduction

Begin with the [work projections](THREE_GRAPH_WORK_OUTLOOK.md) and
[original receipts](THREE_GRAPH_DELIVERY.md). Use a new `textile`
folder beside `work`, `fulfillment` and `delivery`. The public
estimates are bound to the observation and signed order contents.
Inputs to fitted heads exclude postdecision accounts. The frozen
state embeddings are unchanged across the two work lists.

```bash
tg=anthropocene_rl.three_graph
x="$lab/textile"
mkdir -p "$x"
for s in 73 79 83
do
    python -m "$tg.textile_forecasts" "$x" --seed "$s" --probe "$probe"
done
python -m "$tg.textile_collect" "$x" --probe "$probe"
python -m "$tg.textile_data" "$x" fit
python -m "$tg.textile_data" "$x" held
for k in 73 79 controls
do
    python -m "$tg.textile_probe" "$x" "$k"
done
python -m "$tg.textile_report" "$x" --out "$out"
python -m pytest tests/test_textile_inputs.py
```

The [predictions and receipts](../evidence/three-graph-elder/opportunity/textile.npz)
rebuild the [report](../evidence/three-graph-elder/opportunity/textile.json).
The [follow-up](THREE_GRAPH_INPUT_PRACTICE.md) compares experience
of a changed prerequisite and direct estimates of its effect. Two
matched arms isolate the effect of adding a difference loss.
