# Does the encoder keep the public facts a decision needs?

## Diagnostic before refitting

[The linear checks](THREE_GRAPH_TRANSFER.md) found visible technology facts
that were recoverable from the graph's individual nodes yet nearly
unreadable from the final compressed state. Can changes to supervision
and readout address this within the existing architecture?

Run a two by two comparison on the same training examples. Use the
paired skill-effect objective, original field normalization, batch order,
initializations 73 and 79 and eight passes. Keep the graph, flat and
combined models along with the same non-neural controls, in both the
as-shipped and assisted observations. Preserve the original paired fit
in the first cell. No new public feature or hand-written economic
interaction is input to these neural treatments.

* **Reconstruction** adds a linear readout from the compressed state
  to its public numerical summary and one from the compressed action
  to its explicit controls. Supervise all varying columns with normalized
  squared error. Average the two and add once to the objective. Give
  these readouts a separate clipping group. Discard them for inference.
* **Product** adds a learned bilinear residual to dedicated opportunity
  outputs. Project the 64-dimensional state and proposed action
  independently, multiply corresponding components and use a linear
  output projection. Both projections are shared across all proposals.
  No simulator coefficients, option ordinals or fixed pairings of
  specific resources are supplied.
* Compare both additions together and each separately. Reuse independent
  weight groups and the base initialization within each seed. Keep every
  fit. These interventions test causes of error on a known diagnostic,
  without providing independent evidence for a release or model choice.

Compare held skill effects, same-crew bid loss and overall selection.
Test the linear recovery of the public facts from the compressed state
again. Then take the models unchanged to the full irregular Mix, Fusion
and Frontier panels. Crossed crew and bid panels can yield attractive
scores through memorized proposal structure. Report the independently
drawn bundles separately. None of the evaluation labels enter the
forecasts, the input transformations or any policy update.

## Results

Losses are missed two-turn food from choosing a workforce under a
three-price lottery, averaged after making each decision. The first
column uses the existing Elder view. The remaining columns use the
coarse capacity band from the separate TileObservation. The last
four columns are accuracies of linear probes on the **compressed
state**, including rounding for the integer band. D, N and P stand for
Dairying, Netmaking and Plough. An operating weir was recoverable
with 100% accuracy from every graph treatment here.

| Encoder and intervention | Current loss | Assisted loss | D | N | P | Band |
|---|---:|---:|---:|---:|---:|---:|
| Graph paired | 38.96 | 38.52 | .50 | .50 | .50 | .31 |
| Graph reconstruction | 44.91 | 42.83 | .52 | .53 | .52 | .34 |
| Graph product | 38.03 | 42.10 | .51 | .52 | .52 | .30 |
| Graph both | 41.79 | 42.61 | .50 | .50 | .52 | .35 |
| Flat paired | 36.77 | 30.16 | .77 | .78 | .73 | .27 |
| Flat reconstruction | 38.16 | 26.02 | .93 | .96 | .90 | .28 |
| Flat product | 40.00 | 37.86 | .73 | .72 | .71 | .30 |
| Flat both | 38.04 | 27.89 | .88 | .96 | .88 | .27 |
| Combined paired | 33.44 | 31.61 | 1.00 | .91 | .98 | .31 |
| Combined reconstruction | 33.60 | 36.27 | 1.00 | 1.00 | .98 | .29 |
| Combined product | 32.33 | 28.39 | .99 | .96 | .95 | .33 |
| Combined both | 37.08 | 32.33 | 1.00 | 1.00 | .95 | .30 |

Recoverability and economic use can diverge. Even with both additions
the graph's mean absolute effect errors for Dairying, Netmaking, weirs
and Plough are 21.79, 82.00, 139.97 and 4.55 food. Those match predicting
zero to two decimals, including for the perfectly readable weir. The flat
model with both achieves 10.94, 67.98, 103.05 and 6.14. The combined
model achieves 10.85, 77.85, 120.13 and 4.85. All three with both
additions still incur 1.15–1.32 in same-crew bid loss against .62 for
ridge. [Explicit numerical products](THREE_GRAPH_TRANSFER.md) yield
11.96, 12.00 and 11.15 assisted workforce loss in graph, flat and
combined fits. Their separate path can bypass the compressed state.

## Reuse in a different economy

Freeze these exact models and compare on 672 held openings from the
[irregular study](THREE_GRAPH_OPPORTUNITY.md#irregular-towns).
The training and testing procedures share game rules and a generator
family. The held cases vary goods, controls, available activities and
plan counts. 279 openings use the two markets seen during fitting, 393
use other goods. Nearest neighbor uses its usual within-market comparison
where possible and allows all markets when there is no comparator.

The first three columns exclude the twelve crossed plans. They measure
missed two-turn food among independently drawn bundles within each
opening. The next column averages selection loss over the **whole**
menu. The last two quantify exchange opportunity cost at fixed crew
on the crossed plans under the original and additional inventory
charges. All use the assisted view.

| Readout | Mix | Fusion | Frontier | Whole | Exchange | New charge |
|---|---:|---:|---:|---:|---:|---:|
| Ridge | 66.51 | 98.02 | 90.61 | 104.55 | .222 | .269 |
| Trees | 40.47 | 48.05 | 45.83 | 39.42 | .216 | .330 |
| Exposure ridge | 19.85 | 26.65 | 28.07 | 27.47 | .256 | .269 |
| Graph paired | 62.54 | 75.69 | 65.93 | 78.56 | .342 | .327 |
| Flat paired | 54.65 | 65.82 | 60.61 | 67.94 | .325 | .365 |
| Combined paired | 42.10 | 60.57 | 49.36 | 45.85 | .341 | .327 |
| Graph both | 61.24 | 84.42 | 68.24 | 81.15 | .340 | .327 |
| Flat both | 51.72 | 64.18 | 64.24 | 65.58 | .297 | .348 |
| Combined both | 43.35 | 62.51 | 52.66 | 48.49 | .313 | .338 |
| Graph with explicit products | 22.92 | 28.75 | 30.93 | 28.17 | .339 | .327 |
| Flat with explicit products | 24.79 | 31.92 | 32.62 | 31.24 | .298 | .340 |
| Combined with explicit products | 22.10 | 29.32 | 30.95 | 26.42 | .334 | .327 |

The public-only comparison also favors access to specific interactions
in irregular markets. On Fusion the combined model misses 52.45 food
with paired training, 60.52 with both additions and 30.77 with explicit
products. Exposure ridge misses 36.57. In the assisted view it misses
26.71 across seen markets and 23.54 in other markets, compared with
25.80 and 28.64 for the combined model with explicit products. The
markets also differ in physical opportunities. This split does not
identify a causal effect of market novelty.

The [connectivity check](THREE_GRAPH_ROUTING.md) separates selecting
inputs by role from writing down specific products. Neither of these
diagnostics proves a universal architecture preference or a complete
trading policy.

## Reproduction

Start with the [technology study](THREE_GRAPH_TRANSFER.md#reproduction)
and [initial panels](THREE_GRAPH_OPPORTUNITY.md#reproduction). The
[public](../evidence/three-graph-elder/opportunity/compression-public.json)
and [assisted](../evidence/three-graph-elder/opportunity/compression-band.json)
reports contain individual runs and the neighboring archives retain all
selections, including the shared forecasts.

```bash
for panel in mix fusion frontier
do
    dotnet "$probe" --cue "$panel" 224 > "$lab/transfer/cue-$panel.jsonl"
done
for s in 73 79
do
    python -m "$tg.compression_probe" "$lab/transfer" --seed "$s"
done
python -m "$tg.compression_report" "$lab/transfer" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest tests/test_compression_probe.py
```
