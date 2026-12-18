# When should a proposed action read an economic entity?

## Protocol before fitting

[Measurement recovery](THREE_GRAPH_TRANSFER.md#which-public-measurements-remain-readable)
suggests that a technology can remain identifiable in its own graph
node and vanish from the village summary. The [role routing study](THREE_GRAPH_ROUTING.md)
gives estimators a new path from numerical summaries. Here the graph-only
forecaster must read the nodes themselves. Can the action use them?

Keep the shared encoder, action decoder, absolute forecasts and dedicated
outputs from the paired [technology comparison](THREE_GRAPH_TRANSFER.md).
Use the same training data, optimizer budget, public and assisted views,
initializations, held skill changes, irregular town panels and controls.
Measure decision quality with the forecast frozen. Count **openings**, not
the number of branches, when summarizing paired differences.

1. Attach a second readout to the proposed allocations. Connect each
   job to public groups of entities through economic relations. Include
   a separate path for the proposed bid, reserve, past offers, wood stock
   and choice of commodity. Preserve continuous quantities. No hard-coded
   yield, inferred action rank, generated state ID or controlled contrast
   label may enter that readout.
2. In the graph-only arm read the actual learned nodes either immediately
   after public input encoding or at the last message passing layer.
   The additional inputs are the proposed physical controls and the same
   public clock and market context available to the base model. In the
   flat arm use a table of log quantities averaged within each semantic
   group, without message passing. In combined concatenate both views.
   Flat has no early versus late distinction. Keep the three original
   paired forecasts and simple controls in the comparison.
3. Test whether the semantic distinctions matter by fitting a matching
   control. In the extra path only, replace the mastery vectors by their
   group average, the three equipment vectors by their average, and the
   land, pasture and water vectors by their average. Keep the same
   number of inputs, parameters and optimizer steps. This is a deliberately
   destructive intervention. The normal global model can still observe
   every original fact. Counts are averaged along with measurements.
   Also apply that change at inference alone on each separate fit.
4. Compare missed food, role-specific intervention errors and exchange
   loss, both on the original cross and the unfamiliar bundles. Compare
   absolute and dedicated outputs. Control for the public-information
   floor on indistinguishable lakes. The earlier irregular study uses a
   narrower local-production target. Reuse its original choices and units
   for comparison, then rescore the proposed orders on the
   [complete harvest](THREE_GRAPH_HARVEST.md) where available.

The role edges are hypotheses in a diagnostic learner. They identify
which entities a job may attend to. They confer no additional game
knowledge about the current world and place no constraints on how
labor is allocated. Training uses streams 73 and 79. The same 83
histories have already been inspected. This comparison tests a possible
cause of failure and supplies no new confirmation sample.

## What happened on public observations

Changing the layer that supplies a job's measurements had a large
effect. With the graph alone, reading the initial representation
missed 38.77 food on unfamiliar joint skills. Reading the last layer
missed 70.46. The earlier measurement improved 138 openings and
hurt 42 after averaging the two initializations. The remaining 44
tied. The same change reduced mean loss on the other two irregular
panels. When the readout also had the numerical table, the difference
was smaller and reversed in one panel.

The first two numeric columns are the technology test with 48 paired
roots, each resolved under 16 skill and facility settings in both
waters. The first column measures missed food on the original local
production target. The second measures missed trade value on the price
choices. The final three columns use the broader [food accounting](THREE_GRAPH_HARVEST.md)
including all gathering, with 224 openings each. They grade the first
irregular choice. Lower is better in every column. Do not compare
magnitudes across different menus.

| Public estimator | Skill test | Bid loss | Mixed | Joint skills | Frontier |
|---|---:|---:|---:|---:|---:|
| Neighbors | 76.86 | 1.425 | 76.65 | 105.26 | 90.52 |
| Ridge | 91.76 | .622 | 71.78 | 94.71 | 77.76 |
| Trees | 24.10 | .684 | 46.86 | 68.92 | 49.76 |
| Exposure ridge | 37.92 | .622 | 34.47 | 40.12 | 53.33 |
| Graph, paired | 38.96 | 1.338 | 67.15 | 76.92 | 71.65 |
| Graph, measured products | 36.79 | 1.297 | 30.55 | 37.26 | 38.40 |
| Graph, early | 17.38 | .790 | 37.16 | 38.77 | 40.24 |
| Graph, early with pooling | 24.27 | .890 | 57.57 | 61.17 | 50.11 |
| Graph, late | 26.03 | .835 | 62.59 | 70.46 | 59.32 |
| Graph, late with pooling | 26.43 | .804 | 65.14 | 73.52 | 61.23 |
| Flat, paired | 36.77 | 1.137 | 59.58 | 73.04 | 67.92 |
| Flat, table | 23.78 | 1.137 | 26.12 | 32.38 | 38.74 |
| Flat, table with pooling | 42.18 | 1.030 | 50.27 | 59.70 | 59.60 |
| Combined, paired | 33.44 | 1.338 | 53.69 | 72.59 | 58.07 |
| Combined, measured products | 27.52 | 1.305 | 23.89 | 30.93 | 35.15 |
| Combined, early | 18.93 | 1.066 | 34.28 | 38.61 | 38.59 |
| Combined, late | 20.40 | 1.085 | 33.24 | 44.48 | 40.81 |

The original paired model and the one with specified products come
from the [technology study](THREE_GRAPH_TRANSFER.md). The new
[reader](../src/anthropocene_rl/three_graph/node_readout.py)
adds a learned product of role-specific facts and controls to each
dedicated score. The ordinary prediction head remains. Early and
late use different fitted parameters, all trained end to end. Early
bypasses message passing **only for these extra measurements**. The
shared path still uses the full encoder. The difference cannot tell
us whether the last layer discarded information or made it harder for
the readout to use. This is ranking among proposals. It does not
measure a better sampled order.

A second comparison keeps the training run fixed. Averaging the
public measurements at inspection alone increased the graph's early
joint-skill loss from 38.77 to 66.11. With the late readout it rose
from 70.46 to 70.78. The flat table changed from 32.38 to 59.80.
So explicit distinctions between economic entities were useful even
without graph message passing. The fitted pooling controls above
also show that one can recover some performance by learning with
averaged inputs from the start.

## Can a better reader substitute for the missing fishing measurement?

**No.** Publicly identical water pairs impose a minimum mean loss
of 14.13 food on the factorial skill test. The graph's early readout
got within 3.25 of that bound. The same weights had to give the
same answer in the two waters even when an installed weir changed
from a cost to a benefit. Giving the model the coarse existing tile
potential band in an assisted experiment separated the two waters.
This is a diagnostic adapter. The primary actor still has the ordinary
public view.

| With the band | Skill test loss | Correct sign of Netmaking | Correct sign of operating weir | Correct sign of Dairying | Joint skills, full food loss |
|---|---:|---:|---:|---:|---:|
| Trees | 18.44 | 66.6% | 56.5% | 100.0% | 53.01 |
| Exposure ridge | 13.99 | 99.4% | 96.9% | 91.9% | 29.01 |
| Graph, early | 13.31 | 73.8% | 67.7% | 94.6% | 36.33 |
| Graph, late | 26.20 | 49.9% | 50.0% | 100.0% | 73.38 |
| Flat, table | 11.60 | 73.3% | 72.7% | 97.3% | 33.88 |
| Combined, early | 17.18 | 69.8% | 55.7% | 97.3% | 40.22 |
| Combined, late | 14.73 | 69.5% | 66.9% | 100.0% | 41.24 |

Use the intervention definitions and materiality cutoffs from
[the original skill comparison](THREE_GRAPH_TRANSFER.md).
The graph's early public readout had 50% on both fishing sign tests
but 97.3% on Dairying. The assisted late graph still failed to recover
the sign in fishing. The simple numerical exposure model did especially
well on that task. An economic dependency can be available to the
learner and still go unused. Supplying the band does not establish
that this measurement would suffice on natural rivers and coasts.

## Reproduction

Create the [compression](THREE_GRAPH_COMPRESSION.md#reproduction)
and [harvest](THREE_GRAPH_HARVEST.md) inputs first. Keep earlier
archives available in the output directory. For each view, the
[public report](../evidence/three-graph-elder/opportunity/nodes-public.json)
and [assisted report](../evidence/three-graph-elder/opportunity/nodes-band.json)
contain training traces for 20 fits and matched effects. The
corresponding numerical records for [public](../evidence/three-graph-elder/opportunity/nodes-public.npz)
and [assisted](../evidence/three-graph-elder/opportunity/nodes-band.npz)
scoring contain the ordinary, dedicated and inspection-only estimates.
Earlier fits and controls are joined from their original archives.

```bash
for view in public band
do
    for s in 73 79
    do
        python -m "$tg.node_readout" "$lab/transfer" --seed "$s" --view "$view"
    done
    python -m "$tg.node_report" "$lab/transfer" --out "$out" --view "$view"
done
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest tests/test_node_readout.py
```
