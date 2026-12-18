# Can the Elder learn what a technology is worth?

## Follow-up plan

The frozen [opportunity forecasts](THREE_GRAPH_OPPORTUNITY.md) ranked
irregular plans more successfully than they predicted changes in the
economics of those plans. In particular, the models had seen weir projects
but no positive installed weir balance in their fitting inputs. The flat
summary also dropped facilities. Separate three hypotheses.

1. **Evidence**. Give each architecture the same matched variations in a
   second small supervised task. Predict outcomes and conditional changes,
   retaining the complete intervention as input. Compare a joint readout
   with and without explicit supervision on how action differences change
   when one technology or asset changes. Keep all models, fits and outcomes.
2. **Information**. Test pairs of fisheries with the same ordinary public
   observation, different physical capacities and identical programs.
   Verify equality before settlement. Report a decision bound from identical
   inputs. In a separate ablation add the coarse, visible potential-maximum
   band already available to the game's TileObservation, currently omitted
   from ElderObservation. No rollout or actor in the primary experiments sees
   that extra field. Do not export exact capacity. Compare the native one-turn
   ElderOutlook as a standalone comparator on its own horizon.
3. **Representation**. Compare the three encoders, regularized prediction,
   neighbors, a tree ensemble, assignment heuristics and interpretable
   exposure features. Keep technology, tools and operating facilities distinct
   in each representation. Test an explicit role-dependent numerical path with
   the same public measurements as the learned inputs. Treat any differences
   as diagnostics of which information survives aggregation.

Use disjoint native streams at 73 and 79 for fitting, including cattle and
goats, missing equipment and sometimes no animals. Use 83 only for
inspection. Evaluate on 48 new pairs, each in 16 skill and capital settings,
with prices crossed over four crew transfers and four irregular plans.
The supplier keeps its own initial state across twins. Report both assisted
and unassisted scores, decisions over the four transfers, and unstructured
plan choices separately. No model selection, changed reward or policy
optimization. Compare against a zero response to each intervention and
identify the part of choice regret a policy cannot remove from an aliased
input. Use the same fixed schedule and print the losses from both runs.

Cross both public projections with three treatments for each model.

* Ordinary joint losses on outcomes and centered action differences.
* The same objective plus centered effect differences over the 32 matched
  edges of each four-switch cube. Supervise the five production targets
  on those edges, scaled by training RMS with an absolute floor of 0.1 food
  and a floor of one tenth of the ordinary action scale.
* The same paired objective with a numerical path to the dedicated
  readouts. Include exposed worker effort, animals, tools, skills, visible
  field and fishing bands and installed capacity in explicit products.
  These are input features. No coefficients from the yield resolver are
  used. The separate path also means this graph treatment has a structured
  numerical input alongside learned graph embeddings.

One update consumes the same opening, all 16 variants and their 24 proposals.
Use 64 openings per fitting stream, eight passes, a fixed AdamW step size
of 0.003 and separate gradient clipping for the action encoder and readouts.
Report the shared and dedicated predictions from every fit. The two views
have the same reserved vocabulary. Only the aided view instantiates the
additional field. Measure both fuel for local production and the
opportunity cost of publishing exchange terms, holding the job constant.

## Frozen representation audit planned after the first comparison

The graph head showed little reaction to visible technology changes. The
typical absolute difference between its centered action scores over lake
pairs was below 0.001 food even with the broad capacity cue. Check where
the skill or capacity information becomes hard to read out. Keep every
aided fit, both initializations and the complete four-switch design. Add
untrained references from the same initializations. Fit only linear
readouts on the original training set. No changes to model weights.

Read out the four binary facts and visible seasonal band from the exact
public scalars, initial and final embeddings of the relevant nodes,
the pooled representation before conditioning the state, recurrent
summary, compressed state and the action vectors for a fixed crew
contrast. Include the flat path where applicable. Report held decoding
accuracy for the balanced binary facts and band error. Measure the
actual sensitivity of each representation to matched interventions and
verify that these are the same weights used in the main comparison.
A fact that can be read off its own node may be lost in pooling. A
decodable fact may still be ignored by a decision. Failing to decode it
linearly cannot establish total information loss.

## What the matched worlds establish

[The native generator](../tools/CapitalProbe/SkillTransfer.cs) produced
49,152 fit programs and 36,864 inspection programs. Each crossed eight
workforce and production plans with three offers. Four plans move a
common block of farmers between farming, herding, fishing and gathering.
Four contain independently drawn combinations of work. Vary Dairying,
Netmaking, an existing weir with capacity 0.9 and Plough. The third switch
is [an installed facility](../tools/CapitalProbe/SkillPairs.cs), distinct
from the ability to build it. Construction cost and the process of learning
the technology are outside this contrast.

On inspection each small lake has a large companion. Change the opening
biomass and all four seasonal maxima together, drawing from [105,160)
and [650,1300) respectively. An earlier generation trial starting at 60
failed the public-equality check on the fourth opening due to a visible
productivity difference. Discard that pilot and regenerate **all** pairs.
No pair in the reported comparison failed. Observation, action tokens
and rough production outlook match byte for byte, including the public
candidates and their ordering. The outcome checks cover 48 pairs times
16 settings. This is a constructed information test. It gives no estimate
of how often the game generates these twins.

For one town let $Y_{za}$ be local land, animal product and fishing
food over two decisions with water state $z$ and crew $a$, averaged over
the three offers. The best possible common choice on the pair loses at least

$$
L = \\tfrac{1}{2}\\sum_{z}\\max_a Y_{za}
  - \\max_a \\tfrac{1}{2}\\sum_z Y_{za}.
$$

The bound also applies to randomized choices independent of $z$.
A public observer could be told the entire pair and still incur it. It
could avoid this particular bound with prior measurements. **421 of
768 pairs** conflict. The mean loss is 14.13 food, 25.78 when the best
actions conflict. Choosing uniformly costs 187.36. Native produces
481.62 on average in this constructed test, versus a menu ceiling of
802.69. Native beats that ceiling in 101 of 1,536 states. The native
objective and this local production target differ. On the first turn
only, selecting the largest midpoint of the rough plant, animal and
aquatic production outlook loses 85.66 food against uniform 203.02.

Define $D$ as the change induced by one switch in the food advantage
of that activity over keeping the crew farming. For Plough compare
farming against herding. Every edge holds the other switches, plans
and market constant. The minimum achievable common mean absolute error
on a pair is $|D_1-D_0|/2$. Count a sign reversal only when both
magnitudes exceed one food.

| Switch | Low mean $D$ | High mean $D$ | Opposite signs / material pairs | Public error floor | Predict zero |
|---|---:|---:|---:|---:|---:|
| Dairying | 21.79 | 21.79 | 0 / 296 | <.001 | 21.79 |
| Netmaking | −21.86 | +142.13 | 344 / 344 | 82.00 | 82.00 |
| Installed weir | −41.08 | +238.87 | 384 / 384 | 139.97 | 139.97 |
| Plough | .63 | .59 | 0 / 200 | .08 | 4.55 |

A negative number here says that the new capability reduced the relative
gain from adding fishers. It says nothing on its own about the absolute
value of owning a weir. Already sufficient small crews may exploit scarce
water more effectively after the improvement.

## Selection and intervention errors

The assisted input adds the visible [TileObservation potential band](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Agents.cs#L82-L87)
to the corresponding [public tile](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L156-L176)
in the diagnostic adapter. In this constructed split bands 1 and 4
distinguish the pair perfectly. No exact stock or native forecast enters
the networks. This would be an observation change for the deployed
Elder. A human decision on visibility is required. Test the obtainable
history alternative [separately](THREE_GRAPH_GROUND_MEMORY.md).

All losses here are smaller when predictions improve. The first two
columns are regret among all eight crews. The remaining columns use
the assisted view. Three checks retain the three highest ranked crews
and measure the best true outcome in that shortlist. Price fixes the
crew and compares the three offers on imports minus .75 per wood paid
plus .25 per FarmTool. It is in separate units. All neural rows use
dedicated outputs, with both fits weighted equally.

| Predictor | Current | Assisted | Three checks | Price | Dairying MAE | Netmaking MAE | Weir MAE | Plough MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean | 103.31 | 103.31 | 37.09 | .64 | 21.79 | 82.00 | 139.97 | 4.55 |
| Nearest | 76.86 | 68.43 | 18.35 | 1.31 | 15.17 | 83.34 | 137.20 | 6.32 |
| Ridge | 91.76 | 86.25 | 25.42 | .62 | 21.79 | 82.00 | 139.97 | 4.55 |
| Interaction ridge | 67.95 | 52.93 | 4.40 | .63 | 18.22 | 83.52 | 139.97 | 5.53 |
| Trees | 24.10 | 18.44 | .91 | .64 | 15.78 | 75.07 | 112.07 | 5.25 |
| Exposure ridge | 37.92 | 13.99 | 1.95 | .62 | 4.80 | 40.90 | 55.87 | 4.94 |
| Graph ordinary | 37.82 | 34.86 | 6.98 | 1.34 | 21.79 | 82.00 | 139.97 | 4.55 |
| Flat ordinary | 35.54 | 25.20 | 2.25 | 1.26 | 15.87 | 85.28 | 142.01 | 8.05 |
| Combined ordinary | 30.32 | 23.39 | 3.24 | 1.33 | 14.23 | 90.53 | 156.22 | 5.94 |
| Graph paired | 38.96 | 38.52 | 9.01 | 1.34 | 21.79 | 82.00 | 139.97 | 4.55 |
| Flat paired | 36.77 | 30.16 | 4.63 | 1.22 | 11.12 | 69.11 | 109.01 | 5.70 |
| Combined paired | 33.44 | 31.61 | 3.50 | 1.34 | 10.32 | 84.39 | 138.79 | 4.74 |
| Graph with explicit products | 36.79 | 11.96 | 1.42 | 1.34 | 4.16 | 47.43 | 60.15 | 5.65 |
| Flat with explicit products | 31.52 | 12.00 | 1.11 | 1.26 | 3.59 | 40.91 | 59.00 | 4.65 |
| Combined with explicit products | 27.52 | 11.15 | 1.43 | 1.33 | 4.93 | 43.24 | 58.29 | 5.29 |

On the current interface the typed path also improved Dairying error
to 4.15, 4.49 and 3.89. The assisted explicit ridge recognized the
direction of Netmaking and weir effects on 99.4% and 96.9% of material
edges. The corresponding graph percentages were 86.2% and 82.0% with
explicit products. A low total choice error does not identify how the
model reached the decision. Every assisted model had trouble improving
on zero for Plough. The price head continues to need a simple linear
comparison. Its absolute error on this restricted market can move
independently of staffing accuracy.

## Which public measurements remain readable?

The [frozen checks](../evidence/three-graph-elder/opportunity/representations.json)
fit a ridge map from each layer to public facts on the training
examples, then report held performance. The last column measures RMS
response to a lake swap divided by RMS natural variation across states.
Below are ordinary assisted fits, averaged after scoring.

| Readout location | Dairying accuracy | Netmaking | Installed weir | Plough | Band MAE | Band sensitivity |
|---|---:|---:|---:|---:|---:|---:|
| Graph initial nodes | 1.00 | 1.00 | 1.00 | 1.00 | .079 | .275 |
| Graph final nodes | 1.00 | 1.00 | 1.00 | 1.00 | .828 | .000201 |
| Graph pooled | .85 | .88 | 1.00 | .78 | .848 | .000609 |
| Graph compressed | .50 | .50 | 1.00 | .51 | 1.500 | .000019 |
| Graph action scores | .50 | .50 | .52 | .50 | 1.570 | .000002 |
| Flat compressed | .97 | .84 | .91 | .98 | .891 | .639 |
| Combined compressed | 1.00 | .94 | .99 | 1.00 | .804 | .586 |

An absent weir has an absent node and a zero placeholder at that readout.
For the other skills the drop between individual nodes and compressed
state makes pooling and supervision worth testing. For the water band
the decline starts during message passing. Accuracy close to chance
cannot rule out nonlinear representations. The [next comparison](THREE_GRAPH_COMPRESSION.md)
tests learned interactions and auxiliary fact recovery.

## Reproduction

Use the [setup](THREE_GRAPH_OPPORTUNITY.md#reproduction) and a new
directory for each run. The [current](../evidence/three-graph-elder/opportunity/transfer-public.json)
and [assisted](../evidence/three-graph-elder/opportunity/transfer-band.json)
reports include every fit and the shared forecasts. Their adjacent
numerical archives retain the physical panels, scores and decisions.

```bash
mkdir -p "$lab/transfer"
for s in 73 79 83
do
    n=64
    if [ "$s" = 83 ]
    then
        n=48
    fi
    dotnet "$probe" --transfer "$s" "$n" > "$lab/transfer/$s.jsonl"
done
for s in 73 79
do
    python -m "$tg.transfer_probe" "$lab/transfer" --seed "$s"
done
python -m "$tg.transfer_report" controls "$lab/transfer"
python -m "$tg.transfer_report" report "$lab/transfer" --out "$out"
python -m "$tg.representation_probe" "$lab/transfer" --out "$out"
RUN_TRANSFER_REPLAY=1 ANTHROPOCENE_CAPITAL_PROBE="$probe" \
    python -m pytest tests/test_transfer_probe.py
```
