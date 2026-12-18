# Forecasts of the return to a change in work

## Mechanism test specified before fitting

The [crossover](THREE_GRAPH_CROSSOVER.md) compared frozen forecasters.
Here the question is whether the same public inputs can teach the
cost of replacing local farming with herding on a distant pasture.
This changes both staffing and the claim. Keep all three
representations, trade heads, simple controls, frozen rules and the
earlier estimates. No policy promotion or selection. This diagnostic
reuses an inspected grid, so it is exploratory.

1. Measure the contribution of the two visible field signals to
   distinguishing otherwise identical offers. Group the complete public
   decision and offers also after masking the edible band, the productivity
   band, or both on visible cultivated tiles. Masking changes the information
   bound only. Separately measure how the **original** forecasts respond to
   pairs differing in exactly one such input. Report the magnitude of the
   change in expected herding advantage, whether its sign crosses zero
   when the real advantage crosses, and false switches.
2. On each of the 64 fit openings for each of 73 and 79, generate a sister
   by moving the existing log-uniform draw half a cycle on the same physical
   range [1, 750]. Leave food at 5% of potential and retain every other draw,
   field intensity, equipment, species, technology and offer. Cross the
   same three species panels and two Dairying states. Reconcile the unchanged
   half against the original fit fixtures. Keep **both** halves for every fit.
3. Obtain the ordinary public one-turn material forecasts for each of the
   48 actual orders from a detached snapshot before resolution. Use the
   same query for the 83 cases and join by the full observation and bids.
   Reuse the earlier physical labels there. Check that equal public queries
   return equal forecasts. These coarse bands do not entail realized
   yields, a simulated branch, other players' decisions or a value estimate.
   Do not feed land potential, group identity, root, regime, random seed,
   supplier ask or realized prices into a predictor.
4. Compare ordinary frozen herd state and program representations, a
   direct summary of visible land and work, the public projection bands,
   and both additions together. Use matched widths, fixed initialization
   within an encoder and equal training budgets. Predict outcomes for the
   entire menu with a separate estimate of relative production. Compare
   supervision within openings with the additional loss on **changes of
   the opportunity cost** across sisters. Measure the information and
   bias of the uncalibrated public outlook separately. Include constant,
   linear, neighbor and tree controls. The question concerns additional
   state visibility and the supervised readout, leaving the original
   representation training intact.
5. Score against the same one-unit margins, full bid-averaged 16-way menu,
   three bids per job, and physical and trade measures as in the crossover.
   Measure realized meals, shortfalls, live animals and slaughter separately.
   Credit a correct switch only when both directions are correct. Include
   estimates by start and both optimizer initializations. This tests the
   response to a controlled change in agricultural productivity. It cannot
   by itself show that the Elder can propose the orders or sustain the
   village over time.

The supervised target is two turns of gross harvest less slaughter.
The deployed control remains direct labor allocation. This objective
is a diagnostic, with no change to the game, actor or reward.

## Information and response in the frozen models

The [equivalence classes](../evidence/three-graph-elder/opportunity/field-visibility.npz)
and [paired response table](../evidence/three-graph-elder/opportunity/field-visibility.json)
use all 2,048 cases. The minimum loss is an empirical lower bound for
one answer per equivalence class with this sampling distribution. It
assumes an oracle knows the mean outcome of each choice in that class.

| Visible cultivated-tile measurements removed | Distinct complete queries | Minimum pair loss | Minimum menu loss |
|---|---:|---:|---:|
| None | 872 | 0.005 | 0.083 |
| Edible stock band | 872 | 0.005 | 0.083 |
| Productivity band | 384 | 2.543 | 2.723 |
| Both | 128 | 9.716 | 10.704 |

Productivity alone distinguished 976 adjacent pairs. Of these, 124
switched and 750 kept their preferred job by margins above one unit.
The other visible switches involved both measurements (54). Six were
indistinguishable. No change in any other field or offer was needed.
This is specific to a fixture that sets edible food to 5% of potential.

On the 124 productivity-only switches the mean absolute change in
distant-herd advantage was **55.13**. On the same pairs we measured
the absolute change in each frozen forecast. Correct means both signs
are right. The last column counts reversals on the 750 stable pairs.

| Frozen predictor | Predicted magnitude | Correct | False switch |
|---|---:|---:|---:|
| Herd graph, traits and relative head | 30.29 | 4.0% | 15.6% |
| Herd flat, same condition | 19.49 | 13.7% | 12.8% |
| Herd combined, same condition | 20.13 | 12.1% | 14.9% |
| Herd trees | 6.33 | 4.8% | 5.6% |
| Market trees | 13.11 | 17.7% | 6.9% |
| Market graph, sum of relative sources | 11.27 | 11.3% | 6.4% |
| Market flat, same condition | 7.80 | 13.7% | 5.6% |
| Market combined, same condition | 22.24 | 18.5% | 11.1% |
| Market flat, aggregate shared | 12.22 | 29.0% | 8.9% |

The original herd graph changed its prediction by over one unit for
every productivity-only pair. It frequently changed its estimate by
the wrong amount or crossed at the wrong place. The herd target also
omitted some food sources. Changing the target, the forecast inputs
and the contrast supervision are separate interventions below.

## Interpretation checks before fitting the full panels

The frozen representation comes from the encoder of the original
traits checkpoint. Its explicit species and numerical inputs reached
the old opportunity readout **after** the encoder. They are absent
in the new plain mode. The direct ledger restores numerical traits,
equipment, activity fractions, technology and summarized terrain,
plus the distribution of observed productivity and food and its
interactions with staffing. On independent review, add a fifth
matched mode, `summary`, that restores those same named values
and work shares while omitting only the histogram and its products.
That comparison separates this addition from the rest of the bundle.
Do not interpret the gap between plain and ledger as purely due to
field measurements.

The native outlook approximates plant extraction, animal products and
active fishing. Compare it both to the corresponding first-turn sum
and to the broader harvest objective that includes hunting, foraging,
lake and marine gathering. The latter includes a difference in the
definition of the target. Report first-turn and cumulative two-turn
outcomes separately.

The registered pair also requests 80% away with paid access allowed
and a ceiling of .5 food per forage. Separate that choice from the
change of labor. Report two further contrasts after independent
review, farming versus herding with both at home and with both using
that same destination. Reuse the frozen estimates without refitting.
Check the action vectors for matching non-labor fields across bids.

## Results on the field grid

**Giving the readout field band counts and their products with
staffing helped all three encoders.** The effect
was clearer than the effect of providing the game's outlook. Both
initializations improved in all three arms. This is a result about
**choosing between two submitted orders**. Predicting the entire
menu or submitting a workforce are separate tests.

The fitting set contained 1,536 openings. The 2,048 inspection
states came from 32 economic starts and contained 872 distinct public
inputs. Every repeated public input had the same projected quantities
and the same predictions. There were 184 actual switches, all from
herding to farming as fields improved. For 1,426 other adjacent
comparisons with at least one unit of advantage on both sides the
preferred job stayed the same. Count either error in direction as
a missed switch and include the 182 near ties in losses. The public
ambiguity bound for the two jobs was .0048 food per state.

The following losses are **two-turn complete harvest missed, excluding slaughter**, averaged
over all states and three bids. Lower is better. The paired loss
also teaches the change in the relative forecast across two otherwise
matched fitting openings. Plain uses the frozen features. Summary
restores direct numbers including technology, staffing, species,
equipment and mean terrain. Fields adds 10 marginal and 25 joint
public band counts plus their 50 marginal-by-labor products. Outlook
alone adds public projections to plain. Both adds them to Fields.
These are width-matched neural comparisons. Trees also use a tabular
state and action representation.

The counts and products are a change in representation. In a check
of the stored compact inputs, grouping by the two field means alone
left more than one possible histogram for only 12 of 768, 18 of 768
and 80 of 872 distinct inputs at 73, 79 and 83 respectively. Adding
the biomass and cultivation means resolved every fitting example.
These results cannot isolate the effect of field heterogeneity from
binning and arithmetic. See the [uneven field test](THREE_GRAPH_UNEVEN_FIELDS.md).

| Paired relative head | Plain | Summary | Fields | Outlook alone | Both | Fields at 73 / 79 |
|---|---:|---:|---:|---:|---:|---:|
| Graph | 21.63 | 6.40 | 1.77 | 10.16 | 2.30 | 1.79 / 1.75 |
| Flat | 8.42 | 6.84 | 2.77 | 7.29 | 3.13 | 3.04 / 2.50 |
| Combined | 11.35 | 6.03 | 2.64 | 7.91 | 2.47 | 3.03 / 2.26 |
| Trees, centered outcomes | 2.41 | 2.88 | 2.87 | 4.80 | 3.98 | — |

With Fields, leaving out the matched change loss gave 2.27, 3.92
and 4.95. Pairing lowered average loss for both starts in each arm.
The average hides differences between economic situations. For
graph the pairing helped 10 and 12 of 32 starts and hurt 8 and 9.
For flat it helped 13 and 19 and hurt 7 and 6. For combined it
helped 20 and 17 and hurt 8 and 7. Ranking the **absolute** forecasts
of those same paired models cost 4.21, 4.93 and 4.22. Using the
relative head on first-turn harvest alone cost 2.84, 3.83 and 3.23.

| Selector | Correct switch | False switch | Correct among 124 productivity-only switches | Both at home | Both away | Whole menu loss | Bid loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph, paired Fields | 38.0% | 9.2% | 25.8% | 38.7% | 39.8% | 34.05 | 1.07 |
| Flat, paired Fields | 34.8% | 10.6% | 23.4% | 37.1% | 37.6% | 23.03 | 1.15 |
| Combined, paired Fields | 33.7% | 9.7% | 21.8% | 34.9% | 30.6% | 19.51 | 1.11 |
| Plain trees | 42.4% | 10.1% | 21.0% | 40.9% | 44.1% | 21.08 | 1.00 |
| Nearest, both | 25.0% | 15.4% | 12.9% | 25.8% | 35.5% | 54.85 | 1.39 |
| Ridge, both | 21.7% | 14.0% | 27.4% | 20.4% | 20.4% | 77.29 | .23 |
| Interaction ridge, both | 23.9% | 12.5% | 30.6% | 28.0% | 28.0% | 48.76 | .43 |
| Sum of projected source midpoints | 9.8% | 4.3% | 0% | 9.7% | 9.7% | 33.17 | .93 |

The home and away columns give the fraction of true switches recovered
when both plans have the same pasture claim. Thus the response survives
holding destination fixed. The first three numeric columns keep the original
joint change in staff and pasture. The loss from Summary to Fields
also fell at fixed destination in both fits of each model. With both
at home it went from 5.96 to 1.97 for graph, 7.37 to 3.06 for flat
and 6.63 to 3.23 for combined. With both away the changes were
6.48 to 1.64, 6.80 to 3.02 and 5.79 to 2.80.
At the two closely contested field
levels 240 and 330 the graph lost 3.32 and 7.98, flat 7.15 and 8.09,
combined 7.98 and 6.14. Even with this signal, **most actual reversals
remain missed**. Missing a small gain and choosing a much worse job
have the same effect on the count and different effects on food loss.

### What the preview got wrong

The public midpoint gave 216.1 food vs 244.9 measured from the
three corresponding sources on the first turn. Mean absolute error
was 65.2. Including hunting, foraging and passive gathering raised
the measured harvest to 257.9 and the error to 71.7. Across the 48
orders the total projection stayed constant in 312 states where
actual harvest varied by more than one unit. Plant output was
constant in the projection despite variation in 768, animal output
in 64 and active fishing in 40. A large error in the total is
compatible with useful information about a particular alternative.

Adding projections to paired Fields changed the two-job loss by
+.47 and +.59 on graph, +1.39 and −.68 on flat and −.67 and +.32
on combined. The wider 16-program menu changed the picture again.
With the outlook added the losses were 29.21, 19.77 and 22.61.
The separate bid loss uses the [earlier price comparison](THREE_GRAPH_CROSSOVER.md).
The literal projection had no price signal and took the first bid.

With paired Fields, selections across the wider menu averaged
641.9, 652.9 and 656.4 harvest and 40.7, 55.4 and 71.1 slaughter.
The respective consumption shortfalls were 3.99, 3.22 and 3.84,
with 33.8, 33.6 and 33.4 animals retained. The original slot-zero
automatic control harvested 519.65 and could not trade. In the
[ordinary player replay](THREE_GRAPH_PARTICIPATION.md#husbandry-and-field-checks)
it harvested 519.75, slaughtered 614.45, had shortfall 1.30
and retained 28.1 animals. Automation acted twice while direct orders
were followed by a common script. The harvest criterion excludes slaughter.
This different tradeoff prevents a welfare conclusion. The result
does not establish a general advantage for any model.

### Replay

Run after the [crossover](THREE_GRAPH_CROSSOVER.md) and original
herd encoders, using the learner's CapitalProbe compiled against
[the pinned simulator](https://github.com/GeeseGaggle-211/Anthropocene/commit/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2).
Use a new folder next to the live diagnostic archives.

```bash
m=anthropocene_rl.three_graph
p=artifacts/three_graph/opportunity/field
mkdir -p "$p"
for s in 73 79; do
    dotnet "$PROBE" --herd-forecast "$s" 64 | gzip > "$p/$s.gz"
done
dotnet "$PROBE" --gradient-forecast 83 32 | gzip > "$p/83.gz"
for s in 73 79 83; do
    python -m "$m.field_data" "$p" --seed "$s"
done
for s in 73 79; do
    python -m "$m.field_probe" "$p" --seed "$s"
done
python -m "$m.field_controls" "$p"
python -m "$m.field_report" "$p"
python -m pytest -q tests/test_field_forecast.py
```

The [report](../evidence/three-graph-elder/opportunity/field-forecast.json)
contains all 60 curves and both outputs per fit. The
[predictions](../evidence/three-graph-elder/opportunity/field-forecast.npz)
join by position to two checksummed, fixed inputs, the field
visibility archive and the original native grid. Replay with
`field_report.report` without refitting.
