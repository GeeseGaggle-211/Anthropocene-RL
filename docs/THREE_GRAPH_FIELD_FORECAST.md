# Forecasts of the return to a change in work

## Mechanism test specified before fitting

The [crossover](THREE_GRAPH_CROSSOVER.md) compared frozen forecasters.
Here the question is whether the same public inputs can teach the
cost of moving workers from farming to herding. Keep all three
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
