# Can a conditional forecast help in fresh households?

## Inspection protocol

Before reading the [conditional test](THREE_GRAPH_HERD_PRIOR.md)
tables, freeze a further diagnostic on 24 new economic starts.
Use the inspection stream 83 with 17,833,769 random draws skipped
before generating endowments, and a new proposal key. Preserve the
three ordinary regimes, all six domestic species, two mixtures, three
opening reserves and both hidden asks. Each stock sibling inherits
the same physical state and sampling key. Compare public hashes to
the earlier fitting and inspection inputs. This changes the economic
endowments and action draws within the same world generator and seed.
It does not provide independent worlds or open a new fitting stream.

Reuse all previously registered 26 direct draws, including pooled
and linked actors, the simple controls and both initializations.
Keep all mobile decisions. Use the same target grid, identical ties
and the same reference with the target unset. No change to allocation,
movement, prices or other orders in a target comparison. Resolve every
program including the original. Compare all four training conditions,
both forecast heads, direct choice, rough calculation, the original
forecast readouts and simpler controls at all three retention charges.
Verify signs, physical gaps, retention, response to stock and the cost
of replacing the rough calculation. Preserve paired draws. No fitting
or model selection on this sample.

### Check later consequences

Use the two hidden asks as before. In each of the six learned pooled
and six linked submissions per opening, continue the unchanged order,
the rough calculation, and each of the four new physical-cost and
policy choices at charge .25 for the corresponding architecture and
initialization. Include the original forecast cost readout. Retain
every selected order and every tied choice. Give each distinct
program in a tie the same weight. Also continue the unmodified
simple orders. Replay native planning in parallel. Verify the
first two resolutions match the earlier physical records before
following the succeeding four natural decisions, including daughter
camps and extinction. Record elapsed years, later population,
consumption, unmet demand, closing stock, herds and exchanges.
Measure how often a better first score coincides with fewer people
or more cumulative unmet demand later.

One opening intervention with native continuation is a test of
persistence and displacement. No learned controller acts on subsequent
turns. These comparisons preserve the existing gameplay and separate
the sensitivity checks from any long-run training objective.

## Results on the new endowments

All 72 public hashes were unique and absent from both fitting streams
and the earlier inspection. There were 1,872 original draws, including
334 without an editable economic plan. The 12,001 distinct programs
within openings included 11,778 management programs and 1,156 different
management plans after removing the animal target. We evaluated the
original, unset, and nine explicit quantities from zero to the opening
herd, rounded down to whole animals. We also kept 210 original requests
above the initial herd, including 72 at low stock. Several requests can coincide.
Ties count each distinct request once. Animals and access to water
are associated by construction outside the fusion panel. These 24
starts cannot identify independent species and habitat effects.

### When a target alone can help

The table averages over 624 low-stock draws on 24 starts, including
103 mobile orders. Each method sees the **same submissions**. Use
the opening score $0.25 H_1/H_0 - U_1/N_0$ for retained herd $H$,
first unmet food $U_1$ and opening need $N_0$ at the starting
population. Realized demand can vary during settlement. All opening
percentages use the fixed denominator. Loss compares with the highest
score in that order's target menu. The native comparison chooses its
own whole program. It has no comparable within-menu loss.

| Selection | Unmet food as % of opening need | Animals retained as % of opening | Score loss |
|---|---:|---:|---:|
| Submitted | 31.945 | 96.654 | .24313 |
| Unset | 34.245 | 100.000 | .25776 |
| Uniform among distinct requests | 12.171 | 62.215 | .13149 |
| Trees with forecast inputs | 7.009 | 81.027 | .03284 |
| Rough public calculation | 6.444 | 88.397 | .00877 |
| Graph cost correction | 6.439 | 88.928 | .00739 |
| Flat cost correction | 6.447 | 88.713 | .00800 |
| Combined cost correction | 6.436 | 89.196 | .00669 |
| Best tested score with hindsight | 6.297 | 91.313 | 0 |
| Native whole program | 3.786 | 81.442 | — |

When minimizing the food gap alone with hindsight, the gap was
**.335%** on the 521 editable orders and **36.308%** on the 103
ineligible ones. Their weighted mean was 6.273%. The difference
between this and the native planner includes movement, work, trade
and all the other decisions held fixed in these comparisons. The
planner also retained fewer animals. This panel cannot tell us how
much future mobility is worth.

### Learning what to change

The [four training conditions](THREE_GRAPH_HERD_PRIOR.md) use the
same raw actions and outcomes. The table gives score loss at .25.
The previous forecast included a different auxiliary task. Whole,
Conditional and Calculated are the matched steps up to adding the
public formula as a feature. Residual trains the difference from
that calculation and adds the prediction back before choosing.

| Encoder | Previous cost | Whole cost | Conditional cost | Calculated cost | Residual cost | Residual direct logits |
|---|---:|---:|---:|---:|---:|---:|
| Graph | .14086 | .13741 | .08050 | .03090 | .00739 | .02115 |
| Flat | .13909 | .17967 | .15643 | .05204 | .00800 | .01505 |
| Combined | .16239 | .16281 | .15654 | .02571 | .00669 | .02880 |

The large change in choice quality comes from the calculation. The
networks added a small reduction in score loss on low reserves at
.25 in both paired runs. The advantage shifts with the objective
and reserve. Numbers below are gains relative to the calculation in
thousandths of score. Each charge is a separate ranking query.

| Cost correction | Low at .05 | Low at .25 | Low at 1 | Low .25 by run 73 / 79 | All stocks at .25 |
|---|---:|---:|---:|---|---:|
| Graph | −2.692 | 1.380 | 2.923 | 1.825 / .935 | −.045 |
| Flat | −2.193 | .769 | 7.014 | .917 / .621 | −.179 |
| Combined | −3.016 | 2.078 | 10.868 | 1.178 / 2.979 | .693 |

The mean correction improved the low-stock score on 7, 7 and 8 of
the 24 starts respectively. Every correction increased loss on the 156 mixed-herd low-stock draws
at .25. All three reduced absolute error on changes in unmet meals on
the 9,326 consequential edits from unset (.0553–.0589 versus .0603)
and increased error on animal changes (.0877–.0938 versus .0867).
On the 1,296 unchanged comparisons the formula missed each change by
less than .00003 on average. Learned corrections missed by .0049–.0104
for meals and .0109–.0363 for animals. Even a model with lower choice
loss can suggest changes where there is little physical return.

### Which version of the actor issued the request?

Use the original pooled policy and the [linked ordinary decision](THREE_GRAPH_GATE_WEIGHT.md)
for the **same** 24 low-stock starts and two draws. Each column has
48 observations per row. The selector can only change the herd target.
The linked policy changes how often an economic order is made. It leaves
existing management plans unchanged on this panel.

| Encoder | Unmet % with pooled + calculation | Pooled + own cost correction | Linked + calculation | Linked + own cost correction | Mobile to managed |
|---|---:|---:|---:|---:|---:|
| Graph | 13.362 | 13.362 | 1.705 | 1.439 | 23 |
| Flat | 30.130 | 30.129 | 2.793 | 2.792 | 30 |
| Combined | 18.792 | 18.790 | 2.992 | 3.112 | 20 |

Before any target edits, the pooled and linked draws missed 24.803%
and 25.800% for graph, 41.443% and 27.582% for flat, 29.984% and
26.208% for combined. Linking alone worsened the graph result. The
calculation reduced the gap by an additional 12.654, 13.476 and
12.023 percentage points when applied to linked instead of pooled.

No orders changed back to mobile. On those 23, 30 and 20 switches
alone, the new management plan before target selection missed 27.75%,
21.85% and 29.67% respectively. The calculation cut these gaps to
1.34%, .28% and .81%. The availability of an edit and the ability to
price it are separate requirements. All these are diagnostic selections
outside the sampling distribution of the original actor. They cannot
be credited to the probabilities of the original direct actions.


### Additional analysis before opening the six-decision results

The new short-run results separate eligibility for a herd order from
the quality of the order. Use the existing continuations to check the
interaction. For each encoder, keep the same draws for the pooled and
linked actor, with and without a target selection. Include the public
calculation, the earlier estimate, all four cost heads and their direct
logits. With $Y$ a physical outcome, report

$$
[Y(\text{linked},\text{edit}) - Y(\text{linked},\text{original})]
-
[Y(\text{pooled},\text{edit}) - Y(\text{pooled},\text{original})].
$$

This measures how much extra effect the edit has under the changed
decision probabilities, including cases where neither action changes.
Validate that draws with the same underlying order have zero interaction.
Show the switch counts, averages by run and by hidden price, signs after
averaging within each start and the range on leaving out one start.
Recompute at each recorded step for each reserve. No additional fits
or choices of intervention. Interpret this as a comparison of paired
policy outputs. Switching to management changes more than one order.

## Results after six decisions

We replayed 2,136 selected programs plus the 72 native comparisons
under both supplier prices, 4,416 histories in total. Each opening
has 146 policy and run combinations. Tied and repeated orders share
the same measurements. The first two resolutions match the earlier
records. Each comparison starts with one intervention. Decision two
requests automatic economic planning for continuing eligible camps,
including after the native opening. Decisions three through six use
ordinary AI planning. The native comparison below has the same
continuation. See [the continuation](../tools/CapitalProbe/LandscapeCases.cs#L27-L42)
and [the household fixture](../tools/CapitalProbe/FoodRiskCases.cs#L98-L129).

**A large reduction in immediate shortage survived, with some shortage
displaced to later decisions.** The low-stock comparisons span 2.41
physical years on average. The following are means per draw across
24 low-reserve starts, two initializations and both hidden terms.
Missing and consumed food are cumulative physical units. People and
animals are closing counts. Percent missing divides total missing
food by the sum of consumed and missing food across trajectories.
This denominator follows the population, unlike the opening score.

| Decision one | Missing on one | Missing on two through six | Missing total | % missing | Consumed | People | Animals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 7.10 | 72.08 | 79.18 | 4.62 | 1,633.43 | 178.54 | 9.67 |
| Graph linked | 92.12 | 41.90 | 134.02 | 7.96 | 1,550.46 | 176.32 | 9.63 |
| Graph + calculation | 8.69 | 66.12 | 74.81 | 4.39 | 1,629.31 | 177.99 | 9.24 |
| Graph + residual cost | 7.98 | 65.98 | 73.96 | 4.34 | 1,630.76 | 178.05 | 9.23 |
| Flat linked | 88.89 | 41.50 | 130.39 | 7.74 | 1,554.67 | 176.39 | 9.71 |
| Flat + calculation | 10.39 | 66.29 | 76.68 | 4.50 | 1,627.21 | 177.97 | 9.18 |
| Flat + residual cost | 10.38 | 66.18 | 76.56 | 4.49 | 1,627.33 | 177.97 | 9.21 |
| Combined linked | 85.84 | 41.27 | 127.11 | 7.54 | 1,558.78 | 176.51 | 9.60 |
| Combined + calculation | 10.75 | 66.91 | 77.65 | 4.56 | 1,627.03 | 178.01 | 9.53 |
| Combined + residual cost | 11.22 | 66.29 | 77.51 | 4.55 | 1,626.88 | 178.04 | 9.17 |

Here all edits start with the corresponding linked actor's order. The
unmodified control submissions missed 142.56 units for previous,
177.21 equal, 140.39 mean, 145.52 nearest, 148.92 ridge, 152.83
interaction and 144.81 trees. These are **unedited**. The earlier
624-draw comparison holds each of their orders fixed when comparing
all target selectors.

* Residual cost raised the opening score relative to the linked draw
  on 33, 31 and 31 of 48 low-reserve draws respectively. Eight of
  the improved draws in **each** arm had more cumulative unmet need
  by six. Zero, one and one had fewer people. The public calculation
  alone produced nearly all of the mean improvement.
* The ordering by initial loss did not persist. For example the
  graph linked actor with Calculated cost missed 15.00 on the first
  turn and 69.28 in total. Its residual cost choice missed 7.98 and
  73.96. For flat these comparisons were 26.64 and 92.07 against
  10.38 and 76.56. The combined comparison was 14.41 and 79.85
  against 11.22 and 77.51.
* Across all reserve levels, native missed **35.05** compared with
  **36.27, 37.23 and 37.52** with linked + residual cost. At middle
  reserves the latter three missed 29.11–29.37 and native missed
  20.39. The low-stock result alone gives a misleading impression of
  general advantage. Native also consumed more and ended with more
  residents and animals on average across the full panel.

### How the upstream choice changed the return to an edit

The interaction below uses residual cost at low reserves. Negative
missing food is favorable. The table reports the **extra** effect
of applying the target selector to the linked proposal compared
with applying it to the pooled proposal. At the same underlying
request the effect was identical. The population gains and shortfall
reductions in this comparison came from orders that became editable.

| Encoder | Change in missing food | By run 73 / 79 | By ask .35 / 2.2 | Less / more across 24 starts | Range omitting one start | Change in people |
|---|---:|---|---|---|---|---:|
| Graph | −29.20 | −31.52 / −26.88 | −29.51 / −28.88 | 12 / 2 | −32.24 to −20.79 | +.79 |
| Flat | −30.80 | −29.33 / −32.28 | −30.88 / −30.73 | 13 / 2 | −33.95 to −22.36 | +.84 |
| Combined | −27.22 | −32.56 / −21.89 | −27.25 / −27.20 | 9 / 2 | −30.02 to −18.49 | +.72 |

The interaction with the uncorrected calculation gave −28.50, −31.09
and −27.63. The leave-one-out ranges describe dependence on individual
starts. They are not confidence intervals. No model made six
successive decisions here. See [repeated play](THREE_GRAPH_WEGO.md)
for the distinct question of sustained control.

## Reproduction

Use the fitting archives and controllers described in the [conditional
test](THREE_GRAPH_HERD_PRIOR.md#replay), the same `lab` root and a
fresh `households` subdirectory. Build the test-only CapitalProbe
using the [direct engine instructions](THREE_GRAPH_OPPORTUNITY.md#reproduction).
Set `probe` to its DLL. Write results to an output directory containing
the earlier inputs and no fresh household files.

```bash
tg=anthropocene_rl.three_graph
mkdir -p "$lab/households"
for stage in risk pressure targets
do
  python -m "$tg.household_collect" "$lab/households" "$stage" --probe "$probe"
done
python -m "$tg.household_data" "$lab/households" archive --out "$out"
python -m "$tg.household_data" "$lab/households" publish --out "$out"
python -m "$tg.household_follow" "$lab/households" --probe "$probe"
python -m "$tg.household_report" "$lab/households" --out "$out"
python -m pytest tests/test_fresh_households.py
```

Verify the [opening report](../evidence/three-graph-elder/opportunity/fresh-households.json)
from [resolved alternatives](../evidence/three-graph-elder/opportunity/fresh-households.npz)
and [frozen estimates](../evidence/three-graph-elder/opportunity/fresh-corrections.npz).
The [later measurements](../evidence/three-graph-elder/opportunity/fresh-follow.npz)
reproduce the [interaction and physical tables](../evidence/three-graph-elder/opportunity/fresh-follow.json).
