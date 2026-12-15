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
herd, rounded down to whole animals. Several requests can coincide.
Ties count each distinct request once. Animals and access to water
are associated by construction outside the fusion panel. These 24
starts cannot identify independent species and habitat effects.

### When a target alone can help

The table averages over 624 low-stock draws on 24 starts, including
103 mobile orders. Each method sees the **same submissions**. Use
the opening score $0.25 H_1/H_0 - U_1/N_1$ for retained herd $H$,
unmet meals $U$ and required meals $N$. Loss compares with the highest
score in that order's target menu. The native comparison chooses its
own whole program. It has no comparable within-menu loss.

| Selection | Unmet meals as % of need | Animals retained as % of opening | Score loss |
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
| Graph | .14087 | .13741 | .08050 | .03090 | .00739 | .02115 |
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
| Combined | −3.016 | 2.079 | 10.868 | 1.178 / 2.980 | .693 |

Every correction increased loss on the 156 mixed-herd low-stock draws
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
