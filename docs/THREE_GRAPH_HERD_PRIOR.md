# Do forecasts transfer when the decision is conditional?

## Diagnostic design

The [whole-order transfer](THREE_GRAPH_TARGET_TRANSFER.md) kept every
action except the target unchanged. The original fitting objective
also compared different occupations and price schedules. A second
mismatch is that ranking the direct calculation can be much better
than using it as an input. Test these possible causes independently.
All estimates use the existing cross-fitted training signals and the
same frozen six backbones. The inspected archive was seen previously.
Results cannot select a treatment, justify scaling or decide an architecture.

Keep the same 6,912 fitting programs from streams 73 and 79. Every
program appears once per pass. Index each program by the request with
the explicit herd target removed, keeping all staffing and prices.
Use this as its public reference for every treatment. Check the reference
mapping against the physical catalog. Keep eight openings per update,
eight passes, two paired starts, the same optimizer, width and shuffle.
Use a shared target selector for each of three animal-retention charges,
a forecast of unmet need and animals retained, and a dedicated within-menu
cost readout. The choice loss always uses measured physical scores,
including for the residual model. Give equal weight to openings.
Keep quantity candidates and mobile cases unchanged during inspection.

| Training variant | Center and choose within | Extra formula input | Level and cost target |
|---|---|---|---|
| Whole | Opening | Masked | Two physical responses |
| Conditional | Identical other orders | Masked | Two physical responses |
| Calculated | Identical other orders | Yes | Two physical responses |
| Residual | Identical other orders | Yes | Difference from the formula |

In all variants the raw public bands, staffing, orders and cross-fitted hints
are visible. The formula is the existing public estimate of unmet need
after gross meat and of relative closing animals. Normalize from
fitting inputs only. For residual forecasts add the supplied estimate
back in physical units before ranking. For the centered cost head,
any intercept shared by alternatives cancels. Keep direct action
logits separate. They never receive a forced bid, herd target or
post hoc tie preference. A constant zero residual exactly recovers
the rough rule. Include its output, the original policies, ridge,
nearest, trees, mean and interaction baselines in the comparison.
Do not update the actor, choose which proposals to score using outcomes
or fit to stream 83.

## Outcomes

Check the original 144 openings and 3,744 submissions against the
previous paired resolutions, and compare within each actual program.
Use the same differences in score for charges .05, .25 and 1, first
unmet share and retained animals, realized exchanges and two-turn
effects. Track the result on the active, inactive, in-range, overshooting,
unset, mixed and extreme-reserve subsets. Show both starts, including
the sign of changes versus the rough rule. Count improvements and
damage from overriding that rule. Track the accuracy of predictions
about **changes** from the unset order in the two physical outputs.
Report numbers for identical outcomes as well as for consequential
differences. Keep the distinction between the best action using measured
returns, the best action among available interventions and an unconstrained
native policy. There is no common long-run objective under test.

## Results on the previously inspected orders

All 24 fits finished. The transfer replay matched 3,744 original
orders, 23,368 distinct management programs and their measured effects.
The latter represent 2,289 distinct management plans once the herd
target is removed. Inactive choices remain in the denominators.
The numerical comparison is to the best tested quantity for that
particular order, averaged over both hidden prices. The priority score
is minus unmet need divided by required meals plus the stated charge
times closing animals divided by opening animals.

### Separate conditioning from the arithmetic

The table reports mean loss of score at .25 across **all 1,248
low-reserve orders**. Lower is better. An unavailable edit cannot
add loss against that order's own alternatives. The earlier forecast
used a different set of auxiliary physical targets. Use Whole and
Conditional to compare the two centering and choice objectives under
otherwise matched conditions.

| Readout | Whole | Conditional | Calculated | Residual |
|---|---:|---:|---:|---:|
| Graph cost | .12638 | .09049 | .03596 | .00892 |
| Flat cost | .15360 | .13343 | .03600 | .00908 |
| Combined cost | .13168 | .12856 | .03112 | .00896 |
| Graph direct choice | .12009 | .07909 | .03329 | .02700 |
| Flat direct choice | .17088 | .17877 | .02735 | .01608 |
| Combined direct choice | .14045 | .15040 | .02666 | .04871 |

The calculation alone lost .00986. The old tree predictor lost
.02976, nearest .15254 and both ridge methods .20774. Means and
uniform choice each lost .11635. The previous graph, flat and combined
forecast cost losses were .1152, .1230 and .1393. For the new residual
heads, ranking by the predicted levels gave .00958, .00907 and .00961.
Neither a dedicated readout nor conditioning alone is sufficient.
The improvement common to all six rows occurs when exposing the
calculation. Giving the forecasts a fixed starting value helped the
physical decoders more consistently than it helped the choice loss.

| First intervention at low reserves | Missing share | Retained share | Imports | Paid wood | Two-turn missing | Two-turn animals |
|---|---:|---:|---:|---:|---:|---:|
| Original | .26155 | .94291 | 13.30 | 16.28 | 65.92 | 19.90 |
| Native planner | .00231 | .76300 | 14.05 | 19.57 | 2.51 | 16.96 |
| Rough rule | .06529 | .89159 | 7.16 | 7.76 | 16.20 | 19.32 |
| Graph residual cost | .06534 | .89556 | 7.26 | 7.96 | 16.18 | 19.36 |
| Flat residual cost | .06628 | .89865 | 7.35 | 8.09 | 16.48 | 19.41 |
| Combined residual cost | .06604 | .89822 | 7.43 | 8.16 | 16.42 | 19.39 |

The neural residual cost selectors sacrifice a small amount of
average meal coverage for slightly more retained animals. Most of
the result comes from the public formula itself. The direct residual
choice heads missed .07238, .07493 and .10682, respectively. All
the neural uses here are outside the behavior likelihood of the
original program. A deployment using a candidate choice still needs
the recorded choice distribution on that set.

### What the correction buys

Mean score differences versus the rough rule, in thousandths of
score per low-reserve draw. Positive favors the neural correction.
The percentages count where the tie-averaged score improved or
worsened at .25 using a $10^{-7}$ tolerance. Changes in tie membership
can also balance exactly.

| Cost correction | .05 | .25 | 1 | .25 at 73 / 79 | Improved | Worsened |
|---|---:|---:|---:|---|---:|---:|
| Graph | −.783 | .939 | 4.870 | 1.30 / .58 | 8.89% | 1.84% |
| Flat | −1.994 | .776 | 7.842 | 1.16 / .39 | 10.34% | 1.52% |
| Combined | −3.158 | .903 | 4.976 | 1.21 / .60 | 10.26% | 1.76% |

Over all three stock levels the .25 differences fall to .079,
.259 and .301 in the same units. On mixed herds at low stock only
flat reduced loss, from .00671 to .00656. On ample stocks the rough
rule lost zero and graph lost .00016. The rough rule lost .00298 on
orders above initial stock, .00318 within stock and .00453 on unset
orders. The three corrections lost .00204–.00291, .00253–.00260 and
.00423–.00464 respectively. These are small effects on a reused panel.

Among 21,079 distinct comparisons against a matching unset order,
18,552 changed at least one measured quantity by more than $10^{-7}$.
The formula's mean absolute errors on these changes were .06948 for
the gap and .08581 for animals. Residual cost readouts across the six
fits ranged from .05857 to .06829 and .08324 to .09121, respectively.
On the 2,527 unchanged cases the rough rule's errors were below
.00002 on both measures. Learned corrections increased them to
.00543–.01042 and .01390–.03397. This matters if another part of
the actor uses the numerical forecasts as state.

### Matched changes in access

Compare the linked gate intervention and its original actor with
the same random key and opening. Among low stocks no economic order
became mobile, and remaining in the same mode always reproduced the
same proposal. Restrict the following to changes from mobile to
management. Columns are unmet shares at .25. Only the last four
columns hold the new workforce and price decisions fixed.

| Architecture | Changes / starts represented | Mobile | New management | Prior forecast cost | Rough rule | Residual cost |
|---|---|---:|---:|---:|---:|---:|
| Graph | 54 / 38 | .2082 | .1847 | .1067 | .0152 | .0142 |
| Flat | 63 / 40 | .3214 | .1948 | .1603 | .0160 | .0192 |
| Combined | 49 / 35 | .3094 | .1897 | .1523 | .0157 | .0174 |

These pairs show what two particular policies did in the same state.
A strategy can still require moving. Keeping a settlement in place
also selects a whole staff and work program. No gate was forced and
the numbers cannot justify suppressing movement.

## Replay

After the [original transfer](THREE_GRAPH_TARGET_TRANSFER.md) use a
new `herd-prior` folder next to `targets`. Run `herd_prior_data`, then
`herd_prior_probe --seed 73` and `--seed 79`, then `herd_prior_report`
under `anthropocene_rl.three_graph`, passing the folder in all cases.
The [table](../evidence/three-graph-elder/opportunity/herd-prior.json)
records every training curve. Replay the
[effects and choices](../evidence/three-graph-elder/opportunity/herd-prior.npz)
jointly with `target-transfer.npz` using `tests/test_herd_prior.py`.
The all and low tables store three charges. Other groups present
the middle charge. The [fresh inspection](THREE_GRAPH_FRESH_HOUSEHOLDS.md)
checks the same questions with new opening draws.
