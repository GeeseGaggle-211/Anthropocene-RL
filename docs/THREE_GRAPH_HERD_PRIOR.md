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
