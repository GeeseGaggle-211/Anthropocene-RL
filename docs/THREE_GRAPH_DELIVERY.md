# Does extra production labor deliver the order?

## Reason for the follow-up

A [crew transfer](THREE_GRAPH_CREW.md) had a different best job for
production labor with work versus cancellation in 142 of 144 held
towns. This preliminary tally was initially described as output.
`LandscapeCases.Observe` actually adds worker intervals over two
turns, including follow-up automated work. Even a positive output
indicator does not tell us whether the promised amount was produced.
This analysis was added after that tally. It uses the same alternative
work lists and the same enrollment as the [work study](THREE_GRAPH_WORK_ORDERS.md).

## Measures and checks

Replay each focal assignment with detailed native receipts, including
both fitting streams. Retain the entire settlement program. Check idle
workers, assignments, reserved crews, prices including every schedule
parameter, ordered goods and requested quantities against accepted plans.
Compare first and subsequent outcomes and execution flags against the
earlier files where available. Abort on any disagreement. Keep the
settlement's own detailed receipt separate from outcomes aggregated
over a controller's other settlements.

For each condition at the focal settlement, record total first-turn
production worker intervals, number of positive outputs, number filled,
and total delivered request equivalents. A positive output may be partial.
A filled item meets its requested quantity to the game's relative
tolerance of $10^{-9}$ (`ElderDecision.cs`, lines 205–221).
For equivalents sum $\min(1,\mathrm{output}/\mathrm{requested})$
over requested items. Use zero for an empty list. Repeat for
infrastructure alone using the game's classification
(`NeolithicProduction.IsInfrastructureGood`). Also keep separate
physical totals by good, including exports, input ceilings, requests
and production. Do not sum physical output quantities across different
goods. A filled construction order can be a fraction of a new facility.

Compare every alternative job to keeping the donor workforce in
place at **identical work and prices**. Count how often extra labor
buys any additional production, increases or reduces total fulfillment,
adds a filled request, or only changes the labor total. Show this for
the original job menus and the new held work lists, by map and towns.
Also grade the best-labor proxy as a selector of delivered work. Split
ties uniformly, including flat outcomes. Use paired openings for
averages. Report event counts as related interventions.

## Generalization test

Freeze the same three pooled encoders and the same four information
sets as the work study. Fit **additional** centered transfer predictors
for the eight first-turn measurements above using only the full and
empty lists on 73 and 79. Keep model widths, number of passes, seeds
and batching unchanged. Retain the original action decoder and the
simpler role, workload, ridge and tree comparisons. These readouts
diagnose whether the proposed change of job will produce what was
ordered. They do not change policy weights. Test on 83, including
reversed priorities and the two equal-length subsequences. Report
selection losses and number of preference reversals, especially when
the count of active jobs is unchanged. A change in total fulfillment
is one physical consequence. No interchange rate between construction,
consumption, output and population is assumed.
