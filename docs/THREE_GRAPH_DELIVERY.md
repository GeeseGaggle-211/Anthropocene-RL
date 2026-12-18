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

## Results

At 315 openings (144 towns, 171 generated map decisions) there were
4,046 requested items across the original lists and 3,071 alternative
transfers plus the original staffing. The same list could be served
very differently just by moving the crew. Each column below has its
own maximum. A single assignment need not achieve all four.

| First-turn production with the full list | Worker intervals | Positive items | Filled items | Request equivalents |
|---|---:|---:|---:|---:|
| Keep the donor | 744.01 | 2.70 | .64 | 1.20 |
| Choose most first-turn production labor | 1,367.53 | 3.68 | 1.18 | 1.92 |
| Best in each column separately | 1,367.53 | 4.16 | 1.70 | 2.38 |

Of 895 transfers that increased first-turn production labor, all
increased some output. In 70 a different good lost output. In 590
the number of filled items rose and in five it fell. Total request
equivalents rose in 887 and fell in eight. All eight losses and
all five decreases in filled count occurred on generated maps.
Of the 1,435 transfers with more production labor **across the
owner's settlements over two decisions**, 576 had identical
first-turn output in the focal settlement. The accounting scope
and the duration both differ between those two measurements.

### Learning where the next worker helps

A reversal means the two lists have no optimal occupation in common.
The stable comparison requires at least one shared optimum and a
nonconstant result on both lists. We break ties with a common random
ordering across the pair. Reversing priority gave
85 reversals and 129 stable cases. Of the reversals, 52 were in
towns and 33 on maps. Replacing jobs gave 117 reversals and 36
stable cases. Only **two** of those reversals were on maps.

Average lost first-turn request equivalents over the paired lists
and all openings, splitting ties. Correct means choosing optimally on
both sides of a reversal. Neural values average two initializations.

| Information and predictor | Priority loss | Correct | Replaced jobs loss | Correct |
|---|---:|---:|---:|---:|
| Uniform | .924 | 0% | .591 | 0% |
| Occupation | .390 | 0% | .285 | 0% |
| Workload | .609 | 1.18% | .282 | 5.98% |
| Ridge with links | .323 | 4.71% | .244 | 9.40% |
| Trees with links | .239 | 1.18% | .149 | 27.35% |
| Graph, order | .266 | 0% | .242 | .43% |
| Graph, occupation links | .265 | 2.35% | .134 | 21.79% |
| Flat, order | .283 | .59% | .247 | 5.98% |
| Flat, occupation links | .308 | .59% | .160 | 20.94% |
| Combined, order | .320 | 1.18% | .235 | 5.13% |
| Combined, occupation links | .288 | 1.76% | .172 | 13.68% |

Averaging the links across occupations raised the replacement
losses to .234, .230 and .232. The links help distinguish different
workloads. The three local predictors still made costly switches on
17.1%, 15.1% and 20.2% of stable priority comparisons. The problem
includes switching at the wrong time. The [next test](THREE_GRAPH_WORK_OUTLOOK.md)
separates public production estimates from practice at reprioritizing.

See the [report](../evidence/three-graph-elder/opportunity/delivery.json)
for each type of order, map and measurement and the [arrays](../evidence/three-graph-elder/opportunity/delivery.npz)
for the detailed receipts and predictions. A transfer to maximize
delivery assumes each requested item has unit importance. The
choice may be costly in lost food, population or other work.

## Replay

Run the work and crew collectors and work encodings first. Use
`--supplies` on all the held maps in the work archive. With a fresh
delivery directory create the detailed replicas and fit the heads.

```bash
p=artifacts/three_graph/opportunity/delivery
m=anthropocene_rl.three_graph
mkdir -p "$p"
python -m "$m.crew_collect" "$p" --split fit --supplies --probe "$PROBE"
python -m "$m.work_order_collect" "$p" --shapes Towns --supplies --probe "$PROBE"
python -m "$m.delivery_data" "$p"
python -m "$m.delivery_data" "$p" --held
for s in 73 79; do
    python -m "$m.delivery_report" "$p" --seed "$s"
done
python -m "$m.delivery_report" "$p"
python -m pytest -q tests/test_delivery.py
```
