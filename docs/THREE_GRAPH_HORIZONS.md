# Does today's best order still look good in six years?

## Protocol before the longer native runs

The [matched herds](THREE_GRAPH_HERDS.md) exposed the immediate return
to redirecting farmers to herding. Two turns are a poor test of building
a weir, keeping breeding stock or acquiring draft animals. Test how the
value of **one identical opening order** changes with the follow-up
strategy and the time at which we measure it.

Use the same direct engine as the paired herd study. Use a river-mouth
fishery, variable fields and pasture, an available Fish Weirs order,
variable Netmaking and Dairying, and a second town supplying cattle
and either food or cloth in exchange for food or wood respectively.
Fix the partner's strategy within each counterfactual set. Preserve
simultaneous decisions and price settlement. The player has no access
to the supplier's new prices or orders before submitting its own.

* Aim for 48 varied starts in each of the two fitting streams and
  32 other starts on 83. Use the same three familiar species in fit,
  then include unfamiliar and mixed herds at inspection. Keep the
  original range shifts in crews, bids and land conditions. Include
  alternatives that differ only in cattle purchase, use of traction,
  breeding, sale, culling, destination or field expansion. Compare
  employment of an identical crew in cultivation, fishing, herding and
  gathering. Add a builder intervention that distinguishes reallocating
  labor from issuing an actual weir order. Keep irregular production
  alternatives and multiple prices per program.
* After the first turn run each alternative with two distinct
  continuations. One relies on land and animal husbandry. The other
  uses more fishing. They are prescribed fractions of the actual
  remaining workforce, independent of what the forecaster prefers.
  Both can use traction and continue making tools. No further cattle
  purchases or intentional culls. The initial price has time to clear.
  The two continuations differ in the crews they send and therefore
  can incur different opportunity costs. Treat the intended future
  policy as a query parameter. Only its stated rule is known. Realized
  staffing, practice, acquisitions and future population are withheld.
* Record cumulative quantities after one and two decisions and at
  1,092 and 2,184 physical days. A 91-day decision gives 24
  interventions to the endpoint and a 182-day decision gives 12.
  Only the first is chosen. Inspect non-slaughter harvest from every
  source, actual food receipts, consumption, remaining population and
  animals, imports, payment and missing food separately. Preserve any
  extinction with zero further production. Compare native first moves
  with the same continuation separately from unbroken automation.
  This controlled comparison disables migration and fission as in the
  original fixture. The [simultaneous map trials](THREE_GRAPH_WEGO.md)
  address those mechanics.
* First test delayed returns of the original **frozen** herd and food
  predictors without additional training. Then test whether supervised
  forecasts conditioned on the intended follow-up strategy help across
  unfamiliar bundles and animals. Keep all three models, absolute and
  dedicated outputs, trade, and the simple controls. Compare with
  withholding the planned continuation and with separate public
  resource and intervention terms. Optimize no single scalar welfare
  function. Report when a constant order would have sufficed, when
  a pair actually changes sign, and the loss when a correct short
  decision becomes an expensive longer one.

This comparison measures the consequences of a first order under
specific future programs. It is separate from repeated adaptive play
and is far shorter than a study of multi-century soil formation. No
production policy, engine rules or posttraining objectives change.

## What changed over 2,184 days

**A good short-term forecast often gives the wrong investment advice.**
There were 32 held openings, each followed two ways. Of those 64
comparisons, 41 had no common winner at two turns and 2,184 days on
harvest. In 48 the best consumption choice changed. Even breaking
every early tie in favor of the final winner left average losses of
.993 harvest and 2.606 consumption per opening resident. By day 1,092
the corresponding losses fell to .063 and 1.250. These are losses
from using the wrong date with perfect hindsight at that date.

The [records](../evidence/three-graph-elder/opportunity/horizon.json)
cover 4,224 price and continuation branches at inspection, plus native
controls. Each start had the same 22 programs at three prices. The 15
short-cadence and 17 long-cadence starts have separate draws. Compare
programs after averaging over their three prices. Rank price separately
at fixed employment on the second resolution using imports minus
.75 times wood paid plus .25 times Farm Tools delivered. Price mattered
in 770 of 1,408 conditional comparisons. These are diagnostic price
weights. Animal purchases and their payments are separate outcomes.

The [follow-up rules](../tools/CapitalProbe/HorizonCases.cs#L78-L98)
assign 23% herders and 5% fishers on land, 7% herders and 51% fishers
on water. Both assign 8% carpenters, 4% gatherers, the remainder to
farmers after rounding down, permit traction, set breeding intensity
to .65 and use home pasture. The actor knows only the intended
continuation, if supplied. The partner submits the same standing
strategy, with quantities conditional on its own state. None of the
held trajectories went extinct.

### Matched economic changes

Each pair below is the mean effect under land / water follow-up,
in **total** game units, through the last date. Complete harvest
excludes slaughter and includes lake and marine gathering. People
counts are the closing population change against the same reference
order. Averages can be fractional.

| First order and reference | More harvest | More consumed | Change in people | Change in animals |
|---|---:|---:|---:|---:|
| Builders plus weir vs farmers | 252 / 227 | 152 / −2 | 2.70 / −.07 | −.01 / .02 |
| Weir vs same builders without order | 257 / 232 | 152 / −2 | 2.70 / −.07 | 0 / .02 |
| Buying cattle vs herding without purchase | 81 / 25 | −637 / −442 | −12.59 / −8.88 | 5.70 / 5.72 |
| Culling vs herding without cull | −477 / −219 | 398 / 198 | 7.51 / 2.97 | −22.41 / −22.35 |

Of 32 weir orders at the first quote, 21 produced work output.
Buying cattle added 5.79 animals at settlement for a mean payment
of 955.63 food. No cattle arrived on turn one. The net harvest
difference was still zero by turn two. More animals need not imply
more realized traction. The average change in cumulative animal-years
of traction was −2.32 / .12. Culling yielded almost 2,502 food up front
and fewer subsequent animal products. Neither buying nor culling is
uniformly good across goals. These specific payments and horizon
matter.

### Forecast accuracy at the decision

The columns show harvest missed per opening resident at day 2,184.
Short uses the same forecaster's two-turn output to choose.
Irregular compares only the seven mixed work programs. New restricts
openings to unfamiliar and mixed herds. The last column uses the
separate price comparison in exchange units. The three neural
rows per treatment average the two initializations **after** selecting.

| Selection | End | Short | Irregular | New | Bid |
|---|---:|---:|---:|---:|---:|
| Mean by role, good and price | 3.217 | 3.217 | 1.381 | 3.618 | .456 |
| Nearest | 1.702 | 1.952 | 1.473 | 1.694 | .814 |
| Ridge | 2.248 | 2.855 | 1.151 | 2.524 | .456 |
| Interaction ridge | 2.198 | 2.079 | 1.149 | 2.408 | .456 |
| Linked ridge | 1.762 | 1.756 | 1.025 | 1.642 | .456 |
| Trees | .698 | .832 | 1.297 | .782 | .749 |
| Graph, strategy withheld, cost | .829 | 1.732 | .958 | .748 | .614 |
| Flat, strategy withheld, cost | .796 | 1.385 | .758 | .873 | .879 |
| Combined, strategy withheld, cost | .725 | 1.410 | 1.006 | .669 | 1.238 |
| Graph, strategy, shared | 1.103 | 2.171 | 1.441 | 1.040 | 1.115 |
| Flat, strategy, shared | 1.337 | 2.103 | 1.350 | 1.136 | 1.639 |
| Combined, strategy, shared | .911 | 1.503 | 1.317 | .826 | 1.220 |
| Graph, strategy, cost | .829 | 1.645 | 1.026 | .748 | .649 |
| Flat, strategy, cost | .936 | 1.396 | .804 | .988 | .846 |
| Combined, strategy, cost | .763 | 1.651 | 1.051 | .730 | 1.244 |
| Graph, strategy plus links, cost | 1.007 | 1.655 | .747 | .939 | .586 |
| Flat, strategy plus links, cost | .974 | 1.524 | .830 | 1.136 | .774 |
| Combined, strategy plus links, cost | 1.094 | 1.499 | .854 | 1.023 | 1.006 |

A single fixed program chosen with hindsight across all openings missed
.913. Even a perfect forecaster with the continuation hidden must miss
.145 if the two strategies are equally likely. Of the 32 starts, 17
had different best harvest programs under the two continuations. The
dedicated cost output often improved the shared forecast's ranking.
Providing the continuation did little by itself. Links helped on the
mixed slice in several comparisons while overall regret increased.
The locked two-turn [market](THREE_GRAPH_HARVEST.md) source heads
missed 1.720 / 2.041 / 2.162 for graph / flat / combined and the
[herd](THREE_GRAPH_HERDS.md) trait heads missed 2.065 / 2.046 /
1.949. Their training distribution and forecast dates both differ.

### When the continuation changes the right answer

Use pairs with more than one unit of harvest difference on each side
and opposite signs. Of six such weir versus farmer switches, graph,
flat and combined with linked costs got both signs right on 0, 2 and
1 of 12 initialization-specific tests respectively. Trees got 0 of 6.
All four missed the final sign on the four cases where the return
reversed specifically **over time** between settlement and the last
date. For buying cattle versus keeping the same herders, seven
switches across continuations gave 9, 6 and 5 of 14 correct for the
three linked heads and 3 of 7 for trees. With only the strategy
indicator, graph got 0 of 14. The paired starts are few, and predictive
accuracy on all orders can conceal these errors.

### Where the comparison with native breaks down

The [controller audit](THREE_GRAPH_PARTICIPATION.md) found that the
reserved player cannot normally trade goods on automated decisions.
The experiment below used that player. A direct continuation can
settle its opening bid while full automation excludes the player from
barter. The policy and market access therefore vary together in that
comparison. Comparisons among proposals with the same continuation
keep settlement eligibility fixed.

Unbroken automation achieved 1.201 closing people per opening person
and 24.51 cumulative consumption per person. Even choosing the best
of the 22 orders for each of those objectives under the fixed follow-ups
gave 1.112 and 23.04. Unbroken automation exceeded both of these
price-averaged menu ceilings at every opening and follow-up. With the
same fixed continuation as the selectors, the native first action
achieved 1.116 and 22.85. Thus improving the first decision alone
cannot reproduce adaptive play on this fixture. Native also consumed
more herd capital. It ended with .083 animals per initial person,
compared with .187 under a uniform program and prescribed continuation.
These comparisons do not determine a welfare objective or an encoder.

## Reproduction

Start with the [food](THREE_GRAPH_HARVEST.md) and [herd](THREE_GRAPH_HERDS.md)
training data and checkpoints in sibling directories `harvest` and
`herds` under `$lab`. The species table comes only from the latter
fit stream. Use the same environment and compiled direct probe as in
[the main protocol](THREE_GRAPH_OPPORTUNITY.md#reproduction). Use
empty destination paths. The [archive](../evidence/three-graph-elder/opportunity/horizon.npz)
supports offline rescoring without refitting.

```bash
set -eo pipefail
tg=anthropocene_rl.three_graph
mkdir -p "$lab/horizon" "$out"
for seed in 73 79 83; do
  n=48
  if [ "$seed" = 83 ]; then n=32; fi
  dotnet "$probe" --horizon "$seed" "$n" | gzip -2 >"$lab/horizon/$seed.jsonl.gz"
done
for seed in 73 79; do
  python -m "$tg.horizon_probe" "$lab/horizon" --seed "$seed"
done
python -m "$tg.horizon_report" "$lab/horizon" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" RUN_HORIZON_REPLAY=1 \
  python -m pytest -q tests/test_horizon_probe.py
```
