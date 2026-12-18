# When every town chooses repeatedly

## Protocol before settlement

The [direct-order study](THREE_GRAPH_PROPOSALS.md) intervened on one
owner and then handed the next economy back to automation. That can hide
a weakness in repeated planning. Can policies feed themselves and trade
when the other towns are making learned decisions too?

Use the actual DecisionHost session inside the laboratory executable at
the [direct engine revision](THREE_GRAPH_LANDSCAPE.md). Take additional
snapshots at 6, 21 and 51 completed turns on each of the three generated
inspection maps. These ages are outside the single-intervention panel
but share world seed 83 and historical paths. At each start play six
turns with every living player controlled by the same rule. Reassign
that rule to all newly active owners, including daughters. Keep all
deaths and all physical consequences. Compare against all native
players over identical opening saves and horizons.

* Each policy sees the owner view only. Submit every decision jointly
  before any owner observes settlement. Act on the next actual state.
  Preserve the earlier per-decision inference semantics. No additional
  neural memory across turns, no access to competitors' drafts, no
  posttraining, no native reranking and no reward calculation.
* Play single drafts from the six conditional actors and six simpler
  controls with the same two owner noise streams. Also score a common
  menu per player with the original six shared and joint forecasters
  and five simple controls. Keep the original proposal generation for
  the menu. Deduplicate exact requests. Rank by predicted two-turn food
  and execute just the first turn before observing the next decision.
  A forecast trained with an automatic continuation is being tested
  under a change of continuation and a change of opponents.
* Check legal owner coverage, all accepted labor and the absence of
  automated work for direct players. Compare full checkpoint accounting
  only after the rollout. Retain the time, shape, failures, population,
  parties, food, shortfalls, births, deaths, trade, herding, fishing,
  manufacturing, agriculture, technology and fission outcomes.
  Do not substitute a successful order for a failed one. A technical
  failure is separate from a settlement dying. Initial conditions are
  the unit of comparison. The seven systems and all their variants have
  far fewer independent worlds than decisions.
* Use population, survival, realized economic activity and demand coverage
  together. These global effects include the response of every neighbor
  and are unsuitable for identifying the unilateral value of one action.

## Repeated deployment results

**There was a large performance gap before any policy training.**
None of the 369 non-native deployments finished with more people
than the corresponding native world. This includes the simple
controls. A low opportunity-cost error in a two-decision test was
insufficient to keep the population growing as it did under the
automatic planner. Giving the full economy to one trained policy
everywhere also changes what its neighbors do.

All 378 deployments completed, with 2,268 joint resolutions and 59,128
owner decisions. Manual play covered 57,936 of those decisions and
submitted 19,433 economic plans. A mobile party can require a decision
without an economic plan. The selectors scored 272,276 programs.
Count nine starts on three inspection worlds. Dates on a given world
share a history. Native trajectories spanned 119.47, 103.08 and 79.35
physical years on average from the three starting dates. Mean native
duration was 100.63 years. Actual elapsed time varies by trajectory.

Compute the following ratios in each world and start, then average.
Opening and native each use their own denominator. Dividing two means
in the table will not reconstruct the matched native ratio. Need met
is one minus accumulated missing consumption over accumulated required
food. Away is the closing share of inhabitants in mobile parties.
Trading counts exchanges over all six resolutions of the whole world.

| Policy | End / opening | End / native | Need met | Away | Trades |
|---|---:|---:|---:|---:|---:|
| Native | 2.015 | 1.000 | .823 | .006 | 2.1 |
| One draw, training mean | .759 | .349 | .674 | .461 | 12.5 |
| Nearest | .889 | .405 | .683 | .234 | 26.8 |
| Ridge | .791 | .374 | .669 | .182 | 39.8 |
| Interaction | .849 | .393 | .665 | .205 | 36.8 |
| Trees | .918 | .409 | .677 | .263 | 14.1 |
| Prior | .337 | .146 | .583 | .175 | 70.4 |
| Graph, detached / joint | .870 / .884 | .391 / .403 | .664 / .674 | .264 / .246 | 22.5 / 22.6 |
| Flat, detached / joint | .960 / .948 | .439 / .429 | .675 / .673 | .219 / .204 | 20.6 / 22.2 |
| Combined, detached / joint | .921 / .906 | .421 / .413 | .671 / .669 | .235 / .235 | 22.4 / 18.8 |
| Menu, training mean | .644 | .346 | .688 | .210 | 40.2 |
| Menu, nearest | 1.048 | .475 | .685 | .245 | 18.6 |
| Menu, ridge | 1.107 | .509 | .699 | .189 | 36.0 |
| Menu, interaction | 1.014 | .451 | .681 | .151 | 36.4 |
| Menu, trees | 1.109 | .508 | .694 | .217 | 22.1 |
| Menu, graph shared / joint | 1.051 / 1.043 | .470 / .482 | .683 / .693 | .208 / .140 | 19.6 / 33.3 |
| Menu, flat shared / joint | 1.144 / 1.140 | .521 / .519 | .697 / .696 | .187 / .170 | 26.7 / 26.9 |
| Menu, combined shared / joint | 1.128 / 1.123 | .522 / .519 | .697 / .697 | .208 / .175 | 26.9 / 27.9 |

For a single draft, allowing the contrast gradient through the shared
features changed final population relative to native by +1.16, −1.00
and −.76 percentage points for graph, flat and combined. The graph
change was positive at five starts and negative at four. The menu
comparison changes which forecast drives selection as well. Keeping
those two questions separate matters.

### What was missing

* The difference was present at the first decision. Mean population
  relative to the opening was 1.093 for native and .985, .961 and .974
  for the three joint direct actors. Across the six turns their death
  rates were 43.2, 43.5 and 43.6 per thousand person-years against 31.6
  for automation. All three models retained every original owner.
  An owner survival check alone would miss this loss.
* Fish production relative to total need was .068, .081 and .080 for
  these policies and .037 for native. The corresponding terrestrial
  shares were .579, .568 and .565 against .791. Animal products
  contributed .006 to .007 against .011. These are realized quantities
  in different worlds and do not identify the effect of a fisher.
* Native recorded a mean 179.6 production entries with positive
  infrastructure output. The three joint controllers averaged .11,
  .33 and zero. The menu equivalents averaged 1.33, .94 and .61.
  This counts positive work, including progress. A count of trades,
  skills, legal plans or even short-run food receipts alone conceals
  the difference in investment.

The [mobility test](THREE_GRAPH_MOBILITY.md) intervenes on stay and
return decisions. [Opponent replays](THREE_GRAPH_RIVALS.md) isolate
one owner, and [continuity](THREE_GRAPH_CONTINUITY.md) varies the work
program and the physical quantity being forecast. The
[workforce study](THREE_GRAPH_WORKFORCE_PRIOR.md) tests different labor
locations in the decoder. Use those comparisons to distinguish action
support, supervisor and continuation failures from encoder failures.
None is a PPO or posttraining comparison.

### Replay

Use the original [direct proposal](THREE_GRAPH_PROPOSALS.md) and
[map forecasts](THREE_GRAPH_LANDSCAPE.md) under `$lab/live`. Keep a
single build of the direct diagnostic executable throughout checkpoint
generation, restoration, play and accounting. The session checks its
build identity. A fresh reproduction can have a different build ID.
Use an empty output directory for new archives. Keep the same
`$tg`, `$lab`, `$out` and `$probe` as in the earlier studies.

```bash
mkdir -p "$lab/wego"
for m in Continents Pangaea Archipelagos
do
    dotnet "$probe" --wego "$m" 6,21,51 > "$lab/wego/$m.jsonl"
done
python -m "$tg.wego_probe" "$lab/wego" --probe "$probe"
python -m "$tg.wego_report" "$lab/wego" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest -q tests/test_wego_probe.py
```

Recompute the [tables](../evidence/three-graph-elder/opportunity/wego.json)
from the [step archive](../evidence/three-graph-elder/opportunity/wego.json.gz)
without opening a simulator session using the last test of
[test_wego_probe.py](../tests/test_wego_probe.py).
