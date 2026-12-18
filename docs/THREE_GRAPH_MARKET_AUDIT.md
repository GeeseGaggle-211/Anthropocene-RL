# Fair comparisons in irregular markets

## Plan after independent review

The previous [supplier study](THREE_GRAPH_OPPORTUNITY.md) contains
two limitations worth measuring before comparing learned strategies.

**Weights in irregular menus.** Ordinary fitting observations vary
in their number of offers. In the original non-neural controls the
group mean counted proposals. The ridge slope gave each opening a
total weight of one after centering and scaling on the full list of
proposals, then separately re-estimated an intercept. A joint
least-squares solution with unpenalized intercept instead centers on
the weighted means. Preserve the archived formulas and separately fit
each simple predictor with equal total weight per opening. Fix the
original regularization and scale while changing the centering and
intercept. Test against an explicit design with intercept, including
after duplicating every proposal of one opening with its total
weight preserved.

Rescore the same unstructured Mix, Fusion and Frontier proposals and
the complete food archive. Compare changes in selected actions and
regret. Include the three reconstructed controls alongside the originals
in the repeated trading comparison. Keep the same fit streams and
inspection openings as before. This is a sensitivity test of a
baseline, with no effect on any learned checkpoint.

**Coverage of alternatives.** The original price comparison used all
dates, but tested substitute workforces on only six of 48 starts.
The deterministic schedule placed all six in expensive-first food
markets. Replay every previously chosen trajectory using the archived
orders. Check the resulting state history and all prior outcomes
before extending the statistics. At each decision resolve all 24
combinations of eight programs and three prices against the same
published counterparty action. Hold the other orders, state and random
draws fixed. Only the previously requested order advances the game.
Run each new control from its own fresh public observations.

Report losses conditional on the chosen workforce or price, split by
import good, initial price and period. For staffing compare the original
local output with complete harvest, food delivered after slaughter and
losses, and actual consumption. For trade keep the original physical
exchange measure, with one unit of received goods and a quarter unit
per farm tool produced less three quarters per unit of wood paid.
All these outcomes concern simulated alternatives. They are separate
measurement conventions and do not define game utility.

At publication three, the two histories of a given controller are
identical before the first possible price change. Measure the gap
between an oracle that knows which market will materialize and an
oracle choosing one common bid under equal odds. Calculate it for
the actual staff and, separately, across all available work programs.
This decomposes the cost of genuinely hidden terms from avoidable loss.
On later decisions the stock and receipt histories can differ.
Compare the two trajectories without treating them as identical
observations. No hidden prices or branch results enter a live choice.

## Effect of the regression correction

The 1,280 training roots varied from 19 to 26 proposals.
[Equal-decision regression](../src/anthropocene_rl/three_graph/market_weighting.py)
gave the **same top choice in every irregular menu** for both ridge
variants across the 672 inspection roots. This was true for both
training targets. No matched crew or bid choice changed on the fixed
grids for the regressions. The group means moved somewhat.

| Training target and selector | Original irregular loss | Equal opening weights | Decisions changed |
|---|---:|---:|---:|
| Local production, means | 94.04 | 93.62 | 12 |
| Local production, ridge | 57.90 | 57.90 | 0 |
| Local production, interaction ridge | 22.94 | 22.94 | 0 |
| Complete harvest, means | 98.07 | 97.54 | 42 |
| Complete harvest, ridge | 62.36 | 62.36 | 0 |
| Complete harvest, interaction ridge | 24.98 | 24.98 | 0 |

Each row uses its own stated target both for selection and for
measurement. The [table and per-panel changes](../evidence/three-graph-elder/opportunity/market-weighting.json)
can be reconstructed from the paired indices in the adjacent archive
and the [harvest data](THREE_GRAPH_HARVEST.md).
The two estimates need not agree when the number of sampled offers
varies more or depends strongly on the economic condition.

## All 48 markets

Replaying and extending the five-publication experiment gave
15,840 decisions across 3,168 trajectories. Each supports all
24 program and price combinations and native automation.
The original 30 rules reproduced their histories, including public
input hashes. The three additional controls reached the same mean
bid and staffing losses as their earlier counterparts. Each policy
encounters its own states. These are conditional opportunity costs
on those histories, with no intervention on the opponents' strategy.

**The six expensive food markets exaggerated the staffing advantage
of interaction ridge over the two models with a flat branch.** On those
six the interaction model missed 7.58 units of local production versus
17.24 for flat and 20.37 for combined, both with joint training.
On the remaining 42 the same numbers are 16.17, 11.02 and 9.29.
The graph model missed 34.14 on the six and 42.49 on the other 42.
The full ranking depends on the physical measure.

| Choice | Bid loss | Crew loss, local | Crew loss, harvest | Crew loss, eaten | Eaten | Final people | Final animals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | .600 | 88.89 | 80.43 | 20.74 | 472.19 | 168.78 | 33.44 |
| Training mean | .276 | 98.45 | 103.21 | 34.07 | 456.17 | 166.82 | 38.90 |
| Nearest | .876 | 58.78 | 60.73 | 10.97 | 480.66 | 169.62 | 32.44 |
| Ridge | .271 | 55.10 | 60.47 | 19.65 | 474.35 | 168.88 | 36.65 |
| Interaction ridge | .292 | 15.10 | 17.83 | 16.39 | 479.73 | 169.26 | 37.54 |
| Trees | .605 | 16.37 | 21.44 | 12.75 | 483.55 | 169.30 | 38.69 |
| Graph shared | .833 | 79.98 | 82.76 | 17.42 | 476.58 | 168.94 | 35.30 |
| Graph joint | .374 | 41.45 | 45.83 | 9.40 | 478.62 | 168.98 | 36.88 |
| Flat shared | .999 | 55.95 | 57.02 | 17.05 | 477.15 | 169.14 | 34.93 |
| Flat joint | .506 | 11.80 | 14.82 | 9.50 | 482.32 | 169.57 | 37.02 |
| Combined shared | .961 | 59.74 | 62.72 | 13.04 | 480.59 | 169.90 | 34.17 |
| Combined joint | .450 | 10.67 | 14.22 | 14.80 | 479.33 | 169.02 | 36.57 |
| Native, original slot | — | — | — | — | 506.63 | 179.04 | 24.44 |

All flows in this table are means per two-turn publication.
The bid column holds the chosen program fixed. Each crew comparison
holds the bid fixed and finds a separate optimum for the stated
outcome. Local excludes passive aquatic and mobile gathering, hunting
and slaughter. Harvest here includes the additional non-slaughter
sources. The last two columns give mean terminal counts.
The [ordinary player slot](THREE_GRAPH_PARTICIPATION.md) matters to
the native comparison. The original reserved slot had no native
deliveries. The audit uses that same slot for exact replay.

### First possible surprise

At publication three, the two future supplier actions have identical
public histories for each policy. Of the bid loss for the jointly
trained graph model, .107 is the advantage of knowing which response
is coming and .110 could still be recovered with a single common bid.
For flat the split is .131 and .216, for combined .081 and .237, and
for ridge .215 and .001. These values depend on the inventory and
workforce chosen by that rule. Allow all 24 alternatives and the
remaining exchange losses for a single choice are .776, .832, .855
and .920 respectively. No information about the new ask could have
made up the whole gap. On later decisions the two paths can differ
in stocks as well as trade history. The
[sequence test](THREE_GRAPH_SUPPLIER_MEMORY.md) uses a common behavior
policy to compare forecasters on the same economic states.

### Reproduction

Complete [rolling trade](THREE_GRAPH_OPPORTUNITY.md#reproduction)
and [harvest](THREE_GRAPH_HARVEST.md) first. Use the same direct probe,
public view data, output directory and Python package name. The three
commands create the weighting archive, the per-method private replays
under `$lab/prices` and the [combined archive](../evidence/three-graph-elder/opportunity/market-audit.npz).
The [tables](../evidence/three-graph-elder/opportunity/market-audit.json)
retain each fit and the other economic outcomes.

```bash
python -m "$tg.market_weighting" "$lab" --out "$out"
python -m "$tg.market_audit" "$lab" --reference "$out" --probe "$probe"
python -m "$tg.market_audit_report" "$lab" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest -q tests/test_market_audit.py
```
