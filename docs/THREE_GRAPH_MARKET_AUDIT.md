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
