# What happened after the food delivery?

## Follow-up specified after inspecting the two-decision exploratory result

The [paired price intervention](THREE_GRAPH_FOOD_RISK.md) found a
large difference in delivered food at low stocks and few differences
in consumption within two decisions. A trade can still preserve food or
animals for future use, or reduce the means to pay for other goods.
Extend the very same orders to six decisions with natural continuations.

1. Use all 48 starts and all three stock levels from the intervention.
   Couple each to both supplier choices at the opening. Use the original
   bid, withholding, the .8 bid and the 4 bid. Each price comparison fixes
   the complete non-price order. Closures here change the specified
   publication only. Neither player is required to keep it closed.
2. Retain all 12 exploration programs and the 20 ordinary draws from
   the [pooled study](THREE_GRAPH_UNION.md) per opening. This includes
   graph, flat and combined, five classifiers, previous employment and
   equal employment, each at both starts. Keep native under both asks.
   Resolve duplicates once per opening and supplier. Check equality
   with the prior resolutions through the end of decision two before
   accepting any continuation.
3. Starting with decision three, use the native planner on the actual
   world for all players. Follow the original buyer's camps, including
   daughters. Keep every subsequent endogenous trade. Record each
   settlement and cumulative consumption, shortfalls, harvest, slaughter,
   stocks, population, physical years and number of surviving animals.
   Do not repeat the opening prices, remove animals, force weather
   shocks or guarantee a shortage. Retain every opening, including
   those without a transaction or a managed economy.
4. Compare each publication to withholding at decisions two, four and
   six. Measure increases and decreases in consumption, changes in
   shortages and demography, and any difference remaining in terminal
   food and herds. Report how often a branch with matching consumption
   through the original comparison later differs. Record the first
   divergence in cumulative consumption above $10^{-5}$. Also use a
   one-unit threshold to distinguish small accounting changes from
   substantial transfers. Count pairs at the resolution level. Average
   within each opening, then across openings. Inspect individual stock
   levels, starts and controllers. Native can choose outside each menu.

These are total effects of the opening publication, with automation
responding to the different worlds it induces. Matching the first bid
does not identify which individual meal was paid for with an import.
Time covers the actual schedule in each branch. As before, these
results are dependent local inspections on 83 with no learner update
or model selection.

## Six decisions on the same orders

The [paired records](../evidence/three-graph-elder/opportunity/reserves.npz)
passed the two-decision prefix check. There were 6,300 distinct
exploratory and 7,685 distinct direct submissions across openings and
asks, after deduplication within each collection. No path ended early.
Six decisions spanned only 2.262 physical years here. A count of
decisions alone can be particularly misleading when assessing trade.

Each cell compares one initial quote with withholding at that opening.
The 5,760 direct pairs for each treatment are 48 starts × 3 reserves ×
20 controllers or replications × 2 supplier asks. They reuse openings
and include duplicate decisions across controllers. The exploratory
panel substitutes 12 programs. All subsequent action is endogenous.
Changes are cumulative per pair, except final stocks and residents.
The last two columns count changes in cumulative consumption of **more
than one food unit** in either direction at decision six.

| Opening quote | Pairs | Import change | Consumption change at 2 | At 6 | Closing stock change | More | Less |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exploratory original | 3,456 | 9.59 | <.001 | .420 | 7.39 | 63 | 24 |
| Exploratory modest | 3,456 | 18.49 | .001 | .516 | 15.25 | 72 | 32 |
| Exploratory strong | 3,456 | 20.76 | .001 | .598 | 15.47 | 100 | 43 |
| Direct original | 5,760 | 7.78 | <.001 | .413 | 5.39 | 101 | 30 |
| Direct modest | 5,760 | 14.41 | .001 | .581 | 11.50 | 110 | 54 |
| Direct strong | 5,760 | 16.97 | .001 | .670 | 12.56 | 158 | 85 |

In the direct original comparison, 1,200 pairs received food through
decision two and **none** differed by more than one unit of cumulative
consumption through then. All 131 substantial changes appeared later.
For the strong publication the consumption gain averaged .544 with
low reserves, 1.477 with middle reserves and −.011 with ample reserves.
Endogenous harvest, slaughter, later trade, demand and losses can also
change. The stock difference cannot identify which particular imports
were saved or consumed.

The direct results pool neural and simple policies. Among 576 paired
comparisons per method, the graph, flat and combined original prices
yielded 50, 32 and 50 early receipts. Their final changes in
consumption averaged .002, −.001 and .163 respectively, with 1, 0
and 3 substantial gains and no substantial losses. The tree policy
had 142 early receipts, 13 substantial gains and three losses.
A pretraining target should preserve the distinction between a quote,
possible execution, actual consideration paid, inventory, and later
consumption. This diagnostic does not identify an optimal price,
a causal value per imported unit, or a welfare function.

### Replay

Use the exact original and fresh [price panel](THREE_GRAPH_FOOD_RISK.md)
artifacts. The report requires the matching risk archives. The validation
test replays the saved arrays and checks all input hashes.

```bash
python -m anthropocene_rl.three_graph.reserve_collect "$lab/reserves" --probe "$probe"
python -m anthropocene_rl.three_graph.reserve_collect "$lab/reserves" --probe "$probe" --direct
python -m anthropocene_rl.three_graph.reserve_report "$lab/reserves" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest -q tests/test_reserves.py
```

See the [full report](../evidence/three-graph-elder/opportunity/reserves.json)
for replica and ask summaries, six-decision accounts and the time
at which the first consumption difference appeared.
