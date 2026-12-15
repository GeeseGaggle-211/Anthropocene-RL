# Do the matched husbandry results survive complete food accounting?

A follow-up after inspecting the [herd](THREE_GRAPH_HERDS.md) and
[harvest](THREE_GRAPH_HARVEST.md) results. The models and the original
selections are frozen. There are two distinct sources of supervision.

* The specialized models saw the skill pairs, cattle, antelope and goats
  during fitting. They predicted the original local measure.
* The irregular market models trained on the mixed economic menus,
  without this matched curriculum. They predicted complete harvest with
  or without auxiliary source losses. Evaluate transfer as trained,
  including all simpler baselines. Their inputs still use the originally
  fitted aggregation of animal counts, including averaging rather than
  summing over multiple herds. This is an intentional stress test of
  the deployed representation.

Replay all 98,304 inspection orders and 2,048 native branches. Require
identical public records, actions and previously measured outcomes,
and reconcile each resolution's food transfers with demographic
accounts. Compare the **same** selected programs under both measures.
For each assessment include the full menu, seven food options and
three irregular programs. Measure price loss separately. Keep the
three bids equally weighted when choosing a crew, as before. Quantify
the cost of an incorrect selection, the coverage attainable by checking
three proposals and the effect on consumption and herd retention.

## Detecting a real change in opportunity cost

A high rate of correct signs can come from always preferring the same
occupation. For two jobs $i,j$ and two paired settings $a,b$, define
$d_s = y_s(i)-y_s(j)$. Require $|d_a|>1$, $|d_b|>1$ and $d_a d_b<0$.
Credit a predictor only when it gives **both** directions correctly.
A tied forecast fails this check. Also count false reversals and
average missed food in the full set of paired decisions. Repeated
variants of one physical village are dependent. Report the number of
underlying starts.

Apply the following tests, first to the original target where a
preliminary inspection suggested a large effect of linking public
quantities, then to the full measure including passive aquatic
gathering. Change only the indicated setting. Keep all the other
factors and the workforce request paired.

| Change | Pairs |
|---|---|
| Field regime | Home herders against farmers, distant herders against farmers, home herders against fishers |
| Nonfarm pasture | Distant herders against home herders and against farmers |
| Dairying | Home herders against farmers and against fishers |
| Field regime or pasture | Distant herders against gatherers |

Also ask whether the actors can exploit the pasture or skill **given
what is visible**. Count complete pairs of equal public inputs and
reversals within them. A public view can disclose a different
geography without disclosing how productive an actual claim will be.
Do not use observed harvest to repair a model input.

## What changed after reconciliation

All original outcomes and public requests matched. Complete harvest
adds passive gathering and hunting where present, and excludes
slaughter and imports. The best production program averaged 634.68
food. Choosing with perfect knowledge of the old measure still left
some avoidable loss in 287 of 2,048 settings even after favorable
tie breaking. Loss exceeded 10 in 113 cases and averaged 1.30 across
all settings.

The [physical outcome table](../evidence/three-graph-elder/opportunity/herd-food.json)
shows why the chosen contrast matters. These are mean complete
harvests under the same bid lottery. Each row covers 512 settings from
32 underlying starts. The field treatment varies biomass potential,
standing edible food and their seasonal maxima in the farming
footprint. The experiment does not identify the effect of a change
in soil quality alone.

| Field and nonfarm pasture | Farm | Expand | Herd at home | Herd away | Fish | Gather |
|---|---:|---:|---:|---:|---:|---:|
| Marginal, thin | 155.63 | 155.45 | 196.13 | 191.25 | 212.40 | 204.34 |
| Marginal, rich | 155.63 | 155.45 | 196.13 | 226.17 | 212.40 | 204.34 |
| Productive, thin | 1,009.29 | 847.70 | 908.85 | 907.62 | 909.46 | 963.96 |
| Productive, rich | 1,009.29 | 847.70 | 908.85 | 907.16 | 909.46 | 963.96 |

The number of material reversals between herding away and gathering
when **fields** changed fell from 660 to 365. When only nonfarm
pasture changed the number rose from 19 to 97. Failing to account
for the three kinds of gathering changes which resource appears to
drive the choice.

## What did the model understand?

For distant herding versus farming, changing fields produced 802
reversals from 29 starts. There were 112 other decisive pairs that
retained their preferred job, and 110 with a small or zero margin on
at least one side. The first two columns score the 802 and the 112
respectively. The last two score all 1,024 pairs. Loss splits equal
predictions evenly.

| Selector | Both right on reversals | False reversals | Food missed | Error in advantage |
|---|---:|---:|---:|---:|
| Graph, ordinary head with traits | 0% | 0% | 49.83 | 83.42 |
| Graph, dedicated plain | 0% | 0% | 32.45 | 79.08 |
| Graph, dedicated with resource links | 82.7% | 60.7% | 2.22 | 31.88 |
| Graph, dedicated with traits | 88.7% | 62.1% | 1.15 | 27.97 |
| Flat, dedicated with traits | 50.9% | 57.1% | 10.99 | 53.28 |
| Combined, dedicated with traits | 69.5% | 59.4% | 4.65 | 37.10 |
| Trees | 83.3% | 82.1% | 4.26 | 54.01 |
| Exposure ridge | 85.9% | 60.7% | 1.63 | 27.69 |

Every actual reversal here favored herding on the marginal field.
A diagnostic that *knows the experimental regime* and changes its
answer every time therefore gets both signs on 100% of reversals,
wrongly changes on 100% of the stable decisive pairs, and misses only
.62 food per decision. Always farming misses 27.16 and always herding
away misses 51.57. A high reversal score alone is weak evidence.
The [intermediate yield test](THREE_GRAPH_CROSSOVER.md) replaces the
regime label with a rule using only observed fields.

When only nonfarm pasture changed, there were 32 reversals between
distant herding and farming from seven starts. None of the three
specialized models with traits or the trees predicted both signs
on any of them. Home herding versus fishing flipped with Dairying
in 60 pairs. The three trait models identified both signs in 0%,
12.5% and 4.2%. The public records differed across each such
intervention. That alone does not show the relevant economic
quantities are visible with adequate precision.

## Choosing among all 16 programs

The [paired study](THREE_GRAPH_HERDS.md) and [irregular markets](THREE_GRAPH_HARVEST.md)
supply two sets of frozen predictors. Each column below measures
loss, averaged after selection. Shortlist uses the actual best of
the three most promising programs after checking them. Bid loss
is mean missed exchange at fixed employment, with the same charge
of .75 per unit of wood. Each program can submit three prices.

| Training and selector | All jobs | Three checks | New single species | Mixtures | Three irregular jobs only | Bid loss |
|---|---:|---:|---:|---:|---:|---:|
| Paired, plain graph | 91.22 | 40.51 | 91.18 | 90.08 | 31.86 | .45 |
| Paired, graph with traits | 25.51 | 5.84 | 24.58 | 26.34 | 21.15 | .36 |
| Paired, flat with traits | 32.93 | 12.87 | 31.19 | 34.25 | 27.08 | .61 |
| Paired, combined with traits | 29.01 | 10.29 | 28.97 | 28.29 | 24.80 | .39 |
| Paired, trees | 21.51 | 3.49 | 21.79 | 20.78 | 28.33 | 1.51 |
| Paired, exposure ridge | 26.95 | 5.34 | 26.97 | 26.50 | 21.16 | .23 |
| Markets, graph with sources | 37.96 | 19.12 | 41.05 | 30.49 | 13.47 | 1.37 |
| Markets, flat with sources | 41.81 | 29.87 | 42.40 | 37.25 | 14.91 | 2.78 |
| Markets, combined with sources | 31.17 | 24.65 | 33.08 | 25.50 | 15.22 | 2.88 |
| Markets, trees | 10.26 | 3.70 | 9.73 | 9.57 | 13.31 | 2.52 |
| Markets, exposure ridge | 14.84 | 4.62 | 14.62 | 13.58 | 6.29 | .23 |

The two sets also differ in supervision and animal representation,
so differences between sets cannot be attributed to curriculum alone.
Random bidding missed 1.39. Some effective food selectors transferred
poorly to this price decision. The planner's own automation exceeded
the best offered program in 166 settings on complete production and
853 on receipts. Native in the
[reserved slot](THREE_GRAPH_PARTICIPATION.md) averaged 478.54 production, 2,112.20 from
slaughter, 485.20 consumed and 23.89 remaining animals. Its bids
and livestock policy are outside the evaluation menu.

## Reproduction

Preserve the [herd collection](THREE_GRAPH_HERDS.md) and [food
checkpoints](THREE_GRAPH_HARVEST.md) with their original archives.
The [additional archive](../evidence/three-graph-elder/opportunity/herd-food.npz)
contains all receipts, visibility checks and market selections.
The report uses the earlier herd scores directly.

```bash
mkdir -p "$lab/forage"
dotnet "$probe" --herd-food 83 32 | gzip -2 > "$lab/forage/83.jsonl.gz"
python -m anthropocene_rl.three_graph.herd_food "$lab/forage" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" RUN_HERD_FOOD_REPLAY=1 \
    python -m pytest -q tests/test_herd_food.py
```
