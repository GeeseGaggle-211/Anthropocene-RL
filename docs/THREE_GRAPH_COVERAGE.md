# Which parts of the game actually ran?

The [coverage ledger](../evidence/three-graph-elder/opportunity/coverage.json)
joins three separate game measurements. Keep them separate when interpreting counts.

* In [procedural openings](THREE_GRAPH_LANDSCAPE.md), each action row
  contains the raw number of offered candidates and the number of times
  the corresponding control was bound to a proposed action. The first two
  arrays cover 320 fit openings and 240 inspection openings respectively.
  The [binding logic](../src/anthropocene_rl/three_graph/landscape_data.py#L95-L303)
  resolves targets in the exact public catalog, including the actual
  route for construction. An activity such as cultivating can be derived
  from a crew and an expansion amount. Binding a row can include zero
  effort or an inactive price.
* The third array counts offers and request tokens in 1,280
  [controlled market openings](THREE_GRAPH_OPPORTUNITY.md#what-was-exercised).
  These use no separate activity token. One opening can be resolved
  many times with distinct strategies. For example the 213 available
  weir candidates produced 331 requests across alternative histories.
* In the work table, requested and positive count first-turn orders
  and local deliveries on 3,239 distinct [fresh proposals](THREE_GRAPH_PROPOSALS.md).
  See [the native audit](../tools/CapitalProbe/LandscapeAudit.cs#L22-L53).
  The last field counts two-town alternatives with positive output at
  **either** resolution, including continuation work. A positive value
  need not be a completed facility. A standing program can produce
  Farm Tools on the second turn.

## Action coverage

There were 78 semantic labels in the union of the two catalogs. There
were 77 distinct labels after combining the shared clothing price.
This counts the semantic keys in the study, including derived activities.
Neither number is the dimension of an action tensor or the size of the
continuous game.

| Public labels on the direct engine | Coverage |
|---|---|
| 7 settlement and policy | Stay, dispatch, move, manage the economy, civic focus, immigration and fission |
| 6 mobile party | Stay, move, name a herd, fish, prospect and reintegrate. The additional hunt modes occurred 304, 246 and 303 times for abstaining, named and opportunistic in the inspection menus. |
| 14 roles and 6 activities | All bound in both map splits, including expansion and administering. All 14 roles received people on at least one fresh proposal. |
| 20 production outputs | 19 requested on fresh map proposals. All 20 requested and all 20 positive at least once in controlled markets. |
| 3 expedition and 3 extraction materials | Wood, stone and clay. Delivery and local extraction occurred for each. |
| 6 domestic species | Antelope, bison, camel, cattle, goat and horse. A buy or sell setting gives consent. Actual herd changes require a separate receipt. |
| 2 resource claims | Resident fishing sites and seasonal pasture. Home shares and overuse controls travel with the economic plan. |
| 11 prices | Ten independent schedules. [Cloth and Animal Fabric](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Trade.cs#L389-L392) use the same curve. |

The ten positive work types among the fresh proposals were Animal Fabric,
Cloth, Farm Tools, Fishing Tools, Hand Tools, Herding Tools, Housing
Material, Kiln Pots, Pots and Tools. Housing assembly, civic works,
sanitation, irrigation and kilns required separate [supply and priority
tests](THREE_GRAPH_SUPPLIES.md). The generated openings lacked an order
for constructing a weir.

## Technology coverage

The [public view](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L393-L405)
includes the three basic technologies and the [two Neolithic tiers](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L47-L56).
The first two columns count mastered public entities. The next two
count newly gained skills on distinct fresh proposals and then their
common continuation. The last column counts new gains on controlled
training programs across two turns. A dash means that collector has no
separate acquisition counter for that skill.

| Skill | Fit | Inspect | First | Second | Towns |
|---|---:|---:|---:|---:|---:|
| Animal Husbandry | 109 | 75 | 55 | 117 | — |
| Cultivation | 212 | 157 | 119 | 41 | — |
| Watercraft | 94 | 89 | 90 | 94 | — |
| Toolmaking | 163 | 127 | 15 | 72 | 26 |
| Pottery | 75 | 54 | 2 | 68 | 0 |
| Weaving | 158 | 125 | 7 | 95 | 244 |
| Carpentry | 96 | 68 | 2 | 67 | 148 |
| Construction | 154 | 130 | 0 | 37 | 1,506 |
| Plough | 71 | 57 | 24 | 27 | 114 |
| Irrigation | 19 | 4 | 0 | 6 | 1,949 |
| Kiln Firing | 59 | 41 | 42 | 24 | 0 |
| Dairying | 83 | 43 | 40 | 54 | 2,306 |
| Netmaking | 50 | 61 | 3 | 14 | 412 |
| Fish Weirs | 0 | 0 | 0 | 0 | 1,503 |
| Sailing | 0 | 0 | 0 | 0 | — |

Wheel and Axle and Copper Working are listed as convergence names.
A copper equipment path exists for an already equipped society.
The direct openings provide no evidence about learning those technologies.
Sailing is registered on this branch. The [separate coastal experiment](THREE_GRAPH_LANDSCAPE.md#separate-coastal-study)
uses the other simulator to exercise active Sailing and Food Preservation.
That first trial had no second town. Subsequent [coastal markets](THREE_GRAPH_COASTAL_MARKETS.md)
add a partner and exchange wood for food or pots on the same engine.
There were 3,606 positive offshore harvests and 10,240 deliveries
among the 15,360 ordinary held alternatives. Keep both studies
separate from the direct-control engine.

Counting a technology as present does not establish that using it
helps. See the [herd interventions](THREE_GRAPH_HERDS.md) for all
six starting species and two mixtures, the [practice study](THREE_GRAPH_PRACTICE.md)
for first-turn acquisition and the [food reconciliation](THREE_GRAPH_HARVEST.md)
for the three forms of gathering. Changing the crew can alter all
three. The simulator resolves their split internally.

## Reproduce the ledger

Run the following against a clean directory containing copies of
`world.json`, `manifest.json` and `proposals.json` from the
[evidence archive](../evidence/three-graph-elder/opportunity).
The checker stops when the public catalog, price alias or receipt
accounting no longer matches the recorded scope.

```bash
python -m anthropocene_rl.three_graph.coverage --path "$directory"
python -m pytest -q tests/test_economy_coverage.py
```
