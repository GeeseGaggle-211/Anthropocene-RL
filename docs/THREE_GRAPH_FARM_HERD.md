# Farming or herding at the cultivation knee

**The graph-only model recognized feed scarcity but overvalued herding on productive fields.** A simple public five-neighbor forecast had lower overall error than any neural model in this small synthetic grid. The clearest opportunity for improvement is the information available to all three networks. Identical public field observations sometimes conceal a reversal in the best use of labor.

## What the models got right

All units below are cumulative food received over 30 years divided by the **initial** 160 residents. Error and regret are lower-is-better. Regret measures the food forgone by choosing the highest model score instead of the best of the eight simulated plans. Direction accuracy uses only differences larger than one food per initial resident in magnitude, with a predicted tie counted as a miss. That includes 1,304 of 2,240 comparisons from 80 held roots. The first plan wins score ties for regret.

| Forecast | All-pair MAE | Direction | Regret | Within one of best | MAE at knee | MAE at feed-limited knee | MAE at productive knee |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph only | 3.07 | 94.9% | 1.55 | 81.3% | 3.04 | 1.51 | 5.85 |
| Flat MLP | 2.82 | 96.2% | 0.58 | 92.5% | 2.73 | 1.91 | 3.71 |
| Combined | 2.58 | 92.6% | 0.59 | 83.8% | 2.66 | 1.68 | 3.93 |
| Five neighbors | 1.76 | 95.2% | 0.43 | 90.0% | 1.61 | 1.09 | 2.17 |
| Mean by plan | 4.39 | 86.4% | 3.31 | 63.8% | 4.33 | 2.98 | 6.95 |
| Zero difference | 5.14 | 0% | 10.94 | 13.8% | 5.03 | 3.29 | 7.81 |

There are 40 knee roots, ten in each extreme. At the feed-limited knee every neural model chose within one unit of best on all ten. On the ten most productive knee roots, using the crew to operate fields won every time. For the sign of home herding minus operating there, graph-only got 2/10 right, combined 6/10 and flat 8/10. The graph did handle herd saturation well. On all sixteen six-goat roots its error on home care versus expansion was 0.39, compared with flat's 5.40 and combined's 0.58.

**The harder comparison is extra care versus extra harvest labor.** Home herding beat repeated expansion materially on 64 roots, with 16 near-ties and zero material losses. A constant preference for herding would pass that sign test. Against operation the same herding choice won 49 times, lost 20 and nearly tied on 11. On those 69 material comparisons the graph got 78.3% right, flat 91.3%, combined 79.7% and neighbors 88.4%.

Let H denote the extra crew assigned to herding and E the same crew assigned to expansion. Define the labor and pasture interaction as

$$I=[Y(H,rich)-Y(H,bare)]-[Y(E,rich)-Y(E,bare)].$$

This subtracts the benefit of sending the original three herders to the better site. The native mean was +1.30. Graph-only predicted +0.38 on average, flat +0.83, combined +0.14 and neighbors +1.21. The graph got the sign right on all 27 material interactions and still substantially underpriced their magnitude. A destination with no local grass may still access a shared home tile. The separate home baseline isolates the incremental value of travel.

## A matched reversal

After seeing the aggregate results we varied only the seven fields' opening biomass and corresponding seasonal maxima in held root 23 (zero based). This explanatory sweep is separate from the 80-root evaluation. The village has 32 goats and a marginal crew of twelve at q = 0.40. The two sites, seed, tools, water, other work and inventories stay fixed. Positive numbers favor herding at the richer destination over extra farm operation.

| Home capacity per field | Native | Graph only | Flat | Combined | Neighbors |
|---:|---:|---:|---:|---:|---:|
| 1 | +14.67 | +10.23 | +9.21 | +11.38 | +14.11 |
| 245 | +17.34 | +7.88 | +5.39 | +6.23 | +6.18 |
| 270 | +3.29 | +7.88 | +5.39 | +6.23 | +6.18 |
| 300 | −4.00 | +7.88 | +5.39 | +6.23 | +6.18 |
| 380 | −4.01 | +7.20 | −3.44 | +1.28 | −0.61 |

At capacity 1, repeated expansion produced 259.1 food and raised average q to 0.40172. Additional operation produced 309.4. Extra home herders produced 1,049.8 and the richer destination produced 2,655.9. Relative to expansion, +4.94 per resident came from extra care at home and a further +10.04 from going away. Native herd transfers drew approximately 0, 242 and 242 biomass units outside the field footprint across the three turns. The remote branch ended with 32 animals versus 30 at home. At capacity 380 remote herding still beat expansion by 17.29, even though additional operation was better than either.

The entire public decision view is identical at 210, 245, 270 and 300. Six fields have productivity band 3, the central field band 1, and biomass fraction is full in all four cases. Even a perfect deterministic predictor of the current view must give the same answer. On the 245 and 300 pair alone its mean absolute error for this contrast must be at least half the 21.34 gap, about 10.67. A second obstacle remains at 380 where the bands change and the GNN still misses the reversal.

**Next test.** Compare the same models with a short history of realized crop output, harvest workers, herd nutrition and off-site forage. Separately test a coarse public range for additional harvestable yield at current staffing and with the marginal crew. Derive it from public knowledge or farmer experience, with wide uncertainty early and finer resolution deferred until writing. Never expose raw capacities, future receipts or an action ranking to the actor. Keep staffing under direct Elder control. Use fresh matched test roots for that follow-up.

## Diagnostic protocol

Freeze before fitting. This is supervised prediction of differences between native receipts.
No arm selection, optimizer sweep, actor updates or readiness inference. Run one local CPU
initialization (73), train on 73 and 79, then evaluate once on 83. No confirmation seeds.
Use 160 training roots, ten passes in batches of ten, AdamW at 0.003 and norm clip 1.
Use the same eight proposals for graph-only, flat and combined. Center predictions and
outcomes within each root and minimize squared error (food divided by 1,600).
No best-epoch selection. Compare with zero differences, training mean by plan, a
public nearest-neighbor control and fixed strategies.

Primary quantity is mean absolute error across all 28 unordered pairs in cumulative
food received per initial resident. Also measure mean loss relative to the best of eight,
direction on differences exceeding one food per resident, extra herders versus repeated
expansion at home, extra herders versus operation, moving the herd to the grass-rich site
versus staying home, rich versus poor destinations, and the labor × site interaction.
Report the withheld knee and the severely feed-limited knee separately. Repeated sites,
turns and pairs from one root are dependent. Treat numbers as descriptive.

Use synthetic villages with seven fields and an existing goat herd. Fit below and above
the knee at q = 0.24, 0.32, 0.38 and 0.43. Withhold 0.28, 0.40 (twice) and 0.45.
Each block crosses four field-capacity ranges (1–3, 90–160, 195–260 and 300–420)
with five herd sizes (6/14/18/28/60 train, 6/10/20/32/54 held). Randomize the size
of the marginal crew (8 or 12), the orientation of the opposing destinations, the
productive side and unrelated inventories. Include a saturated six-goat control and
retain all near-ties and failures. The lowest capacity is an extreme stress condition.

## What was held fixed

- Use the native fixture with 160 residents, 6,000 initial plant food, plentiful water and tools, annual land food, claims and seasonal pasture. No breeding, slaughter target, migration or fission. One settlement already owns goats. This tests existing herd use. Acquisition costs, learned exploration, long-run welfare and the terminal value of capital are outside the label.
- Each proposal restores the same native save and repeats its direct plan for three ten-year decisions. Keep 110 operating farmers and three herders, vary only the marginal crew and pasture policy, and explicitly idle the rest each turn. Populations can diverge. Check that native receipts preserve the requests and that crop plus accepted animal food matches food received. Record per-turn starting population, farm and animal food, end intensity and goats, and actual herd biomass transfers beyond radius one.
- At home, use the crew entirely for field expansion, half for expansion and half for operation, entirely for operation, or entirely for herding. Repeat the expansion and herding alternatives with each of two opposed destinations and 80% requested away time. Only one destination has a patch of grass beyond the village's cultivation footprint. It is geographically inaccessible to **this** village's farmers. The land could support cultivation from another settlement. Pasture starts at home. The first decision's destination request affects subsequent planning. Verify first-turn identity within each labor allocation.
- Each public state has 169 candidates including 106 canal routes. The intervention vector has at most two nonzero candidate slots, plus the same four action quantities for each model. All eight proposals are scored against one encoding of the state. This is a fixed-catalogue test of sparse interventions. Only eight alternatives are resolved per root. It cannot establish scaling with action count or the ability to discover actions through exploration.
- Graph-only uses the existing 32-wide Elder and 64-wide memory from a fresh state, pooling public field tiles and reading the herd, target tile and action-weighted candidate embeddings. Flat uses the fixed catalogue vector and public herd size, accounts, field means, 19 fixed-board tile features and selected tile features. Combined concatenates both. Each has the same 64/32 shared readout structure with separate weights. Parameter counts differ. The nearest-neighbor control averages five training roots by Euclidean distance on (5q, mean productivity band / 2, goat count / 20, crew / 10), aligning destinations by observed biomass. This gives it a useful domain prior on a small regular grid.
- The training protocol and main metrics were set before fitting. The detailed controls and follow-up sweep are exploratory. Initialization uses one seeded Torch stream in graph, flat, combined order. No held labels, latent capacity, patch identity, plan number or critic features enter the models. The root metadata in the evidence supports auditing and grouping. A full trajectory learner could distinguish some of these states using past outcomes.

### Native anchors

Simulator [0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2](https://github.com/GeeseGaggle-211/Anthropocene/tree/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2), under `Assets/_Anthropocene/Simulation/`. The linked learner harness changes fixture initialization only.

| File and lines | Reason |
|---|---|
| `CultivationEconomy.cs` 86–118, 179–180, 338–368 | The intensity knee at 0.4 is soft. The fixture sets the marginal effort multiplier per additional tenth to 16. Expansion workers cannot also harvest or maintain fields. |
| `Agents.cs` 85–93 and `ElderObservation.cs` 517–518 | Public biomass and productivity bands and known destination menu |
| `TurnPlanning.cs` 331, `Trade.cs` 913, `TurnResolver.cs` 114 | Pasture planning precedes application of the new economic intent |
| `PastureEconomy.cs` 107–184, 247–257 | Destination eligibility, travel, overlapping forage and remote claims |
| `GenerationalEconomy.cs` 436–455, 746–771, 787–818, 1780–1791 | Herd nutrition, management, accepted animal products and collected food |

## Replay

Use learner base `bdf7a3ec5f1b5856d7cb91fbba0c9ede9179b8ef` plus this change. Use .NET 8, Python 3.12 and Torch 2.14.1 CPU. The probe project expects the simulator checkout at `../Decision` by default. Run from the learner root with the training and dev dependencies installed. Use a fresh directory for the frozen checkpoint.

```bash
set -e
export PYTHONPATH=src
dotnet build tools/CapitalProbe -c Release
export ANTHROPOCENE_CAPITAL_PROBE=tools/CapitalProbe/bin/Release/net8.0/CapitalProbe.dll
lab=artifacts/three_graph/land
mkdir -p "$lab"
for seed in 73 79
do
    dotnet "$ANTHROPOCENE_CAPITAL_PROBE" --farm-herd "$seed" > "$lab/$seed.jsonl"
done
module=anthropocene_rl.three_graph.farm_herd_probe
python -m "$module" fit "$lab"
dotnet "$ANTHROPOCENE_CAPITAL_PROBE" --farm-herd 83 > "$lab/83.jsonl"
python -m "$module" evaluate "$lab"
dotnet "$ANTHROPOCENE_CAPITAL_PROBE" --farm-sweep > "$lab/sweep.jsonl"
python -m "$module" sweep "$lab"
python -m pytest tests/test_farm_herd_probe.py
```

See [aggregate metrics](../evidence/three-graph-elder/farm-herd.json), [held traces and centered estimates](../evidence/three-graph-elder/farm-herd.jsonl) and [matched sweep](../evidence/three-graph-elder/farm-herd-sweep.jsonl). Native food columns are raw totals. Scores are centered food per initial resident, so subtract two scores to estimate a change. The JSON plan order maps both arrays.

The [policy transfer diagnostic](THREE_GRAPH_FARM_HERD_TRANSFER.md) reuses these traces to test how policy updates affect forecast accuracy and plan choice.
