# Accounting for every source of food

## Design before collection

An Elder can assign residents to gathering. It cannot independently
order an amount of terrestrial, lake or marine gathering. The
[resident claim allocator](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L676-L713)
first allocates land to farm and gathering inputs for production,
then tackles biological demand. It spreads the remaining gatherer
capacity over eligible sources. [Water type](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationEconomy.cs#L70-L74)
determines the gathering receipt. Active resident fishing, party
fishing, party hunting and incidental foraging have their own rules.
The generated maps also enable named, opportunistic and abstaining
hunter policies.

Revisit the [two-town panels](THREE_GRAPH_OPPORTUNITY.md) including
all markets, three levels of prices, variable plans and supplier
changes. Preserve every action and order. Recalculate the exact
same physical labels and additionally record native crop harvest,
land gathering, lake gathering, marine gathering, fish, products,
slaughter, hunting, forage, overflow, consumption and shortfall by
resolution. Require reconciliation with both native accounting and the
earlier outcomes before using the labels. Mobile parties are absent
from this two-town study. Keep their counters to detect drift.

Compare distinct measurements on identical proposals.

* The original local metric includes terrestrial output, managed
  animal products and active fish.
* The complete harvest before slaughter also includes passive aquatic
  food, hunting and separate incidental forage. Report each separately.
* Realized food receipts add meat and subtract overflow under
  [the engine's definition](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L1776-L1792).
  Imports and the physical cost of trade remain separate.
* Record actual food consumed, demand gaps and remaining animals.
  A higher immediate harvest can exhaust biological capital. No
  combined welfare target or RL return is being chosen.

Re-evaluate frozen prior decisions and retain all simpler baselines.
Use the same supervised schedule and common public inputs to compare
shared forecasts and relative opportunity heads across all three
architectures. Supervise aggregate quantities and trade in both fits.
Test the effect of also supervising the individual food sources.
Keep the same parameter shapes and examples, and measure whether
decomposition improves decisions on independent, irregular bundles.
Evaluate the cost of sitting out a bid or moving labor with a fixed
offer. These are additional diagnostics on the same underlying
histories, with no new confirmation set.

## Results on the same 672 openings

The 19,022 inspection proposals contained 6,799 positive land gathering
receipts, 9,447 freshwater and 4,842 marine, in 607, 401 and 205
openings respectively. These are two-turn totals per proposal. Some
proposals used several sources. All 672 openings had positive active
fish, crop and managed production. No mobile parties were present, so
hunting and incidental forage were zero. Overflow was also zero.

The narrower metric understated production by 20.27 food per proposal.
There were 142 openings where even the best tie break for its optimal
irregular proposal lost more than .0001 food under the full definition.
The shortfall exceeded 1 in 125 openings, 10 in 66 and 50 in 19. The
mean unavoidable loss was 4.92 over all 672 openings.

For example, in [Mix](../evidence/three-graph-elder/opportunity/harvest.npz)
opening 183 (zero based), the narrower metric favored request 21 with
711.0 local food over request 22 with 570.1. Including passive marine
gathering added 2.2 to the first and 431.2 to the second, reversing
the choice and costing 288.2 food if ignored. Consumption differed by
only .1. Both ended with 13 animals. These are competing bundles with
different work orders. The next comparison isolates a staffing change.

| Shift the same crew to gathering from | Earlier metric, mean change | Complete, mean change | Signs opposite and both changes exceed 1 | Complete gains over 1 | Losses over 1 |
|---|---:|---:|---:|---:|---:|
| Farmer | −17.34 | +40.93 | 633 | 1,035 | 435 |
| Herder | −62.90 | −4.40 | 611 | 746 | 1,183 |
| Fisher | −69.59 | −8.62 | 348 | 495 | 849 |

Each row has 2,016 matched cases, three valuations per opening. These
are correlated interventions. The reversal for the average farmer
decision is large enough to change the preferred use of labor even
before estimating how well any model learns.

### Does supervising the sources help?

Use the complete harvest over two resolutions before slaughter.
Calculate loss against the best **irregular** proposal in each opening.
A uniform proposal misses 97.77. The archived earlier predictors still
target their original metric. Rescore the exact requests they chose.
The two new fits predict total production, the narrower total,
receipts, consumption, missing food, final herd count, food inventory
change, imports, payment and farm tools. Only the second new fit
adds losses for the individual sources and overflow. Both fits use
the same ten additional output slots and begin at identical weights.

| Model | Prior shared → joint | New aggregate, shared → dedicated | New with sources, shared → dedicated | Sum of predicted sources, dedicated |
|---|---:|---:|---:|---:|
| Graph | 98.97 → 50.82 | 71.14 → 62.14 | 41.86 → **28.29** | 28.94 |
| Flat | 74.42 → 29.70 | 53.85 → 39.64 | 33.86 → **25.00** | 24.27 |
| Combined | 82.58 → 30.39 | 56.62 → 44.00 | 32.82 → **24.92** | 24.29 |

Shared and dedicated in each of the new fits refer to two simultaneous
outputs from that fit. The earlier shared head used detached opportunity
training. There are two distinct comparisons here. The cleanest one is
aggregate versus source supervision within the new fits. The gains
replicated directionally at both initializations. The dedicated scores
at 73 and 79 were 62.58 → 26.43 and 61.69 → 30.15 for graph,
38.43 → 24.82 and 40.84 → 25.17 for flat, 43.13 → 22.78 and
44.86 → 27.06 for combined. Providing the labels had a larger effect
than summing the predicted components at inference.

| Selector | Mix | Fusion | Frontier | All irregular | Entire menu | Fixed bid, choose crew | Fixed crew, choose bid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | 87.64 | 106.60 | 99.98 | 98.07 | 121.22 | 91.66 | .239 |
| Neighbors | 89.19 | 93.73 | 83.89 | 88.94 | 87.24 | 36.35 | .380 |
| Ridge | 50.57 | 71.45 | 65.05 | 62.36 | 82.85 | 46.07 | .202 |
| Interaction ridge | 18.00 | 27.52 | 29.43 | 24.98 | 26.85 | 12.35 | .177 |
| Trees | 33.27 | 42.97 | 34.66 | 36.97 | 29.01 | 8.87 | .285 |
| Exposure ridge | 16.08 | 24.00 | 37.00 | 25.69 | 26.97 | 16.08 | .224 |
| Graph dedicated with sources | 22.28 | 34.29 | 28.31 | 28.29 | 26.94 | 12.08 | .252 |
| Flat dedicated with sources | 17.39 | 30.94 | 26.66 | 25.00 | 23.33 | 9.53 | .307 |
| Combined dedicated with sources | 16.62 | 30.67 | 27.46 | 24.92 | 23.48 | 12.14 | .231 |

The last column uses exchange loss on the matched grid, averaging
the [three wood valuations](THREE_GRAPH_OPPORTUNITY.md) and including
.25 per farm tool. It cannot be added to the other columns. A uniform
bid misses 1.599. In the aggregate fits graph, flat and combined
dedicated bid losses were .197, .303 and .224. The food gains did not
carry over to better bids. The graph closed much of its food gap, but
the estimates for flat, combined and interaction ridge are especially
close, and their ranking changes by panel.

### A different question gives a different answer

Maximum non-slaughter production was 600.01 on the entire menu and
580.48 on the irregular options. Native achieved 460.80 and beat the
full menu on 91 openings. Native also took 986.12 from slaughter on
average, giving 1,446.92 receipts. It consumed 563.24 and retained
31.99 animals. Choosing the irregular proposal with highest actual
non-slaughter production yielded 723.20 receipts, 539.28 consumed
and 40.46 animals retained. The native automation has a different
feasible set. Assess it against the stated quantity.

Slaughter was positive on just 1,342 proposals in 498 openings.
Those positive proposals averaged 2,583 meat and reached 10,500.
Choosing to maximize actual receipts instead of non-slaughter
production gave up 107.28 of the latter on the entire menu.
If explicitly asked to maximize receipts the dedicated source models
missed 296.6, 309.1 and 278.5, versus 22.7 for interaction ridge.
A public positive-part term for animals above target is among that
baseline's features. This sharp dependence and the effect of additional
labels motivate the [next comparison](THREE_GRAPH_ACCOUNTING.md).
The diagnostics leave the value of an animal or a future food reserve
unresolved.

## Reproduction

Start with the [original scenarios and stored predictions](THREE_GRAPH_OPPORTUNITY.md#reproduction).
Keep the five original JSONL streams in the parent of the harvest
directory. Prior ranks are verified byte for byte against the selections
in the original panel archives. The [report](../evidence/three-graph-elder/opportunity/harvest.json)
stores individual fits, the earlier heads, per-source and per-panel
counts, conditional bids and staffing losses. The neighboring numeric
archive provides the exact scores' chosen proposal indices and physical
labels.

```bash
mkdir -p "$lab/harvest"
for s in 73 79
do
    dotnet "$probe" --harvest "$s" mix 640 | gzip -2 > "$lab/harvest/$s-mix.jsonl.gz"
done
for panel in mix fusion frontier
do
    dotnet "$probe" --harvest 83 "$panel" 224 | gzip -2 > "$lab/harvest/83-$panel.jsonl.gz"
done
for s in 73 79
do
    python -m "$tg.harvest_probe" "$lab/harvest" --seed "$s"
done
python -m "$tg.harvest_report" "$lab/harvest" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" RUN_HARVEST_REPLAY=1 \
    python -m pytest tests/test_harvest_probe.py
```
