# Six consecutive decisions on native map and trade histories

[Summary and curriculum](THREE_GRAPH_DAGGER_RESULTS.md) · [Full comparison](../evidence/three-graph-elder/opportunity/dagger/live.csv) · [Individual episodes](../evidence/three-graph-elder/opportunity/dagger/play) · [Replay guide](../evidence/three-graph-elder/opportunity/dagger/README.md)

**With the original 13 orders, the native planner finished ahead of every individual neural policy on all nine maps.** A diverse curriculum helped. Adding labels for the order that would maximize first-step population sometimes improved immediate decisions and still produced a worse economy by the third decision. That reversal occurred with all four encoders. These are pretraining diagnostics with a fixed forecast-based selector. We did no reward training or PPO.

## When the advantage disappeared

Each entry in the first four numeric columns is linked population per 100 people at the beginning of play, averaged equally over the nine starts and then over the fits. Each difference holds the source of training examples fixed. The number in parentheses counts architecture and initialization pairs where the population increased under the extra teaching signal. The last two columns compare individual policies with native on each of 936 policy and start pairs. The starts share histories. These counts describe the sample and do not estimate statistical significance.

| Decision | Native per 100 | Varied | Scripts | Expert | Expert − Scripts | DAgger − Visited | Relabel − Own | Neural > native | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 108.44 | 104.47 | 104.56 | 104.88 | +0.32 (5/8) | -1.52 (4/8) | -0.44 (5/8) | 189 | 0 |
| 2 | 123.51 | 106.58 | 107.41 | 107.60 | +0.19 (4/8) | -0.71 (4/8) | +0.07 (5/8) | 56 | 0 |
| 3 | 146.10 | 109.77 | 111.66 | 108.32 | -3.34 (0/8) | -2.50 (0/8) | -2.37 (1/8) | 30 | 0 |
| 4 | 174.78 | 111.82 | 114.63 | 109.72 | -4.91 (0/8) | -2.81 (2/8) | -4.63 (1/8) | 13 | 0 |
| 5 | 206.92 | 113.76 | 118.11 | 110.16 | -7.94 (0/8) | -3.47 (2/8) | -7.77 (0/8) | 6 | 0 |
| 6 | 242.32 | 114.81 | 120.11 | 110.04 | -10.07 (0/8) | -3.98 (3/8) | -10.65 (0/8) | 0 | 0 |

Expert learned to identify the immediate winners on the same visits used by Scripts. Its [offline](THREE_GRAPH_DAGGER_RESULTS.md#frozen-decisions-on-different-maps) first-step miss improved in seven of eight fits. In repeated play its **summed** population also led Scripts in all eight pairs at decision one. By decision three it trailed under both weightings in all eight. The smallest final lead for native over an individual neural policy on any map was 486 people. Among **all** 145 alternatives there were two wins against native in 1,305 map comparisons. Both were averages of GNN and transformer scores on Archipelagos-51. DAgger-73 finished with 54,286 and Own 75%-79 with 54,809 versus 53,961 for native.

## Which starts account for the gap?

The suffix is the starting fixture's **turn index**, followed by [three native decisions](../src/anthropocene_rl/three_graph/transition_visits.py#L66-L81) before the evaluated play. Years counts only the next six decisions. Opening and native end are people. The remaining population columns are per 100 at the start. Each neural column averages the eight fits.

| Start | Opening | Years | Native end | Native per 100 | Narrow | Varied | Scripts | Expert | Visited | DAgger | Own |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Continents-6 | 2,108 | 117.75 | 9,926 | 470.9 | 140.4 | 184.5 | 190.1 | 173.6 | 187.1 | 181.7 | 186.4 |
| Continents-21 | 24,815 | 100.73 | 36,462 | 146.9 | 76.1 | 85.2 | 86.2 | 81.4 | 89.2 | 87.7 | 88.4 |
| Continents-51 | 63,537 | 77.95 | 66,156 | 104.1 | 62.2 | 74.3 | 73.2 | 66.2 | 83.9 | 80.0 | 82.5 |
| Pangaea-6 | 2,168 | 116.66 | 10,234 | 472.0 | 145.3 | 170.3 | 188.2 | 177.9 | 185.6 | 187.4 | 181.7 |
| Pangaea-21 | 28,295 | 99.76 | 36,042 | 127.4 | 75.0 | 82.5 | 83.9 | 78.3 | 88.0 | 83.8 | 87.2 |
| Pangaea-51 | 47,285 | 77.37 | 48,420 | 102.4 | 67.0 | 79.6 | 81.5 | 68.7 | 88.6 | 83.8 | 84.9 |
| Archipelagos-6 | 2,103 | 116.66 | 10,769 | 512.1 | 164.0 | 195.4 | 208.9 | 200.9 | 204.4 | 206.7 | 203.0 |
| Archipelagos-21 | 27,948 | 99.76 | 40,035 | 143.2 | 76.0 | 82.8 | 84.8 | 84.6 | 92.6 | 88.5 | 93.8 |
| Archipelagos-51 | 53,030 | 77.37 | 53,961 | 101.8 | 67.1 | 78.7 | 84.1 | 58.6 | 95.3 | 79.3 | 93.8 |

The small early villages make the equal-start contrast large. Taken together, the nine starts opened with 251,289 people and native ended with 312,005. That is 124.16 per 100 under population weighting. DAgger ended at 85.54, Visited at 91.89 and Own at 90.45. The late starts still lose people under each of these neural group averages. The three ages on each map share a world history, and all starts use seed 83.

## Policy and encoder comparisons

The [controller](../src/anthropocene_rl/three_graph/dagger_live.py#L72-L100) restores each identical opening, submits one simultaneous joint order, receives the actual outcome, then chooses again from the resulting public observations. In map runs every active player, including daughters, uses the tested controller. In town runs only the focal lineage does. Its counterpart follows the same scripted rule in the native and manual comparisons.

End columns use equal-start closing population per 100 opening people. Pooled sums people before division. Welfare is the sum of quality of life times person-years divided by total person-years within a policy and domain, then averaged over fits. Changed and fixed refer to the seller's terms. Each label is defined in the [main results](THREE_GRAPH_DAGGER_RESULTS.md#how-to-read-the-comparisons) or [development report](THREE_GRAPH_DAGGER_DEVELOPMENT.md). Expanded in the simple control names refers to their training data. All learned selectors in this comparison have the original menu. The [steady rule](../src/anthropocene_rl/three_graph/transition_policies.py#L343-L355) rotates strength with the opening, even at a fixed index.

| Policy | Map end | Map pooled | Map welfare | Changed end | Fixed end | Changed welfare |
|---|---:|---:|---:|---:|---:|---:|
| Native planner | 242.32 | 124.16 | 0.8193 | 108.41 | 108.42 | 0.8680 |
| Continuity | 102.34 | 84.20 | 0.6070 | 105.88 | 105.80 | 0.5996 |
| Steady, index 2 | 83.58 | 56.98 | 0.6105 | 106.41 | 106.47 | 0.7108 |
| Rotating scripts | 93.68 | 68.46 | 0.5986 | 106.03 | 106.04 | 0.6345 |
| Fields | 86.11 | 45.22 | 0.4405 | 105.56 | 105.58 | 0.5907 |
| Pastoral | 72.59 | 46.91 | 0.5679 | 105.62 | 105.45 | 0.5907 |
| Water | 79.97 | 46.46 | 0.5686 | 105.33 | 105.35 | 0.5862 |
| Capital | 34.94 | 36.95 | 0.5480 | 105.39 | 105.50 | 0.6073 |
| Commons | 76.08 | 45.88 | 0.5365 | 106.27 | 106.28 | 0.6812 |
| Merchant | 34.77 | 35.32 | 0.5953 | 105.40 | 105.03 | 0.5713 |
| Original ridge | 114.53 | 90.49 | 0.6548 | 105.96 | 105.96 | 0.5776 |
| Original Extra Trees | 102.81 | 76.85 | 0.6392 | 106.25 | 106.28 | 0.6513 |
| Narrow | 97.02 | 70.72 | 0.6075 | 106.01 | 105.94 | 0.6035 |
| Varied | 114.81 | 81.92 | 0.6284 | 106.22 | 106.21 | 0.6443 |
| Refresh | 120.06 | 89.00 | 0.6413 | 106.23 | 106.16 | 0.6474 |
| Scripts | 120.11 | 83.95 | 0.6484 | 106.40 | 106.35 | 0.6746 |
| Expert | 110.04 | 72.99 | 0.6360 | 106.41 | 106.45 | 0.6864 |
| Visited | 123.85 | 91.89 | 0.6480 | 106.25 | 106.20 | 0.6571 |
| DAgger | 119.87 | 85.54 | 0.6465 | 106.44 | 106.44 | 0.6901 |
| Own | 122.42 | 90.45 | 0.6487 | 106.31 | 106.23 | 0.6610 |
| Relabel | 111.77 | 74.83 | 0.6394 | 106.41 | 106.43 | 0.6887 |
| Dose | 116.38 | 76.97 | 0.6519 | 106.40 | 106.44 | 0.6884 |
| Mechanisms | 119.84 | 83.12 | 0.6478 | 106.47 | 106.46 | 0.6890 |
| DAgger 75% | 117.84 | 83.85 | 0.6470 | 106.38 | 106.39 | 0.6846 |
| Own 75% | 122.17 | 90.41 | 0.6485 | 106.30 | 106.28 | 0.6635 |
| Expanded ridge | 110.95 | 82.93 | 0.6582 | 106.26 | 106.24 | 0.6127 |
| Expanded Extra Trees | 98.52 | 64.01 | 0.6323 | 106.35 | 106.21 | 0.6792 |

The following table gives equal-start map results averaged over initializations 73 and 79. The last row combines scores before taking the maximum and is excluded from every individual neural mean.

| Encoder | Narrow | Varied | Scripts | Expert | Visited | DAgger | Own | Relabel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat MLP | 93.49 | 111.52 | 115.15 | 105.48 | 123.19 | 117.51 | 122.80 | 114.50 |
| GNN | 96.51 | 115.04 | 123.95 | 107.09 | 128.02 | 130.79 | 125.91 | 118.53 |
| Combined | 99.24 | 110.59 | 124.97 | 117.38 | 122.71 | 114.94 | 122.08 | 110.78 |
| Transformer | 98.85 | 122.09 | 116.38 | 110.20 | 121.47 | 116.24 | 118.89 | 103.28 |
| GNN + transformer mean | 94.61 | 122.08 | 124.20 | 113.74 | 125.02 | 124.29 | 123.31 | 117.41 |

The GNN had higher equal-start population under DAgger than Visited for both initializations, 130.9 against 127.0 and 130.7 against 129.0. Population weighting reverses the comparison for the second pair, 90.2 against 95.1. The transformer had the highest equal-start mean for Varied. The different comparisons offer no consistent architecture verdict.

### Matched changes

Each cell gives the mean change from the first model to the second and the number improving, tying and declining, in that order. Relative is the mean of within-start ratios. Relative and pooled are in people per 100. Welfare is a fraction. Numbers can round to zero despite a nonzero difference. Varied also improved over Narrow on equal starts in eight pairs at every decision. On pooled final population it improved in six.

| Treatment | Varied → DAgger | Varied → Own | Scripts → Expert | Visited → DAgger | Own → Relabel |
|---|---:|---:|---:|---:|---:|
| maps relative | +5.06 (6/0/2) | +7.61 (7/0/1) | -10.07 (0/0/8) | -3.98 (3/0/5) | -10.65 (0/0/8) |
| maps pooled | +3.61 (6/0/2) | +8.52 (7/0/1) | -10.96 (1/0/7) | -6.35 (2/0/6) | -15.62 (0/0/8) |
| maps welfare | +0.0181 (8/0/0) | +0.0203 (7/0/1) | -0.0123 (2/0/6) | -0.0016 (4/0/4) | -0.0093 (2/0/6) |
| changed relative | +0.22 (4/0/4) | +0.09 (4/0/4) | +0.00 (4/0/4) | +0.19 (6/0/2) | +0.10 (5/0/3) |
| changed pooled | +0.26 (5/1/2) | +0.12 (4/0/4) | +0.04 (4/1/3) | +0.22 (7/1/0) | +0.12 (5/0/3) |
| changed welfare | +0.0458 (7/0/1) | +0.0167 (6/0/2) | +0.0118 (7/0/1) | +0.0330 (8/0/0) | +0.0278 (8/0/0) |
| fixed relative | +0.23 (4/0/4) | +0.02 (4/0/4) | +0.10 (7/0/1) | +0.24 (6/0/2) | +0.20 (5/0/3) |
| fixed pooled | +0.29 (6/0/2) | +0.06 (3/0/5) | +0.12 (7/0/1) | +0.27 (7/0/1) | +0.21 (5/0/3) |
| fixed welfare | +0.0464 (7/0/1) | +0.0096 (4/0/4) | +0.0184 (7/0/1) | +0.0400 (8/0/0) | +0.0367 (8/0/0) |

The one increase in Expert versus Scripts on pooled maps came from transformer-73, up 14,995 people across the starts. The equal-start mean still fell. In changing towns every DAgger fit improved welfare over Visited, while six improved equal-start population. The corresponding fixed-price welfare gain was larger. These observations alone cannot attribute the improvement to learning a price response.

## What the orders actually did

These totals cover all nine maps for one policy, then average across fits. The [ledger](../src/anthropocene_rl/three_graph/transition_ledger.py#L113-L173) records a trade for each party. Divide the map count by two to recover transactions. Gross imports are food units exchanged **within** these worlds. They equal exports when summed across the map. Food produced and fish harvest are in millions of their recorded units. Herd is a final count. Water delivered and traction are cumulative native quantities. A printed 0.00 may include a tiny amount. A dash marks missing coverage.

| Controller | Splits | Trades | Food imports | Food produced, M | Fish, M | Final herd | Water delivered | Traction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native planner | 18.0 | 17.0 | 184 | 108.7 | 7.26 | 4,744 | 25,394 | 0.00 |
| Continuity | 0.0 | 356.0 | 34,772 | — | — | 5,584 | — | — |
| Rotating scripts | 55.0 | 552.0 | 77,471 | 80.3 | 6.79 | 6,238 | 14,773 | 0.00 |
| Narrow | 57.0 | 644.4 | 190,433 | 78.3 | 6.66 | 6,210 | 14,320 | 18.23 |
| Varied | 46.1 | 569.4 | 119,683 | 82.9 | 7.26 | 6,079 | 15,558 | 0.24 |
| Scripts | 53.0 | 653.8 | 153,653 | 80.9 | 6.85 | 6,055 | 15,421 | 4.80 |
| Expert | 60.9 | 637.1 | 105,972 | 74.1 | 7.49 | 6,493 | 15,776 | 12.76 |
| Visited | 51.1 | 623.5 | 150,722 | 86.3 | 7.38 | 6,034 | 14,518 | 8.38 |
| DAgger | 60.1 | 634.8 | 177,092 | 80.5 | 7.63 | 6,564 | 14,596 | 16.88 |
| Own | 58.6 | 652.9 | 142,234 | 85.1 | 7.15 | 5,915 | 14,528 | 4.35 |
| Relabel | 55.5 | 630.6 | 139,117 | 75.7 | 7.47 | 6,647 | 16,546 | 11.25 |
| Dose | 58.1 | 641.0 | 140,399 | 76.5 | 7.45 | 6,461 | 17,054 | 7.05 |
| Mechanisms | 56.1 | 650.6 | 165,719 | 78.9 | 7.81 | 6,554 | 15,880 | 19.75 |
| Expanded ridge | 26.0 | 521.0 | 86,864 | 87.8 | 6.07 | 6,213 | 13,542 | 5.26 |
| Expanded Extra Trees | 52.5 | 586.0 | 134,689 | 71.5 | 6.50 | 6,388 | 14,499 | 9.59 |

The policies traded, formed new villages and in several cases harvested more fish than native. They still produced less total food. Population, economic scale and time at risk change together here. The totals cannot identify productivity or the causal return to trade.

There is also an **asymmetry in ordinary trade eligibility** in simulator [0f021ff](https://github.com/GeeseGaggle-211/Anthropocene/tree/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2). [DecisionHost](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Tools/DecisionHost/Program.cs#L306-L314) passes explicit control to [turn preparation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnPlanning.cs#L328-L333). [Ordinary trade](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Trade.cs#L912-L921) can [include player 0](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Trade.cs#L658-L660) under manual control and excludes it under native control. Pasture and livestock are separate attachments. Whole-world results include the original rule and peer responses. Removing one village afterwards would leave the original trades in other villages' histories. The [single-owner exercise](../evidence/three-graph-elder/opportunity/dagger/NATIVE_COMPARISON.md) can separate comparisons with and without handing player 0 to native.

### Work and staffing

For every manual plan, [the audit](../src/anthropocene_rl/three_graph/wego_probe.py#L56-L86) checks idle labor and accepted workforce assignments. The fractions here are **work rows with positive output / requested rows** across the 104 individual policies. A 0/0 means the good was never requested. These counts are neither delivered quantities nor evidence the requested amount was filled. [Native receipt construction](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderDecision.cs#L187-L223) includes output for export. It reports manual work only for explicitly requested goods.

| Neural orders | Canal build | Canal maintain | Fishing tools | Kiln build | Cloth | Housing material | Housing | Portable housing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All maps (137397 plans) | 4/1,070 | 1,486/1,737 | 1,440/17,100 | 8,485/11,949 | 82,054/85,264 | 82,443/112,629 | 54,909/77,297 | 170/3,780 |
| 6, first (5304 plans) | 0/0 | 0/0 | 0/95 | 0/0 | 1,196/1,456 | 199/3,172 | 71/1,923 | 40/232 |
| 6, last (8037 plans) | 0/0 | 0/0 | 20/400 | 0/0 | 268/278 | 1,848/5,924 | 812/2,173 | 19/76 |
| 21, first (7488 plans) | 0/42 | 104/104 | 79/868 | 104/433 | 6,893/7,072 | 5,342/7,155 | 4,336/6,585 | 5/87 |
| 51, first (7800 plans) | 0/45 | 307/312 | 0/2,142 | 1,902/2,733 | 7,530/7,696 | 7,103/7,475 | 6,159/7,263 | 14/330 |

Early openings made very little housing from many requests. Cloth work almost disappeared by the last decision, even though the number of plans grew. Across all maps, canal construction generated positive output on only four rows. This is consistent with the [weak training support for investment](THREE_GRAPH_DAGGER_DEVELOPMENT.md#what-wave-three-added). The results leave the long-term value of irrigation open.

## Did the learner react when the supplier changed?

On each of 36 identical town openings compare staying at the old quote with changing it at decision three. The [seller](../src/anthropocene_rl/three_graph/dagger_policies.py#L55-L67) values food at either .66 or 2.61 relative to wood. Other non-wood goods move with the [square root](../src/anthropocene_rl/three_graph/transition_policies.py#L154-L171) of the price. In 22 pairs the new quote was higher, in 14 lower. This changes a set of terms. That coupling prevents attributing the response to food alone.

* For all **5,256 pairs**, the opening and first two logs agreed. All explicit focal actions at the third submission still agreed, and food shipments at decision three were unchanged. The native focal planner submits internally, so its separate focal request digest is unavailable.
* Among **3,744 pairs** for the 104 individual neural policies, the first difference in the focal request digest occurred at decision five in 3,738 and six in the other six. A named program can generate different quantities in a new state. Only 1,144 pairs changed the name itself, 564 first at decision five and 580 at six. Aliases can also make the same request under two names.
* In 3,354 pairs food imports first differed at decision four. Final population differed in only 824 pairs. A change in realized trade can precede a change in the learner's request. A change in that request does not establish that it inferred a supplier's strategy or remembered its history.

Imports, exports and trades below are cumulative per focal start. Mean absolute change is computed within pairs. Trade change counts different total trade counts. Pick change counts a different name at least once. Fixed rules have no scored program index. Higher minus lower compares imports under the two seller quotes after orienting each pair by its final quote. Population change counts different closing populations.

| Policy | Fixed imports | Changed imports | Changed exports | Changed trades | Mean absolute Δ imports | Trade change | Pick change | Imports at high − low | Population change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native planner | 81.14 | 74.97 | 0.00 | 9.25 | 43.07 | 18/36 | — | -43.07 | 5/36 |
| Continuity | 20.28 | 21.53 | 12.83 | 5.78 | 25.47 | 34/36 | — | -25.47 | 4/36 |
| Steady, index 2 | 29.00 | 27.33 | 9.19 | 5.94 | 31.40 | 28/36 | — | -31.40 | 10/36 |
| Rotating scripts | 59.20 | 59.35 | 34.91 | 6.36 | 65.79 | 32/36 | 0/36 | -65.79 | 10/36 |
| Fields | 0.00 | 5.54 | 60.56 | 5.42 | 5.54 | 35/36 | — | -5.54 | 8/36 |
| Pastoral | 77.28 | 65.54 | 0.00 | 6.06 | 88.58 | 36/36 | — | -88.58 | 12/36 |
| Water | 0.00 | 0.86 | 111.26 | 6.17 | 0.86 | 35/36 | — | -0.86 | 5/36 |
| Capital | 94.44 | 90.60 | 0.69 | 5.22 | 95.44 | 36/36 | — | -95.44 | 19/36 |
| Commons | 29.20 | 29.10 | 2.70 | 5.72 | 38.22 | 33/36 | — | -38.22 | 2/36 |
| Merchant | 142.34 | 130.76 | 0.00 | 7.86 | 150.94 | 30/36 | — | -150.94 | 19/36 |
| Original ridge | 59.48 | 57.75 | 29.78 | 7.11 | 66.10 | 25/36 | 8/36 | -66.10 | 12/36 |
| Original Extra Trees | 77.80 | 68.32 | 17.26 | 6.92 | 80.97 | 64/72 | 20/72 | -80.97 | 26/72 |
| Narrow | 80.54 | 75.66 | 21.44 | 6.87 | 83.13 | 255/288 | 114/288 | -83.13 | 90/288 |
| Varied | 62.64 | 59.95 | 17.12 | 6.34 | 66.05 | 269/288 | 93/288 | -66.05 | 67/288 |
| Refresh | 57.86 | 56.07 | 26.26 | 6.48 | 59.94 | 258/288 | 100/288 | -59.85 | 69/288 |
| Scripts | 56.00 | 50.84 | 9.50 | 5.95 | 61.27 | 274/288 | 106/288 | -61.27 | 77/288 |
| Expert | 33.11 | 31.69 | 5.53 | 5.81 | 41.28 | 258/288 | 28/288 | -41.28 | 31/288 |
| Visited | 66.94 | 62.36 | 12.06 | 6.41 | 74.14 | 257/288 | 132/288 | -74.14 | 88/288 |
| DAgger | 40.97 | 38.05 | 7.58 | 5.78 | 51.96 | 251/288 | 59/288 | -51.96 | 48/288 |
| Own | 63.24 | 57.67 | 11.40 | 6.35 | 68.16 | 265/288 | 145/288 | -68.16 | 97/288 |
| Relabel | 31.76 | 31.46 | 6.38 | 5.71 | 41.22 | 256/288 | 45/288 | -41.22 | 37/288 |
| Dose | 41.38 | 38.56 | 6.38 | 5.91 | 48.12 | 258/288 | 69/288 | -48.12 | 52/288 |
| Mechanisms | 40.23 | 39.39 | 20.09 | 6.10 | 47.59 | 253/288 | 84/288 | -47.59 | 45/288 |
| DAgger 75% | 41.41 | 39.22 | 7.46 | 5.84 | 50.42 | 256/288 | 52/288 | -50.42 | 44/288 |
| Own 75% | 61.85 | 56.84 | 14.20 | 6.31 | 66.49 | 263/288 | 117/288 | -66.49 | 79/288 |
| Expanded ridge | 39.95 | 29.68 | 10.53 | 5.72 | 47.90 | 30/36 | 3/36 | -47.90 | 4/36 |
| Expanded Extra Trees | 64.84 | 62.99 | 8.14 | 6.49 | 78.08 | 64/72 | 34/72 | -78.08 | 26/72 |

Across 1,728 submissions per arm on changing paths, DAgger chose `commons` 1,192 times versus 293 for Visited. Expert chose it 1,507 times versus 549 for Scripts, and Relabel 1,406 versus 340 for Own. These counts describe names and include any aliases. DAgger changed program in 59 of 288 paired histories, compared with 132 for Visited. On scripted training data the decline was from 106 for Scripts to 28 for Expert. Even when a learned selector changes course, the comparison includes the mechanical effect of a changing supplier. The [paired price tests on a common opening](THREE_GRAPH_DAGGER_RESULTS.md#trade-and-hidden-supplier-behavior) ask a more specific forecasting question.

## Completion and evidence limits

All 146 controllers completed the same nine maps and 36 town pairs, **11,826 episodes and 70,956 joint decisions**. There were no submission refusals, early stops, whole-map extinctions or focal lineage extinctions. Linked population counts descendants once. Birth and death accounting closes on every map step. Historical exposure and welfare were observed on all episodes. Physical time matched across controllers within a start. Six decisions took 77.37–117.75 years on maps and .986–4.488 years on towns.

Four of 1,314 map histories lack full coverage for public production flows. They were continuity, steady/2, capital and merchant at decision six of Continents-6. Replaying all four showed that camp 29 was missing from the closing public receipt book. Its recorded person-years accounted for the entire difference in each case. The complete native demographic history still contains its births, deaths, exposure and welfare. Unavailable cumulative production, fish harvest, delivery and traction remain missing. [Episode accounting](../src/anthropocene_rl/three_graph/dagger_live.py#L243-L289) distinguishes flow coverage from completion.

The 13-order menu is one experimental interface. The protocol for [wider repeated play](../evidence/three-graph-elder/opportunity/dagger/EXPANDED_PLAY.md) was specified after seeing these results. No wider choices or labels enter the original comparisons or training data.
