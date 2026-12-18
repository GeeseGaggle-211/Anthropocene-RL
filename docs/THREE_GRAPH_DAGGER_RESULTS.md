# Economic pretraining with varied strategies and DAgger

[Design and amendments](THREE_GRAPH_DAGGER.md) · [Training and development](THREE_GRAPH_DAGGER_DEVELOPMENT.md) · [Evidence and reproduction](../evidence/three-graph-elder/opportunity/dagger/README.md)

**Learning from several strategies transferred to different maps. Adding a teacher for immediate population was less reliable.** On 144 decisions, varying the original economic strategies cut the average cost of choosing the wrong order from 9.06 to 5.96 people per 100 opening people. The improvement held for every encoder and initialization. After three rounds of additional training, teaching the winners on rotating scripted visits yielded 4.46. DAgger, which learned the same lesson on the states it visited itself, yielded 6.43. Both had larger errors predicting the effects of individual actions than their controls trained on exactly the same visits without the extra winner labels.

**In [six consecutive decisions](THREE_GRAPH_DAGGER_PLAY.md), native beat every individual neural policy on every original map start.** Varying the original curriculum raised equal-start closing population from 97.02 to 114.81 per 100 opening people. Forecast-only learning on the states encountered by DAgger reached 123.85. Adding the teacher on those states yielded 119.87. On scripted training visits, the extra teacher reduced final population in all eight pairs by the equal-start measure. It improved the first decision on pooled population in all eight.

The [single-owner comparison](../evidence/three-graph-elder/opportunity/dagger/NATIVE_COMPARISON.md) and [deployment menu expansion](../evidence/three-graph-elder/opportunity/dagger/EXPANDED_PLAY.md) investigate how much the 13 proposals limit this result. Both follow-ups were motivated by the play outcomes.

### How to read the comparisons

The flat MLP, GNN, combined model and transformer each predict 45 future quantities from the same public economic records and proposed order. They see explicit workforce assignments, trade terms and coarse projections. The graph models also receive sparse links. The policy selects the order with the largest predicted population after one decision. There is no labor compiler between this selection and native submission. The learned models rank a finite menu. They cannot directly propose an arbitrary new order.

* **Narrow** repeats one strategy at six strengths. **Varied** starts with six strategies. Every menu also offers continuity.
* **Scripts** adds examples from rotating scripted play. **Expert** uses those same examples and adds a loss for identifying the set of orders maximizing near-term population on each menu. All learners still train on future states and differences from continuity.
* **DAgger** rolls out its own previous checkpoint, branches the simulator for the available options and accumulates teacher labels and forecasts. **Visited** uses exactly those visits with only the forecast losses. **Own** collects under the forecast-only learner. **Relabel** adds the teacher to Own's recorded visits. See [the matched comparisons](THREE_GRAPH_DAGGER_DEVELOPMENT.md#which-training-change-is-responsible) for Refresh, Dose, Mechanisms and the retention checks.

These are CPU diagnostics of small forecasters with paired initializations 73 and 79. Each reported neural group mean gives the eight fits equal weight. The [freeze](https://github.com/GeeseGaggle-211/Anthropocene-RL/commit/9ac268cba905cd93409ac59c7699624bd75726dd) precedes opening the inspection panels. There were 256 neural checkpoint records and ten simple controls in the main training archive. The 141 frozen predictors include ensemble and reference comparisons. No checkpoint was chosen by local score. No confirmation seeds, reward training, PPO or production-policy changes were involved.

## Frozen decisions on different maps

There are 144 map decisions after scripted play and 72 focal town decisions, from 45 starts. All 2,769 distinct requests within menus have two population labels. The crossed panel keeps six base strategies, adds six unfamiliar combinations to continuity, and changes **one** owner's order at a time. Its opening maps cover Continents, Pangaea and Archipelagos at three ages. A single decision here spans 12.75–20 years on maps and .16–.75 years in towns. These fixtures use seed 83, previously studied in other diagnostics. We excluded them from the new fits and monitors. The confirmation seeds remained sealed.

For each menu we compare the population of the selected order with the largest population that menu could deliver after one decision. **Miss** gives each decision equal weight in people per 100 opening residents. **Pooled miss** gives every opening resident the same weight. Lower is better. Wins count any first-place answer, including ties, on the 104 map decisions whose orders made a population difference. State and action-effect errors are mean absolute errors across observed channels on the training scale. Correct sign considers only nonzero population effects relative to continuity. The first row is a zero-change forecast, which chooses continuity by tie-breaking. Uniform over distinct orders misses 10.14.

| Training | State MAE | Effect MAE | Correct sign | Wins / 104 | Miss | Pooled miss |
|---|---:|---:|---:|---:|---:|---:|
| Continuity | 0.391 | 0.117 | — | 19.0 | 9.44 | 7.70 |
| Narrow | 0.289 | 0.141 | 57.5% | 33.0 | 9.06 | 11.38 |
| Varied | 0.271 | 0.125 | 68.7% | 45.4 | 5.96 | 6.01 |
| Refresh | 0.259 | 0.126 | 68.8% | 47.4 | 6.02 | 6.60 |
| Scripts | 0.235 | 0.109 | 71.6% | 52.0 | 5.37 | 6.06 |
| Expert | 0.243 | 0.118 | 67.8% | 58.9 | 4.46 | 3.25 |
| Visited | 0.240 | 0.111 | 70.9% | 49.4 | 5.59 | 6.55 |
| DAgger | 0.246 | 0.120 | 64.0% | 49.2 | 6.43 | 8.99 |
| Own | 0.239 | 0.110 | 71.4% | 48.1 | 5.67 | 6.26 |
| Relabel | 0.245 | 0.120 | 62.8% | 55.0 | 5.32 | 4.72 |
| Dose | 0.240 | 0.113 | 68.4% | 56.9 | 5.23 | 5.40 |
| Mechanisms | 0.243 | 0.120 | 67.2% | 55.4 | 5.42 | 6.30 |
| DAgger 75% | 0.246 | 0.119 | 64.8% | 52.2 | 6.14 | 7.77 |
| Own 75% | 0.240 | 0.111 | 70.7% | 48.1 | 5.67 | 6.51 |
| Expanded ridge | 0.368 | 0.162 | 70.8% | 38.0 | 6.75 | 6.62 |
| Expanded Extra Trees | 0.276 | 0.125 | 56.3% | 37.5 | 9.05 | 8.49 |

**The teacher works differently on different histories.** On these fixed inspection maps, teaching the set of best immediate orders lowered mean miss in seven of eight pairs trained on scripted visits, six pairs trained on Own visits and three pairs trained on DAgger visits. In every one of the 24 matched comparisons the extra set loss made effect MAE worse. Scripts, Visited and Own have similar effect errors and each beats zero. Expert made better population choices than Scripts on average while its .118 effect error marginally exceeded zero's .117. The training signal and the decision rule deserve separate tests.

DAgger's largest problems were on the mature starts. On age 6, 21 and 51 maps its mean misses were 3.57, 3.98 and 11.74. For Expert the corresponding values were 3.27, 4.01 and 6.12. The opening populations ranged from two to 5,182. Even excluding the seven openings under 50 people, DAgger missed 6.16 and Expert 4.21. Population weighting reverses DAgger's advantage over continuity, from 6.43 versus 9.44 per decision to 8.99 versus 7.70 pooled. These rows share worlds and ancestors.

### Did better inspection choices carry over to play?

**The immediate-winner teacher lowered equal-start closing population per 100 in 21 of 24 pairs.** That included 15 of the 16 pairs with better inspection choices and six of the eight without an inspection gain. Twelve of those 16 gains also came with lower welfare per person-year. On population-weighted comparisons there were 16 losses among 18 gains and five among six without a gain. Giving the curriculum more strategies had a different pattern. In all eight pairs, Varied improved over Narrow on both immediate choice and equal-start closing population.

Each row compares the same four encoders and two initializations. The first three rows add the teacher while holding the training visits fixed within each pair. Count an inspection gain when mean population missed falls on the 144 scripted decisions. Among those gains, count reversals when the same fit finishes with fewer linked people per 100 across nine starts in the [original six-decision play](THREE_GRAPH_DAGGER_PLAY.md). The last two columns repeat both comparisons weighted by opening people.

| Change | Inspection gains of 8 | Fewer people among gains | Lower welfare among gains | Pooled gains of 8 | Fewer people pooled among gains |
|---|---:|---:|---:|---:|---:|
| Expert vs Scripts | 7 | 7 | 6 | 8 | 7 |
| DAgger vs Visited | 3 | 2 | 1 | 4 | 3 |
| Relabel vs Own | 6 | 6 | 5 | 6 | 6 |
| Varied vs Narrow | 8 | 0 | 1 | 7 | 1 |
| DAgger 75% vs DAgger | 6 | 5 | 3 | 6 | 5 |
| Own 75% vs Own | 4 | 2 | 2 | 4 | 2 |

To reproduce, filter [inspection](../evidence/three-graph-elder/opportunity/dagger/inspection.csv) to `cross`, `maps`, one decision and the four individual encoders. Join the four hyphen-separated run fields to `policy` in [live](../evidence/three-graph-elder/opportunity/dagger/live.csv) on `maps`, `common`. Pair by encoder and initialization. Compare `regret100` with `relative` and `welfare`, then `pooled100` with `pooled`. There were no ties on these measures.

This retrospective check compares a unilateral choice with repeated joint control. The policies encounter different states and can change one another's outcomes. The counts show why an improvement on scripted decisions alone is a poor stopping rule here. They cannot establish that a particular first order caused a later loss. The pairs share data and worlds.

### Architecture and initialization

Mean miss over the two initializations shows why a single ranking is misleading. The last row takes the mean of two models' scores **before** selecting an order. It uses both networks at inference.

| Encoder | Narrow | Varied | Scripts | Expert | Visited | DAgger | Own | Relabel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat MLP | 8.69 | 6.42 | 6.07 | 4.46 | 5.75 | 6.66 | 5.83 | 4.96 |
| GNN | 10.18 | 5.68 | 5.09 | 4.53 | 4.95 | 6.73 | 4.55 | 4.40 |
| Combined | 8.16 | 5.34 | 4.27 | 3.59 | 6.19 | 7.40 | 6.21 | 6.50 |
| Transformer | 9.19 | 6.39 | 6.05 | 5.28 | 5.48 | 4.92 | 6.08 | 5.42 |
| GNN + transformer mean | 8.80 | 5.62 | 4.69 | 4.98 | 4.14 | 5.62 | 5.06 | 3.95 |

Varied beat Narrow on miss and effect error in all eight pairs across the combined map panel. By shape the miss improved in six pairs on Continents, eight on Pangaea and seven on Archipelagos. The teacher on scripted visits was less consistent. Expert improved on Scripts on Pangaea and Archipelagos but missed 6.76 against 6.23 on Continents.

Adding the teacher to training on DAgger visits changed the transformer and GNN results on these scripted inspection maps in opposite directions. Relative to Visited the transformer improved from 5.28 and 5.68 to 4.58 and 5.27. The GNN moved from 5.19 and 4.70 to 6.87 and 6.59. The combined model had a low 3.59 with the teacher on scripted data and a high 7.40 under DAgger. A change of training history and supervision can shift results more than a change of encoder. [Individual initializations and groups](../evidence/three-graph-elder/opportunity/dagger/inspection.csv) include each age and world shape.

### How much choice did the additional programs add?

The six crossed programs were needed to reach the best one-step outcome in 22 of 144 map decisions. On those 22, Own found a winner 10.5 times on average, Visited 10.25, DAgger 6.88 and Expert 6.63. Higher overall population scores do not imply that a model took better advantage of the novel options. In the towns just five of 72 decisions distinguished immediate population. On all five, Expert, DAgger and Relabel reached a maximum in every fit. None required the new programs.

In the separate [49-program comparison](../evidence/three-graph-elder/opportunity/dagger/README.md#does-a-wider-menu-break-the-forecasts) on **development** cases, production supplied all 23 new map maxima. Going from 13 to 49 proposals made another 8.59 people per 100 available to an oracle. DAgger recovered 7.11, Expert 7.04 and expanded ridge 10.02, including recovery of previous misses. Their remaining misses were 6.19, 4.27 and 3.58. Ridge also missed 6.75 on the 13-way inspection maps, versus 4.46 for Expert. This supplement varies the number of proposals while keeping each of 72 sparse states fixed. It cannot test resistance to irrelevant graph nodes.

### Was one favorite strategy enough?

On the 144 map decisions, repeating `social-insurance` was the best single named program **in hindsight**. It missed 7.49 people per 100, or 3.32 pooled. This is an optimistic reference on these states. The program still responds to each village's public inputs.

The [reassignment check](../evidence/three-graph-elder/opportunity/dagger/adaptation.csv) preserves how often a predictor chose each name. We apply that same mix independently of the village, computing the exact expected miss. The age-matched column restricts reassignment to maps of the same starting age. The last two columns repeat the age-matched test on just the 109 menus with all 13 orders distinct. This removes one way in which tie-breaking could imitate adaptation.

| Training | Selected | Reassigned | Age-matched | Selected, distinct | Age-matched, distinct |
|---|---:|---:|---:|---:|---:|
| Narrow | 9.06 | 11.02 | 10.69 | 8.97 | 10.42 |
| Varied | 5.96 | 10.29 | 9.59 | 6.32 | 9.27 |
| Scripts | 5.37 | 10.83 | 10.17 | 5.91 | 9.63 |
| Expert | 4.46 | 10.10 | 9.65 | 4.55 | 9.08 |
| Visited | 5.59 | 10.89 | 10.29 | 6.05 | 9.72 |
| DAgger | 6.43 | 10.79 | 10.40 | 6.72 | 10.14 |
| Own | 5.67 | 10.95 | 10.26 | 6.15 | 9.81 |

Every DAgger fit beat age-matched reassignment on both panels under equal decision weighting. Six of eight beat the best fixed name across all maps, three of eight on distinct menus and none of eight with all map populations pooled. All eight Expert fits beat the fixed name under equal weighting on either panel. Six beat it on the pooled full panel. There is evidence that **where** the model applies its strategy matters. The large errors still deserve separate attention.

In the towns, simply repeating `commons` achieved zero immediate miss. Expert chose it 97.9% of the time and DAgger 95.5%. In [48 of 53](../evidence/three-graph-elder/opportunity/dagger/teacher.csv) town menus with an actionable two-step import difference, every order was tied on immediate population. This objective accepts a near-constant rule even when trade matters.

The teacher can also conflict with its own later objective. On 131 map menus the second-step populations differed. On 28 of them **none** of the immediate winners maximized later population, on 49 only some did and on 54 all did. On 31 of 49 map menus with different two-step imports all of the immediate winners missed the import maximum. These comparisons use the prescribed continuation and the [quantity-specific tolerances](THREE_GRAPH_DAGGER.md#separate-test-of-delayed-economic-feedback). They do not identify a welfare objective.

### The cost of moving the wrong workers

The coastal program accounted for 80 of 1,152 DAgger choices on these maps and **43.7%** of their total missed people. For the two GNN fits that share was 22,622 out of 28,544. This measure counts the gap to the best original alternative every time a model chose the program. In some states the proposed transfer could not happen.

Pair each DAgger choice with the Visited choice of the same architecture and initialization on the same menu. Either predictor chose the coastal program in 115 pairs, including nine where both did. Those 115 account for 0.630 of the 0.836 excess miss per 100 for DAgger. With population weights their contribution is +2.969, while the remaining pairs contribute −0.535. This breakdown was motivated by the errors and cannot estimate the effect of changing the policy.

In a [follow-up after seeing these errors](../evidence/three-graph-elder/opportunity/dagger/union/README.md) we took every opening that could support exactly the same increase in fishing staff from either farmers or stewards. We fixed claims, work requests and peers. On 48 such openings, drawing farmers instead of stewards raised first-step population on 33, tied on 12 and lowered it on three. The average gain was 7.76 per 100. After two decisions it was 7.80. At the second endpoint the average welfare difference on 44 complete pairs was slightly negative.

Using farmers was also **worse than continuity** by 1.01 per 100 at the first decision. On one start it lost 529 people versus drawing stewards. The practical question is which opportunity the village gives up by moving each worker, including whether the extra fishing crew pays at all. We left the original menu and play tests unchanged.

## What did the forecasts learn?

The [old panel](../evidence/three-graph-elder/opportunity/dagger/inspection.csv) contains 821 map decisions with historical **joint** interventions. Peers may change when the focal order changes. Each horizon uses its own population forecast to select the initial intervention with a prescribed continuation. Six-step accuracy here is a different question from choosing afresh for six steps in live play.

The labor stress set instead fixes peers on 115 of the earlier openings. The estimate is the predicted population difference when the full crew in the fields intervention moves from stewardship to farming with other choices fixed. The true mean was **−734.1 people**. A negative sign in that column is appropriate. The price column is the two-step error in cumulative food imported in physical units, high minus low valuation, on the 72 new town decisions. In both contrasts the zero forecast estimates no effect.

| Training | Old maps, 1 | Old maps, 6 | Six-step state | Six-step effect | Labor miss | Steward loss estimate | Price effect MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continuity | 8.54 | 43.08 | 0.493 | 0.169 | 0.93 | 0.0 | 24.07 |
| Narrow | 8.29 | 41.34 | 0.386 | 0.195 | 9.44 | 2.8 | 23.64 |
| Varied | 6.62 | 39.28 | 0.371 | 0.188 | 2.70 | -332.7 | 22.62 |
| Refresh | 6.19 | 38.10 | 0.362 | 0.190 | 1.15 | -430.4 | 23.17 |
| Scripts | 6.02 | 38.39 | 0.363 | 0.187 | 0.97 | -458.8 | 21.42 |
| Expert | 5.70 | 39.11 | 0.367 | 0.190 | 1.22 | -445.1 | 21.46 |
| Visited | 5.77 | 38.28 | 0.363 | 0.187 | 1.15 | -399.5 | 21.54 |
| DAgger | 5.96 | 38.92 | 0.366 | 0.191 | 3.36 | -318.1 | 21.69 |
| Own | 5.84 | 38.58 | 0.362 | 0.187 | 1.08 | -411.9 | 21.62 |
| Relabel | 5.98 | 39.64 | 0.364 | 0.190 | 1.87 | -329.0 | 21.67 |
| Dose | 5.93 | 38.55 | 0.363 | 0.188 | 1.53 | -386.3 | 21.64 |
| Mechanisms | 5.88 | 39.04 | 0.365 | 0.192 | 1.98 | -338.1 | 21.92 |
| DAgger 75% | 5.91 | 38.88 | 0.365 | 0.190 | 2.57 | -353.5 | 21.62 |
| Own 75% | 5.83 | 38.35 | 0.362 | 0.187 | 1.20 | -416.8 | 21.70 |
| Expanded ridge | 6.35 | 37.51 | 0.482 | 0.241 | 1.05 | -467.6 | 21.69 |
| Expanded Extra Trees | 7.83 | 41.88 | 0.390 | 0.180 | 1.27 | -225.5 | 23.52 |

The networks learned where the state tends to go much better than they learned the effect of changing a single decision. On the older map panel every neural group beat zero on six-step state MAE while missing zero's .169 benchmark on action differences. Predicting no intervention effect is a demanding comparison where many quantities never move. On the isolated labor choices every group average still missed more than continuity. They often understood the sign and understated the damage.

### Trade and hidden supplier behavior

In the crossed towns a price change had no immediate food-import effect. By the second step its average high-minus-low effect was +24.07 food, with 47 active examples, all positive. All eight Scripts, DAgger and Mechanisms fits got those 47 signs right. A predictor that always says “positive” does that too. Their estimated means were 8.59, 8.82 and 20.48 respectively. Mechanisms was closer in mean while its individual errors were a little larger than Scripts'. When asked to maximize imports specifically, Mechanisms gained 20.41 food over continuity. When its deployed selector maximized first-step population it gained 0.78 food on the same openings. The import-maximizing Mechanisms fits chose `merchant` in 575 of 576 selections. Even repeating `high-test` everywhere gained 20.86. Increasing imports is a diagnostic question. No reward for imports was trained.

The [separate cattle study](../evidence/three-graph-elder/opportunity/dagger/README.md#what-survived-the-inspection) supplies trades absent from the main visits. Across 180 inspection queries, a high bid changed two-step animal trades by 1.49 on average. Each architecture's signed mean forecast was within .001 animals of zero. A dedicated frozen-feature regression reached .81 MAE, against .78 on random features and 1.28 for the multitask tree baseline with cattle examples. Under an intermediate bid the cattle readout missed .90 against .73 from predicting no change. In all 36 paired histories the current encoded buyer inputs still matched at the decision after repricing. In nine pairs the price-sensitive outcome differed. No memory-free model can distinguish those paired inputs.

### Production and institutions

On the [earlier mechanism tests](../evidence/three-graph-elder/opportunity/dagger/mechanics.csv), raising civic focus from low to high changed stratification at the first decision on all 199 examples. Its MAE was .182 for zero, .047 for Scripts and .056 for DAgger. Only three of those interventions changed immediate linked population. Population MAE was 1.17 for zero, 7.41 for Scripts and 22.75 for DAgger. Recognizing an institutional change does not establish how it affects the population.

Adding materials to a staffed work order changed housing material stocks on 240 of 821 first steps but changed actual housing stocks on only 24. The Expert model average improved on zero for material effects, 44.96 versus 56.05 units, and missed more on housing effects, 12.23 versus 10.22. The [development report](THREE_GRAPH_DAGGER_DEVELOPMENT.md#what-wave-three-added) also shows how little independent irrigation exposure was available. This evidence does not establish the value of long-term investment.

### Can the models find a better order when asked about a specific need?

The [seven delayed questions](../evidence/three-graph-elder/opportunity/dagger/QUANTITIES.md) use the same forecasts and observed alternatives. Each output ranks the orders for its own quantity. Mechanisms and Dose saw identical DAgger histories and had the same reduced coefficient for first-step winners. Mechanisms added the seven further winner sets.

* **Fish harvest** improved over Dose in every pair on both domains. On maps the average two-step gain over continuity rose from 240 to 1,219. Using the single best fixed program in hindsight gave 1,153 and choosing with perfect information could give 2,378. Effect MAE got worse, .181 against .096 for Dose and .074 for zero. Learning to rank the orders did little to calibrate the quantities.
* **Gross food** improved in all eight pairs on towns, from +16.63 to +41.73, above the best fixed name at +36.15. On maps each architecture's average output-maximizing choice still produced less food than continuity. The mean loss was 2,508.
* **Housing adequacy** on towns declined in all eight pairs, from −.0012 to −.0237 relative to continuity. On maps it improved in six. The elapsed time represented by two decisions differs substantially by domain.

These are diagnostic choices on a fixed menu. The live selector always used first-step population.

### A public encoding limit

We found a pair of distinct orders with identical encoded inputs in the scripted inspection menus. On row 11, owner 15 at decision four of the age-six Continents start, `water` and `cooperative` sent a party to different targets and destinations. The [party fields](../src/anthropocene_rl/three_graph/transition_records.py#L447-L459) encode priority counts and people. They omit the particular target and destination. On both paths population was three at the first endpoint and two at the second. The second area differed by .01444. No model using this encoding could recover that difference. A future interface test should compare the public semantics of candidate destinations without introducing arbitrary identifier values as features.
