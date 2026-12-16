# Can the Elder learn what its orders do?

**Several strategies helped every neural model distinguish the effects of orders.** On the same 821 map openings, both initializations of each of the four networks improved their one-decision state error, intervention error and population choices. The evidence for generalizing to new combinations is weaker. In particular, transferring a crew between farming and herding was much harder than distinguishing two complete economic programs. The ability to match a later outcome to an order faded as time passed.

These are local supervised experiments on [the common simulator interface](https://github.com/GeeseGaggle-211/Anthropocene/tree/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2). The [protocol](THREE_GRAPH_STATE_PREDICTION.md) gives the schedules, data flow, code, limitations and replay commands. The [evidence guide](../evidence/three-graph-elder/opportunity/transitions/README.md) links the underlying measurements, including the two initializations separately. The [preceding study](THREE_GRAPH_FORECAST_RESULTS.md) used a different policy and action generator.

## What to take forward

**Keep both attention models in the comparison.** They learned some effects beyond a lookup of the strategy and the size of the workforce transfer. Neither consistently beat simpler models at deciding when an extra input pays for itself. The training targets, the orders available to the Elder and what it sees after acting all affect the result.

| Question | Most informative check | Finding |
|---|---|---|
| Do different strategies help? | [One decision](#one-decision-on-the-maps) and [matched villages](#did-the-networks-just-memorize-six-strategies) | Given the same style and intended strength, swapping villages' forecasts still raised error. By decision two a simple strategy table was more accurate than either attention network. |
| Did the forecasts capture opportunity cost? | [Equal crews](#equal-workers-from-the-same-job) and [material gathering](#do-the-models-know-when-extra-material-labor-pays-back) | Both learned some order-specific differences and missed most cases where the preferred input changed over time. |
| Can the Elder learn exchange? | [Changing suppliers](#distinguishing-suppliers-who-enter-and-leave-a-market) and [livestock bids](#how-much-do-purchase-examples-help) | Receipt detail, positive trade examples and knowing when an order can take effect matter. The seller's hidden next decision is unavailable. |
| Can these scores control a village? | [Repeated play](#repeated-play-against-the-simulator) and [production choices](#was-it-the-training-or-the-available-choices) | Expanded options and production exposure closed part of the gap. At decision six the GNN reached 72.9% of native population and the transformer 68.8%. Flat reached 74.3% and ridge 71.8%. |
| Which targets are missing? | [Housing](#can-asking-for-fewer-materials-get-more-housing-built) and [work receipts](#do-the-45-predictions-contain-enough-about-work-and-services) | A closing stock can hide the gross work done, a binding input and foregone assembly. Direct public features recovered omitted services more accurately at the first step. |
| How far ahead can we trust a prediction? | [Replanning](#does-aiming-further-ahead-improve-repeated-decisions) and [600 simulated years](#how-much-does-one-order-tell-us-about-the-next-600-years) | Both attention networks predicted long-run state levels better than persistence. At 600 years neither beat zero effect on any of 45 matched opening targets. |
| Can the Elder predict a new decision late in those histories? | [Fresh public observations](#can-a-fresh-observation-rescue-the-forecast) | Varied training reduced one-step effect error at all three dates. Near year 600 the two attention models beat zero on the same five effects. |
| Does the continuation matter? | [Native handoff](#would-the-first-orders-work-with-a-different-future-policy) and [failed automatic plans](#what-stopped-34-handoffs) | Changing the future rule reversed 218 of 418 nonzero population differences at 600 years. Standing pasture destinations caused 34 refusals. |
| Can the models distinguish specific civic choices? | [Separate instructions](#can-the-elder-separate-civic-choices-from-economic-style) | Isolated examples helped both attention networks estimate combinations of policies. Substituting them for six economic programs made other choices worse. |
| How should the Elder interpret fission? | [Native split decisions](#why-did-discouraging-fission-produce-more-splits) | Reissuing Discourage led to 881 splits versus four for Encourage across the crossed paths. Names alone do not capture crew sizes or the required gain. |
| Do effects persist if an Elder keeps the same policies? | [Renewal](#what-if-civic-instructions-are-renewed-throughout-the-600-years) | At 600 years the gap in stratification between the two extremes averaged −.005 for one initial order and +1.193 under repeated instructions. Both models learned part of the sustained difference. |
| What is a worker worth? | [One change at a time](#what-happens-if-only-the-workforce-changes) | For the same herding job, using farmers instead of stewards preserved an average 761 people. Both attention models underestimated this cost. |
| Does learning transfer to a missing strategy? | [Withholding one program](#what-happens-when-a-strategy-is-missing-from-pretraining) | On that program the GNN and transformer lost most of the advantage of varied training. Accuracy on the other five held up. Borrowing stewards for farming accounted for most of the population missed on fields. |

**Recommended next curriculum.** Keep both attention encoders, the flat and combined controls and the simple means. Combine varied policies with paired examples that independently vary the source job, recipient, size and duration of an intervention. Keep trade terms and other workers fixed for part of each set, then vary the neighbors' responses. Include zero effects, refusals and costs to the source activity. Retain next-state levels, differences between orders, and separate targets for gross production and services. Compare stated commitments with one-time instructions at the same physical dates. Reobserve before predicting the next action. These are proposals for a future evaluation. The current fits used specific schedules and targets, detailed below.

Results apply to these local histories only. **Do not promote the population score to a reward or use these trials to select a deployment architecture.** An independent diagnostic review checked the withheld-program comparisons, worker transfers, sustained-policy contrasts and fission replay. The main corrections distinguish pooled from per-seed metrics, separate stocked villages, and identify the one transformer fit that beat zero on the staffing menu. This was an advisory review. [Check the archive locally](THREE_GRAPH_STATE_PREDICTION.md#check-the-published-evidence-without-fitting).

## How we varied the teachers

The rules generate possible decisions. The simulator supplies the targets. No model sees a teacher ID or gets credit for copying a teacher. The networks predict the resulting economic and demographic state for a proposed order, including trade terms. They also learn differences between two orders from the same opening. One output can therefore be checked against several kinds of evidence.

| Intervention source | Economic intent | Examples of controls when available |
|---|---|---|
| Continuity | Preserve staffing and feasible work | Reconstruct explicit work and prices, keep permitted upkeep, reset some standing instructions |
| Single strategy | Cover shortfalls, otherwise build | Shift to fields and tools under stress or builders, materials and housing otherwise. Vary the transfer from 6% to 26% in six strengths. |
| Fields | Cultivation and water | Farmers, farm tools, canals and traction |
| Pastoral | Manage a herd | Herders, breeding, livestock bids, away pasture and access terms |
| Water | Fishing and fallback gathering | Fishers, grounds, tools, weirs and exploitation shares |
| Capital | Concentrate construction | Housing and kiln work, canal requests, centralized civic focus, restricted immigration, discourage fission |
| Commons | Support collective services | Stewards, sanitation and civic upkeep, communal focus, open immigration, encourage fission |
| Merchant | Earn through materials and exchange | Wood and stone, tools, expeditions, livestock sales and higher willingness to pay for food |

Policy details are in [the public scripts](../src/anthropocene_rl/three_graph/transition_policies.py). Assignments transfer actual available workers. If a recipient, project or site cannot be used, the program may differ elsewhere or produce the same request as continuity. The simulator still settles trades, applies productive limits, consumes inputs and executes migration and fission. The [governance](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L8-L9) and [fission](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Fission.cs#L10) options are requests. A civic orientation does not determine eventual inequality.

The **narrow** curriculum offers continuity plus the single strategy at all six strengths. The **varied** curriculum uses continuity plus the six named styles, rotating the same strengths. This changes the correlation among actions, the strategic range and the outcomes seen in training. A difference between the two cannot be attributed to the number of teacher identities alone.

* Each fit sees seven proposals at the same 1,283 openings. That is 8,981 slots per curriculum, with 8,979 distinct narrow and 8,980 distinct varied requests within openings. After public compression, the counts are 8,936 and 8,978. Some movement destinations collapse to the same record.
* Both include farming, gathering, fishing, husbandry, production and trade. On the initial map branches the varied scripts generated 725 founder records with expedition delivery and 19 with traction use. Both counts were zero for the narrow collection. There was no observed livestock exchange in the primary fitting runs, even with later intervals included. The [cattle test](#how-much-do-purchase-examples-help) examines that gap directly.
* Inspection uses a common 16-way menu, including four individual job transfers, two price edits, work suspension and a new mixed program. The 821 map and 72 town observations give 14,288 slots. There are 13,110 distinct requests within openings and 13,106 distinct public encodings. We keep the 1,178 requests identical to continuity in their original positions.
* Across fitting and inspection there were 3,288 joint branches with 19,728 successful settlements of a simultaneous turn. The two fit curricula share the continuity trajectory. The four prefixes per map opening use three more decisions under native or previously frozen graph, flat and combined controllers. All 108 historical comparison points on the inspection maps replayed, including 81 from the learned prefixes. The subsequent intervention and future policy are new.
* On maps the intervention changes multiple owners' orders simultaneously. The six bundled strategies rotate independently by owner. A local option can label a different physical profile for each owner. The town forks and selected single-village forks isolate changes to one owner's first request. The continuation after that first request follows the same public rule on the state actually reached. Later orders can differ.

Every supervised neural fit used the same 768 updates, 16 whole menus per batch, paired optimizer seeds 73 and 79 and final weights. Historical starts and simulation fits used the same two seed identities. Seed 83 is reused for inspection, including an additional geography. These measurements share histories, villages and futures. They cannot establish readiness or select a model. There was no reward optimization, PPO, critic training, model search, simulator modification or release of confirmation seeds.

## Predicting outcomes versus making a decision

There are 45 targets per horizon. They include stocks, production, trade, demographics, pasture, institutional indicators and welfare. Errors below use changes from the opening in standardized inverse-hyperbolic-sine units. **State error** measures a forecast of an outcome. **Effect error** measures the difference from the continuity forecast against the realized difference from continuity. **Retrieval** asks which of the 16 predictions is closest to an observed next state on its available fields. Tied nearest predictions share credit. Uniform retrieval is 6.25%.

**Population regret** is the number of people missed relative to the best offered alternative at that horizon, including descendants. The predictor picks the largest standardized population forecast, with the first exact maximum winning. This is a ranking probe. It gives no reward for imitating the native planner. On maps, each alternative was settled as part of a whole profile. Adding together the best local outcomes can give an infeasible village combination.

Unless marked as pooled or shown by seed, neural and tree results average **metrics** over two paired fits. In repeated play we instead average the **scores** before taking an action. The GNN uses the Elder's directed sparse attention. The transformer uses position-free semantic self-attention. They share public record content and forecast targets, with explicit endpoint pairs additionally available to the graph. The combined model fuses the graph and flat pathways in one network. The attention mean averages transformer and GNN predictions without another fit. The [model definitions](../src/anthropocene_rl/three_graph/transition_model.py) are small diagnostic encoders. They do not include the recurrent transformer in [learner PR #15](https://github.com/GeeseGaggle-211/Anthropocene-RL/pull/15), a learned action sampler or an institutional memory update.

### One decision on the maps

Read each arrow as narrow → varied. Lower error and regret are better. The rightmost column divides each opening's regret by its own starting population before averaging. The [per-origin table](../evidence/three-graph-elder/opportunity/transitions/map-origins.csv) also gives pooled rates. A decision on these maps lasts 13.14–20.00 simulated years.

| Predictor | State error | Effect error | Retrieval | Regret in people | Regret per 100 |
|---|---:|---:|---:|---:|---:|
| Flat MLP, 607,700 parameters | .266 → .252 | .1127 → .0967 | 10.9 → 23.2% | 74.24 → 51.85 | 7.57 → 6.57 |
| GNN, 84,930 | .244 → .230 | .0944 → .0817 | 16.8 → 25.6% | 86.00 → 38.28 | 9.50 → 5.82 |
| Transformer, 74,554 | .241 → .223 | .0956 → .0809 | 18.3 → 26.4% | 63.33 → 44.59 | 7.67 → 6.68 |
| Graph + flat, 669,282 | .246 → .224 | .1017 → .0845 | 15.3 → 26.6% | 91.22 → 43.56 | 8.22 → 6.13 |
| Attention mean | .228 → .212 | .0903 → .0762 | 18.6 → 27.3% | 80.99 → 46.07 | 8.55 → 5.99 |
| Extra trees | .268 → .256 | .1131 → .1063 | 8.8 → 17.6% | 78.32 → 69.88 | 7.75 → 7.24 |
| Ridge | .720 → .383 | .5800 → .1615 | 9.7 → 18.9% | 63.71 → 33.60 | 7.47 → 6.18 |
| Action-blind ridge | .410 → .394 | .0832 | 6.25% | 39.87 | 8.54 |
| Fit mean | .370 → .389 | .0832 | 6.25% | 39.87 | 8.54 |
| Persistence | .358 | .0832 | 6.25% | 39.87 | 8.54 |
| Uniform choice | — | — | — | 70.29 | 9.14 |

**The models learned order-specific information.** Reassigning the varied forecasts at random among the 15 alternatives within each opening increased the GNN's effect error from .0817 to .1345 and the transformer's from .0809 to .1319. The attention mean moved from .0762 to .1290. Predicting zero effect scored .0832. The latter comparison is much tougher because many changes have a very small effect or none. The attention mean's improvement over zero was about 8.4%.

**Lower forecast error did not guarantee lower regret.** Ridge predicted one-step population with mean absolute error of 99.06 people, compared with 78.03 for the GNN and 74.00 for the transformer. Yet it lost fewer people in the mean ranking comparison. The ranking changes again when giving equal weight to a percentage point in a small or large village. Across the nine geography-by-start groups, varied pretraining reduced regret per 100 for the GNN in eight and for the transformer in seven, averaging their two fits within each group. Group counts describe these worlds only.

**Most proposals left first-step population unchanged.** Among 12,315 map comparisons with continuity, only 3,525 changed first-step population by one person or more. Of these the GNN predicted the direction correctly in 55.6% → 63.8% and the transformer in 52.7% → 61.2%. The varied flat and combined predictors both reached about 66.4%. Direction gives no credit for a tie. A constant prediction picks continuity under the first-maximum convention and receives zero directional credit on changes.

### What survived the passage of time?

Figures below use the varied fits. The same map population comparisons move from 3,525 active first-step effects to 8,431 at the sixth step. An observed action becomes harder to recover from later states even as more actions have detectable consequences. A food stock, a birth count and a past trade can retain different amounts of information about the same early choice.

| Decisions after order | 1 | 2 | 3 | 6 |
|---|---:|---:|---:|---:|
| Median elapsed map years | 17.03 | 33.90 | 50.60 | 99.76 |
| GNN retrieval | 25.6% | 21.5% | 17.8% | 12.7% |
| Transformer retrieval | 26.4% | 21.2% | 17.7% | 12.5% |
| Attention mean retrieval | 27.3% | 22.0% | 18.1% | 12.9% |
| GNN effect error | .0817 | .1161 | .1350 | .1809 |
| Transformer effect error | .0809 | .1170 | .1356 | .1814 |
| Attention mean effect error | .0762 | .1122 | .1312 | .1774 |
| Zero-effect error | .0832 | .1119 | .1273 | .1686 |
| Continuity regret, people | 39.87 | 109.15 | 155.40 | 245.07 |
| Flat regret | 51.85 | 95.99 | 130.23 | 252.89 |
| GNN regret | 38.28 | 92.91 | 155.46 | 266.46 |
| Transformer regret | 44.59 | 91.14 | 159.72 | 289.02 |
| Graph + flat regret | 43.56 | 95.75 | 133.20 | 264.45 |
| Attention mean regret | 46.07 | 104.49 | 161.27 | 273.02 |
| Ridge regret | 33.60 | 89.77 | 140.24 | 245.93 |
| Tree regret | 69.88 | 148.00 | 215.29 | 313.65 |
| Uniform regret | 70.29 | 145.26 | 207.54 | 308.93 |

The six-decision GNN and transformer still beat randomly reassigning their predictions (.1976 and .1971 effect error respectively). Both lose on average effect error to predicting no effect. Both still forecast the state better than persistence (.371 and .370 versus .493). Their population regret is higher than continuity in absolute headcount, yet lower when averaging per 100 residents across openings (37.39 and 38.41 versus 43.08). Evaluation weights matter.

The starts also differ. The maps contribute 210 openings at year 180, 303 around years 458–461 and 308 around years 907–914. Median linked populations are 134, 830 and 1,409. Varied GNN first-step regrets at these dates are 2.06, 30.60 and 70.54 people. Transformer regrets are 3.00, 29.34 and 87.96. Continuity gives 8.11, 38.18 and 63.18. The oldest starts can reverse the apparent value of acting.

### Which parts of pretraining helped?

The table compares matched diagnostics on the varied training set. "State only" still sees the request and predicts its future. It drops the explicit loss on the difference versus continuity. "Next only" trains on the first settlement. "No bands" removes the simulator's projections for both orders. Errors and crew direction rates are for one decision. The two numbers on the right are separate initializations.

| Encoder and loss | State error | Effect error | Population direction on crew edits | Regret 73 | Regret 79 |
|---|---:|---:|---:|---:|---:|
| GNN, joint | .230 | .0817 | 60.1% | 39.74 | 36.83 |
| GNN, next only | .224 | .0819 | 52.4% | 54.11 | 58.38 |
| GNN, state only | .226 | .0833 | 54.2% | 54.71 | 49.10 |
| GNN, no bands | .242 | .0886 | 52.6% | 57.35 | 47.17 |
| Transformer, joint | .223 | .0809 | 55.9% | 49.81 | 39.38 |
| Transformer, next only | .225 | .0775 | 59.7% | 38.09 | 35.23 |
| Transformer, state only | .227 | .0859 | 52.2% | 77.15 | 47.12 |
| Transformer, no bands | .241 | .0897 | 51.5% | 168.05 | 33.75 |

Explicit contrasts improve first-step choices for both attention models relative to state loss alone on both seeds. Training beyond one decision helps the GNN's first-step ranking and hurts the transformer's here. Supplying the coarse projections reduces aggregate effect error for both. Check the transformer without bands before attributing an average ranking gain to both seeds.

The [public outlook](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L8-L24) uses powers of two around a local estimate. These bands carry no promised statistical coverage. They use [staffing and local quantities](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L86-L159). Our measured outcome includes simultaneous settlement and linked descendants. Of 13,072 available map comparisons with a public food band, 1,838 produced amounts inside it. In 5,652 of 6,215 material changes from continuity, the projected production midpoint did not change. In the ordinary towns 293 of 576 actual production amounts fell inside the band and 510 of 576 final stocks did. The [band checks](../evidence/three-graph-elder/opportunity/transitions/public-food.json) explain why an advisory input can help while making a poor substitute for outcome supervision.

## Can the models recognize a change in opportunity cost?

The varied models see whole programs during training. At inspection a separate menu contains continuity plus **only** four job shifts toward Farmer, Herder, Fisher or Gatherer. The same script can produce different transfers given the jobs present. Deploying a fishing crew can also require a ground.

| Model | Whole-program effect error, narrow → varied | Crew effect error, narrow → varied | Crew population regret, narrow → varied |
|---|---:|---:|---:|
| Flat | .1749 → .1358 | .0458 → .0417 | 54.39 → 11.69 |
| GNN | .1446 → .1167 | .0376 → .0364 | 54.85 → 15.04 |
| Transformer | .1432 → .1136 | .0392 → .0337 | 47.79 → 23.59 |
| Graph + flat | .1562 → .1203 | .0418 → .0378 | 88.73 → 18.07 |
| Attention mean | .1378 → .1085 | .0368 → .0335 | 60.72 → 14.29 |
| Ridge | .8475 → .1793 | .2365 → .0911 | 21.06 → 17.38 |
| Extra trees | .1693 → .1333 | .0404 → .0331 | 17.55 → 17.42 |
| Zero effect, choose continuity | .1305 | .0298 | 14.74 |

The error reduction is greater for the bundled programs. All models still miss the zero-effect error benchmark on crew edits. The fitted models can have very different rankings even when their crew effect errors are close. Choosing uniformly misses 34.57 people on this menu.

### Equal workers from the same job

Take only proposals that really transfer the same positive number of people from the same donor occupation. For each comparison, rank the openings by the predicted difference in outcome. The AUC is the probability that an opening favoring the second choice ranks above one favoring the first, with half credit for equal scores. A constant preference scores .5 when both signs occur. This test uses the **varied** fits. It measures conditional ranking and complements absolute error and realized regret.

| First-decision outcome | Second choice better / worse | Flat | GNN | Transformer | Graph + flat | Ridge |
|---|---:|---:|---:|---:|---:|---:|
| Farmer vs Herder, population | 10 / 20 | .752 | .593 | .623 | .833 | .650 |
| Farmer vs Herder, production | 37 / 45 | .520 | .636 | .557 | .791 | .535 |
| Farmer vs Fisher, population | 46 / 27 | .514 | .506 | .488 | .517 | .506 |
| Farmer vs Fisher, production | 99 / 55 | .595 | .565 | .557 | .493 | .417 |
| Whole fields vs pastoral program, population | 189 / 173 | .829 | .778 | .694 | .796 | .811 |

There were 122 comparable farmer and herder pairs, 170 farmer and fisher pairs and only 12 farmer and gatherer pairs. For that last pair just one population difference was material. Its population AUC is undefined. The last row provides context across all 821 openings and has different controls and amounts. The farming and herding bundles change prices and technology-dependent requests as well as staffing.

**A good rank can still make expensive mistakes.** On farmer versus herder population, the combined predictor missed 4.16 people per comparable opening. The better fixed side in hindsight missed 2.52. The model favors the better option in a fraction of cases without necessarily knowing which losses are large.

Of 29 farm and herd comparisons with material population differences at both the first and sixth decisions, 11 reversed direction. The varied GNN identified both signs on 5 and 0 of those 11, the transformer on 3 and 5, graph + flat on 0 and 3, and flat on 0 and 1. This test counts the two fits separately. For the richer whole-program comparison 135 switched. The GNN averaged 23 correct reversals and the transformer 35. Simultaneous peers can contribute. Neither panel directly identifies a specific cultivation threshold or isolates marginal soil quality. The [targeted farm and herd study](THREE_GRAPH_FARM_HERD.md) varies those constraints directly.

## Transfer to earlier proposal menus

We checked the public views, each request, its plan forecast and the native outcome against the [earlier archive](THREE_GRAPH_PREVIEW.md#selecting-the-highest-score). There are 384 decisions, with 240 map and 144 town decisions. The short lists contain 4,595 original proposals. The extended lists contain 10,424 proposals, including explicit crew and project alternatives. The old menus use different opening dates, first peer orders and continuation semantics. Only first-step linked population divided by opening population is compared. This is a retrospective comparison on the reused inspection seed.

For the new models, calculating a request difference uses a reference. We use the old `keep-3` proposal and its public projection. This entails one additional public query outside the original short list at 381 of 384 decisions. It never makes that proposal eligible when it is outside the list. No realized reference outcome enters the forecast. For this transfer check exact top ties share equal credit, matching the earlier evaluation.

| Predictor | Original regret per 100, narrow → varied | Extended regret per 100, narrow → varied |
|---|---:|---:|
| Flat | 5.89 → 6.71 | 7.23 → 4.99 |
| GNN | 7.06 → 7.84 | 8.07 → 6.75 |
| Transformer | 9.40 → 8.76 | 9.34 → 6.49 |
| Graph + flat | 9.32 → 6.49 | 10.20 → 4.92 |
| Attention mean | 8.68 → 7.65 | 9.35 → 6.28 |
| Ridge | 6.85 → 7.38 | 6.36 → 6.53 |
| Extra trees | 8.51 → 6.79 | 9.30 → 6.43 |
| Uniform or action-blind | 8.72 | 7.41 |
| Earlier flat policy, trained on the earlier distribution | 2.97 | 1.53 |
| Earlier graph policy | 3.92 | 2.12 |
| Earlier combined policy | 3.46 | 1.74 |

All four neural models improved with varied experience on the extended menus. For short menus the GNN and flat model got worse. The earlier distribution-specific policies still had a substantial advantage. Their absolute-forecast and opportunity-cost comparisons are retained in [the score archive](../evidence/three-graph-elder/opportunity/transitions/prior-scores.json.gz).

Even a perfect choice among the original proposals averaged 107.86 closing people per 100 starting residents, versus 109.25 for the separate native benchmark. The extended menu reached 109.63 in hindsight. A limited proposal set and inaccurate choices can both matter. None of these scores shows that an actor can generate the necessary programs without a menu.

## How much is due to other villages?

We repeated the original 16-way comparison at the nine native-history map openings, with the richest and median ranks in number of distinct public interventions. These **18 owners are deliberately selected**. In one branch all other owners submit continuity. In another they submit their part of the original joint profile. The focal village's opening public inputs, forecasts, orders and scores are identical. All later choices use the same rule, reacting to the state reached. The [single-village file](../evidence/three-graph-elder/opportunity/transitions/unilateral.npz) gives both the focal results and the indices into the original panel.

| Varied fit | Effect error after one decision, isolated / joint | Population regret, isolated / joint | Effect error after six, isolated / joint | Population regret after six, isolated / joint |
|---|---:|---:|---:|---:|
| Flat | .0875 / .0894 | 58.58 / 58.11 | .1219 / .1304 | 163.97 / 174.17 |
| GNN | .0771 / .0792 | 64.14 / 64.08 | .1107 / .1200 | 124.53 / 137.17 |
| Transformer | .0752 / .0773 | 62.86 / 63.25 | .1122 / .1214 | 172.36 / 172.92 |
| Graph + flat | .0793 / .0813 | 45.31 / 44.22 | .1178 / .1267 | 133.81 / 146.97 |
| Attention mean | .0713 / .0734 | 62.69 / 63.36 | .1070 / .1164 | 123.72 / 131.06 |
| Ridge | .1615 / .1634 | 61.94 / 62.17 | .1715 / .1792 | 163.06 / 164.89 |
| Predict no effect and choose continuity | .0715 / .0737 | 64.50 / 65.28 | .0954 / .1052 | 199.50 / 220.06 |

Changing peers altered 28 of 270 nonreference population outcomes after one decision and 62 after six. The mean absolute difference rose from 0.69 to 12.53 people. Joint settlement retained the sign of 89 of 96 material isolated effects at one decision and 142 of 157 at six. Holding peers fixed did little to resolve the immediate prediction errors here. The later losses are increasingly sensitive to the joint path.

## Repeated play against the simulator

Every live controller starts from the same nine native histories, spanning three map types and three dates. At each of six boundaries every surviving owner, including new daughters, receives a new public menu. The learned selectors take the largest **one-step** population score. We average the two trained scores before selecting, using a single fit for ridge. The simulator resolves each entire joint choice. No local hindsight maxima enter the rollout. This is a greedy test of the supervised predictors. It does not test a learned long-term policy.

All 162 trajectories finished. Every initial forecast and selected slot matched its frozen evaluation. Six decisions covered 77.37–117.75 years with identical elapsed time within comparisons. The ratio below is the geometric mean of nine final population ratios to native play. The pooled column weights large populations more. The welfare column gives the mean paired difference in welfare per person-year against native play. A win compares final populations on the **same** start.

| Controller | Final ratio, narrow → varied | Varied wins over narrow | Varied wins over continuity | Varied wins over native | Pooled ratio, varied | Welfare difference, varied |
|---|---:|---:|---:|---:|---:|---:|
| Flat | .426 → .557 | 8 | 7 | 0 | .701 | −.336 |
| GNN | .425 → .560 | 9 | 6 | 0 | .716 | −.322 |
| Transformer | .509 → .513 | 5 | 6 | 1 | .675 | −.313 |
| Graph + flat | .418 → .536 | 9 | 6 | 0 | .643 | −.327 |
| Attention mean | .433 → .559 | 9 | 8 | 1 | .724 | −.312 |
| Ridge | .344 → .550 | 9 | 7 | 0 | .697 | −.332 |
| Extra trees | .476 → .452 | 3 | 5 | 0 | .522 | −.358 |

The manual continuity controller reached .506 of native. Reapplying the middle single-program rule reached .387 and rotating styles reached .458. The only two population wins over native came on the same oldest Archipelagos start, by 1.3% and 1.4%. There were no wins on welfare. These nine starts share a single inspection seed.

| Final controller using varied fits | After 1 | After 2 | After 3 | After 4 | After 5 | After 6 |
|---|---:|---:|---:|---:|---:|---:|
| GNN | .961 | .863 | .770 | .682 | .616 | .560 |
| Transformer | .959 | .868 | .771 | .677 | .593 | .513 |
| Graph + flat | .977 | .887 | .789 | .684 | .598 | .536 |
| Flat | .965 | .884 | .791 | .702 | .629 | .557 |
| Ridge | .958 | .857 | .763 | .675 | .611 | .550 |
| Continuity | .948 | .828 | .720 | .626 | .559 | .506 |

Across the nine starts, native grew from 251,289 people to 312,005 with 844,587 births and 783,871 deaths. The varied GNN saw 819,558 births and 847,616 deaths. The varied transformer saw 783,355 births and 824,002 deaths. The [ledgers](../evidence/three-graph-elder/opportunity/transitions/live-ledgers.json.gz) reconcile changes including migration. The GNN chose the low price program at 501 of 1,224 owner decisions. The transformer chose the high one at 409 of 1,226. Neither price change could alter the current committed handshake. A spurious short-run preference can drive real later consequences.

One gameplay caveat matters. In this simulator version, [trade planning](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnPlanning.cs#L327-L332) passes whether player zero is controlled to [ordinary trade eligibility](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Trade.cs#L658-L660). Manual and native play can therefore differ in who qualifies. The ledgers count 34 trade participations under native and 852 under the varied GNN. These count both parties. They do not establish superior trade strategy. Compare against manual continuity as well as native, and audit the intended player-zero rule before treating native differences as pure policy effects. No gameplay rule was changed.

### Would perfect one-step information suffice?

Two supplementary checks use the [hindsight archive](../evidence/three-graph-elder/opportunity/transitions/hindsight.json.gz).

* Against native peers, 18 selected owners made 272 distinct unilateral submissions within their menus. The best one-turn population result exceeded native on eight, tied on three and fell short on seven. A ranking failure cannot explain the last seven cases. Native/manual eligibility and how the programs specify work also deserve scrutiny.
* On nine starts, resolve 16 joint profiles **and** a seventeenth assembled from each owner's apparent best one-turn response. Compare to native at each reached boundary. Continue the manual trajectory from the best actually settled profile. This gives the selector knowledge no deployed Elder has.

Assembling local maxima overestimated actual joint population in 36 of 54 comparisons, by as many as 961 people. The other 18 matched. Even so, the assembled program won the manual comparison 42 times. This highlights both the value of independent local choice and the danger of adding up separate counterfactuals.

The best of the 17 settled profiles lost to native on **39 of 54** reached states. In all 54 comparisons one additional camp was eligible for ordinary trade under joint manual control. Over the full six decisions this greedy procedure reached **62.2% of native population** by geometric mean, or 80.9% pooled. It beat native on one start. Its ratios on the three youngest starts were .364, .354 and .351. This test leaves many combinations unexplored. It gives no upper bound on longer-term planning or on all manual policies.

## Trade timing and changing suppliers

**An action can carry information about a strategy before it can affect the outcome.** The ordinary [trade handshake](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnPlanning.cs#L327-L332) reads the committed world. A new valuation affects a future handshake. On the original maps, switching only the low and high trade schedules changed **zero** first-settlement populations out of 821, then 81 at the second. The learned one-step scores often disagreed.

| Varied predictor | Mean absolute population difference for the two quotes at step 1 | At step 2 |
|---|---:|---:|
| Actual | 0 | 2.30 |
| Flat | 10.04 | 15.73 |
| GNN | 9.62 | 19.12 |
| Transformer | 14.02 | 20.30 |
| Graph + flat | 6.14 | 11.80 |
| Attention mean | 5.15 | 9.19 |
| Ridge | 43.06 | 169.37 |
| Extra trees | 28.15 | 35.58 |

In the 36 trade-enabled town pairs the varied networks, ridge and trees all identified the direction of the incoming food difference at settlement two for all 36. Matching **which** of the two actions produced the whole state was harder. The GNN matched 87.5% and the transformer 81.2% on this two-choice test with 50% uniform credit. By six decisions those rates were 57.6% and 60.4% with a steady supplier and 50.0% for both after the switch.

### Does a quote stand in for an entire strategy?

To separate these effects we took continuity and the six varied programs, then [exchanged only their ordinary trade valuations](THREE_GRAPH_STATE_PREDICTION.md#breaking-the-link-between-a-strategy-and-its-prices). All 3,528 joint branches (72 histories × 49 combinations) completed both decisions. On maps we rotated prices across the orders of all villages, preserving the historical joint order on the diagonal. In towns we changed just the buyer's terms. Four map openings offered no distinct price schedules. We retained them. The [audit](../evidence/three-graph-elder/opportunity/transitions/cross-panel.json.gz) records all original and altered requests by hash. On identical inputs the [check](../src/anthropocene_rl/three_graph/transition_cross_report.py#L117-L123) verifies numerical agreement before copying the historical score to avoid a different winner due only to batching.

At decision one, **every one of 34,482 map comparisons and 1,512 town comparisons had exactly the same population, food production and incoming food as its original program**. A model should be able to ignore price for these three immediate outputs while keeping it available for other predictions. Among the seven original programs the actual mean absolute differences from continuity on maps were 51.12 residents and 5,366 food produced.

The first two error columns measure the absolute effect the model attributed to repricing an otherwise fixed program. Next we compared the seven original options to those same seven with the local continuity quote on each. A different predicted winner need not change the population. The fourth column counts the fraction of **all openings** where the new winner changed the realized population. The final column uses regret against the best of these seven. The two payoff tables at this horizon are identical.

| Varied predictor, maps | False residents | False food produced | Winner changed | Population changed | Regret, original → common quote |
|---|---:|---:|---:|---:|---:|
| Flat | 2.62 | 859 | 8.6% | 3.5% | 48.25 → 48.99 |
| GNN | 2.66 | 1,417 | 21.8% | 10.9% | 34.13 → 39.69 |
| Transformer | 3.52 | 1,517 | 28.3% | 10.7% | 44.95 → 42.69 |
| Graph + flat | 1.66 | 762 | 8.5% | 4.4% | 39.43 → 39.89 |
| Attention mean | 1.40 | 1,071 | 14.1% | 5.8% | 33.94 → 33.84 |
| Ridge | 10.11 | 1,925 | 12.3% | 6.6% | 31.33 → 34.05 |
| Extra trees | 13.07 | 1,360 | 35.5% | 16.1% | 45.79 → 43.89 |
| Continuity on ties | 0 | 0 | 0 | 0 | 33.44 → 33.44 |

Under one-strategy training, the GNN and transformer switched winners on 11.6% and 16.6% respectively but had higher original-menu regrets of 82.04 and 57.77. Under varied training the two GNN fits switched on 223 and 135 openings. The two transformers switched on 273 and 192. The absolute realized change averaged 13.20 and 7.49 residents over all map openings respectively, with both gains and losses. The failure is real even where average regret improves. These scores compare local rankings from the joint profiles. The common local quote need not imply a common quote among peers.

**At the second decision, prices start to matter.** On maps, 6,549 price changes moved incoming food by at least one unit. The average absolute change on those cases was 319.79 food units. The varied GNN and transformer had errors of 320.18 and 317.90 and identified 52% and 60% of signs. In the paired towns, 1,377 comparisons met the threshold with a mean magnitude of 28.34. Errors there were 20.23 and 20.70, and both identified 93.5% of signs. The narrow versions had errors of 27.96 and 28.03 on the towns. The [complete comparison](../evidence/three-graph-elder/opportunity/transitions/cross-scores.json.gz) also scores changes in population and production. This is evidence for teaching **when** a submitted quote can affect a given outcome. It would be a mistake to drop the price inputs.

### When can the buyer know?

The supplier either continues or changes its schedule in its **second submission**. The buyer sees no advance signal. The supplier's second order changes deliveries at settlement three. At the original observation, identical buyer inputs lead to different three-step incoming food totals on all 576 pairs. With both histories equally likely, the [minimum possible mean absolute error](../evidence/three-graph-elder/opportunity/transitions/unannounced.json) for one shared estimate was 26.91 units at three steps and 97.82 at six. At six the minimum population regret from having to choose one action for both histories averaged .18 people. These are bounds for this constructed pair distribution.

Reobserve after two settlements and the encoded state and all 576 proposals are still identical across histories. Every next delivery now differs by at least one food unit. The models gave identical forecasts as required. After four settlements the 36 states are all distinct. When scripts adjust to inventories and labor, **none** of the 576 new requests is identical across histories. Comparing those adaptive menus mixes a response to new observations and a response to different orders.

Give the fits a mixture of later public town histories on the training seeds, with no change of supplier there. Keep the total sampling and update budget fixed. The [adaptive menus](../evidence/three-graph-elder/opportunity/transitions/revisit-scores.json.gz) show better state forecasts, including on changed suppliers. At age four the GNN's first-step state error on switched histories fell from .330 to .258 and the transformer's from .298 to .246. Yet the errors on the **difference** in incoming food across histories moved from 37.49 to 37.72 and 37.63 to 39.35. Expecting no change missed 37.96. Broad state accuracy can obscure the missed change in a specific dependency.

### Holding the buyer's orders fixed

Use the original three schedules with work suspended and the same reference order on both sides. At age two 108 out of 108 orders and their reference match across 36 towns. At age three 102 match across 34 towns and at age four 84 match across 28 towns. The three schedules at a town share the same next delivery. Staffing can change as populations diverge. The model sees current stocks, so the same schedule can imply a different marginal valuation. These are direct tests of public history and current state. They do not measure recurrent memory.

At the first observable boundary after settlement three, all 96 material one-step differences among the 102 matched comparisons are decreases. Always guessing a drop would be perfect on sign. The following numbers measure the **mean absolute error of the predicted change** in food received. Arrows compare original varied training with varied training that also visits later histories. The two-step quantity sums deliveries.

| Predictor | Next settlement | Through the next two | Magnitude predicted at one step |
|---|---:|---:|---:|
| Flat | 51.15 → 55.70 | 78.66 → 78.05 | .27 → 5.14 |
| GNN | 50.90 → 49.23 | 77.85 → 70.71 | .55 → 4.68 |
| Transformer | 50.92 → 49.70 | 78.12 → 66.35 | .31 → 4.12 |
| Graph + flat | 50.65 → 50.97 | 78.72 → 73.77 | .78 → 4.02 |
| Attention mean | 50.85 → 49.34 | 77.97 → 68.28 | .46 → 4.19 |
| Ridge | 52.67 → 64.52 | 80.16 → 86.26 | 1.66 → 13.69 |
| Extra trees | 50.96 → 50.86 | 79.38 → 78.03 | .39 → 2.88 |
| Zero change | 51.20 | 79.98 | 0 |

There is a response to history, especially at two steps, but much of the change in deliveries remains unpredicted. At the following boundary, age four, the one-step zero-change error was 42.49. The GNN reached 41.07 and the transformer 42.82 with later histories.

### Can a buyer simply remember the last delivery?

Yes, and here that is a strong control. The [native observation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L664-L672) includes `trade.Food` on the incoming or outgoing leg, and the requester flag determines the direction. The original [market token](../src/anthropocene_rl/three_graph/transition_records.py#L398-L399) pools amounts and requester counts across goods. It loses that explicit pairing. For this check we sum only **previously observed** incoming food and predict that volume per future settlement. Every extracted past food total and number of trades reconciled with the prior ledger. No future delivery, supplier action or identity enters the forecast.

| First observable switch, 102 matched orders | One-step difference MAE | Two-step difference MAE | One-step stable level MAE | One-step switched level MAE |
|---|---:|---:|---:|---:|
| Last incoming food receipt | 26.14 | 41.10 | 26.14 | 0 |
| GNN trained with later histories | 49.23 | 70.71 | 25.57 | 33.90 |
| Transformer trained with later histories | 49.70 | 66.35 | 26.81 | 33.11 |
| Forecast zero incoming | 51.20 | 79.98 | 51.20 | 0 |

The switch stopped deliveries, so repeating a zero was accurate once that zero was visible. Before the first changed receipt, persistence had the same 54.22 units of difference error as every other predictor. After settlement four its one-step difference error was 36.44. This is a favorable setting for persistence. It motivates checking trade resumption and changes that undo themselves.

### Distinguishing suppliers who enter and leave a market

For each of the 36 town pairs I reran both directions of a supplier change. The supplier can value food more or less highly, starting with its second submission. A higher valuation makes the supplier more reluctant to part with food. [Other goods](../src/anthropocene_rl/three_graph/transition_policies.py#L154-L171) also change marginal valuation relative to wood. The buyer observes the first affected delivery at settlement three. We then try the public 16 choices and the same three fixed schedules used above. This gives [432 histories](../evidence/three-graph-elder/opportunity/transitions/supplier-inspection.json.gz) including future reversals. All 8,208 inspection and 2,016 fitting branches completed.

We changed two things independently. The fitting histories either all had stable suppliers or mixed stable and changing suppliers. The model either saw the pooled records or additionally saw its own incoming amounts, outgoing amounts and participation counts for each good in the **previous** settlement. All four neural runs per initialization and architecture sampled the same maps, town IDs and current supplier valuations at each update. Each used 3,072 town menus. In the mixed condition 1,509 and 1,581 of those draws involved a prior switch in the two runs.

**Predicting the next delivery.** Compare a changed supplier to its steady counterpart with the same starting price, using only identical buyer submissions and reference orders. Each grid has 69 matched history contrasts under three fixed schedules, giving 207 forecast comparisons. All three schedules at a given opening have **the same first delivery**. The original grid (.42 and 6) has 32 material decreases and 31 increases, each counted three times. The new supplier grid (.66 and 1.93) has 30 of each before triplication. Those two intermediate prices are familiar from the buyer's menu. We measure mean absolute error in food units over all comparisons, including the quiet ones. Each cell gives **original / new supplier prices**. The last column uses cumulative deliveries through six decisions under mixed histories and itemized receipts.

| Predictor | Stable, pooled | Mixed, pooled | Stable, itemized | Mixed, itemized | Through six |
|---|---:|---:|---:|---:|---:|
| Flat | 31.9 / 25.4 | 38.9 / 27.7 | 26.3 / 20.5 | 27.6 / 19.5 | 225.8 / 164.0 |
| GNN | 25.9 / 22.1 | 27.3 / 20.4 | 24.0 / 20.6 | 23.8 / 19.7 | 208.1 / 161.3 |
| Transformer | 37.9 / 25.6 | 36.0 / 23.3 | 33.9 / 23.5 | 30.6 / 20.9 | 197.3 / 138.9 |
| Graph + flat | 27.3 / 20.9 | 27.9 / 19.8 | 28.5 / 21.3 | 27.6 / 20.2 | 230.3 / 175.8 |
| Attention mean | 27.2 / 20.1 | 30.0 / 20.7 | 25.4 / 19.2 | 24.5 / 17.9 | 177.4 / 135.5 |
| Ridge | 27.4 / 22.3 | 25.7 / 22.3 | 25.9 / 17.8 | 25.1 / 17.1 | 191.6 / 151.4 |
| Extra trees | 38.2 / 26.6 | 39.7 / 27.4 | 34.5 / 24.4 | 33.6 / 23.2 | 271.1 / 200.2 |
| State-only ridge | 29.7 / 24.6 | 30.2 / 24.4 | 26.0 / 16.6 | 24.7 / 15.4 | 208.5 / 161.8 |
| Repeat last receipt | 26.8 / 21.6 | 26.8 / 21.6 | 26.8 / 21.6 | 26.8 / 21.6 | 158.5 / 115.7 |
| Zero change | 50.8 / 31.5 | 50.8 / 31.5 | 50.8 / 31.5 | 50.8 / 31.5 | 389.2 / 269.5 |

The GNN and transformer improved in both initializations comparing the first and fourth columns. They also got every material direction right with mixed histories and itemized receipts. So did the last receipt and the state-only regression. Even with stable histories and pooled fields, the GNN and transformer got all directions right on the original grid. Next-delivery errors were lower than in the earlier one-sided comparison. The mix of suppliers, the buyer states and the fitting histories all changed, so that comparison cannot tell us which change helped. Variation in suppliers alone had mixed effects. Even the two-step benefit of the attention mean (34.8 / 22.9 against 45.5 / 42.8 for the last receipt) disappeared by decision six. The strong state-only results make sense because the next delivery is already in motion.

### Does changing our own bid help?

Use the two fixed buyer valuation schedules **within** each changed history. This time any difference must come from the buyer's order or its downstream effects. There are 72 comparisons per grid. Nothing changes on the first settlement. By the second, 38 gains and five losses on the original grid, and 59 gains and one loss on the new grid, reached one food unit. Always predicting a gain would score 88% and 98% on those material responses.

| Mixed, itemized | False effect at one | Error through two | Sign through two | Error through two if supplier quietly reverts |
|---|---:|---:|---:|---:|
| Flat | 1.9 / 2.0 | 21.8 / 24.1 | 48% / 54% | 24.5 / 26.5 |
| GNN | 6.6 / 9.1 | 19.2 / 21.4 | 60% / 69% | 33.4 / 30.1 |
| Transformer | 17.4 / 16.2 | 35.5 / 28.6 | 81% / 96% | 60.8 / 46.9 |
| Graph + flat | 2.5 / 2.6 | 20.7 / 22.8 | 66% / 62% | 26.1 / 27.0 |
| Attention mean | 10.2 / 10.6 | 17.7 / 14.2 | 77% / 96% | 41.4 / 32.7 |
| Ridge | 5.4 / 5.8 | 30.7 / 25.8 | 88% / 98% | 57.9 / 43.1 |
| Extra trees | 2.5 / 2.4 | 23.3 / 24.1 | 51% / 63% | 24.1 / 25.6 |
| Any action-blind forecast | 0 / 0 | 22.1 / 24.3 | 0% / 0% | 22.4 / 26.1 |

The supplier can also revert at the same time as the buyer submits its order. Every forecast was identical on those two futures before the surprise. For the **level** of incoming food under each of the three schedules, the lower bound on two-step MAE was 22.62 / 10.20 for an equal mixture of the two futures. The GNN scored 35.22 / 31.28 and the transformer 40.22 / 26.86. At six the bound rose to 172.49 / 110.84. These bounds apply to the paired futures and to levels. The preceding table measures **differences between buyer actions**.

Better supplier estimates did not reliably improve unrelated decisions. Moving from stable, pooled to mixed, itemized on the original 821 map openings, GNN one-step state error moved from .229 to .229, effect error from .0843 to .0822 and population regret from 40.4 to 54.9. Transformer figures were .224 to .226, .0831 to .0826 and 36.1 to 34.5. The [full results](../evidence/three-graph-elder/opportunity/transitions/supplier-scores.json.gz) include the adaptive menus, the two seeds, intermediate dates and every buyer comparison. The [summary table](../evidence/three-graph-elder/opportunity/transitions/supplier.csv) keeps price grids separate. The sharper test of agency is to identify which deliveries are committed, predict the later response to a changed bid and update once new information arrives.

## How much do purchase examples help?

The varied teacher can bid for livestock. That is different from seeing an affordable offer, a consenting seller and an actual transfer. There were zero recorded animal transfers on the primary fit paths. We therefore built a separate market on the same 72 fit and 36 inspection town pairs with explicit terms for both parties. The seven options were a no-trade cattle reference, bid 45, bid 205, sell, request traction, buy with traction and sell with traction. All seven set a target of 80 cattle. The reference turns off buying, selling and traction. The partner asks 165 food per animal. The [market diagnostic](../src/anthropocene_rl/three_graph/transition_cattle.py) reuses the native reservation, transfer, feeding, husbandry and labor rules.

By settlement two, all 72 high bids on the fitting towns cleared, both alone and alongside traction. There were seven sales with and seven without traction. The corresponding inspection counts were 36, 36, five and five. No delivery occurred at the first settlement. The count below measures animals transferred in **either** direction. A predicted count of at least half an animal registers as an event. The original varied fits detected none of the 82 events in 252 inspection choices. We repeated the same fit with half the town sampling probability allocated to the new menus.

| Predictor with market examples | Mean number predicted on bid 205 | Detections out of 82 | False positives out of 170 | Overall animal count MAE |
|---|---:|---:|---:|---:|
| Actual on high bids | 5.33 | | | |
| Flat | .09 | 0 | 0 | 1.68 |
| GNN | .12 | 0 | 0 | 1.68 |
| Transformer | .06 | 0 | 0 | 1.70 |
| Graph + flat | .92 | 72 | 11 | 1.52 |
| Attention mean | .09 | 0 | 0 | 1.69 |
| Ridge | 4.84 | 72 | 0 | .61 |
| Extra trees | 1.23 | 75 | 86 | 1.68 |
| No deliveries predicted | 0 | 0 | 0 | 1.70 |

This did not translate into a consistent change in original map effect error. At one decision the GNN moved from .0817 to .0838, transformer from .0809 to .0821 and graph + flat from .0845 to .0842. There was **no traction** observed in the added fitting towns. Four inspection alternatives showed traction by six decisions. These were two towns, each with traction following both purchase options. The comparison cannot isolate the initial traction toggle. The simulator [rechecks traction and farmers](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/LivestockEconomy.cs#L234-L249) when using a draft. At the very small positive-work threshold of $10^{-7}$ the GNN identified two of four but averaged 167.5 false positives. The transformer reached three of four with 165.5 false positives. The fixture is insufficient for establishing that the models understand the transition from purchase to productive use.

### Is the price distinction available inside the networks?

The [frozen readout check](../src/anthropocene_rl/three_graph/transition_readout.py) never changes the weights or controls a game. First we measured the existing heads **on the actual training towns**. On the high bid the GNN predicted .13 animals on average and the transformer .06. Neither detected a purchase even there. Both saw about 1,500 livestock menus with repeats across 12,288 sampled menus per fit. Recorded positive transfers represented about .064% of the observed state loss entries across fields, horizons and choices. At the second settlement within the transfer field alone, positives accounted for about 3.8%. These denominators describe exposure. They do not measure the contribution to the gradient.

A fitted linear readout of the final internal features, restricted to the 504 fitting examples for this target, recovered a larger signal. The table compares the same regression on untrained, original varied and market-exposed encoders. Each pair shows inspection MAE over 252 alternatives and the mean false event count. Fractional counts reflect the two fits.

| Frozen features | At initialization | After varied training | After market exposure |
|---|---:|---:|---:|
| Flat | 1.82 / 92.5 | 1.95 / 160 | .95 / 23.5 |
| GNN | 1.77 / 130 | 1.84 / 129 | 1.04 / 46 |
| Transformer | 1.66 / 110.5 | 1.73 / 110 | 1.33 / 58.5 |
| Graph + flat | 1.77 / 136 | 1.91 / 155.5 | .76 / 12.5 |

Both market-exposed attention encoders supported detection of about 35 of the 36 standalone purchases. Even the untrained encoders supported 36 of 36, with many more false positives. A readout directly from public inputs gave .78 MAE and five false positives. The features carry the bid. The original output still fails to estimate its magnitude. A successful fitted readout is weak evidence of market understanding unless tested on different terms.

### Interpolating bids and hidden asks

On each of the 36 inspection openings, vary only the buyer ceiling and seller minimum. The buyer gets one forecast per bid, common to all three simultaneous asks. Verify the original endpoints at 45 and 205. Test nine interior bids around asks of 140, 165 and 190. This makes 972 interior outcomes. Of 324 buyer inputs, 144 correspond to both sales and no sale under the alternative asks. Even a predictor using the three outcomes' median in hindsight has MAE .858. It cannot infer the actual hidden ask.

No direct predictor or regression caught both sides of the exact 164 → 165 or 189 → 190 purchase threshold on a single pair. The market-exposed ridge called all 468 interior transfers and also called all 504 non-transfers. Its count MAE was 2.41. The GNN and transformer called none and had MAE 2.59. High versus low bids in the original fixture were a much easier distinction.

The low ask provided a useful check on the economic rule. The [native price](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/LivestockEconomy.cs#L105-L117) is at least the species food yield, [150 for cattle](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Resources/OpeningConfig.json#L411-L416). The low ask of 140 did not move this threshold. A separate check on both sides of 150 matched both earlier overlapping bids exactly.

| Bid with ask 140 | Native transfers out of 36 | Mean animals | GNN prediction | Transformer | Graph + flat | Ridge |
|---|---:|---:|---:|---:|---:|---:|
| 149 | 0 | 0 | .108 | .054 | .745 | 2.956 |
| 150 | 36 | 5.53 | .108 | .054 | .749 | 2.987 |

Only one graph + flat initialization crossed the event threshold on one of 36 pairs. These networks did not receive an explicit field for the species price floor or examples bracketing it in training. The floor is a public rules question. The simultaneous offer is a separate information limit. Receipt estimation, whether the order clears and quantity conditional on clearing deserve separate checks before interpreting any forecast as a useful control signal.

## Did the networks just memorize six strategies?

I checked this after reviewing the primary results. The [matched comparison](../evidence/three-graph-elder/opportunity/transitions/decision-matching.json.gz) uses all 808 owners with at least one other owner in the **same saved world** assigned the **same workforce fraction** for the same named strategy. The 196 groups range from two to ten owners. Thirteen owners have no match. Each donor contributes its forecast of the effect relative to its own continuity order. Average the errors over the other donors for each recipient. This preserves the geography, controller prefix, calendar, program and intended fraction. It varies the actual village, number of workers, economic conditions, legal orders and associated peers.

Two deliberately simple controls have access to the program label. They look up the mean or median standardized effect from the fitting maps according to the opening age, style and strength. Every cell used for the decision comparison had training data. Neither network gets the program label. A model that only recognized the strategy and intended strength would score exactly the same after reassignment.

| Predictor on the six programs | First decision, own → reassigned | Second, own | Third, own | Sixth, own → reassigned |
|---|---:|---:|---:|---:|
| Zero effect | .1307 → .1307 | .1651 | .1813 | .2264 → .2264 |
| Label mean | .1720 → .1720 | .2120 | .2265 | .2658 → .2658 |
| Label median | .1193 → .1193 | .1565 | .1766 | .2246 → .2246 |
| Flat | .1359 → .1799 | .1832 | .2062 | .2559 → .2714 |
| GNN | .1168 → .1650 | .1649 | .1887 | .2421 → .2535 |
| Transformer | .1137 → .1615 | .1636 | .1874 | .2407 → .2522 |
| Graph + flat | .1204 → .1773 | .1711 | .1965 | .2496 → .2672 |
| Attention mean | .1086 → .1575 | .1588 | .1831 | .2370 → .2485 |
| Ridge | .1797 → .2319 | .2162 | .2349 | .2748 → .2884 |
| Extra trees | .1333 → .1628 | .1787 | .1994 | .2449 → .2538 |

**Both attention models used information specific to the opening.** On the first step, the one-strategy GNN and transformer also did better on their own openings, by .0205 and .0235 respectively. With varied exposure, the advantage rose to .0482 and .0478. All six strategies showed a positive mean advantage for each of the two varied models. A large reassignment penalty alone can reflect large predictions. The separate comparison to the label median matters. From the second decision onward the table had lower error than either network. By decision six each beat it on just one of the 45 individual targets, stratification.

### Which mechanics drove the first-step improvement?

Averages below use 4,848 contrasts per field for these targets. The change count uses a numerical tolerance of $10^{-8}$ in native units. It counts very small changes too. The remaining columns are standardized errors.

| Field | Changed | Zero | Label median | GNN | Transformer |
|---|---:|---:|---:|---:|---:|
| Delivered expedition materials | 367 | .6528 | .6330 | .3891 | .4138 |
| Hand tools | 321 | .3773 | .3773 | .1908 | .1792 |
| Wood | 823 | .4722 | .3034 | .1722 | .1679 |
| Stone | 558 | .2534 | .1676 | .0981 | .0934 |
| Stratification | 4,023 | .5009 | .2826 | .1452 | .1520 |
| Linked population | 1,828 | .3006 | .3008 | .3271 | .3201 |
| Fish harvest | 2,506 | .1083 | .1059 | .1159 | .1057 |
| Herd size | 83 | .0242 | .0242 | .0382 | .0397 |
| Incoming food | 0 | 0 | 0 | .0298 | .0247 |
| Irrigation delivery | 0 | 0 | 0 | .0128 | .0125 |

The GNN beat the label median on eight fields and the transformer on ten. Much of the benefit came from uncommon, large changes. Excluding the merchant program in a sensitivity check, the other five programs' first-step effect errors averaged .1023 for the GNN and .0984 for the transformer. Zero effect scored .0972. Reassignment still hurt both, with errors of .1284 and .1256. There were only 18 changes each to pasture use and traction on this slice. These data cannot support a claim that the models have learned to exploit marginal pasture or plan an irrigation network.

**The cultural programs do have measurable consequences.** Relative to continuity, the capital program raised mean stratification by .199 on the native scale in one decision, while the commons program lowered it by .111. Six decisions later the respective effects were +.225 and −.130 among 806 measured openings per program. The simulator [combines the steering terms](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L895-L915) for fission, immigration and civic focus and [moves towards a target over physical time](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L949-L961). These programs also differ economically. The comparison captures the joint effect. It does not identify any single policy lever or establish a preferred path for cultural development.

## Predicting again after an order settles

The first experiment changes the opening action and then gives control to the common continuation. Here we reobserve the actual states reached after repeated decisions. At each of 1,242 boundaries in 207 histories, restore that world for continuity, native and the current controller's joint order. Advance only the current controller's path. This includes daughters in subsequent decisions. The [population records](../evidence/three-graph-elder/opportunity/transitions/repeated-people.npz) cover 11,172 owner decisions under fixed rules and 17,419 under learned selectors. Every repeated controller and continuity branch executed. Each pair agreed on physical duration. The public rescoring reproduced every selected and reference population score under all 14 selectors exactly.

### Same sequences, different forecasters

These nine scripts include the six sustained styles along with continuity, the middle adaptive rule and rotation. Each computes new legal orders from each new observation. Both curricula predict every script's next transition against the same reference. First and later denote decision one versus decisions two through six. The first column of comparisons has 1,791 owner decisions and the later one has 9,381. Removing later orders whose **local** request was unchanged from continuity leaves 8,254 comparisons. The last column scores population direction on the 2,906 material responses among those changed orders.

Other villages can change what happens at home. In the 1,127 later comparisons with identical local orders, the joint intervention produced 13 material population gains and four losses. The models cannot see simultaneous peer orders.

| Predictor | State error, first → later | Effect error, first → later | Effect error, later changed only | Population sign, later changed only |
|---|---:|---:|---:|---:|
| Zero effect | — | .0829 → .0802 | .0910 | 0% |
| One-strategy GNN | .244 → .263 | .0996 → .0975 | .1106 | 61.4% |
| One-strategy transformer | .242 → .257 | .0976 → .0946 | .1074 | 59.3% |
| Varied flat | .248 → .275 | .0936 → .1139 | .1292 | 72.6% |
| Varied GNN | .231 → .252 | .0824 → .0942 | .1068 | 71.5% |
| Varied transformer | .217 → .251 | .0777 → .0910 | .1033 | 60.0% |
| Varied graph + flat | .216 → .240 | .0842 → .0985 | .1118 | 73.9% |
| Varied attention mean | .209 → .238 | .0745 → .0877 | .0995 | 71.0% |
| Varied ridge | .320 → .483 | .1369 → .1952 | .2217 | 69.0% |
| Varied trees | .222 → .290 | .0845 → .1205 | .1368 | 55.4% |

Among the 2,906 later changes to population, 2,157 were losses. Always predicting a loss would get **74.2%** of those signs right. That asymmetry makes the direction column a poor measure of strategy. Even the persistent styles the models encountered as proposals in training create histories with different outcomes from the continuation used in training. For instance, holding the fields program for one more step on its own path averaged 67.6 fewer people per owner than switching to continuity at that point. The varied GNN and transformer estimated losses of 14.7 and 22.9. Under pastoral management the corresponding figures were 54.1 observed and 5.1 and 10.0 predicted. These are means over all six decision positions on the respective paths.

### Do selected gains materialize?

For every controller use its own forecast on its own sequence. The table gives the expected and actual **one-step** population difference in people per owner relative to reissuing joint continuity from the same state. Each selector maximizes its next population forecast with continuity available. The average estimated gain is therefore nonnegative by construction. The realized gains can have either sign. The first decision always covers the same 199 owners. The later counts reflect each controller's subsequent states.

| Varied selector | First predicted | First realized | Later predicted | Later realized | Later owner decisions | Improved / worsened |
|---|---:|---:|---:|---:|---:|---:|
| Flat | +43.60 | +20.83 | +12.67 | −6.25 | 1,036 | 179 / 119 |
| GNN | +14.35 | +8.88 | +4.75 | −0.68 | 1,025 | 94 / 52 |
| Transformer | +20.29 | +8.88 | +8.77 | −7.05 | 1,027 | 119 / 121 |
| Graph + flat | +37.93 | +39.72 | +11.51 | −18.96 | 1,036 | 176 / 130 |
| Attention mean | +15.17 | +8.93 | +3.63 | −1.64 | 1,034 | 141 / 121 |
| Ridge | +119.57 | +6.33 | +53.09 | −4.69 | 1,014 | 105 / 61 |
| Trees | +37.25 | +0.38 | +24.45 | −26.39 | 1,019 | 96 / 144 |

All seven improved on the opening comparison and lost on average against a switch to continuity later. Several won more often than they lost, with larger losses than gains. A preference for interventions with optimistic errors, unexpected peer responses and poor coverage of the states actually visited can all contribute. These comparisons do not identify the fraction due to any one cause. A sequence can still outperform a trajectory that used continuity **from the beginning**. The reached states differ.

Full per-policy and per-step results, including each of the two narrow-versus-varied fits on every script, are in the [replay report](../evidence/three-graph-elder/opportunity/transitions/repeated-scores.json.gz).

### An automatic handoff can fail

The uninterrupted native baselines all completed. A separate operation asks the simulator to take over for one turn from each **manual** state. In 16 of 1,242 comparisons the automatic plan failed validation. A trace replay of 60 steps reproduced all 16 exceptions. Fifteen compared states had at least one standing pasture destination outside current visibility. In the remaining state a visible destination failed the reachability test. Nine occurred under pastoral orders, two under the rotating rule, three under the narrow flat model and two under narrow graph + flat. None was at an initial opening.

[Turn planning](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnPlanning.cs#L459-L500) takes standing settings from the settlement and reconstructs the current constraints. [Economic intents](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/EconomicIntents.cs#L57-L58) copy the pasture policy. [Validation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/EconomicIntents.cs#L87-L89) and [pasture routing](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/PastureEconomy.cs#L77-L82) require a known, reachable destination distinct from home. A formerly valid choice may no longer be available. The manual [continuity order](../src/anthropocene_rl/three_graph/transition_policies.py#L78-L90) explicitly selects home.

This removed 416 owner-level **native comparisons** from 28,591 owner decisions. There was no native retry and no replacement value. The two manual orders still settled in all cases. The [sanitized failure report](../evidence/three-graph-elder/opportunity/transitions/repeated-errors.json.gz) comes from an [offline diagnostic](../tools/ContinuationTrace/Program.cs#L29-L56) that inspects a private copy after step execution. It provides no model inputs.

Before using native takeover as a continuation policy, define an explicit rule for stale standing orders. One option is to require a new legal destination or a home request and issue a reason when a standing destination expires. That affects gameplay and belongs in a separately reviewed simulator change. This experiment preserved the native rejection.

## Why does a well-fed village fall behind?

I replayed all 162 original trajectories for [production receipts](../evidence/three-graph-elder/opportunity/transitions/crafts-flows.json.gz) and [service measurements](../evidence/three-graph-elder/opportunity/transitions/crafts-services.csv). The largest population shortfall occurred on the three youngest starts, where residents had little clothing and housing. On the very first decision, native allocated enough labor for 1,503 **recorded** worker-years of extraction and 4,793 of production per world on average. The manual continuity rule had zero and 20. The original varied GNN also had zero and 20. The transformer had 140 and 19.

The table covers the same three young worlds under six decisions of repeated play. Population is the total across worlds. Work columns sum observed worker-years across decisions and average over the three worlds. Nutrition, clothing, housing and annual mortality from exposure use the public readings at the sixth boundary, weighted by closing linked residents. Each learned selector uses the 16-choice menu.

These local readings describe the **preceding interval**. The simulator [records experienced welfare](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L1327-L1330), including average housing coverage. [Local exposure mortality](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L1624-L1632) divides exposure deaths by person-years in each local service pool. Averaging those rates by closing residents can differ from pooling deaths and person-years.

| Controller | Population | Extraction | Production | Nutrition | Clothing | Housing | Exposure per year |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 30,929 | 21,144 | 47,035 | 100.0% | 96.4% | 75.9% | .0073 |
| Continuity | 9,529 | 0 | 20 | 100.0% | 0 | 1.4% | .0324 |
| Varied flat | 10,830 | 0 | 14 | 100.0% | 0 | 1.7% | .0323 |
| Varied GNN | 10,481 | 0 | 20 | 100.0% | 0 | 1.6% | .0323 |
| Varied transformer | 9,583 | 4,278 | 730 | 99.0% | 0 | 1.6% | .0323 |
| Varied graph + flat | 10,845 | 0 | 14 | 100.0% | 0 | 1.6% | .0323 |
| Varied attention mean | 10,373 | 524 | 307 | 100.0% | 0 | 1.9% | .0323 |
| Varied ridge | 10,681 | 657 | 14 | 100.0% | 0 | 1.5% | .0323 |
| Varied trees | 10,271 | 1,410 | 593 | 100.0% | 0 | 1.6% | .0323 |

The [settlement readings](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L298-L319) exclude founding daughters. At the last decision the observed share was 99.6% for the GNN and attention mean, 99.4% for ridge and 100% for the other rows. Clothing and housing represent [needs covered](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L1416-L1445). These are different from inventories, fractions of individual people counted as clothed or housed, or cumulative welfare per person-year. The [receipt collector](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L648-L663) reports work for still observable camps. One departed camp can affect the continuity flow totals. The other rows had no lost camp on these starts.

The link to demography is visible in [exposure mortality](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Demography.cs#L146-L158). Food availability alone does not eliminate exposure. Total effective annual mortality at the sixth observation averaged .0298 under native, .0413 under the GNN and .0410 under the transformer. Many factors changed at once, so the table cannot assign the whole population gap to one hazard.

**Extracting raw materials was only one part of the problem.** The transformer produced 23.2 units of housing material and zero assembled housing units per world over six decisions. Native produced about 2,134 and 2,047 respectively. Cloth output averaged 16.6 under both attention selectors and 30,126 under native. The 45 original training targets include the housing stock and coverage but omit cloth output, clothing coverage and the delivery of each separate production job. The Elder needs opportunities to predict and act on the steps between an order and a usable product.

## When is it worth moving gatherers into materials?

The [production experiment](THREE_GRAPH_STATE_PREDICTION.md#which-inputs-are-missing-from-early-production) crosses three switches. Fill staffing deficits in eligible crafts, reserve gatherers for known raw material sources and submit work for the available recipes. Each switch has an off and on position, producing eight orders including continuity. The two workforce interventions each target 16% before legal and staffing limits. On the youngest starts the full order reserved 10.6 gatherers for extraction per village on average and requested 6.0 jobs. The corresponding numbers for continuity were zero and .24. The simulator determines the work actually delivered.

We held the full three-way combination out of the production training programs. Of 821 map openings, **613 across all 36 histories** had eight distinct local requests, eight distinct encodings and a triple absent from the original menu in both representations. The other 208 remain in the all-opening results. The table uses the 613, changes all villages together for one decision and follows the common continuation. It measures the difference in linked people when **adding material extraction to existing staffing and work orders**. All 613 have measured populations at all four endpoints.

| Starting cohort | Openings | Decision 1 | Decision 2 | Decision 3 | Decision 6 | Gained / lost at 6 |
|---|---:|---:|---:|---:|---:|---:|
| Young | 185 | +5.22 | +3.77 | +3.28 | +7.52 | 111 / 51 |
| Middle | 226 | +6.41 | +42.40 | +76.36 | +126.02 | 149 / 68 |
| Old | 202 | −54.30 | −14.25 | +6.44 | −19.41 | 87 / 94 |
| All | 613 | −13.95 | +12.07 | +31.26 | +42.34 | 347 / 213 |

The overall mean hides two kinds of variation. The middle cohort accounts for most of the eventual improvement. Within villages, 76 losses turned into gains and 45 gains turned into losses between the first and sixth decisions. In another 53 openings there was no population difference at decision six. With the [original data](../evidence/three-graph-elder/opportunity/transitions/crafts-inspection.npz) these contrasts are columns 7 minus 5.

The alternative matters. Comparing **the whole program with continuity** instead gave −42.83 and −26.29 people at decisions one and six. In the sixth decision, adding staffing when materials and work were already present averaged −35.78. Adding the work orders when staffing and materials were already present averaged +42.89. Staffing can displace food gathering. The other villages also change their orders, so these figures describe the joint strategy and cannot isolate one household's marginal product.

### Can the models predict a combination omitted from training?

The additional production study contains [336 fitting](../evidence/three-graph-elder/opportunity/transitions/crafts-fit.json.gz) and [288 inspection](../evidence/three-graph-elder/opportunity/transitions/crafts-inspection.json.gz) joint branches. In the paired exposure runs we changed roughly half of the 9,216 sampled map menus to the production menus, 4,707 and 4,577 respectively. The same owners, maps and incoming town draws were used as in varied training. The production fitting menus included only continuity, single changes and pairs of changes. Other strategies could still contain related actions. The triple was new as an explicit program.

Arrows compare the original varied fit with that same budget split between the original and production menus. Errors use the eight production options on the 613 distinct openings. Regret scores the original 16 options and the 23-way union separately. Both menus preserve the original first-maximum tie rule. A larger menu changes the achievable maximum, so compare fits **within** each column.

| Predictor | Effect error at one | Effect error at six | Population MAE, triple minus continuity at one | Regret at one, original | Regret at one, union |
|---|---:|---:|---:|---:|---:|
| Zero change, continuity on ties | .246 | .255 | 113.3 | 32.1 | 62.7 |
| Flat | .299 → .192 | .321 → .287 | 89.9 → 69.5 | 44.0 → 33.9 | 66.7 → 41.8 |
| GNN | .222 → .160 | .290 → .267 | 98.5 → 79.8 | 30.2 → 41.2 | 59.6 → 53.5 |
| Transformer | .218 → .158 | .287 → .267 | 99.3 → 83.6 | 35.4 → 47.3 | 63.0 → 58.1 |
| Graph + flat | .241 → .164 | .301 → .275 | 86.9 → 79.6 | 38.9 → 34.0 | 63.6 → 47.7 |
| Attention mean | .209 → .150 | .280 → .262 | 97.8 → 80.5 | 38.3 → 42.6 | 59.7 → 55.0 |
| Ridge | .792 → .226 | .653 → .300 | 1,088.9 → 86.5 | 27.5 → 33.4 | 83.8 → 45.1 |
| Extra trees | .310 → .210 | .292 → .277 | 106.1 → 83.7 | 59.5 → 52.2 | 88.6 → 66.3 |

All four networks generalized better to the full program in the first decision. Both attention encoders lost ground on the original menu. At decision six, an unchanged-state baseline with zero intervention effect still beat every fitted method on average effect error. On all 821 openings, union regret after the extra exposure averaged 58.5 for the GNN, 63.1 for the transformer, 51.0 for flat, 54.6 for graph + flat and 50.7 for ridge. The [archive](../evidence/three-graph-elder/opportunity/transitions/crafts-scores.json.gz) includes the 23-way ranks, the three age groups and every input contrast separately.

### Do the models know when extra material labor pays back?

Now compare the triple with the **staff and orders** alternative. A good mean prediction can come from assigning the same response to everyone. We therefore also require both rankings to be correct in the same opening, first at decision one and again at decision six. This additional check followed inspection of the native reversals. Among 613 openings, 121 switched sign and 257 kept the same sign. The others tied at one or both dates. We award no credit for a predicted tie.

| Predictor after production exposure | Mean predicted population change, first → sixth | First MAE | Sixth MAE | Both correct on 121 reversals | Both correct on 257 stable responses |
|---|---:|---:|---:|---:|---:|
| Actual | −13.95 → +42.34 | — | — | — | — |
| Zero | 0 → 0 | 43.92 | 124.62 | 0 | 0 |
| Flat | +20.37 → +42.30 | 56.56 | 136.12 | 10 | 153 |
| GNN | +16.54 → +27.12 | 51.07 | 129.06 | 4.5 | 173 |
| Transformer | +20.72 → +28.67 | 55.98 | 134.87 | 7.5 | 168 |
| Graph + flat | +27.08 → +52.10 | 57.82 | 137.85 | 8.5 | 164.5 |
| Attention mean | +18.62 → +27.91 | 53.08 | 131.03 | 6 | 178 |
| Ridge | +24.74 → +81.20 | 62.78 | 142.95 | 12 | 166 |
| Extra trees | +2.12 → +11.99 | 51.91 | 129.84 | 32 | 102.5 |

The GNN recovered 4 and 5 reversals, the transformer 7 and 8, and trees 31 and 33. Before production exposure their respective counts were 1 and 6, 20 and 13, and 16 and 23. These counts are conditional on a true reversal. For context, independent fair coin flips would average 30.25 correct reversal pairs and 64.25 stable pairs. A predictor that never changes its ranking can do well on stable cases and miss every reversal. The extra exposure improved stable-pair counts for both networks but left this distinction unresolved.

There is a related inconsistency in the predicted food stock. Adding material gathering shifted mean food by −1,196 units at the first decision and +3,991 by the sixth. The GNN estimated −3,130 and −1,686, the transformer −1,727 and −2,188. Meanwhile mean housing coverage rose .009 and .027, and the welfare indicator rose .068 and .011. These service comparisons have 548 paired readings at decision one and 560 at decision six. Food and population have 613 at both. These signed averages mix markedly different settlements. The response of the whole program is much easier to recognize than the value of one more input at a particular date.

### What happens if we keep issuing these orders?

Each rule now recalculates staffing and requests after **every** transition. This gives 63 further six-decision histories, seven rules on the same nine starts. The young cohort again covers the three youngest native-history starts. Population totals cover all three worlds. Work and outputs are sums over six decisions averaged across the three worlds. The last two columns use the closing resident weights and interval measures described [above](#why-does-a-well-fed-village-fall-behind).

| Script | Young population | Material work, worker-years | Production, worker-years | Cloth | Fixed housing built | Clothing | Housing |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 30,929 | 21,144 | 47,035 | 30,126 | 2,047 | 96.4% | 75.9% |
| Continuity | 9,529 | 0 | 20 | 17 | 0 | 0% | 1.4% |
| Staff | 8,999 | 0 | 20 | 17 | 0 | 0% | 1.5% |
| Materials | 9,620 | 41,267 | 9,065 | 1,803 | 95 | 7.9% | 10.6% |
| Work orders | 9,523 | 0 | 20 | 17 | 0 | 0% | 1.4% |
| Staff and materials | 8,614 | 38,299 | 5,144 | 2,085 | 99 | 10.3% | 3.4% |
| Staff and orders | 9,002 | 0 | 20 | 17 | 0 | 0% | 1.4% |
| Materials and orders | 10,226 | 43,720 | 21,526 | 2,991 | 0 | 10.7% | 2.4% |
| All three | 14,004 | 50,103 | 48,851 | 12,985 | 0 | 76.8% | 1.9% |

On each manual script one camp left the observable roster at some point. The final service readings covered between 93.0% and 100% of residents, including 95.6% for all three. Gross output uses available public receipts. The full program improved clothing and reduced recorded annual exposure mortality from .032 to .021 compared with continuity. It still left a large gap to native. The same full program on middle starts produced 71,684 people versus 53,378 under continuity. On older starts the order reversed, with 87,196 versus 148,687. Thus even sustained effort in a missing part of the production chain can become costly as circumstances change.

**Producing the input can compete with using it.** Per young world the full program requested about 15,896 housing materials and 15,861 fixed houses. It recorded 30,124 worker-years producing 3,793 units of material and zero worker-years on assembly. The separate light housing recipe did produce 28 units. Native recorded 10,648 and 10,417 worker-years on material and assembly. The [direct request](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderDecision.cs#L166-L180) sets independent ceilings and rank. The simulator [visits each recipe with eligible workers](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ProductionDemand.cs#L1107-L1136), [debits the remaining labor by role](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L1338-L1375) and [checks inputs and storage](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L1095-L1117). The early scripts put a large order for material ahead of assembly whenever they add both jobs. The following check isolates the role of each request.

### Was it the training or the available choices?

**Both mattered.** The [repeated production experiment](../evidence/three-graph-elder/opportunity/transitions/crafts-play.json.gz) independently varied the sampled training programs and the options presented at execution. Each selector ranked the next population of each owner again on every turn. We averaged the paired model scores before selecting, using the same rules as the original deployment. All 477 trajectories completed, including the primary replays, scripts and the expanded comparisons. The [ledger check](../src/anthropocene_rl/three_graph/transition_craft_ledger.py#L19-L41) reproduced all 252 new learned openings exactly. The [receipt archive](../evidence/three-graph-elder/opportunity/transitions/crafts-flows.json.gz) reconciles 2,862 simultaneous decisions, including the subsequent maxima. All variants of a given start elapsed the same physical time.

Ratios below compare sixth-decision population with native. The first four columns use the geometric mean of nine world ratios. The pooled column instead divides total populations for the last condition. The final column counts how often the seven additional programs were chosen over all owner decisions in that last condition. The seven include the three single edits, the three pairs and the triple. **16** always refers to the original options and **23** to the union.

| Selector | Varied, 16 | Varied, 23 | Production exposure, 16 | Production exposure, 23 | Pooled, last | Chose added program |
|---|---:|---:|---:|---:|---:|---:|
| Flat | .557 | .662 | .548 | .743 | .757 | 820 / 1,377 |
| GNN | .560 | .679 | .501 | .729 | .766 | 999 / 1,463 |
| Transformer | .513 | .606 | .555 | .688 | .773 | 993 / 1,386 |
| Graph + flat | .536 | .570 | .559 | .719 | .749 | 933 / 1,371 |
| Attention mean | .559 | .680 | .551 | .744 | .816 | 953 / 1,409 |
| Ridge | .550 | .621 | .547 | .718 | .780 | 518 / 1,322 |
| Extra trees | .452 | .476 | .450 | .561 | .589 | 559 / 1,325 |

For the GNN, more choices alone raised the ratio from .560 to .679. With those choices, the additional exposure helped in five of nine worlds. It helped the transformer in eight, flat in seven and graph + flat in eight. On the smaller menu the GNN actually lost ground. Even the single-strategy GNN improved from .425 to .544 with the new options and unchanged weights. Its transformer counterpart went from .509 to .604. Access to the joint action is a large part of what went wrong before.

None of the seven production-exposed selectors on the union beat native in either population or welfare on any start. GNN and transformer gaps on the mean welfare measure were −.277 and −.269. The order of the two architectures reverses under pooled population. The GNN reached .665 of native on the three youngest starts and .830 on the three oldest. The transformer reached .555 and .892. Pooling gives the larger, later populations more influence.

The [service records](../evidence/three-graph-elder/opportunity/transitions/crafts-services.csv) show what improved on young starts. With extra exposure but the original menu, all four networks still had zero clothing coverage after six decisions. With the union, closing resident-weighted coverage reached 74.0% for flat, 65.1% for the GNN, 43.4% for the transformer and 76.7% for graph + flat. The corresponding housing coverage was just 3.0%, 7.2%, 4.3% and 2.2%, against 75.9% for native. Readings covered 96.8% to 97.7% of residents for the four networks on the union. High production effort could still leave little labor for assembly.

The separate analysis below varies job priority and the material ceiling. Its new requests were outside these repeated-play menus.

## Can asking for fewer materials get more housing built?

**Yes, in these starts.** We kept staffing, extraction and the rest of the submission fixed. The [four-way experiment](THREE_GRAPH_STATE_PREDICTION.md#can-an-order-for-fewer-inputs-produce-more-housing) changes the priority of the two fixed housing jobs, the ceiling on preparing material, or both. The ceiling uses half the midpoint of the public material output range for the unchanged program, where available and positive. Both stages have the same base rate. A change to priority puts material and then assembly before other jobs in the request. [Final execution still schedules hand tools and general tools first](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L1338-L1371). Earlier planning can already have changed resource availability. Reordering changed gross hand tool output by more than a unit at 47 openings without the ceiling and 15 with it.

Across 36 held-out histories, all 144 joint branches completed six decisions. Replaying the unchanged full order reproduced the original trajectories. The interventions occurred only at the opening. Values below average the 821 local openings, including cases where an edit did nothing. All first-step production flows and population endpoints were observed. The two service columns restrict all four options to the same 712 openings with complete public welfare and housing readings. Percentages use equal weight per opening in this table.

| Order | Materials made | Fixed units built | Openings building any | Housing coverage | Welfare | Population at one | Population at six |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full program | 274.9 | 15.7 | 34 | 62.2% | .567 | 998.1 | 728.4 |
| Priority only | 305.8 | 34.1 | 53 | 62.3% | .523 | 986.1 | 730.6 |
| Ceiling only | 149.0 | 53.5 | 418 | 67.8% | .614 | 1,075.9 | 757.9 |
| Both | 167.2 | 124.1 | 536 | 69.8% | .574 | 994.3 | 739.2 |

The tradeoff is especially clear on the 210 young openings. Neither the original program nor priority alone produced any fixed housing. With the ceiling, 14 openings did. With both changes, 29 did. Putting the two housing jobs first while applying the ceiling reduced average cloth output from 55.4 to 4.9 and next population from 120.1 to 109.4. A strategy focused on producing houses alone would miss that cost.

Output and stock can disagree across time. At decision one the ceiling alone raised the average fixed housing stock from 260 to 298. At six, after the common continuation, the corresponding stocks were 421 and 306. The population advantage had narrowed from 77.9 to 29.5. These averages describe the intervention, including any response through changed village populations and peer interactions. They cannot identify an optimal material ceiling.

### Could either predictor spot the bottleneck?

The ceiling changed 532 local orders, priority changed 779 and the combination changed 783. Only 528 openings had four distinct requests. Seven other openings saw a population change with the ceiling even though their own order was unchanged. The first error column averages 110,001 observed standardized differences across three contrasts with the full order at 821 openings. The next two columns use the 532 changed submissions for **ceiling only versus full**. Of those, 393 had a strict population ordering at both decisions one and six. The reversal column scores the 186 that switched. It gives credit only for getting both signs right. The final two columns rank all four options, including duplicates.

| Predictor with production exposure | First effect MAE, 45 fields | Predicted change in residents at one | Predicted change in fixed housing stock at one | Reversals correct / 186 | Population regret at one | At six |
|---|---:|---:|---:|---:|---:|---:|
| Observed change | — | +120.4 | +58.4 | — | — | — |
| Zero, first option on ties | .223 | 0 | 0 | 0 | 80.30 | 147.74 |
| Flat | .222 | +96.6 | +10.5 | 30 | 7.77 | 111.20 |
| GNN | .173 | +70.3 | +13.5 | 14 | 5.38 | 112.17 |
| Transformer | .166 | +99.7 | +22.8 | 12 | 4.79 | 113.39 |
| Graph + flat | .186 | +86.7 | +8.0 | 27.5 | 5.46 | 110.01 |
| Attention mean | .164 | +84.9 | +17.9 | 11.5 | 4.49 | 111.91 |
| Ridge | .291 | +78.8 | +9.4 | 28 | 14.39 | 112.74 |
| Extra trees | .232 | +55.8 | +14.5 | 32 | 12.00 | 120.90 |

Both encoders learned something about the value of the change, even though their production training never included this quantity rule. Compared with the original varied models, first-step population regret fell from 9.14 to 5.38 for the GNN and 10.56 to 4.79 for the transformer. The forecasts understated both fixed output retained and relief of unmet need. On the 472 changed cases with both service readings, mean housing coverage improved by .085. The GNN predicted .025 and the transformer .034. On the 779 orders where moving the jobs forward after imposing the ceiling changed the request, population fell 86.0 on average. Those models predicted losses of 46.3 and 61.0.

Applying the same rule throughout the panel was effective at the first decision. Regret for the full order, priority, ceiling and both was 80.30, 92.29, **2.41** and 84.05 respectively. Applying the ceiling matched the best offered population at 656 openings including ties. Simply maximizing the midpoint of the public assembly forecast scored 74.44. At decision six, these five regrets were 147.74, 145.57, 118.24, 137.01 and 144.24. The low first-step regret of an attention model alone would overstate how much it understood about this chain.

The simulator's projected fixed assembly output range contained the receipt at 93.4%, 91.3%, 87.4% and 93.6% of 817 paired readings respectively. The full order produced positive fixed assembly on just 34 of 821 openings. Containment alone can therefore be misleading. The ceiling-only midpoint had 20.57 units of MAE. These bands describe **gross output**. The long-horizon models forecast [closing fixed housing](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L357) and coverage. The [scores](../evidence/three-graph-elder/opportunity/transitions/housing-scores.json.gz) keep all three separate.

An archive check caught a reference mismatch during analysis. The quantity experiment scores changes relative to the full production order. The production models encode changes relative to **continuity**. We restored that feature reference and reran all forecasts, verifying the continuity and full-program columns against the earlier archive. The failed run supplied no reported results.

## Do the 45 predictions contain enough about work and services?

We recovered extra measurements from the same 624 production branches. The [replay](THREE_GRAPH_STATE_PREDICTION.md#can-the-frozen-forecasts-explain-work-and-household-services) checked the actual orders and transition ledgers at every step, with 401,826 observed fitting values and 311,475 inspection values. Outputs and worker-years accumulate from the intervention. Household measures describe the most recent interval. We credit a daughter to the founder, exclude a flow once the required public records become incomplete and exclude an incomplete service reading at its own endpoint. No-plan observations have missing previews.

We trained a fixed ridge regression on the original fitting histories to predict these receipts from each model's **frozen outputs**. It saw all four forecasts and differences from continuity. No readout had seen a three-way submission as a labeled production program. For comparison we ran the same procedure on random initializations, plus direct predictors with the public inputs, including extra trees. The [57 checks](../evidence/three-graph-elder/opportunity/transitions/services-scores.json.gz) use the same held-out actions. They test what a linear readout can recover from the forecast vector. The hidden activations may carry additional information.

* **Level** scores only the unseen three-way program for the 613 distinct openings. It averages the 11 extra targets after excluding housing coverage, which is already trained directly. The targets include gross production, extraction and worker-years, clothing coverage and annual exposure mortality. There are 6,619 and 6,672 observed values at the two dates.
* **Effect** compares the three-way program with continuity, using all 12 targets (7,158 and 7,176 pairs). **Add materials** holds staffing and work orders present (7,161 and 7,188 pairs). The entries below are absolute errors in inverse hyperbolic sine coordinates after clipping predictions to physical bounds. The scales differ from the main 45-target scores.
* Each cell shows **first → sixth**. A smaller later error on a flow can partly reflect the larger scaling denominator, which uses scheduled time and the number of decisions. The preview features include the eight band endpoints, presence and [the normalized difference between projected output and demand](../src/anthropocene_rl/three_graph/transition_records.py#L545-L553). They include public estimates of household services.

| Features available to the readout | Level | Effect | Add materials |
|---|---:|---:|---:|
| Constant | .979 → .640 | 1.146 → .559 | .906 → .405 |
| Current state only | .886 → .500 | 1.146 → .559 | .906 → .405 |
| Preview features only | .289 → .391 | .309 → .380 | .259 → .290 |
| State and request without previews | .437 → .411 | .444 → .378 | .384 → .283 |
| All public inputs, ridge | **.234** → .413 | **.250** → .364 | **.218** → .281 |
| All public inputs, extra trees | .411 → .385 | .402 → .386 | .347 → .282 |
| Untrained GNN outputs | .404 → .410 | .441 → .397 | .379 → .292 |
| Untrained transformer outputs | .377 → .402 | .418 → .395 | .345 → .284 |
| One-strategy GNN outputs | .459 → .413 | .466 → .402 | .402 → .289 |
| One-strategy transformer outputs | .449 → .410 | .467 → .404 | .391 → .290 |
| Varied GNN outputs | .439 → .414 | .437 → .398 | .375 → .293 |
| Varied transformer outputs | .458 → .412 | .475 → .408 | .403 → .295 |
| Production-exposed flat outputs | .424 → .412 | .429 → .398 | .383 → .299 |
| Production-exposed GNN outputs | .449 → .398 | .457 → .390 | .397 → .285 |
| Production-exposed transformer outputs | .444 → .406 | .459 → .393 | .393 → .285 |
| Production-exposed graph + flat outputs | .435 → .400 | .449 → .395 | .391 → .289 |
| Production-exposed attention mean | .440 → .395 | .450 → .387 | .390 → .283 |
| Production-exposed ridge outputs | .372 → .445 | .380 → .420 | .302 → .310 |
| Production-exposed tree outputs | .569 → .429 | .578 → .415 | .501 → .305 |

**The 45 trained forecasts gave little advantage in reading out omitted services.** On the 11 omitted first-step targets the two random encoders each gave lower mean error than their corresponding trained versions. One individual fit reversed that pattern. For seed 73 the original varied GNN scored .426 against .430 from the random GNN. These random outputs still have a trained readout. In addition, the public regression has access to many more features, and the trained predictors saw different subsets of the fitting histories. This test does not establish why the difference arose. By decision six the advantage of full public inputs for estimating levels was gone.

In physical units on the triple, first-step extraction errors were 446 worker-years for direct public ridge, 973 from the production-exposed GNN forecasts and 936 from the transformer. For cloth, the errors were 199, 235 and 212 units. Clothing coverage errors were .133, .154 and .175 on 551 complete readings. There were 613 complete physical outputs for these jobs. The [readout table](../evidence/three-graph-elder/opportunity/transitions/services.csv) also includes the other openings and horizons.

### How reliable was the public projection itself?

Across 4,904 first-step orders (613 openings × eight programs) we can compare projected gross output with actual public receipts. This includes repeated consequences of an unchanged decision component. An output range can contain zero frequently on a rare job. A zero upper bound is a miss whenever the simulator produces a positive amount.

| Good | Positive outputs | Positive with a zero upper bound | Inside range | Midpoint MAE | Predicting zero MAE |
|---|---:|---:|---:|---:|---:|
| Stone | 3,584 | 0 | 100% | 103.0 | 536.5 |
| Clay | 1,964 | 0 | 97.6% | 51.2 | 195.6 |
| Wood | 3,096 | 0 | 100% | 101.0 | 533.2 |
| Hand tools | 1,829 | 26 | 97.6% | 24.3 | 108.1 |
| Cloth | 2,817 | 1,679 | 63.6% | 288.5 | 382.9 |
| Housing material | 2,104 | 33 | 96.2% | 23.4 | 114.6 |
| Fixed assembly | 699 | 7 | 95.6% | 8.1 | 7.9 |

The missed cloth totaled **67.9% of all cloth volume** on this panel. Of the 1,679 misses, 1,644 produced at least one unit and 1,661 also showed a projected shortfall of plant food. On 1,627 misses with measured nutrition, 1,471 reached .99 or higher. The [public estimate](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L108-L117) approximates gathering and farming from local observations, [reserves meals](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L151-L159) and then [checks inputs](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L248-L278), including plant food for cloth. The association is consistent with an upstream food estimate limiting forecast fabric production. It does not establish the binding constraint in every case.

This is a concrete reason to supervise gross receipts and forecast errors alongside future stocks, preserve direct access to the public inputs and never treat a projected zero as an action mask. The experiment made no change to the native forecast.

## Does aiming further ahead improve repeated decisions?

Use the original 16 options and fits. Hold every other part of selection fixed and vary the date of the population score. For decisions two, three and six we ran two futures for each of the seven selectors under each curriculum from nine native-history starts. Both use exactly the same first joint order. One hands control to the common continuation. The other recomputes fresh orders, including orders for daughters, aiming the same number of decisions ahead each time. All 378 pairs completed. The opening scores matched the frozen archive exactly. The [distance report](../evidence/three-graph-elder/opportunity/transitions/decision-distance.json.gz) retains each world and the [paths](../evidence/three-graph-elder/opportunity/transitions/decision-paths.json.gz) record what actually happened.

**One intervention.** Each number below is the geometric mean of nine population ratios relative to issuing continuity at the start, followed by the same public continuation. The comparison stops at the decision the model aimed for. Both branches can change future orders as their states diverge.

| Selector | Single at 2 | Single at 3 | Single at 6 | Varied at 2 | Varied at 3 | Varied at 6 |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 1.011 | 1.017 | .963 | 1.073 | 1.092 | 1.074 |
| GNN | .939 | .962 | .979 | 1.070 | 1.084 | 1.048 |
| Transformer | .960 | .940 | .964 | 1.058 | 1.085 | 1.035 |
| Graph + flat | .957 | .982 | .996 | 1.073 | 1.093 | 1.060 |
| Attention mean | .893 | .925 | .979 | 1.068 | 1.085 | 1.047 |
| Ridge | 1.016 | .919 | .860 | 1.053 | 1.069 | 1.039 |
| Extra trees | 1.017 | 1.018 | .962 | 1.059 | 1.069 | 1.025 |

The varied GNN and transformer each beat that reference in eight, eight and seven worlds at the three distances. At six their ratios ranged from .893 to 1.188 and .819 to 1.218 respectively. An improved first choice can therefore matter under the continuation even when the models miss many individual effects.

**Repeated selection.** All rows now measure the sixth decision relative to **uninterrupted native play**. Each column specifies how far ahead the selector looks at **every** decision. Receding-horizon choices can differ from the future orders used to train the predictor.

| Varied selector | Aim 1 | Aim 2 | Aim 3 | Aim 6 |
|---|---:|---:|---:|---:|
| Flat | .557 | .573 | .562 | .564 |
| GNN | .560 | .570 | .558 | .560 |
| Transformer | .513 | .511 | .506 | .494 |
| Graph + flat | .536 | .547 | .564 | .544 |
| Attention mean | .559 | .511 | .544 | .558 |
| Ridge | .550 | .582 | .563 | .508 |
| Extra trees | .452 | .469 | .478 | .460 |

The three additional distances produced three population wins over native in 378 repeated trajectories, all on the same old Archipelagos start. They came from the varied GNN at two and six and the transformer at two. Their final populations were 54,659, 54,672 and 54,368 against native's 53,961. Their welfare scores were .694 to .696 against .880. On the nine starts, neither switching distance nor repeatedly choosing another recommended program closed the average gap.

At distance six the original chosen forecast had an MAE of 278 people under the common continuation and 268 under replanning for the GNN. For the transformer the errors were 242 and 270. These measurements weight the 199 opening owners equally. They compare the same opening forecast with two different outcomes. Only the continuation matches the training rule for subsequent decisions. We also kept extreme errors. The narrow ridge forecast for the older Continents opening summed to 23.77 million people after six decisions. The executed orders followed by the continuation produced 31,869. The inverse transformation can amplify extrapolation far beyond realistic population changes.

## How much does one order tell us about the next 600 years?

**Predicting the level of an economy was easier than attributing the change to an opening order.** Each trajectory starts just after decision nine, from one of four histories. Issue one joint set of orders, then use the same public continuation rule as in the short experiment. Let villages migrate, split and die. Count all descendants against the opening settlement. These are direct forecasts from the initial observation. The models do not simulate each intervening turn internally, and a chosen strategy need not last 600 years.

The [calendar study](THREE_GRAPH_STATE_PREDICTION.md#frozen-scoring-design) used separate fits with the same schedule, 279 map owners and seven orders per curriculum. Each batch sampled 16 owners with replacement. The 16 fitting histories generated 208 joint paths with 7,486 transitions. The 12 inspection histories generated 192 paths with 6,983 transitions, 7,617 fissions and no refusals. All 400 paths reached 600 years and matched the short experiment exactly on their first six transitions.

| Requested years | Actual years on inspection | Decisions to cross | Living lineages out of 3,360 | With multiple camps | Population changed vs continuity out of 3,150 |
|---|---:|---|---:|---:|---:|
| 100 | 115.35–118.64 | 6 on all paths | 3,340 | 389 | 1,217 |
| 300 | 300.84–315.07 | 16 on 9 paths, 17 on 183 | 3,227 | 1,447 | 1,758 |
| 600 | 601.50–612.62 | 35 on 9, 36 on 103, 37 on 80 | 3,101 | 2,016 | 2,158 |

The 210 opening owners each have 16 recorded futures. By the last crossing 2,080 owner futures had recorded at least one split. All have population labels, including zero after extinction. Only 2,891 had full nutrition measurements. In 2,767 futures the whole food and demography receipt history reconciled to the native record. That check gates the nine cumulative flow labels. Missing values contribute no loss. Changes in later decisions are included in the measured effect. The opening observations omit other simultaneous orders and cannot specify the future choices of daughters.

### One prediction per opening and horizon

These are the varied fits, using [all 16 proposals](../evidence/three-graph-elder/opportunity/transitions/comparison.csv). Triples run from 100 through 300 to 600 years. Regret counts people per opening relative to the best realized option on that local menu. The uniform benchmark was 43.0, 147.6 and 391.7.

| Forecaster | State MAE | Effect MAE | Population regret |
|---|---:|---:|---:|
| Flat | .336 / .395 / .384 | .157 / .199 / .213 | 25.9 / 121.4 / 373.7 |
| GNN | .311 / .379 / .368 | .137 / .176 / .192 | 40.3 / 138.6 / 405.1 |
| Transformer | .308 / .376 / .366 | .148 / .188 / .201 | 26.8 / 129.8 / 357.7 |
| Graph + flat | .327 / .392 / .379 | .163 / .200 / .212 | 26.3 / 120.7 / 363.9 |
| Attention mean | .293 / .360 / .352 | .135 / .174 / .189 | 30.3 / 133.3 / 379.3 |
| Extra trees | .323 / .366 / .362 | .121 / .155 / .173 | 31.0 / 135.8 / 374.9 |
| Ridge | .417 / .452 / .469 | .185 / .213 / .226 | 26.5 / 126.7 / 369.2 |
| Action-blind ridge | .394 / .430 / .442 | .106 / .145 / .164 | 42.3 / 148.8 / 390.8 |
| Fit mean | .400 / .459 / .431 | .106 / .145 / .164 | 42.3 / 148.8 / 390.8 |
| Persistence | .433 / .521 / .520 | .106 / .145 / .164 | 42.3 / 148.8 / 390.8 |

* At 600 years the GNN's population error averaged 281 people, the transformer's 283 and persistence 328. Predicting the **difference** in population from continuity incurred errors of 168 and 173 people against 152 from a zero difference. Of 2,158 nonzero effects, 1,118 were positive. GNN and transformer direction scores were 45.5% and 44.8%. The signs alone offer little support for using these heads to choose a long-term investment.
* The single-strategy GNN and transformer had 600-year effect errors of .196 and .206, slightly worse than varied. Population rankings went in opposite directions. GNN regret was 358 → 405 and transformer regret 370 → 358. Even within the varied GNN, its two initializations missed 386 and 424 people per opening. Results on shared inspection worlds cannot settle an architecture choice.
* [Retrieval](../evidence/three-graph-elder/opportunity/transitions/calendar-alignment.json.gz) at 600 years was 6.51% for the GNN and 6.85% for the transformer against a uniform 6.25%. With the [same strategy and strength](../evidence/three-graph-elder/opportunity/transitions/calendar-matching.json.gz), exchanging predictions between villages raised effect error from .306 to .311 and .317 to .323 respectively. This comparison used 204 matched owners in 59 groups. The label median scored .265 and a zero difference .263. Both networks beat the median on just one of 45 targets, stratification. On the 1,048 available stratification comparisons their errors were .663 and .683 for the GNN and .662 and .672 for the transformer. Zero scored .650. Neither initialization of either varied attention model improved on zero on **any** of the 45 matched targets at 600 years.
* The first calendar crossing coincided with decision six on **exactly the same 210 openings and realized futures**. Replacing the six-decision fits with calendar fits reduced population level error from 58.3 to 51.4 for the GNN and from 54.5 to 49.5 for the transformer. Population effect error increased from 23.4 to 25.2 and from 21.2 to 27.4. The models also differ in ages, inclusion of towns, normalization and other supervised horizons. This overlap checks how the fits differ on one shared task. It cannot identify a benefit of time units alone.

### Economic coverage and persistence

Using a threshold of $10^{-8}$ in native units, 1,171 of 3,360 futures had herds at the final crossing and 2,048 recorded food imports. Of the 2,767 observed cumulative flows per field, 995 showed pasture use, 576 dairy output and 2,575 fish harvest. Neither split of the early calendar study recorded positive canal delivery, traction or livestock exchange. Missing receipt histories are excluded. There were no opening canal construction or maintenance orders in this cohort. The short experiment with older starts had 384 inspection futures with measured canal delivery and 90 with traction by decision six, out of 14,268 measured on maps and towns. Six centuries of early trajectories supply **no positive training examples of how those activities pay back**. Do not infer irrigation skill or centuries of soil improvement from elapsed time.

On the young inspection starts the mean stratification difference from continuity for capital and commons was +.170 and −.088 by 100 years, +.036 and −.019 by 300, and +.019 and +.032 by 600. The last two means used 177 and 182 measured pairs respectively. Individual effects were still substantial, averaging .208 and .216 in absolute value. The two bundles no longer have reliably opposed average effects at that date. They change labor, public works and prices along with all three civic policies.

### What happened when the villages acted on the century forecasts?

We let every owner choose the order with the highest forecast population for its own lineage. The [126 simultaneous interventions](../evidence/three-graph-elder/opportunity/transitions/calendar-distance.json.gz) used the three young worlds after native play, 52 owners in total, two curricula, seven selectors and three horizons. The entire opening score array matched the archived scores. The common rule supplied all later orders. All 2,478 transitions settled, through 116.7–117.8, 311.9–315.1 or 604.5–610.3 years from the opening. The table gives geometric mean population ratios over the three worlds relative to **continuity first**, with the same continuation.

| Selector | Single at 100 | Single at 300 | Single at 600 | Varied at 100 | Varied at 300 | Varied at 600 |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 1.054 | 1.090 | 1.173 | 1.078 | 1.133 | 1.171 |
| GNN | 1.078 | 1.091 | 1.050 | 1.093 | 1.124 | 1.133 |
| Transformer | 1.022 | 1.115 | 1.143 | 1.088 | 1.064 | 1.145 |
| Graph + flat | 1.129 | 1.155 | 1.189 | 1.148 | 1.199 | 1.007 |
| Attention mean | 1.059 | 1.115 | 1.192 | 1.094 | 1.133 | 1.050 |
| Ridge | 1.052 | 1.144 | 1.137 | 1.101 | 1.162 | 1.195 |
| Extra trees | .969 | .996 | 1.011 | 1.087 | 1.120 | 1.155 |

The varied GNN's 600-year ratios across Continents, Pangaea and Archipelagos were .933, 1.146 and 1.361. The transformer's were 1.082, .999 and 1.389. Both improved on continuity twice, with much of their mean gain from the same archipelago. Across methods, 31 of 42 choices beat continuity at 600 years. **Every selector's geometric mean exceeded one.** This prompted a check on the strength of continuity.

Forecast accuracy and realized play diverged. Counting each opening lineage once, the selected 600-year population forecasts missed by 319 people for the varied GNN and 304 for the varied transformer. The single-strategy ridge forecast more than 20 million people for Continents where 7,403 ended up living. And simply adding each owner's **actual** outcome under its chosen option from the original profiles gave the wrong total in all 42 trials at 600 years. The mean absolute discrepancy was 550 people and the maximum 1,966. Different local predictions can assume incompatible actions by neighboring villages. Settle the proposed joint profile before treating a sum of local outcomes as attainable.

### Would an ordinary opening have done as well?

The [calendar controls](../evidence/three-graph-elder/opportunity/transitions/calendar-anchors.json.gz) compare the same three worlds at exactly the same elapsed times. For each of the 16 options we let every village issue that named option first. We replayed the six styles without rotating them across owners and verified that the other ten profiles already had the same submissions. We also ran native once before handing off to the same public rule, and native throughout. All 54 paths reached the three thresholds. They comprise 1,944 settled turns, including the 30 reused histories. The original native request path matched the previous live run for one and six steps respectively.

Population ratios below are geometric means against **native throughout**. A column grades the selector aimed at that threshold. The last two columns show welfare per person-year through the 600-year crossing, averaged over the three worlds, and the 600-year population for each world. The uniform row takes the average across the 16 shared programs within each world before comparing populations. No regularity across seeds can be inferred from these three histories.

| Opening, then public continuation unless indicated | 100 | 300 | 600 | Welfare | Continents / Pangaea / Archipelagos |
|---|---:|---:|---:|---:|---:|
| Native throughout | 1.000 | 1.000 | 1.000 | .8098 | 58,494 / 48,344 / 51,942 |
| Native first | .358 | .167 | .138 | .0289 | 6,082 / 4,512 / 14,199 |
| Continuity | .288 | .150 | .140 | .0091 | 6,856 / 6,508 / 8,950 |
| Uniform shared program | .290 | .154 | .148 | .0073 | 6,965 / 6,626 / 10,255 |
| Fields | .329 | .183 | .187 | .0041 | 8,561 / 8,278 / 13,478 |
| Commons | .311 | .186 | .169 | .0032 | 7,497 / 7,017 / 13,591 |
| Varied flat | .310 | .169 | .163 | .0054 | 7,286 / 6,387 / 13,786 |
| Varied GNN | .315 | .168 | .158 | .0035 | 6,399 / 7,461 / 12,180 |
| Varied transformer | .313 | .159 | .160 | .0041 | 7,418 / 6,500 / 12,430 |
| Varied graph + flat | .330 | .179 | .141 | .0085 | 6,981 / 5,003 / 11,666 |
| Varied attention mean | .315 | .169 | .147 | .0050 | 6,288 / 6,411 / 11,479 |
| Varied ridge | .317 | .174 | .167 | .0037 | 7,365 / 6,614 / 13,977 |
| Varied extra trees | .313 | .168 | .161 | .0096 | 8,809 / 6,316 / 11,050 |

**The continuation changed the result profoundly.** With native first in both comparisons, changing just the remaining policy left 13.8% of native population by the last crossing. A large difference from native throughout therefore cannot be assigned to a forecaster that chooses only the first action.

* Under the common follow-up rule, none of the 42 method-by-world results beat native first for population at 100 years. At 600 years 28 did. None beat native first for accumulated welfare at any of the three horizons. A population proxy would hide this separation.
* At 600 years the varied GNN and transformer reached 107.1% and 108.2% of the uniform program baseline. They reached just 84.8% and 85.6% of a fixed fields opening. Both fields and commons exceeded every selector on geometric population at 300 and 600 years. The controls are shown after inspecting the deployment results. The linked data includes every script.
* Replacing the **opening** and then playing the game with native decisions is a different experiment. It is needed to decide whether these rankings transfer to a stronger continuation.

## Can the Elder separate civic choices from economic style?

The original capital and commons rules changed several things at once. We [held the economic orders fixed](THREE_GRAPH_STATE_PREDICTION.md#do-the-networks-understand-the-three-institutional-decisions-separately) and changed focus, immigration and fission. All villages received the same edit at once. A difference can therefore include the response to another village's policy. Later decisions still used the common continuation. This tests an initial intervention, with any persistence the simulator allows.

* [Twelve fitting histories and nine inspection histories](../evidence/three-graph-elder/opportunity/transitions/civic-decision-scores.json.gz) gave 219 joint paths and 1,314 settlements of a turn. We extended 73 of the paths to [600 years](../evidence/three-graph-elder/opportunity/transitions/civic-calendar-scores.json.gz) for 2,635 turns including the first six. There were no refusals.
* We trained the same models again, replacing the six economic programs with six individual edits at 286 of 1,283 openings, or 69 of 279 for the calendar. We kept the other programs, the number of slots, draws and scales fixed. This measures the cost of substitution at a fixed training budget.
* In inspection, 199 opening villages had 15 orders each. There were 2,553 distinct local submissions within openings. Of the single edits, 266 reproduced continuity. Of the 1,592 combinations, 166 matched continuity or a single edit. None matched the earlier 16 local options at that opening. All eight triples of settings occurred in the short training data. The complete public proposals including their bands had no exact training matches.

### Separate instructions helped with combinations

We tested each instruction at **four settings of the other two**. The [pair table](../evidence/three-graph-elder/opportunity/transitions/civic-effects.csv) records results for each setting. On decision one the 796 comparisons per instruction reused the same 199 owners and eight joint settings in each world. Mean signed population change was zero on all three axes. Changes for individual owners offset one another.

| Change | Mean shift in stratification | Positive / changed | Population changed | Number of splits changed |
|---|---:|---:|---:|---:|
| Centralized vs communal | +.1944 | 796 / 796 | 21 | 1 |
| Restricted vs open | +.0617 | 712 / 712 | 81 | 9 |
| Discourage vs encourage fission | +.0614 | 711 / 713 | 12 | 23 |

Always predicting an increase would get almost every changed sign right. **Magnitude** is a stronger test. Below is the mean absolute error in the change in stratification, in the simulator's units. The first number uses varied programs. The second uses the substitution. The simple mean uses just the isolated fitting effect for the same policy, age and horizon.

| Predictor | Focus | Immigration | Fission |
|---|---:|---:|---:|
| Zero effect | .1944 | .0617 | .0616 |
| Mean from isolated edits | .0443 | .0226 | .0248 |
| Flat | .0913 → .0708 | .0245 → .0266 | .0418 → .0350 |
| GNN | .0524 → .0403 | .0338 → .0285 | .0279 → .0233 |
| Transformer | .0561 → .0466 | .0330 → .0267 | .0321 → .0261 |
| Graph + flat | .0445 → .0482 | .0295 → .0309 | .0253 → .0283 |
| Attention mean | .0431 → .0373 | .0316 → .0255 | .0285 → .0232 |
| Ridge | .0505 → .0486 | .0243 → .0248 | .0330 → .0288 |
| Extra trees | .1853 → .1932 | .0591 → .0614 | .0547 → .0612 |

Both initializations of both attention networks improved on all three combination tests. The graph + flat mean worsened on all three despite improving on the isolated comparisons. With other instructions left at their original settings, the simple mean beat the two-seed average of each attention network on all three edits. One GNN fit at seed 79 beat that control on focus.

For example, discouraging fission raised stratification by .0288 with communal focus and open immigration, and by .0864 with centralized focus and restricted immigration. After substitution the GNN predicted .0274 and .0674, the transformer .0276 and .0613. The simple mean predicted .0567 in both cases. The networks captured part of the interaction. Both understated the larger effect.

### What did the economic examples buy?

The GNN's one-step error on changes across all 45 fields on the **civic** menu fell from .0252 to .0207, and the transformer's from .0209 to .0179. On the **original** 16 options across all 821 map observations, the errors went up from .0817 to .0829 and .0809 to .0843 respectively. Population regret on those options rose from 38.28 to 61.66 people for the GNN and from 44.59 to 49.15 for the transformer. Flat went from 51.85 to 67.13 and graph + flat from 43.56 to 51.70. The average of the two attention forecasts went the other way, from 46.07 to 39.62.

The size of the GNN loss depends heavily on initialization. Regret changed from 39.74 to 39.82 at 73 and 36.83 to 83.51 at 79. Large settlements amplify these counts. Dividing regret by each opening population before averaging still gives a greater loss for all eight neural fits, from 5.82% to 7.05% for the GNN and 6.68% to 7.35% for the transformer. The [original menu selections](../evidence/three-graph-elder/opportunity/transitions/civic-decision-choices.npz) let readers check this sensitivity. Future comparisons should preserve economic coverage and measure the cost of adding separate civic examples under matched compute.

At **600 years**, 196 of 208 stratification comparisons per instruction had readings at both endpoints. Population and splits were observed on all 208. The signed shifts averaged −.0028, −.0072 and −.0028. The mean absolute shifts were .0853, .1009 and .1189. No action-conditioned method improved on zero in mean error on any of these three effects in either training group. The state-only fits tied zero. With the substitution the GNN's errors were .1013, .1105 and .1231, and the transformer's .0983, .1138 and .1327. These results leave open what would happen under a sustained institutional policy.

## What if civic instructions are renewed throughout the 600 years?

A one-time intervention and a standing institution produced very different targets. We paired each earlier civic path with another that kept the **opening, inputs, first response and economic continuation rule** intact. We reissued the three original civic settings at every later decision, including the first decision of a new daughter. This was a choice by the experiment's Elder. [Fission](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Fission.cs#L1116-L1123) and [civic initialization](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L1027-L1053) still give daughters their native opening state.

The [fitting runs](../evidence/three-graph-elder/opportunity/transitions/renewal-fit.json.gz) took 4,028 turns on 112 paths. The [45 inspection paths](../evidence/three-graph-elder/opportunity/transitions/renewal-inspection.json.gz) took 1,620 turns. None refused. Of 42,963 inspection orders renewed after the opening, 12,760 changed at least one setting relative to the ordinary continuation at that state and 16,859 were for daughters or later descendants. All 43,638 readings on existing settlements agreed with the requested settings on all three axes. At birth, all 1,055 new camps differed from the requested fission and immigration settings, and 885 differed on focus.

We retrained all predictors with the same inputs and sampling, replacing the outcomes only. Results below use the common observed cells, 102,042 of 105,300 possible. There are 52 original owners across three worlds and 15 options. For the two extreme triples the difference is **centralized, restricted, discourage** minus **communal, open, encourage**. The [protocol](THREE_GRAPH_STATE_PREDICTION.md#does-renewing-a-public-policy-change-the-prediction-problem) specifies how to compare single instructions at all four combinations of the other two. Each pair changes instructions for all villages simultaneously.

| Year threshold | Observed pairs at the extremes | Mean stratification difference after one order | After renewal | GNN MAE for renewal | Transformer MAE | Additive mean MAE |
|---|---:|---:|---:|---:|---:|---:|
| 100 | 51 | +.2885 | +.8572 | .1295 | .1507 | .1585 |
| 300 | 49 | +.0059 | +1.1174 | .2065 | .2442 | .3031 |
| 600 | 49 | −.0053 | +1.1930 | .2363 | .3183 | .3568 |

The realized review dates were 116.7–117.8, 311.9–315.1 and 604.5–610.3 years after the opening. The one-order mean near zero hides a mean absolute difference of .1268 and a standard deviation of .2108. Under renewal, all 49 year-600 differences were positive with a standard deviation of .2951. The mean control adds the three isolated fitting responses. It never sees the crossed inspection outcomes.

### How much can an Elder predict about its own village?

The first four columns are errors in **stratification differences** at year 600 under renewal. The next measures the error in predicting how much renewal changes the two extremes' difference, using separate forecasts for both schedules. The final two columns are standardized absolute errors over all 45 fields under renewal. State error includes continuity, effect error subtracts it from each other option. [Paired results](../evidence/three-graph-elder/opportunity/transitions/renewal-scores.json.gz) and [per-seed contrasts](../evidence/three-graph-elder/opportunity/transitions/renewal-effects.csv) include the other dates and both directions of transfer.

| Predictor | Focus | Immigration | Fission | Extremes | Change in extremes | State | Effect |
|---|---:|---:|---:|---:|---:|---:|---:|
| GNN | .1619 | .1308 | .1318 | .2363 | .2728 | .2994 | .1277 |
| Transformer | .2082 | .1250 | .1359 | .3183 | .3174 | .3220 | .1329 |
| Flat | .2339 | .1253 | .1418 | .3876 | .4172 | .3253 | .1300 |
| Graph + flat | .2287 | .1653 | .1438 | .4124 | .3884 | .3067 | .1276 |
| GNN and transformer mean | .1598 | .1211 | .1252 | .2644 | .2842 | .2922 | .1213 |
| Ridge | .2529 | .1467 | .1844 | .4306 | .4644 | .3425 | .1336 |
| Trees | .5025 | .2122 | .2662 | .9648 | .9565 | .3328 | .1280 |
| Mean by isolated instruction | .2534 | .1455 | .1733 | .3568 | .3470 | — | — |
| Persistence and zero effect | .6713 | .2268 | .2789 | 1.1930 | 1.1982 | .4558 | .1319 |

* **Schedule matters.** Applying the one-order forecasts to sustained endpoints raised GNN and transformer error to 1.1786 and 1.2206. Applying sustained forecasts to one-order endpoints gave .9986 and .9272. On their own one-order labels the two errors were .1296 and .1377, both above the .1268 zero-effect error. These are separate fits for a known continuation. The input alone cannot tell the Elder which future rule an evaluator will use.
* **Context helps on some axes.** On the renewed crossed comparisons, randomly reassigning forecasts within the same world and background policy raised GNN errors to .2006, .1394 and .1582. Transformer errors became .2179, .1271 and .1541. The mean observed shifts were +.6713, +.2267 and +.2789. Their standard deviations were .2625, .2030 and .2312 across 194, 195 and 194 observed comparisons. The effect of matching was small for immigration. On isolated immigration edits the simple mean beat both (.0141 versus .0430 and .0339).
* **Magnitude matters.** At the extremes the GNN predicted a mean difference of +.9934 and the transformer +.9219. Their errors were .2270 and .2455 across the two GNN fits and .3431 and .2934 for the two transformer fits. Both benefit from the large shared direction. Several other state changes remain difficult. Under renewal the average error in extra people at the two extremes was 483 for the GNN and 473 for the transformer, compared with 503 for the additive mean, 468 for ridge and 580 for zero. Errors in additional splits were 4.21, 4.19, 4.36, 4.67 and 5.73 respectively.

Keep the duration of a commitment explicit in future state prediction targets. Renewing every instruction everywhere is a strong scenario assumption. This experiment does not show an actor can infer another Elder's intentions, or that any one civic regime is desirable.

## Why did discouraging fission produce more splits?

**With the current rules a policy name is a poor guide to its realized effect.** After seeing the outcome, we [replayed](THREE_GRAPH_STATE_PREDICTION.md#do-the-names-of-the-fission-policies-describe-their-effects) all 30 sustained inspection paths with an explicit fission edit. All 1,080 joint decisions matched the original trajectories. The [native audit](../evidence/three-graph-elder/opportunity/transitions/renewal-fission.json.gz) confirms the policy actually executed, the parent, the daughter, and the recorded outcome at each split. No model used this private diagnostic.

| Background policies | Fission request | Splits on turn one | By 100 years | By 300 | By 600 | Decisions with a site evaluation through 600 | Of these, failed the mover test |
|---|---|---:|---:|---:|---:|---:|---:|
| Four combinations | Encourage | 4 | 4 | 4 | 4 | 6,350 | 6,346 |
| Four combinations | Discourage | 8 | 43 | 387 | 881 | 13,676 | 12,786 |
| Other two unchanged | Encourage | 0 | 0 | 0 | 0 | 1,555 | 1,555 |
| Other two unchanged | Discourage | 1 | 8 | 86 | 170 | 3,128 | 2,957 |

These are [cumulative event counts](../evidence/three-graph-elder/opportunity/transitions/renewal-fission.csv). The four combinations include 208 opening owners across profiles, with the same 52 owners repeated four times. Counts include decisions and splits of descendants. After many splits the two sides have very different numbers of active camps. Looking only at the final counts exaggerates the initial difference. For the four combinations the 881 splits came from 322 on Continents, 199 on Pangaea and 360 on Archipelagos. Of these 726 were triggered by crowding and 155 by distress. Nine more proposals passed evaluation but conflicted with another destination. All four on the other side occurred under distress.

[The policy mapping](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Fission.cs#L65-L71) and the exact saved configurations explain why the direction is plausible. The simulator uses the physical demographic rules. Discourage requests an initial 15% daughter with a base mover gain of .080 and kin affinity .5. Encourage requests 40%, .0955 and 1.0. Both have a minimum daughter size of 12, a cooldown and the same [legality and distress rules](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Fission.cs#L692-L712). Civic conditions [adjust the threshold](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Fission.cs#L303-L318). The [social evaluation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/SocialRelocation.cs#L343-L371) compares expected utility for movers, aggregate welfare and harm to those staying. The [diagnostic stages](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Fission.cs#L509-L535) record the first reported reason an evaluated move failed.

Of the 208 paired first decisions, 172 reached a destination decision under both requests. With Discourage, 148 had smaller candidate groups, 148 had larger predicted mover gains and all 172 had a lower effective threshold. Holding the observed mover benefit fixed and comparing it with the **other** request's threshold reduces the eight passes for Discourage to four. Applying the lower threshold to the Encourage forecasts leaves four passes. This is arithmetic on a completed forecast. It does not recalculate the site search, household composition or native resolution. The two policy choices change several things together.

### Did the predictors learn the inversion?

At 600 years, discouraging fission added **4.216 splits per founder** in the crossed comparisons and 3.269 when only the fission order changed. All 156 nonzero differences among the 208 crossed comparisons were positive. A constant positive forecast gets every changed direction right. The GNN and transformer achieved 99.0% and 98.7%, but tended to predict far too small a difference. The table measures absolute error over **all** pairs including ties. The final column measures errors in the accompanying population difference, whose observed mean was +417 people.

| Predictor for renewed orders | Predicted mean extra splits, crossed | Split MAE, crossed | Split MAE, isolated | Population MAE, crossed |
|---|---:|---:|---:|---:|
| GNN | 1.739 | 3.161 | 2.103 | 370 |
| Transformer | 2.107 | 2.999 | 2.163 | 368 |
| Flat | 2.176 | 3.093 | 2.428 | 330 |
| Graph + flat | 2.562 | 2.654 | 1.981 | 363 |
| GNN and transformer mean | 1.782 | 3.023 | 1.991 | 335 |
| Trees | .314 | 4.010 | 3.071 | 414 |
| Ridge | 1.887 | 3.389 | 2.589 | 371 |
| Mean by isolated instruction | 3.391 | 3.183 | 2.421 | 408 |
| Zero change | 0 | 4.216 | 3.269 | 438 |

**Gameplay question for review.** Should the names indicate an intended size and kinship strategy, or should encouragement increase the propensity to split in matched conditions? The latter is unverified and fails on these paths. Preserve actual native events as training targets. Avoid rewarding the direction implied by an enum name. We left all simulator rules intact.

## Can a fresh observation rescue the forecast?

We [replayed all 48 paths](../evidence/three-graph-elder/opportunity/transitions/reobserve.json.gz) on the three young native histories through the last decision before each crossing. All 1,728 steps matched. From each new save we compared two simultaneous orders, continuity at **that date** and the scheduled next action. All 144 additional continuity branches settled. There were 886 current owners at 100 years, 1,713 at 300 and 2,923 at 600. These are observations on related histories. The [fresh scores](../evidence/three-graph-elder/opportunity/transitions/reobserve-scores.json.gz) use the frozen one-decision predictors.

### Predicting one turn on a much later map

One-step effect error over the 45 fields fell with varied training in **all 24 paired comparisons** of four encoders, two initializations and three dates. The simple zero forecast became a stronger competitor on later states. The three middle columns compare the narrow and varied training sets. The right columns measure the varied models on that final turn near 600 years.

| Predictor | 100 | 300 | 600 | State error | Error in population effect, people | Sign on 489 population changes |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | .1026 | .0750 | .0789 | .3549 | 2.92 | 0% |
| Flat | .1341 → .0992 | .1086 → .0924 | .1196 → .1071 | .3030 | 4.45 | 75.6% |
| GNN | .1161 → .0884 | .0909 → .0741 | .0966 → .0868 | .2687 | 3.41 | 72.3% |
| Transformer | .1148 → .0856 | .0898 → .0714 | .0944 → .0830 | .2578 | 3.49 | 63.2% |
| Graph + flat | .1277 → .0976 | .0999 → .0810 | .1070 → .0946 | .2757 | 4.45 | 76.2% |
| Attention mean | .1110 → .0814 | .0863 → .0675 | .0905 → .0794 | .2490 | 3.29 | 69.6% |
| Extra trees | .1287 → .1144 | .1020 → .0940 | .1061 → .1084 | .2978 | 4.14 | 56.1% |
| Ridge | .4716 → .1502 | .4476 → .1431 | .5086 → .1677 | .4252 | 6.89 | 71.6% |

* The last comparison included 223 population gains and 266 losses, so always predicting a loss scores 54.4% on changes. Of 355 unchanged local requests, ten still had a changed population under the joint orders.
* Neither attention model reliably knew when the population would stay the same. The other 2,434 observations had zero population difference. The GNN predicted .83 people of absolute change on average there, the transformer .78. Across all 2,923 local comparisons no action-conditioned model improved on zero in mean absolute population-effect error. The state-only controls tied it.
* Near 600 years the two attention models each beat zero on the **same five** of 45 effects averaged over fits. These were plant and animal food stocks, stratification, gross food production and expedition deliveries. Stratification errors were .1340 and .0965 against .3579 for zero. Both lost to zero for total food, people and herd size. Knowing the state and learning about a few responsive controls can coexist with weak overall predictions of the effect of acting.

### Estimating the population of an existing lineage

Here we compare the **same 52 opening families and 16 histories per family**. The [updated estimates](../evidence/three-graph-elder/opportunity/transitions/reobserve-people.npz) sum across the actual descendants in each history at its last decision. All 832 founder-history totals at each date reconciled exactly with the original calendar labels. At 600 years 44 of these histories had no living representatives before that last decision and contributed known zeros. The numbers below are mean absolute errors in people at the 600-year crossing. The difference columns compare each history with the history that began with continuity.

| Predictor | From opening | With fresh state | Difference from opening | Difference with fresh state |
|---|---:|---:|---:|---:|
| Carry population forward | 366.7 | 24.1 | 153.3 | 18.7 |
| Flat | 286.1 | 22.1 | 191.5 | 17.5 |
| GNN | 295.5 | 26.2 | 170.1 | 17.1 |
| Transformer | 285.5 | 28.3 | 177.8 | 17.8 |
| Graph + flat | 301.8 | 27.4 | 192.6 | 17.8 |
| Attention mean | 278.4 | 26.4 | 170.3 | 17.1 |
| Extra trees | 268.4 | 20.5 | 156.0 | 17.4 |
| Ridge | 364.1 | 20.7 | 229.1 | 18.9 |

Seeing the near-final population accounted for most of the improvement. On the 573 nonzero differences among 780 comparisons with continuity, simply carrying it forward got 94.4% of signs right. The GNN reached 96.2% and the transformer 95.5%. Both were less accurate on total population than carrying it forward. **These updated forecasts are retrospective.** To use them at the initial choice one would need to simulate those other histories first.

## Would the first orders work with a different future policy?

We replayed each opening exactly, including the actions of other villages. On the next turn native took over in every settlement. The common scripts remained the future rule in training. The [192 distinct handoffs](../evidence/three-graph-elder/opportunity/transitions/calendar-handoff.json.gz) comprised 48 original profiles, 18 extra profiles with the same strategy in every village, and 126 orders assembled from the model scores. The first response matched in all 192. There were 4,175 settled turns and 34 refusals. We retained all earlier observed dates and no later ones.

### The sign of a long-run benefit can change

Compare the change in a founder's population relative to continuity **under the same future rule**. Then change the future rule and recompute both sides. These comparisons use the original rotated profiles, so peers may change their opening actions too. There are 52 original owners × 15 alternatives before censoring.

| Years | Observed under both rules | At least one person of difference under both | Opposite signs | Mean absolute effect under common rule | Under native |
|---|---:|---:|---:|---:|---:|
| 100 | 727 | 233 | 78 (33.5%) | 19.3 | 51.5 |
| 300 | 711 | 298 | 148 (49.7%) | 54.6 | 213.9 |
| 600 | 711 | 418 | 218 (52.2%) | 147.7 | 502.6 |

The [paired errors](../evidence/three-graph-elder/opportunity/transitions/calendar-handoff-scores.json.gz) use exactly those observable cases at each horizon. At 600 years the GNN's mean absolute population-effect error rose from 163.9 to 519.7 people under the change in future rule. The transformer's rose from 170.7 to 528.7. Both were already worse than predicting zero on this subset under the original rule. Both remained worse under native. Only 16 owners had every profile available at 100 years and none did at 300 or 600. There is no complete late menu on which to estimate ranking regret.

### One decision followed by native play

These interventions instead use the actual **assembled joint requests**, with all founders choosing from their own menus. Each year's selector aimed at that year's endpoint. Ratios are geometric means of population relative to native from the start. The final two columns compare population with the same future rule after a continuity opening, and the change in welfare per person-year against native throughout. Welfare differences are arithmetic means.

| First order | 100 | 300 | 600 | Worlds at 600 | 600 vs continuity | 600 welfare difference |
|---|---:|---:|---:|---|---:|---:|
| Continuity | .983 | 1.149 | 1.115 | All three | 1.000 | −.039 |
| Fields | 1.074 | 1.226 | 1.238 | All three | 1.111 | −.031 |
| Commons | 1.113 | 1.178 | 1.140 | All three | 1.023 | −.025 |
| Varied flat | 1.081 | 1.153 | 1.147 | All three | 1.029 | −.021 |
| Varied GNN | 1.098 | 1.185 | 1.208 | All three | 1.084 | −.029 |
| Varied transformer | 1.066 | 1.136 | 1.105 | All three | .992 | −.019 |
| Varied graph + flat | 1.099 | 1.147 | 1.145 | Pangaea, Archipelagos | .985 | −.017 |
| Varied attention mean | 1.078 | 1.148 | 1.092 | All three | .980 | −.027 |
| Varied ridge | 1.064 | 1.135 | 1.041 | All three | .934 | −.019 |
| Varied extra trees | 1.044 | 1.098 | 1.109 | Continents, Pangaea | 1.002 | −.024 |

All displayed 100- and 300-year ratios have three paired worlds. The 600-year ratios on two worlds have different denominators. In the GNN row, the three last populations were 63,604, 52,942 and 76,887. The fixed fields opening gave 71,385, 52,735 and 74,073. The GNN narrowly won in two of these worlds and lost by more in the third. This is a descriptive comparison of three starts on the same inspection seed.

**An opening can outperform native on population while losing on welfare.** Of 42 model selections at 600 years across both curricula and the three worlds, 32 reached the threshold under native continuation. Of those, 30 beat native throughout on population, 14 beat a continuity opening, nine beat fields and none beat native throughout on cumulative welfare per person-year. On all 32 paths the identical first order followed by the common scripts produced fewer people. A model that makes a single favorable choice still needs a way to sustain the economy.

### What stopped 34 handoffs?

The [offline diagnostic replay](../evidence/three-graph-elder/opportunity/transitions/calendar-handoff-errors.json.gz) reproduced all 34 refusals across 168 attempted turns. All 34 reported the same invalid pasture destination in the automatic economic plan. The first manual orders had been accepted. In 28 cases the simulator refused decision three. The remaining six stopped at decision 14.

We checked each of 44 invalid standing assignments across those 34 cases. The same player, camp and destination were present at every decision after the opening. Each destination remained valid through the previous decision. The home location changed before the refusal. In 21 assignments the destination became home. In the other 23 the destination was no longer visible. See the [automatic plan and validation path](#an-automatic-handoff-can-fail).

| Opening source | Joint orders | Joint orders with at least one explicit away site | Of these, stopped | Stopped without a site |
|---|---:|---:|---:|---:|
| Original profiles | 48 | 8 | 4 | 0 |
| Additional fixed economic programs | 18 | 3 | 3 | 0 |
| Narrow selectors | 63 | 27 | 25 | 0 |
| Varied selectors | 63 | 2 | 2 | 0 |

This last cross-check is retrospective. The narrow and varied selectors issued 83 and 35 pastoral orders respectively in 1,092 owner decisions each. Of those, 50 and two specified an away site. The smaller number of refusals under varied training went along with much less exposure to this action. It cannot show that the models learned to manage the risk. A rotated profile can include pastoral decisions even if its profile name is fields or capital.

A separate simulator decision is needed on how to handle a standing destination after relocation. Preserve the rule requiring reachable, known territory. The interface should indicate why an old instruction no longer applies and allow a fresh destination or an explicit return home. No gameplay rule, failed transition or policy request was changed here.

## What happens when a strategy is missing from pretraining?

We repeated the training six times, each time replacing one opening strategy with an adaptive order at the same intended fraction of workers. Each model still saw seven proposals per fitting opening. Each evaluation compares **one** proposed order with continuity under the same checkpoint. A model never gets to pick a checkpoint for a proposal. The [protocol](THREE_GRAPH_STATE_PREDICTION.md) specifies how other villages and later orders can still use the omitted strategy. The [table](../evidence/three-graph-elder/opportunity/transitions/omission.csv) contains all four horizons and both optimizer seeds where applicable.

**Most of the one-step benefit depended on seeing the strategy.** On maps, each column below pools 821 openings times six comparisons. Omitted measures each strategy under the fit that left it out. Retained measures it under the five fits that each left out another strategy. The last two columns repeat the test on 72 town histories forming 36 pairs. The two histories of each pair have identical first orders and first-step outcomes. Lower standardized effect MAE is better.

| Predictor | Maps, narrow | Varied | Omitted | Retained | Towns, varied | Towns, omitted |
|---|---:|---:|---:|---:|---:|---:|
| GNN | .1446 | .1167 | .1409 | .1168 | .0606 | .1390 |
| Transformer | .1432 | .1136 | .1424 | .1150 | .0581 | .1535 |
| Flat | .1749 | .1358 | .1850 | .1350 | .0749 | .1584 |
| Graph + flat | .1562 | .1203 | .1519 | .1194 | .0664 | .1405 |
| GNN and transformer mean | .1378 | .1085 | .1358 | .1089 | .0494 | .1371 |
| Trees | .1693 | .1333 | .1648 | .1316 | .0549 | .1189 |
| Ridge | .8475 | .1793 | .5881 | .1762 | .0849 | .5042 |
| Zero effect, state-only or mean | .1305 | .1305 | .1305 | .1305 | .0934 | .0934 |

There is still a village-specific signal. On matched maps, swapping forecasts within the same program and intended strength raised GNN error from .1411 to .1623 and transformer error from .1426 to .1654 for the omitted orders. Both still lost to zero effect. At six decisions even full varied training missed that baseline on these six strategies (.2420 and .2406 against .2261). These are the six complete programs only. The earlier 16-option experiment also included probes and other much smaller changes.

### What did the models really see?

No omitted inspection order exactly matched an order in its training set, either as a request hash or as the public proposal including its projection. Within training, zero to six omitted public proposals per style were reproduced elsewhere. A strategy can also be unfamiliar in a much more elementary way. We checked the signs of each changed order coordinate against continuity without looking at its size or at forecast bands. The last three columns count openings out of 821 in the omitted fit where every individual direction appeared at least once, every pair appeared together at least once, or a single example matched the whole pattern.

| Program | GNN varied → omitted | Transformer varied → omitted | Every direction | Every pair | Whole pattern |
|---|---:|---:|---:|---:|---:|
| Fields | .1136 → .1159 | .1072 → .1149 | 821 | 137 | 22 |
| Pastoral | .0783 → .0850 | .0790 → .0845 | 4 | 4 | 4 |
| Water | .0891 → .0923 | .0866 → .0964 | 4 | 4 | 4 |
| Capital | .1435 → .1734 | .1388 → .1812 | 4 | 1 | 1 |
| Commons | .0863 → .0941 | .0797 → .0939 | 11 | 3 | 3 |
| Merchant | .1899 → .2852 | .1905 → .2840 | 4 | 1 | 0 |

With full varied training, every individual direction occurred for every style. For fields, pair and whole-pattern coverage rose to 815 and 763. Leaving out merchant had the largest effect on average error, but it also took away examples of using particular controls. Only the fields comparison consistently tests combining familiar directions. Even here an order can share its signs with another while differing in dose, location and the input that binds.

### A small average change hid a large allocation error

There were 1,857 nonzero one-step population changes in 4,926 comparisons. Across these, GNN direction accuracy fell from 63.2% to 55.5% and transformer accuracy from 59.8% to 53.8% when the strategy was missing. A binary choice selected the proposal only for a positive forecast. The mean number of people missed compared with the better of that proposal and continuity rose from 8.84 to 27.20 and 11.02 to 22.99 respectively. Always holding missed 7.57. These numbers depend on the choice set. A model can be better at picking from 16 options and worse at deciding whether to take a particular risk.

For **fields alone**, holding missed 5.09 people per opening, always using fields missed 119.77. There were 134 gains, 175 losses and 512 ties. The [workforce audit](../evidence/three-graph-elder/opportunity/transitions/omission-support.json.gz) breaks down the losses. The final column divides total regret at the 115 openings by total regret at all 821 openings, summing over both fits first for randomized models.

| Predictor | People missed, varied | Without fields | Without fields, per 100 initial residents | Pooled share of missed people from the 115 stewardship transfers without fields |
|---|---:|---:|---:|---:|
| GNN | 5.22 | 94.56 | 3.86 | 87.2% |
| Transformer | 7.91 | 67.74 | 2.87 | 83.4% |
| Flat | 2.37 | 101.93 | 3.25 | 94.8% |
| Graph + flat | 2.97 | 44.76 | 1.90 | 83.9% |
| GNN and transformer mean | 4.11 | 99.21 | 3.88 | 87.5% |
| Trees | 4.74 | 54.89 | 2.65 | 85.0% |
| Ridge | 3.40 | 13.62 | 1.34 | 43.5% |

Without fields, the models saw only **five** openings with fewer stewards and more farmers in a proposal, compared with 169 in varied training. Just one example removed the whole stewardship workforce, compared with 82. At inspection, the GNN and transformer trained without fields moved the entire crew in 39.5 and 30 of 45 such cases on average across seeds. With fields the counts were zero and 1.5.

The 308 openings from the oldest saves account for 93,872 of the 98,328 people lost when fields underperformed continuity. Large villages dominate the absolute count. This triggered a separate native check of the labor transfer. Multiple changes in the original orders, including neighbors' choices, make the source of the losses ambiguous.

## What happens if only the workforce changes?

**The opportunity cost of a worker depended much more on where that worker came from than on where they went.** We reran all 115 openings where the fields order would draw from civic stewardship. We changed one owner's staffing at a time, preserving that owner's other orders and every other owner's continuity request. We kept the original projector and all earlier models frozen. These are older histories selected after studying the failure, so the result cannot estimate how often this situation occurs in the game.

All 21 common references replayed exactly and all 1,608 new submissions settled on the first try. We used four sizes up to the original fields transfer, which ranged from four to 942 workers with a median of 204. A first turn here spans 13.14 to 17.20 years. The [menu and outcomes](../evidence/three-graph-elder/opportunity/transitions/steward.npz) preserve the mapping to the original public inputs. Each row below compares two native resolutions of the same opening.

| Workers moved from stewardship to farming | Mean change in population | Change per 100 starting residents | Gains / losses | Change in civic coverage | Change in gross food |
|---|---:|---:|---:|---:|---:|
| One quarter | −118.9 | −1.98 | 2 / 33 | −.067 | +1,443 |
| Half | −283.1 | −5.89 | 2 / 38 | −.141 | +2,573 |
| Three quarters | −482.9 | −11.46 | 5 / 49 | −.247 | +3,608 |
| Full | −734.1 | −18.55 | 2 / 63 | −.425 | +4,388 |

The full transfer reproduced the original bundled population difference exactly at 98 openings. In 60 of the 63 losses, gross food changed by less than one unit. In the other three, it increased. Averaged across all 115, births fell by 28, deaths rose by 701 and net migration accounted for the remaining difference. Welfare fell .159 on the 103 complete pairs. The other 12 lacked complete measurements, so this average excludes them. The reverse full transfer from farming to stewardship averaged −4.95 people with 11 gains, eight losses and 96 ties. It gave up 9,101 gross food units on average.

### A concrete example

In `83-Continents-51-native`, owner 21 started with 8,012 people, including 6,225 farmers and 928 stewards. Over 13.24 years, gross production stayed at 468,800 food in every case below. At full transfer there was one split. We include the daughter in population and do not impute missing welfare.

| Moved from civic work | Civic coverage | Births | Deaths | People after farming transfer | People after herding transfer |
|---|---:|---:|---:|---:|---:|
| 0 | .977 | 4,665 | 4,989 | 7,688 | 7,688 |
| 232 | .780 | 3,613 | 6,711 | 4,914 | 4,914 |
| 464 | .536 | 3,005 | 7,401 | 3,616 | 3,616 |
| 696 | .276 | 2,599 | 7,749 | 2,862 | 2,862 |
| 928 | .000 | 2,304 | 7,947 | 2,369 | 2,369 |

Coverage, births and deaths are from the farming comparison. This village had no livestock at the start or after any of the 17 choices. Assigning herders alone could not give it a herd here. Transferring 232 farmers into stewardship produced 8,043 people. Moving farmers to herding at any dose left 7,688. The simulator caps [coverage](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L757-L767) by both civic capital and staffing. Coverage can reduce [crowding pressure](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L793-L801) in [physical demography](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Demography.cs#L76-L88). Changing staffing alone reproduced the loss. This check does not decompose all paths from staffing to mortality.

### A test of the source and destination jobs

Of the 115 openings, 86 offered the herding profession, and 78 of those had livestock. At the full dose, keeping the same steward crew and switching the destination from farming to herding changed the mean population by **+8.05**. There were five gains, two losses and 79 ties. Keeping herding as the destination and taking farmers instead of stewards changed the mean by **+761.19**, with 46 gains, five losses and 35 ties. The mean absolute changes were 10.67 and 782.91. Among the 78 openings with livestock, the two signed differences were +8.87 and +755.68. Even at a quarter dose the differences in means were −10.0 and +127.7.

For the second comparison, using farmers preserved .455 more civic coverage on average while costing 8,590 gross food. A labor transfer on its own was a weak way to test actual herd expansion. Both full herding transfers increased herd stock by 33 at the same one of the 86 openings. At the others the stock was unchanged. Dairy output changed by at least one unit at 14 openings with the steward crew and 19 with the farmer crew. The largest difference in recorded pasture use was below 2 × 10⁻¹². Traction was unchanged. Keep bids, animals, forage access and labor as separate decisions.

### Can the models price that cost?

The first four columns give **people missed** relative to the best population on the same menu of nine or 17 options including continuity and every available dose. The last columns use the full varied curriculum. They report the predicted mean effect of moving stewards to farming (actual −734.1), the mean advantage of sending farmers instead of stewards into herding (actual +761.2), and standardized effect MAE across all 45 targets. See the [full decision results](../evidence/three-graph-elder/opportunity/transitions/steward-scores.json.gz) and [individual worker comparisons](../evidence/three-graph-elder/opportunity/transitions/steward-effects.csv).

| Predictor | Narrow | Without fields | Without pastoral | Varied | Stewards to fields | Farmers vs stewards for herding | Effect MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| GNN | 422.09 | 472.69 | 31.21 | 28.84 | −77.8 | +83.0 | .0894 |
| Transformer | 374.40 | 477.17 | 142.53 | 122.17 | −180.0 | +191.0 | .0806 |
| Flat | 601.57 | 649.96 | 27.09 | 26.79 | −463.0 | +426.5 | .0924 |
| Graph + flat | 687.30 | 212.33 | 29.80 | 26.06 | −506.9 | +456.1 | .0854 |
| GNN and transformer mean | 515.49 | 493.39 | 32.70 | 30.68 | −134.7 | +143.2 | .0827 |
| Trees | 49.47 | 105.41 | 28.42 | 36.00 | −339.3 | +291.3 | .0828 |
| Ridge | 34.54 | 29.13 | 28.71 | 28.71 | −603.2 | +566.8 | .2054 |
| Zero, state-only or mean | 29.99 | 29.99 | 29.99 | 29.99 | 0 | 0 | .0792 |

* Continuity was optimal, possibly tied, for 93 of 115 openings. Uniform choice missed 220.19 people. The full rules always transferring stewards to farming or farmers to stewardship missed 764.09 and 34.94. On the 86 eligible herding menus, holding missed 30.50, sending stewards missed 802.12 and sending farmers missed 40.93.
* The varied GNN correctly called 63 of 65 nonzero population directions for the full farming transfer in each fit. Always predicting a loss gets 63. Its mean forecast missed nearly nine tenths of the magnitude of the mean loss. Predicting civic coverage gave a mean reduction of .026 against .425 observed. The varied transformer predicted a .136 reduction. For the example above, both varied GNNs moved workers **into** stewardship and both varied transformers sent farmers to herding. Without fields both transformers sent all stewards to herding.
* The transformer had lower average effect error than the other neural predictors. Its .0806 mean still lost to zero at .0792. Seed 73 missed that baseline at .0857, while 79 beat it at .0756. Their varied fits missed 211.61 and 32.74 people on the full menu respectively. The GNN fits missed 29.47 and 28.22. Examples involving the expensive transfer during training mattered for both. Leaving out pastoral examples was much less costly. The result points to weak coverage of particular source and destination combinations and unstable estimates of their magnitude. It cannot identify an architecture winner.
