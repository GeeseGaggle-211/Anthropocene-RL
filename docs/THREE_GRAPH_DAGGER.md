# Expanding economic pretraining with DAgger

Local stability protocol, 16 December 2026. This follows the [transition experiments](THREE_GRAPH_TRANSITION_RESULTS.md). The question is whether adding new trades, labor substitutions, civic priorities and production bundles improves forecasts **and** the use of those forecasts after several decisions. A smaller error on the learner's own examples is insufficient.

## Fixed before looking at new outcomes

Use the [existing simulator and data contracts](THREE_GRAPH_STATE_PREDICTION.md). Freeze the transition study at learner `1bf20e2178a8a2c9b9a31da88bd666fe7458b44a` with simulator `0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2`. Keep the 56 semantic records, sparse relations, coarse public forecast bands, direct 45-output forecasts at 1, 2, 3 and 6 decisions, and separate exact native labels. No new simulator rule, planner override, private input, PPO objective or reward decision. The transformer here is the prior semantic attention comparator.

* Start from new weights. Use optimizer initializations 73 and 79 paired across all four neural encoders. Fit on the old 73 and 79 material **excluding** every 79 Pangaea history and town indices 0, 4, 8, 27, 31, 35 for 73 and 9, 13, 17, 18, 22, 26 for 79. Fit scales on continuity within that subset. Preserve map and town sampling at 3 to 1. Old histories include frozen prior controllers. They are shared historical fixtures and their upstream training predates this split.
* Use the excluded histories as development sentinels. Include fresh rollouts with unfamiliar combinations there. Reserve 83 for an end inspection only, including Archipelagos and the fusion and frontier towns. Its geography, prior histories and labor stress set have been studied before. Neither partition is a blind confirmation set. No seed in 3000–3059, VM, model selection, tuning on local scores or readiness inference.
* Score the same public candidates independently. Choose the greatest predicted first-step linked population change in standardized coordinates. The opening, unit and transform are shared and monotone for an owner. Resolve exact ties by menu order, continuity first. Keep predictions before clipping. Public labor and prices remain explicit. No intervention sees other simultaneous orders or future supplier changes.

## Three rounds of aggregate supervision

Start with the seven-way varied curriculum (continuity and six different strategies). Refit the repeated single strategy at six strengths for reference. Use the original 768 AdamW updates with batch 16. Then freeze the varied networks at round zero.

Each round uses the current DAgger checkpoint of **each encoder and initialization** to make all of its own subsequent map decisions jointly. Use its decisions for the focal town and a scripted partner for the other. This is pure learner collection (expert mix probability zero). In parallel, produce the same number of starts and scheduled queries with rotating public scripts. Reset to the same original native-prefix saves between rounds. Change curriculum, query rotation and partner regime together across rounds. Within a round they are matched across collectors. Do not interpret a difference between rounds as an isolated effect of the newest skill.

| Wave | Additional bundles available in a rotating six-slot block |
|---|---|
| 1 | Source-specific transfers and price or reserve changes |
| 2 | Also production staffing, gathering and work combinations, and food, herding and fishing alternatives |
| 3 | Also institutional changes and investment bundles |

Keep continuity and the six old styles on every menu. Use a separate block of six crossed interventions for development and final transfer. All options, including the crossing block, are generated from the actor's current public observation. A missing prerequisite can collapse an alternative into another public order. Report distinct requests. Do not hide rejected orders.

* Fit collection starts at three ages of each of three map worlds and 60 two-town openings. Query up to four owners per map on decisions 2 through 5 and the original town focal owner on decisions 2 and 4, with a deterministic public rotation independent of the model's scores. Retain attrition. Use a fresh decision after at least one actual roll-in.
* Freeze the entire WEGO joint request, then branch **one owner at a time** over its distinct requests, including the learner's own. Replay the chosen joint exactly. Record native receipts, lineage, calendar and outcomes. The second decision uses a common public continuation *rule* on each branch's own state, including the prescribed partner shift. It never supplies a proposed action at the first decision. Earlier data retain the longer horizons. Missing future labels stay missing. The old simultaneous-style comparisons have different peer actions and never supervise the new expert classification.
* The expert is the set of population-maximizing requests at one decision, including ties, on a **complete** unilateral menu. This is a finite, hindsight best response to the frozen joint. It supplies labels only. Maximizing the learner forecast gives the policy. Penalize minus log probability mass assigned to the expert set with a softmax temperature of 0.25 standardized units on this same forecast. Deduplicate exact requests first. An all-tie menu contributes zero. Monitor welfare, production and trade separately. A short population target has no authority to set long-run priorities.

## Comparisons and retention checks

Each subsequent wave continues from its own prior weights for 192 updates at a fixed learning rate of 0.0005 with a fresh AdamW optimizer. Batch 16, norm cap 1. Average two equal groups of eight menus with the previous masked state and action-minus-continuity loss. Add 0.05 times the expert loss on the second group for the two expert arms. Use all available rounds in equal expectation for that group. Match the sampled rows for the with and without expert comparison within each source.

| Arm | First group | Second group | Expert |
|---|---|---|---|
| Refresh | Old varied | All 13 old scripts including the six versions of steady | No |
| Scripts | Old varied | New scripted visits | No |
| Scripts + expert | Old varied | Same scripted visits | Yes |
| Visited | Old varied | DAgger's recorded visits | No |
| DAgger | Old varied | Each DAgger learner's own aggregate | Yes |

Visited is a matched replay control. Only DAgger generates its own next training distribution. Refresh matches the number of alternatives and optimization steps, while the available horizons and physical peer interventions differ. Compare against continuity, uniform over distinct orders, fixed strategies, input-blind or action-blind controls, ridge and extra trees on common exogenous data. Keep per-seed results, a GNN and transformer score mean as a descriptive ensemble, and the individual models.

**Pause between rounds.** On fixed development map panels check the first-step standardized effect MAE across observed channels and population missed per 100 opening residents against the menu maximum. Also check towns separately. Flag either metric increasing by more than 5% and more than 0.001 MAE or 0.05 people per 100 versus the prior checkpoint, for any fit. Track training versus development gap on like menus. Check finite values, masks, exact replay, splits, teacher coverage, aliasing and domain concentration before resuming. On any alarm run a prespecified retention diagnostic for all DAgger fits from that wave's starting checkpoint. Give the original data 75% instead of 50% of the loss, keeping the same batches and update count and scaling the expert term with the new data. This sibling never supplies the next roll-in. Log regressions and retain all arms. Fix invalid experiments at the source and repeat affected runs. No replacing a model or choosing a hyperparameter by the score.

## Reading the results

Compare the initial and successive checkpoints on unchanged development data and the frozen endpoints on 83. Separate old menus from new crossed menus, maps from towns and common from learner-generated states. Report standardized state and action effect errors against zero change, regret relative to continuity and the finite expert, error direction on nonzero effects and cases where the best response changes. Inspect the earlier isolated stewardship transfers, and measure whether predictions recover their size. Include seed disagreement and the contribution of large villages. Avoid row-independent uncertainty claims for related villages and histories.

Finally test repeated six-decision public choices on native-prefix map saves and town pairs with supplier changes, including native and simple scripted controls. Report execution failures and completed matched starts, population including descendants, trade, welfare coverage and actual elapsed time. At an equal number of decisions the economic horizon can differ. Policy feedback, partner behavior and births affect later observations. Use paired starts for comparisons. Neither an offline best response nor increased agreement on training visits demonstrates robust closed-loop performance.

### Pre-fit amendment

Independent review caught a fixture confound before any fit. Sampling only indices congruent to 5 modulo 6 would omit added lakes, the regular technology expansion and half the animal kinds. The indices above balance all six residues and all six kinds per fit seed. See [world construction](../tools/CapitalProbe/OpportunityWorld.cs#L174), [lake access](../tools/CapitalProbe/OpportunityWorld.cs#L231) and [species assignment](../tools/TransitionProbe/TransitionRoots.cs#L32). No scores informed the correction.

### Collection check before scoring

Four town fixtures produced the same scripted slots at every decision. The original scheduling hash used the turn and public subject IDs, which repeat across towns. Assign scripts exogenously by a separate deterministic permutation of each town cohort per turn and wave. Cycle slots 1–12 in that permutation. Each is scheduled five times per fit decision, once in development and three times at inspection. Keep failed or extinguished histories in the audit. Actual orders can coincide when prerequisites are missing. Replace all scripted town shards using a separate cache identity. Scripted map scheduling and every learned rollout are unchanged. A scorer never receives the key, index, wave or scheduled slot.

Only a native refusal during submission may censor a label. Reject any shard containing another error. Require immutable generating weight and build digests, identical replay draws and source digests within matched comparisons. Before the first aggregate update, make sampling consume the same amount of randomness in every arm even when the extra group has only one source. The original 768-step initializations have their own unchanged sampler.

### Separate test of delayed economic feedback

Before any model scores, the coverage audit found only 5 of 24 development town menus with different first-step populations. This secondary diagnostic was specified after that count. It cannot change the learners collecting the primary data. A price change may affect later deliveries even when relative population never changes.

Train two additional **replay** predictors for each neural encoder and initialization from the same varied initialization. Continue their own weights through all waves. Use the DAgger collector's exact rows, loss and sampling schedule. They do not generate roll-ins. Compare with Visited and DAgger to isolate what the action labels contribute.

| Replay arm | Coefficient on first population set loss | Additional labels |
|---|---|---|
| Dose | 0.00625 | None |
| Mechanisms | 0.00625 | Seven second-decision set losses at 0.00625 each |

The seven targets are linked people, cumulative food imports, cumulative gross food production, living herd size, cumulative fish harvest, civic coverage and housing adequacy. Give each target its own complete-menu mask. Include all alternatives less than one physical unit from the largest observed quantity or less than .005 for rates. Use the same temperature and exact-request deduplication. Always deploy the same first-population selector for comparisons. These are questions about which action produces a quantity. Predicting more imports carries no economic judgment about whether a village should trade.

Check for generalization on the same fixed panels and monitor each arm, with no change to the primary study. On the two isolated crossed prices measure immediate false trade responses, cumulative second-decision import errors, regret for all eight quantity questions and target coverage. Preserve the option of zero predicted difference. Distinguish a successful auxiliary prediction from a better deployed policy.

## How to distinguish memorization from transfer

For each incoming wave, compare the before and after models on the exact DAgger and scripted menus. Also isolate public states absent from the restricted historical panel and the previous scripted and same-learner pools. Match the encoded opening and sparse links independently of the order. Small changes can create a new fingerprint. These are tests of exact reuse within the same worlds. Use the fixed development histories for the alarms. Report mean regret per settlement, total misses per total starting population, and the contribution of small villages. Keep the original threshold unchanged.

A second transfer check was added after the round-zero development monitor and before any new 83 results. The main question is whether a policy that looks good on scripted visits can avoid costly choices after its own previous mistakes. At end inspection, each varied and final DAgger model generates a separate trajectory for its own architecture and initialization. On the same previously specified crossed menu, query the first two owners of the deterministic map sample at decisions 2 through 5, and the town focal at decisions 2 and 4 under changing suppliers. Require the same joint choices and physical checkpoint digests as the corresponding six-step episodes. Compare both selectors and their controls on the **same frozen menus** from each trajectory source. Separate differences due to the policy's own state distribution from differences due to the selector. These labels never update a fit.

For repeated play, run each neural checkpoint and initialization separately at the initial and final stage, including attention averages within a seed. Use a second set of constant-price town partners to pair with the changed suppliers. At inspection the first supplier price change is submitted on decision 3. Verify identical first two outcomes and identical focal submissions at the change. Keep the scripted supplier in the native focal comparison as well. On maps, all active controllers follow the tested rule. Sum population and welfare exposure by original lineage, including daughters once. Report both joint completion and paired completion with native. Whenever the two histories differ, distinguish output ranking on a common root from the realized value of following a policy.

### Can a single strategy explain the choices?

This descriptive check was added after seeing the initial development results, the first flat model's wave-one pilot and the first graph collector's concentration on one trade policy in towns. It does not alter a fit or the stopping rule. Use only complete unilateral crossed menus, with the same 13 named proposals on every row. Keep native alias outcomes when a proposal collapses into an earlier order. Predictors choose from first occurrences only.

For each frozen selector and domain, report first-decision population missed under four assignments.

1. Use the actual choices.
2. Redistribute the same chosen program names uniformly among the openings. Calculate the exact expectation across permutations, including the identity. Apply the named program as defined on each destination village. No order from another village is submitted.
3. Repeat within map start age or town decision number. This keeps the mix at each stage of development.
4. Compute the in-sample minimum over always using one of the 13 programs for the entire domain. This optimistic hindsight bound is only a comparison. Never use it to choose a policy.

Compare both one vote per decision and total population weights. Track the most frequent choice and its share. Gaining on the shuffled mix is evidence that the matching of proposal to state matters on those openings. It does not establish that the network learned the economic mechanism. Redundant orders and different responses of the same program to local constraints also affect this comparison.

On complete pairs of label horizons, count when all immediate population winners miss a later target and when only some do. Report the shortfall if we choose uniformly among immediate population winners and if we choose continuity. Use the same target-specific tolerance for classifying winners as in training. Measure shortfalls in the original units, including differences inside the tolerance. These diagnostics describe ambiguity and conflicts in the teaching signal. They cannot determine a reward.


### Does a broad curriculum retain specific mechanics?

The following secondary readouts were added during wave-one collection, after the first pilot and before the other wave-one fits. Reuse the archived decision-length inspection problems from the [previous study](THREE_GRAPH_TRANSITION_RESULTS.md). Run after the last fit with the same frozen predictors. No extra training rows, receipt features or adjustments to the alarms. The archive and geography have already been studied. Treat this as a targeted regression check.

| Archived intervention | Quantity differences, first minus second |
|---|---|
| Joint production programs | Add materials to a staffed work order and add staffing to a work order. Check production of food, housing materials on hand, housing stocks and people. |
| Joint policy programs | High versus low civic focus for coverage, stratification and people. The immigration extremes for people. The fission extremes for splits and people. |
| Paired supplier | High versus low standard valuations for food and other non-wood goods, holding the peer fixed within each comparison. Check cumulative imports, trade counts and people under steady quotes, previously changed quotes and an unannounced reversal. |
| Livestock | Competitive versus low cattle bid for animals exchanged, herd and people. Enable traction on the competitive bid for traction, food production and people. |

Use the previously published definition of each comparison. The joint programs also change the neighbors. The supplier and cattle probes hold contemporaneous peers fixed. Compare absolute errors of predicted differences in physical units at 1, 2, 3 and 6 decisions against predicting zero effect. Keep the signed means and score directions separately on effects of at least one unit, or .005 for rates. Keep missing endpoints missing. A predictor must give the same answer before seeing an unannounced reversal. Report whether gains on broad menus carry over to individual interventions.


The review of these secondary checks flagged a bias. A single preferred program can collapse into continuity on one opening and be distinct on another. Tie-breaking then makes the chosen names look state-dependent. Report the same comparison on the subset with all 13 requests distinct alongside the full-menu floors. Distinct requests can still have identical effects. The restricted openings themselves can differ in population or available technologies.

For physical-unit errors use the [archived inverse](../src/anthropocene_rl/three_graph/transition_targets.py) with its limits on stocks, flows and rates. This can collapse infeasible predictions into a tie. Action selection still uses the unbounded standardized forecast. Check graph inputs, opening units and predictions on paired unannounced reversals and retain the predicted differences for independent replay.


### Diagnosing the size of the expert update

The first flat and graph fits triggered development alarms. This motivated a training-only diagnostic added after these pilots. It cannot affect subsequent weights or collection. Freeze the DAgger **parent** at each wave. At zero-based draws 0, 16, …, 176 from the actual 192-update schedule, compute gradients separately for the old forecast loss, incoming forecast loss, immediate population set loss and sum of the seven additional set losses. Use only the fit split. Archive their pairwise inner products and compare the implied first combined norm to the optimizer log. Reproduce the same draw digest.

Report the ratio between weighted expert and supervised gradient norms and their cosine. Also compare the old forecast gradient with the combined gradient, before norm clipping, AdamW or parameter changes. An opposing direction can increase the old loss under a small plain gradient step. The ratios do not describe the size of the AdamW step. The alternative coefficients on this common parent describe local sensitivities, since the replay arms start from other weights after wave one.


### Exploratory completion of the feedback comparison

**Timing.** Added 17 December, after committing [all wave-one evidence](https://github.com/GeeseGaggle-211/Anthropocene-RL/commit/93bcd17) and starting the original wave-two collection. No new wave-two fits, supplementary trajectories or final inspection scores had been produced. Wave one triggered 82 primary-program alarms on 44 of 56 fits. DAgger's mean first-decision miss per 100 on crossed development maps rose from 4.19 to 5.09. Visited reached 3.46. On the DAgger training visits themselves the miss fell from 4.61 to 1.07. The 75% retention check gave 4.93 on the development maps. These results motivated a question about the comparison itself. Only the population teacher was determining where the learners went, so Visited did not test the consequences of the forecast-only learners' own choices.

**Add the other data source.** Keep every original condition, save, schedule, seed, target, step count, gradient coefficient, guard and decision rule. The two diagonal cells below generate data for their respective rows. Each cell scores orders on its first population forecast. The two cells off the diagonal use recorded visits. No blending, new weights in the objective, or local selection.

| Who makes the joint decisions? | Forecast supervision | Forecast plus population set supervision |
|---|---|---|
| DAgger | Visited | DAgger |
| Forecast-only learner | Own | Relabel |

The first collection is identical by construction and counts once. Own starts from Visited-1. Relabel starts from DAgger-1. The extra wave-two joint trajectories use Visited-1. The extra wave-three trajectories use Own-2. Continue both new fits from their respective second checkpoints. For each initialization and encoder combine exactly the shared first collection with that row's subsequent collections. Match query scheduling, peer regimes, old draws, new draws and target masks within rows, binding each input to the actual generator. Compare weight identities across rows within each column at the wave-two fork.

**Validation.** Use the same pause thresholds against each added fit's actual parent. Record the original seven arms' flags and the two additional arms' flags separately in the report. Any flag still triggers the earlier DAgger retention diagnostic for all encoders and seeds. In waves two and three it also triggers Own75, the corresponding 75% old-data sibling of Own on the same visits from the same parent. Both outcomes are diagnostic only. Keep the original transfer fingerprints defined relative to earlier scripts and the same source. For Own compare to the shared first wave, earlier scripts and earlier Own visits. Report repeated play on all four cells, including the changing suppliers. Also generate end-inspection menus on Own trajectories, with the same limits and replay checks as for DAgger. Score all four cells within every trajectory source.

For a lower-is-better metric write $D,V,O,R$ for DAgger, Visited, Own and Relabel. Compare adding the set loss within source ($D-V$, $R-O$), changing to the DAgger generator within loss ($V-O$, $D-R$) and their interaction $(D-V)-(R-O)$. In wave two the generator comparison within a loss starts from identical weights. In wave three it includes accumulated feedback and training divergence. Changing the collector can change states, other owners' orders, menu availability and survival. This comparison measures the whole distribution change. This factorial provides no additional independent seeds and cannot select a treatment.


### Separate coverage check for livestock exchange

Added during the original wave-two collection after auditing training support. The restricted historical menu had no animal trades in 1,038 openings. In 2,376 wave-one menus no order produced a live-animal trade within two decisions. The first scripted wave-two block also had none. Renewing an explicit high cattle bid with traction against a consenting seller in all 60 fit towns produced deliveries in 60 at decision two and traction in five at decision three. This check uses a new exogenous collection and does not change any main learner, branch or inspection fixture. It tests a missing example type and **does not** train a new reward.

Use the same 60, 12 and 36 town split. The [buyer and seller](../src/anthropocene_rl/three_graph/transition_cattle.py) have bilateral cattle policies. Keep all native limits. Alternate initial asks over a balanced ordering of town keys. Submit a high bid requesting draft work for the first two decisions, a medium bid with draft on the third, then high with draft. Against each start keep the seller's ask fixed or switch to the other ask beginning on decision three. The scenario chooses terms exogenously. The predictor never gets the schedule or current simultaneous ask.

| Split | Three bids, food per animal | Two asks |
|---|---|---|
| Fit | 100, 170, 230 | 150, 190 |
| Development | 115, 168, 210 | 155, 180 |
| Inspection | 105, 173, 215 | 160, 185 |

At decisions 1, 3 and 4 freeze peers, vary the buyer and use the common public continuation rule on each side for the second label. Keep the renewed path separate from the label for a single order. Query the identical first opening once per town, then both paths at decisions three and four. Check identical outcomes up to the switch, identical public inputs and forecasts at the switch, and native replay on all queried commitments. Preserve any refusals or flag a broken fixture. Report actual support through two decisions before fitting and keep the distinction between an acquisition and later use of animals already on hand.

Each visit holds continuity and the six core styles in common. Replace the other six programs (the usual donor or price block) with the three bids, each with and without draft. Score all 19 slots together at evaluation. This estimates the effect of changing the available **examples** on the same cattle-exposed openings. Both curricula see actual herds and previous deliveries. New split grids vary both sides together. They cannot isolate generalization to one side alone.

Train both versions from each original varied initialization with the same 192-update forecast objective, sampling and step size as Scripts-1. Keep the same 144 scripted wave-one map visits and the same 300 town visits per version. Weight the first date twice in the town sampling library so that each date gets one third in expectation. Keep the original 3-to-1 map-to-town balance. Match forecasts by architecture, initialization and draw. Exercise the fixed development monitors against the varied parents. If either set of fits triggers an alarm, report a 75% retention sibling for every neural fit in this check. Keep all results and never change the main roll-in. Also fit the simple controls on both exposure sets.

On paired local histories inspect high versus low bids and middle versus low bids without draft, then high with versus without draft. Report differences in animal trades, herd, traction, food, production and people at both horizons. Use the same physical inversion as the other probes. Count active effects separately, with $10^{-6}$ tolerance on work and one unit on the other quantities. Keep traders with zero deliveries. Closing food is affected by many activities and cannot identify the payment on a sale. This exercise cannot demonstrate the profit from a multi-decision acquisition strategy.


For this comparison the 3-to-1 ratio refers to menus sampled. Withdrawing a redundant proposal can change the number of valid cells in the aggregate neural loss. Report that count by date and curriculum. Simple controls give each menu equal mass within stratum. Record the differences between the high, middle and low bid effects under repriced and fixed histories. In the evaluation summary each recorded menu counts once, so dates 1, 3 and 4 enter in proportions 1:2:2. Report the dates separately. Mark exact repeats of the public state, requests and links after the change. A later date alone does not ensure that the buyer can see the new terms.


### All programs competing at one decision

An exploratory development diagnostic added after wave one, during the original second wave of collection. The 13-way crossed monitor tests unfamiliar combinations, while training only offered one of the six extra blocks at a time. Neither panel can say what happens when a village may consider **every** block simultaneously. Freeze the existing monitor and every learning protocol. Evaluate this supplement only after all main checkpoints and simple controls have been fitted. Do not add these labels to any objective or use them to set the alarms.

Reproduce the original 72 scripted development openings. Keep the chosen joint, each owner, continuation and supplier regime fixed. Append donors and prices, then production and subsistence, then institutions and investment. Require exactly the previous actor inputs, requests, branch log digests, outcomes and committed histories for the original 13, including the crossed alternatives. Count distinct orders, identical inputs with different orders, and cases where such collisions hide different consequences. Retain all native refusals.

Use the initial and final predictors and baselines of the end inspection. Score all 49 names once per owner. Compare the first 7, 13, 25, 37 and 49 with the original ordering and a common tie rule. Check the original 13 scores separately for numerical agreement. Attribute any numerical tie reversals. For each domain on complete first-step menus record the following.

* Measure the extra **opportunity** as the best linked population with the wider menu minus the best with 13. Measure the **realized change** in the population of the selected alternative against the same selector with 13. Their difference is the change in miss. Keep settlement and population weighting separate. Count changes, gains, losses, and the error from uniform sampling over distinct orders. A new order can displace an existing one even if the best possible outcome never changes.
* For each block compare distinct new requests with continuity in isolation. Count affected openings and forecast errors on all observed channels and on the immediate population and seven delayed quantity questions above. Also check second-step capital stocks (irrigation, housing, kilns, weirs), fishery and pastoral output, traction, area and stratification. Keep inactive examples and a zero-effect benchmark. Report coverage even where no measured response exists.

The unit of analysis is a single unilateral choice, with no new multi-decision policy or new world. The actions are finite public scripts built from the existing decision contract. The 49 names are neither the combinatorial space of every legal workforce and price choice nor a larger graph. This comparison tests the ability to rank a wider set of opportunities on the same sparse state.


### Where the cattle signal is lost

Specified after committing fit and development results at [068e98b](https://github.com/GeeseGaggle-211/Anthropocene-RL/commit/068e98b). All four neural models gave nearly zero mean high-minus-low animal delivery forecasts even on their fitting towns. Extra Trees improved on zero in the development comparison. The neural training transformation gave a mean absolute high-minus-low difference of 6.81 standardized units on the 300 training menus. The planned follow-up measures representation and exposure. It changes no checkpoint, simulation, action selection, guard or hyperparameter.

* Reconstruct the training draws and active cells. Count observed and nonzero two-decision animal delivery effects against continuity under each exposure. Report their share of the new batch's effect cells and how many exceed a standardized unit. The forecast loss averages smooth L1 separately over state cells and effect cells. Its slope saturates at absolute **error** one. Report the count at zero forecast, with no claim to measure gradient direction at the fitted parameters.
* Compare the four encoders at random initialization, initial varied, both matched exposure fits and both retention siblings. Use the same initialization seeds. Freeze every parameter. Extract the actual input to the last global linear projection and, where available, the input of the local final linear projection for the relevant target. Check that the original projections on these inputs reproduce the full output. Retain the real continuity reference while making the six proposals. Only the bid and draft request fields differ within the six. The state, public projections and sparse links remain actor-only.
* For each public opening form the last-feature differences between each of the five other cattle programs and the ordinary low bid. Probe the **physical** differences at one and two decisions, separately for the six recorded livestock study quantities. Fit a linear map without intercept to each target on the fit towns only. Use the same map across the five proposals. Balance dates as before by repeating the first-date rows. Scale each column by its training root mean square, removing constant zeros. Use the [existing ridge coefficient of 100](../src/anthropocene_rl/three_graph/transition_controls.py) throughout. Save signed differences before clipping. Never feed a probe's output to a collector.
* Include the difference in the two raw encoded terms, the same difference interacted with every public opening field, and a raw opening and terms Extra Trees comparator. Use the existing forest size, depth, minimum leaf and feature count. Fit independent trees per quantity with the two horizons together. Anchor the raw tree at the low bid by subtracting its prediction there. Neither control gets the slot number, market schedule, ask, future label mask, date index, seed, counterparties' orders or any score from a different model. Compare all exposures on the same fit, development and final towns with the existing metrics. Keep the original price reversal pairs. Fit and report development before the final inspection.
* A gain against the original forecasts can arise from the new regression task, examples, scaling and exposure. A gain against a **random** encoder would be more informative about access to the learned representation. Hidden terms and tiny samples still limit interpretation. A fresh linear map is a readout test. It cannot identify a superior training objective or establish general economic agency.

Independent review also requested a consistent sign for price changes. Retain changed-minus-fixed and add higher-minus-lower on each pair. For the paired buyer effect at the unannounced switch, a shared prediction $p$ must satisfy $(|y_1-p|+|y_2-p|)/2 \ge |y_1-y_2|/2$. The mean of this bound is half of the paired zero-difference error over jointly observed cases. Apply it at later dates only for pairs whose actor inputs still agree.


### Auditing two expensive coastal choices

Exploratory reconstruction after [wave two](https://github.com/GeeseGaggle-211/Anthropocene-RL/commit/22b9edb). The second GNN initialization chose the crossed coastal program on development rows 34 and 37. Both belong to owner 14 in the same age-51 Pangaea start, at decisions two and three. They account for 5,411 of its 6,270 missed people on the 48 map queries. Neither endpoint involved a split. These cases were selected by the observed loss. They cannot estimate its frequency.

On each original frozen joint reproduce all 13 scores' **native labels** without rerunning or updating any network. Compare continuity, adding tool requests alone, moving the same stewards to fishing without the tools, and the complete coastal order. Also replace the steward donor with the same number of farmers in both staffing cases, keeping fishing claims, tool requests and every other field fixed. Require balanced labor, matching non-assignment fields, exact replay of the scripted commitment, identical original label hashes and full reporting of refusals. Use the first-step native ledger to compare harvest, coverage, births, deaths, splits and linked population. Report a difference in signed requests and outcomes. Do not attribute an entire effect to one intermediate rate. This audit never enters a loss or changes later data.

