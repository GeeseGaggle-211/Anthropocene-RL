# Learning consequences from different public strategies

Local diagnostic protocol. No release judgement, arm selection, reward change, PPO or updates to the simulator. This is an addition to the forecast experiments in this PR. The user asked whether a transformer and a GNN learn the effects of the Elder's controls over time when the pretraining data contains several economic strategies.

## Before inspecting the panel

* Separate simulator starts from model fitting. Use the local paired fit seeds 73 and 79 only, with 83 for inspection. No selection on any local evidence. Seeds 3000–3059 remain sealed. No new VM. Keep all model and comparator results, including negative ones. Fix the learning schedule before inspecting the new panel. Native collection checks may check execution, label integrity and coverage.
* Generate Continents and Pangaea on each fit seed, add Archipelagos on 83. From each native save after 6, 21 and 51 decisions use three further simultaneous turns under native or one of the three previously frozen linked, anchored controllers. Rotate their two initializations deterministically. This supplies 48 fit and 36 inspection map openings. Preserve calendar differences, including after fission.
* Separately use 36 ordinary, trade-enabled town pairs per seed with a single focal Elder. Fit on mixtures and inspect mixtures, fusion and frontier starts equally. Hold the other town's first request fixed. Cross each inspection opening with a fixed supplier and a supplier who changes prices from the second request onward. Give no advance signal of that change. Include the trade head even in the reference program.
* Query every comparison at the same frozen opening. The narrow curriculum uses explicit continuity plus six strengths of one needs-responsive program. The diverse curriculum uses the same continuity and workforce fractions with six policies covering cultivation, husbandry, fishing and gathering, construction, communal services and exchange. Fit both with the same optimizer budget, using the same continuation rule. Keep coincident physical requests in the sampling design and count them separately. The treatment changes bundles of decisions as well as the range of encountered outcomes. It cannot identify a pure effect of the number of teacher identities.
* Use six rotating initiatives per map owner, including different strategies among simultaneously acting villages. The inspection menu has the six styles and separate transfers to Farmer, Herder, Fisher and Gatherer, low/high food valuations, withdrawal of work and a new mixed strategy. Transferring into fishing also chooses a ground if needed. Quote edits adjust other non-wood prices as a function of food valuation. Identify spillovers on maps explicitly. In town pairs only the focal request changes at the fork. Log and retain any failure without native retry. Validate identical starting states and complete manual requests, including new settlements. Later requests follow a common deterministic function of the then-public state, entity and turn. The rule stays constant while later actions can change.
* Forecast what actually happened after 1, 2, 3 and 6 decisions. Record physical elapsed days at every transition. Model the opening's population and economic stocks, realized production and trade, and welfare, with daughters credited to the founding camp. Use held trajectories to distinguish short and delayed effects. Add a separate long-calendar check crossing at least 600 physical years on surviving map timelines, without treating one six-decision horizon as six centuries or requiring exhaustive search. Report any truncation.
* Fit a position-free semantic attention transformer, a sparse economic graph encoder, a fixed-order MLP and a graph plus flat model on the same actor-visible quantities, explicit proposed requests and public plan forecasts. The attention encoder is a controlled diagnostic on the PR #70 interface. The separate R6 learner in PR #15 uses a different contract. Exclude controller IDs, seed, strategy labels, other simultaneous actions, future masks and realized duration from model input. No imitation or hindsight candidate filtering.
* Compare predictions of changes from opening values, and differences between predictions under alternative actions from the same state. Track persistence, action-blind and simple fitted controls. Cover single-step versus joint multi-horizon supervision and the contribution of explicit within-state contrasts. Pair initialization and data sampling across curricula. Report native-unit and standardized errors, material-direction hits including prediction ties, distinct requests, response frequency, and population regret from ranking the same action menu. Do not use a low overall state error as evidence of economic control.
* Check closed-loop transfer with native play and fixed rules on identical starts. Keep the population readout a diagnostic. It is not an approved utility function. Map rows, controller prefixes, repeated towns and horizon slices share ancestors. Report paired descriptive differences and heterogeneity, without claims of independent-world significance. Draw no training-gate conclusion from one inspection seed.

See the [numerical results](THREE_GRAPH_TRANSITION_RESULTS.md) for the limits of forecasting and repeated control. Diagnostic programs live under `src/anthropocene_rl/three_graph/transition_*.py`. The standalone `tools/TransitionProbe` entry point uses the existing simulation and decision host unchanged.

## Frozen scoring design

The collector revision is `78ca6050e50930dc0406b3b39525e0e1f85b9b0d`. All programs use ordinary orders. The reference holds staffing and repeats feasible work and upkeep but resets several standing policies, including prices. The common inspection set includes one intermediate strength of the needs-responsive script. Keep every slot, including unavailable edits, when fitting. Record both own-request identity and joint-request identity. The rotation linking branch names to each owner's actual request must reproduce every first request digest. A switched supplier's second request cannot change a handshake based on the already-published prices. Test the trade tallies through the second settlement.

Use every map starting just after turn 9 for the calendar extension, with all the same bundles and the same future rule. Continue until crossing 100, 300 and 600 years from the fork (first boundary at or beyond each threshold, max 160 decisions). Check exact parity on the overlapping first six steps. Record overshoot. Keep each valid earlier horizon on refusal or world termination, with no invented future. Train separate direct calendar readouts on the early fit cohorts. The targets are the response to **one initial intervention followed by the common rule**. They do not measure maintaining one policy for centuries.

* Score ending linked population including daughters, food, component stocks, materials, tools, facilities, cultivated area, herds, mastered technologies and camp count. Track coverage, stratification, nutrition, housing satisfaction and welfare weighted by linked residents only when the full endpoint is available. Count production, consumption, harvest, pasture, traction, irrigation, delivered expedition material and dairy through the horizon when each interval's receipts cover its demographic records and exposure. Tally gross food trade and bilateral participation as party receipts, including both sides of a trade internal to a lineage. Report starts with no response as well as changes.
* Predict a change from the opening in inverse-hyperbolic-sine units, using transparent physical scales from the opening and intended horizon. Use a zero origin for cumulative flows. Use uncensored native values for labels, missing-value masks for supervision and separate native-unit reporting. Standardize changes by their RMS in the fit continuity branches only with a floor of 0.1. No held normalization. The primary accuracy readout is mean absolute error in these standardized units, separately for state and difference from continuity. Also report population and food in their own units. Realized changes of at least one person, one unit of food, one party trade receipt or 0.005 in welfare are material for direction scoring. Give predicted ties zero directional credit on material cases.
* Fit each of the four encoders on the two paired initialization seeds. Train 768 updates of 16 complete menus (12 sampled map owners and four town owners with replacement), AdamW at 0.002, decay 0.01, global gradient norm cap 1, final weights only. The calendar sample uses 16 map owners. Sample the same coordinates across paired treatments. The common loss is mean smooth L1 on the standardized state changes plus equal weight on differences from continuity, which share the same output head. A matched pooled prediction averages the learned GNN and transformer forecasts. Compare action-blind persistence and mean changes, and fitted ridge and extra trees on flattened public records. Keep the same input semantics for the four neural encoders. Report parameter counts. No winner screen.
* For GNN and transformer add multi-horizon state loss alone, single-step training with both terms, and removal of public plan forecasts, all on the diverse set and the same update budget. Score a blind-to-action control. Measure rankings with true population lost to the best available alternative. On maps these are rankings of jointly changed worlds. Analyze held interventions apart from full-style bundles. Report plateaus and exact ties. Use the same frozen predictions for the two unannounced peer futures.
* For repeated play, use the nine inspection native-history openings. Compare six manual decisions under predicted one-step population against actual native play, staffing continuity, the adaptive rule and rotating strategies. Keep both curricula. Average the two fitted predictions for each model before deterministic choice, with continuity first on exact ties. Track each full trajectory and any failure. Report welfare and physical time beside population. Use population only as an evaluation probe. Reward design is still open.

### Inputs and model controls

The 56 records cover 12 settlement and environment summaries, 14 professions and 30 goods or facility services. Each has 26 context slots, 16 order slots and ten preview slots. Use asinh coordinates and supply each proposed order and preview's displacement from the same public reference. A single request can always be scored with just that reference. Repeated sites and parties are summarized. Test identical-request and identical-encoding cases independently. The graph additionally gets sparse endpoint pairs from visible relationships and explicit economic aggregation rules. The transformer and MLP get semantic records and degree counts. This compares complete representations and encoders. It does not establish a pure advantage for a message-passing operation at equal information or parameter count.

Both attention encoders use width 32, four heads and two layers. The graph uses the Elder's directed sparse attention block. The transformer has no row-position encoding. Each predicts 45 quantities and has a pooled and a local semantic readout. The flat control gets the same records in canonical order. The combined encoder fuses graph and flat summaries. The equal-weight GNN and transformer mean is a prediction ensemble, with no additional fitting. No production recurrent cell, policy head, critic or action log-probability is trained here.

The fitted controls are a weighted mean, action-blind ridge, ridge with the proposal and 32 extremely randomized trees with up to 32 candidate features, depth 15 and minimum leaf size four. Ridge uses penalty 100. Both deterministic and stochastic controls give towns a quarter of the fit weight in the decision study. Trees use both paired seeds. Regressors with no randomness are evaluated once. Fit outputs sharing the same mask jointly. Exclude untrained horizons and require support in the fit reference for every scored field.

### Additional isolation checks before grading

Take the nine map openings reached by three additional native decisions on 83. At each opening rank owners by distinct public probe requests relative to continuity, then distinct full-menu requests and finally owner number as a deterministic tie-breaker. Use the richest and median ranks. These diagnostics measure where interventions are available. Their frequency cannot estimate overall prevalence. Vary one owner's opening request at a time while other owners file the common reference. Deduplicate identical joint requests by digest. Replay the frozen continuation rule. Use exactly the same local predictions for the unilateral and simultaneous counterfactuals. Report effects due to changing peers alone, aliases and the price delay check. The paired town controls remain the primary isolated interventions.

Compare the true action-effect error to the exact expected error when predictions are reassigned uniformly among alternative orders within an opening, keeping the reference fixed. Also compare with predicting zero effect. These counterchecks separate dependence on the chosen order from fitting plausible magnitudes or merely tracking a village's trajectory.

### Reobserving a changing supplier

The original towns all start before a first handshake. This cannot show whether the models use a record of past deliveries. Add a crossed exposure check while the primary fits run, before inspecting their errors.

1. Cycle four public opening policies (continuity, fields, pastoral and merchant) across town indices, using the saved first joint requests. Replay the existing rule for the next three steps, including the unannounced switch in the paired inspection worlds. Verify each interval against the earlier native trace. Collect new frozen observations after two and four completed decisions. Reuse all 13 fitting and 16 inspection proposals at each new opening. Keep each supplier's new standing policy throughout the subsequent six decisions. Vary only the focal Elder.
2. The four fitted model families and comparators either train on the original panel or on the same maps plus a uniform mix of town openings at all three dates. Preserve the budget of 12 map and four town owners per update and the original scale. Both exposure conditions cross both curricula. All new fitting suppliers keep their original rule. No optimization on an 83 supplier or switch and no use of the hidden scenario tag. The refreshed towns contribute more distinct starts under the same fit budget. This changes both time coverage and state diversity.
3. Evaluate at each new date and on the same original openings. Check visible-input identity before scoring differences between supplier futures. Record whether changed delivered food gets the right sign and magnitude, including predictions of a difference when the true difference is zero. The future can be unpredictable even when the controlled action is informative. Give each model just the current public observation, its recent receipts and the proposal, with no policy name. This tests direct prediction. A recurrent state estimator remains untested.
4. Also test each model's ability to retrieve a request from its consequence on a fixed opening. Choose the closest predicted standardized change in mean absolute distance, giving fractional credit for a tied closest set. Compare with uniform guesses. Identical requests can be indistinguishable, so give separate results for the two trade schedules and their actually distinct outcomes.

### What could a better ranking achieve?

After seeing the fixed scripts underperform native play, add two **post hoc** support diagnostics with no fitting or changes to the training treatments.

* On the same 18 selected inspection owners, compare one all-native turn to every distinct focal request while peers remain native. Measure the exact one-step population limit within these unilateral alternatives. Check submitted roles and joint population accounting. Report whether the best legal choice matches or exceeds native for that owner. Keep this separate from performance against peers submitting the manual reference.
* At each of six successive decisions from the nine native-history starts, actually settle all 16 simultaneous profiles and a separately assembled assignment that takes each owner's apparent best response. Resolve that assignment on the engine, since combining individual maxima may be infeasible. Also settle one native comparison from the same boundary. Continue with the highest population among the **executed manual profiles**, breaking ties by menu order. Re-execute the selected profile and check its receipts. No native answer, realized score, or hindsight selection enters training or actor inputs. This deliberately privileged diagnostic is neither deployable nor an upper bound over arbitrary combinations or six-step plans.

### Livestock positive control

No animal deliveries occurred in the primary fitting trajectories. The town supplier never offers animals, and the map bids do not assure an affordable, willing seller. A zero delivery prediction on these data is uninformative. This motivates a separate mechanical support diagnostic, specified without inspecting any forecast errors. It will not change the prior panels.

Use the same 72 fitting and 36 inspection town starts. Retain visible employment and goods trade. Use the explicit cattle terms from [HerdCases](../tools/CapitalProbe/HerdCases.cs) and [OpportunityCases](../tools/CapitalProbe/OpportunityCases.cs) for one decision. Cross no trade, a bid of 45, a bid of 205, sale, traction, purchase with traction and sale with traction against a willing counterpart. The other town has a target of 25 cattle, buys up to 195, asks 165 and limits sales to 25%. The focal target is 80 and its sale limit is 30%. The buyer's budget, contact and range, available animals, native reservation floor, technology, maintenance and husbandry rules still apply. Resume the original continuation rule.

Score the original diverse models without adaptation. Separately repeat that condition from scratch with the same schedule and original scaling, replacing half of the town sampling probability with these livestock menus. The number of town decisions seen per update is unchanged. Keep both initialization seeds and the simple comparators. Report active deliveries and traction, false responses under unsupported conditions, and transfer to the original maps. Treat a positive result here as evidence about an expressly covered contract. It does not establish autonomous market discovery.

## What a training row means

For an opening $s$, program $a$, and horizon $h$, let $Y_h(s,a)$ be the endpoint stock or cumulative flow under the specified continuation. For a flow let $Y_0=0$. The projection in the public observation is an approximate band and is never a label. A stock uses the quantity observed at the opening. Let $u$ be its physical scale from [the schedule](../src/anthropocene_rl/three_graph/transition_targets.py). It depends on the current linked population, field and nominal horizon. The target before standardization is

$$D_h(s,a)=\operatorname{asinh}(Y_h(s,a)/u)-\operatorname{asinh}(Y_0(s)/u).$$

Divide by the per-field, per-horizon RMS of $D_h(s,\mathrm{hold})$ in fitting villages, floored at 0.1. No realized exposure or duration enters $u$. For the intervention loss, compare the difference of two forecasts to the difference of their two standardized labels. Keep each of the six contrasts with the reference, including physically identical ones. Compute each loss over its own observed entries. This encourages sensitivity to small differences without requiring a teacher's preferred action.

```mermaid
flowchart LR
  A[Owner observation] --> R[Typed records]
  Q[Proposed request and public bands] --> R
  C[Public reference] --> R
  R --> E[One encoder per fit]
  E --> D[Future changes by horizon]
  D --> V[Difference from reference]
  X[Frozen simultaneous fork] --> L[Closing stock and interval ledger]
  L --> T[Masked physical targets]
  T --> Y[Training losses]
  D --> Y
  V --> Y
```

The two-step mapping is important. A physical branch can mean `fields` for one owner and `pastoral` for another. The archive is indexed by the **local request name**. `branch[g,j]` is the physical slot whose outcome is the label for local request $j$ of opening $g$. The reverse lookup recovers every submitted joint digest. A repeated request in a changed neighborhood can have a different outcome without contradicting the actor's knowledge.

The data files contain NumPy arrays with no pickled objects. `state[g,record,channel]` is shared by all requests. `request[g,j,record,channel]` contains order features and public bands. `edges[offset[g]:offset[g+1]]` contains source, destination and directed relation. `hashes` contains the original request digests. `opening`, `scheduled`, `y[g,j,h,field]` and `years[g,j,h]` carry the normalization inputs, labels and realized calendar. A NaN means no label. `key`, `world`, `owner`, `branch`, `switched` and `date` are grouping and verification metadata. Only the record tensors and graph links enter the networks.

A sale counts once for the focal party. At world scope both parties have a receipt. The coverage report halves the total count of ordinary trade participations when counting agreements. An internal descendant trade contributes two participations to a founder. Do not read gross inflow as net external imports. Missing terminal receipt books remove cumulative production labels from the affected horizon onward. They do not remove known demographic totals or endpoint population. A daughter with an unknown welfare field makes the corresponding aggregate unavailable while that omission lasts.

## Check the published evidence without fitting

Use the training, diagnostic and development Python dependencies from a learner checkout. The following checks use the published files, with no simulator checkout, training histories or fitted weights. The one end-to-end native replay in this group is skipped until the probe and local roots are available. Read the [guide](../evidence/three-graph-elder/opportunity/transitions/README.md) for a short independent reconstruction of a population choice from the raw arrays.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m anthropocene_rl.three_graph.transition_manifest
env -u ANTHROPOCENE_TRANSITION_PROBE -u TX \
    python -m pytest -q -o addopts= -ra --tb=short tests/test_transition_*.py
```

The [manifest](../evidence/three-graph-elder/opportunity/transitions/manifest.json) binds the transition modules, model definition, native diagnostic projects and published numeric files. It does not hash all dependencies in the two repositories. Use the matching learner checkout and pinned simulator to regenerate histories. A new build can have a different host identity even with equivalent economics.

## Reproduction

Use Python 3.12 with the project's training, diagnostics and development dependencies, .NET 8 for native collection and CPU inference. The following commands run from the learner repository root. Set `simulator` to a checkout of [the simulator revision](https://github.com/GeeseGaggle-211/Anthropocene/tree/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2). The paths below intentionally keep checkpoints and fitted weights local. Local jobs are diagnostics. No confirmation seeds, policy updates, deployments or services are required.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DOTNET_PROCESSOR_COUNT=1
m=anthropocene_rl.three_graph
lab=artifacts/three_graph/opportunity
export TX="$lab/transitions"
published=evidence/three-graph-elder/opportunity
out="$TX/results"
mkdir -p "$TX/roots" "$TX/logs"
mkdir "$out"
cp -R "$published/transitions/." "$out/"
cp "$published"/{preview.npz,preview.json,forecast-anchored.json.gz,wego.json.gz} "$TX/"
```

Before using the archive run `python -m "$m.transition_manifest" --out "$out"` against the matching learner revision. This checks the supplemental sampler and receipt code alongside the primary sources and published data. To record a **separate** reproduction after all outputs are in place, run `python -m "$m.transition_manifest" --out "$TX/results" --write`. Retain the original manifest for comparison.

### Fit from archived panels

The setup above makes a separate copy of the panels and four earlier inputs for the transfer and replay checks. No previous policy weights or simulator are required to refit the archived panels. Use one fresh working folder per code and data revision. Add `--parts 2 --part 0` and `--parts 2 --part 1` in separate processes to partition a command that supports sharding. Finish all its parts before the next stage.

```bash
for timing in decisions calendar
do
    flags=()
    if [ "$timing" = calendar ]
    then
        flags+=(--calendar)
    fi
    for task in fit controls predict score
    do
        python -m "$m.transition_$task" "$TX" --out "$out" "${flags[@]}"
    done
done
python -m "$m.transition_alignment" "$TX" --out "$out" --single
python -m "$m.transition_alignment" "$TX" --out "$out" --calendar
python -m "$m.transition_reversals" "$TX" --out "$out" --single
python -m "$m.transition_reversals" "$TX" --out "$out" --calendar
for stage in train predict score
do
    python -m "$m.transition_refresh" "$TX" --out "$out" --mode "$stage"
done
for stage in train score
do
    python -m "$m.transition_cattle" "$TX" --out "$out" --mode "$stage"
done
python -m "$m.transition_readout" "$TX" --out "$out"
python -m "$m.transition_quotes" "$TX" --score --out "$out"
for stage in predict score
do
    python -m "$m.transition_transfer" "$TX" --out "$out" --mode "$stage"
done
```

The last two commands read `preview.npz` in the parent directory of the copied results. The archived deployment summary belongs to its recorded model hashes. To recreate it for new weights, complete the native replay below before exporting final tables.

### Regenerate the native panels

The historical controllers use the [pooled encoders and reviewed forecast adapters](THREE_GRAPH_PREVIEW.md#evidence-and-replay) from this branch in `$lab/common/pooled` and `$lab/reviewed`. Prepare those first. The saved model hashes are checked. The historical inspection logs and `preview.json` live one directory above `out`. Keep the same host binary for root creation, prefixes, matched collection and replay. The checkpoint format includes its build ID. Recompilation may change that ID and the checkpoint digests. The replay test compares economic orders, elapsed time and rosters across the two historical builds.

```bash
dotnet build tools/TransitionProbe -c Release -o "$TX/build" \
    -p:SimulatorRoot="$simulator" -p:NuGetAudit=false
export ANTHROPOCENE_TRANSITION_PROBE="$TX/build/TransitionProbe.dll"
probe="$ANTHROPOCENE_TRANSITION_PROBE"
for seed in 73 79 83
do
    shapes=(Continents Pangaea)
    if [ "$seed" = 83 ]
    then
        shapes+=(Archipelagos)
    fi
    dotnet "$probe" --starts "$seed" Towns > "$TX/roots/$seed-Towns.jsonl"
    for shape in "${shapes[@]}"
    do
        dotnet "$probe" --starts "$seed" "$shape" > "$TX/roots/$seed-$shape.jsonl"
        python -m "$m.transition_visits" "$TX" --probe "$probe" \
            --seed "$seed" --shape "$shape" --out "$(dirname "$out")"
    done
done
python -m "$m.transition_data" "$TX" --probe "$probe" --out "$out" --prefixes
for task in collect calendar isolate revisit
do
    python -m "$m.transition_$task" "$TX" --probe "$probe"
done
```

The commands below create the decision and calendar panels, coverage totals, both supplements and the paired unilateral comparison.

```bash
for split in fit inspection
do
    flags=()
    if [ "$split" = inspection ]
    then
        flags+=(--inspection)
    fi
    python -m "$m.transition_data" "$TX" --probe "$probe" --out "$out" "${flags[@]}"
    python -m "$m.transition_data" "$TX" --probe "$probe" --out "$out" --calendar "${flags[@]}"
    python -m "$m.transition_coverage" "$TX" --out "$out" "${flags[@]}"
    python -m "$m.transition_revisit" "$TX" --probe "$probe" --out "$out" --materialize "${flags[@]}"
    python -m "$m.transition_cattle" "$TX" --probe "$probe" --out "$out" --mode collect "${flags[@]}"
done
python -m "$m.transition_isolate" "$TX" --probe "$probe" --out "$out" --materialize
for grid in main floor
do
    flags=()
    if [ "$grid" = floor ]
    then
        flags+=(--floor)
    fi
    python -m "$m.transition_bids" "$TX" --probe "$probe" --out "$out" "${flags[@]}"
    python -m "$m.transition_bids" "$TX" --probe "$probe" --out "$out" --materialize "${flags[@]}"
done
python -m "$m.transition_quotes" "$TX" --probe "$probe" --out "$out"
python -m "$m.transition_transfer" "$TX" --out "$out" --mode extract
```

Complete fitting and scoring above, then collect repeated play and the separate hindsight check.

```bash
python -m "$m.transition_live" "$TX" --probe "$probe" --out "$out"
python -m "$m.transition_live_report" "$TX" --out "$out"
python -m "$m.transition_support" "$TX" --probe "$probe"
python -m "$m.transition_support" "$TX" --probe "$probe" --archive --out "$out"
python -m "$m.transition_roll" "$TX" --probe "$probe"
python -m "$m.transition_drift" "$TX" --out "$out"
dotnet build tools/ContinuationTrace -c Release -o "$TX/trace" \
    -p:ProbePath="$(realpath "$probe")" -p:NuGetAudit=false
cmp "$probe" "$TX/trace/TransitionProbe.dll"
python -m "$m.transition_failures" "$TX" --trace "$TX/trace/ContinuationTrace.dll" \
    2> "$TX/logs/refused.jsonl"
python -m "$m.transition_failures" "$TX" --out "$out" --log "$TX/logs/refused.jsonl"
python -m "$m.transition_tables" --out "$out"
python -m pytest tests/test_transition_prediction.py
```

The [table checks](../src/anthropocene_rl/three_graph/transition_tables.py) also bound errors when the supplier changes without warning. If two equally likely futures $y_1,y_2$ have identical public input, a shared estimate must have mean absolute error of at least $|y_1-y_2|/2$. Apply the same calculation to the contrast with continuity. For two vectors of action outcomes the minimum average regret under one common choice is $(\max y_1+\max y_2-\max (y_1+y_2))/2$. This bound uses the actual pair for evaluation only. The two cases receive equal weight by construction. It is not an estimated prevalence of supplier changes in play.

### Additional controls and longer decisions

For the production and supplier controls, generate the primary native records first, including both splits of the fixed quotes. These commands also require the original `matched` folders. Preserve the path to the host binary.

```bash
python -m "$m.transition_cross" "$TX" --probe "$probe"
python -m "$m.transition_cross_report" "$TX" --mode materialize --out "$out"
for split in fit inspection
do
    flags=()
    if [ "$split" = inspection ]
    then
        flags+=(--inspection)
    fi
    python -m "$m.transition_supplier" "$TX" --probe "$probe" "${flags[@]}"
    python -m "$m.transition_supplier_data" "$TX" --out "$out" "${flags[@]}"
    python -m "$m.transition_crafts" "$TX" --probe "$probe" "${flags[@]}"
    python -m "$m.transition_craft_data" "$TX" --out "$out" "${flags[@]}"
done
```

For a refit from archived panels, skip the preceding block. Run the following after the primary fits, predictions and scoring. Both supplemental fits use the original varied map records. They have separate training directories. Prediction checks require the main forecasts on the same inputs.

```bash
for mode in predict score
do
    python -m "$m.transition_cross_report" "$TX" --mode "$mode" --out "$out"
done
for study in supplier craft
do
    for mode in train predict
    do
        python -m "$m.transition_${study}_fit" "$TX" --mode "$mode" --out "$out"
    done
    python -m "$m.transition_${study}_report" "$TX" --out "$out"
done
```

The following also needs the original native runs, live comparison and both forecast families. The calendar paths settle the chosen intervention under the common continuation. The shorter paths also replan each turn. The production commands replay the primary trajectories and run the seven additional production policies and the menu comparisons.

```bash
for timing in decisions calendar
do
    flags=()
    if [ "$timing" = calendar ]
    then
        flags+=(--calendar)
    fi
    python -m "$m.transition_horizon" "$TX" --probe "$probe" --out "$out" "${flags[@]}"
    python -m "$m.transition_distance" "$TX" --out "$out" "${flags[@]}"
done
python -m "$m.transition_production" "$TX" --probe "$probe" --out "$out"
python -m "$m.transition_craft_ledger" "$TX" --out "$out"
python -m "$m.transition_production" "$TX" --out "$out" --archive
```

Run `python -m pytest -q tests/test_transition_prediction.py tests/test_transition_evidence.py` from the learner root to exercise the harness and recalculate results from the published evidence. The latter reads the checked-in evidence directory irrespective of the shell's `out` variable. Set `ANTHROPOCENE_TRANSITION_PROBE` as above for the native tests.

The production collector calls `transition_craft_play` with an observer after settlement. If the primary and expanded trajectories were already collected separately with `transition_craft_play`, the observer reruns them and checks the entire ledger before adding the flows. The `--require-prior` flag enforces this second path on a given group. Checks cover forecasts at the opening, the exact first maximum at every scored decision, work and material receipts, population balance, and linked residents with a visible reading for each service. Track rejections and coverage separately. Native play need not provide intended orders. Production records can miss the last receipts of a settlement that has disappeared. A worker-year requested is different from a worker-year recorded on an extraction receipt.

The two supplemental studies use the sampler and public record code in [learner revision 72070dd](https://github.com/GeeseGaggle-211/Anthropocene-RL/tree/72070dddf3f733412da09894f8b7d432d2b6b699/src/anthropocene_rl/three_graph). The primary model and loss code digest in each fit does not cover these extra modules. For neural comparisons the sampled maps and towns match across conditions at every update. Regression and trees fit all available rows. The [weighting](../src/anthropocene_rl/three_graph/transition_controls.py#L23-L48) preserves the 75% map and 25% town balance before target masking. The number of unique examples, unweighted feature scaling and the effective regularization or leaf counts can change. Treat those comparisons as controls on the available dataset.

### Transfer outside the new menus

Use the earlier [public preview experiment](THREE_GRAPH_PREVIEW.md) as a separate, retrospective stress test. The 384 prior inspection decisions have different candidate programs, dates, peer policies and continuation semantics. Reproduce the authorized observations and exact 10,424 old requests and forecasts. Feed each frozen first-step predictor its current candidate with the old staffing-continuity proposal as its comparison. Restore the historical order after computing request displacements. Score only the common first-step population endpoint. Keep the original 10–12 programs and the full extended menus separate. Compare both curricula, their simpler controls and the archived linked first-population absolute, cost and policy ranks using expected population under a uniform choice among exactly tied maxima. Include the native first population and actual best candidate for context. No calibration on these labels. The choice set changes on a previously used inspection seed. This comparison shares validation worlds with the others.

### Does the preferred assignment depend on the opening?

A model can react to an order by learning one constant ordering of occupations. Before grading the forecast panel, add a check of this explanation. Use the held workforce, price, public construction, suspension and mixed comparisons in [the score module](../src/anthropocene_rl/three_graph/transition_score.py). Require different focal requests. In the three workforce comparisons require a positive equal number of residents from the same donor occupation in both alternatives, with the intended recipient in each case. Moving to fishing can still change the ground. This diagnostic conditions on the public request, never realized output. On maps it still includes peer responses. Report the isolated forks separately.

For each pair and horizon, count positive and negative material differences independently. Score population, end food, production, harvest, welfare, herd size and incoming food. Compare the model's standardized right-minus-left forecast with an order-only ranker that always favors the same side. Use the fraction of positive versus negative opening pairs that the model orders correctly (AUC, half credit on ties). A constant difference scores 0.5 where both signs exist. Also give balanced directional accuracy with no credit for prediction ties, realized loss relative to the better of the two actions for each observation, and loss from the better fixed side **in hindsight**. Include all complete pairs in loss, with ties split equally. A larger quantity need not mean better overall gameplay. Keep tests of the sign of population or welfare distinct from those of a gross flow.

Track switches between material signs at the first and each later horizon on the same opening, counting success only when both forecasts have the correct sign. Keep the number of times the observed ordering persists too. Exclude untrained horizons. Provide the per-comparison results even for sparse or one-sided outcomes, flag undefined rates and give no vote to empty groups in means. This is evidence of conditional discrimination. It cannot isolate the influence of soil, peer action or alternative ground on its own.

### Checking the next forecast after acting on the last one

The six-decision play controls reveal a gap with native. A ranking on a fresh menu cannot tell us whether the next-state signal survives on a sequence of the model's own decisions. Add a supplementary replay with no refits or new model choices.

* Use all nine native-history openings. Reconstruct every successful joint order submitted in the original repeated-play study from the recorded local indices or deterministic manual rule. Reconcile each recorded interval, including founder stocks, against a fresh native replay. Retain any stopped trajectories. Also run six additional scripts, each persisting with one of the diverse public strategies for all six decisions, recomputing availability and strength on the actual opening. Keep daughter controllers.
* At each reached boundary, make the ordinary order and public projection anew. Freeze that boundary. Evaluate the submitted profile, the manual reference for **all** owners and actual native planning from that same state. Continue with the submitted profile only. For that single-step forecast, reset attribution to the current owners and credit new daughters once. Keep the longer lineage accounting for replay separately. The two comparisons are full simultaneous replacements. They include peer differences and native/manual control effects.
* Score the frozen predictors across the repeated scripts, and re-evaluate every learned selector on its own visited states. Reconstruct the selected and reference scores from its exact fitted members before decoding population. Check the live scores against the two-proposal evaluation. Give separate counts for actually changed requests and unchanged requests exposed to other peers' choices. Report one-step state and effect errors, predicted and realized population gains over joint continuity, losses to native on those same openings, and how these change between the first decision and the next five. The question is whether the forecasts still describe the world after acting on them. These new observations must never enter the fit.
* If a later native comparison fails, preserve the original refusal, continue the recorded manual path, and mask only that missing native outcome. Report matched native counts. The [offline trace](../tools/ContinuationTrace/Program.cs) uses the identical compiled host and a private copy of the pre-step state. Run this diagnostic only after collection. Verify each recorded refusal and each chosen order through the last refusal. Use the trusted log solely to identify the error and to check whether a standing assignment had become invalid. No actor sees these fields. The archived summary omits private tile and entity identities.

## Diagnosing the cattle result

This follow-up is explanatory and post hoc. The original transfer test found severe underprediction on the buy order despite a distinction between low and high bids. Freeze all existing predictors, training budgets and comparisons. Use no evidence from this check to change a deployed model, choose a treatment or optimize any parameter.

1. Recompute the original and enriched forecasts of animal transfers through settlement two, on the very same 72 fitting towns as well as the 36 inspection towns. Count positive labels in the actual sampled menus and the fraction of observed loss cells they occupy. Check the sign and the amount of the change between bids of 45 and 205. Report false alarms and misses at the same threshold of half an animal. A correct sign can coexist with negligible magnitude.
2. On each paired initialization, compare the four networks at initialization, after the varied fit and after exposure to voluntary livestock trades. Extract the vector supplied to the global final affine map, and where available the corresponding local vector immediately before the last affine map. Verify that the original coefficients recover the frozen score for this target. Read these features with a diagnostic linear regression for this one field. Apply the same check to the original scalar output, the public inputs and the public state alone. Use the existing ridge penalty 100, center on fit examples, omit constant dimensions and floor standard deviations at 0.1. The target is the original standardized transformed transfer count. The diagnostic sees only the 72 fitting fixtures times seven public alternatives with equal weight. Use no held value for normalization or fit. There is no backpropagation into an encoder and the regression supplies no actions. A successful readout can show accessibility of a feature. A failed readout cannot prove absence of information.
3. On every inspection town fork, change only the maximum bid on the purchase order. Include 45 and 205 and the integers immediately below, at and above each of 140, 165 and 190. Cross each bid with those three simultaneous minimum asks. The seller keeps its earlier public state and all other terms. Calculate a single buyer forecast per bid. Never show the current hidden ask, its index or the settlement to the buyer. Repeat the original continuation through the second settlement. At ask 165 check the original endpoints against the saved fixture. Record a refusal as a missing comparison. Measure event detection, mean absolute count errors and the change immediately across each ask. Keep endpoint bids, unseen bids and changed sellers separate. For three equally weighted hidden outcomes the median gives the lowest achievable absolute error for any common prediction. The hidden distribution is an experimental construction.
4. The input and initial-network diagnostic controls are essential. A linear regression given the two endpoint bids may extrapolate a smooth price response without learning the native acceptance rule. Do not treat an endpoint hit as understanding the threshold. These tests use the original two optimizer seeds, deterministic regressions and inspection-only public interventions.

The first grid missed the configured food-yield floor. After verifying the simulator rule, repeat the low ask at 141 and 164 to check the earlier traces, then also test bids of 149, 150 and 151. Keep the original scores and errors on the nine interior bids separate. Check both sides of the actual 149 to 150 crossing against the same frozen models. These are post hoc checks.

## Same orders before and after a delivery

The public support audit of later town decisions found **zero** identical requests at the fourth boundary. The adaptive policy revises quantities and price schedules as stocks change. Retain the original comparison and add an inspection-only test of the same requests.

After two, three and four completed decisions, reconstruct the focal village's public suspension order. Keep explicit staffing and extraction but clear the work list. Reuse the neutral, low and high schedules the village could have submitted at the original opening without recalculating terms from new stocks. Use the neutral suspension as the common reference in this diagnostic, including for input displacements. The same nominal terms can have a different effective marginal price at a different stock. Do this independently on each side of the original, unannounced supplier switch. Check full request digests, including staffing. Count changed requests separately, since births and deaths can make a different payroll necessary.

Measure incoming food through one and two settlements and changes across supplier histories. At the common three dates use all the existing price-aware fits and simple predictors with and without training on later histories. Include a zero-change forecast. Pay particular attention to the first boundary where new deliveries could be observed, after three settlements. Compare **the same focal request and reference** across the two histories as well as the full set. This is a response to the observable state, which includes inventories and history. It cannot establish that the model used a specific receipt field, nor does it test recurrent memory. The new cases have no role in fitting.

## Breaking the link between a strategy and its prices

This is a supplementary diagnostic prompted by repeated selection of price edits despite identical next populations. The six scripts each pair their control choices with a specific schedule of valuations. A shortcut based on this regularity could look like understanding how a change in labor affects output. Check frozen models without another fit or changes to candidate generation in the primary experiment.

* Use all 36 inspection map histories and all 36 ordinary inspection town pairs. Cross seven sets of non-price orders (continuity plus the six styles) with all seven of their ordinary goods price schedules. Replace only the full list of trade valuations. Keep livestock terms, pasture access, staffing, work, expeditions, party decisions and institutions fixed within each row of the cross. Check that proposals, bands and forecasts on the original diagonal agree with the historical panel. Keep physically identical submissions and count them.
* Within one simultaneous profile, keep the established program rotation by owner. Use a cyclic shift from each owner's own program index to assign that owner's price index. Zero shift exactly reproduces the original profile. One complete sweep gives every village all 49 combinations. Other villages' prices may also change on maps. Town peers keep the earlier supplier rule. Reobserve and use the same continuation for settlement two. Retain refusals as missing and verify both diagonal turns against the original outcomes.
* Measure the actual change in first population, production and incoming food across prices within each fixed program. Check the corresponding predicted changes and compare with the size of the actual differences between programs. Repeat for the second settlement, when new trade terms can matter. Assess effects on active deliveries separately. Retain both curricula and all full models and controls. Check how often a different program wins the population comparison when all programs take the continuity quote instead of their original prices, and the realized regret under each of the two seven-option menus. Resolve equal forecast maxima by the first slot. Varying the price can legitimately affect later rankings. The main question is whether an inert first-step control changes the estimated effect of a different decision.

The continuity-price column is a **local** comparison on maps. The shift that sets one owner's schedule to continuity can give other owners different schedules. A column of local rankings does not define a repeated all-neutral joint trajectory.

## Reading a previous receipt

One public observation reduces the ambiguity of an unannounced supplier change. The diagnostic token sums quantities called want and give and counts requesters. That pooling loses the explicit pairing of role, item unit and amount from [the trade receipt](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L664-L672). As a separate unfitted comparator, sum food coming into each actor from the preceding trade receipts, respecting requester and responder direction. Forecast that same amount per decision for the next one or two decisions. This uses more detail from the permitted observation than the pooled trade token. Audit it against the past ledger only after extracting the feature. Report absolute forecasting errors as well as differences between the two supplier histories. All material effects in the initial fixed-order check were adverse, so report the error of a zero response too. Direction alone can be misleading.

## Acting on longer forecasts

This extension follows the one-step and hindsight tests. It tests the original frozen readouts without optimization, model selection or reward fitting. Report **all** available horizons and the corresponding failures. Use the same learned selectors, model members, scores and first-maximum tie rule as in repeated play.

1. On the same nine native-history starts, hold the forecast distance at two, three or six decisions and re-evaluate all 16 choices for each owner at every boundary over six decisions. Include both curricula and every selector from the one-step comparison. Check the opening against the archived forecast, recompute proposals for new owners and compare with the identical native, continuity and one-step histories. This is repeated planning at a fixed distance. The target extends past the end of the recording on the last few decisions.
2. Separately execute the **same first joint choice** through the horizon with the training continuation rule replacing all later learned decisions. Check exact parity on the first settlement, and report both realized population and error of the opening population forecast by founder. Compare with executing the continuity profile first under the same later rule. Assess how much a score calibrated for one continuation says about revisiting the decision with the model.
3. In the early calendar cohort, take the three starts under native prefixes. Test the actual assembled first joint choices from 100, 300 and 600-year readouts followed by the specified common continuation. Use the same elapsed-time crossing rule as in training. Pair with the executed continuity-first branch, then compare the result to the population estimated from each owner's original simultaneous profile. These are direct policy interventions at the opening, with shared world dynamics after it. The calendar models have a separate fit. Never substitute a single decision for a century.

Use complete paired outcomes for each comparison and retain stopped trajectories with elapsed days and errors. The nine map starts and three calendar starts provide descriptive evidence only. None of these probes chooses a deployment horizon or establishes an objective.

## Suppliers who stop and resume

The earlier supplier check has two confounds. All material changes in the matched comparisons are adverse, and all training suppliers keep the same price rule. A repeated-last-receipt comparator has more detail about the incoming good than the pooled observation. Add a separate, symmetric pretraining diagnostic to distinguish exposure to changes from access to receipts. Fix the four comparisons before generating these examples. Keep the original results, optimizers, model sizes, scales, updates, paired seeds, masks, reference and split rules unchanged. Do not choose a treatment, tune a parameter or use this inspection in training.

**Exposure.** Use the same 72 fitting town pairs. The designated buyer takes its previous initial policy, then the public continuation, through three decisions. The supplier uses opening price A on the first submission, then B on the second and third. Price means willingness to pay for food in wood units as in the earlier test. Cross .42 and 6.0. For training compare stable histories (low → low and high → high) with a uniform mix of all four histories. Both have equal frequencies of each current price in the source population. The mix has more distinct histories. Use a fresh seven-program varied buyer menu on the opening after settlement three. The supplier continues B, repricing at the then-current stock. Every sampled menu uses the same intervention and continuation horizon rules. Keep the original map fitting panel and allocate 12 map and four town openings per update. Retain the 45 state and flow targets and the difference loss at all four decision horizons.

**Observation.** Cross each exposure condition with the original pooled records and the same records augmented with last-settlement imports, exports and participation counts by commodity from the actor's own receipt fields. Use three unused channels on the corresponding commodity record. Check for collisions, preserve the original pooled values, keep graph edges and parameter counts unchanged, and exclude all future and peer information. Apply the same observation rule on the maps. Receipt totals can be checked against the earlier ledger after their extraction. No actor sees the supplier rule, price label, random seed, hidden pair identity or intended reversal.

**Inspection.** Use each of the 36 inspection town pairs at both the original supplier prices and .66 and 1.93, unseen as supplier rules. The latter are already ordinary buyer valuations. At each price grid evaluate all four histories, the full 16-way buyer menu and three fixed schedules submitted separately with their neutral reference as before. Fork the two changed-price histories once more with the supplier reverting to A starting at the new joint order. Do not change any current buyer input. Require identical forecasts before the surprise. Measure through 1, 2, 3 and 6 new settlements. Reconcile the two historical low-opening paths with the earlier traces and check the fixed orders on both earlier supplier histories. A changed prior or new future quote need not induce a delivery. Retain null outcomes.

**Readouts.** Report both directions of the difference in incoming food, comparing a change to keeping the same initial schedule. Separate matched focal orders and references from adaptive menus. Use the original material threshold of one food unit. Give magnitudes, MAE, sign hits by direction and counts of actual decreases and increases. Include last-receipt persistence and zero response. Compare the low and high focal bids within each history as a separate exercise of control. Measure surprise errors on hidden reversals, incoming food state forecasts, whole-state and intervention errors, population ranking, and transfer back to the original map panel. Include GNN, transformer, their fixed mean, flat, graph plus flat, ridge, trees, blind and mean controls. These are repeated, dependent examples on one inspection seed. They measure a supervised response to recorded experience. Readiness to play requires separate evaluation.

## Which inputs are missing from early production?

The original six styles can move workers into craft roles and add production requests. The shared [continuity rule](../src/anthropocene_rl/three_graph/service_collect.py#L107-L128) excludes ordinary gatherers when reconstructing extraction. The simulator [permits them](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderDecision.cs#L141-L165) to work known sources with an explicit reservation. This is especially relevant before specialist roles open. An early shortfall in clothing and housing may reflect an absent combination of choices. Test this explanation in a separate diagnostic. Preserve earlier scores, models and menus intact. Fix the following hypotheses and parameters before resolving the new programs. No tuning or deployment decision.

Use a two-level factorial with three explicit choices on every original map history. The common starting policy is continuity. The dose is the arithmetic mean of the six workforce fractions (16%). The intervention fixes the amount for comparison. Its economic efficiency remains an open question.

* **Staff crafts.** Target a total of 16% of residents divided evenly, in integer places, across roles with public eligibility for the specified crafts. Include general craftspeople when offered. Fill only deficits from available gatherers. Preserve existing assignments in excess of the targets. Use a deterministic role order and skip unavailable choices.
* **Gather materials.** In addition to existing specialist requests, reserve ordinary gatherers for extraction at legal, observed sources. Target 16% of residents, capped by the residual gatherers that would remain even under the staffing intervention. Split the scheduled labor evenly among offered materials, then evenly among their known sources. Leave a small numerical margin against the worker-year cap. The same offer is therefore possible with either staffing choice.
* **Order work.** Preserve existing work and request at least the public funding amount when possible, adding missing ordinary crafts in a fixed order. Use hand tools, cloth, housing material and assembly, pots, animal fabric and light housing, then improved and activity-specific tools. Respect recipe availability. Neither prices nor governance, party orders, livestock, fishing or routes are changed by these three edits.

All owners submit the same factor combination on a branch, with their own feasible public orders. Measure the eight corners, including continuity, on 36 inspection histories. This tests joint responses, with no guarantee that a given edit is available to each village. Track aliases. For fitting on the 48 other map histories collect only continuity, the single edits and the three two-way combinations. Preserve the six-step public continuation rule and verify the reference against the primary archive.

Add one paired **exposure diagnostic** using the same models, seed assignments, 768 updates, scale, losses, 12 map and four town openings per update. The map draws mix original varied menus and new factor menus with equal probability. Both menus have seven slots and use the same reference. Keep the original varied town menus. Compare all existing narrow and varied predictors and this additional fit. No supplier-history treatment is mixed into these fits. The three-way combination is reserved for inspection, though physically identical submissions can occur when a factor is unavailable. Restrict any claim of three-way transfer to cases where each factor actually changes the order.

Measure one- and multi-decision forecast accuracy and rankings on the original, factorial and union menus. Check whether the population and housing responses to obtaining materials differ with work offered. Record effects of adding the final factor, conditional on both other factors. Give the sizes of realized welfare, population, food and housing changes as well as forecast error. For repeated play from the nine original native-history starts use all seven new constant factor combinations, recalculating the orders each decision. Run all previously compared learned selectors and controls on the 23-way union and the new fits on both the union and original menus. Keep the 16 original slots first, including the original continuity reference. Use the same one-step population ranking and six-decision ledger checks. Retain refusal and truncation counts. The static forecast experiment changes the first action, whereas the repeated scripts continue to request the interventions. Neither is a test of an unconstrained policy.

After seeing the native differences at the first and last decisions, apply the [same rank reversal check](../src/anthropocene_rl/three_graph/transition_reversals.py#L58-L98) to all seven two-order contrasts in the production study. This is exploratory. For each contrast compare the sign of the population score difference before clipping with the native population difference at each horizon. Require at least one person of change at both horizons to classify a reversal or a stable preference. Ties in scores receive no credit. Count how often the model chose correctly at **both** horizons on the same opening. Look for `populationPairs` under each cohort and horizon in the production report.

## How much can a strategy label explain?

This additional diagnostic follows inspection of the main decision scores. Freeze all predictors and do no new optimization. Use the six named strategies, preserving their intensity assignments and restricting to maps. The diagnostic asks whether each model forecasts a different effect for a different village after controlling for the program that generated the order. Use the same contrast with continuity and the same fit-only field scales as in the primary experiments. Give each available owner, program and target entry equal weight. Keep outcomes with no response and keep actions that produce duplicate orders.

* For each program compare the forecast at an opening with the forecasts of **all other** owners in the same saved world with the same scheduled strength. The donor and recipient have the same map, date, controller prefix, program and target transfer fraction. Average absolute error over donors for each recipient first. Only groups of at least two owners have a valid comparison. Do not exclude owners by realized action or effect. An estimate that only depends on those group attributes gets exactly the same error after reassignment. A positive difference in error after reassignment means there is useful additional information about the opening. This includes realized order details, worker counts, technology and basic feasibility. The same fraction need not imply the same number of workers or a successful investment. Other villages may submit different programs. This check cannot establish causal control or identify which features the model used.
* Include two explicit table baselines with extra information about how proposals were generated. Predict the constant mean or median fitting contrast for the same starting age, program and strength using varied map data only. With no observed fit value for a cell, fall back to age and program, then zero. Check these and the zero-effect forecast on exactly the same matched rows as the encoders. Their forecasts cannot vary within a reassignment group. These are statistical summaries with the program label available to them. No label is added to a learned model.
* Keep paired and reassigned standardized errors, observed magnitudes and counts by target and for all targets together at each decision and year horizon. Report all full-model comparisons. This is a post hoc diagnostic of conditional prediction, with correlated rows, no adaptation to its results and no release inference.

After collecting the short panels, run `python -m "$m.transition_matching" "$TX" --out "$out" --strengths` to recover each dose from the public proposal generator. This checks the original request hashes and uses no successor information. Skip this step when using the published `program-strengths.npz`. After fitting and scoring, run `python -m "$m.transition_matching" "$TX" --out "$out"` for decisions and add `--calendar` for years.

## Can the frozen forecasts explain work and household services?

This is an exploratory readout check after seeing the missing production and clothing in the original deployments. The 45 forecast targets omit key steps between a request and usable shelter or clothing. Keep every existing forecast, menu and selection fixed. Do not update any neural weights, optimize a reward, change the simulator or choose an arm. The question here is whether a simple statistical readout of what the networks already predict is sufficient to recover those steps.

1. Replay the existing production factorial on the same 48 fitting and 36 inspection histories. Require every successfully executed order, roster, state, receipt ledger digest and elapsed time to match the first collection. Use the seven fitting and eight inspection orders per owner. Keep the public forecast bands for each program. The extra observations are **supervision only**. Exclude a missing field from its own labels.
2. Credit daughters to each founder through decisions 1, 2, 3 and 6. From each camp's own public flow records sum cumulative stone, clay and wood extraction, extraction and production worker-years and gross hand tools, cloth, housing material and housing output separately. Do not equate consumed output with closing inventory. Censor subsequent cumulative flows for a founder if a camp has disappeared or the public demographic records no longer cover the native ledger. Measure linked-resident weighted clothing and housing coverage and annual exposure mortality at each endpoint only with complete readings. Earlier valid measurements remain usable.
3. Predict levels in inverse hyperbolic sine coordinates. For amounts and worker-years use units of one per 100 initial residents per scheduled year, multiplied by the requested number of decisions. Coverage uses unit scale and exposure mortality uses 0.01 per year. Never use realized time for a feature. Invert to physical amounts for reporting and bound coverage in [0,1]. Compare levels and differences from continuity. The primary check uses the unseen three-way combination on openings passing the production study's `full` test. Keep the whole menu, age cohorts and all horizons in the archive. Compare adding materials when both other orders are present. Use thresholds of one unit, .005 coverage and .0001 annual exposure for sign. Check public band midpoints and containment separately on the first step for corresponding goods.
4. Each forecast readout gets only its model's standardized 45 estimates at four horizons for this request, and their differences from the same opening's continuity estimates. A fit-only ridge with the same penalty and feature scaling as the other controls reads these values. Neither actual future state nor action labels enter these features. Keep the paired narrow, varied and production-exposed predictors, including the attention mean, ridge and trees. Include randomly initialized neural outputs from the same seeds and independent public input, band, state-only and constant controls. The direct input controls include ridge and extra trees. No search over readouts. Keep the initial optimizer seeds and held set unchanged.
5. The readout observes all fitting map programs. Some frozen models have previously trained on outcomes for those same fitting rows, with different exposure depending on curriculum. This can affect transfer. The readout is a test of accessible information and statistical generalization to seed 83. It neither proves a native law was learned nor trains a playable policy.

We checked that numerical tree replay agrees with scikit-learn. The first service-control attempt compared float64 inputs to thresholds fitted on float32 values, failed this check and stopped. The successful run retains the primary tree control's float32 inputs at fit and prediction. Linear service regressions use float64 inputs. All primary tree fits already used float32. No neural weights changed.

After seeing the cloth misses, we counted first-step orders where actual cloth was positive despite a zero upper bound. Compare the observed volume with total delivered cloth. Check projected plant shortfalls and complete nutrition readings on those same observations. This descriptive comparison cannot recover private binding constraints.

After generating both production panels, collect the additional public measurements from their existing trajectories. For an archive-only reproduction skip this first block. It verifies the typed orders by rebuilding them from the saved public observations before the replay.

```bash
for split in fit inspection
do
    flags=()
    if [ "$split" = inspection ]
    then
        flags+=(--inspection)
    fi
    python -m "$m.transition_services" "$TX" --probe "$probe" "${flags[@]}"
    python -m "$m.transition_services" "$TX" --materialize --out "$out" "${flags[@]}"
done
```

Complete the primary and production study fits and predictions before attaching the readouts. The service fit reads no inspection outcomes as features or labels during regression. It checks the held input and forecast digests. Record the program forecasts in the same order as the original comparison. To keep the archive compact, preserve the fitted service predictions for continuity, staffing with work, and the triple. The report covers all eight orders.

```bash
python -m "$m.transition_service_readout" "$TX" --out "$out"
python -m "$m.transition_service_report" "$TX" --out "$out"
```

## Can an order for fewer inputs produce more housing?

After the repeated all-three program delivered no recorded fixed assembly on the youngest starts, freeze the following small diagnostic. Hold training, workforce, raw inputs and all other decisions on submission fixed. This is an exploratory check of the existing forecasts on an omitted choice, with no new fitting or search. Run the same 36 inspection map histories used for production. Keep all villages even if an edit has no effect. Every village applies the same rule simultaneously. The common continuation resumes at the second decision.

1. Rebuild the full production order and require its public preview, first intervention and six-step trajectory to match the existing evidence.
2. If both housing material and fixed housing orders exist, move them to the front, material first. Keep other work in its original relative order.
3. Independently, use the public output range for housing material **on the original full order**. If both jobs exist and its midpoint is positive, limit the request for material to half that midpoint, up to the original amount. Keep the assembly request. Skip the change if the range is unavailable or zero. The simulator [assigns the same base rate to both jobs](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L335-L346). This motivates an equal split for a diagnostic. It cannot account for opening stocks, competing jobs or different equipment limits.
4. Cross priority and quantity. Keep exactly these four orders. Measure separately the effect of each edit applied first and second, and both together. For each comparison report all openings and openings with a changed local submission. Use the same four decision horizons. On the first settlement compare projected gross output to the public receipt for tools, cloth, housing material and fixed assembly where observed. The test of household benefit uses housing coverage, stock, welfare and population. Use the primary state and effect scores, existing order-ranking and sign thresholds, all full models, paired seeds and simple controls from the original and production experiments. Check how often the forecast recognizes an actual reversal.
5. No model receives future output or an indicator for the editing rule. Read the first projection before submitting any orders. Each model then sees the usual features and the preview of the request being evaluated. An absence of local edits does not freeze peers. Report any refusals and preserve missing measurements.

There are two references in this check. Feature construction still measures the displacement of each request from the public **continuity** order. Prepend continuity during encoding and remove it before ranking the four alternatives. Require agreement with both original forecast columns. The **all-three** order then supplies the payoff baseline for the effect scores. Gross receipt accuracy uses the first native band. Fixed housing stock and coverage have their own forecast targets. Use an absolute threshold of one for stock and population differences and .005 for coverage and welfare.

For context after inspecting the first scores, also calculate the regret of applying each rule uniformly at submission and the regret of maximizing the projected fixed assembly midpoint. Use the first option on ties or without complete bands. Compare on the same four-way payoff tables. These are descriptive controls.

To replay, complete production collection and prediction first. Materialization joins public requests to their original openings. Forecast scoring uses archived production fits. The [evidence guide](../evidence/three-graph-elder/opportunity/transitions/README.md) includes the data for archive-only checks.

```bash
python -m "$m.transition_housing" "$TX" --probe "$probe"
python -m "$m.transition_housing_report" "$TX" --out "$out" --mode materialize
python -m "$m.transition_housing_report" "$TX" --out "$out" --mode predict
python -m "$m.transition_housing_report" "$TX" --out "$out" --mode score
```

## Do the networks understand the three institutional decisions separately?

The original capital and commons scripts jointly changed the economy and all three civic instructions. The matched program analysis found a persistent signal on stratification. This follow-up tests that interpretation directly, after seeing the earlier results. It is a local diagnostic with no arm selection. Freeze the plans below before collecting the new contrasts.

* Use every native-prefix map start, 12 in fitting and nine in inspection, at all three ages. Take the original continuity requests from the same checkpoint, with all economic, labor, movement and price details unchanged. Replace **one** categorical field for all owners with either endpoint, preserving all other instructions. Use communal or centralized focus, open or restricted immigration, and encouraged or discouraged fission. Keep identical local requests and test their encodings. Also inspect all eight combinations of the three endpoints on the held worlds. These are joint changes across owners. A comparison fixes the peer rule too, so immigration in particular can have effects through other villages.
* Use the original continuation after the first order. Settle six decisions and, for all openings after decision nine, extend to the first crossings of 100, 300 and 600 years. Check the same six boundary records in both views. Allow censoring and report any refusals. A policy can persist until changed by later orders. There is no promise of sustaining the original civic orientation.
* Evaluate the frozen narrow and varied predictors. Also run one fixed-budget diagnostic with the **same varied training rows, draws and timing** but replace the six bundles with the six single-policy edits only at native-prefix map openings. Preserve continuity, normalization, all other menus, training settings and paired seeds. Use every original full model and control. Fit by the original public next-state and difference loss. The inspection factorial is absent from the new collector's training menu. Its settings may coincide with an existing request or policy combination, so report that overlap. This substitution trades some economic examples for isolated decisions. Check its cost on the original inspection menus too.
* In physical units compare centralized minus communal, restricted minus open, and discourage minus encourage. Keep each pair under the original other policies separate from the four pairs under the other two fixed endpoints. Report observed changes, absolute errors against a zero-effect control, directional hits on changed rows, and errors on the whole state in the original standardized units. Focus on stratification, also report effects on fission and population. For a simple additional comparator on each policy use its mean isolated fitting effect at the same opening age and horizon. Never derive a predictor from the simulator's subsequent internal targets. Include simple models and per-initialization data. The inspections share ancestors and one seed. There is no new utility function or deployment inference.

To regenerate the supplementary native panel, use the original saves, matched openings and early calendar paths. For a learner-only run start with the published arrays and the original fitted predictors and forecasts from [the primary refit](#fit-from-archived-panels).

```bash
# Native collection only
python -m "$m.transition_civic" "$TX" --probe "$probe"
python -m "$m.transition_civic_data" "$TX" --out "$out"
python -m "$m.transition_civic_data" "$TX" --out "$out" --inspection

# Fitting, frozen predictions and matched evaluation
python -m "$m.transition_civic_fit" fit "$TX" --out "$out"
python -m "$m.transition_civic_fit" predict "$TX" --out "$out"
python -m "$m.transition_civic_report" "$TX" --out "$out"
```

For stratification, absolute changes at least $10^{-7}$ count for direction. Counts of people and fissions must change by at least one. A forecast with magnitude at most $10^{-7}$ earns no directional credit. When comparing signs and absolute errors always require both native endpoints. The original hold need not have neutral civic policies. Each policy has two isolated endpoints and four pairs with the other policies fixed. The factorial average weights each observed pair equally. The detailed scores also preserve all four backgrounds separately. Count the three policy codes in training, then separately count exact matches to complete **public action records with forecasts**. Full native request digests identify duplicate options within a village. These three notions of overlap are distinct.

## How strong is continuity over 600 years?

This check follows the first calendar deployments. Every tested selector had a geometric population ratio above one relative to continuity at 600 years. To judge that reference, use the **same three** young native-prefix inspection saves and the same clock. Keep all 14 selectors frozen. No training, choice of a preferred script or adaptation to individual worlds.

1. Compare with native first, then the same continuation used in training. Separately run native at every turn as the game baseline. Check the opening against the earlier native replay and the first six steps on the uninterrupted path. The latter changes the entire future policy.
2. Apply each of the 16 named inspection choices to **every** owner at the opening, retaining each owner's scheduled workforce fraction. Use the common rule on later turns. Reuse an original path only when every owner's actual request matches. The six strategies require new executions because the original profiles rotated labels independently across owners. Compare against every fixed program and the expected population if one of these 16 programs were drawn uniformly for the world. Every village in the world gets the same draw.
3. Keep the first crossings of all three thresholds, including the elapsed years and accumulated person-year-weighted welfare. Check ledger continuity, count incomplete comparisons and report ratios by world, including negative outcomes. Incomplete paths never become zero people by imputation. The model forecast and the fixed programs have different access to local heterogeneity. These checks cannot identify the sole cause of a performance difference.

Run after the primary calendar paths, the six-step live native checks and the deployment audit. The first command collects eight paths per geography. The second verifies all 18 physical paths and pairs them with the frozen interventions.

```bash
python -m "$m.transition_anchors" "$TX" --probe "$probe"
python -m "$m.transition_anchors" "$TX" --out "$out"
```

## Is the problem looking far ahead or understanding the next move?

The long-horizon test found poor attribution even where state predictions beat persistence. Reuse the frozen **original** narrow and varied predictors, all full models and simple controls. No fitting or ranking changes. The new test evaluates the next action after reobserving the world at several dates. It also checks predictions against the **same realized population** as the original century forecast.

* Replay all 16 inspection profiles on each of the three early native-prefix maps. At the last opening before crossing 100, 300 and 600 years, take a new snapshot. Identify these dates by elapsed time and the public scheduled duration. Check the actual crossing and every replay ledger against the original history. If timing differs, fail the test. Neither crossing labels nor the previous profile identity enter a model.
* At each snapshot query the public observation of every living owner, including descendants. Compare the scheduled continuation order with a new continuity order, changing the orders simultaneously for all villages. Settle both from the identical save, without retries. Continue the actual path only. Use public plans and projected bands, the original one-step standardizers and the one-decision outputs of the four-horizon predictors. Report effect and state errors for the 45 fields along with errors and direction for population. Keep identical local requests. A different outcome on the same local request can arise via changes elsewhere.
* Sum the one-step population predictions on the actual paths back to the original founders, giving zero for an already extinct lineage. Compare with observed population at the crossing, carrying forward the most recent population, and the direct forecast made at the initial decision. Pair each local option with continuity in its **original** physical profile, using the archived owner permutation. The refreshed estimate uses a different public successor state for each possible history. This is retrospective forecasting. It cannot be used to rank the original actions without simulating those histories.
* Separate a new order's one-step effect from a distant opening effect. The former changes only the final turn at a shared boundary. The latter includes history since the first order. Rows share a calendar, villagers, three map origins and one inspection seed. This is a diagnostic of the horizon and generalization to later states, with no readiness inference.

Use the original early calendar branches and the primary decision models. Run the first command for all new public observations and the additional one-step forks. Run the second alone with `--archive` when starting from the published `reobserve.npz` and `reobserve.json.gz` instead.

```bash
python -m "$m.transition_reobserve" "$TX" --probe "$probe"
python -m "$m.transition_reobserve_report" "$TX" --out "$out"
```

For one-step labels a new family begins at every current settlement. Historical camp addresses with no acting owner remain in an accounting entry. It can contain empty demographic reports. Nonzero economic or demographic activity there fails verification. This entry never becomes an input. For each realized continuation we separately reconstruct the original opening families using the same native ledger. Their whole history has to match the archived path exactly.

## Do opening effects transfer to a different future policy?

The native controls exposed a limitation of the calendar labels. Native throughout did much better than starting with native and then rotating the common scripts. A comparison to native throughout changes both the first order and the remaining policy. This final sensitivity check changes the **remaining policy alone**. It follows inspection of the controls. Reuse the original forecasts, starting populations and optimizer seeds without further training or search.

* Freeze all 48 original joint profiles, the 18 additional common-style openings and the 126 assembled selections. Reissue the identical first joint order at the same historical save. Verify its request and first settlement against the original path. Then use native decisions for every owner until the same time threshold. Where the whole first order coincides, one physical replay through the latest requested threshold suffices. Retain each comparison with its original weight. If native refuses a transition, log the stop and retain only actual earlier crossings. No repair or retry.
* For the original profiles, use the same per-owner permutation, including every slot, to compare the change from continuity under the two future policies. Count sign reversals among population differences of at least one in both settings. Check the original fixed population contrasts against both sets of labels on common support. Only the original labels match the training continuation.
* For assembled choices compare observed population and accumulated welfare with continuity then native, with native throughout, and with the original order followed by the original common rule. Include all fixed programs and all selectors and retain the actual dates. The first comparison shares the future policy, the second asks how costly replacing just the first native choice would be, and the last measures sensitivity to the continuation. Report all stopped cases and sample sizes. This is a frozen transfer test. It cannot establish how a model **trained** on another future policy would behave.

Run after the fixed controls and chosen submissions. The full audit uses [the same offline trace reader](../tools/ContinuationTrace) as the six-decision comparisons on a clean replay after data collection. It cannot supply inputs to the learner or repair a failed order.

```bash
python -m "$m.transition_handoff" "$TX" --out "$out" --probe "$probe"
python -m "$m.transition_handoff_report" "$TX" --out "$out"
python -m "$m.transition_handoff_failures" "$TX" --out "$out" --trace "$TX/trace/ContinuationTrace.dll" \
    2>"$TX/logs/handoff-refused.jsonl"
python -m "$m.transition_handoff_failures" "$TX" --out "$out" --log "$TX/logs/handoff-refused.jsonl"
```

With published data alone, reproduce the paired statistics using `python -m "$m.transition_handoff_report" "$TX" --out "$out" --archive`.

## Does renewing a public policy change the prediction problem?

We found little ability to estimate the 600-year effect of changing a civic order **once**. The next diagnostic asks about the duration of the strategy. Fix the following design before collecting the new paths. As above, this is local, without release or tuning decisions.

* Reuse exactly the original calendar substitution experiment. Keep the 279 openings, their seven choices, all public inputs, original continuity scales, matched optimization schedules and seeds. Reuse the entire 52 by 15 civic inspection menu. Compare forecasts trained on the original paths with forecasts trained on paths where **all three original institutional instructions are issued again** at every later decision. A separate fit for each known continuation defines the forecast question. Never ask the model to guess a future policy switch, and never add a scenario, strategy or program label to the input.
* Apply the same renewal rule to every profile, including continuity. Every founder's current and future camps use that founder's original triple. Link daughters at birth in the harness to assign the same experiment. No change to simulator inheritance. Each later decision first runs the original common program on the new public state, including its trade, labor and movement decisions, then replaces only the three civic targets after checking public legality. The paths can diverge economically. Verify equality of the opening and the entire first response with the original paths. Record attempts, changes to the common program and daughter participation. Check subsequent public settings where possible. No retry. Keep every observed threshold and report failures.
* Use the original factorial and isolated contrasts and the same horizon-specific fitting mean of the isolated differences. Focus on stratification. Track population and actual splits separately. For all 45 fields also compare changes from continuity and full state accuracy in common coordinates. Assess forecast transfer both ways on the **same observable comparisons**. A network can do well by learning an almost constant response. On factorial pairs compare against uniformly reassigning forecasts within the same world and policy pair on observed rows. Average over all such assignments exactly. Report the combined change from communal, open and encouraged to centralized, restricted and discouraged. Do not infer that either endpoint is an optimal goal.
* Calendar length, policy duration and economic diversity are different variables. Renewing the policies changes the response surface and can remove variation. Use the two simple controls and the spread of observed changes when interpreting a low error. This experiment estimates the outcome of implementing a standing instruction across all villages, including changes transmitted by other villages.

For non-native histories in fitting, undo the original rotation before pairing each founder's renewal labels with their public request. The [collector](../src/anthropocene_rl/three_graph/transition_renewal.py) reads the submitted triple once, before any outcome, and dispatches fresh economic orders each turn. The [data check](../src/anthropocene_rl/three_graph/transition_renewal_data.py) requires the original owner, request hash, three visible target codes, and the full native response at the first step. Post-settlement readings distinguish existing villages from new daughters. A daughter receives the experimenter's assignment on her first turn. A different initial setting is recorded, never rewritten at birth.

The [fits](../src/anthropocene_rl/three_graph/transition_renewal_fit.py) retain the original scales from the 279 fitting continuity cases **before renewal**, even when training on renewed labels. On inspection, take the intersection of measured cells for the two policies before computing contrasts. The [paired report](../src/anthropocene_rl/three_graph/transition_renewal_report.py) compares a continuous order's effect, a single order's effect, and the difference between the two estimates against the actual difference of effects on that intersection. The difference of two marginal means can otherwise reflect changing coverage. For a world and policy pair with `n` finite effects, the expected absolute loss from shuffling is the mean over all `n × n` actual and forecast pairings. Weight those group means by `n`.

Run after the calendar and isolated civic experiments. The last command works from the published files alone.

```bash
python -m "$m.transition_renewal" "$TX" --probe "$probe"
python -m "$m.transition_renewal_data" "$TX" --out "$out"
python -m "$m.transition_renewal_data" "$TX" --out "$out" --inspection
python -m "$m.transition_renewal_fit" "$TX" --out "$out"
python -m "$m.transition_renewal_fit" "$TX" --out "$out" --infer
python -m "$m.transition_renewal_report" --out "$out"
```

## Does knowledge transfer to a program omitted from pretraining?

The village reassignment check shows that forecasts use more than a program name. It leaves open how much training on a particular combination of controls matters. After examining the initial runs, fix this final ablation before fitting any of its predictors. Use the existing decision data. No additional orders, native histories, hyperparameter changes or model selection.

1. Hold out each of the six economic styles in turn as a **focal opening program**. Replace its slot in all 1,283 fitting menus with the archived adaptive program at the same index, hence the same scheduled fraction before availability and rounding. Use the actual consequences of the replacement. Keep all other columns, the common reference and its scales, draw order, training settings, models and optimizer seeds. Test the source hashes and opportunity counts. The replacement can change the simultaneous peer profile on maps. No peer changes on the paired towns.
2. Omission here means withholding examples produced by the specified rule for the current Elder's initial intervention. Other villages and later turns can still use that rule. An individual order or some of its components can be generated in other ways. Report exact duplicates in training and exact matches from inspection to training, including at the level of the public proposal. The name and nominal strength never enter an encoder.
3. Compare each full narrow and varied model against the corresponding omission fit on that program and the other five at the same openings. Retain ridge, trees, action-blind, fit mean, equal average of the two attention forecasts and zero effect. For each of the four decision horizons measure standardized error for the next state and its difference from continuity. Test population direction and regret for the binary decision between continuity and that one proposal. Choose continuity on ties. Do not rank actions from different omission fits against each other.
4. Report map and town results separately. The town comparison includes both supplier trajectories, whose first orders are identical. Reuse the map reassignment control within histories and strengths. Pool the six omitted-program comparisons with each program contributing once per owner. State whether loss of accuracy is localized to the omitted strategy or also occurs on the five retained programs. Treat averages over folds, seeds and related histories as descriptive. Retain results for every omission.

The [omission loader](../src/anthropocene_rl/three_graph/transition_omit.py) selects seven local proposal indices for each training run. Every earlier map or town outcome remains bound to its own intervention. The [comparison](../src/anthropocene_rl/three_graph/transition_omit_report.py) scores the candidate endpoint for state MAE. It subtracts the forecast on the same model's continuity order when measuring effect error. All averages pool observed cells before division. Retained-program counts include each program five times, once for each fit that omitted another program. Prediction errors use standardized units for state and effect, physical units for population. A positive unrounded population output difference selects the proposal over continuity. Paired town histories must give identical decisions before the supplier changes.

Run with the same decision fits, frozen predictions, strength archive and input panels as the primary study. With the score archive alone use `transition_omit_report` with `--archive` to reproduce the CSV without the earlier fits.

```bash
python -m "$m.transition_omit" "$TX" --out "$out"
python -m "$m.transition_omit" "$TX" --out "$out" --infer
python -m "$m.transition_omit_report" "$TX" --out "$out"
python -m "$m.transition_omit_support" --out "$out"
```

## Which workers did the farming order take?

This is a post hoc check of the omission results, using **frozen** models. It is prompted by a concentration of population losses when stewards moved to fields, especially in older settlements. The earlier comparison changed complete programs for many owners simultaneously. Test that workforce change in isolation before attributing the loss to farming, civic work or the model.

* For every inspection opening measure which public order coordinates moved up or down from continuity. Use the first 16 proposal coordinates on each of the 56 records, excluding forecasts. Check if every direction occurred in that fit, whether each pair ever occurred together and whether an entire sign pattern occurred. Signs omit quantities and geography. This checks coarse familiarity only.
* Select by the original **request** on inspection maps. Include all 115 owners that transfer stewards to farming in the fields program, across all 21 affected start histories. Observe all outcomes, including gains, ties and losses. Check the original choice errors against owners that lose no stewards. These environments were chosen after inspecting the earlier failures, so this cannot estimate prevalence or certify performance elsewhere.
* At the original freeze, hold all peers at their explicit continuity orders. Change only two staffing counts in the focal continuity order. Use one quarter, one half, three quarters and the full number of stewards the fields program would transfer, rounding down to a whole worker. Also move the same numbers from farming to stewardship. On every opening with an available herding occupation, compare those transfers with stewards to herding and farmers to herding. Check the caller's role availability, reservations and conserved workforce before native validation. Under a public-input check all 115 have sufficient unreserved farmers. Herding is available at 86, 78 of which already have livestock. No automatic substitution, adaptive dosing, new purchases, price, claim, project or peer edits.
* Query the normal public projection separately for each program. Resolve one simultaneous turn per counterfactual. Require the reference from each save to replay exactly. Retain refusals if any. Keep inactive options outside all metrics. Compare the primary narrow and varied models, the models missing fields or pastoral examples, the combined and simple controls and the mean of attention forecasts. No fitting or model selection. Use the primary decision scales and first-step outputs.
* Score population, coverage, food production, welfare and actual herd use against continuity, with people and sign checks on the paired comparisons. Compare equal donors (farming or herding as recipient) and equal recipients (herding from either source). Score the best population choice on a common available menu including continuity, separate from the pair comparisons. Include an all-farming transfer rule, the reverse stewardship transfer where applicable, the two equal-size herd transfers, and zero-effect baselines. A role is a request for labor. It does not itself acquire animals, change pasture policy or guarantee a benefit.

The [collector](../src/anthropocene_rl/three_graph/transition_steward.py) reads the original manifests and the [alignment check](../src/anthropocene_rl/three_graph/transition_steward_data.py) confirms that the only changes outside projection bands are to the two occupations and the village turnover entry. It binds every receipt to a distinct local and joint request and checks every predicted continuity vector against the earlier batch. The [report](../src/anthropocene_rl/three_graph/transition_steward_report.py) works on the published archive alone. It assesses one menu per dose and another with all available doses. Ties go to the first maximum, with continuity first. Incomplete settlements prevent ranking the menu but never remove a choice before prediction. Use unrounded standardized population outputs for ranking. For pair scoring, invert to physical units and count a change of at least one unit, or .005 for welfare and civic coverage.

```bash
python -m "$m.transition_steward" "$TX" --out "$out" --probe "$probe"
python -m "$m.transition_steward_data" "$TX" --out "$out"
python -m "$m.transition_steward_data" "$TX" --out "$out" --infer
python -m "$m.transition_steward_report" --out "$out"
```

## Do the names of the fission policies describe their effects?

This last check follows a surprising split count in the renewed histories. Use the existing 30 inspection paths with explicit encouragement or discouragement, including the six with the other choices unchanged. Run the exact same requests on the same simulator binary. Observe the existing fission diagnostic, configured rules and settled reports in an isolated offline process. Preserve every attempted decision, match the entire earlier trajectory, and verify parent and daughter identities, requested policy, stage and commit count. Keep the same gameplay and settings. The offline observer records the native decision stages without enabling the optional alternative daughter sizes. Never send diagnostic values to any model or act on them.

Compare equivalent first decisions from identical openings separately from later responses. Stratify by the two background instructions. Inspect how estimated mover benefit and the effective threshold differ for pairs that both reached a decision. Later histories can have different populations, settlements, eligible sites, daughter cooldowns and economic opportunities. These comparisons establish how the simulator responded on these paths. They cannot isolate the separate causal contributions of daughter share, threshold, affinity and other changes.

The [offline observer](../tools/FissionTrace/Program.cs) loads the exact original compiled host. Only the existing write-only `Fission.Diagnostic` hook is enabled on replay. The public decision protocol never includes this trace. Run the [replay](../src/anthropocene_rl/three_graph/transition_fission_trace.py) only as a separate job after collection and inference. It must finish successfully before running the [audit](../src/anthropocene_rl/three_graph/transition_fission_audit.py). Raw stderr contains private state and stays outside the evidence bundle. The published summary stores aggregate counts by world, policy combination and time. Use `transition_fission_audit --out "$out"` alone on a copy of the published data to reconcile split counts and regenerate the table.

```bash
dotnet build tools/FissionTrace -c Release -o "$TX/fission-observer" \
    -p:ProbePath="$(realpath "$probe")" -p:NuGetAudit=false
cmp "$probe" "$TX/fission-observer/TransitionProbe.dll"
python -m "$m.transition_fission_trace" "$TX" --trace "$TX/fission-observer/FissionTrace.dll" \
    2> "$TX/logs/fission.jsonl"
python -m "$m.transition_fission_audit" "$TX" --out "$out" --logs "$TX/logs/fission.jsonl"
```
