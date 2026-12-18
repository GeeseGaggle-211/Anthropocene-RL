# Does better policy reward preserve economic forecasts?

**Completed offline diagnostic.** All three policy-only updates increased held pairwise food MAE. The graph and flat greedy decisions improved in aggregate. Combined greedy decisions deteriorated even though expected food under its stochastic policy improved. These are different effects and both matter.

**[Completed native comparison](#native-comparison).** Across the nine full scorer fits, policy-only updates increased MAE and improved expected returns in all nine. No learned plan matched the automatic planner on average. Even the best available plan for each village fell short by 39.88 food per initial resident on average.

## Frozen-score experiment

The [previous experiment](THREE_GRAPH_FARM_HERD.md) already resolved eight matched 30-year plans per village. We used [those traces](../evidence/three-graph-elder/farm-herd.jsonl) and the stored predictions from the three models at learner commit `7fec146afeeb5faf8788e8a1338ecbd82c5ecd07`. There are no new simulator steps here. All 80 roots had been held out from the original fit. They had already been examined in the earlier exploratory analysis. We repurposed 40 roots at q = 0.28 or 0.45 for post-training, reserving all 40 at q = 0.40 for evaluation. The previous 80-root panel can no longer serve as an untouched test. No optimizer seeds or confirmation worlds were added.

The score adapters start at zero and exactly reproduce the three pretrained predictions. A 48-weight residual adapter per arm sees its own eight scores and public productivity bands. Directional alternatives share coefficients. We optimize the expected 30-year food outcome with all eight counterfactual returns, 40 full-batch Adam steps at 0.02 and temperature 2. Policy and retained runs each initialize from the same scores. The retained run subtracts 0.1 times the mean squared error of centered food predictions from the objective. The old encoders, critic and actor are never updated. This tests what happens when forecast scores double as action preferences. It cannot diagnose forgetting inside an encoder, PPO drift, recurrent memory or on-policy distribution shift.

For returns y and scores z, both in food per initial resident, use

```text
π = softmax(z / 2)
reward = Σ πᵢ yᵢ
pair MAE = mean over i < j of |(zᵢ − zⱼ) − (yᵢ − yⱼ)|
greedy regret = max(y) − y[argmax(z)]
expected regret = max(y) − reward
```

Lower is better for each reported metric. Scores after reward training are policy preferences expressed on the original scale. MAE measures how well that scale is preserved. It is not a separately trained critic MAE. Each village contributes 28 dependent pairs.

| Arm | Stage | Pair MAE | Greedy regret | Expected regret |
|---|---|---:|---:|---:|
| Graph | Pretrained | 3.039 | 1.663 | 2.804 |
| Graph | Policy | 3.880 | 0.663 | 1.726 |
| Graph | Retained | 3.161 | 0.663 | 1.752 |
| Flat | Pretrained | 2.727 | 0.693 | 1.858 |
| Flat | Policy | 4.792 | 0.116 | 1.043 |
| Flat | Retained | 2.736 | 0.104 | 1.242 |
| Combined | Pretrained | 2.661 | 0.597 | 2.157 |
| Combined | Policy | 3.438 | 0.982 | 1.311 |
| Combined | Retained | 2.505 | 0.618 | 1.355 |
| Earlier five-neighbor forecast | Frozen | 1.613 | 0.151 | 1.093 |

Always allocating the extra workers to care at home lost 3.178 food per resident. An exploratory rule lost 0.728. It operates existing fields when mean productivity band is at least three or when the three existing herders cover the herd (six goats or fewer). Otherwise it adds home herders. This rule uses the fixture's known owned goat count. It was informed by the previous results and has no magnitude forecast. Neither it nor the five-neighbor forecast is the simulator heuristic. The earlier r6 value and delayed-return MAEs in [PR 15](https://github.com/GeeseGaggle-211/Anthropocene-RL/pull/15) have different labels and units.

The greedy averages are sensitive to rare mistakes. Graph policy improved five villages and hurt five. Flat improved two and hurt three. The largest flat gain was 21.34 per resident on one village. Combined improved eight and hurt three, including a 10.85 loss. Count changes smaller than 0.00001 as ties. These exploratory numbers cannot select an architecture.

A post-hoc calibration check fitted a single nonnegative least-squares slope on the 40 update roots for each stage. Rescaling policy-only scores reduced test MAE to 3.377 / 3.416 / 2.616 for graph / flat / combined. Positive rescaling cannot change the greedy ordering. Preserve an auxiliary forecast during policy updates and track its raw and calibrated error alongside both deployment modes.

The [adapter code](../scripts/farm_herd_transfer.mjs) was executed in V8 with injected file input and assertions in place of Node imports. It checks receipt sums, stage-zero parity, A/B permutation, and analytic gradients against centered finite differences for both objectives. The [result file](../evidence/three-graph-elder/farm-herd-transfer.json) contains per-root choices in input order within each subset. The Node entry point has not been exercised here.

```bash
node scripts/farm_herd_transfer.mjs
```

## Native comparison

The simulator's unrestricted automatic planner delivered **158.17** food per initial resident over 30 years. A selector with perfect foresight over the eight plans could deliver **118.29**. The graph with current observations delivered **118.08** after policy-only updates and **118.07** when retaining a forecast loss. Of the 40.10 difference for the former, 39.88 came from the limited plan set and 0.21 from plan selection, calculated before rounding.

The mean divides each village's cumulative food received by its initial 171 residents and gives each of 80 villages equal weight. These figures exclude the warmup. This is a production objective. It assigns no terminal value to the remaining herd, capital, population or welfare.

### Food received

The three columns per metric show supervised pretraining, a policy-only fork and a separate policy plus forecast fork, respectively. Greedy picks the highest score and expected averages the eight native outcomes under the model's softmax. The automatic reference is identical in all comparisons.

| Scorer | Inputs | Greedy pre | Policy | Retained | Expected pre | Policy | Retained |
|---|---|---:|---:|---:|---:|---:|---:|
| Native automatic | Full planner | 158.17 | 158.17 | 158.17 | 158.17 | 158.17 | 158.17 |
| Best feasible of eight | Hindsight | 118.29 | 118.29 | 118.29 | 118.29 | 118.29 | 118.29 |
| Graph | current | 117.84 | 118.08 | 118.07 | 117.17 | 117.91 | 117.64 |
| Graph | history | 117.17 | 117.10 | 117.15 | 115.97 | 116.79 | 116.67 |
| Graph | projection | 116.39 | 118.05 | 117.98 | 116.12 | 117.95 | 117.51 |
| Flat MLP | current | 117.62 | 117.52 | 117.69 | 116.57 | 117.26 | 117.01 |
| Flat MLP | history | 117.40 | 117.41 | 117.45 | 116.58 | 117.07 | 116.84 |
| Flat MLP | projection | 117.37 | 117.41 | 117.42 | 116.36 | 116.97 | 116.70 |
| Combined | current | 117.77 | 117.73 | 117.80 | 116.58 | 117.46 | 117.19 |
| Combined | history | 117.73 | 117.56 | 117.73 | 116.60 | 117.28 | 117.07 |
| Combined | projection | 117.62 | 117.78 | 117.75 | 116.58 | 117.61 | 117.18 |

### Opportunity-cost accuracy and decision loss

MAE uses all 28 pairwise differences per village. Greedy regret is the gap to the best of eight. Lower is better. The planner issues a decision without an eight-way food forecast, so it has no corresponding pair MAE.

| Scorer | Inputs | MAE pre | Policy | Retained | Regret pre | Policy | Retained |
|---|---|---:|---:|---:|---:|---:|---:|
| Graph | current | 1.51 | 6.23 | 1.67 | 0.45 | 0.21 | 0.22 |
| Graph | history | 2.39 | 4.92 | 2.45 | 1.12 | 1.19 | 1.13 |
| Graph | projection | 2.55 | 5.66 | 2.02 | 1.90 | 0.24 | 0.31 |
| Flat MLP | current | 2.34 | 5.77 | 2.67 | 0.67 | 0.77 | 0.60 |
| Flat MLP | history | 3.07 | 6.06 | 3.18 | 0.89 | 0.88 | 0.84 |
| Flat MLP | projection | 2.87 | 5.74 | 3.09 | 0.92 | 0.87 | 0.87 |
| Combined | current | 2.42 | 5.84 | 2.32 | 0.52 | 0.56 | 0.49 |
| Combined | history | 2.10 | 6.76 | 2.33 | 0.56 | 0.73 | 0.56 |
| Combined | projection | 2.16 | 6.48 | 2.29 | 0.67 | 0.51 | 0.54 |

The policy-only fork improved greedy food in five of nine cases. Its shared scores became less accurate in food units in every case. Retaining the forecast loss lowered MAE relative to the policy-only fork in all nine, with a cost in expected food in all nine. The graph with projections improved the most in greedy regret, from 1.90 to 0.24, but started from the largest error in plan selection. Adding history alone did not consistently help. The current public view already contains some previous flows, and the two added years are short compared with a ten-year decision.

### Why the planner is ahead

The automatic planner exceeded every menu option on **68 of 80** roots. We checked that the native planner ran for each scored decision. Its first orders averaged 158.1 farmers (including 59.8 for expansion) and 9.4 herders. By the third decision it requested 253.1 farmers on average. The fixed proposals always use 110 operating farmers and three herders plus eight or twelve discretionary workers. They explicitly idle an average of 48.1 residents initially and cannot allocate subsequent population growth. The planner can change its requests each turn.

Native receipts averaged 141.71 terrestrial food, 12.88 animal products and 3.58 slaughter food per initial resident. The hindsight menu averaged 109.16 crop food and 9.13 animal products. The planner recorded slaughter on 42 roots. These are observed components, not isolated causal effects. A fair agency test would allow the learned Elder to allocate the entire changing workforce, reconsider its choices each turn and control herd targets under the same rules.

### Scope and reproduction

These are single-initialization CPU diagnostics. There are 160 training roots, 80 evaluation roots, eight possible learned continuations per root, and one native planner continuation. Nine independent fits share the same root splits and initialization seed. Both updates start from the same supervised checkpoint in each fit. We trained the complete scoring networks with full counterfactual feedback. We did not train a recurrent rollout policy or run PPO. MAE after posttraining measures how well action preferences still express food differences. It cannot by itself establish that a separate critic would forget its task.

The [native summary](../evidence/three-graph-elder/farm-herd-native.json) and [held receipts, planner orders and scores](../evidence/three-graph-elder/farm-herd-native.jsonl) can be checked without fitting again. The planner audit records only the farmer and herder portions of the orders. Replaying the held material with auditing enabled preserved every public view, warmup, intervention trace and automatic total exactly. The two warmup years expose 42 remembered tiles in addition to 19 visible ones. The graph preserves those nodes, while the fixed flat board uses only visible measurements. All 169 candidates remain in the observation.

Use the same limited seed roles with an offset in the fixture random stream, plus two one-year warmup decisions before the snapshot. First use 110 operating farmers and three herders and request A, then 122 and three and request home. Pending pasture policy makes the second year sensitive to A. The same warmup runs once per root, outside scoring, for all plans and the native automatic economy. Prior experimental receipts include only the owner's realized harvest, animal products, nutrition, distant biomass taken and staffing. These measurements are a research extension, with no change to the production observation contract.

1. **Current** keeps the complete public decision view including any ordinary prior flows.
2. **History** adds two annual owner receipts to the scoring head.
3. **Projection** adds the same receipts plus proposed ten-year crop and animal output rounded to hundreds of food. Interpolate crop output at the proposed operating labor count. Extrapolate the last animal-product rate per herder. This deliberately simple forecast ignores possible saturation and future travel. The two observed crop yields also differ in time and other conditions. Their difference is an estimate, not a causal label.

All arms receive equal input widths with absent channels zeroed. Fit 160 supervised updates per arm on 160 roots. Fork the full scorer weights for 40 policy-only or 40 policy plus forecast updates over the same training roots. Evaluate all three stages on 80 separate roots. Use the identical menu and exact expected-return objective. Data collection assumes the earlier fixed catalogue and fails on unexpected geometry or infeasible staffing. The offline adapters and this end-to-end scorer update have different capacities.

Also measure the unrestricted native automatic economy with continuous automation active for three decisions from the same save. Its objectives and actions differ from the fixed crew comparison. Report the signed food difference and the number of roots where even the best menu plan falls short. These identify limitations of the menu. The automatic planner is a policy comparator and supplies no comparable eight-way MAE. Evaluate the planner separately from the within-menu regret. Do not put its outcome in training inputs or targets.

Use simulator `0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2` at `../Decision` and the [learner prerequisites](THREE_GRAPH_FARM_HERD.md#replay). Use a separate empty data directory so warmup traces never replace the previous fixtures.

```bash
set -e
export PYTHONPATH=src
dotnet build tools/CapitalProbe -c Release
export ANTHROPOCENE_CAPITAL_PROBE=tools/CapitalProbe/bin/Release/net8.0/CapitalProbe.dll
lab=artifacts/three_graph/farm-transfer
mkdir -p "$lab"
for seed in 73 79 83
do
    dotnet "$ANTHROPOCENE_CAPITAL_PROBE" --farm-transfer "$seed" > "$lab/$seed.jsonl"
done
RUN_FARM_TRANSFER=1 python -m pytest tests/test_farm_herd_transfer.py tests/test_farm_herd_probe.py
python -m anthropocene_rl.three_graph.farm_herd_transfer "$lab" "$lab/results.json"
python -m anthropocene_rl.three_graph.farm_herd_transfer "$lab" "$lab/results.json" --export "$lab/report"
```
