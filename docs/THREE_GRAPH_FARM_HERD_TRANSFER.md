# Does better policy reward preserve economic forecasts?

**Completed offline diagnostic.** All three policy-only updates increased held pairwise food MAE. The graph and flat greedy decisions improved in aggregate. Combined greedy decisions deteriorated even though expected food under its stochastic policy improved. These are different effects and both matter.

**Pending native diagnostic.** The workspace failed to start. The C# and PyTorch history/projection experiment below has been written but has not been compiled or run. No comparison against the simulator's automatic planner is available yet.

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

## Fresh native experiment awaiting execution

Use the same limited seed roles with an offset in the fixture random stream, plus two one-year warmup decisions before the snapshot. First use 110 operating farmers and three herders and request A, then 122 and three and request home. Pending pasture policy makes the second year sensitive to A. The same warmup runs once per root, outside scoring, for all plans and the native automatic economy. Prior experimental receipts include only the owner's realized harvest, animal products, nutrition, distant biomass taken and staffing. These measurements are a research extension, with no change to the production observation contract.

1. **Current** keeps the complete public decision view including any ordinary prior flows.
2. **History** adds two annual owner receipts to the scoring head.
3. **Projection** adds the same receipts plus proposed ten-year crop and animal output rounded to hundreds of food. Interpolate crop output at the proposed operating labor count. Extrapolate the last animal-product rate per herder. This deliberately simple forecast ignores possible saturation and future travel. The two observed crop yields also differ in time and other conditions. Their difference is an estimate, not a causal label.

All arms receive equal input widths with absent channels zeroed. Fit 160 supervised updates per arm on 160 roots. Fork the full scorer weights for 40 policy-only or 40 policy plus forecast updates over the same training roots. Evaluate all three stages on 80 separate roots. Use the identical menu and exact expected-return objective. Data collection assumes the earlier fixed catalogue and fails on unexpected geometry or infeasible staffing. The offline adapters and this end-to-end scorer update have different capacities.

Also measure the unrestricted native automatic economy with continuous automation active for three decisions from the same save. Its objectives and actions differ from the fixed crew comparison. Report the signed food difference and the fraction of roots where even the best menu plan falls short. These identify limitations of the menu. The automatic planner is a policy comparator and supplies no comparable eight-way MAE. Evaluate the planner separately from the within-menu regret. Do not put its outcome in training inputs or targets.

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
```
