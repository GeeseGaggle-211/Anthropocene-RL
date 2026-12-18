# Recipe transfer and sparse action unions

**The graph-only model held up best when unrelated work was added.** Its mean prediction changed by 0.05 percentage points as the input grew from three jobs to twelve. The combined model moved 6.30 points and the flat MLP moved 16.44. When six requests competed in the same native village, the flat MLP had the lowest absolute fulfillment error. The graph-only model underestimated the size of that disruption.

These are local one-step forecast diagnostics. Each model estimates the fraction of each of three focal requests paid by the simulator. All scores use percentage points. Smaller mean absolute error (MAE) and smaller drift under irrelevant inputs are better.

## Transfer to new workloads

| Held-out measurement | Graph only | Flat MLP | Combined |
|---|---:|---:|---:|
| Fill MAE across all triples | 24.88 | 29.92 | 25.55 |
| Familiar triples on fresh stocks | 24.85 | 25.09 | 24.20 |
| New triple with familiar pairs | 23.24 | 30.54 | 23.18 |
| Triples with a new interacting pair | 25.74 | 34.45 | 28.07 |
| Change in fill under a different wood/clay mix, MAE | 7.79 | 10.63 | 7.99 |
| Moving a job from last to first, effect MAE | 36.06 | 38.28 | 36.01 |

Housing materials (M) can use wood or clay. Housing (H), canal construction (C) and kiln construction (K) consume housing materials. Farm tools (F) require wood and pots (P) require clay. Individual recipes and their physical rules were familiar throughout. We withheld **co-occurrence within the same resource pool**. This tests transfer to unseen economic interactions among known recipes. It does not test discovery of a new recipe or technology.

| Recipe triples, before permuting priorities | Split |
|---|---|
| MHF, MHC, HKP, CKP, FCP | Training |
| MHF, MHC | Familiar combinations |
| MFC | All three pairs previously seen |
| MPH | First time M competes with P for clay |
| MKC | First time M can directly supply K |

On MPH the graph-only and flat errors were 22.85 and 30.50. On MKC they were 28.64 and 38.41. New-pair error was lower for the graph-only fit than for the flat fit in each of the three held-out stock templates. Differences among triples can also reflect intrinsic difficulty.

The simulator's mean absolute response to replacing either pure material with a 50/50 mix was 8.79 points. The graph-only model predicted 7.05, the flat MLP 2.54 and the combined network 7.06. Response magnitudes alone can hide incorrect directions. The graph model's 7.79-point effect error is only a modest improvement over always predicting zero change. Priority effects remain particularly weak. Zero change would score 36.48 points of error.

## Testing the union hypothesis

Each independent queue has separate resource, workforce and recipe nodes. All queues share one Elder context. The reference labels stay fixed as we add disconnected queues to the input. This is a controlled input perturbation within one observation, separate from batching isolated worlds. The measured quantity is per-job prediction drift from the same three-job input.

| Mean drift | Graph only | Flat MLP | Combined |
|---|---:|---:|---:|
| Six jobs in two disconnected queues | 0.045 | 7.51 | 6.86 |
| Twelve jobs in four disconnected queues | 0.052 | 16.44 | 6.30 |
| 95th percentile at twelve jobs | 0.15 | 30.96 | 15.15 |

**Shared-resource control.** For MHF, the second independent queue uses CKP at identical opening stocks. The native six-job intervention places CKP ahead of MHF with one shared workforce, tool supply and inventory. This changes both scarcity and absolute rank. Average absolute native change was 35.14 points.

| Shared six-job measurement | Graph only | Flat MLP | Combined |
|---|---:|---:|---:|
| Predicted absolute change | 18.71 | 53.12 | 18.96 |
| Error in the predicted change | 27.54 | 31.15 | 29.05 |
| Error in the final fill | 31.50 | 19.92 | 28.45 |

**Frozen diagnostics.** In the twelve-job input, substituting the original three-job Elder broadcast reduced graph-only drift to 0.0000 at reporting precision. Combined drift remained 6.29. Also restoring its numeric inputs recovered the original predictions within 0.00001 of fill. In the six-job shared input, removing only the extra CKP recipe edges while preserving all nodes, ranks and numeric inputs moved the graph-only predictions 6.18 points and combined predictions 1.07 points. Those are sensitivity checks, with no gameplay label for the artificially disconnected edge set.

This supports resistance to unrelated inputs under this representation. It does not establish stronger attention weights or a general advantage over dense attention. The flat MLP has no attention mechanism, and an explicit scope filter could make an MLP invariant by construction. Only the economic portion of the Elder is exercised. There is no evidence here about learned action selection, exploration, trading across villages, welfare or long-run stability. The next useful control is a scope-filtered flat model alongside matched resource graphs with genuine cross-scope links.

## Design and limits

* The [fixture generator](../tools/CapitalProbe/DependencyCases.cs) extends the standalone research executable using [simulator #70](https://github.com/GeeseGaggle-211/Anthropocene/pull/70) at `0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2`. No gameplay code changes. Opening civilization, terrain and technology are controlled. A village has 40 farmers, 2 builders, 1 carpenter, 1 potter and 56 gatherers.
* Training seeds 61 and 67 each generate two templates, with six- and ten-year turns. Seed 71 generates three held-out templates, adding an eight-year interval. Each template holds quantities, tools and total feedstock fixed across wood-only, equal-mix and clay-only conditions. All six priority orders are replayed from each frozen starting point. The experiment uses 360 training and 324 validation native decisions, including 54 shared-queue controls. These are correlated observations from seven synthetic templates. Unrelated queues are input-only interventions and require no additional native turns.
* Half of the training panels include one unrelated queue in a rotating auxiliary slot. The other half use only the focal queue. Four simultaneous queues and six interacting requests are both beyond the training workload size. The flat encoding has dedicated positions for the focal scope and three padded auxiliary scopes. The three-job readout identifies the focal recipe and amount. Baseline feature slots include public stocks, ranks, nominal rates, worker-years and per-unit bills. Hand-derived budget pressure features from the preceding probe were removed. Absolute scores across the probes are not comparable.
* Graph input consists of the requested recipe nodes, specialist pools, supply accounts, typed edges and explicit tool-use links. The readout consumes the post-message recipe token. The combined network concatenates that token with flat inputs. The graph-only network has no direct numeric bypass. The experiment uses existing sparse attention and pooled recurrent context, starting from zero for each decision. Only the requested subset is projected for prediction. The simulator retains its full legal catalog.
* Fresh initialization, one optimizer seed (61), PyTorch 2.14.1 CPU, 120 AdamW updates per network, learning rate 0.003, batches of five panels with all six permutations. Objective is squared fill error plus half squared priority-effect error. The graph-only, flat and combined modules contain 234,652, 15,745 and 248,220 parameters respectively, including unused policy modules. This is an equal-update diagnostic with unequal parameter counts. No model selection, policy optimization, confirmation worlds or cloud work.

## Evidence and reproduction

[Experiment](../src/anthropocene_rl/three_graph/dependency_probe.py) · [Metrics](../evidence/three-graph-elder/dependencies.json) · [Validation rows](../evidence/three-graph-elder/dependencies.jsonl) · [Frozen replay](../evidence/three-graph-elder/dependencies-verify.json)

Each validation row identifies a stock template, mix (0 wood, 1 mixed, 2 clay), and recipe triple. Columns follow the triple. Rows follow the six lexicographic permutations of its three indices. Stock columns follow wood, clay, housing material, hand tools and regular tools.

Use .NET 8, Python 3.12 and the learner training dependencies. Supply the simulator checkout path at build time. The first experiment command runs a fresh authorized fit with an unused output basename. The second reloads the resulting local checkpoint and checks the held-out native records and predictions exactly without fitting. Generated checkpoints remain local.

```sh
export PYTHONPATH=src
dotnet build tools/CapitalProbe -c Release -p:SimulatorRoot=/workspace/Decision
export ANTHROPOCENE_CAPITAL_PROBE=tools/CapitalProbe/bin/Release/net8.0/CapitalProbe.dll
python -m anthropocene_rl.three_graph.dependency_probe "$ANTHROPOCENE_CAPITAL_PROBE" dependencies.pt
python -m anthropocene_rl.three_graph.dependency_probe "$ANTHROPOCENE_CAPITAL_PROBE" dependencies.pt --verify
python -m pytest tests/test_dependency_probe.py
```
