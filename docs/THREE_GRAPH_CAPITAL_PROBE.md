# Can the Elder predict which project gets built?

The graph-augmented network beat ridge regression and trailed both the flat neural network and a shared-budget calculation. Moving a project from last to first increased its realized share by **81.69 percentage points** on average. The GNN predicted 76.87 points, the flat network 78.83 and the budget calculation 82.15.

## Held-out results

Errors are mean absolute errors in percentage points. Lower is better. Fill is actual output divided by the quantity requested. Priority effect compares first versus last while preserving the relative order of the other two projects.

| Predictor | Fill error | Priority effect error |
|---|---:|---:|
| Training mean by project | 41.59 | 81.69 |
| Training mean by project and rank | 23.57 | 26.04 |
| Ridge regression | 17.68 | 24.05 |
| Numeric inputs plus Three-Graph Elder | 11.32 | 14.67 |
| Numeric inputs only, small MLP | 9.60 | 11.54 |
| Sequential shared budget | 3.16 | 3.26 |

| Opening constraint varied | GNN + numeric | Flat MLP | Shared budget |
|---|---:|---:|---:|
| Builder time | 11.69 | 7.54 | 11.64 |
| Housing material | 12.02 | 11.63 | 0.00 |
| Tools | 10.81 | 9.04 | 0.00 |
| Mixed | 10.73 | 10.19 | 1.00 |

The flat MLP had lower average fill error in 10 of 12 validation states. The budget calculation was especially accurate for material and tool scarcity. It charges each project in priority order for nominal builder-years, housing material and tool uses, capped by the remaining stocks. It treats one regular tool as four hand tools and ignores grade-dependent housing productivity. Its largest errors came under labor scarcity. See [native tool coverage](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L97-L218).

**Did the prediction depend on the graph?** After fitting, I held all numeric inputs fixed and cyclically shifted the eight graph features per project through every other validation state, preserving project and order. Predictions changed by only 0.0038 points on average. Shifting across orders within each state changed predictions by 0.0044 points. This frozen sensitivity check suggests the fit relied almost entirely on numeric inputs. It cannot distinguish an uninformative graph representation from a readout that ignores useful features.

## Scope and controls

* The [fixture](../tools/CapitalProbe/CapitalProbe.cs) builds a synthetic farming village with 100 residents and the required technologies. Three projects compete for the same builders, housing material and tool stocks. Each of four resource settings has 6-, 8- and 10-year variants. Seeds 41 and 43 provide 24 training states. Seed 47 supplies 12 validation states generated after fitting. World geometry is shared. The seeds vary quantities and stocks. This is a check of interpolation within a fixture family.
* Each native snapshot produced all six permutations of housing, kiln and canal requests. Staffing, request sizes, route and opening supplies were identical across each set. The coordinator checked accepted workforce, priority order and quantities against each request. Labels came from the native work receipt. There were 144 training and 72 validation decisions, each with three outputs. Comparisons within each state are correlated.
* Numeric inputs include available worker-years, material and tool stocks, project identities, quantities, recipe costs, ranks and fractions of opening budgets requested by each job and those ahead of it. Ridge and both neural networks use the same log-transformed, training-standardized inputs. The graph model adds recipe embeddings from the public observation, annotated with requested staff, amounts, ranks and links to shared tool accounts. No granted amounts or private outcomes enter either model.
* This was a fresh one-step fit. The earlier food checkpoint was left untouched. One optimizer seed (41), two CPU threads, 12 epochs, three states per batch, 96 AdamW updates per network at 0.003. Loss was squared fill error plus half the squared priority-effect error. The GNN uses 32 channels, a 64-unit GRU with zero starting state, and a numeric readout with eight additional graph features. The model sizes and compute differ. This measures the incremental value of adding graph features to an already informative input set.
* The three recipes and their dependencies were fixed. No long-horizon return, dynamic topology, cross-village trade or strategic policy training was evaluated. There was no hyperparameter search or follow-up fit. Keep G1 and G2 open. A useful next test would vary the set of competing recipes and available substitutes, reserve unseen combinations and compare predeclared models with and without the hand-derived pressure features.

## Reproduction

Use simulator [PR #70 at 0f021ff](https://github.com/GeeseGaggle-211/Anthropocene/pull/70), .NET 8, Python 3.12 and PyTorch 2.14.1+cpu. The research executable links the existing simulator and host sources. No production path changes. Set the absolute simulator checkout path for the build.

```sh
export PYTHONPATH=src
dotnet build tools/CapitalProbe -c Release -p:SimulatorRoot=/workspace/Decision
PROBE=tools/CapitalProbe/bin/Release/net8.0/CapitalProbe.dll
python -m pytest tests/test_capital_probe.py
```

For an authorized fresh fit, choose an unused output basename. Verification reloads the saved weights and resimulates validation without training.

```sh
python -m anthropocene_rl.three_graph.capital_probe "$PROBE" capital.pt
python -m anthropocene_rl.three_graph.capital_probe "$PROBE" capital.pt --verify
```

[Experiment code](../src/anthropocene_rl/three_graph/capital_probe.py) · [Summary](../evidence/three-graph-elder/capital.json) · [Held-out predictions and labels](../evidence/three-graph-elder/capital.jsonl) · [Frozen verification](../evidence/three-graph-elder/capital-verify.json)

Each JSONL line describes one validation state. Rows follow the six lexicographic permutations of indices 0, 1 and 2. Output columns always follow housing, kiln and canal. Native labels replayed exactly and the largest neural prediction discrepancy was below 0.000001 of the requested amount.
