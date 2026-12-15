# Trading across civic strategies

## Protocol

Supervised diagnostic with two simultaneous villages. Use the same three encoders, training seeds
73 and 79, evaluation seed 83, one initialization (73), 160 AdamW updates of eight roots,
gradient norm clip 1, learning rate 0.003. Each root has a matched twin with identical public
observations and a different private partner stock (90 or 260). The partner has the
complementary good and publishes a fixed import premium. Home starts with cloth or housing
material, 60/140/220/380 units for fitting and 100/180/260/340 held out. Initial civic lean
is ±0.65 during fitting and ±0.40 held out. Use two annual decisions from one save. The
opening schedules prohibit exchange. First publish, then settle on standing terms. No food
exchange, made-to-order labor, immigration or actual fission. Restrict this test to two goods.

Pair harvest with neutral orders, pastoral with communal/open/encourage, civic investment with
centralized/restricted/discourage. Cross each with native fallback prices, full retention,
60% reservation and unrestricted export. Use the full 12-way crossing on every root.
Hold both parties' orders to the same rules for both decisions. Predict signed realized flows,
ending stocks, stratification change, coverage and population from public state plus action.
Train the inverse heads to reconstruct publication, marginal price, quantity scale and reserve
from public state, the civic/labor package and the actual imports divided by starting surplus.
Multiple prices can realize the same import. No teacher identity input.

For live testing specify externally desired imports of 0%, 25% or 80% of opening surplus
for each civic package. Count hits within ten percentage points, including unreachable cases.
After one fresh native trial, try once more from the original save, adding the signed shortfall
to the desired fraction and clamping to [0,1]. Also compare a second query fixed in advance
(midway toward 100% for goals below 50%, halfway toward zero otherwise). Report best of two.
Compare against fixed scripts and a simple scripted selector (retain, reserve, open respectively).
The target is a probe of quantity control. No reward training, welfare claim or architecture selection.

## What the heads control

The graph and combined models use the Elder's public commodity candidates, shared
`Elder.scores` and the price, quantity-scale and floor controls. A learned projection adds
the public state, requested import fraction and fixed civic package to the candidate
representation. Hold the population and QoL preference weights equal. Flat predicts the
same five quantities with a separate MLP. Use positive logits for publication and protection,
softplus for marginal value V and exponential transforms for N and protected floor.
Cloth already prices the shared clothing curve. Publishing AnimalFabric separately would
duplicate it. Every learned first choice published both curves. The run therefore gives
no evidence that the gate learned when to defer to native pricing.

These are deterministic action locations. Training uses conditional binary cross-entropy
and masked squared errors for the inverse heads. Forward training predicts scaled outcomes
and their deviations from the root mean. Only the inverse task sees achieved imports
during fitting. At deployment the request is supplied externally. No success flags,
forecasts, peer balances or teacher schedules enter the action path. The graphs use an
initial memory state at each root. The second attempt is a hand-coded error correction
with unchanged weights. Labor and civic packages are supplied, so this measures trade
control given a strategy. It does not test joint selection of a workforce and partner.

Native [planning](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnPlanning.cs#L324-L339)
uses standing quotes. The harness checks both sides' accepted schedules and jobs,
the first year's empty trade log and the home civic orders. It accounts for
[delivered quantities](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Trade.cs#L1176-L1184)
with signs relative to home. Closing stocks also include consumption and wear. Compare
the opening decision within the same workforce, since wear differs across packages.

## Held results

32 roots comprise 16 public states with two hidden supplies each. The 288 queries share
roots, civic packages and goals. They cannot be counted as independent samples. A hit is
within ±0.10 of the requested import fraction. MAE below is in percentage points of
opening stock. The three first-choice columns each have 96 queries.

| Controller | Zero | 25% | 80% | First / 288 | First MAE | Two upfront | Two adaptive |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native prices | 0 | 36 | 24 | 60 | 36.94 | | |
| Retain / reserve / open selector | 96 | 36 | 30 | 162 | 11.38 | | |
| Graph | 48 | 48 | 24 | 120 | 18.85 | 120 | 138 |
| Flat | 20 | 46 | 9 | 75 | 28.92 | 87 | 103 |
| Combined | 18 | 36 | 33 | 87 | 27.06 | 88 | 108 |
| Direct reserve, follow-up | 96 | 96 | 54 | 246 | 7.24 | | |

Native prices ignore the target. The selector sees it. The best of all four training
scripts in hindsight reaches 180, which only bounds that discrete library. The additional
direct-reserve baseline assumes unit-for-unit exchange. It sets the offered good's floor
to opening balance times one minus requested fraction, uses V of 1 for the held good
and 5 for the missing good, and sets N to 120. It was added after seeing the initial
results. It uses no private stock. It demonstrates that the target can often be
satisfied by a simple quantity rule. Even with the zero goals excluded, the graph led
the learned first choices by only three hits over combined (72 versus 69 of 192).

### Follow-up interventions

Keep publication and labor fixed. Reset all floors to zero or replace both value curves
with V = 1 and N = 120 while retaining the predicted floors. Each comparison starts from
the same save with the same partner. Counts refer to first choices out of 288.

| Model | Settled at least once | Hits without floors | Deliveries changed | Hits with common curves | Deliveries changed |
|---|---:|---:|---:|---:|---:|
| Graph | 216 | 48 | 156 | 114 | 40 |
| Flat | 270 | 53 | 211 | 69 | 30 |
| Combined | 278 | 57 | 116 | 72 | 52 |

The largest graph effect here comes from retaining inventory. Trade count alone would
favor combined. The graph's advantage on zero goals and the direct-reserve baseline
both argue for a harder price test. Keep the learned heads and add competing buyers,
multiple exchange ratios, alternative suppliers and goods needed for domestic production.
Hold out partner strategies. Score marginal changes in delivered goods and foregone
production as well as closing stock. Test against the direct rule and independently
matched price controls before drawing conclusions about strategic exploration.

### Predicting consequences

Forecast errors are MAE in units of each good. Common uses 384 scripted branches.
Own uses each model's 288 decoded first offers, with forecasts computed before execution.

| Model | Common net cloth / material | Own net cloth / material | Common closing cloth / material | Own closing cloth / material |
|---|---:|---:|---:|---:|
| Graph | 40.3 / 42.7 | 59.8 / 64.5 | 45.0 / 47.0 | 50.4 / 58.4 |
| Flat | 31.1 / 32.7 | 44.7 / 43.8 | 33.3 / 38.0 | 33.2 / 50.5 |
| Combined | 38.1 / 38.7 | 73.6 / 73.9 | 43.0 / 47.8 | 66.6 / 65.1 |

The flat model had the lowest errors on the common trade quantities. Signed flow error
increased on own offers for all three. Those offers differ across models. The comparison
mixes distribution shift, missing partner information and prediction error. The next
pretraining bank should include the models' own proposed prices and paired changes to
each term. Reserve a separate evaluation set before testing that change.

[Summary](../evidence/three-graph-elder/trade.json) ·
[Held traces](../evidence/three-graph-elder/trade.jsonl) ·
[Native driver](../tools/CapitalProbe/TradeCases.cs) ·
[Training and scoring](../src/anthropocene_rl/three_graph/trade_probe.py) ·
[Checks](../tests/test_pretrain_probes.py)

Each JSONL line is one root. Goods are ordered cloth then housing material. Compact terms
store native good code (0 or 2), V, N and floor with exponential K = 1. Script branches
are ordered by civic package then native/retain/reserve/open. Trials are ordered by
package then desired fraction. Each trial stores first, fixed second, adaptive second,
no floors and common curves. The last two are sensitivity checks. Only the first
settlement informs the adaptive proposal. The summary's changed counts follow the same
order as the two sensitivity checks. The first year's balances are stored by package.

## Reproduction

Use .NET 8 and the learner training dependencies (Python 3.12, Torch 2.14.1 CPU here).
Use the simulator source at `0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2` in a sibling
`Decision` directory. Run from the learner repository in a fresh output directory.
The three panels train separate weights. Each can be run alone using its data and
corresponding module. Seed 83 is an inspected diagnostic holdout. Results are exploratory.

```bash
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
dotnet build tools/CapitalProbe -c Release
probe=tools/CapitalProbe/bin/Release/net8.0/CapitalProbe.dll
lab=$(mktemp -d)
for seed in 73 79 83
do
    dotnet "$probe" --workforce-data "$seed" > "$lab/$seed.jsonl"
    dotnet "$probe" --civic-data "$seed" > "$lab/civic-$seed.jsonl"
    dotnet "$probe" --trade-data "$seed" > "$lab/trade-$seed.jsonl"
done
dotnet "$probe" --civic-cross 83 > "$lab/civic-cross.jsonl"
for task in workforce civic trade
do
    python -m "anthropocene_rl.three_graph.${task}_probe" fit "$lab"
done
python -m anthropocene_rl.three_graph.workforce_probe evaluate "$lab" --probe "$probe" --out "$lab/results"
python -m anthropocene_rl.three_graph.civic_probe evaluate "$lab" --out "$lab/results"
python -m anthropocene_rl.three_graph.civic_probe cross "$lab" --out "$lab/results"
python -m anthropocene_rl.three_graph.trade_probe evaluate "$lab" --probe "$probe" --out "$lab/results"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest tests/test_pretrain_probes.py
```

The tests recompute reports from checked-in traces and exercise the live native trade
driver when the DLL path is supplied. Generated datasets and model checkpoints remain
local. No PPO, critic fitting, posttraining or simulator rule changes are involved.
