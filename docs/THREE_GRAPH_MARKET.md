# Competing uses of housing material

## Diagnostic plan

Can a pretraining model predict the domestic cost of its own trade proposals? Does
adding those proposals to the training data help beyond the same amount of scripted
practice? Keep the existing three valuation networks, one initialization (73),
training seeds 73 and 79 and diagnostic holdout 83. This is supervised pretraining.
No preference optimization, critic, release decision or selection of a network.

* Start with 48 training and 24 evaluation markets. Each pair shares one **identical**
  home observation but different supplies and competing demand. Use four villages,
  two annual decisions per branch and a fresh native save for every offer.
* Cross three fixed civic and employment packages with six scripted price schedules.
  The first step publishes prices. During settlement, exports compete directly with
  home construction. Predict cloth received, material paid, housing built, remaining
  material and cloth, food received and the change in stratification. Inverse training
  receives the realized cloth fraction and package and reconstructs offer terms.
* Train 120 joint updates (eight roots, AdamW 0.003, norm clip 1). Freeze the encoder
  and inverse heads. For each model, collect its own offers at 25% and 65% import
  targets under all packages. Also double the cloth value or raise the material floor
  by 25% of initial stock separately. Keep all other terms unchanged.
* Compare the original predictor, 120 extra updates on repeated scripts and 120 on
  half scripts and half own offers with their paired changes. Include a matched
  independent quote bank as a control for more diverse prices. Same 36 slots per root
  per refinement step. Each starts with the original transition head, a fresh optimizer
  and the same order. Train only that head. Never fit on evaluation proposals.
* At evaluation change market types, starting stocks, civic lean magnitudes and target
  fractions. Use 20%, 50% and 80% across all packages. Score own and common forecast
  errors and the predicted effects of changing one term. Compare material costs with
  a no-export branch. Disable the rival's buying in a paired comparison.
* Count hits within ten percentage points of requested cloth as a fraction of opening
  material, with at least 0, 6 or 12 units of housing respectively. Include all 216
  queries. Compare the raw head, a unit-price reserve rule, and forward selection from
  six scripts plus the head and reserve rule. Rank by absolute cloth error plus housing
  shortfall, both in units, with stable ties. Report the best feasible count in each
  bank. The second trial applies the first trial's observed import and housing
  residuals to the remaining forecasts. Compare with two chosen up front.
* Inspect the ambiguity caused by hidden partner strategies separately. The paired
  absolute-error lower bound for a common prediction is half the absolute outcome
  difference. This diagnostic does not infer private information from root ordering.

The training-only fixture check established actual non-unit prices, both suppliers
trading and exports displacing housing before this comparison. These are constructed
market tendencies. Civic policy does not force a particular exchange price in gameplay.

## Follow-up plan after inspecting the first panel

The direct reserve rule reached the best possible first-choice hit count in the
eight-option sets. Doubling a generated price frequently did nothing. Test price
sensitivity separately with the same frozen encoders and native roots. Condition on
the high-building package. Set both reserve floors to zero, material V to 1 and both
quantity scales to 30. Vary only cloth V. Use a common diagnostic V of 2 as an optional
observed trial, then restore before applying the selected intervention. Fit on
0.2, 0.4, 0.6, 0.9, 1.3, 1.8, 2.5, 3.5, 5 and 9. Test on interleaved 0.3, 0.5,
0.75, 1.1, 1.55, 2.2, 3, 4.25 and 7. All tests use seed 83. No new actor training.

Compare public state only with the same state plus the home receipt (imports, exports,
housing built) at the diagnostic quote. This is counterfactual information available
only with a native trial. Also compare a training-set nearest neighbor using opening
stock and the same optional receipt, interpolating between prices. Fit small readouts
on the frozen encodings, unmodified observed prices and receipt inputs. Keep the same
120-step schedule. Predict delivered cloth, paid material and built housing, including
within-root changes. Evaluate mean absolute errors in levels and adjacent price effects,
including a zero-change control. Evaluate how much cloth the village forgoes by price
choice at three exchange rates between import gains and lost home output. Specifically
maximize delivered cloth plus 0.25, 1 or 2 times housing in this diagnostic only. Report
mean shortfall from best attainable value on the grid, and compare with the best
constant price per exchange rate using hindsight. Never feed the best label to a selector.
No trial cost is deducted. The comparison places a value on one prior observation.

## Paired supervision check

On the price panel the observation improved level errors but did not consistently
improve decisions. A third check uses the same data, weights at initialization, batch
order, steps and readout. Add a supervised loss for the sign of the difference between
every pair of prices at each of the three diagnostic housing weights. Drop exact ties
(absolute difference below 1e−5). Average softplus of the negative signed predicted
margin in physical units, with coefficient one. Report the same test metrics and sign
accuracy among non-ties. Also compare one fixed choice per weight learned from mean
training outcomes interpolated to the test prices. No changes to simulator or actor.
All follow-ups use the same inspected diagnostic holdout. They are exploratory.

## Findings

**Paired action supervision improved price selection given one market receipt.**
Extra practice on an actor's own offers improved its import forecasts, but that
improvement alone was unreliable for choosing offers. The effect of the training
target was larger than the differences between the three encoders. Keep all three
as controls. There is no architecture decision from this diagnostic.

### What actually competed

The home village and one rival bid for cloth from two suppliers. Both buyers can
contact both suppliers. Each supplier can reach both buyers. All four run the
simultaneous [native exchange](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Trade.cs#L876-L905)
and [agreement ordering](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Trade.cs#L974-L1008).
Trade uses standing schedules. Each party publishes in year one. The home settlement
requests up to 50 units of fixed housing in year two when staffed. A unit of
[housing](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L331-L342)
uses one housing material. All branches check accepted prices, roles, civic focus,
no automated economy, zero initial exchange and material conservation within 1e−6.

* Auto civic focus uses farmers only. Communal puts 24 residents on building in
  year two. Centralized assigns eight stewards in both years and 60 builders in
  year two. Remaining residents farm. Only two goods are exchanged. Food trade,
  made-to-order exports, migration and actual fission are disabled.
* Home starts with 12, 18, 26 or 38 materials during fitting and 14, 20, 28 or 36
  during evaluation. Cross three leans (zero or ±0.65 during fitting, zero or ±0.40
  during evaluation) with two hidden markets. Suppliers have 21 and 26 cloth in
  the abundant market, 11 and 17 in the tight market. The rival holds 22 materials
  and reserves 9 or 0 respectively. The two observations for each home are identical.
* The communal supplier offers all surplus, the centralized one protects a quarter
  in training and 35% at test. Their cloth / material marginal values change from
  1 / 2 and 3 / 1 to 1 / 1.3 and 2.5 / 1. The second supplier's quantity scale
  drops from 36 to 24. The rival buyer's cloth value drops from 6 to 4.5.
  These are bundled scripted changes, so a cultural cause cannot be isolated.
* A physical check uses six schedules at each of the three staffing levels. Of 432
  held branches, 360 exchanged goods, 108 used both suppliers and 144 included
  non-unit barter. Exports displaced housing in 153 compared with full retention
  under the same workforce. Disabling just the rival's purchasing changed home
  imports in 180 and housing output in 99. These are paired branch counts.
* For example, on the first held root, full retention yielded 14 housing. Offering
  cloth V of 0.65 with material V of 1, N of 22 and no floor bought 7.6 cloth for
  6.1 materials, leaving 7.9 housing. With V of 4 and N of 20 it bought 13.1 cloth
  for 13.7 materials, leaving 0.3 housing. Holding everything else fixed, changes
  in quote terms can therefore move real production.

### Forecasts and action selection

Values are held mean absolute errors for cloth imports on each model's own 216 base
proposals. The lower bound uses pairs of identical public observations. Own proposals
differ across networks. Compare refinements within rows. The last two columns are
common-script errors before and after own-offer training.

| Encoder | Initial | Repeat scripts | Independent quotes | Own + changes | Hidden-market bound | Common before | Common after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph | 4.16 | 4.66 | 3.85 | 3.71 | 2.43 | 3.13 | 3.08 |
| Flat | 4.73 | 4.83 | 3.97 | 3.72 | 2.53 | 3.50 | 3.08 |
| Combined | 3.81 | 4.23 | 3.89 | 3.71 | 3.12 | 3.05 | 2.92 |

All actors published both terms on every query. Native exchange occurred on 180 graph,
198 flat and 216 combined proposals. For graph proposals, doubling the cloth value
changed imports in only 30 of 216 cases. Raising the material floor changed them in 131.
The graph model after own-offer training got 29 of the 30 price-effect directions right
when imports moved. Its price-effect MAE was 1.11 over all queries. Predicting no
effect gave 0.21. A model can get the sign right while predicting far too many changes.

| Encoder | Raw proposal | Selected, initial | Selected, repeated | Selected, independent | Selected, own | Two upfront, own | Two adaptive, own |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph | 47 | 65 | 77 | 53 | 51 | 76 | 92 |
| Flat | 59 | 43 | 69 | 57 | 50 | 93 | 79 |
| Combined | 48 | 61 | 63 | 59 | 74 | 95 | 100 |

Of 216 queries per network, 120 had a feasible action among the eight alternatives.
The public first-choice ceiling was 117. For each indistinguishable pair this credits
the best single action for the two worlds together. The direct reserve rule reached
117 by protecting the larger of the housing requirement and opening stock less
requested imports, with V of 5 for cloth and 1 for material. Three more hits were
available with private information. This ceiling applies only to these candidate sets.
Even two adaptive tries under the learned forecasts fell short of the one-shot rule.

### Does a trial help on price alone?

Only 87 of 192 adjacent price changes affected the cloth delivered. One trial at
V = 2 reveals the home outcome under that specific quote. It is excluded from the
training and evaluation grids. The receipt experiment presumes access to a simulator
fork. A player would have to commit a real offer to obtain such a receipt. Public and receipt
heads have the same shape. The public condition replaces receipt inputs with zeros.

For each observed outcome let $u_w = C + w H$ for delivered cloth C and built housing H.
Regret is the gap between the highest realized $u_w$ on the nine-price grid and
the realized $u_w$ at the price chosen by predicted value. Lower is better.
These are diagnostic preferences, separate from a future posttraining reward.
The paired version retains the physical prediction task and adds the sign loss above.
For stability the readout alone was reinitialized with 79 as well as 73. The table
averages those two starts on one shared encoder fit per architecture. The final
column is a further exploratory check using weights 0.5 and 1.5 withheld from the
pair labels. It reuses the same native receipts.

| Model | Public | With trial | Paired, public | Paired + trial | Paired + trial at withheld weights |
|---|---:|---:|---:|---:|---:|
| Graph | 1.092 | 1.132 | .786 | .245 | .405 |
| Flat | 1.419 | 1.160 | .730 | .254 | .386 |
| Combined | 1.073 | 1.141 | .674 | .212 | .394 |
| Nearest training case | .477 | .404 | | | .800 (trial only) |
| Fixed training mean | .633 | .633 | | | .287 (fixed) |

The graph's paired trial regret was .293 and .197 in the two starts. Flat was .243
and .265, combined .214 and .209. These are dependent measurements. There are only
12 distinct held public states, and the comparison does not isolate graph topology
from the information available to each encoder.

The receipt reduced ordinary graph import MAE from 3.50 to 2.16 and housing MAE from
5.18 to 2.80. Adding pair labels increased those errors to 2.25 and 3.18 while
improving selections. The graph's paired trial MAE for adjacent changes in imports
was 1.81, still above 1.57 for predicting no change. The fixed training mean beat
all three paired models on the two withheld weights. A good average rank or a low
forecast error alone is therefore insufficient for this task.

**Next validation priority.** Separate useful feedback from access to a free fork.
Use prior settlements actually visible in a continuing game, including unsuccessful
offers, and compare with a deliberately stale history when a supplier changes terms.
Keep fixed-price, direct-reserve and nearest-neighbor controls. Require improvement
on withheld preferences and price changes before using this evidence to pick an
encoder. The current test fixes labor and civic packages during valuation. It gives
no evidence of autonomous workforce selection, long-run institutional advantage or
posttraining performance.

## Reproduction and evidence

Use the [trade lab setup](THREE_GRAPH_TRADE.md#reproduction), including the simulator
checkout at `0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2`. From the learner repository,
use a fresh directory for checkpoints. The market runs before the price analysis.
The latter uses the original encoders, independently of the forecast refinements.

```bash
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
dotnet build tools/CapitalProbe -c Release
probe=tools/CapitalProbe/bin/Release/net8.0/CapitalProbe.dll
lab=$(mktemp -d)
for stage in fit collect refine evaluate
do
    python -m anthropocene_rl.three_graph.market_probe "$stage" "$lab" --probe "$probe" --out "$lab/results"
done
python -m anthropocene_rl.three_graph.price_probe "$lab" --probe "$probe" --out "$lab/results"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest tests/test_market_probe.py
```

* [Native driver](../tools/CapitalProbe/MarketCases.cs) builds the four villages,
  checks submitted terms and labor, and reports home receipts. The rival's trades
  and the seller identifiers are retained for auditing only.
* [Market experiment](../src/anthropocene_rl/three_graph/market_probe.py),
  [scores](../evidence/three-graph-elder/market.json) and
  [held traces](../evidence/three-graph-elder/market.jsonl). Each line is one root.
  Consecutive pairs start with the abundant market. The common block holds 18 scripts
  ordered by package then quote, followed by the nine direct schedules. The alone
  block repeats the 18 scripts with the rival closed. Each actor has nine triplets
  (base, double cloth V, raised floor). Forecast columns follow the common block,
  that actor's triplets, then the other actors' base offers in graph, flat, combined
  order, skipping self. The seven fields follow the module's FIELDS order.
  Forecasts use stratification change while receipts record the final level.
  Each leg gives supplier player index, cloth delivered and material paid.
* [Price experiment](../src/anthropocene_rl/three_graph/price_probe.py),
  [scores](../evidence/three-graph-elder/price.json) and
  [held traces](../evidence/three-graph-elder/price.jsonl). Actual and predicted
  triples give imports, exports and housing in ascending held price order. The
  separate receipt gives the same quantities at V = 2. Training-set baselines
  interpolate linearly in V. Nearest uses Euclidean distance in raw physical
  units and averages tied neighbors. The constant baseline averages all training
  roots before interpolation. It ignores the trial. The suffix on neural model
  names is the readout initialization. Regret is computed per weight and then
  averaged. Pair accuracy pools non-tied price comparisons over the three original
  weights. Each readout is a 64-unit GELU MLP using the frozen 32-dimensional
  representation, the three receipt quantities divided by 20 or zeros, and V.
* [Tests](../tests/test_market_probe.py) recompute both reports from the checked-in
  traces. The optional native test also replays scripted and model-generated
  proposals from every held market. Full checkpoints and training banks remain
  local. No simulator source changes or PPO runs.
