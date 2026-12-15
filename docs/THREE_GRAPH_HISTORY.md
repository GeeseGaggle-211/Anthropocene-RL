# Trading history under supplier changes

## Plan

Test a real record of deliveries and failed offers against a fresh trial at the
current decision, including a surprise change to the other town's terms. All
training is supervised. The learner sees its own town, the requested import
category and its prior completed transfers. No supplier label, future observation,
contact address, hidden resource amount, or change indicator is a model feature.

Use two towns and separate food-for-wood and cloth-for-wood markets. The supplier
has productive land, food and cloth but starts without wood. Cross the buyer's
poor or productive soil, abundant or limited timber stock and rich or depleted
shallows independently. Include both possible opening supplier strategies.
At each root compare persistence against an unannounced switch to the other
strategy. Evaluate immediately and after one and two subsequent observed offers.
These are matched continuations under a fixed history policy.

Compare graph, flat and combined with the same five observations.

* Current state, with explicit flows removed. Inventories still reflect history.
* Latest completed offer alone, including zero deliveries.
* All completed offers in chronological order (three through five).
* A stale record frozen at the first three, evaluated using the history model.
* A separate trial on a restored copy with bid 2 and at most six wood available.
  This is a budgeted search comparison. It adds no information to other arms.

Use the same neural weights for current, latest, history and trial, training each
information condition equally with an explicit presence mask. Compare a training
mean by market, nearest training observations, additive ridge, no exchange, native
fallback prices and a direct reserve for tool production. Use training worlds
73 and 79, held world 83, and initializations 73 and 79. These are inspected
diagnostics. No arm selection. Each world provides 192 decisions. Keep all branches
of a world together. Evaluate both native food production and bilateral exchange.

The price head predicts outcomes for six schedules per workforce from public
commodity candidates. Rank bids within each workforce using delivered quantity
minus a charge per wood paid plus 0.25 per home farm tool made. Use charges
0.25, 0.75 and 1.5 for fitting and also test 0.5 and 1.0 without pair labels.
Measure regret against the best feasible schedule on the same branch grid.
Measure workforce choices separately at fixed bids by the total native output
from cultivation, managed animal products and fishing in the settlement turn.
Score MAE in natural units, and report the cost of choosing the wrong food mix.
These comparisons do not define a PPO reward. Training uses scaled physical
errors and within-state errors plus a pairwise ranking loss on the three
training charges. Report both directions of switch and the stable controls.

## Follow-up after the first results

In the first run the learners often chose the wrong subsistence mix, although
nearest-neighbor and ridge both identified it on these constructed cases. Add
one paired workforce signal while preserving every input, network, price loss,
seed, native transition and training step. At fixed price compare the sign of
the physical food difference for each pair of labor allocations. Use softplus
of the negative signed predicted difference divided by ten units of food, omit
ties within 1e−5 and weight the mean by 0.1 as for price pairs. Check trade
regret alongside food selection to detect interference. Keep the original
comparison even if results improve.

## Diagnostic on frozen encodings

The paired workforce target produced very different accuracies across networks.
Before considering an architecture change, test whether a linear predictor can
recover the food differences from each frozen representation. At two existing
training checkpoints (original, added workforce signal) extract the features
entering the shared state MLP and its 32 outputs. Fit centered ridge with
penalty 0.1 and training-only standardization at each level. Give the same test
to the public flat inputs. Targets are the native differences in total local food
production versus all farmers, averaged over the bid grid. The auxiliary probe
gets no explicit history. Report which shift it chooses, lost food, and contrast
MAE. It does not update any learned representation or price head.

## Out-of-schedule stress check

Freeze every training artifact. At the same final decision repeat the evaluation on
two new paths, preserving the original stable controls. In one path the change
happens a period late (one observed offer under new terms). In the other it lasts
only one period before a return to the original terms (one offer observed after
the return). Compare import MAE and bid regret on the 32 changed cases against
the original persistent change at the same date. Report all treatments. No fitting.

## What ran

The [native driver](../tools/CapitalProbe/HistoryCases.cs) uses the paired simulator
revision `0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2`. All settlements use direct
Elder plans. The driver checks accepted prices, jobs, no idle or automation and
both wood balances. It checks both food balances at stock settlement.
[Stock exchanges](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnResolver.cs#L131-L137)
precede demographic opening reserves. Using only the
[later payment field](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Trade.cs#L1150-L1167)
would miss them.

* A trading period lasts two 91-day decisions. Both towns publish, then close
  their schedules while the native market settles the standing terms. History
  comes from the [owner's trade flows](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L664-L676)
  after each period. The buyer logs its submitted marginal, delivery and payment,
  including a zero if nothing cleared. Bids alternate 3.5 and 1.3 from the start,
  with six wood available per period. The common history policy assigns twelve
  herders, six fishers and the rest farmers. It leaves carpentry until the
  evaluated intervention. Each candidate resolves from the identical save.
* The switch happens after three periods. For the ordinary panel it persists
  through evaluation. The two continuations share identical observations and
  histories at onset. There are 32 matched pairs, three decision dates and 192
  evaluation roots. Repeated workers, prices, dates and preferences are dependent.
  All checkpoints are frozen for the timing stress check.
* Both towns start at population 160. Held buyer wood stocks are 94 or 38,
  field capacities 40 or 640 and shallow-water stocks 460 or 60. The buyer has
  44 goats. The supplier starts with 2,400 food, 260 cloth, no wood and field
  capacity 640. Timber richness is an inventory endowment. This does not test
  forest regeneration or a timber extraction policy. The buyer can import
  food or cloth in separate experiments. Neither is a currency.
* The supplier values its product at 0.68 or 1.85 relative to wood at 1 in
  evaluation (0.55 or 2.15 in fitting). The buyer can close or quote 0.55, 0.95,
  1.4, 2.25 or 4.5. These are opening marginal valuations. A published exponential
  curve uses K of 1, quantity scales 38 for wood, 1,600 for food and 160 for
  cloth, and V equal to the marginal times exp(opening balance / scale).
  The supplier protects 400 food or 15 cloth. Prices are endogenous at settlement.
* Both towns assign 16 carpenters at settlement and request up to 60 farm tools
  under the [native recipe](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L331-L336).
  Actual production depends on available labor, materials and equipment. The
  supplier farms with everyone else. The buyer compares all remaining workers
  farming with diverting 24 to goat management or 24 to a named adjacent fishery.
  These are the three [Neolithic subsistence paths](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Docs/DemographyQoLContract-v1.1.md#L391).
  The test measures settlement-turn harvest and animal products, excluding
  imported food, slaughter and hunting. It compares these workforce mixes only.

## Results

**A real history helped after the supplier changed. A reversal was harder.** The
first table reports MAE of delivered quantity over the bid and workforce grid
with full history. The final column substitutes a fresh diagnostic trial at onset.
Each neural row averages two initializations. Quantities are in units of the
requested good. Pooled errors weight the two markets equally.

| Model | No switch at onset | Surprise | After one offer | After two | Trial at surprise |
|---|---:|---:|---:|---:|---:|
| Graph | 3.60 | 6.43 | 2.86 | 2.51 | 2.73 |
| Flat | 3.54 | 6.71 | 3.13 | 2.60 | 3.12 |
| Combined | 4.09 | 6.68 | 3.21 | 2.82 | 3.06 |
| Nearest | 4.73 | 4.50 | 2.55 | 2.41 | 2.64 |
| Ridge | 4.56 | 4.64 | 2.93 | 2.34 | 3.19 |
| Training mean | 4.52 | 4.66 | 4.64 | 4.54 | 4.66 |

At onset, any common forecast has a lower bound of 4.02 MAE averaged across
both members of each pair, from half their absolute difference. A new trial
has additional information. Graph error with a stale history after two offers
was 6.40. With updated history it fell to 2.51. Over both post-switch dates
the graph found tightening easier than easing (1.66 versus 3.71). The low
historical bid comes first and the high bid second, so these results mix
recency with the diagnostic value of each offer.

### Supplier timing

Each cell gives import MAE / price regret with full history at the final date.
The alternative paths have 32 changed cases each. All 32 stable controls matched
exactly. The reversal means an original supplier changed terms for one period,
then returned to its opening strategy.

| Model | Persistent | Delayed | Reversed | Trial on reversal |
|---|---:|---:|---:|---:|
| Graph | 2.51 / .262 | 2.66 / .327 | 3.67 / .688 | 2.65 / .201 |
| Flat | 2.60 / .162 | 2.79 / .246 | 3.72 / .267 | 2.97 / .153 |
| Combined | 2.82 / .214 | 2.98 / .239 | 4.02 / .427 | 2.98 / .246 |
| Nearest | 2.41 / .174 | 8.40 / 1.349 | 10.04 / 1.959 | 1.91 / .228 |
| Ridge | 2.34 / .137 | 2.11 / .096 | 1.97 / .156 | 2.66 / .178 |
| Training mean | 4.54 / .294 | 4.71 / .298 | 4.22 / .284 | 4.22 / .284 |

Nearest-neighbor error on reversal was 1.91 with the latest receipt alone.
Full history can mislead a distance-based lookup when the sequence is unfamiliar.
A trial has no cost in this diagnostic. Real play would require branching support
or the passage of time to observe a new exchange.

### Forecasts versus decisions

Price regret is the realized shortfall versus the best of six bids at the same
staffing, averaged over all three staffing levels and diagnostic charges.
For example, the graph's import MAE across the whole panel fell from 4.67
with current state to 3.58 with history and 2.78 with a fresh trial. The price
ranking improved less. A forecast can miss the quantity but choose a bid that
does business under favorable terms and fails to clear otherwise.

| Model | Current | Last | History | Stale | Trial | History at unseen charges |
|---|---:|---:|---:|---:|---:|---:|
| Graph | .372 | .468 | .329 | .337 | .202 | .488 |
| Flat | .219 | .199 | .185 | .231 | .169 | .394 |
| Combined | .506 | .370 | .244 | .257 | .251 | .425 |
| Nearest | .636 | .154 | .154 | .108 | .206 | .206 |
| Ridge | .212 | .238 | .140 | .182 | .189 | .217 |
| Training mean | .272 | .272 | .272 | .272 | .272 | .476 |

At onset the paired lower bound on first-choice regret was only .016, even
though the delivery error bound was high. Native fallback valuations cleared
zero of 576 attempts and tied abstention at 2.82 regret. This is fallback pricing
under fixed manual work. Unrestricted automation was outside this comparison. Protecting 16 wood while bidding 4.5 cleared 456 times and
scored 4.00. These external controls are compared to the same six-bid reference.

### Complementary towns

For the timber-rich, poor-soil buyer, the settlement-turn mean crop was 28.64
versus 349.26 for its partner. The table compares the largest bid to abstention
at identical labor across 72 branches per market. These are physical effects
of enabling that particular exchange.

| Market | Delivered | Wood paid | Change in buyer's closing stock of import | Extra supplier farm tools |
|---|---:|---:|---:|---:|
| Food | 18.20 | 25.01 | +18.20 | +3.44 |
| Cloth | 13.00 | 19.81 | +12.11 | +2.98 |

All those branches traded. In each market the supplier increased actual tool
production in 30 of 72 cases. Prior wood receipts already covered the tool
order in many others. The rich buyer's tool output did not decline. In a control with less
timber, selling the last available wood can leave nothing for carpentry.
In the first held market a 4.5 bid bought 29.3 food for 33.2 wood. With identical
history and an unannounced tightening, it bought 7.4 for 17.4.

### Local food allocation

Among 1,152 root and price pairs, staying with cultivation won 288, shifting
workers to herding won 288 and shifting to fishing won 576. These repeat six
bids per root. For example, in the first poor-soil market the three mixes
produced 28.6, 72.5 and 90.9 food. With depleted shallows they produced
28.6, 72.5 and 49.5. On productive soil with depleted shallows the figures
were 333.7, 322.4 and 299.4. The first figure includes only the remaining
farm workforce after assigning the same carpenters.

| Full-history model | Initial best mix | With food pairs | Mean lost food with pairs | Price regret with pairs |
|---|---:|---:|---:|---:|
| Graph | 37.0% | 25.3% | 12.01 | .201 |
| Flat | 50.9% | 95.1% | 1.13 | .166 |
| Combined | 39.1% | 51.8% | 6.22 | .197 |

Ridge and nearest each picked the best mix on 100% of cases. The small factorial
fixture has coarse ecological categories that make this a comparatively simple
classification problem. It is a warning about the neural models' local comparisons.
The graph's price regret improved while its food accuracy fell. The two objectives
need separate monitoring.

A linear predictor trained on the frozen state after paired supervision recovered
the best mix on 81.8% and 66.7% of cases for graph, 100% in both starts for flat
and 100% in both for combined. The combined network retains useful information
that the joint decision head failed to exploit. Graph representations were less
linearly informative here. This diagnostic cannot separate encoder limitations,
the choice of pooled features and undertraining. It does not justify choosing an
architecture. The next useful comparison is a separate food contrast readout
alongside the value head with the same actor information. Stress it on continuous
soil productivity, catch and herd conditions and unpredictable trade histories.

## Implementation and replay

* [History experiment](../src/anthropocene_rl/three_graph/history_probe.py) uses
  a 32-wide Elder with 64 hidden units for graph and combined. It reads public
  home, herd, ground, stock, field and both commodity candidate embeddings and the
  first three Elder score channels for both commodities. A shared categorical
  trade head predicts six physical quantities for each bid and staffing option.
  Flat uses log-transformed public fields including soil, fish, herd and stocks.
  The 32-dimensional representation is concatenated with a masked, chronological
  sequence and a staffing indicator. The network ranks actual, natively resolved
  schedules. It does not roll out continuous price sampling, a recurrent policy
  or a hidden supplier model. Only the common history policy advances time.
* The active branch set is enumerated before learning. Each network gets the
  same 192 AdamW updates at .003 with 16 roots, gradient norm clipped at 1.
  The training mean is by import category. Nearest averages ties among same-good
  training cases by Euclidean distance in the flat inputs plus supplied record.
  Ridge fits the outcome grid with penalty .1. Stale uses the history mapping
  with the first three observations held constant. A trial uses just the new
  offer, with a separate trial flag. It also uses the history staffing mix.
* [Scores](../evidence/three-graph-elder/history.json),
  [native outcomes](../evidence/three-graph-elder/history.jsonl),
  [forecasts](../evidence/three-graph-elder/history.npz),
  [timing checks](../evidence/three-graph-elder/history-switch.json) and
  [linear readout results](../evidence/three-graph-elder/history-readout.json)
  are held diagnostics. Each NPZ key maps to float32 predictions indexed by
  JSONL row, information mode (current, latest, history, trial, stale), labor
  (farm, shift to goats, shift to fish), bid and field (delivered, paid, tools,
  crop, animal products, fish). Use NumPy with allow_pickle=False. Food in the
  model name indicates paired workforce training. JSONL actions are labor-major,
  then bid. Controls are labor-major, then native and reserve. Commodity codes
  3 and 0 mean food and cloth. The supplier strategy and physical counterfactuals
  in these rows are audit fields. Only the owner receipt pair from the trial
  is used in the trial condition. The primary timing table uses the original
  price-paired models. The food-paired models are also scored on timing.
* [Readout analysis](../src/anthropocene_rl/three_graph/history_readout.py)
  and [tests](../tests/test_history_probe.py) include price and food scoring,
  blind twins, stale and trial separation, material balances, native replay
  and recomputation of the reports. The 192 held rows share one evaluation
  world seed. The two learner starts provide limited stability information.
  These are exploratory local diagnostics and no PPO training was performed.

Use the [existing setup](THREE_GRAPH_TRADE.md#reproduction) with the simulator in
a sibling Decision directory. From the learner repository run in a fresh directory.

```bash
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
dotnet build tools/CapitalProbe -c Release
probe=tools/CapitalProbe/bin/Release/net8.0/CapitalProbe.dll
lab=$(mktemp -d)
for seed in 73 79 83
do
    dotnet "$probe" --history "$seed" > "$lab/$seed.jsonl"
done
for timing in delay reverse
do
    dotnet "$probe" "--history-$timing" 83 > "$lab/$timing.jsonl"
done
for stage in fit food evaluate stress
do
    python -m anthropocene_rl.three_graph.history_probe "$stage" "$lab" --out "$lab/results"
done
python -m anthropocene_rl.three_graph.history_readout "$lab" --out "$lab/results"
ANTHROPOCENE_CAPITAL_PROBE="$probe" RUN_HISTORY_REPLAY=1 python -m pytest tests/test_history_probe.py
```
