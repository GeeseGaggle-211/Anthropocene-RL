# Opportunity cost and the available game economy

## Questions and decision rules recorded before fitting

1. On the previous, deliberately structured [two-town panel](THREE_GRAPH_HISTORY.md),
   is the same information usable through a dedicated contrast head? Keep exactly
   the same grid, batch order, seeds, conditioning and 192 updates. Compare a
   detached readout trained alongside the original shared forecast with an
   auxiliary loss allowed to update the common encoder. Preserve the original
   absolute and pair-trained controls and linear recovery test. Demand a trade
   check even when food choices improve.
2. Do savings survive continuous environmental variation, changed bid levels,
   mixed allocations, irregular menus, different equipment, other professions
   and new combinations of technologies? Compare graph-only, flat MLP and
   combined on identical native branches with mean, nearest, regularized linear,
   simple direct strategies and an unrestricted native comparator. Score physical
   errors, choice regret and ties. Score local food and trade separately, plus
   explicit examples of preferences over outputs. These are diagnostics, with
   no terminal utility or policy reward implied.
3. How much of the available game actually enters the test? Audit support,
   submission, acceptance and positive execution separately. Include technology
   acquisition and use, mobile decisions and other legal orders where available.
   Hold many decisions from one world together. Do not train on hidden demand,
   actual delivery, solver outcomes, future candidate support, native recommendations,
   seed, village identifiers, branch identity or ordering. Test fresh interactions,
   unseen compositions and multiple decisions with policy-induced histories.
4. Separate three explanations for mistakes. Compare recovery from raw public
   features, recoverability from learned states and choices using the shared and
   dedicated readouts. Check irreducible uncertainty using identical public states
   with different supplier behavior. Compare the benefit of a small budget of
   actual branches against unaided forecasts. Check cases of near indifference
   separately from expensive errors.

The local machine is restricted to diagnostic work. Use worlds 73 and 79 for
learning, 83 for inspection and paired optimizer initializations 73 and 79.
No confirmation worlds, readiness claims, hyperparameter selection, cloud work,
production policy updates, posttraining or new gameplay. Inspect every declared
comparison. Treatments test distinct causes of error. Treat repeated decisions
and related branches as dependent observations. Even perfect results on one
world cannot establish a general architecture ranking.

A reason to escalate would be a persistent material failure to recover action
differences from the available public information across several distinct settings
after controlling for readout, information, capacity and simple alternatives.
A win confined to a template, a single initialization, a near-tie, a hidden
supplier switch or a batch of correlated branches does not meet that threshold.

## Scope

The direct-control target is [simulator #70](https://github.com/GeeseGaggle-211/Anthropocene/pull/70)
at `0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2`. Sailing is a registry name on
that branch. [Simulator #69](https://github.com/GeeseGaggle-211/Anthropocene/pull/69)
has different mechanics and a different interface. Keep different engines
and saves separate. Sample from the legal space. Exhaustive enumeration of
continuous joint plans is impossible.

## Richer two-town design

Use 640 simulated starts in each fitting stream and 224 in each of three
inspection streams. Draw one resolution per complete economic proposal from
the same saved decision, with an identical mixed continuation rule for a
second turn so that published prices can settle. The controls are explicit
direct allocations. Interleave a matched four-way shift to cultivation, herding,
resident fishing or gathering at each of three bids with random bundles of
specialists, extraction, construction, expeditions, animal management, land use,
civic decisions and trade. The menu is fixed before resolution. Compare the
four-way contrast at fixed price, price at fixed staff, the unstructured
sub-menu alone and all options together. Score the automatic planner separately
because it can choose a different plan and native player zero has a price
exemption. Include the high and low supplier alternatives on one quarter of
inspection states, with *identical* actor information.

* **Mix** varies population, land potential and intensity within and across
  villages, public inventory, equipment, prior work, herd size and species,
  fish stock, lake versus shallows, practice near and far from mastery,
  past exchange and the current partner. No opening state has all three
  of Dairying, Netmaking and Fish Weirs.
* **Fusion** starts with all three, other advanced skills, a river-mouth
  lake, bigger labor interventions, more competing projects and higher bids.
* **Frontier** changes population and turn length outside fitting ranges,
  with poor soils and constrained equipment. It shares the wider action
  ranges with Fusion. These are compound distribution shifts. Follow up
  with paired interventions before attributing a difference to technology.

Use eight passes of AdamW at 0.003 on batches of 16 decisions for the main
comparison, following the earlier experiment. Use one forecast of outcomes
per plan and separate heads for within-decision differences. Test detached
and joint gradients. Keep the flat, graph and combined baselines paired,
with all activations and normalization fitted on training views only.
Primary choices use local non-slaughter food production and the earlier
exchange diagnostic. Distinguish inventory, herd depletion, technology
and project delivery from those short-term diagnostics.

Use the following additional controls for irregular plans. Grouped training
means condition on market, largest food crew and bid bucket. A local regressor
averages the closest request in each of eight nearby observed villages.
Compare additive ridge against explicit products of public quantities with
the corresponding controls. Include an Extra Trees regressor as a flexible
non-neural comparator, with fixed leaf size and training data. No forecast
uses the native planner as an input.

## Matched skill and capital tests

Freeze the mixed economy predictors above. Use fresh seed-83 starts from
a separate stream. For each of 96 initial states, keep the geography, other
player, area, animal stock, prices, crew transfers and 12 requested programs
fixed. Cross the opening availability of Dairying, Netmaking, an operating
weir and Plough in all 16 combinations. The main cross has cattle,
fishing and farming tools. Compare separately with no fishing gear, no
animals, no farming gear, and with the Fish Weirs recipe unavailable. Test
that an unlock alone does not cause instant harvest. Rebind each actual
order against its own public catalog, checking native acceptance before
using any results. A built weir is a pre-existing asset at a suitable
site, not a free action. These starts are interventions on the opening
state, not a claim about the probability of acquiring an asset.

For each intervention, measure changes in production and in the relative
value of changing jobs at fixed bid. In particular, contrast transfers to
herders with and without Dairying, shifts to farming with and without
Plough and transfers to fishers with and without each fishing complement.
Measure the change in that contrast to cancel the arbitrary level
of each estimated cost curve. Include the zero
interaction predictor. Report the number of cases with a changed ranking
and the size of a missed opportunity. The matched counterfactuals test
whether the predictions change in the right direction and by the right
amount when the skill becomes available.

## Prospective repeated decisions

Follow the frozen forecasts through five live publication and settlement
periods on 48 fresh openings. Duplicate each opening. One supplier keeps
its ask throughout. The other changes from cheap to dear or dear to cheap
at the third period. Staff, prices, assets, previous orders and receipts
become the next inputs, so later observations can differ by policy. Only
one program becomes physical history. Compare the first two bids and the
first decision facing the hidden change across twins. They must agree.

Present four staff transfers and four new mixed specialist plans at each
of three price levels. Rank the eight programs by forecast mean local
production over their three bids, then choose among the three bids by
the exchange diagnostic at a charge of 0.75 per timber. Keep supply and
demand outcomes separate. This is a controlled test of how forecasts
drive repeated choices, with no posttraining objective implied. Measure
actual opportunity loss by resolving the two other bids on the frozen
world at the chosen staffing. Audit all crews at the chosen price for
one eighth of openings. Never return this comparison to a live model.
Include specialist and static controls, the shared and jointly learned
cost heads of all three models, the five simple estimators and the
automatic native economy. Compare with a history-free input as an
ablation. Use an independent draw for each time step, held fixed across
the two supplier paths and policies before conditioning on eligibility.

## What the readouts measure

For a decision \(s\), let \(A_s\) be its pre-resolution menu and \(Y(s,a)\)
the vector of physical measurements returned by the simulator. The
centering operator within one menu is

\[
D_s z(a)=z(a)-|A_s|^{-1}\sum_{b\in A_s} z(b).
\]

One network predicts absolute outcomes \(F\). Its loss includes both the
normalized level error and its centered error. Five additional heads predict
25 quantities or contrasts \(M\), grouped by food, exchange, balances,
economic work and knowledge. For these heads minimize

\[
L_M = \mathbb{E}_s \frac1{|A_s|} \sum_a
\left\| D_s\,(M(s,a)-g(Y(s,a)))/\sigma_D \right\|^2,
\]

where \(g\) maps outcomes to the reporting units. Scale each coordinate
by its training RMS deviation about the menu mean, floored at 0.01. Fit
all transforms on training worlds only. Each decision has equal weight.
The inference function for a proposal consumes its own controls and the
common frozen observation. It has no access to the alternative offers or
their average result. A contrast score may contain an arbitrary additive
constant at each state. Only differences have a physical interpretation.
Never report the level of a contrast as an estimate of future stock.

| Report key | What is scored | What updates the common features |
|---|---|---|
| shared | Ordinary forecast | Level and within-decision errors |
| detached | Dedicated relative value | Same ordinary errors, stop gradient from the extra heads |
| aux | Ordinary forecast after joint fitting | Both objectives |
| joint | Dedicated relative value after joint fitting | Both objectives |

All models see the public request in physical coordinates, including
the price, reserve, ordered work, fractions, extraction and current labor.
The mixed-town graph uses the actual Elder context and shared candidate
scores, with a learnable projection for the chosen target, its first three
score channels and the requested amount. This is a test of graph **state**
encoding with a common action vector. The graph on [generated
worlds](THREE_GRAPH_LANDSCAPE.md) also removes that flat action vector.
The graph, flat and combined models have 461,447, 131,404 and 478,215
parameters here. They are compute-unequal diagnostics. Ranking an external
menu does not demonstrate an ability to generate the winning program.

A proposal's regret is the attainable maximum minus the realized quantity
of its selected option. The primary mixed-menu quantity is the sum of
native terrestrial production, managed animal products and resident fish
across the two turns. It excludes slaughter, wild hunting, incoming trade
and separately reported incidental forage, marine and lake food. This
choice isolates a production tradeoff but can miss the value of gathering.
The generated-world test includes all production. At fixed staff, score
the price schedules by

\[
B_\lambda = \text{observed imports} - \lambda\,\text{wood paid}
                  + 0.25\,\text{farm tools made}.
\]

Use the three earlier accounting rates 0.25, 0.75 and 1.5, with 0.5 and
1.0 as additional sensitivities. The multi-output fit needs no exchange
rate in its loss. The quantities of food, cloth and other imported goods
are distinct. This illustrative valuation across markets has no calibration
to social utility. A low price regret can coexist with a
large physical error on the expected imports.

## Results

### Controlled historical replication

Each entry is the average of the two initializations, using the historical
input treatment and the original 192 held examples. Three allocations
compete at six bid levels. The additional heads see the same encoded state.
The price head also sees the earlier offers. The detached fits reproduced
every original shared weight exactly. A linear probe on the same frozen
features is reported in [the preceding experiment](THREE_GRAPH_HISTORY.md).

| Predictor | Best food allocation | Missed food | Bid regret |
|---|---:|---:|---:|
| Mean | 25.0% | 11.99 | 0.272 |
| Nearest | 100% | 0 | 0.154 |
| Ridge | 100% | 0 | 0.140 |
| Graph shared | 37.0% | 13.08 | 0.329 |
| Graph detached | 25.4% | 12.04 | 0.338 |
| Graph joint | 50.0% | 10.87 | 0.479 |
| Flat shared | 50.9% | 10.44 | 0.185 |
| Flat detached | 98.4% | 0.16 | 0.222 |
| Flat joint | 99.0% | 0.09 | 0.211 |
| Combined shared | 39.1% | 12.62 | 0.244 |
| Combined detached | 49.9% | 6.88 | 0.417 |
| Combined joint | 62.5% | 6.80 | 0.338 |

The detached flat head isolates recoverable information that the shared
forecast left unused. The graph has a more serious representation or
learning problem here. All three paid more bid regret with the dedicated
joint readout on this small grid. The shared forecast from the same joint
graph fit scored 0.229 on bids. The choice of readout matters per target.

### Irregular towns

There are 28,794 fitting plans. The three held panels contain 5,081,
6,960 and 6,981 plans in 224 menus each, plus separately resolved supplier
twins. This table uses **only the irregular sub-menu**. It excludes the
controlled labor grid. Lower regret is better. Three-check regret uses
the true best of three nominated programs after native verification,
with no foresight supplied to a learned scorer.

| Model | Mix | Fusion | Frontier | Three checks on Fusion |
|---|---:|---:|---:|---:|
| Uniform random | 89.61 | 112.99 | 96.12 | 62.12 |
| Group mean | 86.25 | 105.69 | 90.17 | 53.47 |
| Nearest | 82.22 | 94.90 | 78.25 | 46.67 |
| Additive ridge | 50.48 | 69.76 | 53.47 | 26.01 |
| Ridge with public interactions | 16.65 | 27.12 | 25.06 | 8.53 |
| Extra Trees | 41.28 | 66.51 | 49.53 | 33.99 |
| Graph shared | 89.33 | 113.70 | 93.58 | 60.22 |
| Graph detached | 60.03 | 76.49 | 68.79 | 37.99 |
| Graph aux | 69.67 | 88.67 | 77.27 | 42.09 |
| Graph joint | 40.51 | 56.48 | 37.43 | 22.62 |
| Flat shared | 67.75 | 77.73 | 74.63 | 36.73 |
| Flat detached | 39.58 | 56.12 | 42.03 | 20.43 |
| Flat aux | 48.68 | 61.34 | 55.53 | 24.70 |
| Flat joint | 20.10 | 33.23 | 23.66 | 9.83 |
| Combined shared | 74.39 | 93.72 | 75.26 | 41.43 |
| Combined detached | 35.77 | 61.47 | 44.15 | 18.06 |
| Combined aux | 47.15 | 63.23 | 58.67 | 26.75 |
| Combined joint | 18.47 | 30.52 | 26.66 | 9.70 |

The supervision helped even when gradients stopped at the common encoder.
The joint representation improved the ordinary output too. Gains survived
the larger menus, but the graph still made expensive mistakes. On Fusion,
40% of graph joint choices missed over 50 food, against 21% for flat,
20% for combined and 20% for interaction ridge. The 90th-percentile gaps
were 139.75, 93.31, 75.34 and 84.83.

Paired scenario resampling on Fusion gave a combined minus flat difference
of −2.71 with a central 95% resampling range [−7.44, 1.54]. Combined minus
interaction ridge was +3.40 [−2.44, 9.12]. Both comparisons also spanned
zero on Mix and Frontier. Draw 2,000 resamples of whole menus and average
losses over initializations before resampling. The ranges describe sensitivity
to these constructed scenarios. They cannot measure uncertainty over world
seeds. Per-initialization losses and raw root-wise gaps accompany the tables.

| Price regret at fixed staff | Mix | Fusion | Frontier |
|---|---:|---:|---:|
| Always closed | 1.90 | 1.81 | 0.70 |
| Always low | 1.38 | 1.46 | 0.56 |
| Always high | 1.64 | 3.40 | 1.53 |
| Interaction ridge | 0.137 | 0.254 | 0.140 |
| Extra Trees | 0.138 | 0.423 | 0.221 |
| Graph shared → joint | 0.200 → 0.153 | 0.645 → 0.324 | 0.315 → 0.113 |
| Flat shared → joint | 0.205 → 0.175 | 0.655 → 0.357 | 0.320 → 0.149 |
| Combined shared → joint | 0.196 → 0.149 | 0.649 → 0.357 | 0.317 → 0.158 |

The graph's Frontier import contrast error was 1.68 units, compared with
2.70 for flat and 2.02 for combined. This advantage is worth testing in
a broader set of live suppliers. A switch invisible at decision time sets
a floor even for a perfect public policy. In 56 paired decisions per panel,
39.4%, 41.5% and 30.2% of programs changed actual imports when the
unobserved terms changed. Let \(b_1,b_2\) be the bid values under those two
terms. Equal prior probability implies a minimum gap of
\((\max b_1 + \max b_2 - \max (b_1+b_2))/2\). Average it over jobs,
rates and paired openings. The floors were 0.048, 0.061 and 0.071.
These bounds apply to the paired subset only.

**Native comparison.** On Fusion the native two-turn economy made 429.35
local food by this definition. The best program across the full offered
menu made 630.36. The graph, flat and combined joint choices made 568.60,
600.47 and 604.78. But the native economy also took 837.46 food through
slaughter on average. It gained 769.09 in food inventory. These figures
use the [ordinary trading slot](THREE_GRAPH_PARTICIPATION.md), with
deliveries in 25 of 224 openings. The original reserved slot had
429.12 local food, a 767.92 increase in inventory and no deliveries.
Every direct outcome on all three panels matched after reassignment.
A gain in non-slaughter
production establishes neither higher total utility nor a stronger free
policy. The [generated maps](THREE_GRAPH_LANDSCAPE.md) expose the resulting
difference between short-run harvest and population outcomes.

### What was exercised

The fitting menus requested all 14 professions, all 20 production outputs,
ten independently priced curves, six livestock species and all three
extraction and expedition materials. Animal Fabric and Cloth share a price
curve. Each market isolates timber against one good. The generated programs
can publish multiple goods simultaneously. Native preparation and the
receipts check staff, idle labor, prices, ordered production and other
policies. The focal town never hands staffing to the automatic planner in
these manual branches. The peer and the continuation follow fixed rules.

| Positive native events per proposed two-turn program | Fit | Mix | Fusion | Frontier |
|---|---:|---:|---:|---:|
| Learned Dairying | 2,306 | 441 | 0 | 451 |
| Learned Netmaking | 412 | 69 | 0 | 201 |
| Learned Fish Weirs | 1,503 | 305 | 0 | 337 |
| Weir construction output | 205 | 27 | 437 | 50 |
| Bought animals | 2,460 | 400 | 748 | 628 |
| Sold animals | 728 | 127 | 271 | 315 |
| Animal traction | 2,021 | 346 | 1,560 | 669 |
| Expedition delivery | 4,390 | 784 | 1,387 | 1,281 |
| Positive imports | 7,562 | 1,258 | 1,768 | 1,373 |

Counts are across alternative histories. A village in several such rows
does not acquire several technologies at once. Fusion started with all
three technologies. The fixtures did not unlock Pottery or Kiln Firing
during the two-turn horizon. Generated settlements did master both.
Equipment requests, positive production and new knowledge are different
measures. Traction needs cattle, eligible land, tools, Plough and
permission when the contract settles. The continuation keeps the
decision's traction consent. The laboratory deliberately disabled actual
migration and fission for its two-town comparison. Both happen in the map
test. No claim is made that the entire continuous action space has been
enumerated.

### Frozen models on matched technology changes

Use the same bid for both crew choices. Let \(g_1\) be the extra local food
from assigning workers to the focal job instead of the reference job with
the technology present. Let \(g_0\) be that difference without it. Score
\(g_1-g_0\). This cancels the arbitrary level of a relative-value prediction
and asks exactly what the technology is worth for that staffing decision.
The reference job is farming, except when the focal job is farming, where
it is herding. Count changes of the best job only when carrying the best
job in either direction loses production in the other world. Each primary
row has 2,304 comparisons, clustered in 96 physical openings.

| Changed condition | Changed best job | Zero-change MAE | Interaction ridge | Graph joint | Flat joint | Combined joint |
|---|---:|---:|---:|---:|---:|---:|
| Dairying | 264 | 27.49 | 13.61 | 27.40 | 19.28 | 15.78 |
| Netmaking | 93 | 49.08 | 56.60 | 49.09 | 54.85 | 52.97 |
| Operating weir | 111 | 72.07 | 72.07 | 72.14 | 72.07 | 72.08 |
| Plough | 51 | 8.71 | 9.11 | 8.73 | 10.67 | 10.03 |

Removing gear, animals, farm tools or the structure gave zero actual effect
in all 288 respective control comparisons for each row. Some predictors
hallucinated a gain there. Interaction ridge missed by 30.62 for Dairying
without animals. Graph joint missed by just 0.12, but it also largely
ignored Dairying when animals were present. Both tests are necessary.

The operating weir effect could not be learned from variation in the
original opening assets. There were no installed weirs at those fit
openings. The original flat summary omitted the facility outright.
The graph received the public facility as a new node at inspection.
[Matched transfer](THREE_GRAPH_TRANSFER.md) addresses both problems.

## Repeated supplier switches under the models' own actions

The policies made 14,400 live choices in 2,880 trajectories, grouped into
48 physical openings. At each decision the actual choice also generated
a pair of price counterfactuals, except for the native planner. Crew
comparisons cover six openings, sampled by the original index every
eight rows. Those six are all food markets with high starting prices
because both import type and starting price cycle with the index.
The policy saw no underperformance flags, counterfactual prices or
alternative deliveries.

| Choice rule | Local food | Bid loss | Crew loss on six | Ending people | Ending animals | Slaughter food | Delivery rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native automation, ordinary slot | 425.3 | — | — | 179.0 | 24.4 | 313.6 | 15.4% |
| Native automation, original reserved slot | 425.2 | — | — | 179.0 | 24.4 | 313.6 | 0% |
| Random | 416.6 | .600 | 73.9 | 168.8 | 33.4 | 107.5 | 24% |
| Shift to fishing and high bid | 441.0 | 1.041 | 51.2 | 168.7 | 38.9 | 0 | 30% |
| Training mean | 406.4 | .276 | 94.6 | 166.8 | 38.9 | 0 | 18% |
| Nearest | 438.4 | .876 | 66.6 | 169.6 | 32.4 | 161.9 | 24% |
| Ridge | 453.4 | .271 | 48.5 | 168.9 | 36.6 | 56.3 | 16% |
| Interaction ridge | 501.5 | .292 | 7.6 | 169.3 | 37.5 | 41.5 | 18% |
| Extra Trees | 492.4 | .605 | 13.9 | 169.3 | 38.7 | 0 | 24% |
| Graph shared | 436.6 | .833 | 116.2 | 168.9 | 35.3 | 70.7 | 33% |
| Graph joint | 463.7 | .374 | 34.1 | 169.0 | 36.9 | 41.8 | 21% |
| Flat shared | 453.4 | .999 | 55.9 | 169.1 | 34.9 | 100.0 | 37% |
| Flat joint | 499.9 | .506 | 17.2 | 169.6 | 37.0 | 48.0 | 14% |
| Combined shared | 443.9 | .961 | 58.6 | 169.9 | 34.2 | 137.9 | 38% |
| Combined joint | 504.5 | .450 | 20.4 | 169.0 | 36.6 | 61.6 | 17% |

Food, slaughter, delivery and losses are per two-turn period. Bid loss
uses all periods on stable and switching paths. It compares the three
bids at each policy's chosen staff in its own resulting world. Crew loss fixes the
chosen bid and compares eight actual allocations. The native comparator
preserves its own bids and herd liquidation strategy. The ordinary
slot row comes from a [separate replay](THREE_GRAPH_PARTICIPATION.md)
of all 480 automatic decisions. The original archive retains the reserved
slot. Both reached the largest mean final population. Higher output on the
narrow local-food measure did not establish better survival.

The switch occurred at publication three. In every opening all 30 rules
saw identical histories and made identical choices up to and including
that decision. For the next two decisions the fraction of switched
versus stable twins with a different bid was 5.2% then 8.3% for graph,
5.2% then 5.2% for flat and 4.2% then 10.4% for combined joint. The two
policies also faced different inventories by then. This is a small
amount of adaptation and does not show accurate supplier inference.

Removing the explicit history of offers and deliveries from the joint
models yielded respective bid losses .374, .499 and .447. Stocks,
conditions and the latest native flow records still reflect the past.
The same comparison cannot answer whether a recurrent policy could
learn more. The high delivery rate of the shared forecasts also came at
a higher opportunity cost in wood. Agreement with a successful trade
alone would have obscured that failure.

[Rolling traces and summaries](../evidence/three-graph-elder/opportunity/rolling.json)
retain both initializations and separate market summaries. For paired
recalculation use the same-stem NumPy archive with pickle disabled.
The live loop and observations are in
[RollingMarket.cs](../tools/CapitalProbe/RollingMarket.cs) and
[rolling_market.py](../src/anthropocene_rl/three_graph/rolling_market.py).
The primary simulator accounting is in
[GenerationalEconomy.cs lines 1776–1792](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L1776-L1792).

## Reproduction

Use a sibling Decision checkout of the simulator commit above, .NET 8
and a clean scratch directory. Use the learner's training, diagnostics
and dev extras. Versions here were Python 3.12, CPU Torch 2.14.1, NumPy
2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Many commands create files
exclusively. Keep the scratch directories for subsequent experiments.
The operation below does not write into the published evidence.

```bash
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
dotnet build tools/CapitalProbe -c Release
probe=tools/CapitalProbe/bin/Release/net8.0/CapitalProbe.dll
tg=anthropocene_rl.three_graph
lab=$(mktemp -d)
out="$lab/evidence"
mkdir -p "$lab/history" "$out"
for s in 73 79 83
do
    dotnet "$probe" --history "$s" > "$lab/history/$s.jsonl"
done
python -m "$tg.history_probe" fit "$lab/history"
python -m "$tg.history_probe" food "$lab/history"
for stage in fit evaluate
do
    python -m "$tg.opportunity_readout" "$stage" "$lab/history" "$lab/structured" --out "$out"
done
for s in 73 79
do
    dotnet "$probe" --opportunity "$s" mix 640 > "$lab/$s-mix.jsonl"
done
for panel in mix fusion frontier
do
    dotnet "$probe" --opportunity 83 "$panel" 224 > "$lab/83-$panel.jsonl"
done
for s in 73 79
do
    python -m "$tg.opportunity_probe" "$lab" --seed "$s"
done
for stage in controls evaluate report
do
    python -m "$tg.opportunity_report" "$stage" "$lab" --out "$out"
done
dotnet "$probe" --skill-pairs 96 > "$lab/skills.jsonl"
python -m "$tg.skill_pairs" "$lab" --out "$out"
python -m "$tg.rolling_market" "$lab" --probe "$probe"
python -m "$tg.rolling_market" "$lab" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" RUN_OPPORTUNITY_REPLAY=1 \
    python -m pytest tests/test_opportunity_probe.py tests/test_rolling_market.py
```

See also the [procedural worlds](THREE_GRAPH_LANDSCAPE.md),
[direct policy](THREE_GRAPH_PROPOSALS.md),
[technology effects](THREE_GRAPH_TRANSFER.md),
[fishing evidence](THREE_GRAPH_GROUND_MEMORY.md) and
[project delivery](THREE_GRAPH_SUPPLIES.md).
