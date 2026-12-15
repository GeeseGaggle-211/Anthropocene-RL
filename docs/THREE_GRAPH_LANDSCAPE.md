# Opportunity costs on generated worlds

## Design before collection

Use the paired simulator's AnnualLandFoodOpeningConfig with smooth calendar,
contact, cooperation, trade, livestock, seasonal pastures, claims, irrigation,
fishing, weirs, kilns, expeditions, immigration and fission. Keep the reference
host's 96 × 48 map and separation nine. Start with 16 players. Let native
policies generate the intervening history. Inspect the opening and 3, 7, 11,
18, 28, 42 and 62 completed turns. Rotate through up to ten living resident
owners per inspection independently of their buildings, available decisions,
labor, or next outcomes. Each inquiry restores the save for one manual owner
and leaves all other orders native. Standardize the next decision on an explicit automatic economy
order in eligible focal settlements, including daughters. Both manual and
native first actions receive this continuation. Preserve existing standing
prices at the handshake. See the protocol corrections below. Include daughters in parent outcomes for this comparison.

Fit on Continents and Pangaea for 73 and 79. Inspect both shapes and previously
unseen Archipelagos on 83. These are correlated observations of seven worlds.
Compare two initialized replicas for each of the three neural architectures
with regularized linear models, nearest, training averages and a tree ensemble.
Measure selection of available programs on the same decision. Compare against
the actual native continuation separately. Include all menus that can be scored,
report ties and show costs on decisive menus. Report by time and map.

Generate diverse programs with the existing conditional actor decoder.
Change proposal priors to favor different jobs, capital and materials,
maintaining staff, movement and dispatch. Include all legal roles and
reachable targets, the full price heads, ordinary orders and policy choices.
Cycle hunter priorities, including explicit abstention and opportunistic
harvest. Use a fixed keyed draw per proposal. Eliminate byte-identical
requests before settlement. No acceptance-dependent retry. Track action
coverage separately from discovery, execution and positive return.

The primary comparison is physical food received per unit of opening
consumption demand over the same duration. Also inspect demand coverage,
population, mortality, harvest, production labor, innovation, bilateral trade, civic
and fission effects. Report the conflict between short-run production and
herd liquidation. No combined return is a policy reward. Keep comparisons on
the same owner, opening world and continuation. No policy or architecture
selection.

## Protocol corrections

* The first pilot failed on Continents 73 after eight turns at owner 9. The
  learner could sample a fourth resident fishing site, which the simulator
  rejects. Stop sampling after three without an extra draw. The first site
  can still be any known eligible site. Test exact replay and support sizes.
* A trial using the ordinary native planner as the second decision encountered
  a stale seasonal-pasture destination after a valid first action. Examples
  include Pangaea 73 at 11 completed turns, owner 12, program 2, and Continents 83
  at 18, owner 6, program 1. The exception was in the subsequent automatic
  intent validation. Do not filter these programs or relabel the failure as
  starvation. Restart all panels. Give each eligible focal economic camp an
  explicit automatic economy order at the follow-up, reset its settings in the
  new order and retain the ordinary policy and party orders. This precludes a
  second move or dispatch there. Other players remain native. The opening
  pasture, livestock and price commitments still settle under native rules.
  Record first-turn outcomes separately. No simulator code changed.
* Retain all generated activity and policy controls. Use distinct direct
  branches for the original shared output with detached cost training, a joint
  readout with gradients through the common representation, and a joint
  readout with explicit multiplicative state and request factors. Compare
  graph and combined with the existing cross-graph bridges disabled.
  Fit all models for eight passes of the same root batches. No checkpoint
  selection or early stopping. Report both initialization seeds.

## Measured results on the direct engine

Use simulator [#70 at 0f021ff](https://github.com/GeeseGaggle-211/Anthropocene/commit/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2).
The fit covered 320 owner decisions and 3,816 programs. The 240 inspection
decisions had 51,129 entities, 69,299 relationships and 22,122 candidate
rows. After removing duplicates there were 2,861 complete programs, ten
to twelve per decision. All 240 decisions had a measurable food difference.
Other owners use identical opening orders in every alternative.

The primary quantity is the focal lineage's food received divided by
opening population times the public consumption rate, rescaled by
actual duration over the scheduled opening turn. Count births, deaths,
food and service in the resolving camp and include the daughter at
closure and thereafter. Population includes linked parties. These are
ratios averaged over decisions. A score of 1.3 means receipts equal
130% of baseline need. It does not ensure that enough was consumed.

[Native accounting](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L1776-L1792)
includes terrestrial gathering, cultivation, aquatic gathering, hunting,
resident fishing, animal products, slaughter and foraging, less harvest
overflow. Incoming exchange is separate. Shortfall is the sum of
positive differences between required and consumed food divided by
total required food. Extra deliveries can be unrelated to food.

| Decision method | Food | Loss vs best offered | Loss with 3 resolutions | Higher than native | People / initial | Shortfall |
|---|---:|---:|---:|---:|---:|---:|
| Native | 1.296 | — | — | — | 1.317 | .190 |
| Uniform | .984 | .414 | .184 | — | — | — |
| Training mean | 1.177 | .221 | .057 | 33% | — | — |
| Nearest | 1.279 | .119 | .043 | 45% | — | — |
| Ridge | 1.299 | .099 | .031 | 41% | — | — |
| Interaction ridge | 1.299 | .099 | .029 | 40% | — | — |
| Extra Trees | 1.323 | .075 | .023 | 48% | 1.297 | .222 |
| Graph shared | 1.310 | .088 | .028 | 46% | — | — |
| Graph detached | 1.311 | .087 | .031 | 47% | — | — |
| Graph joint | 1.299 | .099 | .036 | 43% | 1.284 | .229 |
| Flat shared | 1.319 | .079 | .024 | 42% | — | — |
| Flat detached | 1.316 | .083 | .024 | 43% | — | — |
| Flat joint | 1.320 | .078 | .028 | 42% | 1.291 | .227 |
| Combined shared | 1.310 | .088 | .029 | 42% | — | — |
| Combined detached | 1.317 | .081 | .023 | 45% | — | — |
| Combined joint | 1.314 | .084 | .029 | 41% | 1.285 | .229 |
| Best in original menu | 1.398 | 0 | — | 62% | — | — |

The three-resolution column uses the actual best of the model's top
three distinct programs, an oracle check that costs three native
simulations. Uniform uses exact sampling without replacement. All other
food and physical outcomes in the table follow the model's first choice.
See [results and replica detail](../evidence/three-graph-elder/opportunity/world.json)
for secondary metrics, per-target active menus, the auxiliary shared
head in each joint run and the withheld controls.

The graph's centered food MAE fell from .166 on its shared head to .133
on the joint head while the choice got worse. The joint head lost .099
with bridges and .088 without them. Combined lost .084 with and .089
without. Multiplicative interactions yielded .109, .090 and .086 for
graph, flat and combined. No clear graph advantage emerged. Even a
forecaster that could identify the most productive admissible proposal
on every menu would miss the native result on 89 of 240 openings.

| Subset | Decisions | Native | Menu maximum | Graph loss | Flat loss | Combined loss | Tree loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continents | 80 | 1.324 | 1.418 | .110 | .089 | .101 | .107 |
| Pangaea | 80 | 1.254 | 1.379 | .088 | .061 | .068 | .038 |
| Unseen Archipelagos | 80 | 1.309 | 1.398 | .098 | .085 | .084 | .080 |
| Turns 0 and 3 | 60 | 1.547 | 1.796 | .144 | .132 | .136 | .109 |
| Turns 7 through 18 | 90 | 1.377 | 1.486 | .110 | .089 | .084 | .100 |
| Turns 28 through 62 | 90 | 1.047 | 1.046 | .058 | .032 | .051 | .027 |
| Animal Husbandry | 75 | 1.130 | 1.139 | .057 | .046 | .044 | .036 |
| Dairying | 43 | 1.031 | .993 | .036 | .024 | .026 | .010 |
| Watercraft | 89 | 1.115 | 1.134 | .083 | .046 | .062 | .042 |
| Netmaking | 61 | 1.038 | 1.052 | .062 | .047 | .062 | .033 |
| Plough | 57 | 1.011 | .997 | .033 | .024 | .026 | .019 |

Subsets use joint readouts. Skill rows overlap and correlate with age.
The late and Dairying rows illustrate why a low within-menu loss does
not guarantee parity. Only four openings had Irrigation. None had Fish
Weirs mastered. Use the [matched interventions](THREE_GRAPH_TRANSFER.md)
for skill causality. These maps provide broad coverage of actual
interactions and limited coverage of rare capital. The age range comes
from natural calendar progression, with just two turns of intervention
evaluation at each sampled age.

Of 3,902 explicit work requests, 1,045 produced something on the
intervention turn. Across both turns 1,164 histories produced resident
fish, 469 hunting, 880 animal products, 282 external trade, 245 expedition
delivery, 440 migration and 335 at least one daughter. Alternative histories
overlap. The [direct proposals](THREE_GRAPH_PROPOSALS.md) test fresh
workforce draws and [supplies](THREE_GRAPH_SUPPLIES.md) measures
complementary input decisions.

## Separate coastal study

[Sailing and Food Preservation on #69](https://github.com/GeeseGaggle-211/Anthropocene/commit/36f799d38a3993e75bd32e179e28749510538788)
require a separate native build. This experiment uses its workforce
orders. It cannot make the matching direct Elder request on that branch.
No world, save or weight crosses the engines. The adapter maps the smaller
public coastal observation to roles, fishing sites, technology and a
settlement. No recommendations, native forecasts or unobserved site
resources are supplied. There is one settlement and no price counterparty
in this isolated test. The later [coastal markets](THREE_GRAPH_COASTAL_MARKETS.md)
study adds a second town, varying prices, ample or depleted inshore
fisheries, a longer horizon and Dairying on the same separate engine.

For each of 48 base coasts per seed toggle Sailing, Food Preservation and
Netmaking. Withhold the combination of all three at fit. Cross five
fishing shares with zero or three weavers. Allocate the remainder to
gathering. Use 0%, 20%, 40%, 65% and 90% in fit and 0%, 12%, 31%, 55%
and 82% at inspection. The host checks the submitted workforce and
resolves one turn. Measure received food per opening resident. The 384
held decisions cover 3,840 programs. The inspector changed two dimensions
at once, so the joined subset measures transfer under both shifts.

| Method | All loss | All three skills | Three checks |
|---|---:|---:|---:|
| Uniform | .575 | — | .211 |
| Mean | .371 | .613 | .192 |
| Nearest | .263 | .319 | .125 |
| Ridge | .544 | .898 | .309 |
| Interaction ridge | .262 | .318 | .092 |
| Extra Trees | .231 | .263 | .068 |
| Graph shared | .303 | .340 | .125 |
| Graph joint | .236 | .234 | .085 |
| Graph product | .216 | .245 | .087 |
| Flat shared | .257 | .331 | .094 |
| Flat joint | .287 | .327 | .121 |
| Combined shared | .268 | .382 | .106 |
| Combined joint | .272 | .354 | .111 |

Native automation received 1.387 versus an offered maximum of 3.122.
It had other responsibilities and this comparison values one turn's
food alone. There were 56 offshore harvests and zero before opening
Sailing. The simulator newly learned Sailing on 236 histories, Food
Preservation on 480 and Netmaking on 272.

Changing only Sailing altered the top fishing share on 102 of 384
paired comparisons at fixed weaver count. Food Preservation changed
eight and Netmaking 130. Each skill generated 1,536 comparisons of
incremental returns to fishing against zero fishers. The respective
errors for an always-zero change were .286, .014 and .223. Graph joint
gave .288, .016 and .237, even though it ranked full programs well.
Combined joint gave .252, .050 and .262. This distinction matters for
unseen dependencies. A good full-program ranking can coexist with a
weak response to a specific skill. See the [coastal report](../evidence/three-graph-elder/opportunity/coast.json).

## Reproduction

Use the [common setup](THREE_GRAPH_OPPORTUNITY.md#reproduction) and
shell variables from that section. The direct study uses
[LandscapeCases.cs](../tools/CapitalProbe/LandscapeCases.cs) and
[the generated program collector](../src/anthropocene_rl/three_graph/landscape_collect.py).
A separate simulator archive supplies [CoastalProbe](../tools/CoastalProbe/CoastalProbe.cs).
The simulator checkout must already contain the pinned #69 commit.

```bash
mkdir -p "$lab/live" "$lab/coast" "$lab/r6"
for s in 73 79 83
do
    for m in Pangaea Continents
    do
        python -m "$tg.landscape_collect" "$probe" "$lab/live/$s-$m.gz" "$s" "$m"
    done
done
python -m "$tg.landscape_collect" "$probe" "$lab/live/83-Archipelagos.gz" 83 Archipelagos
for s in 73 79
do
    python -m "$tg.landscape_probe" "$lab/live" --seed "$s"
done
python -m "$tg.landscape_report" world "$lab/live" --out "$out"
git -C ../Anthropocene archive 36f799d38a3993e75bd32e179e28749510538788 \
    AGENTS.md Assets/_Anthropocene/Simulation Assets/_Anthropocene/Resources Tools/Headless |
    tar -xf - -C "$lab/r6"
dotnet build tools/CoastalProbe -c Release -p:ContentRoot="$lab/r6"
coast=tools/CoastalProbe/bin/Release/net8.0/CoastalProbe.dll
dotnet "$coast" --checks
for s in 73 79 83
do
    dotnet "$coast" "$s" > "$lab/coast/$s.jsonl"
done
for s in 73 79
do
    python -m "$tg.coastal_probe" "$lab/coast" --seed "$s"
done
python -m "$tg.landscape_report" coast "$lab/coast" --out "$out"
ANTHROPOCENE_COASTAL_PROBE="$coast" ANTHROPOCENE_CAPITAL_PROBE="$probe" \
    python -m pytest tests/test_landscape_probe.py
```
