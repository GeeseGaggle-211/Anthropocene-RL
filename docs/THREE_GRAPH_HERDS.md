# What is a herder worth on marginal land?

## Protocol before native collection

The [broad menus](THREE_GRAPH_OPPORTUNITY.md) could make offers for
six species, yet the focal owner began with cattle or goats. The
[matched technology comparison](THREE_GRAPH_TRANSFER.md) concentrated
on fishing capacity. Check transfer to new herds at the cultivation
knee in a town that can also fish, craft and trade.

Use the direct simulator and two-town collection procedures throughout.
Hold cultivation intensity at 0.40 in the inspection set. This value is
the reference point used in the earlier [farm study](THREE_GRAPH_FARM_HERD.md).
The marginal effort curve is continuous. The simulation allows moving
labor away from those fields. A village can reach uncultivated biomass
outside its radius-one cropping footprint by sending its animals away.
The protocol varies this opportunity independently of field productivity.

* Fit on 64 independent opening draws per fitting stream, 73 and 79.
  Cross goat, antelope and cattle with and without Dairying, keeping
  the same animal count and action set. Draw different field resources,
  development, pasture access, fishing capacity, watercraft skills,
  equipment, market terms, specialist roles and inventory. Preserve
  Plough access while allowing its effective use to depend on the stock,
  herd and other controls.
* Inspect 32 new opening draws from 83. Cross scarce and productive
  fields with thin and rich remote pasture. Keep the pasture immediately
  inedible to human gatherers and beyond the current farm footprint.
  Leave water, travel, overlap, seasonal claims and workforce feasibility
  to the engine. Cross these four settings with the three familiar
  herds, bison, camel and horse, plus cattle with bison and goats with
  antelope. Vary Dairying separately. Count the 32 underlying villages
  explicitly when summarizing effects. The worlds and alternative
  resolutions within a village are dependent.
* At each state submit the same 16 labor and policy programs at three
  bids, including publication at zero. Use the full native handoff
  to the second settlement described in the two-town protocol. Include
  matched use of the crew on farming, herding, fishing and gathering,
  deliberate expansion, seasonal destination, breeding, cull target,
  purchase, sale and cattle traction, with irregular specialist and
  capital alternatives. Every control comes from a public request
  before settlement. Compare to the unrestricted native staffing rule
  separately and verify accepted staff, policies and work orders.
* Measure the two-resolution return to relocating farmers, the price
  of a trade holding staffing fixed, positive execution of the order,
  lost opportunities from picking the wrong program and the marginal
  return to each ecological change. Report planting and herding
  separately from animal liquidation, purchases, imports and terminal
  animals. A breeding order may have no effect on this short horizon.
  Do not equate a gain in near-term food with total welfare.

## Diagnostic models

Keep all three encoders, separate absolute and relative outputs, the
original shared action decoder and simple controls, including trees,
neighbors, mean and linear models. Compare a shared representation with
a dedicated numerical path binding proposed jobs to their economic
inputs. Then test the same connections with species attributes from
the fixed game rules, supplied identically to the three models. Never
query the true harvest, animals in another town, actual effective
forage, accepted management or the future in constructing these inputs.

The rule lookup is a **separate representation treatment**. It is a
deterministic function of public species and fixed configuration. It
makes milk and traction eligibility legible for a species absent from
the fitting herds. The ordinary Elder observation names an animal. It
does not spell out all of these rules. Compare a linear control with
the same information and test decisions on unseen and mixed herds
separately. Preserve individual fits. No training on inspection outcomes,
optimizer selection, game modification, reward fitting or PPO.

Important checks include the cattle and bison comparison. Their default
food and water costs coincide. Of the two, only cattle provide traction
and qualify for Dairying. A positive result here requires reacting to
the appropriate link and respecting the cost when a genuine constraint
blocks it. See the paired engine's [species definitions](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Species.cs#L19-L47),
[milking rules](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/SubsistenceTechnology.cs#L10-L34)
and [draft animals](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/LivestockEconomy.cs#L182-L204).

## What the game did

All 98,304 held proposals resolved as submitted. These are 2,048
variants of **32** underlying starts, each resolved for two turns
under 16 programs and three bid settings. The 36,864 training
proposals came from 128 starts. The initial intervention moves a
crew of 22–35% of population at inspection, compared with 6–22%
in fit, rounded down to residents. The destination request sends
80% of the herd two tiles away. A destination still needs resources
and access. The fixture changes edible supply on the original farm
tiles along with their potential biomass, and changes potential
biomass on the nonfarm ring together. This is a comparison of land
regimes. It does not identify a soil coefficient in isolation.

The outcome here follows the original test, terrestrial output plus
active fishing and managed products, excluding slaughter, trade and
passive gathering from water. Held offers never changed that measure
within a crew. It is a partial measure of production. See the
[reconciliation](THREE_GRAPH_HARVEST.md) and
[transfer to these same herds](THREE_GRAPH_HERD_FOOD.md).

| Location | Home herders over farmers | Distant herders over farmers | Distant over home | Distant over home by more than 1, of 512 |
|---|---:|---:|---:|---:|
| Marginal, thin pasture | +40.51 | +35.63 | −4.88 | 0 |
| Marginal, rich pasture | +40.51 | +70.54 | +30.04 | 320 |
| Productive, thin pasture | −99.62 | −100.85 | −1.23 | 0 |
| Productive, rich pasture | −99.62 | −101.31 | −1.69 | 0 |

The last two rows explain why a binary rule to send herds to green
tiles is insufficient. Even on thin remote ground, herd-away programs
on the productive sites received 19.32 forage on average compared
with .99 on the marginal sites. A destination and its surrounding
access constraints matter. On marginal land with rich pasture the
herder at home produced 186.34, the fisher 205.45 and the herder away
216.38. The matched farmer produced 145.83, with expansion 145.65.
Choosing between only farmers and herders hides a substantial fishing
opportunity.

The matched breeding order increased births in 120 of 2,048 variants.
Buying cattle acquired 5.01 animals on average at a cost of 826.93
food. Offering cattle for sale delivered animals in 240 variants and
earned 127.15 food averaged over all variants. Enabling traction on
the farmer program used animal time in 352 cases, **only** with cattle
present. The two-turn local food gain exceeded one in 270 cases and
the loss exceeded one in 52. A target of ten animals increased
slaughter in 1,792 cases, by an average of 3,643.44 food over all
states. A short production horizon misses much of the economic return
to acquiring, breeding or selling animals.

## Can the models find these opportunities?

Use separate absolute and centered outputs, and a loss on changes
between otherwise identical skill pairs in all three fits. The plain
model sees the public view, plans and shared decoder. The exposure
model additionally has products of numerical quantities with proposed
labor and animal controls. The traits model adds interactions with
totals from the public species lookup. The same additional path is
available in each architecture. The fitting vocabulary has no
individual count column learned from examples of camel, bison or
horse herds. The lookup still works on these animals.

The first four columns show missed local food when choosing one
program among 16. The next two show missed food when restricted to
seven matched food programs or to the three irregular specialist
programs. The final column measures the separate price decision,
averaged across all 16 crews. Value deliveries at one per unit, charge
.75 per wood and include .25 per Farm Tool, following the earlier
price diagnostic. Food and cloth are different markets. The aggregate
is a comparison across those scenarios, without a gameplay valuation.

| Selector | All | Familiar | New species | Mixture | Seven | Irregular | Price |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | 126.74 | 127.14 | 126.68 | 126.20 | 36.25 | 43.10 | .226 |
| Neighbors | 62.46 | 61.25 | 65.30 | 60.02 | 46.92 | 39.78 | 1.201 |
| Ridge | 99.00 | 99.62 | 99.02 | 98.02 | 58.60 | 32.17 | .226 |
| Interaction ridge | 52.49 | 53.20 | 51.88 | 52.35 | 32.07 | 23.98 | .418 |
| Trees | **21.77** | 21.87 | 22.25 | 20.91 | 15.87 | 28.12 | 1.511 |
| Exposure ridge | 28.65 | 28.86 | 28.74 | 28.19 | 13.82 | 20.57 | .226 |
| Trait ridge | 28.85 | 28.98 | 29.06 | 28.32 | 13.57 | 19.91 | .226 |
| Graph shared, plain | 112.15 | 112.67 | 112.10 | 111.44 | 63.19 | 42.17 | .515 |
| Graph dedicated, plain | 90.37 | 91.12 | 90.41 | 89.20 | 62.91 | 31.39 | .451 |
| Flat shared, plain | 56.21 | 60.45 | 48.86 | 60.87 | 24.41 | 35.14 | .708 |
| Flat dedicated, plain | 39.67 | 42.88 | 34.57 | 42.50 | 26.44 | 33.20 | .413 |
| Combined shared, plain | 55.74 | 58.99 | 50.11 | 59.31 | 25.18 | 29.80 | .440 |
| Combined dedicated, plain | 43.28 | 45.03 | 40.13 | 45.37 | 30.31 | 38.66 | .635 |
| Graph with exposure | 27.14 | 27.56 | 27.03 | 26.66 | 19.95 | 20.56 | .314 |
| Flat with exposure | 33.26 | 33.82 | 31.10 | 35.69 | 22.75 | 24.14 | .851 |
| Combined with exposure | 28.49 | 29.16 | 27.64 | 28.75 | 21.06 | 22.83 | .439 |
| Graph with traits | 26.75 | 26.83 | 26.04 | 27.68 | 19.93 | 20.08 | .362 |
| Flat with traits | 34.40 | 35.10 | 32.80 | 35.73 | 20.84 | 26.28 | .608 |
| Combined with traits | 30.54 | 30.97 | 30.63 | 29.76 | 19.91 | 23.66 | .391 |

The full-menu loss from a uniform draw was 93.42. The uniform bid
lost 1.394. The plain graph barely improved on a uniform draw for
food. Providing the numerical links accounted for almost all its
menu improvement. The graph with traits lost 25.83 and 27.66 at the
two initializations. Flat with exposure varied from 25.32 to 41.21.
The tree baseline missed the least food on this menu but had greater
price loss than the uniform draw.

The mean realized menu maximum was 629.02. The unrestricted planner
produced 408.37 and exceeded the menu in 20 states. It also realized
2,112.20 from slaughter and ended with 23.89 animals and a 1.34
shortfall. A best-local choice with first-index tie breaking realized
212.63 from slaughter and ended with 41.06 animals and a 5.16
shortfall. This comparison cannot establish which strategy supports
the most residents over time.

### Can the networks price the right mechanism?

Measure the change from assigning the crew to herding instead of
farming, then take the change in that difference when Dairying is
available. This isolates additional comparative value, allowing the
farmer program to benefit too. A baseline that always predicts no
effect has mean absolute error 14.31. The plain graph also has 14.31,
graph with exposure 11.69 and graph with traits 6.33. Flat and combined
with traits reach 5.48 and 5.54. Trait ridge reaches 6.05 and trees
13.52. The lookup registered the lack of milk on unfamiliar bison and
positive returns from unfamiliar camels. Graph with exposure alone
predicted +15.37 in **both** cases. With traits it predicted −1.93
and +25.80 respectively against 0 and +25.93 observed.

Other mechanisms remain much weaker. Predicting zero beats all six
listed learned alternatives for changes in births, sales and traction
time in the following unconditional error comparison. These events
are rare. Report errors on active orders separately, as in the archive.

| Quantity changed by the matched order | Always zero | Trees | Trait ridge | Graph plain | Graph traits | Flat traits | Combined traits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Newborn animals | .059 | .108 | .187 | .077 | .092 | .090 | .095 |
| Meat | 3643 | 1138 | 3255 | 2575 | 1425 | 1738 | 1310 |
| Bought | 5.01 | 1.50 | 1.51 | 1.59 | 1.55 | 1.61 | 1.49 |
| Sold | .82 | 1.10 | 1.04 | 1.29 | 1.02 | .94 | 1.02 |
| Draft animal years | .223 | .297 | .463 | .697 | .367 | .261 | .381 |
| Forage | 17.05 | 8.76 | 7.06 | 14.13 | 7.46 | 8.39 | 7.39 |

## Reproduction

Use the [same engine build and paths](THREE_GRAPH_OPPORTUNITY.md#reproduction).
The [report](../evidence/three-graph-elder/opportunity/herds.json)
stores exact game rules, data hashes, individual fits and conditional
errors. The [archive](../evidence/three-graph-elder/opportunity/herds.npz)
retains labels, price choices and program scores.

```bash
mkdir -p "$lab/herds"
for s in 73 79 83
do
    n=64
    if [ "$s" = 83 ]; then n=32; fi
    dotnet "$probe" --herds "$s" "$n" | gzip -2 > "$lab/herds/$s.jsonl.gz"
done
for s in 73 79
do
    python -m "$tg.herd_probe" "$lab/herds" --seed "$s"
done
python -m "$tg.herd_report" "$lab/herds" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" RUN_HERD_REPLAY=1 \
    python -m pytest tests/test_herd_probe.py
```
