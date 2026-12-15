# Can one direct Elder work across both kinds of economy?

## Protocol before generating the additional decisions

The [coverage audit](THREE_GRAPH_COVERAGE.md) showed an important
limitation. Different forecasters encountered different parts of the
game. A price or livestock score trained in a small economy may tell us
little about what a complete direct actor will do on a populated map.
Here use **one fitted model per comparison**, with the full direct
action grammar on every opening. It must recognize which opportunities
exist from the current public catalog.

Use the [workforce experiment](THREE_GRAPH_WORKFORCE_PRIOR.md) for
the map half of the study. Add independent trading towns on the same
simulator. Include variable opening crews, tools and material reserves,
capital, actual species, access to water, public mastery and experience,
and household and civic needs. Include villages with basic subsistence
and villages near a technology threshold. Use common and scarce land,
husbandry, grazing and coastal opportunities. Offer exchange with a
second village through the ordinary one-turn price handshake. Vary
what that partner offers. Include mixed demand on generated maps.
Keep all economic heads active when offered, including labor,
investment priority, livestock, hunting, moving and dispatching. The
actor may publish no price or an uncompetitive offer. Measure actual
trades. Report native use, submitted controls and execution separately.

Use the existing twelve exploratory profiles. Each candidate is a
full program from the direct decoder, including its exact active
draws. Execute them with a common follow-up on native forks. Collect
320 additional fit openings on 73 and 79, plus an inspection stream on
83. Include joint advanced fishing and husbandry, new combinations of
economic pressure and the held map at inspection. No private state,
panel tag, winning action, partner intention, future receipt or
simulator label can enter the actor. Use one position-independent
registry fit only on each curriculum's training views.

Test these training distributions, keeping the previous optimizer
settings and eight passes.

1. Maps only, using the frozen joint checkpoints from the original
   workforce study.
2. Towns only, with the same number of fitting decisions.
3. Half of each source, balanced across the economic draws and
   procedural ages. This keeps the number of fitting decisions and
   optimizer updates constant. The sampled roots are different.
4. Both complete sets. This retains all examples while doubling
   the number of updates. A gain here alone is confounded by budget.

Use the graph, flat and combined encoders in each curriculum,
both initialization seeds and simpler controls. Predict physical levels
and within-decision effects, with likelihood of the first population
teacher as before. Rank the common programs separately from generating
a fresh request. Inspect teacher and native performance, what fraction
of the available gap the models left, food, trade, workforce, discovery,
capital, population, service and acquisition outcomes where recorded.
Distinguish the cost of replacing data with a new domain from the
benefit of adding examples. Check for unknown names and failed catalog
bindings. Run no posttraining or neural architecture selection.

The search over sampled proposals is sparse. No sample count exhausts
the continuous action space, and the divergent sailing engine requires
its own controls. Do not pool its outcomes here.

### Dependency found in review

The towns are separate scenarios from one structured generator.
In `tools/CapitalProbe/UnionCases.cs`, the held `mix` panel takes
indices divisible by three. In `OpportunityWorld.Make` this gives
every such settlement all first-tier technologies. Water access,
species and the unannounced good use other overlapping functions of
the index. Neither index nor supplier instructions are actor features.
Visible economic quantities can nevertheless predict the supplier
by correlation. Inspect counts jointly and keep the three held
regimes separate. The [supplier intervention](THREE_GRAPH_GOODS.md)
uses the identical opening with several hidden supplier orders.

| Original stream | Towns | All five first-tier skills | Dairying, Netmaking and Fish Weirs together | Distinct herd × supply groups |
|---|---:|---:|---:|---:|
| Fit 73 | 160 | 57 | 0 | 54 |
| Fit 79 | 160 | 57 | 0 | 54 |
| Inspection Mix | 48 | 48 | 0 | 48 |
| Inspection Fusion | 48 | 48 | 48 | 48 |
| Inspection Frontier | 48 | 0 | 0 | 48 |

These counts come from the **decoded opening**, before any production.
The five first-tier skills are Toolmaking, Pottery, Weaving,
Carpentry and Construction. The two fit streams have six initial herd
types and nine import groups. Each inspection panel uses eight herd
types including two mixed herds. Every herd type faces six of the
nine groups in each panel. Even though each fit stream covers all
54 initial herd and good pairs, their frequencies conditional on
other features need not match inspection. Fusion also changes other
technologies and water access. A difference between Fusion and
Frontier cannot be attributed to those three advanced skills alone.
Use the [factorial intervention](THREE_GRAPH_TRANSFER.md)
for causal effects of the individual skill and facility changes.

## Cross-domain results

The [archive](../evidence/three-graph-elder/opportunity/union.npz)
contains 384 inspection decisions from 240 generated map openings
and 144 trading towns. There were 248,502 opening residents and
11,744 distinct requests resolved across exploration and direct
proposals, after local deduplication. The [tables](../evidence/three-graph-elder/opportunity/union.json)
average each decision equally and pair initializations by opening.
Towns include 36 openings with mixed herds. The map split includes
80 Archipelagos decisions, a shape absent from fitting.

These are **ending linked residents divided by opening residents**
after one order and the common continuation. They do not measure an
actor sustaining an economy over time.

| Training set | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|
| Maps only | 1.1558 | 1.1569 | 1.1534 | 1.1804 |
| Towns only | 1.1428 | 1.1289 | 1.1429 | 1.1353 |
| Half of each | 1.1607 | 1.1515 | 1.1514 | 1.1807 |
| All of both | 1.1589 | 1.1662 | 1.1622 | 1.1837 |
| Maps only, evaluated on Archipelagos | 1.2061 | 1.2304 | 1.1903 | 1.2800 |
| Towns only, evaluated on Archipelagos | 1.2220 | 1.2046 | 1.2256 | 1.2123 |
| Half of each, evaluated on Archipelagos | 1.2247 | 1.2025 | 1.2118 | 1.2753 |
| All of both, evaluated on Archipelagos | 1.2237 | 1.2548 | 1.2340 | 1.2786 |

Unrestricted automation achieved 1.2078 overall and 1.3098 on
Archipelagos. At fixed budget, mixing the two sources improved
the graph slightly and reduced the other two neural results.
Adding the complete new domain helped all three relative to
maps-only fitting but doubled the number of updates. The
structured towns by themselves weakly discriminate policies for
this metric. Pooled graph, flat and combined averaged 1.0224,
1.0220 and 1.0222 there, against 1.0254 for native. Generalization
to generated economies accounts for most of the aggregate gap.

### Where a broader menu helps

The second budget below gives every scorer the same set of
exploration orders and selects by predicted first population with
the first food tie-break, before measuring both decisions. Neural
rows use the within-opening head for this choice. Simple methods
predict the proposal family for the direct comparison and score
the offered actions separately for the selection comparison.
Shortfall is unmet consumption over actual required food. Deliveries
are observed exchanges per opening.

| Pooled method | Direct first population | Direct ending population | Direct shortfall | Direct deliveries | Selected first population | Selected ending population |
|---|---:|---:|---:|---:|---:|---:|
| Graph | 1.0201 | 1.1589 | .1496 | .0964 | 1.0395 | 1.1827 |
| Flat | 1.0190 | 1.1662 | .1578 | .1055 | 1.0467 | 1.1895 |
| Combined | 1.0181 | 1.1622 | .1568 | .1120 | 1.0443 | 1.1851 |
| Mean | 1.0129 | 1.1623 | .1537 | .2031 | 1.0183 | 1.1583 |
| Nearest | 1.0237 | 1.1708 | .1485 | .1875 | 1.0384 | 1.1822 |
| Ridge | 1.0175 | 1.1747 | .1509 | .1732 | 1.0351 | 1.1817 |
| Interaction | 1.0084 | 1.1574 | .1537 | .1810 | 1.0457 | 1.1838 |
| Trees | 1.0369 | 1.1837 | .1468 | .1680 | 1.0464 | 1.1858 |
| Native | 1.0925 | 1.2078 | .1200 | .0703 | — | — |

The best available first population averaged 1.0786, lower than
native. In 111 openings native exceeded every teacher option.
Within the menu 213 openings discriminated first population,
255 discriminated ending population, 147 deliveries, 126 mastery
and 238 infrastructure work. Selecting on true first population
and then food yielded 1.2053 ending population. An oracle choosing
for ending population directly averaged 1.2584. This separates
proposal coverage from the choice of teacher. Neither oracle is
a deployable controller.

### Reproduction

Use the map fit and inspection files from the [workforce study](THREE_GRAPH_WORKFORCE_PRIOR.md).
The probe must include the ordinary-slot town generator. The same
commands take a separate working directory for each follow-up.

```bash
p="$lab/common"
mkdir -p "$p"
python -m anthropocene_rl.three_graph.union_collect "$p" --probe "$probe"
for seed in 73 79
do
  python -m anthropocene_rl.three_graph.union_probe "$p" fit --seed "$seed"
done
python -m anthropocene_rl.three_graph.union_probe "$p" draft
python -m anthropocene_rl.three_graph.union_collect "$p" --direct --probe "$probe" \
  --seeds 83 --shapes Towns Continents Pangaea Archipelagos
python -m anthropocene_rl.three_graph.union_report "$p" --out "$out"
```

See the [ordering checks](THREE_GRAPH_STABILITY.md), [mode ablations](THREE_GRAPH_GATE_WEIGHT.md)
and [independent samples](THREE_GRAPH_SAMPLING.md) for separate
tests of batching, choice weighting and variability.
