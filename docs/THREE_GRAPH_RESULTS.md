# What the Elder learned about competing resources

**The dedicated readouts found real opportunity costs. A lower forecast
error still failed to predict which controller kept a town alive.** Test
that gap before choosing an encoder or starting a policy update. This page
indexes the experiments on the [direct Elder](THREE_GRAPH_ELDER.md).
Each linked study includes the protocol and evidence or identifies work
still in progress.

## How to read the numbers

In a given opening, the loss of choosing proposal $i$ is
$\max_j y_j - y_i$ for a specified physical outcome. Average after
selecting in each opening and initialization. This answers whether a
selector found a good option **among those offered**. Separately send a
single sampled order, and measure the game after native resolution.
Compare these two budgets with the unrestricted planner at the same
opening. It can choose outside any proposed menu.

| Test | Graph | Flat MLP | Combined | Simple comparator |
|---|---:|---:|---:|---:|
| [Unseen skill combination and irregular proposals](THREE_GRAPH_OPPORTUNITY.md#irregular-towns), local food missed, shared → joint | 113.70 → 56.48 | 77.73 → 33.23 | 93.72 → 30.52 | Interaction ridge 27.12 |
| [Generated maps](THREE_GRAPH_LANDSCAPE.md#measured-results-on-the-direct-engine), receipts missed / opening need, shared → joint | .088 → .099 | .079 → .078 | .088 → .084 | Trees .075 |
| [One fresh supervised order](THREE_GRAPH_PROPOSALS.md), receipts / opening need, joint | 1.237 | 1.245 | 1.241 | Trees 1.248, native 1.296 |
| Same order, closing people / opening people | 1.249 | 1.263 | 1.245 | Trees 1.272, native 1.317 |
| [Switching suppliers](THREE_GRAPH_OPPORTUNITY.md#repeated-supplier-switches-under-the-models-own-actions), value missed at fixed staff, shared → joint | .833 → .374 | .999 → .506 | .961 → .450 | Ridge .271 |
| [All gathering sources](THREE_GRAPH_HARVEST.md), irregular food missed, dedicated with aggregate labels → also predict each source | 62.14 → 28.29 | 39.64 → 25.00 | 44.00 → 24.92 | Interaction ridge 24.98 |
| [All domestic species](THREE_GRAPH_HERDS.md), local food missed, dedicated plain → with explicit links and species traits | 90.37 → 26.75 | 39.67 → 34.40 | 43.28 → 30.54 | Trees 21.77 |
| [Coastal markets](THREE_GRAPH_COASTAL_MARKETS.md), food missed / resident, novel skill combinations, joint | .439 | .363 | .346 | Trees .260 |

Higher is better in the two fresh-order rows. Lower is better in all
other rows. Different studies use different openings, forecasters and
targets. The two-town studies include price decisions. The local
production target in the first and domestic-species rows excludes
slaughter and passive aquatic gathering. The map test includes the full
food receipt. The supervised policy in the third row samples the actual
conditional action decoder. The simple classifiers there choose a proposal
family and draw an order.

## Why the results differ

* **Missing choices.** Native beat every offered order in 89 of 240 map
  decisions. Adding thousands of new supervised and control draws reduced
  that to 71. A perfect scorer would still miss those decisions.
* **Missing information.** In [paired waters](THREE_GRAPH_TRANSFER.md),
  changing the stock while preserving the complete public view reversed
  the material marginal effects of Netmaking in 344 of 344 comparisons
  and installed weirs in 384 of 384. This is a constructed test of what
  an observer can know. A [large initial crew](THREE_GRAPH_GROUND_MEMORY.md)
  distinguished 89 of 96 matched lakes by the receipt, while a small crew
  distinguished 11. Taking that sample changes what can be caught later.
* **Lost or unused information.** [Probing the representation](THREE_GRAPH_COMPRESSION.md)
  recovered an operating weir from every graph treatment. Even so, the
  graph with reconstruction and learned products made the same mean
  absolute weir-effect error as predicting no change. Direct access to
  specific public quantities and their interactions helped in several
  studies. The [connectivity test](THREE_GRAPH_ROUTING.md) varies which
  information the additional path can use.
* **Missing dependencies.** The [project audit](THREE_GRAPH_SUPPLIES.md)
  found just 58 productive alternatives among 1,115 public canal routes
  with fixed labor and input requests. They all led to one target.
  Merely listing an order does not mean it can produce this turn.
* **Different goals.** The repeated two-town controllers improved local
  output relative to native in some cases. Native liquidated more animals
  and ended with more people. Report the physical quantities separately
  pending a decision on long-run objectives.
* **Missing receipts.** Passive freshwater and marine gathering changed
  which irregular order was best in 142 of 672 openings. In one, ignoring
  marine gathering lost 288 food. The game assigns gathering across
  sources. One labor change affects more than one receipt.
* **Missing rule knowledge.** On poor soils with abundant nonfarm
  pasture, moving a crew from crop production to distant herding gained
  70.54 local food. It cost 101.31 on productive fields. Explicit links
  from jobs to land and animal quantities made a large difference.
  Adding fixed species traits further helped identify which animals
  benefit from Dairying. Predicting zero change still beat the listed
  learned models for sales, births and draft animal time.

## Coverage and limits

See the [coverage ledger](THREE_GRAPH_COVERAGE.md) for every skill
and the difference between offering an action, binding it to a proposal,
and producing something in the game.

The [main study](THREE_GRAPH_OPPORTUNITY.md#what-was-exercised) uses
[simulator #70](https://github.com/GeeseGaggle-211/Anthropocene/commit/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2).
It exercises the labor budget directly across 14 professions, 20 work
outputs, ten independent price schedules, six domestic species and all
three extraction and expedition materials. The [generated maps](THREE_GRAPH_LANDSCAPE.md)
also exercise mobile parties, hunting, migration and daughter settlements.
Natural histories are poor sources of some contrasts. None of the 240 map
openings had Fish Weirs mastered. Two-town training recorded 1,503 new
masteries and 205 instances of construction output across alternative
histories. Count these as simulated alternatives, never independent villages.

The [first coastal test](THREE_GRAPH_LANDSCAPE.md#separate-coastal-study)
uses [#69](https://github.com/GeeseGaggle-211/Anthropocene/commit/36f799d38a3993e75bd32e179e28749510538788)
for active Sailing and Food Preservation. It resolves workforce orders
in one settlement. The [second](THREE_GRAPH_COASTAL_MARKETS.md)
adds a partner with changing terms and tests Sailing, Food Preservation,
Dairying and Netmaking jointly. The demographic trade field missed
all 10,240 ordinary deliveries, which the trade ledger recorded.
Do not pool the engines or claim exhaustive coverage of continuous
plans. The [service study](THREE_GRAPH_SERVICES.md) tests
whether neglecting civic work explains some population losses.

All are local stability diagnostics. Fit streams and paired
initializations use 73 and 79. Inspection reuses 83. Histories within a
world, openings across ages, branch pairs and observed policy draws are
dependent. No comparison here selects a treatment, establishes readiness,
opens a confirmation seed, changes gameplay or optimizes a policy with PPO.
The [numeric archives](../evidence/three-graph-elder/opportunity) and
[reproduction instructions](THREE_GRAPH_OPPORTUNITY.md#reproduction)
allow review without the training checkpoints.
