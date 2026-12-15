# Can the same village price for an unfamiliar supplier?

## Reason for the intervention

Review of the [mixed curriculum](THREE_GRAPH_UNION.md) found
correlations between species, technology and the good supplied by
a trading partner. Indexing affects the public economy and the peer
order. A forecast can therefore exploit a signal that may fail when
the partner tries a different trade. This follow-up was specified
after the initial collection and before crossing the partner actions.

## Swap only the peer's published good

At all 144 inspection openings on 83, resolve the same focal orders
against **every** externally supplied price group in the experiment.
Use cloth including its animal substitute, heavy and light housing,
pots, hand tools, farm tools, stone, clay and food. Hold the ask
parameter, inventory, species, technology, timing, work, wood demand,
random state and both players' other instructions fixed. The peer's
supply curve scales and reserves still follow the established rules
for each good. Require byte-equivalent public decision content,
unchanged first results, ordinary player eligibility, and replay
equality for the original supplier. Keep accepted work priority,
amounts, labor and price schedules under receipt checks.

Use two sets of orders from the same public views.

* All twelve exploration profiles with the [four price
  interpretations](THREE_GRAPH_PRICE_UNITS.md) at each staffing.
  This lets us separate a price choice from other strategic changes.
* One fresh order from each direct policy and initialization across
  the four curricula and simpler baselines, using the original
  interpretation. Include a native response under each supplier.

The actors and forecasters receive no new observations. Use the
previously fitted inventory predictions unchanged for the price
decision. A valid comparison uses a **single** order for all nine
hidden alternatives. Compare the original supplier distribution with
uniform weight over the nine interventions and with the other eight
alternatives. Tabulate the original joint counts. Retain each species,
skill mix and good in the numerical data. Conditioning on actual
delivery would exclude important missed opportunities.

## Outcomes and information limit

For each price set let $y_{ag}$ be an outcome under price choice $a$
and hidden supplier $g$. Report both the common ceiling
$\max_a E_g[y_{ag}]$ and the informed ceiling
$E_g[\max_a y_{ag}]$. Their difference measures the value of knowing
the peer's good **within these four offers** with other factors fixed.
The remaining gap below the common ceiling measures selection loss.
Average tied predictions, then profiles within towns, then towns.
Keep losses for delivered food, wood payment, trades, consumption and
closing residents separate. Repeat the earlier illustrative net
delivery measures at .25, .75 and 1.5 per unit of wood. Units of
different goods have no agreed welfare equivalence. Include the
amount of wood spent as well as opportunities gained.

For fresh orders, measure realized trade, imported goods and payment,
workforce-dependent food and population under the same supplier swaps.
Count changes to subsequent outcomes and their magnitude. Include
the original and balanced environments side by side. This intervention
tests reliance on a particular mix of suppliers, with all economic
correlations other than the new good preserved. It cannot identify
which visible cue a model used or the value of observing a supplier
history. See the [sequence experiment](THREE_GRAPH_SUPPLIER_MEMORY.md)
for the latter.

## Inspection on 83

The 98,118 distinct resolutions share the same 144 starts. Substituting
the good on its own did little to rescue direct food imports. The panel
weights each village equally and then gives each of nine goods equal
weight. The graph, flat and combined policies imported food in just
three of 144 towns each under at least one of those supplier choices.
These are the pooled policies before the [upper decision correction](THREE_GRAPH_GATE_WEIGHT.md).
A trade may deliver something other than food. The native Elder also
has its own objectives.

| Direct order | Food, original | Food, balanced | Wood paid, balanced | Trades, balanced | Closing/opening people, balanced |
|---|---:|---:|---:|---:|---:|
| Native | .0845 | .3704 | 1.935 | .111 | 1.0253 |
| Previous staff | 0 | .0452 | 4.770 | .258 | 1.0227 |
| Equal | 0 | .0384 | 4.150 | .242 | 1.0239 |
| Mean | 0 | .0401 | 4.903 | .260 | 1.0226 |
| Nearest | 0 | .0363 | 4.306 | .235 | 1.0230 |
| Ridge | 0 | .0229 | 3.852 | .217 | 1.0230 |
| Interaction | 0 | .0263 | 3.853 | .211 | 1.0226 |
| Trees | 0 | .0197 | 4.209 | .230 | 1.0235 |
| Graph | 0 | .0140 | 2.065 | .097 | 1.0224 |
| Flat | 0 | .0135 | 1.718 | .086 | 1.0221 |
| Combined | 0 | .0139 | 1.996 | .107 | 1.0223 |

### Selecting a price for an existing request

Within each exploratory plan one could import .6381 food units on
average by selecting from four prices before seeing the offer. Knowing
the good gave the same ceiling because only one good can deliver food.
The original price obtained .0609 and uniform choice achieved .3693.
For number of trades the common ceiling was .3052 and informed .3185.
For units received less .75 times wood paid, the corresponding ceilings
were .1710 and .2589. The latter mixes physically different goods.

The table shows **loss below the common ceiling**, by quantity. Lower is
better. The current features include explicit inventory. Shared uses the
shared predictor. Other learned entries use separate predictions.
All estimators use the same set of four proposals per exploratory order.

| Price selection | Food, original | Food, balanced | Trades, balanced | Net at .75, balanced |
|---|---:|---:|---:|---:|
| Literal | .4391 | .5772 | .0531 | .6930 |
| Wider | .1015 | .1403 | .0510 | .3551 |
| Marginal | .2814 | .3154 | .0974 | .1487 |
| Both adjustments | .0083 | .0421 | .0708 | .2521 |
| Mean | .2076 | .2688 | .0681 | .3622 |
| Nearest | .1837 | .2407 | .0608 | .2896 |
| Ridge | .0112 | .0569 | .0150 | .2036 |
| Interaction | .0269 | .0630 | .0174 | .1939 |
| Trees | .1754 | .2727 | .0398 | .2275 |
| Graph | .0076 | .0418 | .0136 | .2066 |
| Graph shared | .1299 | .1669 | .0513 | .2371 |
| Flat | .0128 | .0501 | .0159 | .1881 |
| Flat shared | .1109 | .1518 | .0549 | .1760 |
| Combined | .0112 | .0415 | .0159 | .1820 |
| Combined shared | .1078 | .1726 | .0540 | .2108 |

For food, the simple two-adjustment rule approaches the neural results.
For trades the learned selectors have appreciably smaller losses. For the
illustrative net measure the fixed marginal rule has smaller loss than
any learned selector here. Selection quality therefore depends on what
the Elder cares about. The direct policy and the price experiment use
different proposals. A competent price selector alone cannot establish
that its own actor generates useful economic programs.

Recreate with `goods_collect` on the goods directory for original offers
and again with `--direct`, then `goods_report`. Use `--probe` for both
collections. The [archive](../evidence/three-graph-elder/opportunity/goods.npz)
retains the two sets of alternatives. The
[report](../evidence/three-graph-elder/opportunity/goods.json) includes
the other eight suppliers, the original cross tabulation and the first
results under each good. [Tests](../tests/test_goods.py) rebuild the tables.
