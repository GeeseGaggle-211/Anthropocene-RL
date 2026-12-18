# Does carrying the transaction history help after a supplier changes terms?

## Plan before collecting the longer sequences

The [previous trading study](THREE_GRAPH_MARKET_AUDIT.md) tested
models that saw two recent offers. Different choices produced
different histories. Here fit a public economic predictor on sequences
and compare all models **at the same subsequent decisions**. Include a
period with no new bid to see if earlier evidence is useful. Keep price
heads active, with actual native delivery, payment, work, harvesting,
consumption and population measurements. No reward or policy update.

Use separate sequences on the two-town direct engine. Aim for eight
consecutive publications, each resolved over two turns, with 32
economic starts per fit stream and 48 inspection starts. Each start has
two paths. One peer keeps its original terms, the other changes once
without advance notice. Choose the time independently of good and
initial price. Vary the change date between fit and inspection. Hold
back the new date, price, strategy, underlying draw, root and path IDs.
Use the ordinary mixed towns in fit. Include joint advanced skills
and frontier towns at inspection. Keep food and clothing imports and
payment in wood. As before, these are dependent simulations on three
seed streams 73, 79 and 83.

Use a fixed exploration schedule, identical across each pair. Publish
a randomized job and price, including two programmed pauses in bidding
for a subset of starts. Offer all eight work programs at three prices
at every step, including during the pauses. Preserve the last actual
offer, own visible receipts and wood paid. Check exact pre-change
equality and receipt availability. Resolve all 24 alternatives and
native automation *after* publication. Advance only the explored
program. A model sees no counterfactual label, future public record
or intervening choice made on a different branch.

### Comparisons

Keep the graph, flat MLP and combined encoders, proposal projections,
trade and shared candidate scores, ordinary level and dedicated
within-decision readouts. Keep two paired initializations, the same
ordering of whole sequences across treatments and eight passes. Test
these information conditions.

* Current public state with the explicit bid and receipt trace removed.
  Latest public economic flows and inventories remain observable.
* The same state with up to two recent transactions, including a
  rejected bid or an explicit decision to abstain.
* The recent records plus a recurrent state updated once per
  publication using current public features and the latest event.
  Compare identical weights with this state reset at inference.
* Separately, on the two encoders with an Elder GRU, carry its internal
  state directly across public observations while retaining two recent
  records at the output. A flat MLP has no such internal graph state.
  The common recurrent comparison above includes all three.

Include means, public neighbors, linear and interaction controls,
trees, constant prices, repeating a prior bid and a ledger of the last
successful bid. Test simple predictors with current information, two
records and the explicit bounded history of all prior records. Disclose
any information or parameter differences. A successful past trade
need not indicate a favorable opportunity cost.

Rank prices at each of the eight workforce choices by the same
exchange value as before and programs by complete harvest. Report
the opportunity loss of the selected price, imports, wood paid,
delivery and prediction errors separately. At the first hidden
price change, measure the loss even a best common bid must incur
and the excess. Split pre-change, surprise and subsequent decisions.
Show both directions and post-pause decisions. Compare an open bid
to a no-trade option. No return from an intervention enters the
history unless that intervention was actually executed.

This experiment tests supervised forecasting of repeated decisions
on exogenous histories. It does not show what a policy would learn
if it had to choose how to explore.

## What could the Elder learn from these transactions?

The [inspection table](../evidence/three-graph-elder/opportunity/supplier.json)
covers 48 paired starts, 768 publications and 19,200 native branches.
The buyer chose under unchanged visible conditions on the first
hidden switch. Even a bidder who knew both possible results would
lose 0.09587 exchange units on average if forced to submit one bid
to both worlds on that date. Among the 348 later publications, 174
were on each path. Score every job separately. The exchange value is
imports minus .75 times wood spent plus .25 times FarmTools made.

| Method, using the within-decision head for neural estimates | Surprise loss | Later loss | Became cheaper | Became dearer | Later imports | Later wood | Harvest loss for selected work |
|---|---:|---:|---:|---:|---:|---:|---:|
| Abstain | .442 | .296 | .744 | .000 | .000 | .000 | — |
| Lower open bid | .189 | .075 | .101 | .001 | .795 | .711 | — |
| Higher open bid | .705 | .515 | .274 | .525 | 1.998 | 2.835 | — |
| Last successful bid | .612 | .439 | .164 | .248 | 1.659 | 2.303 | — |
| Graph current | .251 | .160 | .160 | .074 | .975 | 1.041 | 64.72 |
| Graph recent | .385 | .262 | .216 | .228 | 1.259 | 1.544 | 59.71 |
| Graph carry | .284 | .186 | .169 | .131 | 1.049 | 1.177 | 66.40 |
| Graph carry reset | .263 | .127 | .166 | .024 | .870 | .866 | 66.68 |
| Graph internal | .342 | .240 | .173 | .202 | 1.218 | 1.472 | 63.30 |
| Flat current | .339 | .150 | .174 | .037 | .888 | .934 | 46.71 |
| Flat recent | .270 | .140 | .172 | .009 | .782 | .785 | 50.99 |
| Flat carry | .312 | .150 | .160 | .006 | .887 | .936 | 51.29 |
| Flat carry reset | .271 | .127 | .160 | .003 | .830 | .828 | 50.25 |
| Combined current | .229 | .135 | .214 | .026 | .827 | .826 | 60.16 |
| Combined recent | .232 | .122 | .179 | .021 | .751 | .719 | 61.46 |
| Combined carry | .236 | .086 | .117 | .004 | .760 | .687 | 58.29 |
| Combined carry reset | .212 | .083 | .114 | .002 | .752 | .673 | 59.16 |
| Combined internal | .208 | .107 | .155 | .021 | .797 | .753 | 54.83 |
| Mean by market, job and bid band | .189 | .077 | .104 | .001 | .787 | .703 | 108.83 |
| Neighbor, full history | .384 | .188 | .211 | .007 | .750 | .795 | 69.19 |
| Ridge, full history | .189 | .075 | .101 | .001 | .795 | .711 | 82.30 |
| Interaction, full history | .219 | .078 | .108 | .008 | .834 | .771 | 27.61 |
| Trees, full history | .211 | .083 | .099 | .003 | .825 | .761 | 33.86 |

Later includes both paths. Directional columns cover the changing
path only. For the same carry checkpoints the ordinary level heads
had later losses .133, .138 and .271 for graph, flat and combined.
The graph carry relative head lost .288 and .085 separately. That
spread is larger than most between-model differences. Resetting
recurrent state leaves the public state and recent ledger intact.
Carry did not reliably improve bidding relative to this control.

### Why changing bids was seldom necessary

Choosing the first best price gave a different index across paths
in 27.66% of later pairs. This counts arbitrary differences between
tied optima. The [tie-aware audit](../evidence/three-graph-elder/opportunity/supplier-response.json)
asks whether the two sets of quotes within $10^{-6}$ of optimal
are disjoint. It compares 174 later dates × 8 jobs. The low bid was
optimal on 93.97% of individual path and job decisions.

| Visible differences in prior transactions | Paired dates | Jobs | Require distinct bids |
|---|---:|---:|---:|
| None | 115 | 920 | 85 |
| Within the last two records | 47 | 376 | 3 |
| Older records only | 12 | 96 | 0 |

The [full-history comparison](../evidence/three-graph-elder/opportunity/supplier-visibility.json)
also checks every public observation and offer from the opening, plus
all executed exploration choices. Of the 88 conflicting jobs, **85**
had identical histories. Giving one oracle bid to both paths at every
date costs .02693 on average. Restricting that requirement to pairs
with identical full histories already costs .02477. In all three
other conflicting cases the current query already differed. None
required distinguishing two equal current queries from the past.
These bounds
grant perfect forecasts elsewhere. The three observable conflicts
cannot support a conclusion about the quality of institutional
memory. Test [more informative transactions](THREE_GRAPH_TRADE_EVIDENCE.md)
before escalating the architecture.

## Reproduction

Use the [paired native driver](../tools/CapitalProbe/RollingMarket.cs)
and the [public sequence decoder](../src/anthropocene_rl/three_graph/supplier_data.py).
The [archive](../evidence/three-graph-elder/opportunity/supplier.npz)
includes the actual exploration choices and trace, the two paths,
jobs and price indices, and separate forecasting errors.

```bash
p="$lab/supplier"
mkdir -p "$p"
for seed in 73 79 83
do
  n=32
  if [ "$seed" = 83 ]; then n=48; fi
  dotnet "$probe" --supplier-sequence "$seed" "$n" | gzip -2 > "$p/$seed.jsonl.gz"
done
for seed in 73 79
do
  python -m anthropocene_rl.three_graph.supplier_probe "$p" --seed "$seed"
done
python -m anthropocene_rl.three_graph.supplier_report "$p" --out "$out"
python -m anthropocene_rl.three_graph.supplier_response --out "$out"
python -m anthropocene_rl.three_graph.supplier_visibility "$p" --out "$out"
```
