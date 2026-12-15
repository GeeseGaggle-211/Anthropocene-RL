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
