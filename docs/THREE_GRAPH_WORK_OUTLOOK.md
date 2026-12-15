# What could this crew deliver?

## Protocol before collecting these forecasts and fitting more orders

The [production receipts](THREE_GRAPH_DELIVERY.md) show very weak
transfer to a reversal of the same list. The estimator in
[the game](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L206-L290)
already estimates the materials and labor spent by earlier tasks.
Two questions follow. Can this public estimate tell the Elder which
occupation gains from a transfer? Does explicitly practicing changes
of priority and composition help at the same times?

Keep the 552 fitting and 315 inspection openings, the exact accepted
standalone programs and the same first-turn delivery targets. Include
the no-transfer option. Hold the proposed prices, other decisions and
other settlements in each submitted program fixed. Train with 73 and
79 only. Preserve the previous 83 observations and orders for scoring
only. This is a diagnostic on previously examined inspection states.
The examples within each town or world are related.

### Change the material visible before action selection

Query the existing public production and shortfall bands on the
focal settlement for each proposed program. Do this on detached
state before submitting any program for resolution. Require the
same public view, repeat a query at the end of the batch and check
that its reply is unchanged. Consume only the public estimate,
request amounts, job identities and earlier public features.
Keep the same per-occupation predictors, with three alternatives.

* Supply zeros in the additional positions.
* Supply forecast bands by good, capped against the amount ordered,
  and aggregate indicators of production and fulfillment.
* Use the same estimates as an initial numerical answer and fit
  the correction. The public outlook does not provide worker
  intervals. Start that prediction from zero.

For the fixed rule, compute the fraction delivered at the midpoint
of each produced band, capped at one. Use the same fraction for
ordinary and kiln-fired pots if both were requested because the
outlook combines their production. Compare all three neural
representations against the rule, the previous simple controls and
simple regression and tree fits with access to the forecast. Use the
same optimizer, number of updates, role groupings, widths and order
of batches within the new comparisons.

### Change which actions receive supervision

Cross each visibility condition with two sources of practice.

1. Full list and cancellation as before.
2. The same two lists plus a deterministic shuffle of each fitting
   list and its first half, rounded down. Only the fitting examples
   receive this extra supervision. Include short lists and exact
   ties. Resolve the accepted programs with the normal native
   simulation and match the original receipts and observations for
   the first two lists before using the additional outcomes. The
   additional cases change the number of labels per update.

Score both on the same original five lists on 83. Use the loss in
request equivalents from choosing an occupation on the original
versus reversed lists and on the two equally sized substitutions.
Report correct reversals, false switches, ties, predictions of
the centered effect, actual filled jobs and infrastructure separately.
Require the same frequency of genuine reversals across conditions.
The last pair has very few unambiguous changes on maps. Keep the
town and map breakdown visible. None of these tests updates the
shared action sampler or specifies the utility of an order.

### Review before fitting these heads

Include a fourth condition between zero and forecast. Reveal
the active request flag, log requested quantity and total requested
on the account for each good, leaving all projected quantities
zero. This isolates the value of the forecast from the value of
restating the order. The two endpoints of a produced band and of
a shortfall band are divided by the total ordered on that account
and clipped to [0, 1]. Shortfall also considers underlying demand.
It can differ from the part of the specific order left unfilled.
Only the produced midpoint enters the arithmetic baseline.
