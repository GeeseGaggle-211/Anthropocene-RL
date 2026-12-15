# Trading from the fishing frontier

## Protocol before the pilot

The [first coastal check](THREE_GRAPH_LANDSCAPE.md#separate-coastal-study)
did not have another town. Keep this study on the separate [Sailing
engine](https://github.com/GeeseGaggle-211/Anthropocene/commit/36f799d38a3993e75bd32e179e28749510538788)
and put an actual trading partner in range. Require a native trade receipt
in the design pilot. Use the public observation and accepted economic
orders of that engine. Do not transfer saves, neural weights or private
state from either version. This adds a controlled interaction between
shipping, storage, food production on land and sea, and market access.

Give the coastal town timber, a domestic herd, cultivated marginal land
and access to a patchy sea. The inland town has a reliable food supply
and pottery but little wood. Cross Sailing, Food Preservation, Netmaking
and Dairying on each physical opening. Preserve true stock, land,
positions, tools, crew menus and terms across the switches. Include
real work, learning and price publication before inspecting the result.
Preservation can affect [retained catch by distance](https://github.com/GeeseGaggle-211/Anthropocene/blob/36f799d38a3993e75bd32e179e28749510538788/Assets/_Anthropocene/Simulation/FishingEconomy.cs#L334-L344)
and the [storage contribution of pots](https://github.com/GeeseGaggle-211/Anthropocene/blob/36f799d38a3993e75bd32e179e28749510538788/Assets/_Anthropocene/Simulation/FoodPreservation.cs#L22-L36).
Examine actual effects of buying pots separately from the effect of
already having pots.

* Take 32 physical starts per stream. In 73 and 79 fit on the eleven
  combinations with at most two skills. Inspect all sixteen combinations
  in 83. Change turn length and marginal crew sizes at inspection.
  Evaluate matched changes in each capability, including when another
  is already present.
* Compare a matched four-way workforce shift to farming, managing animals,
  fishing and gathering, plus irregular specialist alternatives. Publish
  three valuations per workforce, including sitting out, for timber
  against food or pottery. Inspect the same orders against a changed
  supplier on a subset of the openings, keeping simultaneous decisions
  private. Separate the prediction error on individual physical quantities
  from the cost of picking a bad crew or trade. Report delivery, final
  stocks, food consumed and population separately.
* Use the same training and test budgets across graph, flat and combined.
  Include their shared and dedicated prediction heads, random choice, mean,
  nearest, ridge, interaction and trees, plus native automation. At no
  stage may the proposed staffing be replaced after sampling. Retain
  automatic control over aspects the older interface does not expose.
  Check actual price terms, assigned residents, technology acquisition,
  conservation and frozen-state replay. These are local diagnostics with
  no policy update, selection or confirmation implication.

## Pilot checks and a supplier stress case

In the two-opening pilot the native exchange ledger recorded delivery
even though the demographics field `TradeFood` stayed zero. The buyer
in one food branch ended with 146.105 units versus 66.352 without
trade. The difference matched 79.753 in the trade ledger for 66 wood.
Use actual bilateral delivered quantities throughout. The demographic
field can also contain other adjustments. The [settlement passes](https://github.com/GeeseGaggle-211/Anthropocene/blob/36f799d38a3993e75bd32e179e28749510538788/Assets/_Anthropocene/Simulation/Trade.cs#L1134-L1177)
distinguish deliveries made before production from later adjustments.
Both participants must have a nonzero player number for [eligibility
on this engine](https://github.com/GeeseGaggle-211/Anthropocene/blob/36f799d38a3993e75bd32e179e28749510538788/Assets/_Anthropocene/Simulation/Trade.cs#L696-L699).

The initial two openings also had no offshore catch in either fit
or inspection. Before fitting add two high-fishing crews, half of the
coasts with depleted inshore sites, and a third turn to allow time for
newly acquired pots to affect fishing. Use the exact publicly reported
count for owned herds. The earlier size label is a category. Recollect
the pilot openings along with every other case. The full program now
has ten workforces at three prices and three resolutions. Supply
postures change on the same simultaneous publication as the learner's
bid. Both subsequent labor plans are fixed fractions and new prices
are switched off. Also settle native opening automation followed by
those same continuation rules.

Withdrawing supply can make every prior bid equally good. To look for
genuine reversals, also replay inspection against more expensive terms.
Keep every opening, visible record, price, workforce and continuation
identical. Set the peer's exponential value parameter to twenty times
its earlier value for food, and three times for pots. The amounts of
initial inventory and the two decay scales differ. The partner's
valuation remains hidden. Report the best attainable paired decision,
and compare any frozen predictor with that information limit. Price
tests charge .25, .75 and 1.5 units of the named good per wood in
separate scenarios. A pot and one unit of food have different units.
Report the two markets separately. These costs are evaluation
preferences, independent of the engine's ledger and future reward.
