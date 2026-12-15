# Can the Elder see the cost of a meal?

## Diagnostic plan after the first reserve interventions

At .15 starting reserves in the [reserve panel](THREE_GRAPH_RESERVES.md),
the twelve exploration programs under original prices missed 69.69 units
of meals in the opening turn and 1.32 in the next. A newly published
price cannot clear in that first turn. In the 48 inspection openings
the automatic planner received food from herd reduction in 25. Across
the same openings and two starts the initial pooled graph, flat and
combined actors did so on only 11, 9 and 16 of 96 draws. The native
planner also differs on other decisions. These counts cannot establish
how much changing the herd policy alone would help.

The [official projection](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L114-L121)
estimates managed products from workers and the herd. It does not
estimate food from the [herd size decision](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/HerdLabour.cs#L567-L584).
The latter acts after breeding. Stock counts and the species associated
with each owned herd are [visible](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L232-L238).

### Interventions

* Reproduce the 48 inspection openings on stream 83, all three
  reserve levels and both hidden seller policies. Cross the active
  staffing and order list with the target **off**, at the opening
  count, at three quarters, half or zero. Repeat for transfers to
  gathering, farming, herding and fishing wherever legal, with a fishing
  claim if needed. Retain the continuing staff as a comparison. Use
  the same keyed policy across reserve siblings. Keep breeding, actual
  prices, maintenance, claims, mobile orders and commercial livestock
  policy fixed within each target comparison. Separate changes in
  staffing from conditional target choices.
* Include two additional matched prices on continuing staff with and
  without an explicit reduction, using the strong and withheld
  [publication](THREE_GRAPH_FOOD_RISK.md). Check that price changes
  cannot move first consumption. New bids retain their delay.
* Train only on streams 73 and 79 with 48 base towns each, single
  species and the Mix economy. Use starting reserves of .3, 1 and 4,
  two hidden asks and a tenth for staff transfers. Inspection changes
  quantities, introduces two mixed herds and changes
  the transfer size and skill combinations.
* Use .05 and .20 transfer rates for inspection, assigned by a
  key unrelated to the physical outcome, and .15, 1.25 and 6 reserves.
  Partition reports by reserve and single versus mixed herds. Include
  all outcomes, blocked edits, both initializations and all three
  architectures. Explicitly test whether the public outlook changes
  when only the herd target does. Check that the two sellers agree
  on first-turn food and end-of-turn animals. Preserve all second
  outcomes, including native follow-up.

### Forecast available before decisions

Keep the full public view and proposed action. Compare the original
pooled action representation with a readable inventory and staffing
ledger, the official projection and an extra rough estimate. Train
a small return model on fitting outcomes. Use only the *other*
stream to produce the estimate for each fitting town, then both for
inspection. Estimate the change in gross carcass food and in end-of-turn animals
from the target relative to the matching no-target request. Inputs
may include owned counts by species, the announced target, assigned
herders, visible breeding policy and time. Do not supply real breeding
results, exact future species yields, uptake or any outcome from that
opening. Bucket the estimated return before adding it to the visible
features. Record calibration. The estimate is a training-harness
experiment with no changes to the Elder's in-game permissions.

These treatments are cumulative. `plain` uses the pooled representation,
`ledger` adds the public inventory and staffing, `outlook` adds the official
bands to that ledger and `preview` includes all of those and the rough
estimate. In the earlier project factorial, `outlook` omits the ledger.
The `bands` rule treats the midpoint of public Food.Shortfall as missing
meals, even though craft inputs can also contribute. The `rough` rule
subtracts estimated additional gross carcass food from that amount and
adds the estimated relative herd change to one. It assumes the no-target
request maintains the opening herd. Both rules ignore some of the timing,
births, death, wastage and storage effects. Calibrate the estimates against
paired gross carcass and animal changes. Score choices against actual
unmet meals. Keep terrestrial, lake and marine gathering, mobile foraging,
crops, total fishing, hunting, slaughter and animal products separate in receipts.

### Decide and score

Measure actual unmet demand and actual retained animals after the
first turn. Track post-settlement food, residents, realized animal
products, change in the herd, next trade and wood cost. Use the same
paired starts, minibatch size, optimizer and passes as the
[project experiment](THREE_GRAPH_PREVIEW.md), with an additional
choice over whole programs in this panel. Compare direct decisions,
predicted levels and within-opening contrasts, a learned link to
physical forecasts and its same-weight ablation. Include fixed public
rules, means, neighbors, ridge, interaction ridge and trees.

As a sensitivity analysis, charge .05, .25 or 1 unit of opening food
need for losing an entire opening herd, prorated to the actual count
change. Higher animal counts can include births or purchases. The
scalar comparison values meeting demand and retaining animals.
It cannot determine the correct welfare weights or whether a
longer-term strategy is sustainable. Also report each physical
measure separately, the automatic reference, menu ceilings and
the exact-tie average. Compare losses first within each staffing
and then across all distinct programs. No optimization on the
inspection stream or posttraining.

### Sampling correction before fitting

The preliminary generator assigned species by the index modulo six.
Independent review found that this also identified two switches in
[OpportunityWorld](../tools/CapitalProbe/OpportunityWorld.cs#L168-L235).
Abandon that preliminary collection and rotate the species by one
place per six-town block, with a two-place shift between fit streams.
Each training species must occur in both lake conditions and both
first-tier assignment rules. Check this on all the fitting records.
The historical 83 reserve cases stay unchanged for paired comparisons.
Within an inspection panel the index can still associate species with
the lake switch, and the complex panels have extra technology. Report
single and mixed herds separately. Differences between these groups
cannot isolate causal transfer to a new species or a new technology.
The paired changes of target and reserves share those conditions.
