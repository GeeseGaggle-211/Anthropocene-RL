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

## Controlled tradeoffs

At continuing staffing, averaged over the 48 low-reserve inspection
villages, changing only the herd target moved actual outcomes as
follows. Normalize food by the opening need estimate and animals by
the opening number. The two-turn gap includes both turns with the
same opening denominator. New trade terms take effect too late to
affect the first meal.

| Target | First unmet food | Gross carcass food | Animals after one | Two-turn unmet food | Animals after two |
|---|---:|---:|---:|---:|---:|
| Off | .1477 | 0 | 1.000 | .1519 | .585 |
| Opening count | .1477 | 0 | 1.000 | .1519 | .585 |
| Three quarters | .0054 | 6.08 | .735 | .0084 | .436 |
| Half | .0032 | 11.77 | .492 | .0082 | .287 |
| Zero | .0032 | 23.26 | .000 | .0228 | .022 |
| Unrestricted native | .0023 | 4.50 | .763 | .0087 | .507 |

All five targets had the same official food bands at fixed staffing.
The additional gross production from moving below half did nothing
for the average first meal. With six reserve units the first gap
was .0032 for every target. A universal pressure to reduce a herd
would destroy live capital in that situation. The first two rows
expose another limit of the proxy. There are 576 zero-change cases
among the 2,304 target contrasts. It predicted a nonzero change on
all 576. Absolute errors fell from 10.28 to 1.85 need units for
gross carcass and .443 to .079 opening herds for the animal count,
versus predicting no effect. Calibration of gross production cannot
substitute for measuring actual food coverage.

## Choice results

The middle sensitivity awards .25 additional need units for retaining
one opening herd. The first four columns report average foregone
score over all 144 inspection situations for the relative head,
including ample, middle and low reserves. The four inputs are
cumulative. The last three columns show the behavior with all
forecast inputs on the **low-reserve** subset. Food and animals
are measured before any reward conversion.

| Method | Plain loss | With ledger | With outlook | With rough estimate | Low first gap | Low animals | Low two-turn gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph | .03855 | .03497 | .01730 | .01247 | .0410 | .901 | .0442 |
| Flat | .03833 | .03319 | .02191 | .01826 | .0617 | .915 | .0652 |
| Combined | .03874 | .03272 | .02520 | .02339 | .0816 | .933 | .0854 |
| Trees | .0358 | .0276 | .0126 | .00669 | .0147 | .866 | .0207 |
| Rough rule | — | — | — | .00754 | .0115 | .843 | .0146 |
| Equal random choice | — | — | — | .09560 | .0617 | .662 | .0684 |

The nearest, ridge and interaction controls with all inputs lost
.0351, .0363 and .0358. The mean forecast lost .0957. Using official
bands alone as a rule lost .0951. A model could use those bands to
recognize scarcity even though they never changed with the target.
The combined reduction in loss from all the additional inputs was
68%, 52% and 40% for graph, flat and combined. In the same order the
two individual losses with the new features were .0112 and .0137,
.0117 and .0248, .0108 and .0360. All six improved compared with
their respective plain baselines. The combined estimate has substantial
initialization sensitivity.

The following compares the same 144 situations. The last column
restricts scoring to targets within each workforce, with the
dedicated relative readout and all inputs. It has a different menu.

| Encoder | Choice only | Physical levels | Relative estimate | Linked choice | Same weights with link muted | Relative within staffing |
|---|---:|---:|---:|---:|---:|---:|
| Graph | .0107 | .0122 | .0125 | .0139 | .0333 | .0120 |
| Flat | .0131 | .0173 | .0183 | .0310 | .0369 | .0174 |
| Combined | .0211 | .0231 | .0234 | .0224 | .0370 | .0211 |

Muting the physical link impaired choices within the same network.
Direct supervision of choice with the same public features was
competitive. A causal benefit of the richer inputs is more credible
here than a claim about the relative merits of the neural families.
In the mixed-herd, low-reserve subset the three relative losses were
.0227, .0234 and .0520, against .0211 for trees. The earlier table's
.25 charge is a diagnostic convention. At .05 and 1, all-input losses
were .0080 and .0209 for graph, .0059 and .0209 for flat, .0120 and
.0220 for combined, and .0039 and .0195 for trees.

The unrestricted native reference lost .0500 relative to this menu's
best on the .25 convention, driven in part by lower animal retention
even with ample supplies. Its average first unmet food at low reserves
was substantially lower than any of these learned selectors. Success
on this score **does not demonstrate better village management**.
The [transfer check](THREE_GRAPH_TARGET_TRANSFER.md) tests how the
forecasts behave on actual sampled actor orders.

## Reproduction

The [summary](../evidence/three-graph-elder/opportunity/relief.json)
and [receipt archive](../evidence/three-graph-elder/opportunity/relief.npz)
include both immediate and continuing outcomes, distinct-program
mappings, the native reference, actual public projection bands,
calibration, fitted coefficient matrices and per-initialization scores.
Use a fresh output folder and the original pooled actor fits and
[reserve study](THREE_GRAPH_RESERVES.md) inputs.

```bash
p="$lab/returns"
mkdir -p "$p"
python -m anthropocene_rl.three_graph.relief_collect "$p" --probe "$probe"
python -m anthropocene_rl.three_graph.relief_data "$p"
for seed in 73 79
do
  python -m anthropocene_rl.three_graph.relief_probe "$p" --seed "$seed"
done
python -m anthropocene_rl.three_graph.relief_report "$p" --out "$out"
```
