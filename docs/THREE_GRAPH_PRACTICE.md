# Can the Elder choose work that teaches a technology?

## Protocol before collecting the new population

Counting research receipts can give a misleading impression of economic
agency. In the [first two-town experiment](THREE_GRAPH_OPPORTUNITY.md),
only four of 1,280 fit openings varied in whether the town learned
Dairying across alternative orders. Seven varied in Fish Weirs. All
branches got a turn of production with the same staffing rule after
the intervention. The farmer and the herder could have very different
returns even if both knew how to milk by the end. Separate the
**first** acquisition from the second settlement, when a new skill can
be used and a posted price can clear.

Use the same [direct-control simulator](https://github.com/GeeseGaggle-211/Anthropocene/commit/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2).
Vary a town's existing craft experience across saved openings. This is
a fixture intervention, never a new action in the game. Leave all
costs, skill thresholds, required tools, geography, food acceptance
and recording of useful work in the engine. The [Elder view](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L393-L405)
reports own craft practice as well as mastery. The threshold is a rule
of the selected configuration. Compare direct use of that rule with
learning the effect of the public field.

* Include the five specialist skills and all six active refinements.
  Include the same matched village starting with none or all five
  specialist skills, then add unfamiliar mixtures at inspection. Keep
  the three basic technologies. Test changes in each missing skill's
  initial experience as a joint intervention. Check comparable visible
  records and identical proposed work between the two experience
  levels. Never label a joint change as a unilateral causal effect.
* Include farmer, herder, fisher and gatherer shifts. For each planned
  recipe also staff the same people without requesting that work.
  Include farm and herd equipment, construction supplies, pottery,
  fishing gear, cloth with and without fishers, and hand tools.
  Provide additional irregular multi-project options. Cross each program
  with three price settings including abstention. The partner has its
  own prior inventory, simultaneous publication and common continuation.
  Compare native two-turn automation separately.
* Record credited practice, first and cumulative gains, individual food
  sources and production, animal stock, imports and payment. For each
  objective report outcomes when a choice can actually change success,
  including the fraction of openings where this was possible. Give
  choice of crew, price and materials credit only through the realized
  outcome. A high score on impossible discoveries is uninformative.
  Also calculate how much food a first-turn discovery costs among
  feasible programs and whether this generalizes to mixed technologies.
* Use graph, flat and combined, retaining the shared action decoder,
  physical forecasts and dedicated relative readouts. Include simple
  controls, a rule-based threshold applied to predicted practice and
  native automation. Never feed the true practice increment into a
  selector. Analyze whether using legitimate game knowledge closes
  more of the gap than changing the encoder. Fit only on 73 and 79
  for the same eight passes. Keep both initializations. The new cases
  on 83 are further diagnostics on a familiar stream. Neither maximizing
  discovery nor maximizing food is a posttraining reward.

## Relevant native mechanisms

* [SubsistenceTechnology](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/SubsistenceTechnology.cs#L23-L49)
  counts useful weaving while staffing fishers and counts useful animal
  work limited by accepted food for eligible species.
* [WeirEconomy](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/WeirEconomy.cs#L104-L117)
  requires catch in a suitable location.
* [AgriculturalTechnology](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/AgriculturalTechnology.cs#L70-L95)
  requires active cultivation and specific work for plough or irrigation.
  [KilnEconomy](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/KilnEconomy.cs#L70-L83)
  counts a potter producing pots.
* [NeolithicProduction](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L1159-L1172)
  limits practice credit and can promote a specialist during the
  production pass. Keep the engine's timing.

## Pilot correction and model comparison

All twenty original pilot combinations (including two copies of each
physical start with different existing experience) could produce pots
when asked. None earned pottery practice. The [direct order](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnPlanning.cs#L684-L694)
can stock surplus but limits learning to useful demand. For pots the
[calculation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L892-L905)
depends on [storage climate](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L1691-L1699).
Before the main run change the fixture. Include warm and cold sites at
fixed high moisture. Give two thirds of starts no pots and a third no
hand or farm tools. Preserve the defaults for useful demand and costs.
Fit on one climate per physical start and inspect both on each start.
The revised pilot found the same complete public inputs at both
temperatures. For example, an order that produced 4.509 pots earned
4.509 practice in one opening and zero in its counterpart. Require
paired public equality on the full test. Treat differing mastery as an
observation limit. Temperature can affect other outcomes too.

Use 64 root draws per fit stream, two levels of prior specialist
knowledge crossed with two levels of remaining practice. Inspect
32 roots with all three skill profiles, both practice levels and
both climates. Draw the larger workforce shifts, longer work lists
and higher final bid only in the inspection distribution. Use 24
workforce and production alternatives at three bids each. The matched
controls deliberately repeat an identical no-work plan for some
recipes. Count distinct orders separately. The lotteries and the
learning loss use the intended design frequencies. For each town
choose the best predicted proposal from the entire set and from the
five irregular crews. Use the same three price alternatives on each
crew for trade comparisons.

Train three paired variants in every architecture. The first predicts
the first credited work, first acquisitions and cumulative acquisitions
in addition to physical and trade outcomes. The second adds the public
distance to mastery, skill identity and time to a shared per-skill head.
The third also links each skill to relevant professions, preconditions
and work orders, including their quantities. Leave out the new site's
temperature, recipe credit limits, output amounts and acceptance. This
is a representation experiment with extra arithmetic from fixed rules.
Do not describe the linked graph variant as a pure message-passing
advantage. Use the same parameter shapes and initial weights. A
separate comparison applies the stated threshold to each absolute
prediction of credited practice. Neither a learner nor a selector can
use the true credit for an action.
