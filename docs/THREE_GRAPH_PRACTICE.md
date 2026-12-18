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

## What the Elder could change

512 training openings provided 36,864 programs. Inspection used 384
openings from 32 physical starts. The 27,648 programs included 23,100
distinct action vectors counted within openings and 9,676 positive
imports. Treat paired climates, experience levels, bids, targets and
related skill profiles as dependent measurements.

In 1,058 opening and skill pairs at least one program taught the skill
immediately and at least one failed. The criterion changes to 798
pairs after the common follow-up. These are **different sets**. A
successful order can become unnecessary later, or the first order can
enable later learning. The last two columns below give the lowest food
sacrifice that can attain immediate discovery, using each program's
actual local food production over both turns, excluding slaughter.
Average over the opportunities in the first column. A positive cost
exceeds .01 food.

| Technology | First | By second | Native first % | Cost positive | Mean food cost |
|---|---:|---:|---:|---:|---:|
| Toolmaking | 34 | 34 | 79.4 | 31 | 113.40 |
| Pottery | 60 | 60 | 78.3 | 59 | 138.47 |
| Weaving | 108 | 108 | 90.7 | 100 | 80.56 |
| Carpentry | 42 | 36 | 19.0 | 40 | 156.56 |
| Construction | 112 | 112 | 91.1 | 88 | 40.29 |
| Plough | 36 | 40 | 33.3 | 34 | 169.21 |
| Irrigation | 142 | 142 | 87.3 | 98 | 37.75 |
| Kiln Firing | 50 | 50 | 92.0 | 49 | 96.44 |
| Dairying | 252 | 56 | 73.8 | 54 | 21.73 |
| Netmaking | 118 | 118 | 25.4 | 84 | 37.24 |
| Fish Weirs | 104 | 42 | 23.1 | 36 | 4.91 |
| All | 1,058 | 798 | 66.5 | 673 | 55.39 |

With an unchanged crew, ordering cloth added 100 Weaving and 100
Netmaking acquisitions across the 384 paired interventions. Asking for
Fishing Tools added 14 and 12. Holding the cloth order and clothing
crew fixed, adding fishers at the expense of farmers added 100
Netmaking and 90 Fish Weirs acquisitions. Requesting Herding Tools
produced them in every comparison and added zero first-turn skills.
Housing Material added 82 Construction and 92 Irrigation acquisitions.
These are effects under the specified requests, credit rules and
balances. They do not establish that one recipe always teaches a skill.

The same action in identical public opening views had different
first-turn mastery flags in 234 Pottery, 294 Kiln Firing and 24 Toolmaking
comparisons across the warm and cold arms. This affected 60, 50 and 6
pairs of openings respectively. All 42 scoring methods made identical
choices across each climate pair. The paired design forces errors in
predicting *whether* an order will teach the skill. A selector can still
pick a good order when learning is possible.

## Recognizing a recipe and recognizing an opportunity

Rank the 72 alternatives separately for each skill. For the irregular
column, use only the last 15 alternatives on the 627 occasions with
a real choice in that subset. **Mixed** uses the 341 opportunities at
unseen combinations of first-tier skills. **Credit** ranks by predicted
practice, using the same first-turn denominator. The last two columns
are separate decisions. They measure loss to the menu maximum of
two-turn food and the loss of import value for fixed work at a cost of
.75 per unit paid. Larger percentages and smaller losses are better.

| Selector | First % | Mixed % | Irregular % | Credit % | By second % | Food lost | Bid lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 19.5 | 20.0 | 45.6 | 19.5 | 20.4 | 125.72 | — |
| Native | 66.5 | 69.2 | — | — | 74.1 | — | — |
| Conditional mean | 51.5 | 51.6 | 51.5 | 50.2 | 45.2 | 138.07 | 1.04 |
| Neighbors | 82.8 | 83.3 | 56.0 | 81.5 | 74.9 | 70.29 | 1.27 |
| Ridge | 89.1 | 91.5 | 81.2 | 89.8 | 86.8 | 79.81 | 1.33 |
| Interaction ridge | 85.6 | 88.0 | 77.2 | 87.7 | 82.2 | 75.70 | 1.83 |
| Trees | 87.6 | 90.0 | 76.2 | 90.5 | 86.6 | 76.29 | .96 |
| Linked ridge | 90.3 | 90.6 | 82.0 | 91.9 | 88.3 | 82.47 | 1.33 |
| Graph plain | 90.2 | 92.2 | 81.5 | 90.0 | 87.9 | 48.62 | 1.02 |
| Flat plain | 89.3 | 89.6 | 82.0 | 92.0 | 87.1 | 34.15 | 1.47 |
| Combined plain | 90.5 | 92.2 | 81.3 | 91.6 | 87.2 | 39.82 | 1.01 |
| Graph distance | 87.8 | 84.9 | 79.8 | 90.2 | 85.7 | 41.04 | .93 |
| Flat distance | 88.8 | 87.5 | 80.9 | 91.8 | 86.0 | 33.62 | 1.49 |
| Combined distance | 88.3 | 88.0 | 79.7 | 91.5 | 87.2 | 46.99 | 1.16 |
| Graph linked, absolute | 89.3 | 92.4 | 85.5 | 90.9 | 87.7 | 72.36 | 1.36 |
| Flat linked, absolute | 90.8 | 94.3 | 86.5 | 92.2 | 87.5 | 73.31 | 1.81 |
| Combined linked, absolute | 90.1 | 91.5 | 87.2 | 91.2 | 85.2 | 59.95 | 1.62 |
| Graph linked | 89.3 | 92.1 | 84.4 | 90.5 | 87.0 | 51.54 | .98 |
| Flat linked | 90.5 | 94.0 | 87.0 | 92.5 | 87.1 | 42.50 | 1.42 |
| Combined linked | 90.2 | 92.5 | 85.0 | 90.4 | 86.9 | 46.07 | 1.11 |

Unmarked neural rows use dedicated margins. The two linked fits
scored 90.0 and 88.6% for graph, 89.9 and 91.1% for flat and 90.8
and 89.6% for combined. Food ranking varied considerably more.
Flat linked missed 31.04 and 53.95. Native picked one general
program per opening without being asked to optimize a particular
technology. It gained 1.940 skills per opening compared with 1.956
for an oracle maximizing the count inside our menu. Selecting the
order with the highest sum of linked discovery scores left .352,
.340 and .358 acquisitions on the table. Abstaining from trade cost
1.26 on the bid criterion. The ranking of some physical outputs and
the price decisions still diverge.

### Did a fixed recipe solve the task?

A follow-up after inspecting success rates took the most frequently
successful **structured** program per skill on the fitting data,
with no bid and the first program in a tie. It can adapt to available
specialist roles just as each candidate program does, but makes no
choice among programs based on the opening. It solved 930 of 1,058
cases, including 97.6% of Dairying, 84.7% of Netmaking and 92.3%
of Fish Weirs. Two of the training openings taught Toolmaking using
the chosen program. That rule rests on little evidence.

| Selector | Discovery % | Success on the 128 script misses % | Discovery and ≥90% of best successful food % |
|---|---:|---:|---:|
| Fixed program per skill | 87.9 | 0 | 50.8 |
| Trees | 87.6 | 45.3 | 47.4 |
| Linked ridge | 90.3 | 56.2 | 57.4 |
| Graph linked | 89.3 | 37.5 | 52.4 |
| Flat linked | 90.5 | 38.3 | 54.3 |
| Combined linked | 90.2 | 33.2 | 53.7 |
| Graph absolute with predicted mastery gate | 88.0 | 45.3 | 55.5 |
| Flat absolute with predicted mastery gate | 87.7 | 40.6 | 60.7 |
| Combined absolute with predicted mastery gate | 88.1 | 42.2 | 62.7 |

The last column uses **all** 1,058 opportunities. The middle column is
conditioned on one control failing, a targeted diagnostic over 21
physical starts. A different control can have a different failure set.

The gate prefers the highest predicted food among programs whose
absolute discovery forecast reaches .5. If none qualify it takes the
largest discovery estimate. Substituting the exact remaining threshold
and a prediction of log practice dropped discovery to 77.4, 80.1 and
78.9%. This rule is exact on realized practice. Applying it to an
uncertain point forecast loses that property. Choosing food alone
from the linked margins attained 21.1, 36.5 and 30.8% of opportunities.
The results support recording discovery, practice and the food
sacrificed separately. They do not show that the models learned a
long-run technology strategy.

## Reproduction

After the [two-town setup](THREE_GRAPH_OPPORTUNITY.md#reproduction),
use the same probe and output directory. The [raw outcomes and
choices](../evidence/three-graph-elder/opportunity/practice.npz)
reproduce the [acquisition tables](../evidence/three-graph-elder/opportunity/practice.json)
and [joint costs](../evidence/three-graph-elder/opportunity/practice-costs.json).
The latter file includes the fixed program's training counts.

```bash
mkdir -p "$lab/practice"
for s in 73 79 83
do
    n=64
    if [ "$s" = 83 ]; then n=32; fi
    dotnet "$probe" --practice "$s" "$n" | gzip -2 > "$lab/practice/$s.jsonl.gz"
done
for s in 73 79
do
    python -m "$tg.practice_probe" "$lab/practice" --seed "$s"
done
python -m "$tg.practice_report" "$lab/practice" --out "$out"
python -m "$tg.practice_costs" "$lab/practice" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" RUN_PRACTICE_REPLAY=1 \
    python -m pytest tests/test_practice_probe.py
```
