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

## Results

For each of the 512 held openings settle 30 alternatives. These are
15,360 branches from **32** physical starts. With 16 combinations of
four skills there are 256 matched contrasts per skill. Another 15,360
branches raise the partner's price. Another 7,680 shut the market on
the designated half. All comparisons preserved the observed opening,
requested crews and price schedules. Neither a future order nor a new
price changed initial production. Offsetting wood and delivery appeared
only on the second turn. The closed partner matched the corresponding
opt-out outcome for every crew. The demographics `TradeFood` field
stayed zero for every turn despite 10,240 ordinary deliveries.

### Work and production

Each cell is mean lost production over three turns, divided by opening
population. Slaughter is accounted for separately. In the first two
columns choose among ten crews, averaging the outcomes at their three
bids before selection. In the third choose among twelve complete
programs from the four irregular crews. The last column chooses among
all 30 proposals for food received plus imports. The first column
uses every inspection opening. The others use the 160 openings with
three or four skills, combinations absent during fitting.

| Forecaster | Crew, all | Crew, novel | Irregular, novel | Available, novel |
|---|---:|---:|---:|---:|
| Training mean by dominant role and scale | .820 | .922 | .428 | 1.421 |
| Neighbors | .399 | .486 | .327 | .485 |
| Ridge | .340 | .386 | .224 | .406 |
| Interaction ridge | .246 | .321 | .233 | .317 |
| Trees | .209 | .260 | .227 | .233 |
| Ridge using all public products | .301 | .339 | .245 | .341 |
| Graph shared | .491 | .513 | .399 | .556 |
| Graph dedicated, detached | .451 | .489 | .287 | .535 |
| Graph dedicated, joint | .406 | .439 | .388 | .462 |
| Graph with multiplicative readout | .419 | .428 | .366 | .442 |
| Flat shared | .374 | .446 | .292 | .512 |
| Flat dedicated, detached | .341 | .395 | .220 | .404 |
| Flat dedicated, joint | .321 | .363 | .194 | .402 |
| Flat with multiplicative readout | .319 | .392 | .200 | .401 |
| Combined shared | .293 | .350 | .265 | .402 |
| Combined dedicated, detached | .296 | .359 | .206 | .386 |
| Combined dedicated, joint | .287 | .346 | .189 | .352 |
| Combined with multiplicative readout | .322 | .366 | .215 | .370 |

Uniform choices miss .648, .703 and .387 in the first three columns.
The cheapest mistakes in the irregular subset came from joint combined
and joint flat. Trees performed better across the full menu. The two
joint fits separately missed .409 and .404 food per resident for graph,
.351 and .290 for flat, and .302 and .273 for combined over all ten crews.

Native produced 5.472 per person before slaughter, compared with a
crew ceiling of 6.063. It also received 1.011 meat per person on average
from slaughter in 72 of 512 openings. No manual proposal produced meat
from slaughter in these trials. Native ended with .356 animals per
initial person, versus .366 for the uniform proposal. Adding all sources
and trade, native received 6.938 per initial resident. Even selecting
the best manual proposal for that quantity gives 6.501, with native
beating all thirty proposals in 196 openings. Native consumed 5.079
per initial resident and finished at 1.017 people per initial resident.
Selecting for available food gave the following actual outcomes.

| Selector | Available | Consumed | Population ratio |
|---|---:|---:|---:|
| Trees | 6.322 | 5.007 | 1.015 |
| Graph joint | 6.046 | 4.996 | 1.016 |
| Flat joint | 6.170 | 5.002 | 1.019 |
| Combined joint | 6.203 | 5.001 | 1.018 |

The experiment measures opening orders with common staffing rules
thereafter. It does not imply those rankings persist under repeated
control or that sacrificing a herd is sustainable.

### Marginal technology effects

For each switch measure how much additional non-slaughter food the same
crew produces after the intervention. Then subtract the gain for the
farmer-heavy crew from the gain for the fisher-heavy crew. Use the
herder-heavy crew for Dairying. A negative difference can occur even
when **both crews benefit**. For example all four matched crews have
some fishers and receive the same continuation fractions.

| Added skill | Farmer crew gain | Other crew gain | Difference | Material comparisons | Correct sign, joint G / F / C |
|---|---:|---:|---:|---:|---:|
| Sailing | .883 | .511 | −.372 | 114 | .592 / .618 / .539 |
| Food Preservation | .116 | .493 | +.377 | 86 | .494 / .587 / .651 |
| Netmaking | .233 | .112 | −.120 | 74 | .493 / .392 / .405 |
| Dairying | .178 | .332 | +.154 | 152 | .411 / .961 / .967 |

Count a sign only when the absolute difference exceeds .01 per
opening person. Even 96% correct on Dairying is weaker evidence than it
sounds. Every material effect was positive. For the other three skills
the absolute errors for the three joint models were all at least as
large as predicting no change to within rounding. Coarse directional
success can coexist with poor estimates of the size of an effect.

Ocean harvest was positive on 258, 3,228 and 3,456 branches by turn.
There were 3,606 distinct branches with some ocean harvest, 6,720 with
dairy food and 2,928 with passive aquatic food. Among openings without
each skill, alternative actions changed whether the town acquired
Sailing in 96 openings and Netmaking in 80. Graph, flat and combined
joint selectors seeking the corresponding discovery succeeded on
100%, 82% and 90% for Sailing, and 90%, 82% and 69% for Netmaking.
Neighbors succeeded on all of these. All proposals agreed on eventual
Dairying and Preservation within an opening. The [practice test](THREE_GRAPH_PRACTICE.md)
looks at the first turn separately on the direct engine.

### How hard was the market?

A nonzero offer resulted in a purchase in all 5,120 cases per market
under ordinary terms. After the price increase that fell to 4,800 food
trades and 3,680 pottery trades. Comparing positive bids to their matched
opt-out under ordinary terms, food purchases raised available food
by .841 per opening resident and consumption by .132. The rest was
mostly held in stock. Pot purchases increased food receipts by .055 per
person on average, almost entirely from fishing. No population change
was observed for the pottery purchase. The ledger records goods actually
received, which can differ from the amount requested.

Compare a single price choice for each crew under equal probability
of the two suppliers. For valuation $v=g-0.75w$ in units of the named
good $g$, $w$ is wood spent. The information floor is
$\frac12(\max_b v_{1b}+\max_b v_{2b})-\max_b \frac12(v_{1b}+v_{2b})$.
Average the loss after computing the optimum for each crew. Units
below are total goods per deal. There are 2,560 crew comparisons per
market from 16 underlying sites each.

| Fixed workforce selector | Food missed | Pots missed |
|---|---:|---:|
| Unavoidable for a blind choice | 1.218 | .498 |
| Uniform | 4.873 | 3.195 |
| Always opt out | 9.848 | 3.585 |
| Always lower positive bid | 1.242 | .500 |
| Always higher bid | 3.530 | 5.501 |
| Neighbors | 2.109 | .792 |
| Interaction ridge | 1.242 | 5.501 |
| Trees | 1.576 | 1.839 |
| Graph joint | 3.530 | 1.862 |
| Flat joint | 1.486 | 2.047 |
| Combined joint | 1.311 | 1.264 |

The hidden change demanded incompatible choices in 1,280 food and
1,120 pottery comparisons at this valuation. Yet always making the
lower positive bid almost attained the blind optimum. At the highest
wood valuation both comparison floors were zero and sitting out always
worked on ordinary supply. The [evidence](../evidence/three-graph-elder/opportunity/coastal-market.json)
also reports the other charges, all heads, per-initialization production
results and centered errors. Use the [repeated supplier study](THREE_GRAPH_OPPORTUNITY.md#repeated-supplier-switches-under-the-models-own-actions)
for a test of adapting to a trading history. There was no prior
transaction from this supplier in these coastal inputs.

## Reproduction

Use the [separate #69 source and build](THREE_GRAPH_LANDSCAPE.md#reproduction).
The program uses `System.Random` streams 73, 79 and 83. It creates only
lab worlds. Inspect the [actual native program](../tools/CoastalProbe/CoastalMarkets.cs)
and [archived labels and choices](../evidence/three-graph-elder/opportunity/coastal-market.npz).

```bash
mkdir -p "$lab/maritime"
for s in 73 79 83
do
    dotnet "$coast" --market "$s" 32 | gzip -2 > "$lab/maritime/$s.jsonl.gz"
done
dotnet "$coast" --supplier 83 32 | gzip -2 > "$lab/maritime/high-83.jsonl.gz"
for s in 73 79
do
    python -m "$tg.maritime_probe" "$lab/maritime" --seed "$s"
done
python -m "$tg.maritime_report" "$lab/maritime" --out "$out"
ANTHROPOCENE_COASTAL_PROBE="$coast" RUN_MARITIME_REPLAY=1 \
    python -m pytest -q tests/test_maritime_probe.py
```
