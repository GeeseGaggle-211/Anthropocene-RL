# What public forecasts teach the Elder

For the follow-up comparing a transformer and a GNN on the consequences of several economic strategies, see [Can the Elder learn what its orders do?](THREE_GRAPH_TRANSITION_RESULTS.md). That study uses new interventions, continuation rules and evaluation panels.

**A forecast helps most when it describes the consequence of the
specific decision under consideration.** Changing the workforce,
reordering two jobs and reducing a herd target each require a different
calculation. Several of the largest gains came from making existing
public quantities easier to combine. A good numerical estimate still
has to reach the action distribution, and that distribution has to
offer the relevant program.

These are local supervised diagnostics. They provide evidence about
where the earlier [economic tests](THREE_GRAPH_RESULTS.md) lost signal.
The comparisons use the graph encoder, a flat MLP and their combination.
Each neural comparison uses paired initializations 73 and 79. Stream
83 is reused for inspection. There are no independent confirmation runs
or policy updates from realized rewards here. No encoder has cleared a
selection gate.

Start with [six decisions under continuous control](#what-happens-when-the-same-elder-keeps-control)
and [holding the first order fixed](#the-same-first-order-with-two-different-futures).
With the pretraining proposals, adding public state and forecast
inputs raised sampled closing population from 55.31% to 61.27%
of native. Passing predicted returns into the choice raised it
to 62.92%. Retain all three encoders. Prioritize practice on
later states reached under the learned policies.

The [single decision comparison](#does-passing-predictions-to-the-actor-improve-the-decision)
measures the immediate gain from sending forecasted returns to the actor.
The [workforce comparison](#learning-which-occupation-to-staff)
shows where adding examples of competing jobs helped. The
[longer deployments](#repeating-the-decision-over-a-century) used
earlier controllers. They establish the scale of the problem.

The follow-up tests apply the direct connection to
[repeated decisions](THREE_GRAPH_FORECAST_PLAY.md) with two proposal
generators. [Unilateral comparisons](THREE_GRAPH_FORECAST_COUNTERFACTUALS.md)
separate the offered programs from the choice and the response of
the other players. Some early owners have no workforce decision.
The [destination forecasts](THREE_GRAPH_MOVEMENT_RETURNS.md) and
[comparisons within a single party](THREE_GRAPH_CONDITIONAL_RETURNS.md)
test how an Elder could still learn from those openings.
The [dispatch accounts](#when-the-action-changes-what-the-score-measures)
show why minimizing the shortfall alone can reduce the amount
of demand met and leave fewer people after the next decision.

## What changed in the experiment

1. **Public state.** Expose the existing stocks, occupations, service
   gaps, prior work, field conditions and candidate requirements in
   physical units. Preserve missing values, unavailable actions and
   periods with no receipts.
2. **Optional action forecast.** Ask the existing native public
   estimator about a proposed order on detached state, or calculate
   a coarse public approximation in the harness. Label each source.
   No settlement, realized production or private supplier valuation
   is part of that query.
3. **Training targets.** For identical openings resolve alternative
   orders. Teach levels, changes against a reference, relative costs
   between competing orders and, in some tests, an explicit correction
   to a rough calculation. Fit statistics and learned estimates on
   fitting streams only. Keep the shared decoder.
4. **Separate tests.** Score a fixed set of alternatives. Inspect a
   fresh sample with all active decisions including trade. Repeat
   simultaneous orders over time. These are different tests of the Elder.

The actor retains control over workforce allocation. A query does not
reserve any labor or repair an order. A selected program uses a
different distribution from that of the original sample. Crediting
selection to the original likelihood would be invalid for PPO.

## Does passing predictions to the actor improve the decision?

The [forecast experiment](THREE_GRAPH_PREVIEW.md#results) used 17,534
programs at 640 fitting openings. At inspection, all three models
chose from the same programs at 384 other openings. Each program
included a complete legal order. The actor could use public economic
quantities and coarse native forecasts. We also tested a direct path
from the predicted levels of 43 outcomes and their advantages over
the alternatives to the actor's choice probabilities.

On proposals from 20, 68 and 116 sources, muting this path reduced
the expected result in **all six fits on all four questions**.
Each question has its own choice. The table uses 116 sources and
13,175 distinct programs summed across openings. It gives the
**gain from using the connection** against each control, in first
decision residents per 100 starting residents. We average the
native results using the actor's exact probabilities for each menu.

| Comparison for first population | Graph | Flat | Combined | Mean |
|---|---:|---:|---:|---:|
| Mute the connection after fitting | 1.44 | 1.83 | 2.05 | 1.77 |
| Train without it on the same inputs | .76 | .36 | .50 | .54 |
| Train on the original representation | .06 | -.27 | .02 | -.06 |

The first row measures reliance. The second is the better comparison
for deciding whether to add the connection. The last tests the
whole change to representation and prediction. Relative to the
original representation the clearest improvements were in the
number of new project types with positive output and the
number of exchanges with other owners over two decisions.
Neither measure assigns economic value to that activity.

When choosing the **highest score** on the same menus, trees beat
the three neural policies on all four outcomes. Count only shortfalls
relative to native at each opening. For every 100 residents the
population deficits were 7.11 graph, 7.25 flat, 6.61 combined and
5.41 trees. Even selecting with hindsight left 3.11. That is
[43–47% of the neural deficit](THREE_GRAPH_SHORTFALL.md#first-population-on-the-widest-set)
that a better scorer cannot recover with these orders.

**The question changes the outcome.** On generated maps, asking
the dedicated advantage head to minimize predicted missing food
instead of maximizing food received reduced the deficit from 44.37%
to 32.27% of initial need. Trees reached 31.27% and native 29.64%.
In all six neural fits the new choice also left fewer people by the
second decision. The requirement includes food budgeted for growth.
Keep [production, intake, unmet need and residents](THREE_GRAPH_PREVIEW.md#same-programs-four-physical-questions)
separate until the objective is settled.

## What happens when the same Elder keeps control?

The [repeated experiment](THREE_GRAPH_FORECAST_PLAY.md#six-decisions-in-the-same-world)
completed 1,512 six-decision deployments. Every active owner
chose from public alternatives. We reused the same nine starts
on three historical paths and compared with the native planner.
We changed how the programs were proposed as well as what
the selector could see. The original generator draws a wide
range of workforces. The pretraining generator draws around
current counts and recent work. Both offer changes of strategy.

Each entry is a percentage of the native population at the same
decision, averaged across starts. Graph, flat, combined and
mean refer to **decision six**. The final column shows the
mean at decision one for perspective. Each encoder averages
two initializations. Sampling draws from the learned policy.
Top uses its maximum score. Advantage maximizes a separate
prediction of the change in population relative to alternatives.

| Proposals and choice | Graph | Flat | Combined | Mean at six | Mean at one |
|---|---:|---:|---:|---:|---:|
| Original · Sample · preview | 48.71 | 55.13 | 54.11 | 52.65 | 95.30 |
| Original · Sample · linked | 52.67 | 58.48 | 55.68 | 55.61 | 96.22 |
| Original · Top · linked | 57.52 | 58.83 | 58.76 | 58.37 | 96.90 |
| Original · Advantage · linked | 60.16 | 64.73 | 59.84 | 61.58 | 97.92 |
| Pretraining · Sample · plain | 50.93 | 57.28 | 57.72 | 55.31 | 93.85 |
| Pretraining · Sample · ledger | 58.52 | 60.47 | 57.77 | 58.92 | 96.38 |
| Pretraining · Sample · outlook | 54.57 | 61.44 | 60.16 | 58.72 | 94.96 |
| Pretraining · Sample · preview | 60.38 | 62.07 | 61.36 | 61.27 | 96.28 |
| Pretraining · Sample · linked | 61.66 | 63.41 | 63.68 | 62.92 | 96.95 |
| Pretraining · Sample · muted | 51.73 | 50.15 | 52.80 | 51.56 | 93.17 |
| Pretraining · Top · linked | 64.66 | 64.58 | 65.00 | 64.75 | 98.26 |
| Pretraining · Advantage · linked | 67.76 | 66.73 | 63.70 | 66.06 | 98.20 |

* **More visibility helped when combined with the right choices.**
  Plain uses the original representation. Ledger adds detailed
  public state, outlook adds public production forecasts to plain,
  and preview uses both. Linked also passes predicted returns to
  the policy. With pretraining proposals the sampled mean rose
  7.61 points over plain, including 1.65 over an independently
  trained preview policy. Muting the connection on the same
  weights cost 11.35 points. That last effect measures reliance.
* **The proposals themselves mattered.** Switching to pretraining
  proposals added 7.31 points for the sampled linked actors.
  It moved uniform sampling from 27.23 to 40.46, interaction
  ridge from 28.84 to 63.28 and trees from 62.97 to 64.33.
  The advantage mean went from below trees to above them. With
  pretraining proposals, trees still had higher mean quality of
  life than the advantage choice, .49 versus .41. Native had .68.
* **A projected zero is a poor reason to suppress a legal action.**
  On the three earliest starts with pretraining proposals all
  179 selected [hand tool requests](THREE_GRAPH_FORECAST_PLAY.md#opening-estimates-and-actual-production)
  had a zero upper forecast at the opening. Twenty-three produced
  tools. Keep the observed quantity and error as training signals.

### The same first order with two different futures

At the [first joint decision](THREE_GRAPH_FORECAST_COUNTERFACTUALS.md#what-changed-when-everyone-acted-together)
the sampled linked policies on pretraining proposals lost 2.81
points within the offered alternatives against native rivals.
Letting everyone act together added back .12 points in total
population. That first-step comparison covers all nine starts.

Then [hold the first joint order fixed](THREE_GRAPH_FORECAST_COUNTERFACTUALS.md#what-happened-after-the-same-first-order)
and let native choose for all owners for decisions two through
six. The table below uses **only the five starts** with complete
results for every sampled linked model under both generators.
The first column uses native first population as denominator,
the others use native final population. Gain is the effect of
changing the continuation after the same recorded first result.

| Linked sample, five starts | First | Native continues | Policy continues | Gain in points |
|---|---:|---:|---:|---:|
| Five starts · original | 96.24 | 94.04 | 57.56 | 36.48 |
| Five starts · pretraining | 97.44 | 94.61 | 65.99 | 28.62 |

Native continuation improved final population in 29 of 30
pretraining comparisons. That points to a shared difficulty
sustaining the economy after the opening. It does not isolate
the target, controller, proposals or states encountered later.

The [coverage limit](THREE_GRAPH_FORECAST_COUNTERFACTUALS.md#which-native-continuations-failed)
matters. Across all deployments including the additional early
tests, the simulator refused 409 of 1,753 distinct continuations,
affecting 460 of 1,920 controller comparisons.
Every refusal followed an initially accepted pasture instruction
whose destination became hidden, unreachable or the new home.
We reproduced each failure and kept its endpoint missing.
None of the 1,920 deployments under continuous manual control
had that failure. The simulator is unchanged.

## Which visibility changes helped?

Each cell gives **loss before → loss after**, lower is better.
The units differ by row. The comparisons in a row use the same
inspection openings and interventions. The simple controls receive
the same choices.

| Physical question and change in inputs | Graph | Flat | Combined | Other evidence |
|---|---:|---:|---:|---|
| [Farm or herd](THREE_GRAPH_FIELD_FORECAST.md), complete two-turn harvest missed excluding slaughter, public summaries → field counts and staffing products | 6.40 → 1.77 | 6.84 → 2.77 | 6.03 → 2.64 | Trees 2.87 with field inputs |
| [Which job goes first](THREE_GRAPH_JOB_OUTLOOK.md), value missed × 1,000, ledger → add projected output and gaps | 7.705 → 4.487 | 6.848 → 4.196 | 6.740 → 3.799 | Quantity rule 4.573, trees 5.659 |
| [Stewardship and upkeep](THREE_GRAPH_RETURN_AUDIT.md#stewardship-and-upkeep), first population missed in percentage points per person, service accounts → also add outlook | .292 → 1.237 | .185 → .341 | .300 → 1.142 | Plain trees .240 |
| [Herd target under scarcity](THREE_GRAPH_FRESH_HOUSEHOLDS.md), score missed at .25, conditional → correct a public calculation | .08050 → .00739 | .15643 → .00800 | .15654 → .00669 | Calculation .00877, trees .03284 |
| [Fish order](THREE_GRAPH_MOVEMENT_RETURNS.md), first food missed per 100 need, add destination data, calculations and practice | 6.25 → 2.10 | 3.34 → 1.80 | 4.04 → 2.02 | Trees 1.71, public calculation 2.28 |

**What the comparisons isolate**

* On the [cultivation grid](THREE_GRAPH_CROSSOVER.md), changes in
  productive fields can change the better use of labor even when
  land area and technology are fixed. The field representation also
  supplies products of staffing and terrain. The [uneven fields
  study](THREE_GRAPH_UNEVEN_FIELDS.md) tests what that distinction buys.
* Across 2,052 priority comparisons, the detailed public forecast helped
  all six paired fits in aggregate. On the unfamiliar map shape and
  fishing or herding equipment, the [simple quantity ratio](THREE_GRAPH_ORDER_BOOK.md)
  beat all three bands heads. On the [service grid](THREE_GRAPH_SERVICES.md)
  the public food midpoint never changed. Staffing and upkeep still
  changed first population by more than a percentage point in 76 of
  240 openings. Providing a projection of the wrong quantity can hurt.
* On 624 low-reserve orders from 24 new economic starts, the [rough
  rule](THREE_GRAPH_RELIEF.md#forecast-available-before-decisions)
  reduced first unmet food from 31.94% to 6.44% of opening need
  by changing only the herd target. Most of the improvement was
  already in that calculation.
  The learned corrections retained slightly more animals. All three
  gave up score against the calculation at the smaller .05 charge.
  These charges are sensitivity probes. They imply no choice of a
  posttraining reward.

### The same Elder on a narrow and a broad choice

[Redistribute the same productive potential among fields](THREE_GRAPH_LOCAL_CHANGES.md)
and vary its overall level. Match the underlying economy and
trade conditions. The first row offers only farming at home
and herding away. The second uses **the same fitted scores at the
same openings** to choose among all 16 programs. Average over the
three prices for each program. Both rows measure two-turn harvest
missed, excluding slaughter. The comparison uses the second set
of 16 starts, with 576 states and 114 reversals in the narrow test.

| Options, field and staffing inputs | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|
| Two jobs | 5.77 | 11.22 | 11.93 | 6.49 |
| Sixteen programs | 51.71 | 41.45 | 35.70 | 7.44 |

The graph's strength on the narrow choice did not carry to the
broader one. Here the models learned changes across large differences
in productive potential for all outcomes. Adding the public projection
to the full menu improved all three neural averages on this panel
and worsened all three on the first redistribution. Also, 828 of
1,536 small terrain changes in the fitting pairs had identical public
inputs, concealing 18 of the 62 reversals. Some missed switches
are impossible to resolve from the supplied observations.

### Estimating the price of lost services

The [service study](THREE_GRAPH_SERVICE_RETURNS.md) computes a
different estimate from the same public information. Given proposed
staff and projected maintenance, how much more crowding and disease
pressure could residents face? Compare a forecast shuffled among
proposals at the same opening with the correctly paired forecast.
Each row gives **shuffled → paired** in population percentage
points. Neural columns use dedicated cost predictions. Lower is
better.

| Paired forecast test | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|
| Withdrawal effect, absolute error | 8.056 → 5.798 | 6.939 → 5.668 | 7.626 → 5.843 | 4.271 → 4.034 |
| Staff and maintenance, missed population | .186 → .296 | .147 → .113 | .281 → .186 | .206 → .152 |
| Whole program, missed population | 1.525 → 1.672 | 1.436 → 1.377 | 2.119 → 1.266 | 1.273 → 1.049 |

All six neural fits improved at estimating what happens when all
stewards return to farming. Of those six, four improved on staffing
and maintenance, and three improved on the complete menu. The first
row averages 86 changed requests equally. The last two rows weight
240 openings by their current population. Withdrawing stewards hurt
on every material case. That makes learning *how much* the village
loses a more revealing test than guessing which direction it goes.

### A good estimate of cloth production can miss the value of tools

In the [textile test](THREE_GRAPH_TEXTILE_INPUTS.md), leave all
workers and the cloth order in place. Remove a request for hand
tools. Does cloth production fall because tools run out, or rise
because the same people can now make cloth? Of 986 staffing cases
at 275 openings, it fell in 180 and rose in 26. The remaining 780
changed by at most .00001 units. The native cloth forecast midpoint
did not move in 127 of the 206 cases where the output changed.

The table shows mean absolute error in percentage points of cloth
requested. Give each opening one vote split across the staffing
alternatives. The first two rows measure how well the model predicted
the amount produced. The last row measures how well subtracting
the two predictions estimated the effect of the edit. All models
here learned from orders that included the tools. The arrows add
the public outlook to the requested work.

| Question about the cloth order | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|
| With tools requested | 15.67 → 10.89 | 16.56 → 11.55 | 16.28 → 11.68 | 16.80 → 10.92 |
| With tool request removed | 15.88 → 9.72 | 16.56 → 9.99 | 15.98 → 10.59 | 18.02 → 11.48 |
| Effect of removal | 5.32 → 5.06 | 5.59 → 5.16 | 6.03 → 5.48 | 5.34 → 5.03 |

Predicting no change scored 3.90 points. The public midpoint
difference scored 2.88. All 36 neural estimates of the change,
including an extra capacity estimate and a second output scale, lost
to zero. The [paired practice test](THREE_GRAPH_INPUT_PRACTICE.md)
adds explicit examples of canceling the upstream order and checks
transfer to a new edit that retains a quarter of the tools.
With a public capacity estimate, all six fits trained to predict
the change directly with absolute loss beat zero on both edits.
On removal the errors were 3.51, 3.36 and 3.25 points for graph,
flat and combined. The public midpoint still did better on average.

### Learning which occupation to staff

The [crew comparison](THREE_GRAPH_WORK_OUTLOOK.md#what-changed-the-choice-of-occupation)
offers 3,386 staffing alternatives across 315 openings. Change the
order of the same jobs and choose an occupation again. Loss sums
the fractions of requested jobs missed compared to the best choice,
with credit for each job capped at one. Lower is better. The first
three rows train on complete and empty lists. The fourth adds
permuted and partial lists, doubling the examples per update.

| Training for job priorities | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|
| Requested quantities | .2937 | .2652 | .2778 | .2430 |
| Add public estimates | .1255 | .1305 | .1243 | .1555 |
| Predict a correction to those estimates | .0987 | .0989 | .1012 | .0811 |
| Add practice with changed lists | .0674 | .0698 | .0721 | .0655 |
| Correct on both sides of a reversal | 40.6% | 40.6% | 39.4% | 48.2% |

The last row scores the fourth treatment on the 85 cases where
the better assignment changed. The public midpoint alone missed
.1099 but got both sides right 46.2% of the time. All three models
learned to avoid more costly errors while still missing many of
the switches. The earlier numbers below use different inputs.

### When the action changes what the score measures

At the earliest three starts in repeated play **33 of 48 owners**
could not issue an economic plan. They had residents. They lacked
the [technology access](THREE_GRAPH_FORECAST_PLAY.md#who-can-ask-for-a-workforce-forecast)
that enables that plan. A per-job forecast cannot distinguish
their choices. We added public estimates of what a settlement or
party could obtain at different locations. We also compared
identical fitting inputs with and without 9,636 additional
programs that change one subject at a time.

* **Where to fish.** Across the six greedy policies the owner
  obtained 2.57 more food per 100 units of opening need when
  choosing among Fish orders after both changes. Of that, 2.01
  was party foraging and .03 was catch. Party travel can differ
  between two Fish orders. Holding the destination fixed and
  changing only the water target raised catch by .66 on average.
  [The source breakdown](THREE_GRAPH_MOVEMENT_RETURNS.md) also
  shows how a few decisions can dominate the average.
* **How many people to send.** Keeping those inputs and all
  27,170 fitting programs, we compared two six-question losses.
  Adding [comparisons within a single decision](THREE_GRAPH_CONDITIONAL_RETURNS.md#comparing-orders-for-the-same-settlement-or-party)
  reduced the expected loss from sampled dispatch choices after
  a native continuation from 13.25 to 6.36 people per 100 initial
  residents. All six fits improved. Five of six got worse at
  obtaining food with a Fish order.
* **Which demand was met.** In the same dispatch decisions,
  switching the greedy question from first population to smallest
  first unmet demand reduced the reported shortfall from 42.76 to
  21.05 per 100 units of opening need. In the same units, required
  food fell from 150.62 to 123.00 and the amount covered fell
  from 107.86 to 101.96. The requirement
  includes a growth allowance that responds to current decisions.
  After the next decision the population was 103.55 versus 142.06
  per 100 starting people. Trees also lost population. Keep
  [service, requirement and growth](THREE_GRAPH_CONDITIONAL_RETURNS.md#why-fewer-unmet-meals-can-mean-less-food)
  visible separately.

### When the same policy keeps making decisions

In [408 early deployments](THREE_GRAPH_CONDITIONAL_RETURNS.md#do-movement-forecasts-improve-six-consecutive-decisions)
we followed each world for another six decisions, about 119 years.
The destination forecasts plus extra practice moved sampled
closing population from 50.23% to 51.38% of native. Three fits
improved and three regressed. Better decisions about dispatch size
alone did not produce reliable gains across whole programs.

**Changing the question mattered more.** Each entry below is
closing population as a percentage of the corresponding native
world. Each neural column uses the same two fits trained to compare
orders for the same subject and samples the indicated question.
Trees maximize their forecast. All columns use the same three
starts. Uniform sampling reached 31.54%.

| Question on each new turn | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|
| Early · first population | 53.22 | 49.88 | 52.61 | 61.05 |
| Early · first food | 57.08 | 59.80 | 58.44 | 58.07 |
| Early · second population | 52.35 | 53.13 | 47.25 | 59.47 |
| Early · minimum unmet demand | 16.39 | 18.71 | 17.22 | 10.79 |

Across these actors and the pooled lesson, asking for first food
instead of first population raised final population in 35 of
36 pairs. It lowered average quality of life in 24. Minimizing
the shortfall raised cumulative percentage coverage in 32 pairs
while reducing the physical amount of demand met, person-years
and final population in all 36. The [food accounts](THREE_GRAPH_CONDITIONAL_RETURNS.md#what-the-villages-actually-received)
show exactly how the denominator changed. These comparisons reuse
the same three histories. They identify a risk in the target
definition across architectures.

## Where the forecasts still fail

The most revealing cases hold almost everything fixed and change
which action pays. A small average error can hide a systematic
failure to switch.

| Challenge | Graph | Flat | Combined | Control |
|---|---:|---:|---:|---|
| [Farming versus a distant herd](THREE_GRAPH_UNEVEN_FIELDS.md), right on both sides of 84 reversals | 5.95% | 5.36% | 4.76% | Plain trees 19.05% |
| [Crew with the same jobs in reverse order](THREE_GRAPH_DELIVERY.md), right on both sides of 85 reversals | 2.35% | .59% | 1.76% | Trees with links 1.18% |
| [Crew with different jobs](THREE_GRAPH_DELIVERY.md), right on both sides of 117 reversals | 21.79% | 20.94% | 13.68% | Trees with links 27.35% |
| [Recurrent supplier forecast](THREE_GRAPH_TRADE_EVIDENCE.md), average later bid loss on active histories | .407 | .470 | .436 | Last purchase rule .184 |

The first row uses the sign of the predicted harvest advantage
without requiring a minimum predicted margin. The crew rows use
public occupation and production links with the original full
and empty job lists for supervision. A common random ordering
breaks ties. These are forecasts of physical differences from
different studies. The supplier row measures score forgone per
bid in exchange units, with lower values better.

* On the newer field grid the earlier gains from explicit products
  largely vanished. The [controlled pairing study](THREE_GRAPH_LOCAL_CHANGES.md)
  holds training observations fixed and varies how far apart paired
  production states are.
* [First-turn delivery](THREE_GRAPH_DELIVERY.md) measures quantities
  delivered in the focal settlement. Increasing measured labor across
  the owner over two decisions left initial output unchanged in
  576 of 1,435 transfers. The [work outlook experiment](THREE_GRAPH_WORK_OUTLOOK.md)
  distinguishes understanding an order from projecting its delivery.
* Of 1,089 conflicting price choices after a supplier change, 354
  still had identical public histories. No memory can recover hidden
  terms in these pairs. On the other hand, when only older receipts
  in the recorded tape differed, there were 88 job comparisons
  from 11 starts. Swapping the old payments raised the last-purchase
  rule's loss from .004 to 1.491. The three recurrent cost heads
  scarcely reacted. Other current state also differed on those
  starts. This tests dependence on input history.

## Can the actor actually use the information?

At 384 matched openings, asking each actor to rank four of its
own [fresh draws](THREE_GRAPH_SAMPLING.md) increased first population
per opening resident. The [shortfall analysis](THREE_GRAPH_SHORTFALL.md)
takes the deficit against the native answer at each opening before
averaging. Its last column counts the fraction of **remaining
deficit** that even knowing the exact outcomes of the four would
leave. This differs from subtracting means because the latter lets
gains elsewhere offset losses.

| Actor and own ranking | First draw | Selected of four | Best of four in hindsight | Unrecoverable with these orders |
|---|---:|---:|---:|---:|
| Graph | 1.0201 | 1.0433 | 1.0637 | 73.9% |
| Flat | 1.0190 | 1.0421 | 1.0638 | 71.1% |
| Combined | 1.0181 | 1.0441 | 1.0633 | 74.4% |
| Trees | 1.0369 | 1.0560 | 1.0693 | 79.8% |

Native averaged 1.0925 on these same decisions. Each comparison
lets the native planner use its own actions. It can exceed all
four, tie them or do worse. The 144 towns and 240 map openings
have very different sources of loss. Eleven map openings use the
reserved player slot. See the [access audit](THREE_GRAPH_PARTICIPATION.md).

An example of the upstream problem is the [ordinary choice to stay
or move](THREE_GRAPH_GATE_WEIGHT.md). A mobile program may contain
no editable herd target. Even hindsight missed 36.31% of meals on
103 such low-stock orders. It missed .335% on the 521 editable
ones when minimizing unmet need. In the [paired household
test](THREE_GRAPH_FRESH_HOUSEHOLDS.md), rerunning the choice with the
learned link and using the same public calculation for the herd target
brought the three actors below 3% each. Staying can also mean giving
up a valuable migration. These short-run results do not authorize
blocking movement or forcing a change in the herd.

In [4,416 short continuations](THREE_GRAPH_FRESH_HOUSEHOLDS.md#results-after-six-decisions)
the initial intervention reduced cumulative unmet food at low stock
from 127–134 to 74–78 units, compared with 79 for the native opening.
Native ate more and ended with more people and animals. Averaging
across reserves reversed the shortage comparison. All three variants
missed 36–38 units, compared with 35 for native. Only the first
decision used the learned intervention.

### Sending forecasted job returns to the workforce decoder

In the [job experiment](THREE_GRAPH_CREW.md#does-a-predicted-return-actually-move-people),
connect predicted job returns to the amount of labor proposed for
each eligible occupation. Compare with the same fitted actor and
sampling keys with this one connection muted. The Elder can still
hold its workforce, move, or draw new shares. Each row has 768
paired draws. Active counts decisions reaching the staffing draws,
and Changed counts differences in actual integer assignments.

| Actor with job forecasts | Active | Changed | First food gain in points of need | Closing population gain in points | Closing people per initial resident |
|---|---:|---:|---:|---:|---:|
| Graph workforce | 204 | 195 | .206 | .058 | 1.1582 |
| Flat workforce | 178 | 168 | .371 | .067 | 1.1623 |
| Combined workforce | 210 | 204 | .606 | .091 | 1.1644 |

Gains average all openings, including unchanged draws. Both starts
of each actor improved on first food, first population and population
after the native continuation. In 351 of 567 changed assignments,
another instruction also changed, usually extraction or expansion.
These are effects through the full decoder. Closing population rose
on 74 of 2,304 comparisons and fell on 26. The tree proposer ended
at 1.1837 and native at 1.2078. The learned connection reached the
actions but closed little of that gap. Comparing separately trained
models with the earlier pooled actors, only combined finished with
more people.

## When imitation improves and outcomes deteriorate

The original supervised loss weighted a mode decision less if the
resulting program contained many instructions. On the fitting
sample, 81.2% of active teacher choices chose to manage the economy.
Weighting by reciprocal length reduced the effective share to
19.9%. The [likelihood experiment](THREE_GRAPH_LIKELIHOOD.md)
compared that objective with two alternatives. Each cell gives the
original, constant and separate weighting, in that order.

| Direct sampler | Mode log loss | Settled exchanges | Unmet food | People after two decisions per opening resident |
|---|---:|---:|---:|---:|
| Graph orders | 1.121 / .664 / .636 | .096 / .180 / .185 | 14.96% / 17.02% / 16.38% | 1.1589 / 1.1399 / 1.1462 |
| Flat orders | 1.183 / .661 / .652 | .105 / .182 / .177 | 15.78% / 17.09% / 16.66% | 1.1662 / 1.1505 / 1.1416 |
| Combined orders | .985 / .651 / .643 | .112 / .180 / .163 | 15.68% / 17.02% / 16.56% | 1.1622 / 1.1446 / 1.1415 |
| Tree orders | — | .168 | 14.68% | 1.1837 |
| Native orders | — | .070 | 12.00% | 1.2078 |

Log loss is in nats on the 315 inspection settlement choices with
alternatives. The other columns average all 384 openings. **All
twelve paired comparisons** improved log loss, traded more, missed
more food and supported fewer people. The increase in average food
received came with more slaughter in towns. On generated maps food
received fell in each paired mean. The [decoder intervention](THREE_GRAPH_MODE_CROSS.md)
separates the mode decision from its downstream choices, and the
[joint deployments](THREE_GRAPH_DEPLOYMENT.md) repeat decisions
over physical time. Neither experiment determines the social value
the Elder should optimize.

## Reading the remaining experiments

### Repeating the decision over a century

These earlier controllers use different proposals, training
and features from the [forecast deployments](#what-happens-when-the-same-elder-keeps-control).

Each cell is closing population as a percentage of the matched
native result, averaged across nine starts. Native is 100%. Direct
actors draw a program including economic management, work, movement
and trade. Menu selectors choose one of a set of explicit programs
that also includes preserving service and work commitments.

| Repeated controller | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|
| [Direct sampler, pooled](THREE_GRAPH_DEPLOYMENT.md) | 43.76% | 40.61% | 39.48% | 47.90% |
| [Menu, first food](THREE_GRAPH_CONTINUITY.md) | 55.69% | 50.05% | 51.15% | 53.20% |
| [Menu, first population](THREE_GRAPH_CONTINUITY.md) | 63.82% | 61.85% | 62.62% | 63.49% |
| [Menu, first population at turn 51](THREE_GRAPH_CONTINUITY.md#dependence-on-the-starting-economy) | 91.7% | 87.8% | 86.3% | 91.9% |

The final row is the three latest starts only. All rows cover six
decisions, with about 79 years at turn 51 and 101 years averaged
over the full sample. For the menu, neural rows use the dedicated
cost head with service features. The final three rows use the same
fitted models. The first row instead uses the independently trained
direct actors. The tree baseline also differs between these two
settings. Its direct policy chooses a sampling profile, while its
menu policy predicts the consequence of each proposed order.

Changing the selection target from food to population helped in all
twelve paired neural cost comparisons, including the plain inputs.
With population as the target, the cost readout improved on the
absolute readout in eleven. The same six-decision test with fixed
workforce, repeated requests and both types of maintenance reached
56.3% across all starts and 86.5% at turn 51. The ability to retain
an established economy helps explain the mature-start result.
This comparison does not isolate the value of any individual input.

In the separate [two-decision intervention](THREE_GRAPH_MODE_CROSS.md)
the choice to manage the settlement accounted for 70% of the
population reduction under equal opening weights and 84% under
starting population weights. That share fell to 44% with equal
weights and Pangaea removed. Both the frequency of choosing
management and the quality of subsequent plans deserve testing.

### Other decisions

* [Which outcomes can the actor steer?](THREE_GRAPH_PRIORITIES.md)
  Change the requested objective while keeping the opening and
  sampling keys fixed. Across [59,136 fishing comparisons](THREE_GRAPH_PRIORITIES.md#what-actually-changed-the-fishing-return),
  we exchanged settlement, existing party and civic orders. For
  the conditional graph, 83% of the extra catch in towns came from
  choosing a different destination when both orders moved the
  settlement. On maps, existing parties accounted for 73%. This
  provides little evidence of improved staffing.
* [Changing the occupation](THREE_GRAPH_CREW.md) and [changing the
  work list](THREE_GRAPH_WORK_ORDERS.md) separate the person moved
  from the orders that could use their work.
* [Public action forecasts](THREE_GRAPH_PREVIEW.md) cover food,
  construction and exchange. The [service forecast](THREE_GRAPH_SERVICE_RETURNS.md)
  estimates how much protection could be lost if a project receives
  workers who previously kept civic institutions running.
* The [textile comparison](THREE_GRAPH_TEXTILE_INPUTS.md) tests
  whether another toolmaker can produce more cloth than another
  weaver by supplying tools to the existing workforce.

## Architecture implications

The [paired error analysis](THREE_GRAPH_SHARED_ERRORS.md) found
that **98 of the 211** wide menus with different population
outcomes defeated all six linked fits. None ranked a best order
first, even in a tie. **Across all 384 openings**, the six
fits averaged a deficit relative to native of 6.99 people per
100 starting people, counting shortfalls before averaging.
Of that, 3.11 came from missing offers, 1.67
persisted across all six after allowing for the missing offers,
and 2.21 depended on which fit acted. The average difference
in loss between architectures across all 384 openings was 2.51
people per 100, close
to the 2.48 difference between initializations. Those last two
numbers measure differences relative to the best offered order.

With destination information and the extra practice, 18 cases
where all six missed the best order gained at least one fit
that ranked it first. Six new cases lost that property. This is
the matched change from 99 to 87 shared misses within the
movement experiment, which uses a revised treatment of returning
workers.

The evidence identifies several failures shared by all three models.
Keep all three comparators for pretraining. The [routing test](THREE_GRAPH_ROUTING.md)
and [message delivery test](THREE_GRAPH_MESSAGE_SCOPE.md) found that
the recipient of a message can matter, especially on maps. Averaging
also changes how much values vary. Neither comparison shows a general
graph advantage. The flat network and simple arithmetic often benefit
from the same economic information. Inspect switches, error size,
conditional likelihood, resulting requests and realized consequences
separately before interpreting a lower prediction error as better play.

Use the [coverage ledger](THREE_GRAPH_COVERAGE.md) to distinguish
technologies available from jobs actually executed. No procedure here
enumerates all continuous orders. Physical results are tied to the
[Direct Elder simulator](https://github.com/GeeseGaggle-211/Anthropocene/commit/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2).
The [coastal comparison](THREE_GRAPH_COASTAL_MARKETS.md) uses a
different engine and remains separate. The linked pages give
reproduction steps and the [numeric archives](../evidence/three-graph-elder/opportunity)
contain the inspection data. Run `python -m pytest tests/test_forecast_index.py`
to check the tables against the published reports without
installing the simulator or running a training job.
