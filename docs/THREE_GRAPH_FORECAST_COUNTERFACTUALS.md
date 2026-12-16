# What does the Elder miss at a real joint decision?

At the middle start, 43 of 70 owners had no offered program that
matched native first population, even against the original native
opponents. At the latest start that count was nine or ten of 75.
See [what the offers allowed](#what-was-available-against-native-opponents),
[selection on the same offers](#choosing-a-program-against-native-opponents)
and [transfer from single-party practice](#transfer-after-practice-on-individual-orders).

## Protocol before collecting the unilateral responses

The [repeated test](THREE_GRAPH_FORECAST_PLAY.md) changes every
player at once. Most [supervision](THREE_GRAPH_PREVIEW.md) changes
one player against native opponents. Making the action space larger
can change both the useful options and the difficulty of selecting
one. Separate these effects **on the same states and same options**.
Use a fixed inspection exercise with no additional fitting.

At each of the nine saved starts take all 193 owner decisions across
starts. Use the two sets of submissions and all frozen scores from
the [opening replay](THREE_GRAPH_FORECAST_PLAY.md#what-can-change-at-the-first-decision).
Take the union separately for each owner, including prices, parties,
work, priorities and ordinary orders. Resolve the 6,057 distinct
proposals plus a native reference per owner with every other player
automatic. Check the physical world fingerprint before resolving,
the native world totals against the longer replay and each workforce
against its receipt. Take actual outcomes including new daughters,
then continue one more decision with the same explicit native
handback rule used for [rival interventions](THREE_GRAPH_RIVALS.md).
The automatic comparison is never an extra option given to the actor.

For one start with native first closing population $N$, let $P_i(a)$
be owner $i$'s first closing population when only that owner requests
$a$. Let $A_i$ be the original or the pretraining proposal set and
$a_i$ the actual submitted program for one of the 84 controllers.
Use the same program, including the same categorical draw. Define

$$
B=\frac{\sum_i\max_{a\in A_i} P_i(a)}{N},\quad
S=\frac{\sum_i P_i(a_i)}{N},\quad
J=\frac{\text{population after all submit together}}{N}.
$$

Report all terms of

$$
1-J=(1-B)+(B-S)+(S-J).
$$

* $1-B$ compares native with the best options in hindsight.
  Also sum owner-specific positive shortfalls and positive surpluses
  separately. They can cancel.
* $B-S$ is the nonnegative loss from ranking and sampling within
  this set against native opponents.
* $S-J$ is a **signed** difference after everyone acts together.
  It includes migration between players, competition, simultaneous
  trade, public goods and any differences in random draws caused by
  actions. A sum across separate counterfactual worlds cannot be
  played as one world. This accounting is not a unique attribution
  of causal responsibility.

Weight the nine ratios equally and retain maps and dates. Separate
the 33 owners lacking a workforce menu. Check first food received,
first population, and closing population after one native continuation.
For the [mobility experiment](THREE_GRAPH_MOVEMENT_RETURNS.md) also
score its fixed models on these first submissions, using only public
opening observations and estimates. Include all views and both
practice sets, the policy and difference predictions and the simple
controls. This is an inspection on a reused world stream, not a
training or model selection procedure. The current check cannot
explain a breakdown that only develops later in the trajectory.

### Reading the archived comparisons

Use the sum of each physical quantity divided by its native
counterpart for the same owners. Average those ratios over matched
starts. Within a start, a small camp therefore contributes less
population to the result than a large village. The only second
decision comparison uses the same explicit economic handback on both
sides. Check the second native population separately from leaving the
original native planner in control, since the two continuations can
differ.

For the original 84 controllers, `actual` is a realized submission
using the original public draw. Its food outcome is a consequence of
choosing for population. A difference from the highest possible food
there includes the choice of objective. `expected` integrates the
actual categorical distribution or the uniform tie over maxima.

For the movement fits, `top` is a uniform average over maximizing
scores. `expected` is the exact categorical expectation of the
learned choice head. Each has separate first population and first
food questions. Compare the old sampled policies in expectation with
the new expected population choices. Compare the older maxima in
expectation with the new population top choices. The movement
transfer scores use recorded alternatives. A separate
[early deployment](THREE_GRAPH_CONDITIONAL_RETURNS.md#early-deployment-protocol)
observes subsequent joint trajectories at the earliest starts.

## Reproduction

Use the [repeated openings](THREE_GRAPH_FORECAST_PLAY.md#reproduction-and-version-checks)
with their original public estimates, the [rival setup](THREE_GRAPH_RIVALS.md)
through `rival_collect prepare` and the
[movement fits](THREE_GRAPH_MOVEMENT_RETURNS.md#reproduction) scored
with `--opening`. Run the last command after both joint deployments
and their report.

```bash
tg=anthropocene_rl.three_graph
python -m "$tg.forecast_unilateral" "$lab/unilateral" --probe "$probe" --out "$out"
python -m "$tg.forecast_gap" "$lab/unilateral" --out "$out"
python -m "$tg.movement_transfer_report" "$lab/mobile" --out "$out"
python -m "$tg.forecast_decomposition" --out "$out"
```

The [collector](../src/anthropocene_rl/three_graph/forecast_unilateral.py)
uses the existing [rival fixture](../tools/CapitalProbe/RivalCases.cs)
in settlement mode. It binds the frozen joint owner roster to the
world fingerprint and replays the native benchmark. The
[first report](../src/anthropocene_rl/three_graph/forecast_gap.py)
verifies the native births, deaths, receipts, date and people
including daughters. The
[transfer report](../src/anthropocene_rl/three_graph/movement_transfer_report.py)
binds all predictions to those orders. The
[decomposition](../src/anthropocene_rl/three_graph/forecast_decomposition.py)
matches the archived responses and the joint trajectories by their
starting save. No actor receives the fingerprint or other
participants' actions.

## How far does one joint submission carry?

Pretraining generally asks about one owner's intervention against
native opponents. The first [early deployments](THREE_GRAPH_CONDITIONAL_RETURNS.md#early-deployment-protocol)
showed that the population gap could grow after the first order.
We therefore added one comparison to the design above. Fix the
following analysis before executing this continuation. This is
a diagnostic after seeing some repeated trajectories.

1. For every one of the 1,512 general and 408 additional early
   trajectories, recover the actual first submissions from the
   archived public menus and scores. Restore the same starting
   save. Dispatch the identical **joint** order for all owners
   simultaneously. Check the order receipts and compare rosters,
   work audit, elapsed duration and physical accounts available in
   the replay. Require agreement with uninterrupted learned play
   on all recorded first-decision fields.
2. For decisions two through six return every then-active owner
   to the ordinary [DecisionHost native path](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Tools/DecisionHost/Program.cs#L263-L311)
   including successors. Keep existing commitments and the actual
   social, demographic and economic consequences. No edits to a
   camp, price schedule, calendar or reserve. The native planner
   can choose an ordinary order on any of these turns. This
   differs from forcing an explicit economic order at every eligible
   settlement, as in the second step of the unilateral study.
3. Reuse a resolution only when the starting identity and
   **entire** joint submission agree. Retain each controller's
   weight when averaging. Check fully native replays against all
   nine references separately. No policy sees any of these future
   observations or returns. No refitting.

Let $N$ be the population after six native decisions. Let $R$ be
the population after the tested order and five native decisions,
divided by $N$. Let $P$ be the final population under continued use
of the same controller, divided by $N$. On every matched start,

$$
1-P = (1-R) + (R-P).
$$

The first term is the residual deficit under a common planner.
The second measures the change attributable to **the entire
continuation rule** from the same first result. Both can be
negative. This intervention cannot separate subsequent changes
in state from the responses to those changes. A strong recovery
under native continuation would not by itself demonstrate an
optimization failure, reward misalignment or forgetting.

Report first, intermediate and final ratios and cumulative
person-years. Keep both proposal generators, both selection rules,
all neural fits, all simple controls, dates and maps. No repeated
selection within the native continuation. Inspect actual elapsed
time because a matched decision count need not match the calendar.

### When the native planner cannot continue

We encountered a rejected native step after an accepted joint
order during collection. We added the following rules at that
point, before scoring the full comparison.

* Preserve the last accepted ledger, terminal fingerprint, next
  roster, calendar and failed decision number. Require the first
  order and its results to match the repeated path even for these
  cases. A refused initial order or an unexpected protocol error
  stops the collector.
* Record a missing continuation and missing decomposition as
  JSON nulls. Keep the observed repeated trajectory. Only an
  actual extinction gets zeros for subsequent population. The
  original repeated-play study retains all its completed runs.
* For any comparison of continuation rules, use the same starts
  for both terms and every fit or controller compared. Also show
  the intersection across all 168 general controllers. Report
  which orders lost coverage. A rejection may depend on the
  opening order, so missing outcomes can bias this comparison.

### Reproducing the continuation comparison

Finish the [general deployments](THREE_GRAPH_FORECAST_PLAY.md#reproduction-and-version-checks)
and the [early comparison](THREE_GRAPH_CONDITIONAL_RETURNS.md#how-the-early-trajectories-are-checked)
for the combined report. Use the same executable that created the
WEGO save files. The first group can run as soon as the original
frozen public scores are available, omitting `--early`. Adding
`--early` later checks existing resolutions and includes the
additional profiles.

```bash
python -m "$tg.one_order" "$lab/wego" --probe "$probe" --out "$out" --early
```

Use the [offline replay](#offline-diagnosis-of-a-rejection) below
to include the native diagnostics before publishing the report.
For an analysis of the physical accounts alone, the report command
also works without the optional `--trace-log`.

For separate workers add `--parts 2 --part 0` and `--parts 2 --part 1`
to the first command. Partition by the digest of the entire
submission. Worker zero checks the native replay of every start,
including the terminal checkpoint, with no manual decisions.

The [collector](../src/anthropocene_rl/three_graph/one_order.py)
restores integer keys on the dictionary of party instructions
after reading JSON. It verifies the canonical order hash before
submitting it. The same [receipt audit](../src/anthropocene_rl/three_graph/wego_probe.py#L53-L85)
checks workforce totals and ordinary orders as in continued play.
The [comparison](../src/anthropocene_rl/three_graph/one_order_report.py)
binds the entire first log, sampling metadata and physical interval
to the repeated trial. The [tests](../tests/test_one_order.py)
cover a missing successor, a changed receipt, early extinction,
misaligned first outcomes, the sign of a recovery and the party
identifier round trip.

## What was available against native opponents?

Both generators offered 4,497 distinct programs after deduplicating
within each owner and opening. They had 2,937 in common and
6,057 in their union. We resolved that union and the 193 matched
automatic references. Adding the opening populations, first
closing populations and first receipts of the native owners
reproduced the nine corresponding native world totals.

Each of the following percentages divides a sum of outcomes by
the native result for the same owners at the same start. Then
average the start ratios equally. Separately optimize each
physical quantity over each owner's menu with hindsight.
Original uses the deployment profiles. Pretraining centers
workforce and production proposals on visible prior quantities.
With and without refer to the availability of at least one
economic plan at the first three starts.

* Varies counts owner decisions that change first population
  across programs. Below counts those whose best first
  population is below native.
* Loss and surplus are the positive shortfall and excess in first
  population, each summed separately across owners, as percentages
  of native. The best ratio is 100 minus loss plus surplus.
* Food is first receipts. Later is population after one more
  native decision with explicit economic handback. Their best
  programs can differ from the best for first population.
  Adding outcomes in separate worlds does not construct a
  feasible joint order.

| Generator and prior decisions | Owners | Offers | Varies | Below | Loss | Surplus | Best first | Best food | Best later |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original · all | 193 | 4497 | 168 | 59 | 3.16 | 2.61 | 99.45 | 113.24 | 106.87 |
| Original · 6 | 48 | 729 | 26 | 6 | 3.68 | 1.54 | 97.86 | 134.21 | 108.31 |
| Original · 21 | 70 | 1746 | 68 | 43 | 5.49 | 1.89 | 96.40 | 102.84 | 105.27 |
| Original · 51 | 75 | 2022 | 74 | 10 | 0.32 | 4.39 | 104.08 | 102.67 | 107.02 |
| Original · 6 without | 33 | 428 | 13 | 0 | 0.00 | 1.35 | 101.35 | 128.68 | 110.89 |
| Original · 6 with | 15 | 301 | 13 | 6 | 10.21 | 2.46 | 92.25 | 150.23 | 105.18 |
| Pretraining · all | 193 | 4497 | 168 | 58 | 3.00 | 2.64 | 99.65 | 113.55 | 106.96 |
| Pretraining · 6 | 48 | 729 | 26 | 6 | 3.68 | 1.54 | 97.86 | 135.16 | 108.45 |
| Pretraining · 21 | 70 | 1746 | 68 | 43 | 5.03 | 1.98 | 96.95 | 102.71 | 103.71 |
| Pretraining · 51 | 75 | 2022 | 74 | 9 | 0.28 | 4.41 | 104.13 | 102.76 | 108.71 |
| Pretraining · 6 without | 33 | 428 | 13 | 0 | 0.00 | 1.35 | 101.35 | 128.68 | 110.89 |
| Pretraining · 6 with | 15 | 301 | 13 | 6 | 10.21 | 2.46 | 92.25 | 153.98 | 105.49 |

**The missing workforce menu is only part of the early problem.**
All 33 owners without the option could at least match native
first population. Only 13 saw any difference in that quantity
across their orders. First food varied for all 33 and later
population for 25. All six early owners unable to reach native
first population already had an economic option. With those
15 owners as the denominator, missing offers cost 10.21% of
their native first population before offsetting surplus.

For example, in Continents after 21 decisions, 20,006 people
grew to 21,761 under native control. The best original orders
in separate trials added to 20,783. Unattainable first population
totaled 1,313 across 15 owners. Another set of owners supplied
335 in surplus. The pretraining generator reduced the deficit
before surplus to 1,205. Subtracting a single pair of world
totals would hide the distribution of opportunity.

### Which continuation is being compared?

For the second decision of each solo trial, the [probe](../tools/CapitalProbe/RivalCases.cs#L93-L97)
asked all eligible camps to [enter economic management](../tools/CapitalProbe/LandscapeCases.cs#L27-L45).
That handback,
applied on **both** sides, can differ from leaving the original
native planner in charge. It differed on six starts. This table
is in people, without normalization.

| Map | Prior decisions | Uninterrupted native | Explicit handback |
|---|---:|---:|---:|
| Continents | 6 | 1,858 | 1,858 |
| Continents | 21 | 23,606 | 23,621 |
| Continents | 51 | 63,690 | 63,691 |
| Pangaea | 6 | 1,957 | 1,957 |
| Pangaea | 21 | 26,090 | 26,092 |
| Pangaea | 51 | 47,318 | 47,316 |
| Archipelagos | 6 | 1,832 | 1,845 |
| Archipelagos | 21 | 26,161 | 26,162 |
| Archipelagos | 51 | 53,031 | 53,031 |

## Choosing a program against native opponents

Each policy selects for **first population**. The first three
columns for each generator are expectations of first population,
first food and later population under its choice probabilities.
Draw uses the actual first program from the repeated experiment
but still resolves each owner separately. Every number is a
percentage of the corresponding native reference. Sample takes
the full categorical expectation, top averages the highest
policy scores and advantage uses the highest predicted advantage.
The five simple predictors use their top sets, including ties.
Neural rows average all six fits.

| Selection | First | Food | Later | Draw first | Pretraining first | Food | Later | Draw first |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 84.55 | 75.70 | 86.94 | 83.64 | 88.79 | 89.81 | 90.58 | 88.55 |
| Mean | 91.63 | 85.20 | 89.76 | 91.50 | 90.25 | 88.24 | 90.73 | 90.49 |
| Nearest | 97.03 | 97.98 | 95.66 | 96.36 | 97.46 | 100.90 | 95.76 | 96.82 |
| Ridge | 85.09 | 71.58 | 90.10 | 85.09 | 97.09 | 105.57 | 95.99 | 97.09 |
| Interaction ridge | 78.24 | 59.77 | 87.06 | 78.24 | 96.41 | 104.74 | 96.39 | 96.41 |
| Trees | 97.65 | 104.28 | 96.59 | 97.65 | 97.71 | 105.27 | 96.69 | 97.71 |
| Sample · plain | 93.13 | 92.46 | 93.38 | 94.32 | 93.71 | 97.25 | 94.21 | 93.74 |
| Sample · ledger | 94.10 | 89.81 | 93.26 | 95.14 | 96.06 | 97.66 | 94.57 | 96.23 |
| Sample · outlook | 92.61 | 87.21 | 92.72 | 93.03 | 95.13 | 96.80 | 94.28 | 94.84 |
| Sample · preview | 94.79 | 90.85 | 93.51 | 95.01 | 96.51 | 96.93 | 94.57 | 96.13 |
| Sample · linked | 95.43 | 92.80 | 94.17 | 95.94 | 96.79 | 97.65 | 95.01 | 96.83 |
| Sample · muted | 89.11 | 81.52 | 89.48 | 89.97 | 93.65 | 93.39 | 92.54 | 93.06 |
| Top · plain | 94.38 | 98.82 | 95.95 | 94.38 | 94.54 | 102.18 | 96.23 | 94.54 |
| Top · ledger | 95.08 | 93.38 | 94.63 | 95.08 | 97.61 | 101.09 | 95.89 | 97.61 |
| Top · outlook | 93.22 | 88.51 | 94.52 | 93.22 | 96.30 | 99.94 | 96.54 | 96.30 |
| Top · preview | 96.06 | 94.77 | 95.33 | 96.06 | 98.05 | 100.39 | 96.46 | 98.05 |
| Top · linked | 96.58 | 96.77 | 95.75 | 96.58 | 98.14 | 101.46 | 96.57 | 98.14 |
| Top · muted | 91.46 | 88.09 | 91.30 | 91.46 | 96.06 | 97.91 | 94.17 | 96.06 |
| Advantage · linked | 97.71 | 99.10 | 96.86 | 97.71 | 98.06 | 104.96 | 97.15 | 98.06 |

* On the pretraining profiles the linked sample gained 3.14
  percentage points over silencing its predictions. Compared with
  training independently on the same inputs the gain was 0.27
  points, favorable in six of six paired fits. With original
  profiles the gains were 6.32 and 0.64 points, favorable in six
  and five fits respectively. The small latter differences are
  calculated before rounding.
* Changing the generator increased interaction ridge from 78.24%
  to 96.41% for first population. The corresponding tree results
  differed by only .06 points. The degree of workforce change
  in the [submitted programs](THREE_GRAPH_FORECAST_PLAY.md#the-same-proposal-names-cover-very-different-labor-changes)
  also differs. This intervention changes how several parts
  of the program are drawn together.
* The mean best first population on pretraining profiles was
  99.65%. Selecting the largest linked score gave 98.14%, versus
  97.71% for trees. Selecting the highest dedicated advantage
  gave 98.06%. The mean differences are small relative to
  changes between dates. No new policy was trained from this test.

<details>
<summary>Linked decisions by architecture and initialization</summary>

The last two columns separate the two fits on first population.
Each row averages the matched ratios over nine starts.

| Generator, choice and encoder | First | Food | Later | First 73 | First 79 |
|---|---:|---:|---:|---:|---:|
| Original · sample · graph | 94.83 | 90.45 | 93.76 | 94.09 | 95.57 |
| Original · sample · flat | 95.76 | 94.55 | 94.49 | 95.40 | 96.12 |
| Original · sample · combined | 95.70 | 93.40 | 94.25 | 95.32 | 96.07 |
| Original · top · graph | 96.38 | 95.41 | 96.06 | 95.80 | 96.96 |
| Original · top · flat | 96.56 | 97.33 | 95.54 | 95.48 | 97.64 |
| Original · top · combined | 96.80 | 97.56 | 95.65 | 95.90 | 97.70 |
| Original · advantage · graph | 97.41 | 94.96 | 96.51 | 97.20 | 97.63 |
| Original · advantage · flat | 97.86 | 100.77 | 96.84 | 97.76 | 97.96 |
| Original · advantage · combined | 97.84 | 101.58 | 97.23 | 97.88 | 97.80 |
| Pretraining · sample · graph | 96.62 | 97.66 | 94.93 | 96.30 | 96.95 |
| Pretraining · sample · flat | 96.75 | 97.91 | 95.02 | 96.67 | 96.83 |
| Pretraining · sample · combined | 96.98 | 97.39 | 95.08 | 96.95 | 97.01 |
| Pretraining · top · graph | 98.17 | 101.74 | 96.95 | 97.96 | 98.38 |
| Pretraining · top · flat | 97.97 | 100.91 | 96.12 | 97.72 | 98.21 |
| Pretraining · top · combined | 98.28 | 101.74 | 96.65 | 98.46 | 98.09 |
| Pretraining · advantage · graph | 98.18 | 103.19 | 96.78 | 98.23 | 98.13 |
| Pretraining · advantage · flat | 98.06 | 105.73 | 97.22 | 98.14 | 97.97 |
| Pretraining · advantage · combined | 97.94 | 105.96 | 97.43 | 97.97 | 97.91 |

</details>

[All 84 scoring rules and native comparisons](../evidence/three-graph-elder/opportunity/forecast-unilateral.json)
can be reconstructed from the [per-owner responses](../evidence/three-graph-elder/opportunity/forecast-unilateral.json.gz)
and [frozen opening evidence](THREE_GRAPH_FORECAST_PLAY.md#what-can-change-at-the-first-decision).

## Transfer after practice on individual orders

We recomputed the choices of the [movement fits](THREE_GRAPH_MOVEMENT_RETURNS.md)
on these same 193 owner decisions, without changing a single offer.
A comparison against the initial linked fits also includes a
correction to the timing of returning labor. Use **same/prior
versus extra/projected** to compare the whole movement intervention
with timing held fixed. Same and extra denote the practice sets.
Prior includes the existing economic outlook, local adds destination
information and projected adds the public calculations.

On each generator, ask for first population and first food **in
separate decisions on the same menus**. For each question, the first
column gives the target outcome as a percentage of its corresponding
native total. The second column gives later population after selecting
for that question, again on a scale where native is 100. Uniform
breaks ties over all options. Other controls use top selection on
the extra practice set with projected inputs. Rule lacks a public
population forecast. The [archive](../evidence/three-graph-elder/opportunity/movement-transfer.json)
includes controls for the five other treatments and the
[public scores](../evidence/three-graph-elder/opportunity/movement-transfer.npz)
retain the order hashes.

| Choice | First people | Later | Food | Later | Pretraining first people | Later | Food | Later |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| same/prior · sample | 95.61 | 94.29 | 93.39 | 89.56 | 96.76 | 95.10 | 104.68 | 95.02 |
| same/prior · top | 96.91 | 96.55 | 94.76 | 89.81 | 98.08 | 97.41 | 107.13 | 95.61 |
| same/prior · advantage | 97.43 | 96.66 | 82.33 | 87.15 | 98.13 | 97.27 | 99.94 | 92.39 |
| same/local · sample | 95.81 | 94.30 | 96.16 | 90.67 | 96.86 | 95.00 | 106.15 | 95.48 |
| same/local · top | 96.96 | 96.23 | 97.19 | 90.80 | 97.97 | 96.74 | 108.61 | 95.91 |
| same/local · advantage | 97.66 | 97.00 | 90.79 | 90.00 | 98.37 | 97.16 | 102.01 | 94.24 |
| same/projected · sample | 95.83 | 94.18 | 96.16 | 90.79 | 96.90 | 94.97 | 106.24 | 95.37 |
| same/projected · top | 96.86 | 95.88 | 97.08 | 90.65 | 98.10 | 96.86 | 107.70 | 95.62 |
| same/projected · advantage | 97.77 | 96.70 | 87.10 | 89.83 | 98.24 | 97.14 | 102.07 | 94.18 |
| extra/prior · sample | 96.11 | 94.75 | 97.92 | 90.79 | 96.80 | 95.45 | 105.44 | 94.60 |
| extra/prior · top | 97.02 | 96.31 | 98.42 | 90.78 | 97.67 | 96.95 | 106.51 | 94.89 |
| extra/prior · advantage | 97.12 | 96.21 | 89.72 | 89.34 | 97.95 | 96.94 | 101.75 | 93.01 |
| extra/local · sample | 96.08 | 94.72 | 97.89 | 90.96 | 96.82 | 95.34 | 106.38 | 95.14 |
| extra/local · top | 97.32 | 96.63 | 98.59 | 91.52 | 97.79 | 96.82 | 106.92 | 95.36 |
| extra/local · advantage | 97.18 | 97.20 | 90.22 | 88.63 | 98.14 | 97.86 | 102.46 | 93.40 |
| extra/projected · sample | 96.22 | 94.37 | 99.28 | 91.93 | 96.87 | 94.97 | 106.90 | 95.36 |
| extra/projected · top | 97.43 | 96.33 | 100.33 | 92.70 | 97.80 | 96.61 | 107.72 | 95.75 |
| extra/projected · advantage | 97.34 | 97.27 | 86.73 | 89.46 | 98.22 | 97.90 | 102.52 | 94.13 |
| Uniform | 84.55 | 86.94 | 75.70 | 86.94 | 88.79 | 90.58 | 89.81 | 90.58 |
| Mean | 90.83 | 89.10 | 81.29 | 88.83 | 89.17 | 90.23 | 97.29 | 93.97 |
| Nearest | 97.51 | 96.61 | 106.51 | 95.87 | 97.82 | 96.62 | 106.74 | 96.11 |
| Ridge | 82.86 | 90.37 | 59.75 | 84.45 | 96.85 | 96.75 | 103.93 | 95.14 |
| Interaction | 78.58 | 86.73 | 65.30 | 87.71 | 96.63 | 96.38 | 101.75 | 94.71 |
| Trees | 98.32 | 96.51 | 103.09 | 93.23 | 98.41 | 96.58 | 107.61 | 94.67 |
| Rule | — | — | 88.91 | 91.71 | — | — | 101.29 | 94.72 |

The new practice and inputs had more consistent benefits for
food than population. With the pretraining generator the sampled
food question gained 2.22 points in first food and .35 in later
population on average. Both improved in all six. On the population
question first population rose just .12 points and later population
fell .13. Choosing the top population score lowered first population
by .28 points and later population by .80. The advantage estimate
moved both in the other direction, by .09 and .63.

These results also differ among owners at the earliest starts.

* For the 33 without a plan, sampled first population rose from
  99.82 to 100.38 in the six-fit mean, with all six improving.
  Later population changed from 98.52 to 98.57. Two fits improved
  there. Maximizing the first population score instead reduced
  the later mean from 102.13 to 100.98. Using the advantage
  estimate moved it from 101.92 to 104.24.
* For the 15 with an economic option, the corresponding sampled
  first population on the pretraining profiles changed from 87.39
  to 87.10. Later population fell from 87.31 to 86.21. On the
  same menus, maximizing the policy score moved later population
  from 98.81 to 94.14 and the advantage selection from 98.96 to
  98.53. The offered orders and the selection rule both matter.

<details>
<summary>Transfer by encoder, generator and selection rule</summary>

First and later population here follow a first population request.
Food follows a separate first food request. Before and after
use the two movement treatments just described.

| Generator, rule and encoder | First before | First after | Later before | Later after | Food before | Food after |
|---|---:|---:|---:|---:|---:|---:|
| Original · sample · graph | 94.83 | 95.60 | 93.65 | 94.04 | 91.34 | 99.85 |
| Original · sample · flat | 96.22 | 96.41 | 94.65 | 94.25 | 94.24 | 98.57 |
| Original · sample · combined | 95.78 | 96.65 | 94.56 | 94.82 | 94.58 | 99.43 |
| Original · top · graph | 95.96 | 97.04 | 94.50 | 95.94 | 92.43 | 101.78 |
| Original · top · flat | 97.73 | 97.50 | 97.81 | 95.84 | 95.58 | 99.56 |
| Original · top · combined | 97.03 | 97.75 | 97.35 | 97.21 | 96.27 | 99.65 |
| Original · advantage · graph | 97.06 | 97.36 | 97.09 | 96.82 | 84.21 | 87.54 |
| Original · advantage · flat | 97.58 | 96.86 | 96.58 | 97.35 | 84.64 | 87.51 |
| Original · advantage · combined | 97.66 | 97.81 | 96.31 | 97.64 | 78.14 | 85.15 |
| Pretraining · sample · graph | 96.69 | 96.76 | 94.93 | 94.93 | 103.73 | 106.17 |
| Pretraining · sample · flat | 96.84 | 96.93 | 95.09 | 94.73 | 105.20 | 107.38 |
| Pretraining · sample · combined | 96.74 | 96.93 | 95.28 | 95.25 | 105.11 | 107.16 |
| Pretraining · top · graph | 98.22 | 97.98 | 95.86 | 96.64 | 106.74 | 107.80 |
| Pretraining · top · flat | 98.12 | 97.88 | 97.98 | 95.94 | 107.28 | 107.96 |
| Pretraining · top · combined | 97.91 | 97.55 | 98.38 | 97.26 | 107.37 | 107.40 |
| Pretraining · advantage · graph | 98.25 | 98.38 | 97.72 | 97.56 | 98.78 | 104.54 |
| Pretraining · advantage · flat | 97.99 | 98.09 | 96.80 | 98.10 | 101.21 | 100.94 |
| Pretraining · advantage · combined | 98.15 | 98.18 | 97.29 | 98.05 | 99.84 | 102.08 |

</details>

The first and later population ratios use different native
denominators. The later result includes the intervening automatic
orders of every owner. It is not an estimate of repeatedly choosing
that objective.

## A legal grazing choice can outlive visibility

On Continents after 21 decisions, the mean predictor with
original proposals selected a legal joint order. One component
set pasture destination 2597 for camp 20, owner 6, with 56% away
time. A keyed draw broke a tie among 15 of this owner's 23
programs. The selection reveals no preference among those 15.
The submission digest is
`e7b46297d44583619d2f5d40afbae0cd14ab015a19bedf1857b729261037ba2b`.
Both continued play and the one-order experiment accepted it.
When all players returned to native control the next **two**
decisions succeeded. The third automatic decision failed.

| Turn before resolution | Camp tile | Population of camp 20 | Husbandry | Sees 2597 | Reachable distance | Native step |
|---|---:|---:|---|---|---|---|
| 23 | 2217 | 489 | Yes | Yes | 4 | Accepted |
| 24 | 2217 | 665 | Yes | Yes | 4 | Accepted |
| 25 | 2217 | 799 | Yes | No | No visible route | Rejected |

The distance limit stayed at four. The [persisted policy](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/EconomicIntents.cs#L98-L101)
entered the [automatic plan](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnPlanning.cs#L460-L476)
again. The planner [rebuilds the reachable set](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnPlanning.cs#L483-L500)
from [visible traversable tiles](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/PastureEconomy.cs#L66-L81).
Turn 25 failed the [destination check](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/EconomicIntents.cs#L87-L88).
The [host](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Tools/DecisionHost/Program.cs#L138-L152) sends back only
`rejected`. In a separate privileged replay the underlying
exception was `Invalid automatic economic plan: Pasture destination must be known reachable land within the local travel range.`
The replay reproduced the full prefix and last good checkpoint
fingerprint. The fully native reference from the same start
completed all six decisions.

A separate replay for `sample_flat_outlook-79` with the original
proposals confirmed the same failure at the same turn. Camp 20's
accepted pasture receipt matched every requested field. Four
other camps also requested specific destinations. All four still
had visible routes at turn 25. Only camp 20 had lost its route.
The camp had 795 residents then in this branch. Different
joint submissions can expose the same failure.

Visibility of the destination by itself also proved insufficient.
On early Pangaea with the original proposals, the sampled graph
policy with linked predictions and initialization 79 requested
pasture 1171 for camp 9. Before the first native decision the route from
home 1263 was four steps. At the next decision home had moved to
1262. The destination was still visible, but the native route
search returned no path within the four-step limit. The automatic
plan failed on turn 9. We verified the same accepted prefix and
last good checkpoint on replay.

**Implication for visibility.** The [public institution](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L621-L637)
lists the mode, time away, willingness to pay and bid. It omits
the chosen destination. A pasture agreement has its own location
and does not necessarily identify the intended destination.
[Current offers](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L517-L518)
alone cannot recover a choice that is no longer visible. An
owner can already retain its order or the [accepted intent](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderDecision.cs#L201-L209),
which [copies the pasture instruction](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/EconomicIntents.cs#L57-L58).
Use that history and check eligibility against fresh public
offers. A stateless actor would benefit from seeing its own
prior instruction in the current view. Reveal no new facts about
a hidden tile. In this replay the native planner had the prior
instruction. Changing the learned encoder cannot fix the planner's
handling of it. The simulator needs a decision about whether
an inaccessible standing order suspends or expires, with a receipt
either way. These experiments leave the standing order and the
reachability rule untouched.

### Offline diagnosis of a rejection

Use the [trace tool](../tools/ContinuationTrace/Program.cs) only
on the trusted coordinator, after collection. It references the
same executable, runs its existing decision session and inspects
a private copy of the pre-step bytes. Only standard error receives
the diagnostic details. The collector replays each failed branch,
checks it against the saved prefix including the final fingerprint
and refuses to overwrite any results. No actor reads the trace.

```bash
dotnet build tools/ContinuationTrace -c Release -p:ProbePath="$(realpath "$probe")"
trace=tools/ContinuationTrace/bin/Release/net8.0/ContinuationTrace.dll
python -m "$tg.one_order" "$lab/wego" --probe "$probe" --out "$out" --early \
  --trace-rejections "$trace" 2> "$lab/wego/rejections.jsonl"
python -m "$tg.one_order_report" "$lab/wego" --out "$out" \
  --trace-log "$lab/wego/rejections.jsonl"
```

The diagnostic archive contains privileged information. Keep it
out of all features and selection rules. The report matches every
step by the initial save, complete order digest, step number and
turn. It checks that the error occurred only at the rejection
boundary. For each invalid standing destination it also distinguishes
whether the camp moved since the prior boundary and whether the
tile was still visible. If several commitments became invalid on
the same turn, these records do not identify which one the planner
encountered first.
