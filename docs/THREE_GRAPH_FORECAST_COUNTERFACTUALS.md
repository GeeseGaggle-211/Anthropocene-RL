# What does the Elder miss at a real joint decision?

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
python -m "$tg.one_order_report" "$lab/wego" --out "$out"
```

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
