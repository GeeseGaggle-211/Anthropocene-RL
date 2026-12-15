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
expectation with the new population top choices. The movement fits
are tested on recorded alternatives. Their later joint trajectories
are not observed.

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
