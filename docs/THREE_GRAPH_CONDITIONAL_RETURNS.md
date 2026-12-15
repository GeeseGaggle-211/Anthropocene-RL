# Do the action heads need a different lesson?

## Motivation from the fitting stream

The [movement test](THREE_GRAPH_MOVEMENT_RETURNS.md) adds 9,636 distinct
programs at 120 fitting openings. For 88 of these the camp cannot
assign workers yet. Among those 88, holding the kind of order fixed
at a move gives 35 choices that change food, zero that change first
population, and 12 that change population after one more decision.
The analogous counts for the 59 individual party fishing decisions
with more than one option are 22, zero and three. These counts use
a spread above $10^{-7}$. A learner optimizing only the immediate
population label receives no preference between those destinations.
Giving it more features cannot create a missing preference.

## A small supplementary test specified before inspection

Use the fixed 640 fitting openings with all 27,170 programs, the
public projections including destinations and the same 43 physical
predictions and supervised losses. Keep the frozen graph, flat MLP
and combined encoders. Keep optimizer initializations 73 and 79,
the same number and order of updates and the same learned link from
predicted returns. Two fits per architecture and initialization
give 12 additional adapters. No new worlds or reinforcement learning.

In both conditions add two questions to the four existing choice
outputs. Maximize population after the native continuation, and
minimize first unmet demand. Measure these independently without
summing them into a reward or privileging a question at deployment.
Keep the mean, nearest, ridge, interaction and extra trees controls
using the same six targets and the same public inputs. Keep uniform,
the public arithmetic where available and the native benchmark.

1. Give a target distribution over the entire opening menu, as in
   the previous experiment. Every best answer shares the mass.
2. Keep the same physical supervision. Where informative matched
   alternatives exist, split the choice loss equally between the
   whole opening and comparisons restricted to the same subject.
   Include both the full choice for that subject and informative
   conditional sets such as destinations within Move or Fish.
   Average across distinct subjects contributing to this question,
   with equal weight for their informative sets. Skip a set if
   every answer is tied for the question. Use the original loss
   wherever no informative subset exists.

The same question frequency weights apply to both treatments. No
role, earmark, order or destination is removed. Both conditions
still choose among whole programs at inference. The subgroup labels
are used by the trainer only. They are never an observation.

Report the achieved physical outcomes and regret for greedy choices
and the categorical expectation for each actor. Include the
within-opening difference predictions. Compare the held subjects,
the earlier complete programs and the union from 116 proposal
sources, with trade and investment still active. Look for any
deterioration in other questions. Outcomes after the second decision
include a common native handback and measure a short intervention.
This diagnostic cannot choose a posttraining objective or controller.

### Scope of the extra supervision

In the fitting set none of the restricted decisions changed
first capital or the two-decision trade count, including in camps
that could assign a workforce. The extra loss gives no direct
guidance on these two questions. Any change in their predictions
comes through shared parameters. Both full-menu losses continue to
use the trade and investment examples.

In both movement reports, `top_variation` is half the sum of absolute
differences between two distributions uniform over the maximizing
sets. It is the smallest possible probability of disagreement over
all ways of pairing these ties. It does not measure the number of
changes in submitted orders.

## Reproduction

Use the reviewed mixed openings and the expanded training and
held panels from [movement reproduction](THREE_GRAPH_MOVEMENT_RETURNS.md#reproduction).
The data construction and public visibility flags are identical.
No new native execution is needed. Use a fresh directory for the
new checkpoints under the same `mobile` directory.

```bash
tg=anthropocene_rl.three_graph
for s in 73 79
do
    python -m "$tg.conditional_probe" "$lab/mobile" --seed "$s"
done
python -m "$tg.conditional_probe" "$lab/mobile" --evaluate
python -m "$tg.conditional_report" "$lab/mobile" --out "$out"
```

The [conditional trainer](../src/anthropocene_rl/three_graph/conditional_probe.py)
uses the existing optimizer loop, with a callback for the choice
loss of each pre-shuffled opening batch. The
[unit tests](../tests/test_conditional_returns.py) compare the
unconditional loss exactly, check the sign on unmet demand and
verify equality of subject weights. The
[report](../src/anthropocene_rl/three_graph/conditional_report.py)
scores the original and wider menus independently, then each
of the single-subject decisions. Only the questions supervised by
this experiment enter these comparisons. Absolute optimizer losses
from different question sets are not comparable.
