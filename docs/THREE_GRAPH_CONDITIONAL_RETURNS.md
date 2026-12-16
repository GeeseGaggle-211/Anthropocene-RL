# Do the action heads need a different lesson?

The [fixed-menu results](#comparing-orders-for-the-same-settlement-or-party)
favor extra practice within a single decision for dispatch size.
The same lesson made fishing choices worse in five of six paired
fits. [Following the accounts](#why-fewer-unmet-meals-can-mean-less-food)
also exposes a problem with minimizing unmet demand. The action
can shrink the quantity against which service is measured.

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
python -m "$tg.dispatch_outcomes" "$lab/mobile" --out "$out"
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

## Early deployment protocol

The [joint starts](THREE_GRAPH_FORECAST_PLAY.md#who-can-ask-for-a-workforce-forecast)
after six decisions include 33 owners who cannot allocate workers.
The six later starts have none in this condition. Fix a small
repeated test on **all three early starts** before inspecting the
new scores. Retain the existing nine-start experiment for the earlier
policies. This test asks where supervision on ordinary orders can
help most directly. It cannot establish the effect at later dates.

* Use the pretraining generator, the same public edits, original
  random keys, saved worlds, all owners and six new simultaneous
  decisions per start. Turn on the usual economic choices as they
  become available. Run without any further neural training.
* On each of the three public views and both practice sets in
  the [movement experiment](THREE_GRAPH_MOVEMENT_RETURNS.md),
  sample each of six linked policies for first population. Take
  the highest population score from each of the five corresponding
  simple predictors. This gives 66 controllers.
* For each of the 12 additional fits in the paired supervision
  test, sample separately for first population, first food, second
  population and minimum first unmet demand. Include all five
  predictors fitted to that same set of targets for each question.
  This adds 68 controllers. Try the public calculation on its
  two questions, food and unmet demand. No posttraining objective
  is chosen by this comparison.
* This gives 136 controllers and 408 trajectories. Reuse the
  corresponding uniform and native worlds as references. Check
  the first submissions against the stored openings and public
  scores. Keep the audited population, staffing, food, trade,
  construction and time accounts. Keep paired comparisons on
  complete starts only. Report individual maps and both neural
  initializations alongside their means. Differences include the
  effects of all owners' responses and can reverse after one step.

The second population target used one common handback. In these
branches the same policy continues choosing every turn. This is a
test of transfer across continuations. There is just one date per
shape, one world stream and one keyed sample per decision. The
three starts cannot choose a controller or establish readiness.

The 136 configurations include repeated use of the same fits and
some deliberately identical controls. The
[mean estimator](../src/anthropocene_rl/three_graph/landscape_controls.py#L78-L81)
stratifies by occupation and intensity. More detail about a tile
cannot change its prediction given the same practice examples.
This supplies a check on the deployment. With a fixed practice
set, all three views must yield the same scores and native paths
for this method. Comparing a sampled neural choice with the highest
simple score compares the two complete decision rules. Use the
earlier tables on identical menus to compare predictors under
the same selection rule.

### How the early trajectories are checked

Run after preparing the [joint starts](THREE_GRAPH_FORECAST_PLAY.md#reproduction-and-version-checks),
`movement_transfer` and all movement and conditional fits. Use the
same probe with its own saves as in the repeated test. Finish the
movement reports, conditional report and three anchored uniform
runs before the second command.

```bash
python -m "$tg.early_play" "$lab/wego" --probe "$probe" --out "$out"
python -m "$tg.early_report" "$lab/wego" --out "$out"
```

The [deployment](../src/anthropocene_rl/three_graph/early_play.py)
loads each checkpoint once for all its questions. The five simple
estimators use the corresponding fitting labels. Their choice rule
maximizes predicted value, with the sign reversed for unmet demand.
The policy logits for this question already favor a lower gap.
Applying the sign again would choose in the wrong direction. The
[tests](../tests/test_early_play.py) check both conventions. Run the
two controller groups separately with `--kinds control` and
`--kinds neural` if needed.

Before playing, compute the first scores from the previously stored
public orders and observations. Use the same batch boundaries as
live play. Different batch sizes can change a few low bits of an
estimate and affect ties. The [report](../src/anthropocene_rl/three_graph/early_report.py)
matches the encoder and fit hashes, reconstructs each submitted
program and menu from these scores and checks the complete first
request and probability record. The 48 early owners have 729
anchored options. The 408 new deployments and three reused uniform
runs give 411 opening checks. The three fully native trajectories
are separate references.

## Comparing orders for the same settlement or party

**Within-settlement comparisons taught the actors to avoid costly
dispatch sizes.** In all six pairs the expected loss in population
after one more decision fell, from 13.25 to 6.36 per 100 initial
people on average. The cost of choosing the highest score fell
from 4.59 to 0.71. The three simple regressions each left 0.21.
On this test the one-person dispatch produced the most first food
in every opening. Even a crude public calculation could choose it.
There is little evidence for superior economic reasoning from this
contrast alone.

These are the two versions of the six-question experiment.
Both have 27,170 fitting programs, the same forecast inputs and the
same physical supervision. Pooled uses whole menus. Subject adds
comparisons within the same order or subject. Record **how much
the decision misses** relative to the best program on that menu.
Lower is better. Food is first receipts per 100 units of fixed
opening need. Later people are residents and linked members per
100 initial people after the common second decision. Each opening
counts equally, averaging its eligible parties first. Parentheses
give the number of decisions with variation above $10^{-7}$ and
the total. The summaries include ties.

Sample is the exact expectation over that actor's categorical
probabilities. Top splits mass equally over the highest scores.
The first four columns average the two initializations of all
three neural models. Graph, flat and combined split out the
subject fits, using top selection. Trees have the same six
targets. Adding two targets can change the trees themselves, so
use the controls in this experiment for this comparison.

| Decision | Sample pooled | Sample subject | Top pooled | Top subject | Graph | Flat | Combined | Trees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Settlement · Food (90/90) | 2.924 | 1.715 | 1.486 | 0.557 | 0.365 | 0.471 | 0.835 | 1.192 |
| Move · Food (19/90) | 1.308 | 1.179 | 0.578 | 0.428 | 0.192 | 0.392 | 0.702 | 0.922 |
| Dispatch · Food (90/90) | 9.838 | 3.762 | 3.699 | 0.590 | 0.641 | 0.000 | 1.130 | 0.000 |
| Party · Food (90/92) | 15.505 | 15.065 | 11.029 | 11.216 | 10.881 | 11.245 | 11.523 | 13.023 |
| Fish · Food (56/79) | 4.340 | 4.520 | 2.000 | 2.348 | 2.005 | 2.585 | 2.453 | 3.398 |
| Hunt · Food (85/90) | 22.270 | 21.502 | 15.080 | 14.968 | 14.512 | 14.928 | 15.464 | 18.888 |
| Travel · Food (22/92) | 1.309 | 1.118 | 0.418 | 0.463 | 0.493 | 0.497 | 0.399 | 0.112 |
| Original · Food (384/384) | 133.596 | 135.441 | 122.794 | 126.685 | 104.436 | 144.271 | 131.347 | 13.804 |
| 116 sources · Food (372/384) | 127.637 | 127.886 | 115.253 | 120.862 | 104.044 | 126.813 | 131.731 | 21.874 |
| Settlement · Later people (56/90) | 4.102 | 3.511 | 3.575 | 3.312 | 2.880 | 2.963 | 4.093 | 2.097 |
| Move · Later people (18/90) | 2.210 | 2.180 | 2.905 | 2.848 | 2.645 | 2.631 | 3.267 | 2.408 |
| Dispatch · Later people (56/90) | 13.253 | 6.357 | 4.587 | 0.714 | 0.972 | 0.239 | 0.932 | 0.213 |
| Party · Later people (52/92) | 7.449 | 7.467 | 6.990 | 5.995 | 5.750 | 5.892 | 6.343 | 4.285 |
| Fish · Later people (22/79) | 2.793 | 2.758 | 2.406 | 2.167 | 2.338 | 2.243 | 1.921 | 3.851 |
| Hunt · Later people (49/90) | 8.230 | 8.068 | 7.885 | 7.707 | 8.016 | 7.801 | 7.303 | 6.638 |
| Travel · Later people (39/92) | 5.131 | 5.020 | 5.692 | 5.269 | 5.141 | 5.041 | 5.624 | 3.010 |
| Original · Later people (259/384) | 8.316 | 8.229 | 6.954 | 7.008 | 6.620 | 7.368 | 7.037 | 6.133 |
| 116 sources · Later people (260/384) | 9.193 | 9.160 | 8.770 | 8.531 | 8.692 | 8.139 | 8.760 | 6.729 |

* Across the 69 early openings without an economic plan, sampled
  loss for later people on dispatch fell from 10.74 to 5.23.
  Across 21 with plans it fell from 21.52 to 10.07. On the 30
  Archipelagos openings it fell from 11.16 to 4.68. These cuts
  overlap. Archipelagos is a held map type on one inspection
  stream.
* Under sampling all six improved first food for settlement,
  dispatch, Hunt and party travel. Five of six worsened first food
  among Fish orders under both choice rules. The six fits are
  paired diagnostics on the same economic cases.
* On 116 sources, first food missed by the top choice went from
  12.84 to 12.49 on maps and from 285.94 to 301.49 in towns.
  The decline in performance overall comes from towns, where herds can be converted
  to large amounts of food. See the [production accounts](THREE_GRAPH_MOVEMENT_RETURNS.md#transfer-to-complete-economic-orders).
* On this wide menu the loss in first capital fell from 20.18 to
  18.71 per 100 openings and the loss in trades rose from 14.41
  to 15.15. These questions have no informative within-party
  examples in this study. Differences can still arise through
  parameters shared with other heads.

### Separate prediction and choice

Each entry is again an amount missed. Cost chooses the largest
predicted physical advantage from the subject model, reversing
the sign for unmet demand. Actor uses its dedicated choice scores.
First and later are people. Capital counts distinct types of new
project with positive output in the first decision. Trade counts
exchanges with outsiders over two decisions. Both counts are per
100 openings. Unmet is excess
above the smallest attainable first shortfall per 100 units of
opening need. A dash indicates no public arithmetic for that
question.

| Goal and menu | Uniform | Rule | Mean | Nearest | Ridge | Interactions | Trees | Cost | Actor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Food · Settlement | 21.228 | 0.641 | 1.102 | 1.090 | 0.872 | 1.252 | 1.192 | 4.359 | 0.557 |
| Food · Dispatch | 48.082 | 0.000 | 5.017 | 3.169 | 0.000 | 0.000 | 0.000 | 7.670 | 0.590 |
| Food · Fish | 5.877 | 2.277 | 5.877 | 3.403 | 1.743 | 2.271 | 3.398 | 2.819 | 2.348 |
| Food · Hunt | 25.143 | 22.360 | 25.143 | 18.655 | 23.384 | 17.179 | 18.888 | 17.952 | 14.968 |
| Later · Dispatch | 23.735 | — | 5.971 | 2.615 | 0.213 | 0.213 | 0.213 | 0.213 | 0.714 |
| Later · Hunt | 8.485 | — | 8.485 | 7.886 | 7.574 | 6.766 | 6.638 | 6.596 | 7.707 |
| First · 116 sources | 8.367 | — | 9.278 | 6.361 | 9.726 | 8.057 | 3.039 | 3.808 | 3.726 |
| Food · 116 sources | 245.223 | 250.468 | 233.075 | 183.829 | 37.971 | 26.211 | 21.874 | 111.815 | 120.862 |
| Capital · 116 sources | 62.004 | — | 45.218 | 35.091 | 16.406 | 23.177 | 14.323 | 17.361 | 18.707 |
| Trade · 116 sources | 25.590 | — | 22.286 | 18.869 | 16.146 | 19.010 | 12.760 | 15.929 | 15.148 |
| Later · 116 sources | 13.390 | — | 13.817 | 9.334 | 12.787 | 9.919 | 6.729 | 8.455 | 8.531 |
| Unmet · 116 sources | 11.041 | 11.114 | 8.224 | 8.799 | 7.786 | 6.525 | 4.705 | 5.673 | 5.899 |

Asking explicitly for later population did not always retain more
people. On 116 sources the subject actors choosing for first
population averaged **119.41** after two decisions versus **119.05**
when choosing for that later date. Five of six favored the first
question on this measure. On the original menus the order reversed,
118.82 versus 119.26. For the later question on 116 sources trees
achieved 120.85 and the native reference reached 120.78. Native
could submit a different program. All choices include only one
intervention before handing back control.

The next table measures a different error. For each choice set
subtract the mean residual over its options from each physical
prediction error and take the mean absolute value. A perfect
estimate up to an additive constant scores zero. Use the same
units as above. Here the physical readout itself is scored,
including alternatives the actors rarely select.

| Menu | Food pooled | Food subject | Later pooled | Later subject | Unmet pooled | Unmet subject | Food trees | Later trees | Unmet trees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Home | 22.951 | 22.669 | 10.404 | 10.280 | 6.295 | 6.211 | 4.718 | 8.225 | 4.495 |
| Dispatch | 18.439 | 18.381 | 15.248 | 14.884 | 8.944 | 8.642 | 6.396 | 13.080 | 7.073 |
| Party | 17.627 | 15.005 | 7.074 | 7.110 | 4.108 | 4.135 | 6.608 | 6.510 | 3.671 |
| Fish | 6.645 | 6.773 | 3.080 | 3.061 | 0.715 | 0.712 | 3.154 | 2.847 | 0.564 |
| Original | 39.609 | 40.172 | 5.502 | 5.510 | 4.411 | 4.430 | 23.584 | 4.514 | 3.305 |
| Wide | 77.366 | 78.433 | 6.484 | 6.482 | 5.863 | 5.849 | 53.075 | 5.644 | 5.025 |

The large gain in sampled dispatch decisions came with a much
smaller gain in predicting their population differences, 15.25
to 14.88. Learning to avoid one particularly poor alternative
does not require calibrated estimates for all of them. The
[report](../evidence/three-graph-elder/opportunity/conditional-returns.json)
and [held predictions and decisions](../evidence/three-graph-elder/opportunity/conditional-returns.npz)
record each fit separately. The top selections use the same
[checks for identical inputs](THREE_GRAPH_MOVEMENT_RETURNS.md)
as the movement report.

## Why fewer unmet meals can mean less food

We checked the dispatch cases after seeing a discrepancy between
the six objectives. This is an accounting check on saved outcomes,
without a new fit or any change to gameplay.

* For each of 90 openings hold all other instructions fixed. Take the
  minimum, midpoint rounded down and maximum permitted party size.
  There are 270 alternatives to score. The largest dispatch yielded
  less first food for the owner than the smallest in all 90 cases.
  Recorded unmet demand fell in 68, rose in 20 and tied in two.
  Coverage never increased. It fell in 46 and tied in 44.
* The [native growth calculation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L889-L959)
  includes a variable allowance for growth in the requirement.
  The [record also accounts for disconnected parties](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L461-L495).
  The measured requirement depends on the order even with the
  same initial population. It is distinct from the fixed
  denominator used to compare quantities across proposals.
* Let $R_c$ and $C_c$ be first required and consumed food in camp
  record $c$. The [label](../tools/CapitalProbe/ServiceCases.cs#L24-L42)
  is $U=\sum_c\max(0,R_c-C_c)$. Define coverage
  $K=\sum_c\min(R_c,C_c)=\sum_c R_c-U$. This is the part of
  reported requirements that was met. Consumption can exceed a
  recorded requirement. Both the number of births and deaths
  vary. The [probe](../tools/CapitalProbe/LandscapeCases.cs#L75-L110)
  and [first outcome snapshot](../tools/CapitalProbe/LandscapeCases.cs#L189-L205)
  make this accounting possible.
* For each of the six subject actors, selecting to minimize the
  first unmet amount instead of maximizing first people reduced
  **both** the reported shortfall and coverage. Requirement fell
  by 27.62 on average. Coverage fell by 5.90, leaving a 21.72
  smaller gap using unrounded data. Trees showed the same
  tradeoff. The relatively low measured gap is real on this
  definition.

All numbers below are **levels**, including the first three rows
of actual interventions. Party, births, deaths, first and later
people are per 100 people at the opening. Required, covered, unmet
and first receipts are per 100 units of fixed initial need.
Last column is the mean two-decision shortfall as a percentage
of each alternative's own cumulative requirement. The remaining
rows let the highest-scoring program choose a different size for
each opening and question.

| Dispatch policy | Party | Required | Covered | Unmet | Receipts | Births | Deaths | First people | Later people | Two-step gap % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Minimum | 2.53 | 151.52 | 107.87 | 43.65 | 125.26 | 91.69 | 74.84 | 116.85 | 142.48 | 27.11 |
| Midpoint | 29.22 | 140.76 | 102.42 | 38.35 | 78.92 | 82.32 | 72.33 | 109.98 | 121.23 | 27.39 |
| Maximum | 58.02 | 121.93 | 88.12 | 33.81 | 27.36 | 63.58 | 66.95 | 96.63 | 93.16 | 34.17 |
| Subject · first population | 13.19 | 150.62 | 107.86 | 42.76 | 107.18 | 91.65 | 74.83 | 116.82 | 142.06 | 26.72 |
| Subject · food | 2.85 | 151.52 | 107.28 | 44.24 | 124.67 | 91.58 | 74.80 | 116.78 | 142.39 | 27.51 |
| Subject · later population | 8.10 | 151.33 | 106.93 | 44.41 | 115.73 | 91.59 | 74.80 | 116.79 | 141.98 | 27.68 |
| Subject · unmet | 49.99 | 123.00 | 101.96 | 21.05 | 41.59 | 77.94 | 71.20 | 106.74 | 103.55 | 23.67 |
| Trees · first population | 12.85 | 150.18 | 107.87 | 42.31 | 107.71 | 91.69 | 74.84 | 116.85 | 142.48 | 26.81 |
| Trees · food | 2.53 | 151.52 | 107.87 | 43.65 | 125.26 | 91.69 | 74.84 | 116.85 | 142.48 | 27.11 |
| Trees · later population | 5.86 | 151.52 | 107.87 | 43.65 | 119.60 | 91.69 | 74.84 | 116.85 | 142.48 | 27.11 |
| Trees · unmet | 47.26 | 125.69 | 104.10 | 21.59 | 46.43 | 83.19 | 72.58 | 110.61 | 109.89 | 23.27 |

The maximum dispatch reduced later population relative to the
minimum in 55 openings, tied in 34 and improved it in one.
A universal rule about party size would go beyond this test.
Carry the physical components into pretraining separately. Before
using shortfall in a reward, decide how to value meals for the
starting population, future births, reserves and subsequent welfare.
Optimizing only population has its own risks. No such tradeoff was
set by this diagnostic.

The [accounting code](../src/anthropocene_rl/three_graph/dispatch_outcomes.py)
checks order digests, openings, fixed denominators, gross demographic
balance and all shared outcomes against the original decisions.
The [receipts](../evidence/three-graph-elder/opportunity/dispatch-outcomes.npz)
and [per-fit totals](../evidence/three-graph-elder/opportunity/dispatch-outcomes.json)
support [offline replay](../tests/test_forecast_evidence.py).

## Do lower food shortfalls carry over to repeated play?

After seeing the dispatch result and the first completed question
comparisons on early Continents, we added a check of the food
accounts on the existing trajectories. No inputs, models or
decisions changed. The [native ledger](../tools/CapitalProbe/WegoCases.cs#L33-L72)
sums positive shortfalls across demographic records, so extra
consumption in one cannot erase a shortfall in another.
[The report](../src/anthropocene_rl/three_graph/early_report.py)
retains the required, covered and missing amounts both at the
first step and across the six steps. Compare those totals to the
fraction covered, population, person-years, births, deaths and
the time elapsed. Each policy can change how much is required.
A smaller population alone can reduce future food demand.
This check describes a consequence of the requested objective.
It does not identify a unique mechanism.
