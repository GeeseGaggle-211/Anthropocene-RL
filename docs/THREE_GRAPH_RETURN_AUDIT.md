# Which part of a forecast changes the decision?

Two follow-ups on already inspected native orders. All weights and
programs are frozen. These tests change a comparison between existing
orders, with no access to new trials or confirmation data. They do
not test learning from a forecast, an unrestricted policy, or a new
game mechanic.

## Construction, competing jobs and overconfident selection

The [supply experiments](THREE_GRAPH_SUPPLIES.md) contain 163 owner
decisions, each with 16 scripts and 2,606 distinct programs in total.
There was **no rival intervention in the training menus**. The base
eight scripts cross requests for tools, material and extraction.
Hold the scoring of every order fixed while considering all 32 unions
of the other five families, namely reverse priority, excess supply,
low and high industry staffing, food alone and competing work.
The same crew and other controls are held only within a matched pair.
Scores tied to within $10^{-9}$ of the maximum split uniformly over
distinct orders. This differs from using the first maximum in the
original report, particularly for trees and means.

Each number below is the realized fraction of the requested target
delivered locally in one turn, in percent. The best available in the
base set averaged 75.17%, and in the full set 82.09%. All 20 cases
where every script failed remain in the comparison. The full decision
includes trade and the actor's workforce. Choosing the same script
regardless of state achieved 75.13% by putting inputs then the target
then its rival, or 81.48% by requesting high industry
staffing. The corresponding first food per opening need was .833
and .577. Native did not receive a focal project objective.

| Selector | Base eight | Full | Zero charge | Fixed charge | Rough charge | True swap only | First food, full → rough |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neighbors | 73.98 | 74.82 | 74.82 | 80.31 | 80.37 | 80.57 | .774 → .771 |
| Ridge | 75.13 | 80.03 | 80.03 | 80.03 | 80.03 | 80.03 | .627 → .627 |
| Interaction ridge | 75.13 | 80.55 | 80.55 | 80.55 | 80.55 | 80.55 | .719 → .719 |
| Trees | 75.17 | 70.35 | 70.23 | 80.94 | 80.94 | 80.94 | .782 → .781 |
| Graph shared | 74.57 | 53.51 | 58.08 | 74.83 | 73.92 | 74.50 | .852 → .847 |
| Flat shared | 74.00 | 81.54 | 80.96 | 81.79 | 81.79 | 81.79 | .770 → .755 |
| Combined shared | 74.00 | 81.50 | 81.42 | 81.50 | 81.50 | 81.50 | .751 → .738 |
| Graph joint cost | 75.13 | 56.18 | 57.74 | 75.13 | 74.44 | 74.81 | .839 → .839 |
| Flat joint cost | 73.37 | 81.11 | 80.04 | 81.64 | 81.64 | 81.64 | .791 → .783 |
| Combined joint cost | 73.16 | 80.44 | 78.21 | 81.15 | 81.24 | 81.24 | .808 → .797 |

The graph joint head ranked a rival program strictly above all
non-rival programs 325 times in 326 opening-by-fit comparisons. On
adding work before the target, it forecast **gains** of 15.32 and
24.42 percentage points at the two initializations. Actual target
delivery **fell 21.48 points** on average. Relative to the original
base menu, averaging each added family's marginal change in regret
over every insertion order (Shapley values) assigned +16.95 points
to the rival family and +8.95 to alternate staffing. This is an
accounting of both changing opportunity and changing error. It cannot
identify a message-passing mechanism. The rival family itself
contains a workforce variant.

### Public information and negative controls

Write $s_A$ for a predicted fill score with the target immediately
ahead of its rival, $s_B$ when behind it and $s_C$ when behind it
with a different staffing request. Only the first pair isolates job
order. The original public comparison gives a housing material estimate

$$d = \mathrm{clip}((v-b)/u,0,1)$$

where $u$ and $v$ are the target and rival material requirements at
public recipe coefficients, and $b$ is the opening balance. Set $d=0$
when $u=0$. Round to the nearest quarter with halves up. Substitute
$s'_B=s_A-d$ and $s'_C=s'_B+(s_C-s_B)$, leaving every other score
unchanged. This preserves the model's estimated staffing difference
and imposes the same priority charge on the other crew. No workforce
or work order is repaired. The estimate neglects alternative inputs,
labor, actual upstream delivery, caps and exports. These matched
scripts are known to the evaluator. A free actor would have to
request or construct such alternatives.

* The zero comparator uses the identical substitution with $d=0$.
  It can change rankings. The fixed comparator uses $d=1$ everywhere.
  True swap uses the observed $y_A-y_B$ only as a retrospective
  diagnostic. Neither it nor any outcome entered a public rule.
* **Magnitude was unnecessary here.** An indicator of a positive
  rounded estimate reproduced every rough-charge selection for all
  six joint-cost fits. A positive charge always places B behind A.
  Its magnitude matters to this intervention only when C can win.
  A unit charge everywhere and the fixed ahead script both exceeded
  the corrected graph on fill.
* Rough versus unmodified graph joint changed the selection
  distribution on 118 and 115 openings. Improvements above five
  points numbered 40 and 37, deteriorations one in each run. Weight
  increased on C on 9 and 13 decisions, decreased on 30 and 23.
  All the large gains were among 45 openings with shared material.
  Earlier work can compete even outside those 45.
* Higher project delivery can be costly. Flat and combined two-turn
  population per opening person changed from 1.131 to 1.116 and
  1.127 to 1.115. Graph went from 1.157 to 1.158 and its two-turn
  shortfall was .233 before and after rounding to three decimals.
  The archive cannot score the rival's production. See the
  [displacement](THREE_GRAPH_DISPLACEMENT.md) and
  [variable order size](THREE_GRAPH_ORDER_BOOK.md) experiments for
  true two-sided objectives. Optimizing just the focal output
  rewards a fixed priority convention.

## Stewardship and upkeep

Use the [service order archive](THREE_GRAPH_SERVICES.md), excluding
the separate empty-work script and other programs from the factorial
test. At each of 240 decisions cross five staffing scripts with
sanitation and civic upkeep on or off. The 4,800 slots yield 1,411
distinct within-decision programs. Only 35 decisions have all 20
unique. Unavailable jobs, rounded transfers and missing orders create
aliases. Analyze balanced script frequencies then give each distinct
request a single vote on a tie. First population varied by over
.01 per opening resident on 76 decisions. The public food-output
midpoint never varied across this grid, including at the 171
decisions with any economic plan. This concerns food alone. Other
outlook entries can differ. Observations of the same owner are
dependent.

For a vector of scores $s$ on the grid let
$M(s)=\bar{s}+\sum_h (E[s\mid h]-\bar{s})$ for the three factors,
and $R(s)=s-M(s)$. Construct the analogous components of the true
first population ratios $y$. Replace the mean effects or residual
by adding $M(y-s)$ or $R(y-s)$ to the scores, respectively.
The staffing comparison replaces only its centered marginal effect.
This operation uses true outcomes for diagnosis, and never enters
training or action generation. These are components of a score
function over interventions. They need not correspond to separate
network parameters.

Lower is better. Values are percentage points of foregone first
population against the best program within the grid. The first
column weights decisions equally. Remaining columns weight by
224,797 opening residents, including repeated observations. Neural
rows use dedicated cost heads.

| View | Equal openings | Per person | Replace staffing | Replace all main effects | Replace interactions |
|---|---:|---:|---:|---:|---:|
| Uniform | 3.535 | 12.910 | 4.112 | .012 | 12.476 |
| Plain trees | .117 | .240 | .082 | .039 | .435 |
| Graph plain | .949 | 2.102 | .041 | .015 | 4.435 |
| Graph services | .170 | .292 | .179 | .093 | .180 |
| Graph outlook | 1.802 | 4.062 | .191 | .019 | 2.970 |
| Graph both | .347 | 1.237 | .957 | .088 | .441 |
| Flat services | .126 | .185 | .042 | .039 | .168 |
| Flat both | .159 | .341 | .099 | .143 | .309 |
| Combined services | .206 | .301 | .142 | .041 | .182 |
| Combined both | .452 | 1.142 | .473 | .032 | .626 |

The graph gained from exposing current and previous staffing,
service accounts and upkeep. Adding the broader projections to that
view increased loss for the three cost readouts. More numerical
inputs can change both optimization and the fitted representation.
These are separate fits. The actual additive components alone
nearly reproduced the best decisions here. Correcting an interaction
can still worsen a rank when errors previously canceled. This test
supplies no general argument to remove interactions.

## Verification

Run against the unchanged three numeric inputs from
`a7187dc71422cf501adb51561d939a4dbc7e39ac`. The test recomputes
the [tables](../evidence/three-graph-elder/opportunity/return-audit.json)
and compares digests. To generate a separate result, place
`services.npz`, `supplies.npz` and `priority.npz` in an empty results
folder. The output writer refuses replacement.

```bash
python -m pytest -q tests/test_return_audit.py
python -m anthropocene_rl.three_graph.return_audit --out "$folder"
```
