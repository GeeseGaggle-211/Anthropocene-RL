# Are the same economic decisions difficult for all three models?

Similar averages can come from different mistakes. Check errors
opening by opening before attributing a common shortfall to
pretraining. This is a descriptive follow-up on the existing
inspection results. The aggregate performance of each fit is
already known. There is no training, tuning or model selection.

## What would count as a shared error?

Use the same offered programs, physical outcomes and selection rule
for all six actors. Each decision has its own best offer for each
question. Reverse the sign of unmet demand so that a larger value
is always better. For decision $i$, encoder $a$ and initialization
$s$, let $y$ be the physical outcome and let $\pi$ distribute mass
equally over an actor's highest scoring offers.

$$
L_{ias}=\max_j y_{ij} - \sum_j \pi_{iasj} y_{ij},\qquad
G_i=\operatorname{mean}_{a,s}L_{ias},\qquad
H_i=\min_{a,s}L_{ias}.
$$

* $G$ is the average decision loss across six actors. $H$ is
  the loss that remains even if someone who knows the outcomes
  could pick a different one of those actors **at every decision**.
  Report the ratio of weighted totals $\sum wH/\sum wG$ wherever
  the denominator is positive. Choosing among predictors with
  hindsight is a bound, never a deployable policy.
* A tied maximum can contain a good order and a bad one. Count
  both the decisions where all six lose in expectation over ties
  and the stricter cases in which **none of their maximizing
  sets contains a best order**. Count only spreads or losses
  exceeding $10^{-7}$ for incidence. Keep unthresholded physical
  differences in averages.
* Compare the common loss with what survives adding the extra
  trees choices, then all five simple controls. In both cases
  the hindsight comparison can retain a neural result. Compare
  these bounds with the actual loss of a single tree ensemble.
* Use pairs of the same size to compare changes of architecture
  and initialization. Average the absolute gap between architectures
  at each fixed seed over the three unordered pairs and both seeds.
  Separately average the absolute difference between seeds within
  each architecture. These are physical differences on individual
  decisions. They include optimization variability and interactions
  between inputs and fitting. They do not estimate population
  variances.
* For complete orders also report the native shortfall clipped
  separately at each opening. If the best program is below native,
  even a perfect scorer cannot recover the difference. Split the
  average deficit into this unavailable part, the extra deficit
  shared by all six, and the remaining recoverable amount under
  hindsight. Never add the native response to the menu.

## Comparisons fixed before computing these intersections

Use the original and wide menus at 384 openings from the
[forecast study](THREE_GRAPH_PREVIEW.md) for each public view and
the connected and silenced predictors. Compare all four goals.
Repeat with the [movement models](THREE_GRAPH_MOVEMENT_RETURNS.md)
at all six combinations of practice and visibility, including
decisions for one settlement or party. Repeat the six questions
of the [conditional lesson](THREE_GRAPH_CONDITIONAL_RETURNS.md) for
both treatments. Use the audited tie sets of each study. Compare
the same simple predictors with the corresponding public inputs.
Controls for the connected and muted models have the preview inputs.

Give openings equal weight, splitting their vote equally across
eligible parties. Separate maps and towns on whole programs.
Absolute losses use the units in the original reports. No aggregation
across goals, menus or units. Exact categorical expectations of the
six actors are a second calculation, with the controls still choosing
their highest scores. Use the top choices for the matched comparison
between neural and simple predictors. Repeated play produces different
states after the first order and is assessed separately.
