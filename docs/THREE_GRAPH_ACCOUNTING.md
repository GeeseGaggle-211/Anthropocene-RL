# Which food labels help the Elder?

## Checks specified before fitting additional models

The [food experiment](THREE_GRAPH_HARVEST.md) found a substantial
improvement from training on the amounts obtained from different food
sources. The shared parameters and relative heads received more
gradients in that fit. Check the role of supervision separately from
the effect of activating those heads.

Keep every row of the 1,280 two-town training menus and 672 inspection
menus. Use the same 73 and 79 initializations, batch order, output
blocks, parameter counts, optimizer, gradients clipped by parameter
group, eight epochs, opening weights and absolute and relative losses.
Keep the three encoders and the original control predictions. Do not
select a configuration from these measurements.

* **Aggregate** has ten forecast targets including supply, demand,
  trade, animal stock and food balance. The second ten outputs have
  zero weight.
* **Repeated** activates the second ten outputs and gives them the
  same ten standardized targets again. This tests additional supervision
  without access to any extra facts about the resolution. Separate
  readouts can still change the learned features.
* **Sources** uses the additional ten outputs for native physical
  quantities, including land, crop, lake, marine, fish, products,
  incidental forage, hunting, slaughter and loss. Three are constant
  here. Preserve these constants in all comparisons that use sources.
* **Rotated** applies an orthonormal cosine transform across the ten
  standardized source targets. Do this separately after absolute or
  relative scaling. This preserves all of their information and their
  joint squared norms. Every transformed target draws on several
  sources. A difference can reflect the grouping of output slots,
  nonlinear parameterization, initialization or optimizer. Equal
  results would weaken a claim that assigning one specific physical
  source to each auxiliary output is necessary.

Measure food missed, shortlist of three, bid and crew decisions
separately, retaining both initializations. Use the same primary
output for selection in all four fits. Extra sources are labels
only. In particular, neither the repeated nor the rotated predictions
will be summed as if they were physical source estimates.

## Can an explicit livestock calculation explain the receipt gap?

The earlier experiment identified a second problem. Rare culling
orders deliver large quantities of meat. The engine can only slaughter
animals left at that point in resolution. Use a deliberately limited
estimate from the **opening** public owned herd, fixed species yields
and requested target. For a positive armed target $T$, counts $n_s$,
carcass yields $w_s$ and $N=\sum_s n_s>0$ use

$$ M=\max(0,N-T)\frac{\sum_s n_s w_s}{N}. $$

Use zero for no order or an empty herd. The controlled menus never
submit a zero armed target. This simplified calculation ignores
births, starvation, purchases, sales, recovery, the order of culling
mixed species and losses. Compare it to actual slaughter across all
proposals. Evaluate its effect on full-menu decisions by adding it to
each frozen non-slaughter score. For a relative head the implicit
opening-specific additive constant cancels in ranking. Compare to a
direct receipt forecast, selecting with the non-slaughter score alone
or with the estimate alone, the tree and linear controls and the
unrestricted planner. Keep consumption, missed production and ending
herds visible alongside receipts. This is an inference-time feature
ablation on a fixed data set. It changes no native mechanics and
implies no preference for liquidation.
