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

## Findings on the original menus

Extra labels helped when they described *different economic events*.
Doubling up the aggregate labels changed graph regret from 62.14 to
59.23. Predicting the sources separately reduced it to 28.29. All
results below average two initialization-specific decisions after
ranking, with one weight per opening. The [record](../evidence/three-graph-elder/opportunity/accounting.json)
keeps each initialization, observation panel, ordinary forecast and
cost head separately.

| Dedicated selection | Aggregate | Repeated | Rotated | Sources | Bid loss with repeated / rotated / sources |
|---|---:|---:|---:|---:|---:|
| Graph | 62.14 | 59.23 | 39.12 | 28.29 | .180 / .221 / .252 |
| Flat | 39.64 | 38.93 | 23.57 | 25.00 | .270 / .287 / .307 |
| Combined | 44.00 | 45.14 | 25.13 | 24.92 | .212 / .248 / .231 |

The first four columns use food missed among the irregular options,
before slaughter. Interaction ridge missed 24.98 and trees missed
36.97. The ordinary heads with repeated labels missed 72.04, 51.37
and 55.84, compared with 41.86, 33.86 and 32.82 with sources.
Exposing distinct physical targets helped both heads. Bid loss
measures a different decision on the grid of matched workers and
prices. The same auxiliary supervision did not consistently help trade.

For graph, the rotated auxiliary targets gave 25.90 and 52.34 across
the two starts. Separate physical targets gave 26.43 and 30.15.
The means obscure a reversal between starts. Flat and combined gained
from the additional physical information even when its coordinates
were mixed. These data support collecting the physical components.
Which target basis is desirable remains open.

## A public calculation explains much of the livestock gap

There were 19,022 offers with 1,342 positive slaughter receipts. The
opening calculation predicted a positive value on 1,338 and was
accurate to .0001 food on 18,862 of all offers. Mean absolute error
was .99 food overall, 13.99 conditional on actual slaughter and at
most 150 here. The low unconditional error includes many zeros.
[Native culling](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/HerdLabour.cs#L542-L583)
uses the herds present at execution, with integer apportionment.
The estimate uses the opening herds and fractional apportionment.
The simple rule is an approximation for these orders.

Each cell in the first three numeric columns below gives the food
receipts missed on the entire menu. Direct uses a trained receipt
score. The third column adds the public estimate to predicted
production without slaughter. The last two columns show outcomes
of that third choice. The first three models use the dedicated head
with source supervision.

| Selector | Production alone | Direct | Production plus estimated meat | Unmet need | Ending animals |
|---|---:|---:|---:|---:|---:|
| Graph | 2,236.40 | 296.60 | 7.73 | 15.51 | 20.52 |
| Flat | 2,201.23 | 309.06 | 7.23 | 15.18 | 20.50 |
| Combined | 2,224.35 | 278.53 | 6.80 | 15.26 | 20.50 |
| Interaction ridge | 2,178.45 | 22.71 | 7.20 | 15.97 | 20.50 |
| Exposure ridge | 2,086.47 | 1,951.87 | 6.29 | 15.72 | 20.56 |
| Trees | 2,260.40 | 109.86 | 8.52 | 14.98 | 20.44 |

The opening meat estimate by itself missed 32.98. Even the oracle
maximizing receipts consumed only 551.26, left 14.94 unmet and
retained 20.64 animals. Native consumed 563.24, left 4.22 unmet
and retained 31.99. It received 1,446.92 food against the oracle's
2,837.55. Much of the additional food wound up in inventory. Retaining
an animal, consuming food and obtaining receipts have different
consequences. This comparison makes no long-run judgment about them.

## Reproduction

Use the [harvest streams, checkpoints and archive](THREE_GRAPH_HARVEST.md#reproduction)
and the fixed public species yields from [herds](THREE_GRAPH_HERDS.md).
The comparison requires the original forecasts to reproduce every
saved selection before constructing any new metrics. The [numeric
archive](../evidence/three-graph-elder/opportunity/accounting.npz)
stores primary scores, action indices and public meat estimates.
The simulator probe only runs in the live unit test.

```bash
tg=anthropocene_rl.three_graph
for s in 73 79
do
    python -m "$tg.accounting_probe" "$lab/harvest" --seed "$s"
done
python -m "$tg.accounting_report" "$lab/harvest" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest -q tests/test_accounting_probe.py
```
