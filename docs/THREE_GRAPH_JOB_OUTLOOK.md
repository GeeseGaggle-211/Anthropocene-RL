# Can the public projection price a change in priority?

## Diagnostic protocol

The [first action estimate](THREE_GRAPH_ORDER_FORECAST.md) charges prior
requirements to **all** eligible professions separately. It missed
458 of 564 consequential changes. Test the game's actual public
[ElderOutlook](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderOutlook.cs#L208-L294)
instead. It spends labor in sequence, credits tools, shares material
balances and accounts for equipment capacity. Its estimates still
omit route feasibility, competition, exports and other constraints.
The returned powers of two express coarse quantities. They give no
guarantees about execution.

Freeze this comparison before reading any new projections. Query the
two fitting streams 73 and 79 and the previously inspected stream 83.
Reuse the full [order book](THREE_GRAPH_ORDER_BOOK.md), archived
actions, measurements, six frozen encoders and all fitted and fixed
controls. Join the public view and all actions exactly. Query the
projection on detached state, without resolving an order or consuming
a settlement result. Preserve both hidden and irrelevant changes in
the evaluation, including opportunities that produce nothing.
Opening identity and actual outcomes stay out of features.

For each named job estimate its completion fraction in two ways.

* Divide the projected production midpoint by requested output,
  clipping to one.
* Also use the projected gap. When the opening request is the source
  of shortfall, the public estimate of the made quantity lies in the
  intersection of the production band with the request minus the
  shortfall band. Take its midpoint. Additional coverage demand
  can also set the shortfall. Mark incompatible bands and fall back
  to the production estimate. For Pots and KilnPots, use the shared
  account and the sum of both quantities, mark shared requests and
  record the limitation. The named jobs can have unequal realized
  fill. A coarse estimate does not authorize a new game rule or
  repeated probes to recover exact hidden variables.

Compare both literal estimates with the earlier capacity, count,
quantity, labor and statistical rules. At fixed width, expose first
the direction, then the amount and then the underlying bands for the
two named jobs. Test predicting the original four quantities and
predicting corrections to both gap-based estimates, with the same
public inputs. Keep the absolute and dedicated opportunity heads,
evaluation prices, eight passes and shuffles. Use a zero-correction
control and matched same-weight substitutions. Include simple
regressors on the new public quantities. A strategy may still choose
either priority at any valuation. No priority or labor repair.

Measure missed value over the entire range of relative prices,
absolute error of physical changes, detection at the five-point
threshold, false alarms, size reversals, equipment, public works,
shared workers and materials, and variation between initializations.
This is an exploratory pretraining and visibility test. The repeated
resolutions share world histories and cannot select a model.

### Interpretation check added before fitting

Independent review noted that even a **nonempty** intersection can
exclude the estimate used inside the simulator. For example, at a
request of 10 and projected production 7, an additional need of 12
net of stock produces a gap of 5. Both quantities are in the band
4–8. Intersecting 4–8 with 10 minus 4–8 produces 4–6. This heuristic
would underestimate production. In this panel the named end products
with additional needs are FarmTools, FishingTools and HerdingTools.
Keep the registered calculation and compare a conservative rule that
ignores the gap for those accounts. Report aggregated firing and
equipment coverage separately. The same-weight residual check always
retains the external additive estimate. Only the neural correction
loses the detailed inputs.

## Findings

**The native forecast helped choose priority when learned alongside
the public state and action.** For all three encoders at both
initializations, exposure to the projected **direction** improved
the opportunity estimate over both the numerical ledger alone and
the old joint capacity direction. Including the detailed bands gave
lower loss than the ledger at all six fits. Adding a single magnitude
to the direction gave mixed results. The residual approach that
helped [herd targets](THREE_GRAPH_HERD_PRIOR.md) gave a smaller
loss for flat but larger losses for graph and combined here.

The comparison reuses 2,784 fitting pairs from 232 owner decisions
and 2,052 inspected pairs from 171 decisions. The new query matched
every public view, submitted quantity and ordered job pair. Repeating
the first request after all other requests returned identical
forecasts. No new outcomes were generated. Each decision contributed
12 comparisons from related physical states. They share world histories.

### Can the public calculation see the effect?

A change is detected when either completion fraction moves by more
than .05. The first number for each rule counts detected effects.
The second counts false alarms among quiet comparisons. Categories
overlap.

| Pair type | Pairs | Real effects | Earlier capacity | Production midpoint | With gap |
|---|---:|---:|---:|---:|---:|
| All | 2,052 | 564 | 106 / 108 | 349 / 32 | 354 / 35 |
| Shared profession | 1,608 | 551 | 106 / 101 | 341 / 26 | 346 / 29 |
| Disjoint professions | 444 | 13 | 0 / 7 | 8 / 6 | 8 / 6 |
| Fishing or herding equipment | 552 | 137 | 3 / 18 | 55 / 0 | 56 / 0 |
| Same plus farming equipment | 912 | 250 | 6 / 35 | 137 / 11 | 140 / 11 |
| Either named job in the capital group | 1,170 | 337 | 98 / 80 | 245 / 30 | 248 / 33 |

The public projection responds to ordered resource consumption.
It still misses 210 effects overall and 81 out of 137 equipment
effects. Among 8,208 projected job fractions there were 403
incompatible band intersections and 120 fractions from a shared
firing account. The conservative fallback for equipment preserved
the overall detection counts and slightly increased cost from
20.414 to 20.550 in the units below. The calculation is approximate
even for an apparently compatible gap. Actual fill concerns the
named project after exports. The public projection concerns gross
production of its account.

### Does training make the projected return useful?

Each number is 1,000 times value missed relative to the better
priority at each relative price, integrated over the whole price
interval, then averaged over pairs. Lower is better. The two
measures of output are named completion fractions. The preference
weight on one job is $w$ and the other has weight $1-w$. The
[exact integration](THREE_GRAPH_DISPLACEMENT.md) splits the interval
at both predicted and actual indifference prices. All neural rows
use the separate opportunity head unless marked otherwise.

| Model | Ledger | Old sign | New sign | Sign + size | Bands | Residual | Bands, absolute head |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph | 7.705 | 7.185 | 5.464 | 6.731 | 4.487 | 4.641 | 7.342 |
| Flat | 6.848 | 6.820 | 5.014 | 4.330 | 4.196 | 4.070 | 5.744 |
| Combined | 6.740 | 7.093 | 5.240 | 5.693 | 3.799 | 4.874 | 5.455 |
| Trees | 12.345 | 11.802 | 8.331 | 7.173 | 5.659 | 5.219 | — |

The old sign here concerns joint capacity only. The previous
[directional experiment](THREE_GRAPH_ORDER_FORECAST.md) used separate
material, labor and joint signs with a different width. In the new
test, bands include both production and shortfall bounds divided by
requested account quantity, the approximate fraction, ambiguity
flags, change sign and magnitude. Both additional numerical paths
read identical information in Bands and Residual. The latter adds
the physical calculation back to the forecast after learning
its errors. The original unmodified full-book heads achieved 5.462,
11.866 and 10.630. Nearest and ridge on the new bands scored 23.631
and 7.687. The literal midpoint rule scored 21.430.

| Paired comparison | 73, ledger → bands | 79, ledger → bands | Restoring detail at fixed weights, 73 / 79 |
|---|---:|---:|---:|
| Graph | 7.241 → 4.527 | 8.169 → 4.447 | −4.317 / −4.888 |
| Flat | 6.859 → 4.729 | 6.835 → 3.663 | −.995 / −1.777 |
| Combined | 6.644 → 3.747 | 6.836 → 3.851 | −3.204 / −1.520 |

For the last column, replace the detailed raw band and indicator
columns by zeros, preserving the sign and size. Reapply the same
fitting normalization and weights. This can create unusual input
combinations. A smaller loss when restoring detail supports reliance
on that input. It does not identify which column matters most.
The paired refits above are a separate check.

### Where did a simpler rule still work better?

| Selector | All | Shared profession | Focal capital | Fishing or herding tools | Archipelagos | Size switches |
|---|---:|---:|---:|---:|---:|---:|
| Quantity ratio | 4.573 | 5.807 | 3.260 | 4.330 | 3.947 | 88.4% |
| Graph, bands | 4.487 | 5.676 | 3.458 | 6.639 | 5.347 | 76.7% |
| Flat, bands | 4.196 | 5.230 | 3.053 | 6.169 | 4.338 | 72.1% |
| Combined, bands | 3.799 | 4.780 | 2.885 | 5.978 | 4.648 | 68.6% |

The focal-capital column here covers 876 comparisons with a capital
target. The detection table above uses **either** job. The equipment
column uses either job in both tables. At equal values for the
completed orders, 43 of 1,026 quantity comparisons reversed the
preferred order by more than .01 on both sides. Catching a reversal
requires predicting both signs. The quantity rule was particularly
effective here. The 672 Archipelagos pairs used a map shape absent
from fitting. Flat residual reached 3.939 there vs 3.947 for
quantity, splitting between 3.765 and 4.113 over starts. Across its
56 owner decisions this was 14 gains, 20 losses and 22 unchanged at
$10^{-6}$ tolerance. Graph at 79 worsened from 5.669 to 6.675 on
this shape and from 7.478 to 8.109 on the equipment comparisons.
The overall gain was not uniform across contexts.

There is still a calibration problem. With gap refinement the literal
estimate's mean absolute errors on the two changes were .0902 and
.0383, compared with .1199 and .0676 graph, .1348 and .0679 flat
and .1357 and .0712 combined for the learned bands heads. The
literal method estimated change sizes better on average and made
worse economic decisions. Value losses, forecast errors and the
actor's actual requests remain separate tests. Here the Elder chooses
one of two priorities in an already staffed plan. No result establishes
the ability to originate that plan or act over many years.

### Reproduce

Start from the [previous frozen features](THREE_GRAPH_ORDER_FORECAST.md#reproduction)
next to `live`, using the learner's compiled CapitalProbe and the same
simulator. Only the public query runs during collection.

```bash
m=anthropocene_rl.three_graph
p=artifacts/three_graph/opportunity/book-public
mkdir -p "$p"
python -m "$m.job_outlook" "$p" --probe "$PROBE"
for s in 73 79; do python -m "$m.job_projection" "$p" --seed "$s"; done
python -m "$m.job_projection_report" "$p"
python -m pytest -q tests/test_job_outlook.py tests/test_order_forecast.py
```

Replay the [tables and fit histories](../evidence/three-graph-elder/opportunity/job-outlook.json)
with `job_projection_report.report`, the [paired inputs and predictions](../evidence/three-graph-elder/opportunity/job-outlook.npz),
[order book](../evidence/three-graph-elder/opportunity/order-book.npz)
and [earlier capacity controls](../evidence/three-graph-elder/opportunity/order-forecast.npz).
The key `changes.capital` uses either job. The earlier convention in
`levels.capital` uses only the focal job.
