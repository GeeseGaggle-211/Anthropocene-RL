# What if the Elder used the other model's decision to stay?

## Before resolving any crossed decisions

The [likelihood study](THREE_GRAPH_LIKELIHOOD.md) found more trade
but fewer people over two decisions in all twelve paired refits.
Changing the objective trained every shared feature and every head.
That makes it hard to tell whether the new probability of managing a
settlement or the plan issued afterwards was more consequential.

Use the existing frozen pooled and refitted models. No optimization.
Cross each of Constant and Separate with the original pooled objective
at each initialization in each architecture. No choice between the
refits. Use the same 384 known openings and the exact sampling keys
from the original and refitted programs.

| Program | Eligible ordinary mode | All remaining decisions |
|---|---|---|
| Original | Pooled | Pooled |
| Mode only | Refit | Pooled |
| Other heads only | Pooled | Refit |
| Full refit | Refit | Refit |

Only change the categorical distribution where the **same settlement**
can submit an economic plan or choose some other ordinary mode. These
modes include Dispatch and Move. Compute that distribution by marginalizing
the donor's legal destinations using the usual log-mean-exp. Keep the
recipient model's conditional choice of destination, staffing, work,
trade, livestock, hunting and all other decisions. Reuse the entire
recipient decoder. Never copy weights between differently trained
representations. Verify exact latent replay and compute density using
the distributions actually sampled.

Check the sampled ordinary modes against the corresponding intact
donor. When all those modes agree across the two models, the recipient's
entire request and physical outcomes should be unchanged. Retain
non-economic and unchanged cases in the denominator. Report how many
switches are from movement or dispatch to management and the converse.
If an opening has several eligible settlements, report all together
and distinguish openings from individual choices.

Measure first and second population, food, shortfall, deliveries,
investment work and changes in labor at the same opening. Keep native
and the pooled simple controls as points of reference. Include the
town, map, ordinary-owner map and unfamiliar shape splits. For
$Y_{ij}$, with $i$ selecting the mode donor and $j$ the rest of
the policy, compare

$$
Y_{11}-Y_{00}=(Y_{10}-Y_{00})+(Y_{01}-Y_{00})
                +(Y_{11}-Y_{10}-Y_{01}+Y_{00}).
$$

The interaction is part of the result. We also average each of the
two possible marginal differences for a symmetric allocation of
the total change. Neither term identifies a single job's return.
A program choosing a different mode also changes which later heads
are active. The alternative plans are fresh realizations from the
corresponding conditional distribution, with no adjustment to make
them successful. The one-order intervention and the native follow-up
cannot answer whether migration pays over a lifetime.

## Results

Across 384 openings, 315 had one eligible settlement each. The
remaining 69 had none. With both refits, all three encoders and both
initializations this makes 4,608 paired observations, including
3,780 eligible choices. The 9,216 hybrid submissions required 4,786
distinct requests after deduplication within an opening. Unchanged
mode draws reproduced the entire recipient request and outcome
exactly. The adjusted log probability matched the donor mode ratio
on those paths.

Each column uses the same starts. Population is per opening resident.
Unmet food divides shortages by actual demand. Food and work use
opening demand adjusted for elapsed time. Trades count settled
exchanges across the tracked group boundary. All measurements except
first population and order counts cover the two decisions. See
[physical units](../src/anthropocene_rl/three_graph/landscape_data.py#L61-L94)
and the [native counters](../tools/CapitalProbe/LandscapeCases.cs#L76-L120).

| Measurement | Original | Mode only | Other only | Refit | Mode share of change | Other share | Interaction before splitting |
|---|---:|---:|---:|---:|---:|---:|---:|
| First population | 1.01908 | .99496 | 1.01389 | .99159 | −.02321 | −.00428 | +.00182 |
| Second population | 1.16244 | 1.14880 | 1.15609 | 1.14405 | −.01285 | −.00555 | +.00160 |
| Unmet food | .15472 | .16699 | .15710 | .16789 | +.01153 | +.00164 | −.00148 |
| Food received | 2.12102 | 2.31412 | 2.13941 | 2.39555 | +.22462 | +.04991 | +.06303 |
| Slaughter | 1.08063 | 1.29679 | 1.12723 | 1.39030 | +.23961 | +.07005 | +.04690 |
| Production excluding slaughter | 1.04039 | 1.01733 | 1.01218 | 1.00525 | −.01499 | −.02015 | +.01613 |
| Settled trades | .10460 | .17253 | .11111 | .17773 | +.06727 | +.00586 | −.00130 |
| Production work | .12879 | .12663 | .12955 | .12755 | −.00208 | +.00084 | +.00015 |
| Infrastructure work | .00287 | .00360 | .00272 | .00359 | +.00080 | −.00008 | +.00013 |
| Requested work items | 1.49002 | 3.73264 | 1.63260 | 4.13650 | +2.37326 | +.27322 | +.26128 |

The last three columns are signed quantities. The first two of those
already include half of the interaction each. The reference tree
and native plans had 1.1837 and 1.2078 people after two decisions,
14.68% and 12.00% unmet food, and .168 and .070 trades respectively.
[All original comparisons](THREE_GRAPH_LIKELIHOOD.md) remain available.

**About 70% of the decline in second population is attributable to
which mode was taken** under this symmetric decomposition with equal
opening weights. The mode
term was negative in all twelve comparisons and the other term in
ten. These are related comparisons on reused openings. A second
choice of weights for one encoder does not create new worlds.

| Opening group | Switched pairs | Second population change | Mode contribution | Other contribution |
|---|---:|---:|---:|---:|
| All | 2,058 | −.01840 | −.01285 | −.00555 |
| Towns | 835 | +.00065 | +.00071 | −.00005 |
| Maps | 1,223 | −.02982 | −.02098 | −.00885 |
| Maps excluding slot zero | 1,188 | −.02704 | −.01953 | −.00751 |
| Continents | 416 | −.02016 | −.01343 | −.00673 |
| Pangaea | 399 | −.05212 | −.04591 | −.00621 |
| Archipelagos | 408 | −.01719 | −.00359 | −.01360 |

Every switch favored managing the settlement. The following
breakdown conditions the symmetric mode contribution on actual
switches, so the denominators differ from the table above.
Forgoing Dispatch on 559 occasions, all on
maps, cost .04731 people per opening resident and added 8.03
percentage points of unmet food on average. Foregoing Move on
1,499 occasions cost .02185 and added .55 points. Within those Move
switches, towns gained .00146 people per opening resident and maps
lost .05116. The affected openings differ. This cannot identify
the better of Move and Dispatch on the same opening.

Which settlement to manage and what work to fund both matter.
The Archipelagos split is especially sensitive to the later orders
when giving each opening equal weight. A sensitivity check shows why
that distinction matters.

| Group | Weight | Total change | Mode contribution | Share of decline |
|---|---|---:|---:|---:|
| All | Each opening | −.01840 | −.01285 | 69.8% |
| All | Each opening resident | −.04489 | −.03755 | 83.7% |
| Without Pangaea | Each opening | −.00952 | −.00414 | 43.5% |
| Without Pangaea | Each opening resident | −.04181 | −.03676 | 87.9% |
| Archipelagos | Each opening | −.01719 | −.00359 | 20.9% |
| Archipelagos | Each opening resident | −.06291 | −.05461 | 86.8% |

Compute the ratio after averaging the two contributions over both
initializations and all refits. The resident weighting uses the
opening linked population in each paired observation. These are
repeated histories. The table shows how much the interpretation
depends on the sampled mix of sizes and map histories.

An intervention that simply makes management more frequent will
also increase explicit work and exchange without establishing their
return. The [repeated deployment](THREE_GRAPH_DEPLOYMENT.md) follows
those orders through changing opponents.

## Reproduction

Use the frozen [original](THREE_GRAPH_UNION.md) and [refit](THREE_GRAPH_LIKELIHOOD.md)
files under the same lab root and the published `union.npz`,
`gate-weight.npz` and `likelihood.npz` in a fresh output directory.
The [numeric archive](../evidence/three-graph-elder/opportunity/mode-cross.npz)
preserves the sampled choices and request digests. The [report](../evidence/three-graph-elder/opportunity/mode-cross.json)
includes the underlying means for both seeds and all splits.

```bash
tg=anthropocene_rl.three_graph
python -m "$tg.mode_cross" "$lab/swap"
python -m "$tg.union_collect" "$lab/swap" --probe "$probe" --seeds 83 --direct --town-source "$lab/common" --shapes Towns Continents Pangaea Archipelagos
python -m "$tg.mode_effects" "$lab/swap" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest tests/test_mode_cross.py
```
