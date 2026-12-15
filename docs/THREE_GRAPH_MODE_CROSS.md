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
