# Does forecasting improve a sampled order?

## Plan after independent review

Large gains in [ranking candidate orders](THREE_GRAPH_OPPORTUNITY.md)
coexist with small changes in the [sampled action](THREE_GRAPH_PROPOSALS.md).
This follow-up separates the two auxiliary signals on an otherwise
identical actor. It uses the same 320 fitting decisions and 240
inspection decisions, without generating new training teachers.

For each of the original three models, keep the original initializations
73 and 79, fresh keyed sampling streams, eight passes, optimizer,
clipping, order, conditional density, workforce prior and masks.
Keep the full registered parameters even if a head is unused. No weight
of an inactive head influences the actor. Use the same winner of each
fitting menu, determined by receipt per unit of opening need over two
turns. All four conditions include supervised action likelihood.
Additional gradients reaching the actor are as follows.

| Fit | Ordinary forecast | Dedicated contrast |
|---|---|---|
| Imitation | No | No |
| Original detached | Yes | No |
| Contrast alone | No | Yes |
| Original joint | Yes | Yes |

An ordinary forecast predicts physical levels with a loss on both
levels and within-opening differences. A dedicated forecast predicts
only within-opening differences through separate heads with their own
normalization. See [ordinary and relative losses](../src/anthropocene_rl/three_graph/landscape_probe.py).
The original detached fit still updates the relative heads separately.
The inactive heads of the new fits have no gradients. Neither contributes
extra scores or reranked samples during action selection.

Measure, separately, how well the held best proposal's latent choices
are predicted and how well a fresh sampled action does in native play.
Use the original public openings, one direct sample per initialization,
the native continuation and the original simple controls. Verify
proposals and receipts against their previous archives where reused.
Report paired changes within map, the balance of gains and losses,
trade, unfilled demand and people. Inspectable teacher density is
a measure of matching a sampled trace. Several traces can produce
one rounded command. This density does not estimate the probability
of a particular executed workforce.

These comparisons address the specific loss functions and sampling
budget above. They do not match model capacity across architectures,
choose a new policy, specify a terminal reward or exercise PPO.
All results on stream 83 are repeated diagnostics on known worlds.
