# Does a forecast help the Elder choose between its own orders?

## Protocol before drawing additional orders

The [mixed curriculum](THREE_GRAPH_UNION.md) checks each actor
on one direct draw and grades a separate forecaster on an exploratory
menu. A decoder may cover good strategies that it rarely samples.
It might also concentrate on orders unlike any seen by the score
model. Distinguish the cost of generating alternatives from the
cost of choosing badly within them.

Keep every pooled model frozen. For each of the 144 ordinary trading
towns and 240 procedural decisions, give each policy four independent
conditional draws from exactly the same public state. Retain the
original common random key as the first and key three disjoint
streams by draw ordinal. Hold those streams in common across methods.
Use both paired starts for the graph, flat and combined networks
and for all seven simple policies. Require identical requests and
native outcomes for every first draw from the union study.
Every draft is a full program, including its own chance of staying,
publishing prices and placing projects. Preserve failed economic
attempts, repeats and conditional choices. Deduplicate only for the
simulator. A repeated draw still occupies its place in the budget.
No fallback to the previous workforce or the native planner.

Measure one, two and four draws per policy. Also use two heterogeneous
menus with the same total budget of four, using

* one draw each from the three neural proposals and the tree policy
* one from each of the previous-workforce, tree, interaction and
  nearest-neighbor controls

The original heterogeneous menus reuse the first draw key across
their four methods. Four samples from one method use distinct keys.
Following review, repeat each heterogeneous menu with four distinct
keys, rotating their assignment through all four cyclic positions.
This separates sharing random draws from changing suppliers of orders.
Treat those rotations as dependent views of the same stored decisions.

Use the unmodified simulation for settlement and the same automatic
continuation as the original mixed curriculum. Submit each proposed
order at its original opening against common neighbors. The following
selection exercises use only public features of the state and the
submitted actions. Do not give the selector a proposal source, log
likelihood, index, future trace, scenario tag or actual outcome.

1. Report the first draw, uniform expectation over all draws and
   attainable best result. An oracle is a ceiling only.
2. Grade the ordinary and opportunity heads for each encoder and all
   five non-neural scorers from the same pooled training data. Pair
   the initialization of the proposer with that of the scorer. Keep
   both scores and receipts. Grade a common selector on alternatives
   from each proposal family and each heterogeneous menu. Split exact
   ties equally over draws. Evaluate public scores independently for
   first residents, first food, subsequent residents, non-slaughter
   production, trade and infrastructure labor. Also measure food under the first
   residents objective using first food as a tie break, as in the
   original teacher. Do not turn these into one reward.
3. Count openings where four samples never reach the native result
   and those where the forecast lost a reachable result. Measure the
   degree of agreement between the best and worst forecasted and
   realized alternatives. Compare each scorer with itself on the
   twelve exploratory profiles. That menu has a different proposal
   budget and training support. Report performance on each map
   and on scarce and advanced inspection economies separately.
4. Treat the selected order as the decision. Never feed any result
   of an unselected proposal back into policy memory. This is a
   supervised diagnostic of ability to direct search. No simulator
   calls are needed to compute the frozen proposal scores, and no
   result establishes performance under policy updates.

These are repeated observations of previously inspected worlds. Keep
the two starting seeds paired and 83 for inspection only. No new
checkpoint selection or production sampling change follows from this test.

## Results with actual proposals

Across 384 decisions, two paired initializations and four draws each,
30,720 requests reduced to 21,242 distinct submissions within those
decisions. We verified the first action against its earlier request and
receipt. At each decision value a tie in forecast by the mean outcome
of the tied **draws**, so an order sampled twice receives twice the
weight. The maximum in hindsight applies to the same proposals.

**A four-draw forecast recovered some of the available gain. Even
perfect selection on these four often failed to reach native.**
The numbers below are people at the first resolution per opening
resident. Each decision has equal weight. The opportunity head
chooses among its own actor's drafts. The unnamed simple controls
use their own public regressors. Previous and Equal have no scorer
of their own and use trees, indicated by an asterisk.

| Proposer | First | Chosen of two | Random of four | Chosen of four | Best of four | Native unreachable | Reachable and missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph | 1.0201 | 1.0360 | 1.0218 | 1.0433 | 1.0637 | 37.9% | 6.6% |
| Flat | 1.0190 | 1.0354 | 1.0189 | 1.0421 | 1.0638 | 38.2% | 5.3% |
| Combined | 1.0181 | 1.0376 | 1.0181 | 1.0441 | 1.0633 | 37.2% | 5.9% |
| Trees | 1.0369 | 1.0493 | 1.0395 | 1.0560 | 1.0693 | 31.5% | 2.5% |
| Mean | 1.0129 | — | 1.0194 | 1.0166 | 1.0610 | 38.8% | 8.5% |
| Nearest | 1.0237 | — | 1.0300 | 1.0372 | 1.0680 | 34.9% | 6.8% |
| Ridge | 1.0175 | — | 1.0223 | 1.0426 | 1.0548 | 37.2% | 2.9% |
| Interaction ridge | 1.0084 | — | 1.0117 | 1.0349 | 1.0507 | 40.6% | 3.1% |
| Previous* | .9961 | — | 1.0018 | 1.0351 | 1.0506 | 41.2% | 4.2% |
| Equal* | .9335 | — | .9343 | .9544 | .9759 | 42.7% | 2.5% |

Native averaged 1.0925. Both percentages use **all** opening and
initialization pairs in the denominator. Native may submit orders
outside the four. Graph, flat and combined had a real population
choice in 43.4%, 42.2% and 43.4% of four-draw menus. Their forecasts
included a best realized order 78.9%, 77.1% and 76.6% of the time
with fractional tie credit. Counting every flat menu inflates the
apparent skill. Restricting to menus with a genuine choice gives
51.35% graph vs 37.24% at random (333 menus), 45.83% flat vs 35.19%
(324), 45.95% combined vs 34.98% (333), and 49.21% trees vs 32.42%
(273). The same three first-population forecasts selected
1.063, 1.061 and 1.064 on maps and 1.011 on towns. On the held
Archipelagos shape the values were 1.063, 1.053 and 1.061. Trees
reached 1.083 there.

### Who proposes and who selects?

| Proposer, four draws | Graph cost | Flat cost | Combined cost | Trees |
|---|---:|---:|---:|---:|
| Graph | 1.0433 | 1.0397 | 1.0439 | 1.0445 |
| Flat | 1.0422 | 1.0421 | 1.0480 | 1.0453 |
| Combined | 1.0417 | 1.0407 | 1.0441 | 1.0457 |
| Trees | 1.0552 | 1.0563 | 1.0576 | 1.0560 |
| Diverse, disjoint keys | 1.0460 | 1.0494 | 1.0508 | 1.0500 |
| Simple, disjoint keys | 1.0462 | 1.0504 | 1.0485 | 1.0521 |

The last two rows average the four key rotations. With a common
key the four diverse proposers gave 3.45 distinct actions on average,
and the simple group 3.03. Disjoint keys brought both to 3.99.
The ceiling rose from 1.0619 to 1.0711 and from 1.0497 to 1.0700.
The ceiling for four tree drafts was 1.0693. A heterogeneous panel
alone did not explain the effect.

The twelve exploratory orders in the [earlier menu](THREE_GRAPH_UNION.md)
had ceiling 1.0786. Scoring those proposals gave 1.0395, 1.0467,
1.0443 and 1.0464 under the same four columns. Its larger budget
and different proposal distribution both matter. The individual
absolute heads on four own drafts reached 1.0452 graph, 1.0397 flat
and 1.0432 combined. A relative forecast is useful but has no
universal advantage over a predicted level.

### Separating outcomes

Each entry is a change from taking the first draw to scoring four
orders on the specified quantity. Each column involves **its own**
selection. They cannot all be credited to one executed policy.

| Proposer and scorer | First people | Later people | Non-slaughter food | Trades | Infrastructure work |
|---|---:|---:|---:|---:|---:|
| Graph cost | +.0232 | +.0248 | +.0650 | +.0625 | +.0014 |
| Flat cost | +.0231 | +.0200 | +.0686 | +.0573 | +.0013 |
| Combined cost | +.0260 | +.0308 | +.0826 | +.0703 | +.0014 |
| Trees | +.0192 | +.0077 | +.0586 | +.0459 | +.0004 |

Asking directly for first food gave 2.647, 2.522 and 2.953 for the
three cost heads, against 2.150 for native. Keeping first people
primary and breaking forecast ties with food gave **1.224, 1.780
and 1.833 food**. A high first food ratio can include slaughter
and has a small opening denominator in some villages. More draws
cannot be evaluated by this measure alone. The best infrastructure
work across four was .00495, .00482 and .00529 vs native .00646.
These results motivate measuring missed opportunities before fitting
a stronger ranker. The [shortfall audit](THREE_GRAPH_SHORTFALL.md)
computes how much of the gap to native lies outside the four orders.

The difference in the food comparison was concentrated in the
towns. Changing from people then food to food alone gave 1.158 →
4.947 graph, 2.593 → 4.588 flat and 2.719 → 5.702 combined there.
On maps it gave 1.263 → 1.266, 1.292 → 1.282 and 1.301 → 1.304.
The map sample includes 11 focal owners in the human player slot.
For trade access see the [slot audit](THREE_GRAPH_PARTICIPATION.md).

### Replay

Use the frozen `common` archives and run from the learner root with
the same CapitalProbe build as the direct union study. All public
drafts are scored before using realized outcomes to grade them.

```bash
m=anthropocene_rl.three_graph
p=artifacts/three_graph/opportunity
mkdir -p "$p/redraw"
python -m "$m.redraw_probe" "$p/redraw"
python -m "$m.union_collect" "$p/redraw" --probe "$PROBE" \
    --seeds 83 --food --direct --town-source "$p/common" \
    --shapes Towns Continents Pangaea Archipelagos
python -m "$m.redraw_report" "$p/redraw"
python -m pytest -q tests/test_redraw.py
```

Replay [all score tables](../evidence/three-graph-elder/opportunity/redraw.json)
from the [draws, forecasts and results](../evidence/three-graph-elder/opportunity/redraw.npz)
and [first-draw control](../evidence/three-graph-elder/opportunity/union.npz)
using `redraw_report.summary`. In a catalog, subtract `regret`
from `best` to obtain the selected value. The separate
[message experiment](THREE_GRAPH_MESSAGE_SCOPE.md) scores these
same orders while changing how economic relationships are used.
