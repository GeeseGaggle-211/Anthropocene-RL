# When could a better forecast match the native decision?

## Analysis plan on the archived openings

The [four-draw study](THREE_GRAPH_SAMPLING.md) reports how often the
planner is out of reach. This follow-up asks how **large** the missed
opportunity is. A surplus in a town cannot feed people on another
map. Use the previous signed averages alongside a second measure that
counts each deficit before averaging. This is a descriptive audit of
a known sample and a prospective check on the forthcoming nested
candidate sets. No new fitting, controller, simulator reward or change
in observation. Native is a reference policy, with no claim of optimality.

Let $b$ be the measured native response to one physical question,
$y_i$ the realized response to submitted order $i$, $m=\max_i y_i$
and $p_i$ the choice probabilities after breaking forecast ties.
Define $x_+=\max(x,0)$. Then

$$
\sum_i p_i (b-y_i)_+ =
(b-m)_+ + \sum_i p_i \left[\min(b,m)-\min(b,y_i)\right].
$$

* The first term is the deficit remaining even with perfect selection
  within this menu. More accurate estimates with these proposals fixed
  cannot recover it.
* The second is the deficit perfect choice could recover. Split this
  further according to whether at least one submitted proposal reached
  native in the same situation. Even when every order falls short,
  selection can reduce the loss.
* Also measure performance above native, and the gap of the first
  proposal. Check that subtracting the surplus from the deficit
  recovers the signed comparison. Allow an action to beat native on
  one quantity and fall behind on another. Each quantity is ranked
  separately. A forecast tie averages **after** taking the positive
  parts. Averaging the actions before clipping would hide failures.

On the archived four-draw study preserve sample multiplicity and match
rankers to the same paired initialization. Keep each actor, both neural
forecast heads and every simpler comparator. Include the mixed-source
and simple panels, rotating the four random keys. On the
[larger held menus](THREE_GRAPH_PREVIEW.md) give each distinct order
one vote as before. Check nested support for every opening and each
question. Give one vote to each of 384 decisions. Separately report
resident-weighted results, paired runs, the 144 ordinary trading towns,
240 map openings, map openings with a nonzero focal owner, and the
unfamiliar Archipelagos shape. Use original controller slots. Choices
made at different dates in the same world share a history.

## Four fresh draws

Use each actor's own cost readout for the first three rows. Previous
and Equal use trees to select. All figures except the last column
are **missing residents per opening resident** at first resolution,
averaged over paired initializations and openings. First and Chosen
are deficits on the first draw and after scoring all four. Floor is
the deficit with hindsight. The next two columns explain the
recoverable part of Chosen. The last column divides mean Floor by
mean Chosen. Lower deficits are preferable. A high fraction can
result from either good selection or poor proposals.

| Proposer | First | Chosen | Floor | All four below native, avoidable | Native reachable, avoidable | Floor / Chosen |
|---|---:|---:|---:|---:|---:|---:|
| Graph | .0827 | .0602 | .0445 | .0088 | .0070 | 73.9% |
| Flat | .0845 | .0622 | .0443 | .0124 | .0056 | 71.1% |
| Combined | .0853 | .0607 | .0451 | .0102 | .0054 | 74.4% |
| Trees | .0678 | .0510 | .0407 | .0072 | .0031 | 79.8% |
| Mean | .0897 | .0859 | .0475 | .0210 | .0173 | 55.4% |
| Nearest | .0796 | .0671 | .0418 | .0147 | .0106 | 62.3% |
| Ridge | .0823 | .0597 | .0492 | .0074 | .0030 | 82.5% |
| Interaction ridge | .0921 | .0682 | .0541 | .0100 | .0041 | 79.3% |
| Previous | .1008 | .0639 | .0516 | .0085 | .0038 | 80.7% |
| Equal | .1604 | .1401 | .1214 | .0168 | .0020 | 86.6% |

The graph's signed difference against native is .0602 in shortfalls
less .0110 in surpluses, giving .0492. Avoiding .0157 of shortfalls
with a perfect scorer would still leave .0445 in losses. The actor
would need to propose different orders to remove the rest. A different
proposer could also be harder to score. The measured bound applies
only to these sampled programs and this physical question.

* The shares at 73 and 79 respectively were 68.9% and 79.3% graph,
  73.5% and 69.0% flat, 72.9% and 75.9% combined. Weighting by
  residents gave 77.7%, 71.7% and 81.4%. Excluding the 11 focal
  reserved slots and all towns gave 72.8%, 70.4% and 73.8%.
* On the three map shapes together Chosen was .0952, .0985 and
  .0961. In the 144 trading towns it was .0019, .0018 and .0017.
  Population and food have different distributions across the two
  domains.
* Proposing one draw each from graph, flat, combined and trees on
  disjoint keys reduced the floor to .0385. The three neural cost
  heads left .0588, .0558 and .0547 respectively. Trees left .0546
  on those proposals and .0510 on its own four. A simple union of
  previous, trees, interaction ridge and nearest reached a floor of
  .0391, with .0524 left after tree selection. Compared with four
  tree proposals, the diverse floor was .01576 lower on Continents
  but .00527 higher on Pangaea. Rotating four keys reuses draws.
* Scoring exclusively for food excluding slaughter over two decisions
  produced deficits of .0760, .1065 and .0834 per unit of demand
  at the opening population scaled to the elapsed time.
  Perfect selection could bring them down to .0440, .0511 and .0436.
  The corresponding trading deficits were .0404, .0365 and .0365
  transactions, with floors .0365, .0326 and .0326 when selecting
  for trades. Opening priorities cannot achieve all these optima
  simultaneously.

The [numeric comparisons](../evidence/three-graph-elder/opportunity/shortfall-four.json)
index each proposer, selector and run separately. Reconstruct with
`python -m anthropocene_rl.three_graph.proposal_shortfall four` from
the learner root, passing `--out` to a directory containing
`redraw.npz` and `union.npz` without an existing result. To verify
the published result in place use `tests/test_proposal_shortfall.py`.

## What the larger action sets changed

**Even a perfect scorer could not close the population gap.**
For 384 openings we examined 5,409 distinct submissions from
20 proposers, 11,744 from 68 and 13,175 from 116. The population
deficit that could never be recovered by selection fell from
3.36 to 3.11 per 100 initial residents. The difference in available
food was much larger. Each wider set includes every program in
the previous one. The same program has the same score throughout.

Each column below uses a separate objective. The entries report
shortfalls relative to the native first decision for the same
owner. Units are first residents per initial resident, food per
unit of opening demand, types of new construction with some work
produced, and trade records over two decisions. A surplus counts
as zero deficit. Floor gives perfect choice within the menu.
Uniform chooses among distinct submissions. Trees use the ledger
and projected bands. Neural rows take the highest logit of the
corresponding policy with the learned forecast link active, split
ties and average two starts. Smaller is better.

| Proposers and rule | Residents | Food | Capital | Trade |
|---|---:|---:|---:|---:|
| 20 floor | 0.0336 | 0.7483 | 0.5104 | 0.0130 |
| 20 uniform | 0.0987 | 1.2407 | 0.9609 | 0.0341 |
| 20 trees | 0.0542 | 0.9032 | 0.5903 | 0.0182 |
| 20 graph | 0.0712 | 0.9249 | 0.6302 | 0.0156 |
| 20 flat | 0.0750 | 0.9265 | 0.6393 | 0.0182 |
| 20 combined | 0.0745 | 0.9494 | 0.6341 | 0.0182 |
| 68 floor | 0.0313 | 0.6440 | 0.4740 | 0.0130 |
| 68 uniform | 0.0980 | 1.2172 | 0.9767 | 0.0338 |
| 68 trees | 0.0543 | 0.7748 | 0.5779 | 0.0130 |
| 68 graph | 0.0718 | 0.8601 | 0.6250 | 0.0156 |
| 68 flat | 0.0693 | 0.8605 | 0.6276 | 0.0169 |
| 68 combined | 0.0668 | 0.8476 | 0.6146 | 0.0182 |
| 116 floor | 0.0311 | 0.5502 | 0.4479 | 0.0130 |
| 116 uniform | 0.0988 | 1.2039 | 0.9749 | 0.0333 |
| 116 trees | 0.0541 | 0.6856 | 0.5601 | 0.0130 |
| 116 graph | 0.0711 | 0.7942 | 0.6055 | 0.0156 |
| 116 flat | 0.0725 | 0.8304 | 0.6055 | 0.0169 |
| 116 combined | 0.0661 | 0.7899 | 0.5990 | 0.0182 |

Meals foregone on one map remain a problem even when a trading
town has several times its immediate needs. The [proposal
study](THREE_GRAPH_PREVIEW.md) also reports the amount missed
versus the menu's best result. That amount includes opportunities
to **exceed** native. The measures can disagree.

### First population on the widest set

The two columns after Floor split recoverable loss according to
whether any proposal reached the native result. Subtracting Deficit
from 1.0925 and adding Surplus gives the chosen mean. A deficit
of .0711 therefore does not imply a decline of 7.11% from the
opening population.

| Selector | Deficit | Floor | Below native throughout | Native reachable | Surplus | Chosen mean |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 0.0988 | 0.0311 | 0.0362 | 0.0316 | 0.0069 | 1.0006 |
| trees | 0.0541 | 0.0311 | 0.0132 | 0.0098 | 0.0117 | 1.0501 |
| graph | 0.0711 | 0.0311 | 0.0215 | 0.0185 | 0.0120 | 1.0335 |
| flat | 0.0725 | 0.0311 | 0.0249 | 0.0165 | 0.0127 | 1.0327 |
| combined | 0.0661 | 0.0311 | 0.0212 | 0.0138 | 0.0122 | 1.0387 |

In this comparison, between 43% and 47% of the neural deficit
came from the available orders. Improving offers and improving
selection address different parts of the problem.

| Panel | Floor | Trees | Graph | Flat | Combined |
|---|---:|---:|---:|---:|---:|
| all | 0.0311 | 0.0541 | 0.0711 | 0.0725 | 0.0661 |
| towns | 0.0006 | 0.0015 | 0.0007 | 0.0007 | 0.0007 |
| maps | 0.0494 | 0.0857 | 0.1133 | 0.1155 | 0.1053 |
| Archipelagos | 0.0411 | 0.0775 | 0.1118 | 0.1223 | 0.1052 |
| Nonzero owner on map | 0.0479 | 0.0847 | 0.1144 | 0.1161 | 0.1052 |
| By resident | 0.0899 | 0.1468 | 0.1991 | 0.2079 | 0.1940 |

Large populations carry more weight in the last row. Weighting
that way raised the floor to .0899 and the selected deficit to
.1940–.2079 for the three neural policies. The smaller deficit
in the constructed towns is a poor guide to the size of the error
on maps. These are single interventions with a common continuation.

[All 372 comparisons](../evidence/three-graph-elder/opportunity/shortfall-nested.json)
include each initialization, alternative predictor and panel.
After the [menu replay](THREE_GRAPH_PREVIEW.md), use
`python -m anthropocene_rl.three_graph.proposal_shortfall nested`
with the directory containing `forecast-fresh.npz` as `--out`.
To check the existing archives, run
`python -m pytest tests/test_proposal_shortfall.py`.
