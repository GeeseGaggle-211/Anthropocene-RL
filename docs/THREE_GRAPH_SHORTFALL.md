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
