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
