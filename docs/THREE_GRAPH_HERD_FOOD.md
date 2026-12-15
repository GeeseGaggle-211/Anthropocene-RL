# Do the matched husbandry results survive complete food accounting?

A follow-up after inspecting the [herd](THREE_GRAPH_HERDS.md) and
[harvest](THREE_GRAPH_HARVEST.md) results. The models and the original
selections are frozen. There are two distinct sources of supervision.

* The specialized models saw the skill pairs, cattle, antelope and goats
  during fitting. They predicted the original local measure.
* The irregular market models trained on the mixed economic menus,
  without this matched curriculum. They predicted complete harvest with
  or without auxiliary source losses. Evaluate transfer as trained,
  including all simpler baselines. Their inputs still use the originally
  fitted aggregation of animal counts, including averaging rather than
  summing over multiple herds. This is an intentional stress test of
  the deployed representation.

Replay all 98,304 inspection orders and 2,048 native branches. Require
identical public records, actions and previously measured outcomes,
and reconcile each resolution's food transfers with demographic
accounts. Compare the **same** selected programs under both measures.
For each assessment include the full menu, seven food options and
three irregular programs. Measure price loss separately. Keep the
three bids equally weighted when choosing a crew, as before. Quantify
the cost of an incorrect selection, the coverage attainable by checking
three proposals and the effect on consumption and herd retention.

## Detecting a real change in opportunity cost

A high rate of correct signs can come from always preferring the same
occupation. For two jobs $i,j$ and two paired settings $a,b$, define
$d_s = y_s(i)-y_s(j)$. Require $|d_a|>1$, $|d_b|>1$ and $d_a d_b<0$.
Credit a predictor only when it gives **both** directions correctly.
A tied forecast fails this check. Also count false reversals and
average missed food in the full set of paired decisions. Repeated
variants of one physical village are dependent. Report the number of
underlying starts.

Apply the following tests, first to the original target where a
preliminary inspection suggested a large effect of linking public
quantities, then to the full measure including passive aquatic
gathering. Change only the indicated setting. Keep all the other
factors and the workforce request paired.

| Change | Pairs |
|---|---|
| Field regime | Home herders against farmers, distant herders against farmers, home herders against fishers |
| Nonfarm pasture | Distant herders against home herders and against farmers |
| Dairying | Home herders against farmers and against fishers |
| Field regime or pasture | Distant herders against gatherers |

Also ask whether the actors can exploit the pasture or skill **given
what is visible**. Count complete pairs of equal public inputs and
reversals within them. A public view can disclose a different
geography without disclosing how productive an actual claim will be.
Do not use observed harvest to repair a model input.
