# Does changing the batch change the order?

## Inspection plan before running the fitted policies

A graph can represent the same world with differently ordered rows.
The [small permutation test](../tests/test_three_graph.py) checks the
encoder on an artificial observation. Extend that check through the
fitted action and cost heads on the [mixed study](THREE_GRAPH_UNION.md).
No new fit. Keep all 384 inspection decisions, both starts, three
architectures, the five proposal classifiers, previous and equal labor.
Keep trade active, including the shape and reserves of every published
curve. Preserve the simulator's actual public identifiers, route
order, names, physical quantities and position in time.

Use the original batches of eight as reference. Apply four changes
separately. Reverse entity rows, edge rows and candidate rows within
each observation. Reverse the eight members of a batch. Put each
decision in a different batch of eight unrelated decisions drawn
across the four panels. Finally place the decision alone. Recompute
the public features and the binding of each original proposal from
the permuted observation. Reassociate outputs by semantic candidate,
proposal and decision. The only input to the live actor is a public
query. Proposals are used separately for scoring and may not influence
job or price choices.

Inspect numerical changes in logits, level and dedicated forecasts,
the winning set per physical objective, tie-averaged regret, profile
classification and a fresh action with identical sampling keys.
Distinguish exact requests from changed floating quantities and
changed discrete decisions, including employment and project order.
Retain the old draws as well as the new branch's draws. Compare the
likelihood of a common pre-rounding sample when logits differ. Use
$10^{-5}$ of the larger of one and the reference magnitude to flag
numerical differences. Count changes in discrete choices even below
that threshold. These diagnostics distinguish a batching fault or
unintended use of row order from limited numerical precision. They
cannot show invariance to changing a real partner, changing available
labor or inserting fictitious nodes in a real village.

## Results of varying input order

No discrete employment, project, price participation, mode or
profile decision changed in 30,720 paired comparisons. We could
evaluate every reference action under the varied input. Small
floating-point changes did occur. Each row below includes 7,680
sampled requests and 169,728 comparisons of proposal scores.

| Change | Requests differing exactly | Maximum change in quantity | Maximum change in likelihood diagnostic | Maximum score change | Different winning sets |
|---|---:|---:|---:|---:|---:|
| Reverse public rows | 429 | 1.13e−6 | 1.76e−7 | 1.97e−6 | 0 |
| Reverse batch members | 0 | 0 | 0 | 0 | 0 |
| Mix unrelated members | 0 | 0 | 0 | 0 | 0 |
| Submit each decision alone | 627 | 1.12e−6 | 3.90e−7 | 2.29e−6 | 1 |

None exceeded the specified tolerance. The lone change in winners
came from the graph level head. Its measured tie-averaged opportunity
loss stayed the same. This is evidence against an ordering fault
explaining the observed shortfall on these CPU cases. Exact replay
still requires storing the actual samples. Small continuous changes
could cross physical thresholds elsewhere. We have no corresponding
GPU guarantee.

[Comparison tables](../evidence/three-graph-elder/opportunity/stability.json)
and [per-decision data](../evidence/three-graph-elder/opportunity/stability.npz)
use the same trained policies and inputs as the union study. To
repeat, run `python -m anthropocene_rl.three_graph.stability_probe "$lab/stability"`
then `python -m anthropocene_rl.three_graph.stability_report "$lab/stability" --out "$out"`
with the union archive and local fit artifacts available.
