# Which decisions does imitation reward?

## Plan before full refitting

The [upper-choice experiment](THREE_GRAPH_GATE_WEIGHT.md) repaired
one probability after fitting. More complete economic orders and
more trading followed even with a constant-frequency correction in
the held towns. This experiment asks what happens when the same
encoders and all the action heads learn jointly from the beginning.
No change to the actor's choices at inference.

For one opening let $n$ be the number of active random draws in its
teacher's submission and $L$ the sum of their negative log densities.
These include the ordinary decision, conditional destinations, labor,
work, trade, policy, claim, and expedition draws, including incidental
hunting. Deterministic choices have no likelihood contribution. Let
$G$ be the sum for ordinary decisions with an economic choice and
at least one alternative. The likelihood of the chosen mode marginalizes
the legal targets with the original log-mean-exp. A target conditional
on that mode remains in $L-G$.

* The existing joint objective uses $L/\max(1,n)$. The length depends
  on the teacher's choices. This is the existing pooled comparison.
* **Constant** uses $L/\max(1,\bar n)$ where $\bar n$ is the mean
  of $n$ over **all fitting openings**. This preserves joint maximum
  likelihood up to a fixed scale. Longer orders can contribute more
  gradient in total.
* **Separate** uses $G+(L-G)/\max(1,n)$. This changes only the
  coefficient on the first decision for each eligible settlement and
  can increase its weight against the physical objectives. All other
  draws keep their previous coefficient. It is an explicit alternative
  training objective.

Keep the original level and contrast supervision, pooled public records,
anchored workforce prior, initialization, optimizer, order of minibatches
and eight passes. Compare both starts (73 and 79) for graph, flat and
combined on 640 fitting openings and inspect 384 openings on 83.
Keep the simple controls and native reference from the common draws.
Report ordinary log loss and probabilities, fresh proposed labor,
imports, trade frequency, capital, food and population. Inspect the
unfamiliar shape separately. A better teacher likelihood may leave
the economics unchanged or hurt it. Retain full log densities for
new orders and replay independent of the training loss. These are
supervised stability diagnostics. No PPO change or architecture
selection follows from the reused inspection panel.

## Observed result

**Changing the imitation objective lowered log loss on the teacher's
mode choices while reducing the population supported by the
resulting plans.** The direction held at each paired initialization
of all three architectures under both alternative objectives. All
twelve refits reduced the average negative log likelihood of the
ordinary choice, increased settled transactions, raised unmet food
and left fewer residents after the common second decision. The twelve
comparisons reuse both openings and original controllers. Count them
as paired observations within one experiment.

### From likely decisions to actual orders

Of the 315 inspection settlement decisions with a choice between
the economy and another mode, 245 teacher decisions (77.8%) selected
the economy. Weighting by reciprocal program length reduced that
frequency to 15.6%. On the [fitting streams](THREE_GRAPH_GATE_WEIGHT.md)
it was 448 of 552 (81.2%), or 19.9% after weighting. The
remaining columns measure actual direct orders on **all** 384
openings, with the 144 price-setting towns and 240 map decisions
weighted equally per opening. There were 4,608 new submissions and
3,944 distinct requests after deduplicating within each decision.
No rescoring or selection followed the draw.

| Actor | Ordinary NLL in nats | Mean probability of management | Managed people / opening | Price terms | Moves | Trades | Infrastructure work | Unmet / required |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph original | 1.1215 | .301 | .249 | 2.07 | .525 | .096 | .0029 | .1496 |
| Graph constant | .6643 | .890 | .706 | 5.95 | .169 | .180 | .0038 | .1702 |
| Graph separate | .6362 | .875 | .693 | 5.73 | .171 | .185 | .0038 | .1638 |
| Flat original | 1.1830 | .301 | .248 | 2.05 | .509 | .105 | .0027 | .1578 |
| Flat constant | .6613 | .882 | .699 | 5.74 | .198 | .182 | .0035 | .1709 |
| Flat separate | .6524 | .901 | .708 | 5.93 | .164 | .177 | .0035 | .1666 |
| Combined original | .9848 | .359 | .293 | 2.34 | .464 | .112 | .0030 | .1568 |
| Combined constant | .6511 | .874 | .693 | 5.72 | .184 | .180 | .0034 | .1702 |
| Combined separate | .6433 | .885 | .699 | 5.47 | .160 | .163 | .0034 | .1656 |
| Trees | — | — | .553 | 4.65 | .233 | .168 | .0036 | .1468 |
| Native | — | — | — | — | — | .070 | .0065 | .1200 |

The probabilities exceed the teacher's mean after refitting. Lower
log loss alone does not guarantee calibration. Price terms count
entries submitted, moves count opening orders and trades count
observed external exchanges across two resolutions. The fraction of
orders with any exchange rose from 6.77–7.68% to 10.81–12.50%
across the paired means. Food imports in units
of opening demand scaled for the elapsed time were below .0003
on the original neural draws and .0007–.0009 on the refits.
Infrastructure work divides actual worker intervals by that same
measure of demand. Counting work does not establish completion or
benefit. The food shortfall uses each history's actual requirement.
The native comparison takes the AI opening followed by a fresh
automatic economy order for eligible focal settlements, the same
continuation rule used for the submitted openings.

### Population by domain and time

The next table reports people per opening resident. First and
Second use the closing counts after the indicated decision.
Weighted uses opening population as weight for the second result.
The last column isolates the map shape absent from fitting.

| Actor | First | Second | Weighted | Towns second | Maps second | Archipelagos second |
|---|---:|---:|---:|---:|---:|---:|
| Graph original | 1.0201 | 1.1589 | .9545 | 1.0224 | 1.2409 | 1.2237 |
| Graph constant | .9876 | 1.1399 | .8991 | 1.0228 | 1.2101 | 1.2116 |
| Graph separate | .9919 | 1.1462 | .9105 | 1.0228 | 1.2203 | 1.2181 |
| Flat original | 1.0190 | 1.1662 | .9406 | 1.0220 | 1.2526 | 1.2548 |
| Flat constant | .9938 | 1.1505 | .8919 | 1.0229 | 1.2270 | 1.2399 |
| Flat separate | .9917 | 1.1416 | .8920 | 1.0229 | 1.2129 | 1.2191 |
| Combined original | 1.0181 | 1.1622 | .9301 | 1.0222 | 1.2462 | 1.2340 |
| Combined constant | .9918 | 1.1446 | .8907 | 1.0229 | 1.2175 | 1.2188 |
| Combined separate | .9928 | 1.1415 | .8969 | 1.0229 | 1.2127 | 1.2143 |
| Trees | 1.0369 | 1.1837 | .9930 | 1.0235 | 1.2799 | 1.2786 |
| Native | 1.0925 | 1.2078 | 1.0580 | 1.0254 | 1.3172 | 1.3098 |

Previous staffing, equal staffing, mean, nearest, ridge and interaction
ridge gave 1.1415, 1.0816, 1.1623, 1.1708, 1.1747 and 1.1574 for
Second. These controls choose or draw a proposal differently from
a fully conditional actor. The full group tables include both runs
and splits by town endowment and map shape.

The overall increase in `FoodReceived` per unit of opening demand,
scaled to elapsed time, hides a shift in source. On maps, the original
three actors had 1.249, 1.244 and 1.241 over two turns. The refits
had 1.178–1.198. In towns, slaughter alone
rose from 2.963, 2.653 and 3.027 to 3.529–3.843. For the graph,
town harvest excluding slaughter fell from .772 to .701 and .700.
The effects on population were concentrated on maps. All eleven
reserved-slot openings remain in the map aggregate as in the
[original panel](THREE_GRAPH_PARTICIPATION.md). These are observed
effects of changing the entire fit. See the [crossed evaluation](THREE_GRAPH_MODE_CROSS.md)
for a comparison changing only a specific decision.

## Replay

Use the [mixed](THREE_GRAPH_UNION.md) and [mode](THREE_GRAPH_GATE_WEIGHT.md)
inputs and saved baseline controllers. Create a fresh `likelihood`
directory under the same `lab` root and build the diagnostic
CapitalProbe with the direct engine. Run with the learner package
on the Python path. The report expects the original `union.npz`
and `gate-weight.npz` in the output directory.

```bash
tg=anthropocene_rl.three_graph
mkdir -p "$lab/likelihood"
for s in 73 79
do
  python -m "$tg.likelihood_probe" "$lab/likelihood" fit --seed "$s"
done
python -m "$tg.likelihood_probe" "$lab/likelihood" draft
python -m "$tg.union_collect" "$lab/likelihood" --probe "$probe" --seeds 83 --food --direct --town-source "$lab/common" --shapes Towns Continents Pangaea Archipelagos
python -m "$tg.likelihood_report" "$lab/likelihood" --out "$out"
python -m pytest tests/test_likelihood.py tests/test_gate_weight.py
```

The [held archive](../evidence/three-graph-elder/opportunity/likelihood.npz)
and [report](../evidence/three-graph-elder/opportunity/likelihood.json)
retain raw probabilities as log values on legal support, execution
measures and fitting histories. Tests check the gate gradient, original
likelihood factors, replay of all published tables and rejection of
misaligned openings or unnormalized probabilities.
