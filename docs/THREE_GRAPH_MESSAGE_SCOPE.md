# What does routing a message to the right economic entity buy?

## Diagnostic plan

The encoders in the [original actor comparison](THREE_GRAPH_ACTOR_LOSSES.md)
differ in parameter count and which observations they can preserve.
The [routing study](THREE_GRAPH_ROUTING.md) changed a numerical auxiliary
readout at fixed backbone. This additional study tests dependence on
where the **backbone** delivers messages. It also measures sensitivity
to the number of trainable weights in the flat MLP.

Use exactly the [pooled curriculum](THREE_GRAPH_UNION.md), including
640 fitting decisions, separate paired starts 73 and 79, held 83,
26 physical levels and contrasts, action likelihood, prior workforce
locations, all conditional heads and eight passes in the same order.
Keep all earlier fits and baselines. No new algorithm for payment,
employment, consumption, continuation or action legality.

## Identical parameters and initial inputs

Start with each original graph and combined encoder. Preserve the
training vocabulary, public numeric features and actions, typed
relation records, attention mechanism, number of incoming messages and
all network shapes. In each local and cross-domain attention block,
after relation-specific reduction, change where the combined message
and degree vector is delivered. Apply the same operation during fitting
and inspection. For recipient $i$ let $m_i$ denote that vector.

| Treatment | Delivered vector |
|---|---|
| Target | $m_i$ from the ordinary graph. Reuse the original fit. |
| Kind | Mean of the vectors for all nodes of that kind within the domain of this player view |
| Domain | Mean over all nodes in that domain of this player view |

For cross-domain blocks use the receiving domain. Every node keeps its
own state in the residual connection. Compute means over the recipient
population, including nodes with no incoming edges. Preserve the
ordinary readout, optimizer, differentiation, sampling keys and likelihood
calculation. The change smooths the degree signal as well as message
content. Later attention weights, gradients and sampled actions can all
change as a result.
Repeat the two interventions on frozen target weights when scoring
the original proposals. This isolates immediate reliance on each
delivery path from the ability to relearn without it.

This intervention leaves learned global summaries, residual identity,
endpoint-dependent attention and relation attributes available. Kind
and domain treatments remain graph models. Comparing them with the
ordinary graph controls structural input, weight shapes, initial values
and message budget. It tests the benefit of precise delivery. It
cannot establish that a flat MLP intrinsically lacks a necessary input.

## Capacity controls for the flat MLP

Run two additional flat models with the same data and available
public scalars as the existing flat model. Match first the trainable
count on the path from public observations to action logits, then
the number of remaining weights. Use the graph and combined counts
as the two targets. Set a common integer hidden width for the flat
state and candidate MLPs nearest the count of each actor path, then
set the hidden width of its plan encoder nearest the remaining target.
Compute these widths from tensor dimensions alone. Use a positive
width. Report target and actual counts. These are nominal counts.
One-step semantic encoders apply the GRU with an all-zero prior state.
Its 12,288 hidden-to-hidden weights have zero effect on that pass.
The comparisons do not equalize effective capacity or operation counts
or preserve information that has already been lost in flattening.

## Measures

1. Score the exploratory programs and the [four-draw catalogs](THREE_GRAPH_SAMPLING.md)
   with the ordinary and dedicated heads. Retain all simple controls.
   Compare regret in first food, first population, subsequent population,
   non-slaughter production, deliveries, innovation and projects.
   Check sensitivity to the source of the alternatives and to the map.
2. At each of the same 384 openings submit one new direct draw per fit
   and initialization with the original shared key. Compare with
   earlier pooled direct policies, all simple policies and native.
   Check actual population, coverage of need, production labor, technology,
   trade, changed employment and movement. This part observes the
   result of changing the representation during training and use.
3. Report gains, ties and losses including the spread across starts.
   An inferred dependence on message destinations requires a comparison
   within a single backbone. A difference in parameter count or a
   different projection of public information remains a confound in
   comparisons across backbones. The study is a local stability test
   on known worlds. No arm selection or readiness claim.

## Results

The graph actor did use recipient-specific messages. Averaging them
during fitting and deployment lowered first population in all four
graph comparisons and all four combined comparisons, counting both
initializations. Yet the ability to rank **existing** options depended
on which actor had proposed them. This is evidence for preserving
precise destinations in the comparison. It leaves open whether a
graph is the best way to make those decisions.

### One sampled action

The first two columns follow each opening resident to the first
resolution. All rows share the same 384 openings and the two action
draw keys. The remaining columns average both starts. The measures
are those of the [pooled curriculum](THREE_GRAPH_UNION.md).

| Representation | First at 73 | First at 79 | Later people | Shortfall | Non-slaughter | Trades | Site work |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph, target | 1.0172 | 1.0231 | 1.159 | .150 | 1.070 | .096 | .0029 |
| Graph, kind | 1.0055 | 1.0079 | 1.151 | .161 | .994 | .129 | .0026 |
| Graph, domain | 1.0088 | 1.0013 | 1.150 | .160 | 1.019 | .113 | .0025 |
| Combined, target | 1.0155 | 1.0208 | 1.162 | .157 | 1.033 | .112 | .0030 |
| Combined, kind | 1.0085 | 1.0191 | 1.154 | .159 | 1.004 | .117 | .0026 |
| Combined, domain | 1.0091 | 1.0130 | 1.157 | .161 | 1.003 | .118 | .0027 |
| Flat | 1.0196 | 1.0184 | 1.166 | .158 | 1.018 | .105 | .0027 |
| Flat, graph count | 1.0149 | 1.0186 | 1.162 | .160 | 1.009 | .116 | .0028 |
| Flat, combined count | 1.0082 | 1.0096 | 1.152 | .168 | .987 | .116 | .0034 |
| Trees | 1.0347 | 1.0390 | 1.184 | .147 | 1.043 | .168 | .0036 |
| Native | 1.0925 | 1.0925 | 1.208 | .120 | 1.103 | .070 | .0065 |

Against the original graph, kind averaging gained people on 27 and
29 decisions, lost on 67 and 57, and tied on 290 and 298. Domain
averaging gained on 31 and 26 and lost on 58 and 57. Combined kind
gained on 41 and 24 and lost on 35 and 28. Its lower average in
both starts includes a start with more gains than losses.
Both graph changes increased the number of trades. The original
graph issued a movement order in .525 on the recorded movement
measure vs .482 and .480 for the two grouped fits. The full set
of physical and behavior fields is retained in the results.

This first-population effect is concentrated on generated maps.
Graph kind minus target there was −1.86 and −2.43 percentage points.
Graph domain gave −1.33 and −3.50. The combined changes were
−1.12 / −.26 for kind and −1.02 / −1.23 for domain. Every town
change was within .015 percentage points. Collapsing messages within
each kind also removes variability. These comparisons cannot separate
the role of degree, recipient identity and message variation.

### Selection from the same alternatives

Numbers are first population missed, multiplied by 1,000. Rows
marked frozen change message delivery only at inference. Other
changes refit the actor and its forecasts. Profiles are the twelve
exploratory programs, giving ten to twelve distinct submissions per
opening. The next two columns split those same programs.
Diverse draws one from each of the three original neural actors and
one from trees. Rotate covers all four disjoint key assignments.
Graph draws four times from the original graph actor.

| Opportunity head | Profiles | Maps | Towns | Diverse | Rotate | Graph |
|---|---:|---:|---:|---:|---:|---:|
| Graph, target | 39.13 | 61.9 | 1.2 | 17.85 | 25.2 | 20.39 |
| Graph, kind | 34.85 | 55.1 | 1.2 | 23.21 | 29.4 | 26.69 |
| Graph, domain | 35.93 | 56.7 | 1.2 | 21.70 | 25.6 | 22.37 |
| Graph, kind frozen | 42.26 | — | — | 20.32 | — | 26.78 |
| Graph, domain frozen | 44.52 | — | — | 22.63 | — | 27.30 |
| Combined, target | 34.32 | 54.2 | 1.1 | 14.87 | 20.3 | 19.74 |
| Combined, kind | 30.39 | 48.0 | 1.1 | 16.66 | 20.7 | 21.32 |
| Combined, domain | 35.56 | 56.2 | 1.1 | 14.77 | 21.5 | 21.06 |
| Combined, kind frozen | 34.51 | — | — | 17.13 | — | 21.18 |
| Combined, domain frozen | 35.12 | — | — | 15.92 | — | 20.77 |
| Flat | 31.93 | 50.4 | 1.1 | 15.65 | 21.7 | 23.96 |
| Flat, graph count | 30.22 | 47.7 | 1.0 | 14.51 | 21.7 | 22.15 |
| Flat, combined count | 32.53 | 51.4 | 1.1 | 15.36 | 21.3 | 22.30 |
| Trees | 32.24 | 51.0 | .9 | 16.78 | 21.1 | 19.16 |

On the common-key diverse menu the graph's kind and domain loss
both rose for both starts. The original was 19.79 / 15.91, kind
26.01 / 20.41 and domain 25.70 / 17.70. With domain grouping
and frozen weights it was 26.92 / 18.34. The kind intervention
on the original combined weights changed first-population regret
on only two and ten of 384 exploratory menus. Attention to a specific
recipient sometimes mattered on unfamiliar alternatives even when
a retrained, grouped model could rank exploratory profiles just as well.

### What the size check controls

* The graph actor has 270,075 weights vs 269,961 for the widened
  flat control. Its other heads have 168,356 vs 168,390.
* Combined has 427,144 actor weights vs 427,340 for its flat control,
  and 124,644 vs 124,500 weights in the other heads.
* Each graph path includes 12,288 hidden-to-hidden weights multiplying
  an all-zero prior here. The original flat actor has 81,293 weights
  plus 112,180 elsewhere. The two wider flat controls use widths
  532 / 274 and 869 / 160 for their state and plan projections.

This matches total parameter counts closely while leaving different
effective parameter counts, operation costs and state inputs. Neither
larger flat actor consistently improved first population. In particular,
the flat model near the graph's parameter count improved profile
ranking on average while dropping from 1.0190 to 1.0167 on its own
sample. A gain in ranking cannot justify a change to the deployed actor.

### Reproduction

After the [sampling test](THREE_GRAPH_SAMPLING.md), use a fresh
`scope` folder alongside `redraw` and `common`. Frozen variants reuse
the earlier pooled graph and combined weights and never see a label.

```bash
m=anthropocene_rl.three_graph
p=artifacts/three_graph/opportunity
mkdir -p "$p/scope"
for s in 73 79; do
    python -m "$m.message_scope" "$p/scope" fit --seed "$s"
done
python -m "$m.message_scope" "$p/scope" draft
python -m "$m.union_collect" "$p/scope" --probe "$PROBE" --seeds 83 \
    --direct --town-source "$p/common" --shapes Towns Continents Pangaea Archipelagos
python -m "$m.message_scope_report" "$p/scope"
python -m pytest -q tests/test_message_scope.py tests/test_redraw.py
```

Replay [the tables](../evidence/three-graph-elder/opportunity/scope.json)
from [the new draws and forecasts](../evidence/three-graph-elder/opportunity/scope.npz),
[pooled programs](../evidence/three-graph-elder/opportunity/union.npz)
and [redraws](../evidence/three-graph-elder/opportunity/redraw.npz)
with `message_scope_report.report`.
