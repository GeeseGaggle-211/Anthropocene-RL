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
relation records, attention weights, number of incoming messages and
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
ordinary readout, optimizer, gradients, latent draws and likelihoods.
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
