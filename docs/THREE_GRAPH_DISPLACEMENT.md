# When the displaced project matters

## Plan before comparing joint valuations

In the [production order study](THREE_GRAPH_DEPENDENCIES.md), putting
the requested project after its inputs but before competitors loses
only one percentage point of target completion. It also displaces over
14 points of competing production. A forecaster that learns this
ordering convention can look impressive while having no idea which
alternative it sacrifices. Test the **price of displacement** on the
same recorded decisions. This is a follow-up on inspected examples.

For work program $i$ let $f_i$ be the fraction of the focal order
filled locally and $r_i$ the unweighted mean completion fraction of
the one or two other projects, excluding upstream supplies. Use the
same net-of-export measures as the earlier study. Consider the family

$$u_i(w) = (1-w)f_i + w r_i,\qquad
w\in\{0,1/5,1/3,1/2,2/3,4/5,1\}.$$

The two outputs are dimensionless. The weight represents an explicit
hypothetical preference, with the same total weight on rival work
whether it comprises one order or two. A decision with equal value
per order is a separate diagnostic when there are two competitors.
Do not combine food, living conditions or future resources into this
score. The calculation leaves the native objective and prices alone.

1. Use the earlier frozen absolute and dedicated forecasts and the same
   simple baselines. Compute both deliveries for each priority and apply
   the weight only when selecting a program. Include the three constant
   placements, uniform selection and the best **single** fixed ordering
   in hindsight for context. A tie in predicted scores mixes the tied
   programs uniformly. Keep held pairs equally weighted within each
   analysis. Report mean loss to the native menu maximum, both realized
   fills, active conflicts and decisions that actually require different
   placements at the two opposing interior weights. Include the effect
   of the same priority shift on both the goal and the rival.
2. Test a more direct representation. Apply the same ordered public
   input encoder once for each requested end product. For each job sum
   messages across its own input edges with square-root degree scaling,
   as in the first study. Maintain the original representation of the
   target and supply the shared result for each rival to its own
   forecast, then pool the *predicted* fractions. This has to transfer
   from exactly one competitor at fit to two at inspection. Use all
   three architectures with identical seeds, optimizer and budget.
   Keep the same shared policy path, the original absolute and relative
   losses for the target and the other outcomes, and the same two
   losses on the average displaced fraction. Do not supervise the
   identity of a winner.
3. Hold parameter count and initialization fixed while replacing the
   competitors' numerical input rows with those of the focal project.
   The rest of the input keeps all requested work and ranks. Also
   repeat at inference only. Include a simple control that aggregates
   the same rival features for the flat regressors and trees. Never use
   a realized receipt to identify a competitor or its needs.
4. Report held geography, capital, husbandry and fishing subsets, the
   two-competitor shift and uncertainty across the two fits. Inspect
   realized consumption versus promised upstream output in examples
   of costly errors. If most choices are solved by a fixed priority
   or completions are always aligned, report that limitation. No
   posttraining or model selection follows from this diagnostic.
