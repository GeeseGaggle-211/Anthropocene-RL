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
