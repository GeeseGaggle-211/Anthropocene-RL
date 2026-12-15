# Can a learned value for a job guide the workforce decoder?

## Plan before collecting matched transfers

The [loss comparison](THREE_GRAPH_ACTOR_LOSSES.md) measures the result
of fitting complete winning programs. A forecaster could separate two
different outcomes without identifying which part of a long order mattered.
In contrast, a controlled transfer can change exactly one choice of
occupation. This test keeps the entire action grammar. It is an
experiment in supervision and representation. All ordinary policy
decisions still belong to the Elder.

Use all 640 fitting states and 384 inspection states in the
[union study](THREE_GRAPH_UNION.md), including procedural maps, all
six domestic species and two mixtures, and the combined fishing,
husbandry and agriculture panels. Keep the same three model families,
two starts, frozen train vocabulary, shared action decoder, actor
teacher, optimizer settings, eight passes and proposal budgets.
The held worlds have been inspected before. The separate coastal
engine does not implement this direct order schema.

### Native variation

1. From the exact twelve exploratory draws, before reading any outcomes,
   choose a submitted settlement plan with multiple possible professions
   and some transferable residents. Prefer the longest public list of
   requested work, then the largest unreserved crew. This deliberately
   samples moments when the opportunity cost of work could matter.
   Retain all the existing instructions for other camps and parties.
   Count every opening which has no such plan. In particular a mobile
   group without a village cannot make this intervention.
2. Select the occupation with the most transferable workers. Protect
   idle residents, material gatherers, expansion farmers, a fisher
   for an explicit fishing ground and the extraction commitments
   actually named in the order. The [fishing order validation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderForaging.cs#L108-L116)
   requires this fisher. Keep extraction
   specialists with outstanding instructions in place as a conservative
   experimental control. This restriction applies only to the donor
   in this test. Any profession offered by the actor interface remains
   eligible as a destination. Move a tenth of residents during fitting
   and a twentieth or a fifth at inspection, bounded by the available
   donor crew and rounded to at least one worker. Keep the same crew
   size across alternatives in a decision.
3. Try each legal job, including leaving them in place. Hold the
   remaining program fixed, including all prices, projects, extraction,
   civic choices, migration, livestock, grazing, fishing and expedition
   settings. Repeat each order with the focal work list emptied.
   Keep assignment instructions, reserves, claims and other settlements
   fixed. Canceling work does not cancel general subsistence activities.
   Resolve literal duplicates just once. Check the no-transfer replay,
   the exact submitted assignments and all public bindings. No native
   staffing repair or heuristic fallback. Follow the opening order
   with the original common native continuation.
4. For the work condition and its cancellation, measure the consequences
   of the transfer in all 26 original physical outcomes. Include food
   and people at each horizon, production and infrastructure labor, trade,
   discovery and services where available. Keep public observations and
   opening labels separate. No physical effect is imputed from the name
   of the job. Report how often the better assignment changes when
   the work changes and whether the change is worth much.

### Attribution and control

Let $s$ be the public state, $k$ an eligible role at the chosen
settlement, $p$ a work condition and $y_{pk}$ the vector of physical
outcomes. Compare the centered effects within this small menu,

$$
d_{pk} = y_{pk} - |K|^{-1}\sum_{j\in K} y_{pj}.
$$

The information available before publishing the complete program differs
from what is available to a scorer given that program. Learn a public
readout $z_k(s)$ of the average of these effects under the two work
conditions. Its units are the standard deviations of centered outcomes
on fitting cases. Do not feed the donor, size of the proposed transfer,
chosen work list or any alternative outcomes into the opening readout.
A model can only estimate a typical effect from visible facts.
This is a prediction of a finite transfer in this curriculum, not a
physical derivative. The actual displacement experiment is scored
separately by predictors which can see the full submitted program.

Use the shared state and candidate identity. Add role-specific public
measurements from input nodes in the graph, numerical summaries in the
flat model and both in the combined model. Include relevant natural
resources, equipment, skills and the public links from eligible roles
to activities and their inputs and products. Keep all learned weights
shared across the eligible jobs. Compare distinct local measurements
with the same path receiving averages over the settlement's occupations.
Retain the normal encoder inputs everywhere.

The additional loss compares the centered readout to the centered
effects. Give each eligible opening equal weight and each offered
occupation an equal vote within that opening. Use only fit data for the
normalization. All fits retain the original 26 forecasts, the dedicated
full-program contrast heads, and conditional imitation likelihood.
Compare the following.

| Version | Additional transfer supervision | Signal to staffing |
|---|---|---|
| Original joint | None, reuse the pooled curriculum | Existing shared features |
| Separate | Job-specific readout | Existing shared features |
| Linked | Same readout | Also read predicted physical contrasts |
| Averaged | Average the extra local inputs across jobs before reading them | Same link |

In the linked cases add a learned linear function of
$z_k(s)-z_{\rm gather}(s)$ to the corresponding Gaussian location of a
fresh staffing draw. Start this projection at zero. Stop the imitation
gradient at the physical predictions on this link. The projection can
learn from the same likelihood and the readout can learn from the
physical labels. The original shared representation continues to
receive both gradients. Preserve the existing hold gate, log scales,
support, conditional sampling, apportionment and replay. A job value
does not command any workers. Also sample the linked fit with its
projection zeroed at inspection, without updating the weights.
The projection shares the gradient clipping budget with the core
network. Its presence during fitting can change how far the other
weights move. Muting it in the same frozen fit gives the cleanest
estimate of how much the decoder uses this link immediately.

### Controls and measurements

Use the original full-program regressions, trees, and encoders to score
the controlled offers without additional training. For the public
transfer predictions include no change, role means, regularized
regression and trees with the same state and available roles. Evaluate
individual jobs, all offered jobs together, short-term and subsequent
outcomes, with and without work. For each quantity report the minimum
loss incurred by making one choice for both work conditions,

$$
\tfrac12 \sum_p \max_k y_{pk} - \max_k \tfrac12 \sum_p y_{pk}.
$$

This is an empirical limit for the equal mixture of these two fixed
work conditions, conditional on that opening and crew. An actor choosing
its own joint plan need not face this mixture. Do not subtract this
quantity from a score which was allowed to see the work list.

Evaluate a fresh direct order from every intervention fit with the
same keyed draws as the [union study](THREE_GRAPH_UNION.md).
Compare to each other, native, all three original pooled actors and
their simpler controls at identical openings, with and without a
matched transfer. Report first people and food per opening need,
staffing changes, deliveries, work and closing population. Inspect
performance on each map and on unfamiliar high-skill and scarce
conditions. Distinguish a learned marginal ranking from whether
conditioning the action on it changes allocation or realized welfare.
No posttraining, reward fitting or choice of production architecture.
