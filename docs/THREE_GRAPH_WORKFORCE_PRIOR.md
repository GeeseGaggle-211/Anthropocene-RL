# A direct order relative to the existing workforce

## Design before collecting the new proposals

The [first direct decoder](THREE_GRAPH_PROPOSALS.md) trained on
twelve exploratory profiles and a two-turn food teacher. The
[service study](THREE_GRAPH_SERVICES.md) found large losses when
even small changes to institutional staffing disrupted coverage.
There may be a gap between learning the economic opportunity and
expressing the right workforce with a fresh draw. Test it while
retaining the complete direct decoder.

For settlement population $N$, take the last visible counts $q_r$ and
assign residual people to gathering, as in the decoder's existing
hold action. Define an optional starting location for the logistic
normal draw of role $r$ relative to gatherers $g$,

$$\ell_r=\log(q_r+1/2)-\log(q_g+1/2).$$

The network supplies an unrestricted additive correction to the
location. The ordinary draw, variance, full support, exact latent
likelihood, explicit hold choice, assignment apportionment and native
validation stay in place. A previously empty trade or profession is
still possible. The state is fixed before sampling. No labor changes
after seeing what the model requested. Also test setting every
$\ell_r$ to zero with all other settings unchanged.

1. Use the same four procedural fit worlds. Generate a new set of
   twelve exploration profiles through the same decoder. Shift roles
   from the above location toward the named activity, use remaining
   residents as before and vary all price, movement, cultural,
   production and livestock choices. Center the work proposal on
   public past output corrected for duration, giving intermediate
   goods and existing maintenance commitments priority. No calls to
   the native planner or the outlook for any proposal. Keep every
   loss. Deduplicate only for native resolution.
2. Optimize no scalar reward. Fit the exact active draw likelihood
   of the proposal with most linked residents at the first settlement.
   Break ties on first food, then by a fixed keyed order independent
   of category. Also predict 26 outcomes and their within-menu
   differences. The two training streams and initialization seeds
   are 73 and 79. Keep the original eight passes, batching, model
   size and optimizer. Test graph, flat MLP and combined with the
   anchored and neutral workforce locations. At the anchored location
   repeat with contrast gradients detached from the common encoder.
   This isolates a change in the gradient path. Compare with the
   two fixed priors and five simpler classifiers of the winning
   proposal family on exactly the same training data.
3. Generate one fresh order per method and initialization at each of
   the same 240 inspection decisions. Use shared latent random keys.
   Grade the realized result and measure how often workers move or
   a price is posted. Report equal-opening and equal-initial-person
   results side by side, including the held map. Compare with the
   original orders, native automation and the public continuity
   script. Score the inspection menu with the frozen joint readouts
   and simple regressors separately. An attainable ceiling over the
   menu is a multi-order comparator.
4. Apply the same frozen policies to the same [WEGO starts](THREE_GRAPH_WEGO.md)
   to test compounding changes. No retraining on inspection
   trajectories, threshold search or new rollout reward. Repeated
   worlds and ages are dependent. Changes from the original food
   decoder bundle different teachers, exploration and work priors.
   The internal comparison of workforce starting locations keeps
   those factors fixed. No result selects a production policy.

## What the direct actors actually requested

Starting near the existing workforce made a large difference for an
untrained sampler. For the learned actors the effect was much smaller.
**Many learned orders moved or dispatched people instead of naming a
workforce.** At the anchored location, the mean shares of opening
population covered by a jointly trained actor's submitted economic
plans were .109, .101 and .075 for graph, flat and combined. Their
average number of settlement Move plus Dispatch requests per decision
was .773, .725 and .788 respectively. An absent plan carries no
assignment observation. It cannot be interpreted as choosing to keep
the workforce unchanged.

The exploratory fit had 3,817 distinct proposals on 320 openings.
Of the winning profiles, 49 were called Move and 40 Dispatch. A
profile affects a distribution. It does not guarantee the corresponding
act. At inspection the 240 decisions represented 224,797 opening
inhabitants counted across repeated histories. Resolve 2,867 distinct
exploratory programs and separately 4,546 distinct fresh orders.
Each direct row below gets one draw per decision and start. Count an
employment change when a managed plan transfers at least one worker
relative to the visible starting allocation. There are 480 chances
per paired policy. Price terms count submitted curves per decision.

| Direct method | First people | First people weighted by size | First food weighted by size | Second people weighted by size | Changes | Price terms |
|---|---:|---:|---:|---:|---:|---:|
| Native | 1.141 | 1.013 | 1.085 | 1.061 | — | — |
| Public continuity | 1.086 | .972 | 1.091 | 1.003 | — | — |
| Training mean | 1.014 | .791 | .968 | .945 | 314 | 5.72 |
| Nearest | 1.025 | .808 | .943 | .967 | 180 | 3.91 |
| Ridge | 1.021 | .819 | .947 | .966 | 178 | 3.93 |
| Interaction | 1.012 | .784 | .896 | .931 | 188 | 4.12 |
| Trees | 1.050 | .839 | .988 | .988 | 81 | 2.68 |
| Equal location | .886 | .652 | .312 | .852 | 326 | 5.56 |
| Previous location | .987 | .785 | .928 | .947 | 318 | 5.56 |
| Graph neutral | 1.021 | .814 | .932 | .957 | 41 | .84 |
| Graph detached | 1.031 | .838 | .994 | .978 | 24 | .53 |
| Graph joint | 1.031 | .835 | 1.016 | .978 | 45 | .97 |
| Flat neutral | 1.030 | .831 | .968 | .981 | 59 | 1.09 |
| Flat detached | 1.039 | .842 | 1.002 | .990 | 52 | .99 |
| Flat joint | 1.032 | .838 | .996 | .986 | 46 | .93 |
| Combined neutral | 1.025 | .834 | .969 | .979 | 36 | .80 |
| Combined detached | 1.034 | .836 | 1.007 | .977 | 32 | .67 |
| Combined joint | 1.029 | .828 | .994 | .970 | 35 | .68 |

Population is relative to opening linked residents. Food is relative
to first demand at the opening population. The first numeric column
gives each decision an equal vote. Weighted columns use the opening
population. First and second population measure stocks at those two
dates. The public script keeps staff and requests recent output with
both upkeep programs. Neutral includes the contrast gradient. Detached
and joint both start from visible employment.

Under equal decision weighting, the three original food-trained joint
actors reached 1.037, 1.035 and 1.037 on first population. On the new
joint fits, the corresponding ratios on Archipelagos alone were
1.007, 1.013 and 1.001 against native 1.126. On the last two dates
across all maps the same three reached .855, .837 and .857 against
native .996 and continuity .990. These large late villages account
for a greater share of the size-weighted loss.

### Distinguish proposal generation and scoring

First maximize predicted first population, break ties by predicted
first food, then split any remaining ties. The joint model's ordinary
and dedicated forecasts reached 1.063 / 1.061 for graph, 1.065 / 1.070
for flat and 1.067 / 1.076 for combined on realized first population
in the exploratory menu. Mean, nearest, ridge, interaction and trees
reached 1.024, 1.061, 1.057, 1.058 and 1.071 respectively. The menu's
best possible selection reached 1.119. Native exceeded its best first
population on 91 of 240 openings. Combining all 32 fresh methods and
starts as an additional **separate** menu would give a ceiling of
1.123 or .924 weighted by size. These are retrospective ceilings,
unavailable to any one actor. Giving a learner a better estimate of
labor costs alone cannot create an absent action.

See the [decision tables](../evidence/three-graph-elder/opportunity/anchored.json)
and [paired outcomes](../evidence/three-graph-elder/opportunity/anchored.npz).
The [mixed study](THREE_GRAPH_UNION.md) adds controlled trade and
technology combinations. The [crew study](THREE_GRAPH_CREW.md) tests
a way to give the actor supervision on the value of an occupation
while holding its other choices fixed.

## Six simultaneous decisions

The [joint deployment table](../evidence/three-graph-elder/opportunity/anchor-play.json)
combines the [new traces](../evidence/three-graph-elder/opportunity/anchor-play.json.gz)
with the original direct and native [WEGO traces](THREE_GRAPH_WEGO.md).
All 513 deployments completed, including 80,028 decisions by active
owners, 78,836 under direct control. The horizon averages about 101
simulated years and differs slightly with play. Compute final people
relative to unrestricted native in each of nine shared starts, then
average starts and initializations. Coverage is the fraction of food
demand served across the trajectory.
The capital column counts positive infrastructure production rows,
including maintenance and excluding housing, as defined by
[the native recorder](../tools/CapitalProbe/WegoCases.cs#L69-L71).
An event need not complete a project.

| Frozen actor | Ending people / native | Coverage | Mean trades | Mean capital events |
|---|---:|---:|---:|---:|
| Native | 100% | 82.32% | 2.1 | 179.6 |
| Original graph, joint | 40.30% | 67.42% | 22.6 | 0.1 |
| Original flat, joint | 42.86% | 67.30% | 22.2 | 0.3 |
| Original combined, joint | 41.31% | 66.92% | 18.8 | 0.0 |
| Direct graph, joint | 39.76% | 67.81% | 22.8 | 1.7 |
| Direct flat, joint | 41.25% | 68.22% | 23.9 | 4.2 |
| Direct combined, joint | 35.58% | 67.23% | 22.7 | 2.1 |
| Direct mean | 40.79% | 69.15% | 34.9 | 23.0 |
| Direct nearest | 45.71% | 69.93% | 44.8 | 19.3 |
| Direct ridge | 36.74% | 67.43% | 57.2 | 11.8 |
| Direct interaction | 40.67% | 69.43% | 45.7 | 18.9 |
| Direct trees | 48.81% | 70.27% | 26.4 | 11.3 |
| Prior centered on previous counts | 41.36% | 69.92% | 49.6 | 27.3 |
| Prior centered on equal shares | 12.30% | 54.00% | 76.3 | 34.6 |

The matched starting-location ablation changes relative population by
+2.71, +3.15 and +0.17 percentage points for graph, flat and combined.
The graph changed by −0.73 points in one initialization and +6.15 in
the other. Even when it helped, preserving work continuity alone
left a large gap. All three joint variants trailed the earlier joint
actors in aggregate. The comparison with the earlier actors changes
the supervision and exploration as well as the starting location.

The number of trades is especially misleading here. Equal shares had
the most transactions and the lowest coverage. The low volume of
capital work and unmet food support testing changes to **what is
proposed** under the continuing [deployment protocol](THREE_GRAPH_DEPLOYMENT.md).
Causality requires isolating each head with matched alternatives.
Recompute the report with
`python -m anthropocene_rl.three_graph.anchored_wego "$lab/wego" --out "$out"`
after obtaining the original and new trajectories.
