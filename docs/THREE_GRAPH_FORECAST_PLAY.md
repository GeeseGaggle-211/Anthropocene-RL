# Can an Elder use a public forecast over repeated decisions?

## Protocol before deploying the fitted policies

The [single decision study](THREE_GRAPH_PREVIEW.md#results) showed
that removing a connection to predicted returns hurt the policy.
The gain over a separately trained policy was smaller. Its
competitors and continuation were fixed by the experiment. Here
every player uses the same policy and owns the consequences of
its choices. A forecast cannot decide who accepts a trade.

Reuse all nine [simultaneous starts](THREE_GRAPH_WEGO.md). They
share one inspection seed, three map shapes and three dates on
each historical path. Run six new joint decisions per start,
including every active owner and successor. Keep the same opening
saves, simulator build, native comparison and terminal accounting.
Compare population relative to native **within the same start**,
then average the nine ratios. Also measure first population,
person-time, food coverage, quality of life, births and deaths,
construction, trade, livestock, fishing, moves, away population,
survival and actual elapsed time. Record failures and exclude an
incomplete start for all policies when making matched comparisons.

### What can an Elder know?

* At each decision, regenerate the original twelve exploration
  proposals and the complete [set of edits](THREE_GRAPH_PREVIEW.md#the-decision)
  from each owner's public information. Retain economic management,
  movement, parties, prices, ongoing commitments and work. Use the
  held crew transfer sizes. Deduplicate whole orders. All variants
  see the same menu for an identical decision state. No native
  answer is inserted. A menu can still miss the best economic move.
* Use the frozen pooled actor encoders, the frozen forecast layers,
  original feature scales and original action representation.
  Request a public projection from DecisionHost per distinct plan,
  scoped to the same frame and owner. Supply only the produced,
  demand, shortfall and closing bands used in training. Keep the
  receipt channel closed until the complete joint order has been
  submitted. The forecast neither reserves materials nor changes
  work. Verify every accepted workforce, required order, calendar
  interval, population balance and next decision roster.
* Repeat the first population question. Keep all 43 supervised
  outcomes available to the learned connection. No online updates,
  policy gradients, edits to gameplay, masking of weak actions or
  new recurrent carry. A first population forecast is a diagnostic
  objective. A single social reward is still an open decision.

### Matched comparisons

For graph, flat and combined with both original initializations,
cross the following six treatments with two ways of choosing.

| Treatment | Detailed public state | Coarse forecast | Predicted returns enter the logits |
|---|---|---|---|
| Plain | No | No | No |
| Ledger | Yes | No | No |
| Outlook | No | Yes | No |
| Preview | Yes | Yes | No |
| Linked | Yes | Yes | Yes |
| Muted | Yes | Yes | Silenced at inference on the same linked weights |

The primary decision samples from the policy's categorical
distribution. Also choose its maximum logit, to distinguish ranking
from allocation of probability. Use a keyed Gumbel draw per unique
program shared across policies, optimizer initializations and
treatments, with the shape, date, owner and public request hash as
coordinates. For a maximum use the draw only to break exact ties.
The draw never goes into a prediction. Do not claim independent
environment samples from two optimizer starts.

Also choose the highest dedicated within-opening population
advantage from each linked model. Include uniform sampling and
the five simple controls from the original preview comparison.
Recreate the fixed regressors from their original fitting streams
only. Give each the detailed public input and forecasts, apply the
same tie rule and choose the highest predicted population. This
gives 84 manual controllers per opening. Compare the earlier
[service menus](THREE_GRAPH_CONTINUITY.md) descriptively. Their
programs, tie behavior and predictive training differ.

Compare linked against muted, preview and plain separately.
Compare preview against ledger and outlook. Report changes by
initialization, date and geography, including disagreements between
the sampling and maximum rules. Inspect whether the first choice
changed on the same opening before explaining the trajectory.
After a different order the same player can see a different
economy. A difference in total population is a joint effect of all
players over time. No intervention here selects a model, establishes
readiness or resolves long-run social preferences.

### A difference between training and repeated proposals

While checking the collectors, we found two proposal generators
with the same twelve names. The [earlier deployment](THREE_GRAPH_CONTINUITY.md)
uses the original [exploration profiles](../src/anthropocene_rl/three_graph/landscape_collect.py).
The [pretraining collector](../src/anthropocene_rl/three_graph/anchored_collect.py)
instead centers staffing draws on public counts, narrows their
spread and shifts work requests toward recent production and
upkeep. Both can still propose new activities. The first rollout
above uses the original deployment profiles, so it also tests
transfer to a different set of proposals.

Before running the second generator, specify a matched repeat
for **all 84 controllers**, without additional fits or model
selection. Keep the original deployment random keys for the
twelve draws. Apply the [pretraining proposal parameters](THREE_GRAPH_WORKFORCE_PRIOR.md),
including work and staffing together. Keep every additional edit
and all forecast weights unchanged. This tests the combined change
in how alternatives are generated. It does not isolate one
profession, the value of an observed count or a learned memory.
Verify that both generators use the same public continuation,
horizon and native opening. A changed program can have a different
categorical draw because the random key includes the public program.
Separate maximum and sampled choices for this reason as well.

## What can change at the first decision?

All policies face one of two fixed sets of alternatives per owner
before their first submission. The [archive of 8,994 proposals and
projections](../evidence/three-graph-elder/opportunity/forecast-openings.json.gz)
is paired with the [84 scores per proposal](../evidence/three-graph-elder/opportunity/forecast-openings.npz).
Replaying the original draw uses the complete program as the key.
Equal row numbers on different menus need not denote the same
action.

### Who can ask for a workforce forecast?

| Prior decisions | Owners | With an economy option | Linked people | People under owners without this option |
|---|---:|---:|---:|---:|
| 6 | 48 | 15 | 3,919 | 2,664 |
| 21 | 70 | 70 | 65,010 | 0 |
| 51 | 75 | 75 | 162,839 | 0 |

The [public access audit](../evidence/three-graph-elder/opportunity/forecast-access.json)
checks every owned settlement against the [native condition](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L362-L368).
All 33 owners lacking an option had both residents and parties.
Their camps lacked access to agriculture, husbandry or fishing.
A missing plan never suffices to infer the absence of residents.
Roughly 68% of the people at the earliest starts belonged to these
owners. The [test of destinations and parties](THREE_GRAPH_MOVEMENT_RETURNS.md)
addresses this coverage gap. An owner with a plan at one camp can
still have others outside its scope.

### The same proposal names cover very different labor changes

Both sources offered 4,497 distinct submissions across openings,
of which 2,937 were common to both. All 33 unserved owners had
identical menus, and every other owner saw at least one change.
For one actual economic plan, let $b_r$ be the public opening
count for occupation $r$ with the residual assigned to gathering.
Let $a_r$ be the submitted count. We check $\sum_r a_r=\sum_r b_r$
per camp. The share below is the minimum fraction of assignments
that must change, $\sum_{c,r}\max(a_{cr}-b_{cr},0)/\sum_{c,r}a_{cr}$,
pooled across plans. Large populations have more weight. Absence
of a plan adds neither people nor zeros. The first row counts the
deduplicated initial templates once, before the extra edits.
All other rows use the first selected program at each opening.

| Requests | Original profiles | Pretraining profiles |
|---|---:|---:|
| Templates offered | 67.97% | 13.92% |
| Uniform from the whole menu | 31.87% | 8.54% |
| Mean | 16.82% | 13.34% |
| Nearest | 9.98% | 7.96% |
| Ridge | 49.90% | 10.49% |
| Interaction ridge | 69.84% | 10.79% |
| Trees | 7.43% | 7.02% |
| Graph, linked sample | 17.83% | 9.12% |
| Flat, linked sample | 12.77% | 9.36% |
| Combined, linked sample | 14.77% | 9.05% |
| All six linked fits sampled | 15.12% | 9.18% |
| Same six sampled with connection muted | 27.17% | 10.25% |
| Independent preview fits sampled | 16.45% | 9.20% |
| Linked maximum | 16.77% | 9.85% |
| Linked advantage maximum | 14.62% | 9.37% |

The public proposals explain much of the difference between
staffing patterns. On the original proposals a sampled linked
controller made 203,077 net role changes across 1,342,906 planned
assignments. The same controllers under the pretraining generator
made 123,462 across 1,345,539. A low value alone does not establish
that the village needed to preserve its workforce.

### Did the estimate reach the action?

The [choice comparisons](../evidence/three-graph-elder/opportunity/forecast-switches.json)
give counts across all 193 owners times six fits. The denominator
is 1,158 paired choices per row. Each cell counts **different full
programs / different staffing requests**. A staffing change includes
the addition or removal of a plan. A change in prices or party
instructions alone leaves this count unchanged.

| Linked compared with | Original samples | Pretraining samples | Original maxima | Pretraining maxima |
|---|---:|---:|---:|---:|
| Same weights, muted | 278 / 221 | 249 / 193 | 350 / 237 | 314 / 208 |
| Separately fitted preview | 236 / 191 | 221 / 177 | 290 / 211 | 288 / 209 |
| Plain | 583 / 520 | 591 / 535 | 800 / 631 | 831 / 660 |

Changing only the generator changed 319 of the linked samples
and 329 of the maxima. Of those, 317 and 316 changed requested
staffing. Conversely, among the 198 paired choices without plan
access, muting the connection changed 45 samples and 89 maxima.
All these changes involved ordinary orders or hunting directives.
The model still predicts outcomes from its other public inputs
when no economic projection is present. Changes in these choices
cannot be credited to information in a settlement projection.
