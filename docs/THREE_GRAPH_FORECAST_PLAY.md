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
