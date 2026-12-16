# Can an Elder use a public forecast over repeated decisions?

In [six simultaneous decisions](#six-decisions-in-the-same-world),
the direct prediction connection helped all three encoders on
average when sampling. Switching the proposal generator had a
larger average effect than adding that connection to a policy
trained with the same inputs.
[Checking the work receipts](#opening-estimates-and-actual-production)
also found real production where the public forecast was zero.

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

The [saved starts](../tools/CapitalProbe/WegoCases.cs#L103-L121)
keep the reserved player slot. The access records show that
player zero has no plan at any early opening and has one at each
of the six later openings. Manual controllers submit orders for
this player as for every other owner. Under automation, ordinary
exchange can treat player zero differently. See the
[controlled slot comparison](THREE_GRAPH_PARTICIPATION.md). All
manual controllers start in the same slots. Interpret trade
differences against the native path as including this rule.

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

## Reproduction and version checks

The original saved starts and the native reference in
[wego.json.gz](../evidence/three-graph-elder/opportunity/wego.json.gz)
use build `c5f17563f27f4b40a08ea8600713f768`. Preserve that build
with its saved sessions. For a fresh run build
[CapitalProbe](https://github.com/GeeseGaggle-211/Anthropocene-RL/tree/d2ace5588e020283c5135b06977a0f0552021928/tools/CapitalProbe)
against [the pinned host and simulation](https://github.com/GeeseGaggle-211/Anthropocene/tree/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2).
Use this same executable throughout a new [joint replay](THREE_GRAPH_WEGO.md#replay)
and regenerate the matching native results. The full-program
fits, pooled encoders and regression data follow the
[forecast procedure](THREE_GRAPH_PREVIEW.md). Use a new output
directory containing those matching reports. Never combine a
new checkpoint with an old executable or edit its build tag.

We also regenerated all nine starts using the newer diagnostic
build `ac0f2411b53047e586e3db8328898799`. The two builds contained
the same 103 simulator and host source files by debug-symbol
checksum. Raw save hashes differed across generations. The
[generator records wall time](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/WorldGenerator.cs#L70-L75)
in the serialized world. Comparing decompressed bytes found no
differences outside those 18 stage timings per world. No bytes
were changed for play. Using each build's own starts, we checked
the six-step native accounts, closing totals and rosters, the two
sets of opening orders, public projections and all 755,496 scores.
These matched exactly. The second build did not rerun the entire
learned rollout comparison. Keep all ordinary save integrity
checks enabled when reproducing with one build.

```bash
tg=anthropocene_rl.three_graph
python -m "$tg.forecast_openings" "$lab/wego" --probe "$probe" --out "$out"
python -m "$tg.forecast_access" "$lab/wego" --probe "$probe" --out "$out"
python -m "$tg.forecast_switches" --out "$out"
python -m "$tg.forecast_play" "$lab/wego" --probe "$probe"
python -m "$tg.forecast_play" "$lab/wego" --probe "$probe" --anchored
python -m "$tg.forecast_play_report" "$lab/wego" --out "$out"
```

The [live controller](../src/anthropocene_rl/three_graph/forecast_play.py)
can partition independent trajectories by method, map and start.
Each worker owns its own session. The
[opening replay](../src/anthropocene_rl/three_graph/forecast_openings.py)
scores all methods together before reading a submission. Its
[tests](../tests/test_forecast_openings.py) also exercise a corrupted
owner list and an unbalanced proposed workforce. The
[report](../src/anthropocene_rl/three_graph/forecast_play_report.py)
reconstructs the first order for each branch, compares the complete
joint digest and per-owner draw details, then checks the physical
records. It compares cumulative person-years as well as ending
population because calendar duration can differ.

## Six decisions in the same world

**The Elder used the predicted returns. Most of the population
gap remained.** On the proposals used in pretraining, enabling the
connection raised final population from 51.56 to 62.92 per 100
people under native control. Training a separate policy on the
same inputs without the connection already reached 61.27. The
11.35 point difference tests reliance on a trained input. The
1.65 point difference is more informative about the incremental
benefit of training with that connection.

All **1,512** trajectories completed six decisions. The nine native
references also completed. There were no extinctions or refused
steps during these deployments. The [report](../evidence/three-graph-elder/opportunity/forecast-play.json)
reconstructs all opening submissions from the archived scores.
The numbers below count the manual controllers only. Forecasts
count distinct plan queries within an owner decision, including
queries logged for comparisons where the controller could not
use the answers. Programs can have several plans or none.

| Proposals | Worlds played | Owner decisions | Without a plan query | Programs scored | Forecasts | Plans submitted |
|---|---:|---:|---:|---:|---:|---:|
| [Original](../evidence/three-graph-elder/opportunity/forecast-play.json.gz) | 756 | 107,983 | 4,950 | 2,790,371 | 2,537,069 | 90,075 |
| [Pretraining](../evidence/three-graph-elder/opportunity/forecast-anchored.json.gz) | 756 | 104,540 | 4,955 | 2,687,470 | 2,438,357 | 88,299 |

First and sixth are population as a percentage of the corresponding
native population. Time is **cumulative person-years** as a
percentage of native person-years. We compute each ratio within a
start before averaging. Each neural mean covers three encoders,
two initializations and nine starts. Each simple control covers
the same nine starts once per generator. Sample draws from the
action distribution. Top takes a maximum policy score. Advantage
takes a maximum predicted population difference. Both maxima
use the same tie rule. The simple predictors also take maxima.
A sampled choice and a maximum answer different questions.

| Selection | Original first | Sixth | Time | Pretraining first | Sixth | Time |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 83.88 | 27.23 | 53.93 | 88.66 | 40.46 | 61.98 |
| Mean | 91.73 | 41.86 | 64.50 | 90.66 | 43.75 | 65.46 |
| Nearest | 96.62 | 56.01 | 77.18 | 96.99 | 62.74 | 80.53 |
| Ridge | 85.59 | 31.08 | 56.50 | 97.21 | 63.09 | 81.41 |
| Interaction ridge | 78.80 | 28.84 | 52.46 | 96.53 | 63.28 | 80.30 |
| Trees | 97.90 | 62.97 | 80.66 | 97.96 | 64.33 | 81.41 |
| Sample · plain | 94.50 | 47.90 | 71.73 | 93.85 | 55.31 | 75.13 |
| Sample · ledger | 95.29 | 47.37 | 71.79 | 96.38 | 58.92 | 78.31 |
| Sample · outlook | 93.36 | 46.02 | 69.68 | 94.96 | 58.72 | 76.80 |
| Sample · preview | 95.30 | 52.65 | 74.33 | 96.28 | 61.27 | 78.99 |
| Sample · linked | 96.22 | 55.61 | 76.40 | 96.95 | 62.92 | 80.43 |
| Sample · muted | 90.22 | 38.20 | 63.54 | 93.17 | 51.56 | 72.18 |
| Top · plain | 94.46 | 51.20 | 73.79 | 94.58 | 55.74 | 76.34 |
| Top · ledger | 95.41 | 50.81 | 74.10 | 97.77 | 60.75 | 80.41 |
| Top · outlook | 93.65 | 48.26 | 71.34 | 96.43 | 60.59 | 79.50 |
| Top · preview | 96.40 | 56.74 | 76.79 | 98.20 | 63.82 | 81.51 |
| Top · linked | 96.90 | 58.37 | 78.47 | 98.26 | 64.75 | 82.58 |
| Top · muted | 91.70 | 43.67 | 67.77 | 96.23 | 54.44 | 75.91 |
| Advantage · linked | 97.92 | 61.58 | 81.09 | 98.20 | 66.06 | 83.65 |

Three effects matter when comparing the approaches.

* **What the proposal generator offered.** The sampled linked
  policy gained 7.31 points from the change of proposals. Closing
  population rose in 43 of 54 matched cases, fell in ten and tied
  once. All six fits improved on average, by 3.59 to 10.24 points.
  Changing proposals also moved interaction ridge from 28.84 to
  63.28 and uniform from 27.23 to 40.46. The generator changed
  both staffing and the work list, including the chance of
  disrupting an established workforce. These gains cannot be
  assigned to improved learning.
* **How the policy used the information.** Adding the public
  forecast alone to plain state lost 1.88 points with original
  proposals and gained 3.41 with pretraining proposals, under
  sampling. Giving the actor both detailed state and forecasts
  improved on plain by 4.75 and 5.96. The separate comparison
  of linked with preview favored linked in 39 and 33 of 54 cases.
  With each generator one of the six fitted policies did worse
  on average. Silencing the connection on the same weights hurt
  in 53 and 52 cases.
* **How we chose from the scores.** With pretraining proposals,
  linked rose from 62.92 when sampled to 64.75 at a maximum and
  66.06 using the advantage prediction. Top exceeded the sample
  in 37 of 54 pairs. Advantage exceeded top in 31. Trees reached
  64.33, compared with 62.97 on original proposals. On original
  proposals trees exceeded the average advantage result
  across the three neural encoders. The flat model individually reached 64.73.
  Counting wins over native across every controller, only two
  original and five pretraining trajectories out of 756 each
  ended above native. No controller matched native on average.

### Does the encoder ranking persist?

Each cell gives the closing population percentage. The order
changes with proposals and selection rule. With original proposals
the flat MLP led the sampled linked comparison. With pretraining
proposals combined was .27 points ahead of flat, and graph led
the linked advantage comparison. For that last comparison the
graph fits averaged 67.93 and 67.58 and the flat fits 65.47
and 67.99. The combined values were 64.56 and 62.84. These are
two fits on three reused worlds.

| Selection | Original graph | Flat | Combined | Pretraining graph | Flat | Combined |
|---|---:|---:|---:|---:|---:|---:|
| Sample · plain | 39.41 | 53.55 | 50.75 | 50.93 | 57.28 | 57.72 |
| Sample · ledger | 45.57 | 48.78 | 47.75 | 58.52 | 60.47 | 57.77 |
| Sample · outlook | 37.71 | 50.77 | 49.60 | 54.57 | 61.44 | 60.16 |
| Sample · preview | 48.71 | 55.13 | 54.11 | 60.38 | 62.07 | 61.36 |
| Sample · linked | 52.67 | 58.48 | 55.68 | 61.66 | 63.41 | 63.68 |
| Sample · muted | 36.89 | 36.69 | 41.01 | 51.73 | 50.15 | 52.80 |
| Top · plain | 44.24 | 53.48 | 55.87 | 49.77 | 56.37 | 61.07 |
| Top · ledger | 52.05 | 50.42 | 49.94 | 60.00 | 60.45 | 61.81 |
| Top · outlook | 36.41 | 54.92 | 53.45 | 52.65 | 65.25 | 63.87 |
| Top · preview | 53.13 | 58.47 | 58.63 | 61.40 | 64.16 | 65.91 |
| Top · linked | 57.52 | 58.83 | 58.76 | 64.66 | 64.58 | 65.00 |
| Top · muted | 40.87 | 42.40 | 47.75 | 54.71 | 53.82 | 54.79 |
| Advantage · linked | 60.16 | 64.73 | 59.84 | 67.76 | 66.73 | 63.70 |

<details>
<summary>Paired effects on closing population by initialization</summary>

Each effect is the first treatment minus the second in points of
native closing population. The initialization columns average
three encoders and nine starts. Up/down counts the sign before
averaging, with ties omitted. The pairs share a public draw key
where applicable. After the first action, a shared key cannot
guarantee identical menus or states.

| Change | Original | 73 | 79 | Up/down | Pretraining | 73 | 79 | Up/down |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sample · ledger − plain | -0.53 | 2.64 | -3.71 | 25/29 | 3.61 | 4.95 | 2.27 | 31/23 |
| Sample · outlook − plain | -1.88 | 0.86 | -4.61 | 19/35 | 3.41 | 4.28 | 2.55 | 36/18 |
| Sample · preview − ledger | 5.28 | 3.63 | 6.94 | 35/19 | 2.35 | 0.57 | 4.14 | 37/17 |
| Sample · preview − outlook | 6.63 | 5.41 | 7.84 | 42/12 | 2.55 | 1.23 | 3.86 | 31/23 |
| Sample · preview − plain | 4.75 | 6.27 | 3.23 | 31/23 | 5.96 | 5.51 | 6.41 | 43/11 |
| Sample · linked − muted | 17.42 | 17.97 | 16.86 | 53/1 | 11.35 | 12.11 | 10.59 | 52/2 |
| Sample · linked − preview | 2.96 | 2.79 | 3.13 | 39/15 | 1.65 | 1.48 | 1.82 | 33/21 |
| Sample · linked − plain | 7.71 | 9.06 | 6.36 | 37/17 | 7.61 | 6.99 | 8.23 | 45/9 |
| Top · ledger − plain | -0.39 | 2.10 | -2.88 | 26/28 | 5.02 | 5.99 | 4.04 | 30/24 |
| Top · outlook − plain | -2.94 | 0.11 | -5.99 | 21/33 | 4.85 | 6.31 | 3.40 | 38/16 |
| Top · preview − ledger | 5.94 | 4.24 | 7.63 | 40/14 | 3.07 | -0.11 | 6.26 | 33/21 |
| Top · preview − outlook | 8.48 | 6.24 | 10.73 | 45/9 | 3.23 | -0.43 | 6.90 | 33/21 |
| Top · preview − plain | 5.54 | 6.34 | 4.75 | 38/16 | 8.09 | 5.87 | 10.30 | 45/9 |
| Top · linked − muted | 14.70 | 14.33 | 15.06 | 51/3 | 10.31 | 11.38 | 9.24 | 52/2 |
| Top · linked − preview | 1.63 | 0.36 | 2.89 | 35/19 | 0.92 | 1.53 | 0.31 | 31/23 |
| Top · linked − plain | 7.17 | 6.70 | 7.64 | 39/15 | 9.01 | 7.41 | 10.61 | 48/6 |

</details>

### Where the gap grows

The sampled linked policies reached 96.95 at the first decision
with pretraining proposals and 62.92 at decision six. Even
maximizing the advantage fell from 98.20 to 66.06. Each column
has its own native denominator. A fall in the ratio can mean
slower growth. With pretraining proposals the sampled linked
population averaged 1.15 times its own starting population,
compared with 2.02 for native.

| Selection | Decision 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Original · Sample · linked | 96.22 | 86.09 | 79.76 | 72.41 | 63.75 | 55.61 |
| Original · Sample · muted | 90.22 | 75.53 | 64.86 | 56.32 | 46.83 | 38.20 |
| Original · Sample · preview | 95.30 | 84.91 | 77.94 | 69.37 | 60.96 | 52.65 |
| Original · Sample · plain | 94.50 | 82.99 | 74.94 | 66.32 | 57.26 | 47.90 |
| Original · Top · linked | 96.90 | 88.35 | 81.43 | 74.73 | 66.42 | 58.37 |
| Original · Advantage · linked | 97.92 | 89.87 | 84.65 | 78.42 | 69.77 | 61.58 |
| Original · Trees | 97.90 | 89.62 | 83.50 | 77.43 | 70.10 | 62.97 |
| Pretraining · Sample · linked | 96.95 | 88.49 | 83.65 | 77.46 | 70.05 | 62.92 |
| Pretraining · Sample · muted | 93.17 | 81.48 | 75.13 | 67.23 | 58.97 | 51.56 |
| Pretraining · Sample · preview | 96.28 | 87.12 | 82.01 | 75.69 | 68.25 | 61.27 |
| Pretraining · Sample · plain | 93.85 | 83.47 | 78.05 | 71.30 | 63.22 | 55.31 |
| Pretraining · Top · linked | 98.26 | 90.81 | 85.80 | 80.06 | 72.36 | 64.75 |
| Pretraining · Advantage · linked | 98.20 | 90.77 | 87.11 | 81.97 | 74.03 | 66.06 |
| Pretraining · Trees | 97.96 | 89.91 | 84.41 | 78.39 | 71.44 | 64.33 |

The change in generator helped sampled linked most after 21 prior
decisions, from 34.89 to 51.79. After six it moved from 50.67 to
51.01. After 51 it went from 81.27 to 85.96. The date comparison
also changes the economies, roster and elapsed years. See
[the same first order followed by native decisions](THREE_GRAPH_FORECAST_COUNTERFACTUALS.md#what-happened-after-the-same-first-order)
for an intervention on the continuation rule itself.

<details>
<summary>Closing population by starting date and map</summary>

Each date averages three worlds, each map three dates.

| Selection | After 6 | After 21 | After 51 | Continents | Pangaea | Archipelagos |
|---|---:|---:|---:|---:|---:|---:|
| Original · Sample · plain | 45.31 | 32.58 | 65.81 | 45.80 | 47.39 | 50.51 |
| Original · Sample · ledger | 46.58 | 27.95 | 67.56 | 46.00 | 46.02 | 50.08 |
| Original · Sample · outlook | 43.38 | 28.70 | 65.99 | 44.93 | 42.92 | 50.22 |
| Original · Sample · preview | 45.69 | 31.38 | 80.87 | 50.48 | 51.20 | 56.28 |
| Original · Sample · linked | 50.67 | 34.89 | 81.27 | 54.25 | 52.93 | 59.65 |
| Original · Sample · muted | 37.52 | 25.89 | 51.18 | 37.36 | 34.36 | 42.87 |
| Original · Top · linked | 53.07 | 40.56 | 81.48 | 57.43 | 55.30 | 62.37 |
| Original · Advantage · linked | 57.89 | 40.61 | 86.24 | 60.61 | 61.34 | 62.79 |
| Original · Uniform | 27.11 | 23.93 | 30.67 | 30.03 | 29.88 | 21.79 |
| Original · Mean | 25.97 | 41.38 | 58.23 | 40.71 | 41.91 | 42.96 |
| Original · Nearest | 42.68 | 35.98 | 89.35 | 52.68 | 55.44 | 59.90 |
| Original · Ridge | 58.75 | 14.79 | 19.70 | 31.03 | 31.34 | 30.87 |
| Original · Interaction ridge | 55.14 | 15.99 | 15.40 | 28.24 | 30.19 | 28.10 |
| Original · Trees | 49.45 | 48.61 | 90.84 | 61.68 | 60.49 | 66.73 |
| Pretraining · Sample · plain | 48.48 | 48.43 | 69.02 | 53.34 | 56.69 | 55.90 |
| Pretraining · Sample · ledger | 48.96 | 47.61 | 80.19 | 56.67 | 60.25 | 59.83 |
| Pretraining · Sample · outlook | 46.60 | 51.10 | 78.47 | 57.58 | 58.50 | 60.08 |
| Pretraining · Sample · preview | 48.20 | 51.68 | 83.93 | 59.19 | 61.24 | 63.38 |
| Pretraining · Sample · linked | 51.01 | 51.79 | 85.96 | 60.31 | 63.23 | 65.22 |
| Pretraining · Sample · muted | 39.79 | 47.34 | 67.56 | 50.04 | 50.50 | 54.15 |
| Pretraining · Top · linked | 55.19 | 54.14 | 84.90 | 63.01 | 63.91 | 67.32 |
| Pretraining · Advantage · linked | 58.80 | 52.27 | 87.12 | 65.40 | 66.65 | 66.14 |
| Pretraining · Uniform | 31.54 | 44.43 | 45.41 | 42.58 | 41.56 | 37.23 |
| Pretraining · Mean | 30.75 | 44.42 | 56.09 | 44.63 | 45.36 | 41.27 |
| Pretraining · Nearest | 45.72 | 51.68 | 90.81 | 58.53 | 63.52 | 66.16 |
| Pretraining · Ridge | 57.90 | 48.54 | 82.82 | 60.53 | 64.64 | 64.09 |
| Pretraining · Interaction ridge | 59.37 | 52.08 | 78.39 | 59.44 | 63.08 | 67.32 |
| Pretraining · Trees | 49.61 | 51.16 | 92.23 | 62.59 | 63.64 | 66.77 |

</details>

### What the villages did

Higher population did not mean higher quality of life across these
controllers. With pretraining proposals the advantage choice
averaged .41 in person-year weighted quality of life and 75.31%
of food need covered. Trees reached .49 and 75.63%, and native
.68 and 82.32%. In the same comparison 16.56% of the closing
population under advantage selection was away in parties, versus
.63% for native. The population measure includes those people.
Across the three encoders, increasing the detail of forecasts
alone cannot establish the value of an extra journey.

The [native accounts](../tools/CapitalProbe/WegoCases.cs#L33-L72)
record fishing, hunting, forage, animal products, production and
exchange. Sampled linked policies averaged 34.13 trades with
pretraining proposals, versus 2.11 for native. The
[reserved slot](#who-can-ask-for-a-workforce-forecast) matters
here. A count of trades does not identify profitable transactions.
Their [fish harvest](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L1785-L1791)
averaged 5.35% of recorded food requirements. We cannot infer
fish consumption from that figure. They also averaged 1.39
animal-years of traction. Several controls averaged very few
livestock deliveries despite having access to those choices.
The experiment exercises available actions without guaranteeing
equal experience of every technology.

<details>
<summary>Elapsed time, demographics and living conditions</summary>

Years are elapsed simulated years. Growth is closing population
divided by initial population. Births and deaths are per 1,000
person-years. Quality weights each period by person-years. Food
is the percentage of need covered, counting shortfalls where
they occurred. Owners is the percentage of initial owners still
present. Away is the share of closing people in parties, in percent.
All columns average within-trajectory measures across starts and
fits. Dividing person-years by elapsed years before comparing with
native gives the separately archived `relative_mean_population`,
76.48% and 80.49% for the two linked samples.

| Selection | Years | Growth | Births | Deaths | Quality | Food | Owners | Away |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 100.63 | 2.02 | 36.89 | 31.63 | 0.68 | 82.32 | 100.00 | 0.63 |
| Original · Uniform | 100.63 | 0.54 | 33.22 | 42.24 | 0.34 | 64.78 | 100.00 | 14.93 |
| Original · Sample · plain | 100.48 | 0.92 | 38.61 | 41.42 | 0.42 | 72.79 | 100.00 | 16.54 |
| Original · Sample · muted | 100.55 | 0.74 | 34.99 | 40.09 | 0.39 | 69.79 | 100.00 | 15.83 |
| Original · Sample · preview | 100.57 | 0.97 | 37.70 | 39.66 | 0.42 | 74.59 | 100.00 | 14.34 |
| Original · Sample · linked | 100.51 | 1.05 | 38.45 | 39.80 | 0.42 | 75.07 | 100.00 | 14.80 |
| Original · Top · linked | 100.66 | 1.10 | 38.66 | 39.42 | 0.43 | 75.65 | 100.00 | 18.27 |
| Original · Advantage · linked | 100.65 | 1.18 | 39.83 | 40.08 | 0.41 | 75.93 | 100.00 | 17.87 |
| Original · Trees | 100.63 | 1.13 | 40.43 | 40.29 | 0.49 | 75.62 | 100.00 | 14.24 |
| Pretraining · Uniform | 100.56 | 0.75 | 39.30 | 43.88 | 0.36 | 69.87 | 100.00 | 13.16 |
| Pretraining · Sample · plain | 100.50 | 1.05 | 41.36 | 42.52 | 0.42 | 73.62 | 100.00 | 14.22 |
| Pretraining · Sample · muted | 100.55 | 0.93 | 39.60 | 41.41 | 0.41 | 73.78 | 100.00 | 14.18 |
| Pretraining · Sample · preview | 100.57 | 1.11 | 40.70 | 40.76 | 0.42 | 75.60 | 100.00 | 13.51 |
| Pretraining · Sample · linked | 100.54 | 1.15 | 40.98 | 40.78 | 0.42 | 75.88 | 100.00 | 13.74 |
| Pretraining · Top · linked | 100.66 | 1.21 | 40.89 | 40.39 | 0.43 | 75.93 | 100.00 | 17.17 |
| Pretraining · Advantage · linked | 100.65 | 1.25 | 41.43 | 40.78 | 0.41 | 75.31 | 100.00 | 16.56 |
| Pretraining · Trees | 100.63 | 1.15 | 40.68 | 40.29 | 0.49 | 75.63 | 100.00 | 14.01 |

</details>

<details>
<summary>Exchange, investment, animals and food</summary>

Totals cover six decisions per world. Count one project per
distinct positive project type per decision anywhere in the world.
This includes housing, canal, kiln, weir, sanitation and civic
construction. Upkeep counts canal, sanitation and civic maintenance
the same way. Neither measures the number of completed structures.
Animals counts livestock delivered. Pasture is forage on pasture
reports. Traction is in animal-years. Expeditions counts positive
deliveries. Fish and forage are percentages of total food required.
See [counting investments](../src/anthropocene_rl/three_graph/economic_play_report.py#L48-L63)
and [accounting for exposure](../src/anthropocene_rl/three_graph/wego_report.py#L84-L172).

| Selection | Trades | Projects | Upkeep | Animals | Pasture | Traction | Expeditions | Fish | Forage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 2.11 | 14.89 | 7.89 | 0.00 | 11896.76 | 0.00 | 6.56 | 3.66 | 0.18 |
| Original · Uniform | 66.56 | 9.11 | 6.11 | 0.00 | 3177.67 | 1.94 | 5.11 | 3.29 | 1.78 |
| Original · Sample · plain | 46.54 | 11.26 | 6.52 | 0.85 | 2508.73 | 2.47 | 4.33 | 6.21 | 1.20 |
| Original · Sample · muted | 44.61 | 10.81 | 6.22 | 0.59 | 4164.92 | 1.69 | 4.93 | 5.47 | 1.38 |
| Original · Sample · preview | 39.09 | 11.69 | 6.57 | 0.72 | 2680.26 | 3.25 | 5.63 | 5.92 | 1.13 |
| Original · Sample · linked | 38.44 | 11.78 | 6.65 | 0.00 | 2582.39 | 2.62 | 5.41 | 6.51 | 1.12 |
| Original · Top · linked | 39.78 | 11.37 | 6.52 | 0.00 | 2867.39 | 2.62 | 6.83 | 12.03 | 1.09 |
| Original · Advantage · linked | 35.41 | 10.98 | 6.59 | 0.46 | 2213.64 | 2.50 | 6.69 | 11.40 | 1.07 |
| Original · Trees | 29.44 | 12.00 | 6.78 | 0.00 | 1422.12 | 3.93 | 1.89 | 4.80 | 0.92 |
| Pretraining · Uniform | 46.78 | 9.56 | 6.11 | 4.22 | 3007.80 | 1.78 | 9.78 | 2.91 | 1.34 |
| Pretraining · Sample · plain | 39.93 | 11.83 | 6.76 | 1.19 | 3458.03 | 2.37 | 7.54 | 4.89 | 1.04 |
| Pretraining · Sample · muted | 40.94 | 11.44 | 6.31 | 0.67 | 4361.50 | 1.58 | 10.07 | 4.48 | 1.05 |
| Pretraining · Sample · preview | 34.93 | 11.96 | 6.70 | 0.57 | 3180.48 | 2.33 | 8.52 | 4.73 | 1.00 |
| Pretraining · Sample · linked | 34.13 | 11.98 | 6.70 | 1.11 | 3392.41 | 1.39 | 9.13 | 5.35 | 0.84 |
| Pretraining · Top · linked | 32.28 | 11.43 | 6.59 | 0.74 | 3353.52 | 2.43 | 12.33 | 10.88 | 1.16 |
| Pretraining · Advantage · linked | 26.81 | 11.24 | 6.74 | 0.41 | 2255.59 | 1.94 | 10.48 | 10.25 | 1.05 |
| Pretraining · Trees | 31.22 | 12.00 | 6.78 | 2.44 | 1690.77 | 0.95 | 4.11 | 4.92 | 0.89 |

</details>

<details>
<summary>Accepted labor shares and movement orders</summary>

For each trajectory sum the workers in accepted plans over the
six decisions. The first seven columns give selected shares of
this total as percentages. Collecting is food gathering before
expedition staffing. Materials is the remainder of assigned
gatherers after food gathering and idle labor. Other occupations
are omitted. Moves counts move orders per 100 owner decisions.
There is no comparable manual order audit for native automation.
The [labor calculation](../src/anthropocene_rl/three_graph/anchored_wego.py#L22-L48)
uses the [checked receipts](../src/anthropocene_rl/three_graph/wego_probe.py#L53-L85).

| Selection | Farming | Collecting | Herding | Fishing | Building | Stewardship | Materials | Moves |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original · Uniform | 27.63 | 25.79 | 5.70 | 3.72 | 7.43 | 5.80 | 2.44 | 47.37 |
| Original · Sample · plain | 30.98 | 34.79 | 2.61 | 4.82 | 5.00 | 8.94 | 1.47 | 48.20 |
| Original · Sample · muted | 24.49 | 34.73 | 3.28 | 4.82 | 4.04 | 12.13 | 2.75 | 47.50 |
| Original · Sample · preview | 27.24 | 39.02 | 2.39 | 4.77 | 4.36 | 9.37 | 1.67 | 43.70 |
| Original · Sample · linked | 27.94 | 40.04 | 1.85 | 4.69 | 4.58 | 9.46 | 1.38 | 43.40 |
| Original · Top · linked | 27.03 | 41.22 | 1.01 | 4.26 | 3.90 | 11.39 | 2.85 | 27.94 |
| Original · Advantage · linked | 28.05 | 41.79 | 2.03 | 4.14 | 6.18 | 6.14 | 1.47 | 29.33 |
| Original · Trees | 36.11 | 44.98 | 0.38 | 1.70 | 7.79 | 5.47 | 0.02 | 48.94 |
| Pretraining · Uniform | 37.62 | 34.48 | 1.26 | 2.14 | 5.47 | 3.54 | 7.04 | 41.88 |
| Pretraining · Sample · plain | 36.16 | 41.57 | 1.31 | 3.44 | 4.31 | 5.50 | 2.13 | 43.66 |
| Pretraining · Sample · muted | 31.55 | 41.09 | 0.91 | 3.60 | 3.54 | 9.07 | 4.38 | 42.44 |
| Pretraining · Sample · preview | 32.31 | 43.10 | 1.00 | 3.71 | 3.94 | 8.40 | 2.57 | 39.55 |
| Pretraining · Sample · linked | 31.91 | 43.68 | 0.87 | 3.57 | 4.15 | 8.62 | 2.17 | 37.64 |
| Pretraining · Top · linked | 30.67 | 43.42 | 0.52 | 3.12 | 3.26 | 10.80 | 3.60 | 22.17 |
| Pretraining · Advantage · linked | 32.49 | 43.96 | 2.04 | 3.11 | 5.12 | 6.62 | 1.97 | 24.12 |
| Pretraining · Trees | 36.46 | 45.58 | 0.42 | 1.44 | 7.21 | 5.23 | 0.10 | 47.96 |

</details>

## How much requested work was likely to produce anything?

The [early trajectories](THREE_GRAPH_CONDITIONAL_RETURNS.md#coverage-and-limits)
showed very few Housing receipts with positive output. To interpret
that count, check the existing archives after deployment. Keep
every original outcome. There are no additional proposals, trials
or fitted parameters in this check.

* For all six steps count explicit work items and how often any
  output was reported. Include partial production. These are
  counts of instructions. Work can be contingent, and there is no
  assumption that a high success rate alone is desirable.
* For the **opening step only** we retained every owner's proposals
  and [public production bands](../src/anthropocene_rl/three_graph/forecast_play.py#L32-L49).
  Match the actual chosen program to its forecasts by owner and
  camp. Ask how often the high end of a requested good's production
  band is zero. Count whether another proposal for the same camp
  has a positive projection. Also count distinct camps offered
  at least one positive option. Keep the two generators separate.
  A projection does not establish feasibility under others' actions.
* For Housing inspect the presence of either a builder or a
  craftsperson and whether the order also requests HousingMaterial.
  The [recipe](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L335-L340)
  consumes one unit of that intermediate good. A camp might already
  have stock. Labor, technology, tools, priority and deliveries
  also matter. Compare HousingMaterial and HandTools as checks.
* The [work audit](../src/anthropocene_rl/three_graph/wego_probe.py#L53-L85)
  groups actual successes by good across the world. Where several
  camps requested a good, bound how many positive forecasts could
  have coincided with production. Given $n$ requests, $p$ positive
  forecasts and $a$ positive receipts, the possible overlap is
  $[\max(0,p+a-n),\min(p,a)]$. Sum the bounds **after** computing
  them per world, controller and good. Never infer which specific
  camp produced an item from these counts. At inference the
  [program representation](../src/anthropocene_rl/three_graph/preview_data.py#L273-L295)
  combines band centers across camps. A per-camp diagnostic may
  reveal detail that representation lost.

### Opening estimates and actual production

**A zero forecast is unsafe as a mask.** On the early pretraining
proposals, all 179 selected HandTools requests had a zero upper
band. Twenty-three yielded output. In the additional early
comparison only three of 335 had positive forecasts. At least
26 of its 29 positive outputs were missed. A positive high end
can also be optimistic. Of 1,740 positive Housing forecasts in
the pretraining middle starts, at most 1,478 coincided with
positive receipts.

At the earliest openings eight camps had Housing on the menu.
Neither generator offered a positive projection for it. None
of the selected Housing orders produced anything. Of 95 original
and 153 pretraining requests, 18 and 51 respectively included
a builder or craftsperson **and** a HousingMaterial request.
In the separate early comparison this held for 92 of 282.
Simply adding those two ingredients to the order did not ensure
production. There were also no positive HousingMaterial forecasts
or outputs on these opening steps.

The middle starts offered more alternatives. With pretraining
proposals 55 of 70 camp appearances with Housing offered at least
one positive projection. Among the 4,043 selected requests, 3,958
had both labor and an intermediate request, yet 1,791 selected
a zero projection when a positive one existed at that camp.
The whole programs differed. The positive alternative could
have cost the camp food, upkeep or other work. A useful training
target would compare those losses alongside the chance and amount
of construction, with observed partial deliveries retained.

<details>
<summary>First decision, matched by requested good and camp</summary>

Camps gives appearances with a positive alternative over appearances
with any request for the good. Count each camp once per opening and
generator, independent of the number of controllers. The remaining
columns count selected orders across the controllers. Positive
means a nonzero upper end of the production band. Other counts
zero forecasts with a positive alternative at that camp. Output
counts positive receipts. Both gives the possible overlap of
positive projections and receipts. Material means HousingMaterial.
The additional early questions use the same pretraining proposals
with 136 different controllers.

| Group, prior decisions and good | Camps | Requests | Positive | Other | Output | Both |
|---|---:|---:|---:|---:|---:|---:|
| Extra questions · 6 · Housing | 0/8 | 282 | 0 | 0 | 0 | 0 |
| Extra questions · 6 · Material | 0/8 | 315 | 0 | 0 | 0 | 0 |
| Extra questions · 6 · Hand tools | 4/15 | 335 | 3 | 126 | 29 | 2–3 |
| Original · 6 · Housing | 0/8 | 95 | 0 | 0 | 0 | 0 |
| Original · 6 · Material | 0/8 | 112 | 0 | 0 | 0 | 0 |
| Original · 6 · Hand tools | 5/15 | 186 | 1 | 96 | 4 | 1 |
| Original · 21 · Housing | 32/70 | 3362 | 1260 | 621 | 966 | 44–966 |
| Original · 21 · Material | 54/70 | 3334 | 2098 | 846 | 2070 | 892–2039 |
| Original · 21 · Hand tools | 65/70 | 906 | 793 | 79 | 801 | 691–789 |
| Original · 51 · Housing | 67/75 | 4681 | 4170 | 425 | 4003 | 3502–4002 |
| Original · 51 · Material | 73/75 | 4884 | 4589 | 219 | 4590 | 4295–4578 |
| Original · 51 · Hand tools | 73/75 | 438 | 336 | 100 | 326 | 253–325 |
| Pretraining · 6 · Housing | 0/8 | 153 | 0 | 0 | 0 | 0 |
| Pretraining · 6 · Material | 0/8 | 160 | 0 | 0 | 0 | 0 |
| Pretraining · 6 · Hand tools | 4/15 | 179 | 0 | 70 | 23 | 0 |
| Pretraining · 21 · Housing | 55/70 | 4043 | 1740 | 1791 | 1489 | 226–1478 |
| Pretraining · 21 · Material | 64/70 | 4347 | 2949 | 1305 | 2975 | 1605–2888 |
| Pretraining · 21 · Hand tools | 64/70 | 1158 | 824 | 306 | 885 | 565–819 |
| Pretraining · 51 · Housing | 71/75 | 5186 | 4651 | 459 | 4384 | 3849–4384 |
| Pretraining · 51 · Material | 75/75 | 5505 | 5234 | 271 | 5216 | 4945–5184 |
| Pretraining · 51 · Hand tools | 67/75 | 684 | 371 | 249 | 338 | 171–337 |

</details>

### Six decisions of observed work

These are counts across the same populations of controllers,
now **including later decisions**. The rate pools all requested
work in the row. Late economies had far more jobs producing
output. For Housing at the early starts, 11 of 2,581 original
and six of 3,074 pretraining requests produced anything. A
single aggregate rate would be dominated by the late economies.

| Group and prior decisions | All jobs | Positive | Percent | Housing | Positive housing | Positive material / requests | Positive tools / requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| Extra questions · 6 | 40788 | 2667 | 6.54 | 6566 | 13 | 151/6056 | 1940/8142 |
| Original · 6 | 17289 | 1210 | 7.00 | 2581 | 11 | 94/2608 | 912/3633 |
| Original · 21 | 115493 | 54516 | 47.20 | 11402 | 3994 | 8232/13129 | 10152/10915 |
| Original · 51 | 226224 | 194623 | 86.03 | 23605 | 20067 | 24886/26099 | 4327/5224 |
| Pretraining · 6 | 22411 | 1653 | 7.38 | 3074 | 6 | 63/2984 | 1294/4550 |
| Pretraining · 21 | 164482 | 84219 | 51.20 | 14970 | 5719 | 13588/19629 | 13986/15643 |
| Pretraining · 51 | 254693 | 212893 | 83.59 | 25675 | 21165 | 28631/30345 | 5336/7139 |

Run `python -m anthropocene_rl.three_graph.forecast_work --out "$out"`
after the [additional early deployments](THREE_GRAPH_CONDITIONAL_RETURNS.md#how-the-early-trajectories-are-checked)
and the general report. The [work report](../evidence/three-graph-elder/opportunity/forecast-work-receipts.json)
and [implementation](../src/anthropocene_rl/three_graph/forecast_work.py)
retain counts by controller and age. The additional comparison
excludes its three repeated uniform paths to avoid double counting.
