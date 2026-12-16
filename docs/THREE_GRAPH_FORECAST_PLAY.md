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
