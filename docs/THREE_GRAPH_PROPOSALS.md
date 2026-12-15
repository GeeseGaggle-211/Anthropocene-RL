# Can a forecast produce a better order?

## Protocol before direct pretraining

In the [generated map comparison](THREE_GRAPH_LANDSCAPE.md), the native
planner outscored every offered program at 89 of 240 decisions. A good
scorer can miss the best attainable result if the order it needs is absent.
Run an additional supervised diagnostic for the conditional decoder.

* Regenerate the original keyed proposals on each **training** opening.
  Verify each program matches the stored request. Retain the actual
  pre-rounding draws for the best observed food program. Tie-break by the
  first program in the original menu. No actor input identifies the winner,
  the proposal template, the simulator seed or the subsequent outcome.
* Fit each of the three models twice per initialization. Both fits use the
  shared forecast loss and the negative log likelihood of those latent
  choices, averaged over active draws per owner. In one case stop the
  contrast gradient at the common representation, in the other allow it
  to update it. Clip common and auxiliary gradients separately. Reuse the
  paired eight passes, batch order, seeds, normalization and time windows.
  There is no reward fitting, posttraining, policy gradient or critic.
* Distributions start from a common fixed scale for physical controls.
  The learned residual can move every location, scale and categorical
  probability. The same conditional decoder samples all heads, including
  actual price curves, complete workforce allocations, selection of
  grounds and other legal choices. Add a transient conditional forage
  choice for mobile parties when they move or stay, with its own active
  log probability. No post-decision labor optimization.
* Use a common fresh stream of latent noise per opening and initialization
  across all models. Include the untrained prior and simple predictors
  of the most successful **proposal family** from the original fitting
  examples. The latter choose a template, then sample a new order. Keep
  each sampled program, including weak outcomes, with no acceptance retry.
* Return to the three held generated worlds. Verify exact public identity
  and the original native reference. Resolve each new request under the
  same original continuation. Report the results of one direct sample,
  the attainable maximum across the new proposals, rescoring on the new
  and expanded menus with all frozen original forecasters, and checks of
  up to three nominated programs. Measure population, food shortfall and
  workforce changes beside food received.
* The fixed actor preference input is balanced. The forecast target for
  the direct teacher is the original opening-demand-normalized receipt,
  with no claim of optimality. Comparing a sampled order to a planner
  with a different goal or a selector with multiple trials is diagnostic.
  Report budgets separately and check consistency over time and geography.

## Direct orders accepted by the game

The [paired results](../evidence/three-graph-elder/opportunity/proposals.json)
cover all 240 inspection decisions on the [same maps and continuation](THREE_GRAPH_LANDSCAPE.md).
Each row below represents one order per turn. Average the two noise
streams after scoring. Food is the ratio of food received to the
opening demand over the two turns. People is closing linked population
divided by opening population. Deficit is unmet demand as a share of
realized need. Trades count completed exchanges with other towns. A
win compares the food ratio with the native plan at the same root.
Ties go to neither side.

| Draft | Food | People | Deficit | Trades | Win | Different staff |
|---|---:|---:|---:|---:|---:|---:|
| Native | 1.296 | 1.317 | .190 | .042 | — | — |
| Fixed prior | 1.027 | 1.130 | .300 | .173 | .225 | — |
| Mean | 1.132 | 1.171 | .235 | .113 | .281 | .425 |
| Nearest | 1.217 | 1.249 | .236 | .131 | .375 | .529 |
| Ridge | 1.172 | 1.222 | .249 | .133 | .321 | .554 |
| Interaction ridge | 1.179 | 1.224 | .247 | .150 | .325 | .571 |
| Trees | 1.248 | 1.272 | .228 | .123 | .388 | .494 |
| Graph detached | 1.231 | 1.248 | .229 | .098 | .375 | .458 |
| Graph joint | 1.237 | 1.249 | .227 | .102 | .390 | .452 |
| Flat detached | 1.240 | 1.257 | .230 | .106 | .406 | .448 |
| Flat joint | 1.245 | 1.263 | .232 | .106 | .412 | .458 |
| Combined detached | 1.239 | 1.245 | .232 | .100 | .390 | .450 |
| Combined joint | 1.241 | 1.245 | .229 | .102 | .381 | .444 |

Different staff counts decisions with any change to the submitted
camp and profession counts versus the common untrained draw. Movement
and dispatch can displace an entire workforce. The graph joint drafts
changed an average of .388 of the opening population by this measure.
The three joint actors averaged 13.0, 11.2 and 10.3 active latent draws.
A template classifier chooses a family deterministically. Its log
probability in this archive covers the sampled controls conditional
on that family. These are supervised traces with no PPO ratios.

The three direct models have 434,111, 190,289 and 544,284 parameters.
The graph actor shares candidate representations and score channels
with the forecast. The flat actor shares the state and applies a
row-local network with public candidate features. The combined model
adds the two sets of logits. See [decoder](../src/anthropocene_rl/three_graph/proposal_probe.py)
and [forecast](../src/anthropocene_rl/three_graph/landscape_probe.py).
Variation between models includes both capacity and information paths.

Allowing the opportunity gradient changed food by +.0054, +.0055 and
+.0020 for graph, flat and combined. With both draws averaged per root
the graph improved 75 decisions and worsened 82. The change was +.0097
on Continents, −.0064 on Pangaea and +.0129 on Archipelagos. Each model's
change reverses sign on at least one map. The direct policies closed much
of the gap from the prior. Native still achieved higher food, population
and demand coverage. More frequent trade alone gave no assurance of
better provisioning.

## Does more exploration help?

Across 5,760 draws there were 3,239 distinct proposals within roots,
3,212 absent from the original menus. Adding them raised the best
achievable food ratio on 129 decisions and closed 18 of the 89 cases
where native had beaten every original proposal. The combined set
had 6,073 programs, 15 to 36 per decision. Native still exceeded
every offered alternative on 71 decisions.

| Frozen selector | Original loss | Fresh loss | Union loss | Union loss with three checks |
|---|---:|---:|---:|---:|
| Best food available | 1.398 | 1.403 | 1.428 | 1.428 |
| Uniform | .414 | .236 | .347 | .134 |
| Mean | .221 | .200 | .254 | .106 |
| Nearest | .119 | .115 | .134 | .072 |
| Ridge | .099 | .081 | .110 | .054 |
| Interaction ridge | .099 | .081 | .110 | .054 |
| Trees | .075 | .083 | .103 | .046 |
| Graph shared | .088 | .095 | .114 | .065 |
| Graph joint | .099 | .096 | .114 | .069 |
| Flat shared | .079 | .075 | .092 | .054 |
| Flat joint | .078 | .074 | .097 | .052 |
| Combined shared | .088 | .079 | .103 | .054 |
| Combined joint | .084 | .083 | .108 | .057 |

The first row reports the attainable level. Each subsequent row is the
mean difference from that row, smaller is better. Three checks allow
the evaluator to settle a shortlist and take the best result. This is
a separate budget. Across the enlarged menu the graph joint selector
gained about .015 in absolute food, flat joint .011 and combined .006.
Their loss to the new ceiling grew. This is evidence for measuring
proposal quality and selection error separately when action sets grow.

The execution counters cover the distinct fresh interventions. The
opening accepted 823 direct economic plans including all 14 represented
professions. Fishing receipts had assigned labor on 648 grounds and tool
coverage on 79. The herd records included 761 with dairy, 230 with births,
87 with slaughter and 12 with traction. There were 103 completed and 137
cancelled expedition reports, 68 external exchanges and 48 irrigation
deliveries. Events can share a branch and repeat the same physical site.
Many proposals sent builders to projects that delivered nothing. See
[the input-order experiment](THREE_GRAPH_SUPPLIES.md). For repeated
play with learned neighbors see [the WEGO comparison](THREE_GRAPH_WEGO.md).

## Reproduction

Run after the generated-world study. Use the shell variables from
[the setup](THREE_GRAPH_OPPORTUNITY.md#reproduction). The numerical
[archive](../evidence/three-graph-elder/opportunity/proposals.npz) contains
the single-draft selections, original and fresh membership, realized
outcomes, changes in assignment and the frozen rankers' scores.

```bash
for s in 73 79
do
    python -m "$tg.proposal_probe" "$lab/live" --seed "$s"
done
python -m "$tg.proposal_collect" "$lab/live"
for m in Continents Pangaea Archipelagos
do
    python -m "$tg.proposal_collect" "$lab/live" --shape "$m" --probe "$probe"
done
python -m "$tg.proposal_report" "$lab/live" --reference "$out" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest tests/test_proposal_probe.py
```
