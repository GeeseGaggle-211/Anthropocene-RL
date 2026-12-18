# Does forecasting improve a sampled order?

## Plan after independent review

Large gains in [ranking candidate orders](THREE_GRAPH_OPPORTUNITY.md)
coexist with small changes in the [sampled action](THREE_GRAPH_PROPOSALS.md).
This follow-up separates the two auxiliary signals on an otherwise
identical actor. It uses the same 320 fitting decisions and 240
inspection decisions, without generating new training teachers.

For each of the original three models, keep the original initializations
73 and 79, fresh keyed sampling streams, eight passes, optimizer,
clipping, order, conditional density, workforce prior and masks.
Keep the full registered parameters even if a head is unused. No weight
of an inactive head influences the actor. Use the same winner of each
fitting menu, determined by receipt per unit of opening need over two
turns. All four conditions include supervised action likelihood.
Additional gradients reaching the actor are as follows.

| Fit | Ordinary forecast | Dedicated contrast |
|---|---|---|
| Imitation | No | No |
| Original detached | Yes | No |
| Contrast alone | No | Yes |
| Original joint | Yes | Yes |

An ordinary forecast predicts physical levels with a loss on both
levels and within-opening differences. A dedicated forecast predicts
only within-opening differences through separate heads with their own
normalization. See [ordinary and relative losses](../src/anthropocene_rl/three_graph/landscape_probe.py).
The original detached fit still updates the relative heads separately.
The inactive heads of the new fits have no gradients. Neither contributes
extra scores or reranked samples during action selection.

Measure, separately, how well the held best proposal's latent choices
are predicted and how well a fresh sampled action does in native play.
Use the original public openings, one direct sample per initialization,
the native continuation and the original simple controls. Verify
proposals and receipts against their previous archives where reused.
Report paired changes within map, the balance of gains and losses,
trade, unfilled demand and people. Inspectable teacher density is
a measure of matching a sampled trace. Several traces can produce
one rounded command. This density does not estimate the probability
of a particular executed workforce.

These comparisons address the specific loss functions and sampling
budget above. They do not match model capacity across architectures,
choose a new policy, specify a terminal reward or exercise PPO.
All results on stream 83 are repeated diagnostics on known worlds.

## Results on complete sampled orders

**The graph's best imitation scores did not imply the best actions.**
Joint graph training gave lower teacher negative log density per latent
draw than either alternative encoder. Its sampled food and population
still fell short of the flat model, trees and unconstrained automation.
The table uses 240 matched inspection openings. An order is sampled
once per initialization. Each column averages within opening before
taking the mean across the three equally represented map shapes.

| Controller | Imitation only | Ordinary gradient only | Contrast gradient only | Both | People with both | Teacher NLL with both |
|---|---:|---:|---:|---:|---:|---:|
| Graph | 1.2249 | 1.2314 | 1.2296 | 1.2368 | 1.2493 | 1.1161 |
| Flat | 1.2411 | 1.2396 | 1.2312 | 1.2451 | 1.2632 | 1.1581 |
| Combined | 1.2432 | 1.2386 | 1.2468 | 1.2405 | 1.2448 | 1.1229 |

The first four numbers are receipts divided by nominal opening need
over the same two resolutions. People are linked residents at the end
per initial resident. Smaller NLL indicates a higher assigned density on
the exact winning latent draws. These densities are only comparable
under the same latent variables, scaling and supports. The sampled
choices include full conditional allocations and active trade heads.
All four fits include imitation. The columns identify gradients entering
the shared features.

| Other controller | Food | People |
|---|---:|---:|
| Untrained common prior | 1.0269 | 1.1296 |
| Mean | 1.1320 | 1.1711 |
| Nearest | 1.2167 | 1.2487 |
| Ridge | 1.1720 | 1.2219 |
| Interaction ridge | 1.1794 | 1.2245 |
| Extra Trees | 1.2482 | 1.2722 |
| Native in original map slots | 1.2958 | 1.3172 |

The original menu could reach 1.3983 food if allowed the realized
outcomes of twelve attempts. See the [market participation audit](THREE_GRAPH_PARTICIPATION.md)
for the timing of eligibility in the original procedural decisions.

### What changed when both signals were added to imitation?

| Controller | Δ food | Δ people | Δ NLL | Continents Δ food | Pangaea Δ food | Archipelagos Δ food |
|---|---:|---:|---:|---:|---:|---:|
| Graph | +.0119 | +.0140 | −.0196 | −.0048 | −.0002 | +.0407 |
| Flat | +.0040 | −.0017 | −.0212 | −.0034 | +.0003 | +.0152 |
| Combined | −.0026 | −.0056 | −.0058 | −.0067 | +.0020 | −.0032 |

For the graph, both initializations gained food on average (+.0086
and +.0152). On two of the maps the mean fell. Only 47 openings
both improved the teacher NLL and returned more food in the game.
The corresponding counts were 59 and 53 for flat and combined.

The four conditions also isolate a particular failure of interpretation.
The contrast gradient **without** ordinary prediction reduced flat
receipts by .0099 and closing people by .0111. Adding the same gradient
**with** ordinary prediction increased receipts by .0055 and people by
.0064. One effect cannot stand in for the other. For the graph and
combined model the latter receipt changes were +.0054 and +.0020.
The size and even direction of the effect depend on the other signals.

The graph, flat and combined joint actors emitted the same canonical
order as their imitation counterparts in 37.1%, 30.4% and 40.4% of
paired draws respectively. The mean displaced employment fractions
were .102, .083 and .060. This comparison counts economic assignments
displaced by movement as well as changes between professions. Substantial
policy movement produced relatively small net changes in returns.

A useful next distinction is whether the extra loss can teach a marginal
value for a specific job. Two unrelated winning proposals can differ in
their crews, orders, claims, policies and prices at once. They give little
direct evidence about changing just one of these decisions.

## Reproduction

Use the [map and original actor checkpoints](THREE_GRAPH_PROPOSALS.md)
and a fresh `losses` subdirectory under the map workspace.
The [new measurements](../evidence/three-graph-elder/opportunity/actor-losses.npz)
contain both extra draws and held likelihoods. Rebuilding the
[tables](../evidence/three-graph-elder/opportunity/actor-losses.json)
uses the matched [original draws](../evidence/three-graph-elder/opportunity/proposals.npz).

```bash
for s in 73 79
do
  python -m "$tg.actor_losses" "$lab/live" fit --seed "$s"
done
python -m "$tg.actor_losses" "$lab/live" draft
for shape in Continents Pangaea Archipelagos
do
  python -m "$tg.actor_losses" "$lab/live" play --shape "$shape" --probe "$probe"
done
python -m "$tg.actor_loss_report" "$lab/live" --out "$out"
python -m pytest -q tests/test_actor_losses.py tests/test_proposal_probe.py
```
