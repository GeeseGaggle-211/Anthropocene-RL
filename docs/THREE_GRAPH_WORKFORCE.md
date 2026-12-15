# Full-workforce pretraining

## Diagnostic protocol

One small supervised comparison using the current public view and the existing farm-transfer
fixtures. Keep 73/79 for fitting and 83 for evaluation. This revisits an inspected evaluation
panel. No arm selection or confirmation inference. Use graph-only, flat MLP and combined
scorers, one initialization (73), 160 AdamW steps each at 0.003 with batch size 12 and
norm clip 1. No reward, posttraining, policy gradient or PPO critic.

For each of three successive expert decisions, save the public view before calling the
automatic economy. Supervise labor shares, expansion conditional on farming, herd target
and breeding. Separately predict next-decision food, ending population, herd and cultivation
from a public view and an action. Use the direct expert request and three matched changes
(all operating, 10% herd care, and 10% care plus half the population expanding) as forecast
examples. These four labels never constrain the policy's choices. Do not feed expert orders
or simulator outcomes to the policy. Keep the actor and forecast readouts separate on a shared
encoder. Use a fresh state encoding at each step, including available public prior flows.

Evaluate (1) action imitation and forecast errors on common expert states, (2) three live
ten-year decisions from identical roots, with each model observing its own resulting world,
and (3) unrestricted automation versus an expert that replans each turn but sends only the
same labor and herd controls through the manual interface. Include a simple all-operating
control. Report cumulative food per starting resident, ending population, herd, intensity
and forecast error on each model's own requests. Keep the feedback descriptive.

## Results

The graph-only model fell below the all-operating control on food. The combined model
came closest to the expert in closed loop. The flat model had the smallest imitation and
forecast errors. These rankings disagree even before any posttraining.

| Control | Food per initial resident | Final residents | Final goats | Final intensity | Labor TV | Common food MAE | Own food MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native automation | 158.17 | 305.1 | 18.6 | .395 | | | |
| Replanned manual projection | 142.04 | 291.9 | 17.0 | .395 | | | |
| All operating | 125.56 | 274.5 | 23.6 | .382 | | | |
| Graph | 120.08 | 287.6 | 23.3 | .390 | .193 | 14.76 | 18.06 |
| Flat | 131.80 | 286.5 | 11.7 | .392 | .123 | 6.76 | 5.87 |
| Combined | 137.42 | 291.2 | 14.5 | .391 | .143 | 9.97 | 12.99 |

Each row averages 80 matched starts following the farm-transfer warmup. TV is half the L1
distance in role shares, separating operating and expanding farmers. Food errors are per
resident at the start of the respective decision. Common uses four actions at each of
240 expert states. Own uses 240 on-policy decisions per network. Food is a diagnostic
quantity and excludes other utilities. All manual paths assign the entire workforce.
The 14 role logits are masked then apportioned, with a fractional expansion order.

The projected expert and native traces match on recorded actions and outcomes for 80, 22
and 8 villages at decisions one through three respectively. The projection carries staff
counts, expansion, herd target and breeding. It omits activity-specific orders such as
craft and construction requests and published valuations. Matching on one step does
not establish full state parity. The result cannot assign the whole deficit to imitation
or identify which omitted control caused divergence.

[Summary](../evidence/three-graph-elder/workforce.json) ·
[Held traces](../evidence/three-graph-elder/workforce.jsonl) ·
[Native driver](../tools/CapitalProbe/WorkforceCases.cs) ·
[Training and scoring](../src/anthropocene_rl/three_graph/workforce_probe.py) ·
[Reproduction](THREE_GRAPH_TRADE.md#reproduction)
