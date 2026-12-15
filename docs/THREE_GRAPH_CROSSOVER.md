# Can the Elder locate the crossover between crops and livestock?

## Protocol before collecting the intermediate cases

On the [extreme paired fields](THREE_GRAPH_HERD_FOOD.md) the graph
with species traits often reversed its decision appropriately.
It also switched on 62% of the decisive pairs where the better job
stayed the same. The two extremes can reward recognizing a visible
band and switching regardless of the herd, pasture and available
fishing. Inspect the failure without updating any model.

Use a separate draw sequence of 32 new economic openings within the
same 83 map fixture. Keep the game's reference intensity of .4.
Use eight agricultural potential levels 20, 50, 90, 130, 180, 240,
330 and 490. Place 5% of that quantity as edible food. For each use
nonfarm pasture at 20 or 620, with no gathering stock. These are fixture
parameters. Neither physical maximum enters the Elder's inputs.
Keep two animal types per opening drawn from a balanced schedule of
the same six species and two mixtures, Dairying on and off, a fixed
standing supplier, three bids per program and 16 programs as before.
Vary equipment, fishing opportunity and existing infrastructure across
starts. Reconcile complete harvest, receipts and trade with the engine.

The public interface [bands the edible stock in absolute units](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Agents.cs#L84-L92)
and bands the available biomass relative to its local potential.
Six of the field levels lie in the same edible band. Other signals,
especially observable productivity, can still distinguish cases.
Measure equality on the **entire public observation and actual offers**.
For each resulting equivalence class compare the best single choice
with an oracle that knows which physical branch it faces. Enforce one
prediction across equal inputs. Report this limit and total and
avoidable loss separately. It applies to memoryless policies given
the recorded opening, action menu and evaluation distribution.

Compare all three frozen herd encoders and all three frozen market
encoders, with the original input conditions, ordinary and relative
heads and simple controls. No new fitted neural weights. Include
a simple public rule for the focal contrast between distant herding
and farming. Prefer farming when the mean edible band on visible
cultivated fields is at least 2, otherwise prefer herding. Include
the reverse policy, the two constant policies and a tie. Check these
same rules on the earlier extreme fields for context. Test the cost
of choices when the true margin is close and when neighboring levels
on this grid change the preferred role. Count both hits and false
reversals with a minimum one-food physical difference on each side.
Check sensitivity to requiring at least one predicted food unit on
both sides as well. Do not assume a monotone physical response.

Evaluate the wider menu as well, including gathering, fishing, field
expansion, pasture claims, livestock purchases and sales, breeding,
traction, trade and irregular programs. Average across the three bids
for choosing a job. Separately ask how well the frozen models select
a price given a program. Maintain native automation as a separate
feasible set. These simulated alternatives within 32 starts share
a map, rules and the same generator. The comparison is a mechanism
test and cannot determine readiness.

## What changed on the finer grid

The [archived measurements](../evidence/three-graph-elder/opportunity/crossover.json)
cover 2,048 physical states from 32 starts, 98,304 direct branches and
2,048 unrestricted native branches. Herding away from home lost its
advantage over farming as fields improved in 184 of 1,610 decisive
adjacent comparisons from 27 starts. All 184 switches ran in that
direction. Another 1,426 retained their preferred job. Excluding the
182 near ties from these rates avoids crediting an arbitrarily tiny
sign change. We retain all states for food loss. We observed **no**
decisive switches across the two pasture levels on this intermediate
grid. The [earlier extremes](THREE_GRAPH_HERD_FOOD.md) remain essential
for measuring pasture responses.

Average distant-herd advantage was +20.17 at potential 240 and −36.45 at
330. Both had the same edible band. At 240, production averaged 732.1
for farming, 752.3 for herding away, 798.3 for fishing and 774.1 for
gathering. Even a correct binary decision can sacrifice a better
alternative.

| Frozen predictions or rule | Binary loss | Correct switch | Both margins >1 and correct | False switch | 16-way loss | Bid loss |
|---|---:|---:|---:|---:|---:|---:|
| Always farm | 29.32 | 0% | 0% | 0% | — | — |
| Always herd away | 22.57 | 0% | 0% | 0% | — | — |
| Edible band threshold | 7.23 | 29.3% | 0% | 13.3% | — | — |
| Herd mean | 27.01 | 0% | 0% | 0% | 106.62 | 0.23 |
| Herd nearest | 20.65 | 2.2% | 2.2% | 5.8% | 55.78 | 1.12 |
| Herd ridge | 24.04 | 0% | 0% | 0% | 96.96 | 0.23 |
| Herd interactions | 20.79 | 9.8% | 7.6% | 9.8% | 61.66 | 0.23 |
| Herd trees | 5.78 | 28.3% | 27.2% | 11.4% | 21.07 | 1.17 |
| Herd graph, traits, shared | 24.76 | 0% | 0% | 0% | 104.19 | 0.53 |
| Herd graph, traits, relative | 8.81 | 4.9% | 4.3% | 10.3% | 25.75 | 0.61 |
| Herd flat, traits, shared | 14.93 | 4.9% | 4.3% | 7.1% | 56.86 | 1.21 |
| Herd flat, traits, relative | 5.90 | 13.6% | 13.0% | 8.0% | 28.63 | 0.71 |
| Herd combined, traits, shared | 19.67 | 6.0% | 3.3% | 2.2% | 86.04 | 0.52 |
| Herd combined, traits, relative | 4.84 | 15.8% | 13.6% | 10.2% | 25.49 | 0.65 |
| Market trees | 3.27 | 40.2% | 39.1% | 11.5% | 17.25 | 1.65 |
| Market flat, aggregate, shared | 6.09 | 32.1% | 29.9% | 10.4% | 52.86 | 1.84 |
| Market graph, source sum, relative | 8.36 | 16.3% | 14.1% | 7.6% | 28.31 | 1.02 |
| Market flat, source sum, relative | 8.89 | 19.0% | 16.8% | 7.3% | 47.75 | 2.38 |
| Market combined, source sum, relative | 3.58 | 29.3% | 27.2% | 9.1% | 52.51 | 2.24 |

Binary and 16-way loss measure foregone gross food excluding slaughter
over two turns. The binary comparison splits predicted ties equally.
The wider menu uses the first maximum after averaging three quotes per
job. Bid loss is measured separately within each job in units of
imports plus 0.25 times FarmTools produced less 0.75 times payment.
The detection threshold in the fourth column applies to both
**predicted** margins. The edible rule predicts ±1 by convention.
Herd forecasts were originally trained on the narrower local food
measure. Market models had different openings, objectives and coverage.
Within each group neural rows average the two fits. Comparing groups
cannot isolate a change of architecture.

With the public inputs and offers held exactly equal, the empirical
minimum loss is 0.005 for the pair and 0.083 for the wider menu. The
best of the 16 bid-averaged alternatives supplied 675.94 on average.
Automation averaged 519.65 and exceeded the menu in 217 cases.
Automation also averaged 614.45 in slaughter and 1.305 unmet food.
Market trees averaged 3.192 unmet food. Lower harvest loss does not
imply better nutrition. The [ownership check](THREE_GRAPH_PARTICIPATION.md#husbandry-and-field-checks)
also qualifies comparisons with the initial native reference.

## Reproduction

Use the [herd](THREE_GRAPH_HERDS.md) and [market](THREE_GRAPH_HARVEST.md)
fits and the two-turn [accounting archive](THREE_GRAPH_HERD_FOOD.md).
Report commands create new archives in an empty destination containing
the specified reference inputs. Use a scratch copy to recompute.

```bash
mkdir -p "$lab/gradient"
dotnet "$probe" --herd-gradient 83 32 | gzip -2 > "$lab/gradient/83.jsonl.gz"
for source in market herd
do
  python -m anthropocene_rl.three_graph.gradient_probe "$lab/gradient" "$source"
done
python -m anthropocene_rl.three_graph.gradient_report "$lab/gradient" --out "$out"
python -m anthropocene_rl.three_graph.field_visibility "$lab/gradient" --out "$out"
```

The [numeric archive](../evidence/three-graph-elder/opportunity/crossover.npz)
keeps one prediction per unique query and the full physical multiplicities.
The [feature isolation test](THREE_GRAPH_FIELD_FORECAST.md) dissects the
missed switches further.
