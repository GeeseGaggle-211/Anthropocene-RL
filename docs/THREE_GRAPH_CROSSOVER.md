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
