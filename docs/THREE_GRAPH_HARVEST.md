# Accounting for every source of food

## Design before collection

An Elder can assign residents to gathering. It cannot independently
order an amount of terrestrial, lake or marine gathering. The
[resident claim allocator](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L676-L713)
first allocates land to farm and gathering inputs for production,
then tackles biological demand. It spreads the remaining gatherer
capacity over eligible sources. [Water type](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationEconomy.cs#L70-L74)
determines the gathering receipt. Active resident fishing, party
fishing, party hunting and incidental foraging have their own rules.
The generated maps also enable named, opportunistic and abstaining
hunter policies.

Revisit the [two-town panels](THREE_GRAPH_OPPORTUNITY.md) including
all markets, three levels of prices, variable plans and supplier
changes. Preserve every action and order. Recalculate the exact
same physical labels and additionally record native crop harvest,
land gathering, lake gathering, marine gathering, fish, products,
slaughter, hunting, forage, overflow, consumption and shortfall by
resolution. Require reconciliation with both native accounting and the
earlier outcomes before using the labels. Mobile parties are absent
from this two-town study. Keep their counters to detect drift.

Compare distinct measurements on identical proposals.

* The original local metric includes terrestrial output, managed
  animal products and active fish.
* The complete harvest before slaughter also includes passive aquatic
  food, hunting and separate incidental forage. Report each separately.
* Realized food receipts add meat and subtract overflow under
  [the engine's definition](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/GenerationalEconomy.cs#L1776-L1792).
  Imports and the physical cost of trade remain separate.
* Record actual food consumed, demand gaps and remaining animals.
  A higher immediate harvest can exhaust biological capital. No
  combined welfare target or RL return is being chosen.

Re-evaluate frozen prior decisions and retain all simpler baselines.
Use the same supervised schedule and common public inputs to compare
shared forecasts and relative opportunity heads across all three
architectures. Supervise aggregate quantities and trade in both fits.
Test the effect of also supervising the individual food sources.
Keep the same parameter shapes and examples, and measure whether
decomposition improves decisions on independent, irregular bundles.
Evaluate the cost of sitting out a bid or moving labor with a fixed
offer. These are additional diagnostics on the same underlying
histories, with no new confirmation set.
