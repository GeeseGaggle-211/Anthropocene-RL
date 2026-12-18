# Competition for builders and housing materials

## Trigger and scope

This exploratory check was specified **after** the eight scripted references in [the wider deployment test](EXPANDED_PLAY.md) had played all nine starts. The learned replays were still running. We have seen the 13-way outcomes and the original reference trajectories. No new work intervention below has run.

On the three late starts, repeating the existing `work` rule ended at 55.59 people per 100 versus 91.62 for continuity. Even on the first decision, the same 56 civic maintenance and 37 sanitation maintenance orders produced positive output on just **one row each**, down from 54 and 37. The total workforce by profession was unchanged. The average reported crowding mortality rate rose from 12.50 to 29.41 per 1,000 per year. Conversely, on the three early starts, combining staffing, inputs and work raised terminal population from 149.53 to 219.46.

What did the late villages give up when they ordered more work? One candidate is the quantity of housing material they attempted to manufacture. Another is competition from other requests or the order in which the jobs run. This experiment uses the existing scenarios, process and checks. It may diagnose an opportunity cost. It cannot select a new rule, change training, establish a preferred objective or justify a simulator change.

## Native constraints

* [The decision binder](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderDecision.cs#L139-L181) takes work ceilings and priority from the actor. [The order](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ProductionDemand.cs#L1044-L1054) records list position. [Workers and recipes](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ProductionDemand.cs#L1107-L1134) retain separate labor pools.
* [Civic and sanitation maintenance](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L361-L378) both consume housing material and use builders. Putting maintenance before the input may prevent same-decision production from supplying that input. Tool production and commitments can also intervene before ordinary [production](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/NeolithicProduction.cs#L1213-L1252).
* [Native ceilings](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderCapital.cs#L42-L56) constrain useful upkeep. Civic and sanitation coverage enter the [crowding and disease multipliers](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L793-L816). Observed demographic rates are downstream of multiple mechanisms.

## Comparisons fixed before the additional play

At every decision reconstruct continuity and the [broad work rule](../../../../src/anthropocene_rl/three_graph/transition_crafts.py#L71-L147) from that owner's public observation. Apply the following factors jointly to every owner. No policy uses a future receipt. No supplier fixtures, labels, updates or new model proposals enter this check.

1. For `HousingMaterial` alone, take the quantity and presence from continuity or from broad work.
2. Independently, for **all other work items**, take the quantities and presence from continuity or from broad work. Use their order in the broad list, which retains the prior items before the additions. Require all non-work fields including labor, extraction, policies and trade to be identical on that opening.
3. For each combination, preserve that sequence, stably move existing civic and sanitation maintenance to the front, or move existing housing material first followed by those two maintenance tasks. Preserve every other pair's relative order. Do not insert a missing work item during reordering.

Also run the three priority schedules on the full `all-three` rule, which separately changes staffing and material sourcing. Keep this comparison separate from the two quantity factors. Play all 15 rules on all nine map starts through six decisions. Preserve simultaneous choice and explicit labor. Require exact reproduction of the original `hold`, `work` and `all-three` paths with unchanged order. Record all refusals, completion, elapsed time and openings. Repeat the additional comparisons to verify deterministic replay.

Compare the first decision on the same opening and the sixth after each rule has responded to the states it reached. Report first-step outputs, shared builder use and maintenance request coverage, both overall and by zero versus positive opening housing-material balance for maintenance orders. Compare reported civic, sanitation and shelter coverage, clothing and crowding, excluding missing rates. Report both equal-start and pooled population, plus person-year welfare. Reordered rules can subsequently alter staffing, materials, population and which jobs even appear in continuity. The first decision is the clean comparison for a common state. Later outcomes measure repeating a policy. Promoting upkeep can change several allocations together.

### Before running

Independent review suggested one additional time control. Play `work` just once, then adaptive `hold` on every subsequent decision. Require the first step to match `work` exactly. This adds nine paths, giving **144** paths including references. Capture material stocks at both ends, requested and native ceilings, output, and builder and craftsperson intervals by good. Record when a nominal switch leaves an order unchanged.
