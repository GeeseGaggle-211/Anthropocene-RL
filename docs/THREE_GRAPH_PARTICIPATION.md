# Does every strategy get to trade at settlement?

## Why run this check

The initial [mixed curriculum](THREE_GRAPH_UNION.md) pilot produced no
ordinary deliveries, even with deliberately high offers. The direct
engine reserves player zero for the human. This matters for the lag
between posting a price and being able to clear it. A controlled
settlement can post an offer on turn one, then be excluded from
ordinary exchange after returning to automation on turn two.

* [TurnPlanning.cs, lines 311–332](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnPlanning.cs#L311-L332)
  uses the controller roster when constructing the handshake.
* [Trade.cs, lines 658–660 and 912–925](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Trade.cs#L658-L660)
  excludes zero by default for ordinary goods. Livestock and pasture
  have separate settlement paths.
* [ElderDecision.cs, lines 68–106](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderDecision.cs#L68-L106)
  distinguishes a direct request from automated work. The same
  controller cannot submit an automatic economic order through
  the direct channel.

The diagnostic must preserve both the authority check and the game
rules. In an independent copy, assign the home society to the next
free ordinary player slot, retain the same society and camp, rebind
ownership and update contact owners. Leave zero vacant. Do not
override eligibility, write a price on behalf of native or force an
exchange. Compare both arms and state which one supplied training data.

## Audit plan

1. Collect both versions of the 464 mixed-curriculum town decisions
   with the **same requests** drawn using the same logical key. Use
   only the ordinary-slot version in the shared curriculum. Compare
   public observations and actual first and second settlements, plus
   the unrestricted native alternative. Preserve the pilot as a
   negative control. Examine all nine possible goods for wood.
2. Re-evaluate the previous inspection markets for both controller
   slots, including an automatic first and second step, and fixed
   direct orders under direct continuation. Confirm whether the
   delivered trade and the physical returns change. Trace any other
   slot-dependent outcomes. Repeat the native side of the changing
   market series to check whether excluding player zero explains
   the native baseline.
3. Audit the map decisions for focal owner zero and compare native
   simultaneous play with the reserved player reassigned. Count
   how many decisions and owners are directly implicated. Keep a
   comparison across controllers separate from a comparison among
   learned actions under one fixed controller. A different player
   identity can change native policy or other decisions beyond the
   trade check, especially in worlds with active parties.
4. Keep the simulation and learner rules unchanged. A production
   decision about whether slot eligibility should follow political
   status, UI use or economic authority belongs in simulator review.
   No checkpoint should be promoted on an incomparable market
   baseline.

## Extra controls for herd investment and physical time

The 672 two-town comparisons reproduced the direct alternative
results exactly across controller slots. The native side did change.
Extend the check to the [six-year study](THREE_GRAPH_HORIZONS.md),
the [full herd menu](THREE_GRAPH_HERD_FOOD.md) and the
[intermediate field experiment](THREE_GRAPH_CROSSOVER.md).

For every inspection state, reassign on a copy and run native.
Retain the automated six-year trajectory and both prescribed
continuations after an automated first turn. Also re-resolve one
direct proposal per state, chosen cyclically in a fixed order before
inspecting results. Demand public equality and replay the original
slot's measured physical outcomes from the existing source archives.
This includes 4,096 short decisions and 32 six-year openings. These are
checks on slot sensitivity. Sampling one direct proposal per decision
cannot prove equality for all direct programs.
