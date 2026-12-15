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

## Results

An ordinary village traded after an automated handoff in situations
where the same player-zero orders did not. Restoring market access
mattered for volumes and some measures of production. It did little
to explain the native population advantage in these studies.

| Identical opening and comparator | Reserved slot | Ordinary slot |
|---|---:|---:|
| 464 synthetic towns, native deliveries | 0 | 89 on 72 openings |
| 5,568 complete orders in those towns, deliveries | 0 | 1,411 on 1,136 orders |
| 648 of those orders facing a food supplier, deliveries | 0 | 23 on 18 orders |
| 672 earlier two-town markets, native openings receiving goods | 0 | 82 |
| 19,022 earlier direct orders with a direct continuation, identical complete results across slots | 19,022 | 19,022 |
| 480 repeated native observations, periods receiving goods | 0 | 74 |
| Same repeated run, final people per town | 179.042 | 179.042 |
| 298 original procedural orders by player zero, total deliveries | 6 | 6 |
| 9 joint native starts, summed final population | 278,342 | 278,342 |

The towns had nine different kinds of supplier. All traded at least
once with the eligible slot. For direct demands facing a food supplier,
restoring market access did not change consumption or final people.
Other goods could affect them. For example, orders facing a light
housing supplier gained .0346 people per order on average. In the
earlier 672 markets, the 82 changes in the measured native outcomes
included both new purchases and changes in downstream production.
Another 11 full records differed only in the last bits of fish,
timber or extraction, at most $2.85\times10^{-14}$.

Player zero was the focal owner on 25 of the 560 original procedural
openings, including 11 of the 240 reserved for inspection. Its public
view agreed after remapping in all 25. Six direct orders differed in
at least one physical statistic by over $10^{-6}$. The number receiving
at least one delivery changed from three to four and food imports fell
by 2.10 units per order, averaged over the 298 orders. Equal aggregate
delivery counts hide a change of terms or recipients. This means
player remapping is a useful sensitivity test, not a guarantee of
an unchanged multi-owner game. The nine native joint checkpoints
matched on each reported measure, including 19 total trades and 15
new daughters across six turns. The totals sum dependent worlds
and ages. They are descriptive checks.

Use the [paired arrays](../evidence/three-graph-elder/opportunity/participation.npz),
[aggregates by good](../evidence/three-graph-elder/opportunity/participation.json)
and [both trajectories](../evidence/three-graph-elder/opportunity/participation.json.gz)
to reproduce the counts. The earlier market probes keep the original
checkpoints. The new trading towns use the ordinary slot for training
and evaluation. The procedural experiments preserve the original map
players. For any future performance comparison, record who is eligible
**when** a schedule clears. Distinguish a series of controlled trades
from a single intervention returned to native automation.

## Reproduction

Use the [original market data](THREE_GRAPH_OPPORTUNITY.md),
[turn histories](THREE_GRAPH_MARKET_AUDIT.md),
[procedural archive](THREE_GRAPH_LANDSCAPE.md),
[ordinary towns](THREE_GRAPH_UNION.md) and nine native [WEGO](THREE_GRAPH_WEGO.md)
trajectories. The original slot-zero pilot can be regenerated with
`--zero`. The replay build ID must match the one that created each
checkpoint. Raw compressed file hashes identify an acquisition.
Compression timestamps can change on a new collection.

```bash
tg=anthropocene_rl.three_graph
mkdir -p "$lab/union" "$lab/participation"
python -m "$tg.union_collect" "$lab/union" --probe "$probe" --zero
p="$lab/participation"
dotnet "$probe" --participation rolling 48 | gzip -2 > "$p/rolling.jsonl.gz"
for key in mix fusion frontier; do
    dotnet "$probe" --participation market 224 "$key" | gzip -2 > "$p/$key.jsonl.gz"
done
for key in Continents Pangaea Archipelagos; do
    dotnet "$probe" --wego-ordinary "$key" 6,21,51 > "$p/$key.jsonl"
done
python -m "$tg.participation_probe" "$p" maps --probe "$probe"
python -m "$tg.participation_probe" "$p" wego --probe "$probe"
python -m "$tg.participation_report" "$p" --out "$out"
python -m pytest -q tests/test_union_prices.py -k published_participation
```

## Husbandry and field checks

For the [extreme](THREE_GRAPH_HERD_FOOD.md) and
[intermediate](THREE_GRAPH_CROSSOVER.md) field panels we reassigned
the owner of the same economy to an ordinary player. Replay native
automation on every opening. Cycle one direct order at a time across
the 48 job and price combinations in each panel. The direct check
samples 2,048 of 98,304 direct branches **per panel**. Compare every
measured harvest, receipt, meal, stock and trade component at tolerance
$10^{-6}$.

| Panel and control | Trading at player zero | Trading at ordinary slot | Any outcome changed | Change in harvest excluding slaughter | Change in unmet meals |
|---|---:|---:|---:|---:|---:|
| Extreme, automatic | 0 | 420 | 420 | +0.05721 | 0 |
| Extreme, direct | 605 | 605 | 0 | 0 | 0 |
| Intermediate, automatic | 0 | 330 | 330 | +0.10025 | −0.00008 |
| Intermediate, direct | 564 | 564 | 0 | 0 | 0 |

Price comparisons between direct submissions remain useful. The
original planner had less access to the market. Use the ordinary
reference for claims about unrestricted play. On the intermediate
grid ordinary automation added 2.03 imports and paid 3.35 more units
on average. Its unmet food barely moved.

We also repeated the [longer comparison](THREE_GRAPH_HORIZONS.md)
on 32 starts. One rotating direct order per start and the matched
continuations agreed on both paths through day 2,184. Unrestricted
automation traded in three additional starts. It still beat the best
bid-averaged offered job for ending people and consumption in all 64
start and continuation comparisons. Its average people advantage was
0.0892 per initial resident at either slot. Market eligibility alone
cannot explain this gap.

[Tables](../evidence/three-graph-elder/opportunity/access.json) and
[paired measurements](../evidence/three-graph-elder/opportunity/access.npz)
are linked by digest to the three source archives.

```bash
mkdir -p "$lab/access"
for k in herd gradient horizon
do
  dotnet "$probe" --"$k"-ordinary 83 32 | gzip -2 > "$lab/access/$k.gz"
done
python -m anthropocene_rl.three_graph.trade_access "$lab/access" --out "$out"
```
