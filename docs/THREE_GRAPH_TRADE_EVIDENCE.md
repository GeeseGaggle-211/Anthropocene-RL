# Can past delivery distinguish a good exchange from a bad one?

## Motivation and protocol before collection

The [original eight-publication experiment](THREE_GRAPH_SUPPLIER_MEMORY.md)
left 85 of 88 strictly conflicting work and bid decisions with exactly
the same available histories. That design has little power to diagnose
memory. Test whether an early exchange that actually clears can make
later bid choices identifiable. Keep supplier terms hidden.

Use a new deterministic draw sequence with the same counts, held
industries, technologies, economic starts, two suppliers' strategies
and change dates. Generate the **same** inspection openings, schedules,
job indices and exploration keys twice. After exchange the buyer's
inventory, population and feasible programs can diverge. Check the
actual non-price tokens, price levels and opening queries on each
path. In the active trajectory
the Elder tests an open bid. On the quiet trajectory it abstains.
At each publication in both trajectories it still has the same eight
work families, the three prices for each and the native alternative
for measurement. Resolve every order through the unchanged two-turn
engine. The continuing path takes the prespecified decision. Receipts
come from actual exchanges. No world resets between dates, replacement
stock, free observations, hidden-price labels at inference or
forecast-dependent exploration.

Give the buyer 240 additional wood at initialization and offer at most
eight units above a reserve based on its opening stock at each open
quote. Changes in inventory before trade may increase actual payment.
Report the maximum and count above eight. The low quote is .20–.35, the high
quote 3.2–4.1. The partner asks .45–.70 or 1.55–1.95. These values
span the 1.33 wood per import threshold of the existing exchange
diagnostic. Earlier shipping, scarcity and native regularization of
the proposed curves can affect actual ratios. Use the realized
receipts to establish whether this creates informative decisions.
On half the starts pause active bids at publications 3–4 and 6–7
(one-based). Report the eighth publication separately. Some starts
change during a pause. Keep them and the cases without any exchange.
The probes do not condition on the hidden terms or change date.

Fit the same three encoders and controls on the active 73 and 79
sequences. Compare current, two-record and recurrent views, including
same-weight resets. Use the same weights on active and quiet 83
trajectories. Record loss against the three realized quotes for each
work choice, the fraction requiring a different quote between
supplier paths after ties, differences in complete public histories,
only old versus recent receipt differences and whether *both* bids
are optimal on those conflicting jobs. Track imports, payments,
coverage, closed bids, cumulative exchange and the cost of obtaining
evidence. Better ranking alone cannot pay for costly probing.
These are exogenous histories, with potentially different subsequent
inventories. No causal memory claim from an active versus quiet
comparison alone. No change to gameplay or the training reward.
The chosen good and lake presence co-vary by opening index outside
Fusion. Use within-start contrasts. Differences between the Food
and Cloth groups also include geography.

## Additional diagnostic after the active audit

Of 1,440 post-change matched job indices, 1,089 had incompatible
optimal quotes. Of these, 354 shared identical full public histories,
including the current query. Another 65 were in the older-receipt
stratum, with no difference between the last two explicit receipts.
All of the latter also differed in current public inputs. The new
experiment provides more conflicts, with a remaining identification
problem. Add two checks **before reading the trained predictions**.

1. Change only the older transaction inputs to the paired path's
   earlier amounts. Preserve the factual decision, including all
   bodies, reserves, current stock, public observation history,
   executed bid amounts, latest two event records and prices. Compute
   a parallel forward pass over that modified history for recurrent
   models. For a decision at publication $t$ only receipts already
   known before its last two receipts can move. No past branch
   supplies future information. Re-evaluate the original weights.
   Cross-check a direct replay of each prefix. For full-history
   simple predictors swap only the corresponding older entries in
   their input. The current and recent predictors and the graph's
   internal observation-only memory are negative controls. Compare
   action changes and native, factual bid regret. Explicitly count
   cases with unchanged older amounts and no possible change in
   prediction. Such a history need not be physically consistent.
   This is an input dependence test. It cannot establish the causal
   effect of obtaining a different price in a real economy.
2. Supply a cheap forecast of returning to an open market. Use the
   last realized purchase to estimate the net return on a bid most
   like the previous successful bid. Repeat it if the sign was
   favorable, otherwise abstain. Without such an event compare both
   fixed choices of opening high and waiting. Test two-event and full
   histories. Keep this persistence estimate separate from model
   training and the value of changes in farm tool production. A price
   can be stale, and a rejected quote gives no observed exchange ratio.

In addition to the complete results, report the difference between
the paired paths where work and price triples, including reserves,
stay identical. Complete public history and current equality are
recorded separately. Two-turn forks of 24 bids and the native baseline
do not represent 25 independent observations.

## What the histories contained

Use 64 fitting starts across 73 and 79 and 48 inspection starts
on 83. Each start has two supplier paths, one steady and one
changing. In each of the two exploration conditions that gives
768 publications and 19,200 native branches on inspection. The
buyer has no information from the current exchange at the instant
it submits a bid. The 96 first post-change decisions on the two
paths are excluded from the later comparisons.

On the active paths the script opened at six of the eight dates
on average. It obtained 5.05 deliveries per trajectory, 27.58 units
of the offered good for 32.93 wood. The last two figures average
across both goods. The quiet script traded nothing. There were
485 payments on the active path, 74 above eight, with a maximum of
19.76. Across all offered alternatives the maximum was 32.10.
The reserve set before production did not guarantee a cap at
settlement. A closed bid never paid. Under the illustrative net
measure of imports less .75 times wood spent, active exploration
gained 2.88 on average. It gained in 33 of 48 starts and lost in
15, averaging both paths within each start. Consumption rose by
14.54, unmet food fell by 3.31 and the final population was 1.375
higher on average. The rule chose the trajectory in advance.
The additional information and the acquired goods arrived together.

After the change there were 180 paired dates with at least one
previous opportunity to observe it, times eight work choices.
A conflict means no common optimal quote after allowing ties.

| Inspection subset | Paired jobs | Conflicts | Minimum loss with one common quote |
|---|---:|---:|---:|
| Active, all later jobs | 1,440 | 1,089 | .43455 |
| Active, same work, price terms and reserves | 440 | 354 | .42869 |
| Active, only older receipts differ in the tape | 88 | 65 | .51821 |
| Quiet, all later jobs | 1,440 | 1,122 | .45566 |

All 440 matched active jobs also had identical public histories
including the current state. The 440 jobs with **different older
receipts** form a separate subset, with no overlap. In the 88
older-only cases the last two events agreed but current states
differed too. These 88 cases came from only 11 starts. On quiet
paths all histories were identical between suppliers. The common
quote bound allows selecting the best shared quote in hindsight
at each pair. Any method that sees a difference may beat it.

## Did the models use what they could see?

For each job take the loss to the best of the three bids and average
the two paths. The diagnostic value is imports less .75 times wood
paid plus .25 times farm tools. Removing the tools term gave the
same overall bid losses to four decimals for current, latest-two
and recurrent heads on all three encoders. The table uses the dedicated
relative heads, averaging the two optimizer initializations.
“Both” requires an optimal choice on **each** side of the 1,089
active conflicts. The eighth date is the last publication.

| Bid selector | Active loss | Both | Eighth date loss | Quiet loss |
|---|---:|---:|---:|---:|
| Always close | .920 | 0% | .943 | .949 |
| Always high | .450 | 0% | .442 | .458 |
| Neighbors, full | .431 | 18.5% | .353 | .694 |
| Ridge, full | .450 | 0% | .442 | .458 |
| Interaction regression, full | .208 | 50.6% | .226 | .458 |
| Trees, full | .329 | 32.6% | .312 | .578 |
| Graph, current | .443 | 1.4% | .436 | .462 |
| Graph, latest two | .382 | 28.3% | .405 | .585 |
| Graph, recurrent | .407 | 26.2% | .438 | .626 |
| Graph, recurrent reset | .409 | 26.0% | .439 | .619 |
| Flat, current | .462 | .05% | .447 | .478 |
| Flat, latest two | .507 | 3.1% | .504 | .597 |
| Flat, recurrent | .470 | 2.3% | .466 | .541 |
| Flat, recurrent reset | .463 | 1.9% | .458 | .509 |
| Combined, current | .429 | 14.3% | .447 | .567 |
| Combined, latest two | .441 | 12.1% | .478 | .544 |
| Combined, recurrent | .436 | 6.7% | .459 | .517 |
| Combined, recurrent reset | .442 | 6.6% | .453 | .503 |

The graph's latest-two losses were .316 and .448 across the two
fits. Its mean hides a large difference in response. On recurrent
level heads the active losses were .386, .457 and .400 for graph,
flat and combined. Resetting or changing the readout can matter.
The controls with observation-only recurrence lost .450 and .456
on graph and combined. Every model had zero paired success on the
354 conflicts with identical public histories. Success elsewhere
combines actual response to previous prices with indirect clues
such as inventory changes.

### The older evidence test

The simple forecast repeats the bid closest to the latest observed
purchase if its realized net exchange was positive. Otherwise it
closes. With no purchase yet it starts high. A high default with
a two-event history lost .18978 overall. With all events it lost
.18378, compared with .20798 using all events and a closed default.
On the quiet paths the high default reduces to always high.

Change only the recorded amounts received and paid more than two
events ago. Leave current inputs, work choices and realized labels
in place. The table gives the change in **loss**, positive when
the false history hurts prediction. Count changed decisions on
individual paths among 2,880 later bid choices, averaged over fits.

| Predictor | Changed decisions | Increase in overall loss | Loss on 88 older-only comparisons | Increase on those 88 |
|---|---:|---:|---:|---:|
| Last purchase within two events | 0 | 0 | .51821 | 0 |
| Last purchase within full history | 232 | .09399 | .00355 | 1.48706 |
| Trees, full | 75 | .02970 | .3581 | .3637 |
| Graph, recurrent | 10.5 | .0004 | .6431 | 0 |
| Flat, recurrent | 2.5 | .0004 | .5810 | .0057 |
| Combined, recurrent | 10 | .0027 | .5768 | .0120 |

For the graph the individual counts were 21 and zero. They were
three and two for flat, 13 and seven for combined. All current,
recent and internal-only negative controls held fixed. The simple
forecast used past payment information that these fits mostly
ignored. Its large gain on the 88 cases coexists with a much smaller
advantage over the latest-two rule overall. Stale receipts and
active sampling costs matter. These results do not determine the
best memory architecture or the value of exploring for information.

## Reproduction

Use the same pinned native host as the [supplier memory test](THREE_GRAPH_SUPPLIER_MEMORY.md).
The two passes below use the same 22 fitted checkpoints.

```bash
p=artifacts/three_graph/opportunity
m=anthropocene_rl.three_graph
mkdir -p "$p/receipts" "$p/quiet"
for s in 73 79; do
    dotnet "$PROBE" --supplier-receipts "$s" 32 | gzip > "$p/receipts/$s.jsonl.gz"
done
for k in receipts quiet; do
    dotnet "$PROBE" "--supplier-$k" 83 48 | gzip > "$p/$k/83.jsonl.gz"
    python -m "$m.supplier_evidence" "$p/receipts" audit --kind "$k"
done
for s in 73 79; do
    python -m "$m.supplier_probe" "$p/receipts" --seed "$s"
done
for k in receipts quiet; do
    python -m "$m.supplier_evidence" "$p/receipts" score --kind "$k"
done
python -m "$m.supplier_evidence" "$p/receipts" publish
python -m pytest -q tests/test_supplier_evidence.py
```

The [report](../evidence/three-graph-elder/opportunity/supplier-evidence.json)
includes fit hashes, training curves and cumulative outcomes. The
[active](../evidence/three-graph-elder/opportunity/supplier-receipts.npz)
and [quiet](../evidence/three-graph-elder/opportunity/supplier-quiet.npz)
records preserve decisions and receipt substitutions for replay.
