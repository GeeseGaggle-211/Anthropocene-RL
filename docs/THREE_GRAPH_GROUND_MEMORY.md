# What does the Elder learn by sending fishers?

## Protocol before measurement

The [matched technology comparison](THREE_GRAPH_TRANSFER.md) found
identical opening observations and outlooks over two very different
lakes. Before recommending a new observation, test how much the Elder
can learn from actually fishing. The direct host already returns its
own catch and labor by fishing site. Do receipts help once the new
inventory, occupations and demographic flows are also visible?

* Use independent native streams at 73 and 79 for supervised diagnostics
  and 83 for inspection. Fit on 256 initial states per stream, each with
  two possible prior staffing histories. Include a continuum of lake sizes,
  equipment, livestock, different land quality, seasonal lengths and
  shortages. Vary the initial presence of Dairying, Netmaking, installed
  weir capacity and Plough. Omit their four-way conjunction at initialization
  for fit. Allow actual learning and stock changes during play.
* Inspect 96 new starts, each paired over the small and large lake brackets
  of the technology test and both staffing histories. Include 48 starts
  initialized with all four capabilities. The low and high lake must
  have the same opening public observation. Alternate food and cloth
  markets. The supplier maintains or reverses pricing independently of
  the fishing decision. Record each schedule before play.
* Resolve an initial intervention at the same moderate bid. Keep the
  original small fishing crew or shift the larger farming contingent
  to fishing. Then use the same continuation rule for both. Carry the
  real changes forward, including lost output, equipment use, depletion,
  capital, births and practice. Do not hand the learner a free measurement.
  Every claimant receives only its own executed labor, covered effort,
  capital effort and actual food across the past two resolutions.
* Compare identical current decisions under five views. All see the
  current public observation and previous bid and delivery. Add the
  last fishing receipt, both fishing receipts, the alternative coarse
  capacity band alone or both plus that band. Bind feedback to the
  same public ground. Preserve the same feature vocabulary across
  treatments. No exact capacities, area labels, supplier schedules,
  intervention identifiers or future outcomes are inputs.
* At the follow-up resolve 24 legal alternatives, crossing four matched
  and four mixed allocations with the same three new bids. Repeat the
  native comparison. Score forecast and choice errors, including real
  production, net benefits of exchange, gains from up to three checks
  and changes in the best job. Measure prior plus subsequent production
  to expose the cost of exploration. Paired worlds share their opening
  and their latent random draws. A comparison of prior crews includes
  real physical effects in addition to information.
* Retain all three architectures, the original absolute and jointly
  trained contrasts, non-neural mean, nearest, linear and tree models
  and the previous explicit exposure ridge. Reuse the eight-pass
  schedule and paired initializations. No checkpoint selection. Compare
  frozen predictions after omitting or swapping owner fishing histories
  to distinguish the use of evidence from improvements due to refitting.
  Swaps are synthetic sensitivity checks only. They are never used in play.

These are short supervised tests. They do not represent a recurrent
policy rollout or the value of knowledge over a lifetime.

## Measured consequences of the prior choice

The [paired receipts](../evidence/three-graph-elder/opportunity/ground-history.npz)
cover 96 starts × two physical lakes × two prior crews. The evaluation
has 384 decisions with 9,216 complete follow-up proposals. Each prior
and follow-up program spans two resolutions. Production counts land,
animal products and fishing in the [same units](THREE_GRAPH_OPPORTUNITY.md#what-the-readouts-measure)
as the two-town experiments. Slaughter and trade stay separate.

The small crew's first receipt was identical on **85 of 96** lake pairs.
The larger crew's was identical on **7 of 96**. Asking for a small
sample may reveal little when both sites can support that much work.
The larger first commitment also changed later achievable output in
164 of 192 comparisons within a physical lake.

| Effect of larger crew | Low lake | High lake |
|---|---:|---:|
| Change in prior fishing food | +67.99 | +467.29 |
| Change in prior total production | +29.18 | +426.94 |
| Change in next best available production | −5.18 | −50.79 |
| Combined change at the two subsequent ceilings | +24.00 | +376.15 |
| Positive combined change | 75 / 96 | 95 / 96 |

The prior catch came at a cost in other production and later opportunity.
The larger crew generally paid even before credit for information. This
comparison cannot separate information value from physical extraction.
It also cannot establish sustainability over longer horizons.

## Staffing and market transfer

Each cell is mean local production lost to the best of eight proposals,
averaging the three bids within a crew before ranking. Lower is better.
Uniform loses 195.24. The ceiling is 832.78 and native averages 458.16
on this deliberately restricted production target. Each column uses a
separately fitted policy with the same supervised examples. The current
column already has ordinary stocks, current staffing, owned trade history
and the latest public flows.

| Estimator | Current | Last receipt | Both receipts | Band | Band and both |
|---|---:|---:|---:|---:|---:|
| Mean | 118.10 | 118.10 | 118.10 | 118.10 | 118.10 |
| Nearest | 55.64 | 53.28 | 46.64 | 53.65 | 46.95 |
| Ridge | 40.82 | 40.73 | 40.22 | 40.31 | 40.31 |
| Interaction ridge | 24.71 | 24.39 | 24.64 | 24.22 | 23.15 |
| Trees | 44.48 | 45.43 | 45.26 | 44.89 | 45.16 |
| Exposure ridge | 10.40 | 10.40 | 10.40 | 8.69 | 8.69 |
| Exposure with receipt products | 10.40 | 9.70 | 10.25 | 8.69 | 7.97 |
| Graph shared | 52.68 | 58.15 | 53.15 | 52.34 | 51.87 |
| Graph joint | 34.36 | 34.25 | 31.50 | 36.12 | 30.54 |
| Flat shared | 45.76 | 42.55 | 40.38 | 44.09 | 42.34 |
| Flat joint | 22.67 | 17.80 | 17.32 | 18.85 | 16.10 |
| Combined shared | 42.89 | 48.11 | 40.16 | 42.05 | 50.24 |
| Combined joint | 23.14 | 19.25 | 20.69 | 20.41 | 18.47 |

The exposure regression uses the same explicit resource and job products
as the skill study. Its extended form adds proposed fishing effort and
squared effort times observed catch, harvest worker-years, catch per
harvest worker-year with a .1 denominator floor and covered effort.
The [full history comparison](../evidence/three-graph-elder/opportunity/ground-history.json)
also includes separate detached readouts and each initialization.

| With both receipts | Low | High | All four initially | Other starts | Three checks | Bid loss after switch | Bid loss if stable |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph joint | 53.57 | 9.44 | 42.31 | 20.70 | 10.22 | 1.06 | .59 |
| Flat joint | 21.59 | 13.05 | 20.12 | 14.51 | 1.86 | .76 | .65 |
| Combined joint | 27.64 | 13.73 | 24.87 | 16.50 | 2.72 | 1.04 | .81 |
| Exposure with receipt products | 17.84 | 2.65 | 9.32 | 11.17 | 2.02 | .76 | .46 |
| Interaction ridge | 41.04 | 8.25 | 28.30 | 20.98 | 3.00 | .33 | .46 |

Three checks allow evaluation of the three nominated crews. Bid loss
holds a crew fixed and compares import value minus .75 per wood paid
plus .25 per FarmTool. Uniform bid selection loses 1.264. The switch
schedule was independent of the prior crew. These are comparisons of
subsets with different towns. The [supplier twins](THREE_GRAPH_OPPORTUNITY.md)
provide the matched test of hidden counterparty behavior.

## Does a frozen model use the receipt?

Swap the two receipts between the low and high versions of the same
town with the same prior staffing intervention. Keep current state,
trade history, proposals, realized targets and network weights fixed.
The graph joint recommendation changed in 0 of 384 decisions for
initialization 73 and 4 of 384 for 79. The flat joint fractions were
16.7% and 12.0%, and combined 9.6% and 7.8%. Average production loss
from the swap was −.11, +11.91 and +6.48 respectively. The extended
ridge changed 23% and lost 12.02. Swapping produces inconsistent
records, so this measures sensitivity. In particular the graph's modest
improvement when refitting with history is weak evidence of reliance
on the catch itself.

Preserve the two distinct time intervals and site identity in an
observation cache. Evaluate the use of owned records before proposing
sharper free forecasts. No neural state was carried between these
decisions. A policy could also remember unobserved effort or competing
requests that these fixed records omit.

## Reproduction

Use the [common setup](THREE_GRAPH_OPPORTUNITY.md#reproduction). The
[collector](../tools/CapitalProbe/GroundTrials.cs) checks receipt and
market reconciliation at the second decision. The [adapter](../src/anthropocene_rl/three_graph/ground_probe.py)
checks the player, settlement and tile binding before constructing
any history feature.

```bash
mkdir -p "$lab/grounds"
for s in 73 79 83
do
    n=256
    if [ "$s" = 83 ]
    then
        n=96
    fi
    dotnet "$probe" --grounds "$s" "$n" > "$lab/grounds/$s.jsonl"
done
for s in 73 79
do
    python -m "$tg.ground_probe" "$lab/grounds" --seed "$s"
done
python -m "$tg.ground_report" controls "$lab/grounds"
python -m "$tg.ground_report" report "$lab/grounds" --out "$out"
RUN_GROUND_REPLAY=1 ANTHROPOCENE_CAPITAL_PROBE="$probe" \
    python -m pytest tests/test_ground_probe.py
```
