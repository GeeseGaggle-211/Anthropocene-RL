# What does moving a job forward cost?

## Protocol fixed after the supply diagnostic

The [supply experiment](THREE_GRAPH_SUPPLIES.md) exposed a failure of
out-of-distribution priority prediction. Its fit had **no competing
priority pairs**. On the inspection set a hand calculation using public
recipes did much better. Two explanations are plausible. The data may
never have demonstrated marginal competition, or the representation
may discard which job needs the same input. This is a new *diagnostic*
on the same generated histories with new orders. Earlier inspection of
the worlds precludes treating it as a blind replication.

Use the previous four procedural fit worlds and three inspection worlds.
Keep every sampled owner for which a producer can place a tool order
and at least two other distinct jobs. Include mobile and nonagricultural
owners when they meet these requirements. Choose one public goal per
owner. Give construction and the fishing and husbandry chains deliberate
coverage alongside ordinary production. Do not filter on available
stocks, known demand, hidden production ceilings or positive receipts.

For one unchanged crew, materials plan, prices, nonwork actions and
order book, move only the target. Compare leaving it at the back,
moving it ahead of competing jobs and putting it ahead of its own
inputs as well. Include both seemingly unrelated and resource-sharing
jobs. Vary the requested upstream supply. During fit, use one competitor.
During inspection include new support and order sizes and two competitors
where offered. Retain null effects, newly blocked jobs, negative effects,
other workers' production and any displaced output. The simulator remains
responsible for real input use, eligibility, caps and opportunity costs.
The Elder always chooses the workforce.

Compare the pooled representation on this paired training set with
the same representation plus a small shared encoder of each input of
the focal recipe. Derive those rows exclusively from public consumption,
output and eligible labor edges plus the proposed ordered action. Do
not estimate a hidden feasibility mask from receipts. Hold data, batch
order, eight passes, seeds 73 and 79, graph-only, flat and combined
backbones and absolute and opportunity losses fixed. Include ablations
of the ordered terms, simple statistical controls, the slow-changing
stock check and an idealized stock plus proposed upstream supply check.
Keep point forecasts separate from dedicated differences. Compare errors
on all pairs and on moves changing delivered fraction by over five
percentage points. Measure when the predicted improvement exceeds that
threshold, including false positives. Report whether the resulting
choice actually saves any lost output alongside changes in rival
production, food and trade. Treat repeated decisions in a world as
dependent observations. No selection, posttraining or policy change.

## Outcomes

Consider three positions for a project. **Back** puts it after supplies
and other projects. **Front** puts supplies first, then the project,
then competitors. **First** puts it before even its own upstream work.
Hold the rest of the draft constant within each comparison. Credit a
job for the fraction of its request delivered locally in that turn,
subtracting production for export and capping at one. The other
projects' score is their mean filled fraction. Grade predicted ties
by uniformly mixing the tied choices.

From 320 procedural training observations, 232 were eligible. They
supplied 2,784 programs. The 171 of 240 inspection observations
provided 4,617 programs, or 1,539 triples. There were 59 eligible
decisions from Continents and 56 each from Pangaea and Archipelagos.
Each decision changes the amount of upstream work and the competitors
across nine triples. The two-rival case was absent in fitting. The
same owner can appear at several ages. These are dependent alternatives.

| Priority change | Gain over 5 points | Loss over 5 points | No change | Mean gain | Mean other work lost |
|---|---:|---:|---:|---:|---:|
| Back to front | 443 | 0 | 1,080 | +18.08 | +14.46 |
| Front to first | 23 | 672 | 835 | −34.18 | −8.75 |
| Back to first | 191 | 487 | 842 | −16.10 | +5.71 |

All units in the last two columns are **percentage points of request
completion**. The zero category uses a tolerance of .000001 of the
request. Small effects are omitted from the counts. Moving ahead of
competitors usually does nothing. Moving ahead of an input can be
very expensive. The back-to-front gain averaged 14.75 points with one
rival and 24.75 points with two.

### Choosing an order

Each number is the loss in points compared with the best attainable
position of this job, except the last column, which measures how much
of the other projects' completion the selected position gives up
relative to the back. The oracle target completion was 70.35%.
Capital includes housing and civic, sanitation, kiln and canal
construction. There was only **one** canal objective and no weir
objective. The tools column covers eight Herding Tools and sixteen
Fishing Tools openings. The separate equipment slice in the archive
also includes Light Housing.

| Model or priority | All | Two rivals | Capital | Herd and fish tools | Archipelagos | Other work lost |
|---|---:|---:|---:|---:|---:|---:|
| Always back | 19.08 | 26.14 | 15.68 | 21.06 | 18.52 | 0 |
| Always front | 1.00 | 1.40 | 0 | 0 | 1.11 | 14.46 |
| Always first | 35.18 | 35.98 | 67.89 | 0 | 30.53 | 5.71 |
| Uniform or mean | 18.42 | 21.17 | 27.85 | 7.02 | 16.72 | 6.72 |
| Opening stock | 17.68 | 19.78 | 29.91 | 1.12 | 15.72 | 8.10 |
| Projected materials | 5.48 | 7.21 | 4.31 | 1.44 | 4.15 | 10.14 |
| Upstream only | 6.47 | 8.64 | 4.31 | 7.02 | 6.24 | 9.59 |
| Neighbors | 5.22 | 6.88 | 4.32 | 2.20 | 5.56 | 9.78 |
| Ridge or interaction ridge | 8.13 | 12.62 | 13.60 | 0 | 8.85 | 7.15 |
| Trees | .97 | 2.21 | .59 | 2.78 | 1.27 | 13.95 |
| Linked neighbors | 3.00 | 4.58 | 2.60 | 1.40 | 3.12 | 12.58 |
| Linked ridge or linked interaction | 3.13 | 5.35 | 2.03 | 0 | 3.28 | 12.13 |
| Linked trees | .55 | .86 | .41 | 0 | .84 | 14.27 |
| Graph, pooled cost | 10.24 | 14.59 | 14.13 | 4.16 | 10.28 | 5.62 |
| Flat, pooled cost | 8.32 | 12.81 | 13.59 | 1.37 | 9.24 | 6.62 |
| Combined, pooled cost | 8.58 | 13.14 | 13.99 | .11 | 9.23 | 6.69 |
| Graph, unordered cost | 11.37 | 14.60 | 15.00 | 2.46 | 11.34 | 5.40 |
| Flat, unordered cost | 8.14 | 12.67 | 13.51 | .34 | 9.10 | 6.86 |
| Combined, unordered cost | 8.46 | 12.96 | 13.85 | 1.14 | 9.44 | 6.60 |
| Graph, ordered absolute | .25 | .47 | 0 | 0 | .36 | 14.44 |
| Graph, ordered cost | .34 | .51 | 0 | 0 | .51 | 14.46 |
| Flat, ordered absolute | .45 | .67 | .39 | 0 | .39 | 14.18 |
| Flat, ordered cost | 1.10 | 1.78 | .64 | 0 | .75 | 13.69 |
| Combined, ordered absolute | .58 | .89 | .78 | 0 | .77 | 13.75 |
| Combined, ordered cost | 1.09 | 1.46 | 1.58 | 0 | 1.11 | 13.38 |

The added readout applies one 15-input network to each required
inventory, eligible profession or equipment row. It sees the
quantity required, opening balance, total uses and requested supply.
Four coordinates additionally describe how much was requested from
or promised to each input **before** this project. Removing those
four values leaves the other eleven and the original encoder intact.
The linked controls receive minima, means and maxima across these
same rows. The hand calculations are approximations to a material
check. They cannot determine the legal delivery.

All three absolute heads improved substantially with the ordered
features. Graph lost .37 and .13 at the two initializations, flat .11
and .79 and combined .21 and .95. Most of the benefit for this
particular menu can also be captured by always putting the project
immediately after the inputs. The strongest conclusion concerns the
value of tracking prior use and supply. This does not establish a
general advantage of the graph or of the dedicated outputs.

### Is the predicted advantage accurate?

On the move from back to front the graph ordered cost head got the
direction of all large effects correct. Every large effect was
positive. Its error averaged 22.2 points over all decisions and 40.8
on the 443 large effects. Always predicting zero costs 18.1 and 62.7
respectively. For classifying a gain over five points, area under the
ROC curve was .727 for graph, .782 for flat, .777 for combined, .832
for linked trees and .500 for a constant. The same models scored
.967, .975, .971 and .988 for the risk of losing over five points by
skipping prerequisites. These comparisons separate estimating the
size of scarcity from exploiting a good default ordering.

Advancing the goal displaced other production. The [displacement
study](THREE_GRAPH_DISPLACEMENT.md) changes the value attached to
each side of the same exchange and tests whether the forecast can
tell when a different priority becomes appropriate.

## Reproduction

Use the [map workflow](THREE_GRAPH_LANDSCAPE.md#reproduction) and its
variables. The [native trials and individual predictions](../evidence/three-graph-elder/opportunity/dependency.npz)
reproduce the [comparison](../evidence/three-graph-elder/opportunity/dependency.json).
No checkpoint or private records are needed for rescoring.

```bash
for s in 73 79 83
do
    for m in Continents Pangaea
    do
        python -m "$tg.dependency_collect" "$lab/live" "$s" "$m" --probe "$probe"
    done
done
python -m "$tg.dependency_collect" "$lab/live" 83 Archipelagos --probe "$probe"
for s in 73 79
do
    python -m "$tg.priority_probe" "$lab/live" --seed "$s"
done
python -m "$tg.priority_transfer" "$lab/live" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest tests/test_priority_transfer.py -k 'not displaced_work_archive'
```
