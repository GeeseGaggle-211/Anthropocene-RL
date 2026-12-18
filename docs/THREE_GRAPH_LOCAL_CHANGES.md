# Does practicing small changes help the Elder know when to change jobs?

## Protocol before further native collection

The [field pairs](THREE_GRAPH_FIELD_FORECAST.md) differed in productive
potential by a factor of about 27.4. In the [redistribution
test](THREE_GRAPH_UNEVEN_FIELDS.md) many more transitions were close.
A learner may react to extreme differences while missing the point
at which a new worker would produce more from a herd than from a farm.

Use only streams 73 and 79 for supervision. Keep the original public
information and the two measured outcomes for each matched case.
Add two more labeled states in the same world, preserving all the
original actions, farmers, tools, prices, weather at the opening,
animals, technology, intensity, nonfarm grass and other endowments.
Only initial field potential and its associated edible stock change.

For potential $F$ write $u=\log(F)/\log(750)$. The original far partner
toggles the half interval containing $u$. For the new partner, toggle
the last bit of $\lfloor 16u\rfloor$ within its adjacent pair of bins.
Use a multiplier of $750^{1/16}$ or its reciprocal. Make that same
change to the far partner. This yields four observations and two
ways to pair them. The logarithmic distribution is preserved in
expectation, with no adaptive choice of where to sample. Use the
original slot for fitting, where manual orders and all three price
choices remain enabled. See the [participation check](THREE_GRAPH_PARTICIPATION.md#husbandry-and-field-checks).

### Isolate the effect of the training examples

Keep the entire four-state group together in every update. Compare
the **same labels**, minibatches and estimator sizes on every arm.
Preserve supervision on levels and returns relative to the other
orders in the opening. Use a third loss for one of the following.

* Omit the extra signal as a control.
* Supervise changes in every relative return across far partners.
* Use exactly the same differences across near partners.
* Focus the extra supervision on the two-turn non-slaughter harvest
  advantage of herding over farming. Include the original joint
  change of role and destination and the two fixed destinations,
  averaged over the three prices. Compare this additional loss on
  far versus near pairs.

Normalize the extra terms from fitting examples only. Use the
same scale across matching interventions for each comparison of
near and far, and report how many switches the pairings contain.
Preserve eight passes and the original number of optimizer updates
per pass. All treatments use the same four-state coverage. Any
difference from the earlier two-state fits can reflect coverage
and batch size together.

Use graph, flat and combined frozen representations, with the
visible field counts and staffing products. Run each with and without
the native public outlook. Retain simple predictors, the literal
projection, always farming, always herding and the edible-band rule.
Include the earlier frozen two-state fits on the same test cases.

### Three inspection grids

Score the original broad grid, the 16 redistribution starts and 16
additional starts from stream 83 after 27,687,427 draws. The latter
repeat the redistribution protocol including trade access for all
controllers. This is a further check on the same generator. The
extra starts and earlier inspections are diagnostic only. None of
these comparisons can tune a treatment or select a policy.

Report two-job harvest foregone, correct signs on both sides of
a switch, false reversals, and corresponding results requiring
predicted gaps above one. Use the same one-unit threshold for
actual switches as before. Include full 16-way menu and bid losses
and measured harvest, missing food, animals and consumption. Check
the influence of layout and start. Preserve counts of informative
pairs and both optimizer initializations.

## Which changes can a public actor distinguish?

The comparison holds all four training states fixed. Their 3,072
physical instances across 128 fitting starts yield **2,244 distinct
public inputs**. The identifier covers the observation, good, public
history and tokens of all submissions. The archive separately checks
that all 48 public projections agree when the identifiers match.
The [observation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L155-L169)
exposes land in bands. Two patches can support different harvests
inside one band. Neither a better decoder nor a different encoder can
reliably distinguish two identical public cases with identical memory.

Each row below contains 1,536 paired contrasts. The first compares
remote herding to local farming. The other two hold the destination
constant. The last column is the root mean square of the change in
herding advantage in units of harvest.

| Comparison | Spacing | Publicly identical | Active | Switches | Hidden switches | Distinguishable switches | Starts with switches | RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Change job and destination | Far | 0 | 1,266 | 267 | 0 | 267 | 38 | 35.68 |
| Change job and destination | Near | 828 | 1,301 | 62 | 18 | 44 | 21 | 19.78 |
| Stay home | Far | 0 | 1,280 | 192 | 0 | 192 | 21 | 38.20 |
| Stay home | Near | 828 | 1,302 | 40 | 2 | 38 | 8 | 17.78 |
| Stay away | Far | 0 | 1,280 | 192 | 0 | 192 | 21 | 38.20 |
| Stay away | Near | 828 | 1,302 | 40 | 2 | 38 | 8 | 17.78 |

Counting switches alone can overstate the cost of insufficient
visibility. Let $d_1,d_2$ denote signed harvest advantages on the
two sides. On each hidden material switch any common deterministic
choice loses at least $\min(|d_1|, |d_2|)$ summed over both sides.
Dividing the sum of those losses by 3,072 gives a lower bound of
.0227 harvest units per state for the joint change, and .0010
for either fixed destination. This is a bound on the fitting
examples. The inspections have their own information limits.

The two fixed-destination contrasts are nearly duplicates. Together
they supply two of three terms in the focused loss. Training
standardizes differences using one pooled scale for both distances.
The nearby pairs therefore contain fewer switches, smaller changes
and many pairs for which a deterministic predictor cannot change its
answer. Near versus far tests all of these properties together.
An improvement would not identify distance alone as its cause.
Individual programs are still supervised even when a pair matches.

## Do close pairs lead to better decisions?

The choice of **what to compare** mattered more here than how
close the examples were. On the two redistribution panels, giving
the learner a change in *all* relative outcomes between far partners
improved on omitting that signal in 21 of 24 matched comparisons.
Replacing those far partners with close ones helped in only five.
For the more narrowly focused job loss, close partners improved on
far ones in 23 of 24 comparisons. Yet that close job loss beat
omitting the extra signal in just three.

These are paired comparisons of two-job harvest loss, counting
each panel, architecture, visibility condition and initialization
once. The cases share crops, endowments, training streams and often
the same labels. Two panels, two visibility conditions and two
initializations give eight comparisons per architecture. Treat
the counts as a stability check.

### How often should the Elder switch?

Each adjacent increase of initial field potential gives one
comparison for a fixed opening, layout and intervention. Compare
farming at home against herding away, after averaging over the bids.
Require the better option to lead by **more than one unit of harvest**
at both ends. In every observed reversal herding became less
attractive as the field became more productive. A hidden reversal
has identical public inputs on both sides.

| Panel | Starts | States | Distinct public inputs | Adjacent | Active | Same winner | Reversals | Starts with reversal | Hidden |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Broad range | 32 | 2,048 | 872 | 1,792 | 1,610 | 1,426 | 184 | 27 | 6 |
| First redistribution | 16 | 576 | 572 | 384 | 357 | 273 | 84 | 10 | 0 |
| Second redistribution | 16 | 576 | 572 | 384 | 363 | 249 | 114 | 13 | 3 |

The next table gives two-turn harvest excluding slaughter missed
per state, and the percentage of the reversals above on which both
choices are right. Use all states for loss. Split predicted ties
equally in the loss. A tie cannot earn a correct reversal.
B, R1 and R2 refer to the three panels in order. Use the field and
staffing ledger unless otherwise indicated. All alternative
estimators here receive identical menus.

* **Original pairs** restores the two-state fits. Previously
  published scores and bids on B and R1 are checked at replay.
* **No pairs** fits four states, with level and relative supervision
  within each state. **All** also supervises changes in relative
  outcomes. **Jobs** instead adds just the three matched job
  advantages. Far and near compare the same four states.
* The edible band rule chooses the herd below band two. The two
  direct food estimates use the public food midpoint or the sum of
  its component projections. The newly fitted statistical controls
  use all four states.

| Comparison | Miss B | Miss R1 | Miss R2 | Both B % | Both R1 % | Both R2 % |
|---|---:|---:|---:|---:|---:|---:|
| Always farm | 29.32 | 39.55 | 35.16 | 0.00 | 0.00 | 0.00 |
| Always herd away | 22.57 | 14.20 | 9.70 | 0.00 | 0.00 | 0.00 |
| Equal odds | 25.94 | 26.88 | 22.43 | 0.00 | 0.00 | 0.00 |
| Edible band | 7.23 | 14.20 | 9.70 | 29.35 | 0.00 | 0.00 |
| Food midpoint | 15.43 | 17.50 | 14.67 | 0.00 | 0.00 | 0.00 |
| Sum components | 15.28 | 9.81 | 9.14 | 9.78 | 0.00 | 0.00 |
| Mean | 27.01 | 26.88 | 22.88 | 0.00 | 0.00 | 0.00 |
| Neighbor | 8.63 | 11.85 | 11.11 | 28.26 | 1.19 | 7.89 |
| Ridge | 10.70 | 38.12 | 34.05 | 3.26 | 0.00 | 0.00 |
| Interaction | 5.58 | 15.05 | 13.00 | 26.09 | 10.71 | 5.26 |
| Trees | 4.87 | 4.72 | 6.49 | 28.26 | 8.33 | 8.77 |
| Trees and outlook | 3.32 | 4.40 | 7.02 | 31.52 | 14.29 | 7.02 |
| Graph original pairs | 1.77 | 4.68 | 6.91 | 38.04 | 5.95 | 2.63 |
| Flat original pairs | 2.77 | 11.01 | 11.80 | 34.78 | 5.36 | 5.70 |
| Combined original pairs | 2.64 | 11.24 | 13.48 | 33.70 | 4.76 | 8.33 |
| Graph no pairs | 2.11 | 5.01 | 7.13 | 33.15 | 6.55 | 6.58 |
| Flat no pairs | 3.33 | 14.24 | 14.42 | 28.80 | 9.52 | 10.53 |
| Combined no pairs | 3.92 | 10.76 | 13.63 | 32.61 | 5.95 | 7.46 |
| Graph all far | 3.03 | 4.10 | 5.77 | 40.76 | 12.50 | 17.11 |
| Flat all far | 2.60 | 9.35 | 11.22 | 34.78 | 4.76 | 7.46 |
| Combined all far | 2.89 | 8.73 | 11.93 | 31.52 | 5.36 | 5.26 |
| Graph all near | 2.14 | 5.88 | 7.09 | 38.04 | 12.50 | 15.35 |
| Flat all near | 3.00 | 13.79 | 14.52 | 33.70 | 11.31 | 8.77 |
| Combined all near | 2.74 | 10.44 | 13.90 | 35.33 | 4.76 | 7.89 |
| Graph jobs far | 5.19 | 28.68 | 22.18 | 41.30 | 12.50 | 5.70 |
| Flat jobs far | 7.23 | 28.79 | 22.13 | 29.89 | 10.12 | 11.84 |
| Combined jobs far | 6.80 | 23.12 | 23.22 | 36.41 | 8.33 | 9.65 |
| Graph jobs near | 3.68 | 14.57 | 12.97 | 37.50 | 16.07 | 16.23 |
| Flat jobs near | 6.31 | 12.10 | 11.58 | 23.37 | 12.50 | 14.47 |
| Combined jobs near | 5.13 | 17.89 | 17.04 | 33.70 | 10.71 | 4.82 |

### Second redistribution in detail

The graph estimated the narrow tradeoff well compared with the
other two neural estimators when all far changes were supervised.
Its two harvest losses were 5.99 and 5.54, compared with 9.39 and
13.06 for flat, 13.95 and 9.92 for combined, and 6.49 for the
tree control. Yet the graph identified only 17.11% of reversals.
The first redistribution gave graph losses of 4.11 and 4.10.
Using all close changes instead improved graph on six of the 16
first redistribution starts and worsened it on eight. In the second
panel the counts were seven and eight. Differences of at most
.000001 count as ties.

In this table Far and Near use all relative changes unless marked
Jobs. Large requires both predicted margins to exceed one in
absolute size. False is the percentage of 249 stable comparisons
with an unnecessary switch. The two right columns repeat the loss
test holding the destination constant for both assignments.
Outlook supplies the native projection in addition to the ledger.

| Estimator | Missed | Both % | Both large % | False % | False large % | Both home, missed | Both away, missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph far | 5.77 | 17.11 | 15.35 | 6.83 | 6.02 | 5.88 | 5.42 |
| Flat far | 11.22 | 7.46 | 4.82 | 9.04 | 7.63 | 12.25 | 11.94 |
| Combined far | 11.93 | 5.26 | 4.39 | 12.65 | 11.24 | 15.34 | 12.91 |
| Graph near | 7.09 | 15.35 | 14.91 | 13.05 | 11.04 | 9.45 | 6.83 |
| Flat near | 14.52 | 8.77 | 6.58 | 10.84 | 9.04 | 16.42 | 13.17 |
| Combined near | 13.90 | 7.89 | 5.70 | 9.24 | 7.63 | 16.43 | 14.03 |
| Graph + outlook far | 7.97 | 6.58 | 5.70 | 11.24 | 10.44 | 10.24 | 7.40 |
| Flat + outlook far | 11.41 | 10.53 | 8.33 | 9.84 | 8.63 | 13.01 | 11.11 |
| Combined + outlook far | 10.33 | 10.96 | 9.21 | 10.44 | 9.84 | 13.02 | 10.29 |
| Graph + outlook near | 8.53 | 8.33 | 6.58 | 13.65 | 11.04 | 9.76 | 7.91 |
| Flat + outlook near | 10.73 | 8.77 | 7.89 | 11.45 | 9.64 | 12.13 | 11.09 |
| Combined + outlook near | 12.36 | 10.96 | 10.09 | 10.84 | 9.84 | 15.30 | 12.67 |
| Graph jobs near | 12.97 | 16.23 | 14.47 | 19.68 | 17.07 | 14.31 | 9.59 |
| Flat jobs near | 11.58 | 14.47 | 14.04 | 9.04 | 7.83 | 12.84 | 12.11 |
| Combined jobs near | 17.04 | 4.82 | 4.39 | 14.26 | 12.45 | 17.69 | 16.90 |
| Trees | 6.49 | 8.77 | 7.02 | 8.43 | 6.83 | 6.08 | 6.17 |
| Trees and outlook | 7.02 | 7.02 | 5.26 | 6.02 | 4.42 | 6.81 | 6.63 |

The uniform, concentrated and reversed layouts had 36, 48 and
30 reversals. Graph with all far changes missed 5.48, 7.31 and
4.51 harvest units, respectively. Trees with the same ledger missed
7.03, 8.52 and 3.92. Layout and the type of available choice
affect the ordering of the comparators.

## From the two jobs to the whole offer

Now choose among 16 programs, averaging the three bids for each.
For price selection, score the opportunity cost of choosing a bid
for **each** program separately. The experimental score is receipts
plus a quarter of farm tools less three quarters of payments, as
in the [earlier study](THREE_GRAPH_CROSSOVER.md). Lower losses are
better in all six columns. Under a uniform draw, harvest losses were
91.41, 162.58 and 93.09, and bid losses 1.26, 1.07 and 1.19.
Neural rows give means of losses scored before pooling the starts.

| Method | Miss B | Miss R1 | Miss R2 | Bid B | Bid R1 | Bid R2 |
|---|---:|---:|---:|---:|---:|---:|
| Graph no pairs | 34.10 | 71.84 | 51.15 | 1.09 | 1.08 | 0.92 |
| Flat no pairs | 25.50 | 58.68 | 52.40 | 1.74 | 1.64 | 1.26 |
| Combined no pairs | 21.54 | 46.30 | 36.19 | 1.21 | 1.54 | 0.89 |
| Graph far | 33.88 | 78.25 | 51.71 | 1.13 | 0.61 | 1.35 |
| Flat far | 24.74 | 43.41 | 41.45 | 1.50 | 1.04 | 1.24 |
| Combined far | 22.11 | 46.37 | 35.70 | 0.96 | 0.75 | 1.03 |
| Graph near | 32.47 | 72.21 | 50.80 | 0.71 | 0.50 | 1.04 |
| Flat near | 23.21 | 69.85 | 56.06 | 1.58 | 1.10 | 1.52 |
| Combined near | 21.41 | 37.52 | 36.59 | 0.95 | 0.99 | 0.92 |
| Graph + outlook far | 30.75 | 89.92 | 43.26 | 1.19 | 1.00 | 1.32 |
| Flat + outlook far | 22.24 | 64.00 | 26.60 | 1.48 | 1.14 | 1.37 |
| Combined + outlook far | 24.94 | 63.30 | 28.80 | 1.05 | 1.01 | 1.13 |
| Graph + outlook near | 28.73 | 87.59 | 34.62 | 1.07 | 0.42 | 1.28 |
| Flat + outlook near | 24.49 | 77.37 | 37.88 | 1.56 | 1.44 | 1.64 |
| Combined + outlook near | 25.06 | 77.77 | 32.61 | 1.26 | 1.34 | 0.98 |
| Tree ledger | 19.26 | 40.39 | 7.44 | 0.88 | 1.64 | 1.02 |
| Tree + outlook | 18.02 | 38.11 | 10.03 | 0.86 | 1.48 | 0.97 |
| Linear interactions | 50.23 | 106.47 | 61.42 | 0.35 | 0.09 | 0.75 |
| Nearest | 48.51 | 111.81 | 58.49 | 1.40 | 0.85 | 1.63 |

### What happened at resolution?

On R2, the maximum mean harvest in the menu was 823.51. Graph
with the ledger and all far changes missed 51.71 over the full
menu, flat 41.45 and combined 35.70. Trees missed 7.44. The wider
comparison reverses the ranking of the neural encoders. The
extra outlook helped all three of these neural fits in their
paired means on R2. It hurt all three on R1.

| Selector on R2 | Harvest | Missed | Bid loss | Consumed | Missing | Slaughter | Animals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph far | 771.79 | 51.71 | 1.35 | 463.20 | 1.90 | 0.00 | 43.96 |
| Flat far | 782.06 | 41.45 | 1.24 | 463.19 | 1.91 | 0.00 | 43.66 |
| Combined far | 787.81 | 35.70 | 1.03 | 463.19 | 1.90 | 0.00 | 44.56 |
| Graph near | 772.70 | 50.80 | 1.04 | 463.19 | 1.90 | 0.00 | 43.76 |
| Flat near | 767.45 | 56.06 | 1.52 | 463.19 | 1.91 | 0.00 | 43.83 |
| Combined near | 786.92 | 36.59 | 0.92 | 463.19 | 1.91 | 0.00 | 43.92 |
| Graph + outlook far | 780.24 | 43.26 | 1.32 | 463.19 | 1.91 | 0.00 | 44.42 |
| Flat + outlook far | 796.90 | 26.60 | 1.37 | 463.19 | 1.91 | 0.00 | 43.72 |
| Combined + outlook far | 794.71 | 28.80 | 1.13 | 463.19 | 1.91 | 6.04 | 44.04 |
| Graph + outlook near | 788.89 | 34.62 | 1.28 | 463.19 | 1.91 | 1.04 | 43.94 |
| Flat + outlook near | 785.62 | 37.88 | 1.64 | 463.19 | 1.91 | 0.00 | 43.56 |
| Combined + outlook near | 790.90 | 32.61 | 0.98 | 463.20 | 1.90 | 0.00 | 43.89 |
| Trees | 816.07 | 7.44 | 1.02 | 463.19 | 1.90 | 0.00 | 45.41 |
| Trees and outlook | 813.48 | 10.03 | 0.97 | 463.19 | 1.91 | 25.83 | 44.02 |
| Food midpoint | 758.82 | 64.69 | 1.41 | 463.19 | 1.91 | 0.00 | 43.38 |
| Food parts | 768.06 | 55.45 | 1.41 | 463.19 | 1.90 | 165.00 | 42.80 |
| Native then common order | 734.76 | — | — | 463.97 | 1.32 | 32.50 | 43.12 |
| Native twice | 609.65 | — | — | 464.14 | 1.14 | 67.85 | 42.85 |

Only the last two rows can choose outside the menu. Native here
uses economy automation with AI movement and policy orders disabled
as in [the paired comparison](THREE_GRAPH_UNEVEN_FIELDS.md). Its
opening with the common continuation beat the maximum harvest
in the menu in 60 of 576 cases, versus 32 in R1. The native
continuation materially changed the result. Comparing with two
native decisions cannot isolate the first order. Despite lower
harvest on average, native consumed more and had less unmet need.

The full menu keeps the earlier first-maximum rule. The neural
selectors and both tree rows had no top ties on R2. The two literal
food estimates tied on 540 and 308 of the 576 states. Splitting
top ties uniformly gave them 752.86 and 753.44 harvest. They had
no bid signal.

## Reproduction

Start with [the earlier grid and field fits](THREE_GRAPH_FIELD_FORECAST.md#replay)
and the [first redistribution](THREE_GRAPH_UNEVEN_FIELDS.md).
Build the learner's CapitalProbe with the corresponding simulator
sources. Use an empty nearby folder. The archived reference arrays
must be in the output folder.

```bash
tg=anthropocene_rl.three_graph
mkdir -p "$lab/nearby"
for s in 73 79
do
    dotnet "$probe" --field-neighbors "$s" 64 | gzip -1 > "$lab/nearby/$s.gz"
    python -m "$tg.field_neighbors" "$lab/nearby" load --seed "$s"
done
dotnet "$probe" --field-transfer 83 16 | gzip -1 > "$lab/nearby/83.gz"
python -m "$tg.field_neighbors" "$lab/nearby" load --seed 83
for s in 73 79
do
    python -m "$tg.field_neighbors" "$lab/nearby" fit --seed "$s"
done
python -m "$tg.field_neighbors" "$lab/nearby" controls
python -m "$tg.field_neighbor_report" "$lab/nearby" --out "$out"
python -m pytest tests/test_field_neighbors.py
```

The [report](../evidence/three-graph-elder/opportunity/field-neighbors.json)
includes all input conditions, separate seeds on the main comparison,
and training coverage. The [arrays](../evidence/three-graph-elder/opportunity/field-neighbors.npz)
retain the scores for all 95 estimators, including individual price
choices, and the additional 16 starts.
