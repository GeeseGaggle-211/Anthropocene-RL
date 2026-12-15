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
