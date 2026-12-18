# Can a learned value for a job guide the workforce decoder?

## Plan before collecting matched transfers

The [loss comparison](THREE_GRAPH_ACTOR_LOSSES.md) measures the result
of fitting complete winning programs. A forecaster could separate two
different outcomes without identifying which part of a long order mattered.
In contrast, a controlled transfer can change exactly one choice of
occupation. This test keeps the entire action grammar. It is an
experiment in supervision and representation. All ordinary policy
decisions still belong to the Elder.

Use all 640 fitting states and 384 inspection states in the
[union study](THREE_GRAPH_UNION.md), including procedural maps, all
six domestic species and two mixtures, and the combined fishing,
husbandry and agriculture panels. Keep the same three model families,
two starts, frozen train vocabulary, shared action decoder, actor
teacher, optimizer settings, eight passes and proposal budgets.
The held worlds have been inspected before. The separate coastal
engine does not implement this direct order schema.

### Native variation

1. From the exact twelve exploratory draws, before reading any outcomes,
   choose a submitted settlement plan with multiple possible professions
   and some transferable residents. Prefer the longest public list of
   requested work, then the largest unreserved crew. This deliberately
   samples moments when the opportunity cost of work could matter.
   Retain all the existing instructions for other camps and parties.
   Count every opening which has no such plan. In particular a mobile
   group without a village cannot make this intervention.
2. Select the occupation with the most transferable workers. Protect
   idle residents, material gatherers, expansion farmers, a fisher
   for an explicit fishing ground and the extraction commitments
   actually named in the order. The [fishing order validation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderForaging.cs#L108-L116)
   requires this fisher. Keep extraction
   specialists with outstanding instructions in place as a conservative
   experimental control. This restriction applies only to the donor
   in this test. Any profession offered by the actor interface remains
   eligible as a destination. Move a tenth of residents during fitting
   and a twentieth or a fifth at inspection, bounded by the available
   donor crew and rounded to at least one worker. Keep the same crew
   size across alternatives in a decision.
3. Try each legal job, including leaving them in place. Hold the
   remaining program fixed, including all prices, projects, extraction,
   civic choices, migration, livestock, grazing, fishing and expedition
   settings. Repeat each order with the focal work list emptied.
   Keep assignment instructions, reserves, claims and other settlements
   fixed. Canceling work does not cancel general subsistence activities.
   Resolve literal duplicates just once. Check the no-transfer replay,
   the exact submitted assignments and all public bindings. No native
   staffing repair or heuristic fallback. Follow the opening order
   with the original common native continuation.
4. For the work condition and its cancellation, measure the consequences
   of the transfer in all 26 original physical outcomes. Include food
   and people at each horizon, production and infrastructure labor, trade,
   discovery and services where available. Keep public observations and
   opening labels separate. No physical effect is imputed from the name
   of the job. Report how often the better assignment changes when
   the work changes and whether the change is worth much.

### Attribution and control

Let $s$ be the public state, $k$ an eligible role at the chosen
settlement, $p$ a work condition and $y_{pk}$ the vector of physical
outcomes. Compare the centered effects within this small menu,

$$
d_{pk} = y_{pk} - |K|^{-1}\sum_{j\in K} y_{pj}.
$$

The information available before publishing the complete program differs
from what is available to a scorer given that program. Learn a public
readout $z_k(s)$ of the average of these effects under the two work
conditions. Its units are the standard deviations of centered outcomes
on fitting cases. Do not feed the donor, size of the proposed transfer,
chosen work list or any alternative outcomes into the opening readout.
A model can only estimate a typical effect from visible facts.
This is a prediction of a finite transfer in this curriculum, not a
physical derivative. The actual displacement experiment is scored
separately by predictors which can see the full submitted program.

Use the shared state and candidate identity. Add role-specific public
measurements from input nodes in the graph, numerical summaries in the
flat model and both in the combined model. Include relevant natural
resources, equipment, skills and the public links from eligible roles
to activities and their inputs and products. Keep all learned weights
shared across the eligible jobs. Compare distinct local measurements
with the same path receiving averages over the settlement's occupations.
Retain the normal encoder inputs everywhere.

The additional loss compares the centered readout to the centered
effects. Give each eligible opening equal weight and each offered
occupation an equal vote within that opening. Use only fit data for the
normalization. All fits retain the original 26 forecasts, the dedicated
full-program contrast heads, and conditional imitation likelihood.
Compare the following.

| Version | Additional transfer supervision | Signal to staffing |
|---|---|---|
| Original joint | None, reuse the pooled curriculum | Existing shared features |
| Separate | Job-specific readout | Existing shared features |
| Linked | Same readout | Also read predicted physical contrasts |
| Averaged | Average the extra local inputs across jobs before reading them | Same link |

In the linked cases add a learned linear function of
$z_k(s)-z_{\rm gather}(s)$ to the corresponding Gaussian location of a
fresh staffing draw. Start this projection at zero. Stop the imitation
gradient at the physical predictions on this link. The projection can
learn from the same likelihood and the readout can learn from the
physical labels. The original shared representation continues to
receive both gradients. Preserve the existing hold gate, log scales,
support, conditional sampling, apportionment and replay. A job value
does not command any workers. Also sample the linked fit with its
projection zeroed at inspection, without updating the weights.
The projection shares the gradient clipping budget with the core
network. Its presence during fitting can change how far the other
weights move. Muting it in the same frozen fit gives the cleanest
estimate of how much the decoder uses this link immediately.

### Controls and measurements

Use the original full-program regressions, trees, and encoders to score
the controlled offers without additional training. For the public
transfer predictions include no change, role means, regularized
regression and trees with the same state and available roles. Evaluate
individual jobs, all offered jobs together, short-term and subsequent
outcomes, with and without work. For each quantity report the minimum
loss incurred by making one choice for both work conditions,

$$
\tfrac12 \sum_p \max_k y_{pk} - \max_k \tfrac12 \sum_p y_{pk}.
$$

This is an empirical limit for the equal mixture of these two fixed
work conditions, conditional on that opening and crew. An actor choosing
its own joint plan need not face this mixture. Do not subtract this
quantity from a score which was allowed to see the work list.

Evaluate a fresh direct order from every intervention fit with the
same keyed draws as the [union study](THREE_GRAPH_UNION.md).
Compare to each other, native, all three original pooled actors and
their simpler controls at identical openings, with and without a
matched transfer. Report first people and food per opening need,
staffing changes, deliveries, work and closing population. Inspect
performance on each map and on unfamiliar high-skill and scarce
conditions. Distinguish a learned marginal ranking from whether
conditioning the action on it changes allocation or realized welfare.
No posttraining, reward fitting or choice of production architecture.

## Results on specified transfers

**The occupation readout found useful transfers for food. The original
full-program forecasters often missed those opportunities.** This
comparison changes both the examples used to train the predictor and
the information it receives. A separate experiment below turns the
learned connection on and off with identical weights.

Of 640 fitting decisions, 552 allowed the transfer. Of 384 inspection
decisions, 315 did, all with work present. The latter covered 3,386
occupation alternatives with 14 named roles across the sample.
There were 6,841 complete submissions including 69 references where
a transfer was unavailable. The following numbers are conditional
on a transfer menu existing. A case is sensitive if varying the
occupation moves the outcome under either condition. A switch means
the two work conditions have no best occupation in common, allowing
$10^{-7}$ for ties.

| Physical outcome | Best available | Loss choosing uniformly | Minimum loss unaware of work | Sensitive | Switches |
|---|---:|---:|---:|---:|---:|
| First food | 1.29695 | 0.12231 | 0.00000 | 289 | 0 |
| First people | 0.99333 | 0.01964 | 0.00011 | 130 | 6 |
| People | 1.12568 | 0.02743 | 0.00107 | 169 | 21 |
| Food | 2.40332 | 0.12403 | 0.00114 | 314 | 39 |
| Non slaughter | 0.96230 | 0.06540 | 0.00067 | 314 | 39 |
| Industry | 0.17994 | 0.02113 | 0.00144 | 289 | 198 |
| Sites | 0.01219 | 0.00639 | 0.00010 | 231 | 158 |
| Fish | 0.08679 | 0.01517 | 0.00012 | 184 | 7 |
| Gather | 0.14279 | 0.02543 | 0.00007 | 251 | 24 |
| Products | 0.10524 | 0.01158 | 0.00004 | 125 | 1 |
| Land | 0.65278 | 0.04338 | 0.00037 | 309 | 30 |
| Innovation | 0.46349 | 0.07709 | 0.00159 | 43 | 1 |
| Trades | 0.25238 | 0.01595 | 0.00159 | 20 | 1 |

The two food and population horizons use [the original units](../src/anthropocene_rl/three_graph/landscape_data.py#L60-L92).
First food divides food by the opening population's consumption
requirement. First and second population divide by opening residents.
Industry and sites sum production and infrastructure worker intervals
respectively over the two decisions and divide by opening consumption
over the elapsed time. Sites is a subset of industry. Fish measures
active production, products the animal products account, land the
crop and land gathering account, and gather combines party forage
and aquatic gathering. See the [eight priority comparison](THREE_GRAPH_PRIORITIES.md)
for disaggregated sources. Innovation uses the mastery measure and
trades counts settled deliveries. Each outcome has its own optimizer
in the table. The maxima generally cannot be achieved together.

### Choosing an occupation

Each row records average loss against the best eligible transfer.
For each work list choose the highest predicted score for the stated
quantity, splitting ties equally, then average the two losses for
each opening. Job readouts choose the same role under both conditions.
Program predictors see each complete request individually. The job
regressions use the fitting transfers. The old program predictors
use the original pooled curriculum. The no-signal job estimate
is the uniform reference.

| Predictor | First population | Closing population | First food | Industry | Fish | Products | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| Job zero | 0.0196 | 0.0274 | 0.1223 | 0.0211 | 0.0152 | 0.0116 | 0.0160 |
| Job role | 0.0092 | 0.0199 | 0.0349 | 0.0145 | 0.0027 | 0.0004 | 0.0127 |
| Job ridge | 0.0082 | 0.0156 | 0.0167 | 0.0128 | 0.0034 | 0.0005 | 0.0222 |
| Job ridge local | 0.0055 | 0.0147 | 0.0169 | 0.0129 | 0.0035 | 0.0005 | 0.0270 |
| Job trees | 0.0060 | 0.0170 | 0.0103 | 0.0120 | 0.0030 | 0.0004 | 0.0127 |
| Job graph separate | 0.0057 | 0.0197 | 0.0207 | 0.0131 | 0.0027 | 0.0008 | 0.0190 |
| Job flat separate | 0.0065 | 0.0168 | 0.0198 | 0.0132 | 0.0027 | 0.0006 | 0.0159 |
| Job combined separate | 0.0071 | 0.0168 | 0.0179 | 0.0130 | 0.0028 | 0.0005 | 0.0198 |
| Job graph linked | 0.0061 | 0.0178 | 0.0235 | 0.0133 | 0.0028 | 0.0008 | 0.0206 |
| Job flat linked | 0.0063 | 0.0168 | 0.0199 | 0.0132 | 0.0027 | 0.0006 | 0.0167 |
| Job combined linked | 0.0074 | 0.0163 | 0.0184 | 0.0129 | 0.0028 | 0.0006 | 0.0206 |
| Job graph averaged | 0.0093 | 0.0221 | 0.0365 | 0.0139 | 0.0034 | 0.0008 | 0.0135 |
| Job flat averaged | 0.0068 | 0.0191 | 0.0171 | 0.0135 | 0.0027 | 0.0004 | 0.0183 |
| Job combined averaged | 0.0073 | 0.0204 | 0.0214 | 0.0139 | 0.0029 | 0.0007 | 0.0167 |
| Program mean | 0.0193 | 0.0212 | 0.0944 | 0.0218 | 0.0153 | 0.0113 | 0.0155 |
| Program nearest | 0.0201 | 0.0268 | 0.1295 | 0.0189 | 0.0151 | 0.0119 | 0.0153 |
| Program ridge | 0.0192 | 0.0230 | 0.1187 | 0.0175 | 0.0155 | 0.0100 | 0.0206 |
| Program interaction | 0.0185 | 0.0222 | 0.1113 | 0.0132 | 0.0149 | 0.0049 | 0.0159 |
| Program trees | 0.0093 | 0.0159 | 0.0827 | 0.0094 | 0.0140 | 0.0053 | 0.0113 |
| Program graph absolute | 0.0169 | 0.0205 | 0.1139 | 0.0166 | 0.0148 | 0.0122 | 0.0143 |
| Program graph cost | 0.0182 | 0.0190 | 0.1076 | 0.0130 | 0.0152 | 0.0123 | 0.0159 |
| Program flat absolute | 0.0150 | 0.0130 | 0.0937 | 0.0104 | 0.0065 | 0.0036 | 0.0127 |
| Program flat cost | 0.0120 | 0.0148 | 0.0955 | 0.0104 | 0.0101 | 0.0028 | 0.0198 |
| Program combined absolute | 0.0162 | 0.0146 | 0.1061 | 0.0101 | 0.0058 | 0.0059 | 0.0198 |
| Program combined cost | 0.0160 | 0.0157 | 0.1091 | 0.0101 | 0.0097 | 0.0036 | 0.0190 |

For example, the graph job readout from the linked actor missed
.0235 first food, compared with .1076 for the earlier program cost
head. No work list information was necessary to choose among these
first food transfers in hindsight. For industry the optimum changed
at 198 of 315 openings. Its cost of incomplete information was still
only .00144. A frequent reversal can be economically small.

### Where the forecast transferred

The first four outcome columns give first food loss for the linked
job readouts and the corresponding tree predictor. The next four give
first population loss. The lower rows divide the town cases by
economic regime or the entire sample by the nominal transfer size.
Groups overlap. Actual transfers respect the available crew.

| Group | Decisions | Graph food | Flat food | Combined food | Tree food | Graph population | Flat population | Combined population | Tree population |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Towns | 144 | 0.0364 | 0.0286 | 0.0262 | 0.0140 | 0.0009 | 0.0007 | 0.0008 | 0.0001 |
| maps | 171 | 0.0126 | 0.0126 | 0.0119 | 0.0071 | 0.0105 | 0.0110 | 0.0129 | 0.0110 |
| Archipelagos | 56 | 0.0275 | 0.0147 | 0.0202 | 0.0125 | 0.0128 | 0.0127 | 0.0153 | 0.0157 |
| mix | 48 | 0.0356 | 0.0283 | 0.0317 | 0.0199 | 0.0007 | 0.0006 | 0.0008 | 0.0000 |
| fusion | 48 | 0.0419 | 0.0318 | 0.0219 | 0.0130 | 0.0005 | 0.0004 | 0.0004 | 0.0000 |
| frontier | 48 | 0.0317 | 0.0258 | 0.0248 | 0.0091 | 0.0014 | 0.0012 | 0.0012 | 0.0002 |
| 0.05 | 147 | 0.0093 | 0.0081 | 0.0082 | 0.0064 | 0.0041 | 0.0038 | 0.0039 | 0.0038 |
| 0.2 | 168 | 0.0359 | 0.0303 | 0.0273 | 0.0136 | 0.0078 | 0.0084 | 0.0104 | 0.0079 |

Keeping the occupation-specific measurements lowered first food
loss relative to averaging them in the graph and combined fits.
Flat moved the other way. All three linked averages lost less
closing population than their averaged-feature counterparts.
Role information also flows through the unmodified representation.
This is an intervention on one path. The flat readout also has
role identity and public local measurements.

### Replaying the estimates

Use the [mixed data and pooled actors](THREE_GRAPH_UNION.md).
The input folders are siblings under `$lab`. Keep the original
union and anchor directories. Start with an empty crew directory.

```bash
tg=anthropocene_rl.three_graph
mkdir -p "$lab/crew"
python -m "$tg.crew_collect" "$lab/crew" --probe "$probe"
for s in 73 79
do
    python -m "$tg.crew_probe" "$lab/crew" --seed "$s"
done
python -m "$tg.crew_score" "$lab/crew" --out "$out"
```

The [report](../evidence/three-graph-elder/opportunity/crew.json)
and [estimates](../evidence/three-graph-elder/opportunity/crew.npz)
include opening counts, losses, occupation-specific errors, training
traces and input checksums. The [work order test](THREE_GRAPH_WORK_ORDERS.md)
checks whether providing the proposed jobs changes these results.

## Does a predicted return actually move people?

**Yes, on a minority of draws. The average population effect
was small.** Fix a trained actor, the decision and every random
key. Turn on just the learned connection from predicted job
outcomes to the center of the staffing draw. This leaves the
same actor and same local inputs on both sides. Prices, existing
obligations and the rest of the decoder remain in force. This is
a direct draw from the actor, with no comparison of proposals.

Across 384 openings, three actors and two starts, only 592 of
2,304 comparisons reached the staffing draws. Of those, 567
changed the integer workforce. The other 25 had the same submitted
labor after sampling and apportionment. No change occurred in the
69 openings where this experiment had no transfer available.

* A changed assignment can also alter other instructions in the
  decoder. In 351 of the 567 cases at least one other field
  changed. These included 247 changes in extraction, 179 in
  farming expansion, 173 in material gathering, 16 in idle labor
  and one in fishing grounds. Categories overlap. No other field
  changed, including work lists and prices. The effect measured
  below includes those dependent changes.
* In 563 cases the outcome records differed. Across all six
  comparisons, first food improved in 342 draws and worsened in
  169. Closing population improved in 74 draws and worsened in 26.
  Changes smaller than $10^{-7}$ count as ties here. The number
  of settled exchanges never changed.

Each row below has 384 openings. Active counts draws with a
staffing decision. Changed counts altered assignments, Extra
counts those with a dependent change and Moved sums people
reallocated over those draws. No individual is tracked across
decisions. The four signed columns are **linked minus muted**,
averaging all 384 openings and multiplying by 100. Food uses first
consumption needs at the initial population. People use opening
residents. Shortfall divides unmet food by actual requirement over
both decisions. A negative shortfall change is desirable. The last
column counts opening gains and losses in closing population.

| Fit | Active | Changed | Extra | Moved | First food | First people | Closing people | Shortfall | Gains/losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph 73 | 106 | 104 | 58 | 1,496 | +0.1866 | +0.0868 | +0.0851 | -0.0948 | 19/2 |
| Graph 79 | 98 | 91 | 56 | 1,658 | +0.2247 | +0.0946 | +0.0309 | -0.0474 | 11/9 |
| Flat 73 | 102 | 97 | 63 | 1,375 | +0.4227 | +0.1048 | +0.0302 | -0.0193 | 13/7 |
| Flat 79 | 76 | 71 | 44 | 2,480 | +0.3198 | +0.0400 | +0.1044 | -0.0063 | 9/2 |
| Combined 73 | 124 | 120 | 81 | 1,956 | +0.8066 | +0.0829 | +0.0460 | -0.0582 | 13/3 |
| Combined 79 | 86 | 84 | 49 | 2,126 | +0.4045 | +0.0039 | +0.1367 | +0.0419 | 9/3 |

All six comparisons improved the three first food and population
measures. Across them, closing population improved by .0722
percentage points. With initial population weights instead, the
average gains for graph, flat and combined were .292, .057 and
.105 points. These estimates apply to the link *after training*.
They do not measure the contribution of additional supervision
during training.

### Actual orders compared with earlier actors and native play

All columns use the original physical ratios above without the
factor of 100. Trades count external deliveries. Industry and
Sites use the same production and infrastructure accounting as
the transfer test. The first action is sampled once per policy
and start. The following decision uses native continuation.
Give each opening equal weight and average paired starts.
Previous and Equal use sampling priors. The five simple controls
select a profile. Pooled is the original actor. Separate trains
the extra job readout without a connection to staffing. Averaged
keeps the connection and averages local inputs. Muted and Linked
share the same weights.

| Policy | First people | First food | Closing people | Trades | Shortfall | Industry | Sites |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1.0925 | 2.1500 | 1.2078 | 0.0703 | 0.1200 | 0.2222 | 0.0065 |
| Previous | 0.9961 | 1.0435 | 1.1415 | 0.1953 | 0.1543 | 0.1271 | 0.0037 |
| Equal | 0.9335 | 0.6714 | 1.0816 | 0.1927 | 0.2031 | 0.1516 | 0.0094 |
| Mean | 1.0129 | 1.1563 | 1.1623 | 0.2031 | 0.1537 | 0.1274 | 0.0037 |
| Nearest | 1.0237 | 1.1169 | 1.1708 | 0.1875 | 0.1485 | 0.1287 | 0.0037 |
| Ridge | 1.0175 | 1.1186 | 1.1747 | 0.1732 | 0.1509 | 0.1310 | 0.0036 |
| Interaction | 1.0084 | 1.1078 | 1.1574 | 0.1810 | 0.1537 | 0.1282 | 0.0041 |
| Trees | 1.0369 | 1.1101 | 1.1837 | 0.1680 | 0.1468 | 0.1294 | 0.0036 |
| Graph pooled | 1.0201 | 1.4942 | 1.1589 | 0.0964 | 0.1496 | 0.1265 | 0.0029 |
| Graph separate | 1.0144 | 1.4851 | 1.1573 | 0.1211 | 0.1524 | 0.1261 | 0.0031 |
| Graph averaged | 1.0191 | 1.5308 | 1.1579 | 0.0990 | 0.1501 | 0.1271 | 0.0032 |
| Graph muted | 1.0174 | 1.4943 | 1.1576 | 0.1159 | 0.1525 | 0.1255 | 0.0031 |
| Graph linked | 1.0183 | 1.4963 | 1.1582 | 0.1159 | 0.1518 | 0.1252 | 0.0031 |
| Flat pooled | 1.0190 | 1.2787 | 1.1662 | 0.1055 | 0.1578 | 0.1311 | 0.0027 |
| Flat separate | 1.0198 | 1.2330 | 1.1649 | 0.1094 | 0.1570 | 0.1309 | 0.0027 |
| Flat averaged | 1.0157 | 1.2386 | 1.1620 | 0.1094 | 0.1590 | 0.1312 | 0.0027 |
| Flat muted | 1.0177 | 1.2265 | 1.1616 | 0.1068 | 0.1574 | 0.1308 | 0.0027 |
| Flat linked | 1.0184 | 1.2302 | 1.1623 | 0.1068 | 0.1573 | 0.1305 | 0.0027 |
| Combined pooled | 1.0181 | 1.5259 | 1.1622 | 0.1120 | 0.1568 | 0.1288 | 0.0030 |
| Combined separate | 1.0154 | 1.5604 | 1.1590 | 0.1159 | 0.1583 | 0.1290 | 0.0030 |
| Combined averaged | 1.0207 | 1.4779 | 1.1615 | 0.1068 | 0.1565 | 0.1289 | 0.0028 |
| Combined muted | 1.0219 | 1.6373 | 1.1635 | 0.1133 | 0.1543 | 0.1293 | 0.0032 |
| Combined linked | 1.0223 | 1.6434 | 1.1644 | 0.1133 | 0.1542 | 0.1290 | 0.0031 |

All three linked variants ended with fewer residents than the
tree proposer and native. Comparing a separately trained linked actor
to its original pooled actor, closing population was down for graph
and flat and up for combined. Improving an existing actor by unmuting
its learned projection did not establish an improvement of the
training procedure.

### Dependence on the available work

The first five outcome columns show closing population per opening
resident. The last two show mean changes in percentage points from
unmuting the connection across all six comparisons. The Eligible
and Mixed herds rows overlap the other panels.

| Panel | Openings | Graph | Flat | Combined | Trees | Native | First food change | Closing people change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eligible | 315 | 1.0911 | 1.0909 | 1.0958 | 1.1186 | 1.1522 | +0.4805 | +0.0880 |
| Continents | 80 | 1.2487 | 1.2503 | 1.2654 | 1.2933 | 1.3576 | +0.1176 | -0.0069 |
| Pangaea | 80 | 1.2457 | 1.2476 | 1.2498 | 1.2678 | 1.2842 | +0.1577 | +0.0158 |
| Archipelagos | 80 | 1.2248 | 1.2416 | 1.2335 | 1.2786 | 1.3098 | +0.2616 | +0.3320 |
| Frontier | 48 | 1.0261 | 1.0255 | 1.0263 | 1.0277 | 1.0296 | +0.8720 | +0.0028 |
| Fusion | 48 | 1.0201 | 1.0199 | 1.0202 | 1.0213 | 1.0237 | +0.5923 | +0.0000 |
| Mix | 48 | 1.0206 | 1.0205 | 1.0207 | 1.0215 | 1.0228 | +0.7942 | +0.0066 |
| Mixed herds | 36 | 1.0275 | 1.0273 | 1.0276 | 1.0291 | 1.0306 | +0.6430 | +0.0063 |

The largest change in closing population came on Archipelagos.
Continents averaged a small decline. Towns gained food with
little change in population. This illustrates why an accurate
marginal readout for food and a population benefit should be
measured separately.

### Replay of direct orders

With the fitted models above and the original union results in
`$out`, regenerate the [direct comparison](../evidence/three-graph-elder/opportunity/crew-direct.json)
and [paired records](../evidence/three-graph-elder/opportunity/crew-direct.npz)
as follows.

```bash
python -m "$tg.crew_play" "$lab/crew"
python -m "$tg.union_collect" "$lab/crew" --probe "$probe" --seeds 83 --direct \
  --town-source "$lab/common" --shapes Towns Continents Pangaea Archipelagos
python -m "$tg.crew_report" "$lab/crew" --out "$out"
python -m pytest tests/test_crew.py
```
