# How much does another Elder's strategy change the right decision?

## Design before resolving the matrix

The [simultaneous deployment](THREE_GRAPH_WEGO.md) changed every town's
controller together. That can confound an actor's own errors with the
effect of unfamiliar suppliers, buyers and competitors. Isolate the
interaction at the same frozen decision, with the same labor, price,
location and investment alternatives.

* Use the nine initial saves and all 42 rival controllers. In each save
  identify the resident with the most public contact and visible foreign
  settlement records and the resident with the fewest. Prefer economic
  towns and use a fixed hash to settle ties. Use two distinct owners.
  These purposefully contrasting cases cannot estimate world frequencies.
* Freeze the joint drafts of every controller for this opening. For each
  focal owner take the union of the twelve untrained proposals and the
  24 direct controls and learned samples, deduplicated on the complete
  order including foraging and price terms. Use a separate native
  comparison. Keep the same focal observation, requests and predictions
  as the other towns switch strategies. Competitors have no opportunity
  to see the focal order before submitting. Do not reveal rival identity,
  choices or the underlying state to the policy.
* Cross the focal menu and native comparison with each fixed set of
  rival drafts. All manual requests pass through the direct engine.
  Check that restoring the actual joint request reconstructs the first
  WEGO interval. Measure realized first-turn food, population and trade,
  then retain actual standing obligations and use a common automatic
  economic order for all eligible camps at the second decision. This is
  the same explicit handback as in the [map study](THREE_GRAPH_LANDSCAPE.md)
  expanded to every participant to avoid stale policy settings. The
  repeated full-controller deployment remains a different experiment.
* Compare single samples and frozen forecasts over the union using
  the first-turn and two-turn outputs on their respective horizons.
  Include every architecture and simple control. Retain per-opponent
  scores and use one vote per focal owner with equal weight for each
  of the 42 submitted rival sets. This is an empirical distribution of
  strategies including both neural draws. It is not a prior over actual
  game opponents. A second comparison between the native rival setting
  and the 41 alternatives measures transfer from the training convention.

Let $v_{ma}$ be the food ratio when the controller of other villages is
$m$ and the focal program is $a$. For any fixed proposed index $j$ the
average loss separates into two terms

$$
E_m[\\max_a v_{ma}-v_{mj}]
= (E_m\\max_a v_{ma}-\\max_a E_m v_{ma})
+ (\\max_a E_m v_{ma}-E_m v_{mj}).
$$

The first term is the advantage of knowing the competing drafts. The
second measures room for improvement using one action per public
opening. It allows a hypothetical observer to know the whole payoff
matrix while hiding which row is current. Keeping a rival's published
terms fixed in the starting save preserves the economic lag. Some
contemporaneous changes may only become visible at the second settlement.
This accounting provides a diagnostic upper bound without introducing a
critic, a posttraining reward or a privileged actor feature.

## Facing the same rivals

**A changed result rarely required a different best order.** In the
two-decision food comparison, 170 of 500 distinct focal programs
produced different results somewhere across the 42 sets of rivals.
Only four of the 18 owners lost more than $10^{-5}$ on average by
having to use one choice across rivals. Information was valuable
for specific owners. The largest such loss was .111 times demand
for food, and .337 per opening resident for closing population.
This sample is too concentrated to dismiss the importance of opponents
in general.

The study resolved 21,756 alternatives, including the unrestricted
planner. Ratios are per opening resident or per food need of the
opening population over the stated interval. A controller that knows
the rival row can select a different proposal for each row. The
common oracle has to make one choice. The native column lets automation
plan for the focal owner, with the same rival submissions. The last
column counts cases where it surpassed every manual proposal out of
the 756 owner and rival combinations.

| Quantity | Informed | Common | Lost without rival row | Native | Native above menu |
|---|---:|---:|---:|---:|---:|
| Food, first | 1.303 | 1.297 | .0054 | 1.035 | 154 |
| Food, both | 1.349 | 1.340 | .0091 | 1.122 | 171 |
| Population, first | 1.133 | 1.117 | .0161 | 1.152 | 290 |
| Population, second | 1.467 | 1.440 | .0265 | 1.329 | 255 |

The number of first-decision trade records did not vary for a given
order across rivals. There were 1,050 positive branch records in that
field. Across both decisions 148 programs had a change in trade count
and 163 had a change in migration. Contact was sparse. Twelve focal
queries had zero on the public contact measure, including several
chosen for high contact. The intervention varies all competitors and
cannot attribute a particular population change to a single trade.

### Remaining loss with one decision per owner

The next table measures the second term of the decomposition. Lower
is better. For the single drafts we use the orders actually sampled.
For the additional full-menu comparisons, ask each forecaster to
choose among **all** of the manual alternatives for each outcome
separately, sharing exact ties equally. A model choosing for population
does not necessarily choose its food program. The archive retains
the original first-maximum rule as well as the split ties and the
actual smaller-menu decisions.

| Selector | Food, first | Food, both | Population, first | Population, second |
|---|---:|---:|---:|---:|
| One draw, graph joint | .228 | .239 | .095 | .241 |
| One draw, flat joint | .259 | .268 | .117 | .241 |
| One draw, combined joint | .256 | .255 | .112 | .215 |
| Full menu, training mean | .338 | .448 | .208 | .226 |
| Full menu, nearest | .222 | .250 | .106 | .240 |
| Full menu, ridge | .159 | .193 | .055 | .203 |
| Full menu, interaction ridge | .167 | .245 | .065 | .208 |
| Full menu, trees | .107 | .197 | .082 | .145 |
| Graph shared / joint | .224 / .236 | .245 / .272 | .125 / .116 | .238 / .171 |
| Flat shared / joint | .170 / .120 | .156 / .172 | .093 / .065 | .192 / .186 |
| Combined shared / joint | .190 / .161 | .238 / .254 | .098 / .102 | .235 / .243 |

Assuming native rivals and then measuring loss against the other 41
drafts cost .0096 on the two-decision food ratio and .0613 on
second population after averaging tied native optima. The latter
exceeds the .0265 price of hidden actions. A plan optimized against
a particular opponent can inherit more error than uncertainty alone
requires. Neither effect explains most of the ordinary selection
losses here. Repeated play can accumulate other errors, including
the actions taken after this comparison hands control back.

### Reproduction

Create [the WEGO roots and traces](THREE_GRAPH_WEGO.md#replay) first.
The original run loaded the original checkpoints using their exact
build during preparation. Rival settlement used a probe additionally
supporting `--rivals`. A fresh build with both commands can serve
both purposes. The preparation step compares world fingerprints.
Those fingerprints are withheld from the actors.

```bash
mkdir -p "$lab/rivals"
for m in Continents Pangaea Archipelagos
do
    for t in 6 21 51
    do
        dotnet "$probe" --rivals "$m" "$t" views | gzip -1 > "$lab/rivals/$m-$t-visible.gz"
    done
done
python -m "$tg.rival_collect" prepare "$lab/rivals" --probe "$probe"
python -m "$tg.rival_collect" settle "$lab/rivals" --probe "$probe"
python -m "$tg.rival_report" "$lab/rivals" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest -q tests/test_rivals.py
```

The [outcome arrays](../evidence/three-graph-elder/opportunity/rivals.npz)
reconstruct the [summary](../evidence/three-graph-elder/opportunity/rivals.json)
with [rival_report.py](../src/anthropocene_rl/three_graph/rival_report.py).
Each recorded gap can be checked against the sum of hidden and
remaining loss.
