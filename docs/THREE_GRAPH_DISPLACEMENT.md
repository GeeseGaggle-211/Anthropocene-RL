# When the displaced project matters

## Plan before comparing joint valuations

In the [production order study](THREE_GRAPH_DEPENDENCIES.md), putting
the requested project after its inputs but before competitors loses
only one percentage point of target completion. It also displaces over
14 points of competing production. A forecaster that learns this
ordering convention can look impressive while having no idea which
alternative it sacrifices. Test the **price of displacement** on the
same recorded decisions. This is a follow-up on inspected examples.

For work program $i$ let $f_i$ be the fraction of the focal order
filled locally and $r_i$ the unweighted mean completion fraction of
the one or two other projects, excluding upstream supplies. Use the
same net-of-export measures as the earlier study. Consider the family

$$u_i(w) = (1-w)f_i + w r_i,\qquad
w\in\{0,1/5,1/3,1/2,2/3,4/5,1\}.$$

The two outputs are dimensionless. The weight represents an explicit
hypothetical preference, with the same total weight on rival work
whether it comprises one order or two. A decision with equal value
per order is a separate diagnostic when there are two competitors.
Do not combine food, living conditions or future resources into this
score. The calculation leaves the native objective and prices alone.

1. Use the earlier frozen absolute and dedicated forecasts and the same
   simple baselines. Compute both deliveries for each priority and apply
   the weight only when selecting a program. Include the three constant
   placements, uniform selection and the best **single** fixed ordering
   in hindsight for context. A tie in predicted scores mixes the tied
   programs uniformly. Keep held pairs equally weighted within each
   analysis. Report mean loss to the native menu maximum, both realized
   fills, active conflicts and decisions that actually require different
   placements at the two opposing interior weights. Include the effect
   of the same priority shift on both the goal and the rival.
2. Test a more direct representation. Apply the same ordered public
   input encoder once for each requested end product. For each job sum
   messages across its own input edges with square-root degree scaling,
   as in the first study. Maintain the original representation of the
   target and supply the shared result for each rival to its own
   forecast, then pool the *predicted* fractions. This has to transfer
   from exactly one competitor at fit to two at inspection. Use all
   three architectures with identical seeds, optimizer and budget.
   Keep the same shared policy path, the original absolute and relative
   losses for the target and the other outcomes, and the same two
   losses on the average displaced fraction. Do not supervise the
   identity of a winner.
3. Hold parameter count and initialization fixed while replacing the
   competitors' numerical input rows with those of the focal project.
   The rest of the input keeps all requested work and ranks. Also
   repeat at inference only. Include a simple control that aggregates
   the same rival features for the flat regressors and trees. Never use
   a realized receipt to identify a competitor or its needs.
4. Report held geography, capital, husbandry and fishing subsets, the
   two-competitor shift and uncertainty across the two fits. Inspect
   realized consumption versus promised upstream output in examples
   of costly errors. If most choices are solved by a fixed priority
   or completions are always aligned, report that limitation. No
   posttraining or model selection follows from this diagnostic.

## Results when all three positions are available

The 1,539 triples from 171 opening decisions include 390 where
advancing the project from back to front increases delivery by
more than five percentage points while *also* taking more than five
points from other work. A different test finds 297 triples on which
no fixed placement is within five points of optimal under both low
and high rival weights. These come from 108 opening decisions.

Losses in the first four columns are **percentage points of weighted
completion** below the best of the three positions. At equal weights
the maximum averaged 65.68%. The fourth column gives every project
the same weight. The last column is the fraction of the 297 cases
where both choices were optimal at $w=.2$ and $w=.8$, with independent
uniform tie breaks. It measures sensitivity to a large change in
goals. No model is retrained as the valuation changes.

| Forecaster | .2 | .5 | .8 | Equal per job | Both % |
|---|---:|---:|---:|---:|---:|
| Always front | 1.24 | 2.55 | 8.80 | 2.84 | 0 |
| Always back | 12.81 | 4.36 | .85 | 2.59 | 0 |
| Always before inputs | 26.84 | 15.26 | 8.64 | 13.22 | 0 |
| Mean or uniform | 13.63 | 7.39 | 6.09 | 6.22 | 19.7 |
| Opening stock | 13.17 | 6.50 | 5.02 | 5.33 | 25.8 |
| Projected materials | 3.97 | 2.39 | 4.49 | 2.02 | 39.9 |
| Neighbors | 3.61 | 1.79 | 2.53 | 1.24 | 48.9 |
| Ridge or interaction ridge | 5.48 | 2.29 | 3.35 | 1.53 | 8.8 |
| Trees | 1.06 | 2.03 | 1.43 | 1.51 | 80.3 |
| Trees with focal recipe terms | .88 | 1.92 | .78 | 1.42 | 94.3 |
| Trees with rival terms too | 1.01 | 1.74 | .80 | 1.47 | 95.6 |
| Graph pooled | 6.86 | 2.78 | 3.59 | 1.90 | 5.7 |
| Flat pooled | 5.67 | 2.25 | 2.96 | 1.47 | 8.6 |
| Combined pooled | 5.86 | 2.48 | 3.30 | 1.75 | 8.8 |
| Graph ordered | .70 | 2.18 | 1.11 | 1.59 | 91.2 |
| Flat ordered | 1.59 | 2.36 | 1.11 | 1.62 | 77.6 |
| Combined ordered | 1.75 | 2.10 | .93 | 1.50 | 77.4 |
| Graph per job, absolute | 1.02 | 1.76 | 1.53 | 1.76 | 83.5 |
| Flat per job, absolute | 1.57 | 1.72 | .94 | 1.43 | 79.6 |
| Combined per job, absolute | 1.86 | 1.73 | .98 | 1.28 | 72.2 |
| Graph per job | 1.00 | 1.95 | 1.64 | 1.83 | 77.9 |
| Flat per job | 1.52 | 2.26 | 1.91 | 2.01 | 74.2 |
| Combined per job | 1.67 | 1.90 | 1.32 | 1.60 | 73.6 |

Unless marked absolute, the neural rows use dedicated costs.
**Ordered** uses the focal project's inputs for both estimates.
**Per job** applies the same network separately to the inputs of
each end product. The ordered fit is the control for training with
the focal inputs repeated. Replacing a per-job model's rival rows
with the focal rows only at evaluation dropped both-choice success
to 23.7%, 34.3% and 31.6%. The models use those rows. Training
with the rows did not consistently improve the decisions.

Among actual conflicts, the ordered graph detected 93.5% of them,
with a 69.7% false-positive rate on the other 1,149 cases. The
per-job graph scored 75.0% and 31.2% respectively. Its mean absolute
error on the size of the rival loss **in conflicts** was 39.0 points,
up from 30.9. A better classification on many null cases can coexist
with worse predictions of the amount sacrificed.

## How much more valuable must the target become?

The original extreme-weight criterion has a shortcut. Always using
front at .2 and back at .8 solves **295 of 297** switches. This
policy reads no economic data. A follow-up on the inspected results
holds all investments behind their inputs and considers just the
back versus front decision as the rival weight varies continuously.

Let $a=f_{front}-f_{back}$ and $b=r_{front}-r_{back}$. In a conflict
the break-even price is $w_*=a/(a-b)$. The sign of
$D(w)=(1-w)a+wb$ determines the better choice. Report

$$100\int_0^1 |D(w)|\,P(\text{wrong choice at }w)\,dw.$$

Split the interval at the actual and predicted crossings. The
integrand is linear on each subinterval, so the midpoint integral
is exact. A predicted tie has error probability one half when a real
difference exists. A uniform weight here is a diagnostic convention.
The simulator places no such distribution on villagers' values.

Two simple alternatives switch at .5 or $n/(1+n)$ with $n$ other
jobs. The latter assumes an equal gain and loss per job, diluted by
averaging the other jobs. A third comparison scales completion by
the estimated labor in each order, quantity divided by its public
base rate. It assumes a common limiting labor pool. This will be
incorrect when material, equipment, specialization or storage binds.

| Forecaster | All 390 | One rival | Two rivals | Capital | Herd and fish tools | Unusual prices |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 15.98 | 17.21 | 14.43 | 14.44 | 20.06 | 16.93 |
| Fixed .5 | 2.00 | 1.72 | 2.35 | 1.88 | 3.74 | 4.29 |
| Count other jobs | 1.44 | 1.72 | 1.08 | 1.58 | 2.10 | 3.86 |
| Labor, all rivals | 5.21 | 5.02 | 5.45 | 5.20 | 2.07 | 3.31 |
| Trees | 4.74 | 3.16 | 6.75 | 2.53 | 11.17 | 6.04 |
| Trees with rival terms | 1.53 | .94 | 2.27 | 1.84 | 1.75 | 2.09 |
| Graph pooled | 15.95 | 16.13 | 15.72 | 19.05 | 9.67 | 13.50 |
| Flat pooled | 14.12 | 13.19 | 15.30 | 14.75 | 8.30 | 9.49 |
| Combined pooled | 15.19 | 14.79 | 15.69 | 15.56 | 8.88 | 10.75 |
| Graph ordered | 1.86 | 1.77 | 1.97 | 1.96 | .65 | 2.60 |
| Flat ordered | 3.31 | 2.85 | 3.88 | 3.86 | 1.26 | 2.99 |
| Combined ordered | 3.49 | 2.69 | 4.49 | 4.98 | 1.12 | 2.90 |
| Graph per job | 3.30 | 3.92 | 2.52 | 4.32 | .95 | 5.24 |
| Flat per job | 3.57 | 4.08 | 2.92 | 3.67 | 2.18 | 4.74 |
| Combined per job | 3.19 | 3.29 | 3.07 | 3.02 | 1.20 | 2.99 |

Columns cover 120 distinct opening decisions in total, 218 triples
with one rival and 172 with two, 180 capital triples and 52 tools
triples. The last column deliberately isolates 143 cases from 59
openings where the correct switch price differs by over .10 from
counting. It favors predictions which can find exceptions to that
rule. Values omitted in the table are in the archive. Ordered graph
scored 1.83 and 1.89 for the two initializations across all conflicts,
flat 3.21 and 3.40, combined 3.12 and 3.85. Other samples of orders
or prices can change these rankings. The narrow ordering advantage
of the graph over the other two neural models does not establish
superiority over simple economic controls.

### A costly case

The largest mean integrated loss across the six per-job dedicated
fits was Continents turn 18, owner 7. Both placements requested
and produced 90 Hand Tools and 45 Housing Material before using the
same general craft workers. The Housing Material absorbed 2,880
worker intervals. **Back** made all 36 Pots at 144 intervals and
11.079 of 36 Housing at 709.07 intervals. **Front** used those same
853.07 intervals for 13.329 Housing and made no Pots. Putting Housing
before the inputs delivered zero Housing despite later making the
45 material. See [the native funding trace](../evidence/three-graph-elder/opportunity/priority-switch.json).

Advancing Housing gained .0625 completion while losing 1.0 on pots.
The switch occurs at 1/17. The base labor requirements of the full
orders, 144 and 9 worker-years, predict that ratio here. The graph
per-job margin forecast placed the switch at .843 and .891. With the
same public features and requests the graph ordered forecasts placed
it at .445 and .388. Simply learning that priority usually helps the
target is a poor proxy for valuing the work it displaces.

## Reproduction

After the [priority comparison](THREE_GRAPH_DEPENDENCIES.md#reproduction),
use its original [arrays](../evidence/three-graph-elder/opportunity/dependency.npz).
The other inputs for rescoring are [rival forecasts](../evidence/three-graph-elder/opportunity/displacement.npz)
and [public labor costs](../evidence/three-graph-elder/opportunity/priority-switch.npz).
The [finite valuation results](../evidence/three-graph-elder/opportunity/displacement.json)
include all seven weights plus equal per job.

```bash
for s in 73 79
do
    python -m "$tg.displacement_probe" "$lab/live" --seed "$s"
done
python -m "$tg.displacement_report" "$lab/live" --out "$out"
python -m "$tg.priority_switch" "$lab/live" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest tests/test_priority_transfer.py
```
