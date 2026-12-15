# Is the initial choice of staying underweighted?

## Diagnostic before reweighting

A settlement can dispatch people or move instead of setting its
workforce. In the [anchored fit](THREE_GRAPH_WORKFORCE_PRIOR.md)
a direct order often did so. The owner-level training objective
in [the prototype](../src/anthropocene_rl/three_graph/proposal_probe.py)
divides the negative log likelihood by the number of stochastic
choices on the sampled path. Call that number $n$. A plan with
twenty more price terms then contributes a smaller coefficient
to the choice of the initial mode. This weighting is a plausible
source of bias even with the best of the sampled proposals as teacher.

Reconstruct the exact winning latent in the [pooled fit](THREE_GRAPH_UNION.md).
Count settlement decisions with both a live economic option and
another legal ordinary mode. Compare the observed frequencies
with those seen through weights $1/n$. At a fixed support set and
a constant predictor the optimum is

$$
p_m=\frac{\sum_i w_i\,1[m_i=m]}{\sum_i w_i}.
$$

The effect changes if many settlements share a proposal. Keep
the whole owner's $n$ in the first weighting. A lone option has
no decision term. Include all party and collateral price draws in
$n$ but exclude them from the count of settlement mode decisions.

Fit a small residual head on each frozen pooled model. Change only
the ordinary mode probabilities at these decisions. Add the same
offset to every destination within a mode. Cancel that offset
exactly in the decoder's conditional control logits. Verify with
likelihood replay. Neither menus nor assignment rules change.

* Compare the original weighting, rescaled to unit mean, with
  equal votes per deciding settlement. Include the two simple
  empirical frequency controls. Use the same labels, batches,
  initialization, architecture, optimizer and number of passes.
* Test an explicit opening ledger with every owned settlement,
  then an auxiliary readout predicting first people and food,
  final people, exchange and infrastructure labor by mode from
  the same training data. Test a learned link from the predictions
  into the mode logits and silence it at fixed weights. The data
  are averages over the available exploration profiles that chose
  each mode. Some modes were unobserved in a given opening. Mask
  these **only in the target**. This is a conditional forecast of
  program outcomes under the exploration distribution. Work,
  prices and even other camps can change with the mode.
* Before any training, freeze the inspections at 83. Keep the two
  earlier fit streams and initializations 73 and 79. Use eight passes,
  32 settlements per batch, AdamW at .003. Preserve the original
  public queries and keyed draws. Compare actual submissions,
  service, workforce, first and second population and exchange.
  Include the original underlying policies and simple pooled
  controls. This tests an adaptation of a real action head without
  a winner-takes-all planner. No change to the native simulator or
  the exact summed likelihood used for replay.

This does not presume moving is wrong. The [earlier mobility
intervention](THREE_GRAPH_MOBILITY.md) reduced population at
some early starts. A correction in conditional frequency need
not correct physical outcomes.

## What the fitted policies saw

The 640 training openings had **552** settlement mode choices with
an economic option and at least one other mode. The teacher is the
sampled program maximizing first residents and then food, with the
earlier deterministic tie rule. The inspector at 83 has 315 such
decisions across 384 openings. Count an active settlement separately
even if it shares an owner. Do not treat all 552 as independent games.

| Fit | Dispatch | Economy | Move | Economy fraction | Effective fraction with inverse length |
|---|---:|---:|---:|---:|---:|
| Continents | 17 | 78 | 21 | 67.2% | 11.9% |
| Pangaea | 17 | 82 | 17 | 70.7% | 13.2% |
| Trading towns | 0 | 288 | 32 | 90.0% | 31.0% |
| All | 34 | 448 | 70 | 81.2% | 19.9% |

The average number of scored draws in the winning owner's
program was 5.82 for dispatch, **100.41 for economy**, and
5.83 for moving. In a mean of per-program mean log probabilities,
the many choices inside an economic plan therefore reduced the
weight on choosing the economy in the first place. This is the
coefficient on one log-probability term, before network derivatives,
clipping, and optimizer state. The measured coefficient demonstrates
the objective distortion. It does not identify every cause of a
bad workforce or a lost village.

## What the correction changed

At inspection, the economic mode won **245 of 315** comparable
choices (77.8%). Here are mean predicted probabilities and the
teacher's negative log likelihood across all three modes in nats.
Each pair of starts gets equal weight. The two frequency controls
use the training votes conditional on the legal support. They give
an unobserved legal category a mass of one millionth of a vote,
and never add an unavailable mode.

| Adaptation | Graph probability | Flat probability | Combined probability | Graph loss | Flat loss | Combined loss |
|---|---:|---:|---:|---:|---:|---:|
| Fitted pooled baseline | .301 | .301 | .359 | 1.121 | 1.183 | .985 |
| Inverse length frequency | .211 | .211 | .211 | 1.406 | 1.406 | 1.406 |
| Equal frequency | .783 | .783 | .783 | .615 | .615 | .615 |
| Learned, inverse length | .216 | .426 | .246 | 1.417 | 1.218 | 1.437 |
| Learned, equal | .779 | .827 | .803 | .602 | .694 | .602 |
| Equal plus ledger | .796 | .825 | .818 | .629 | .707 | .637 |
| Plus physical predictions | .794 | .817 | .799 | .617 | .651 | .620 |
| Explicit return link | .790 | .815 | .794 | .618 | .652 | .621 |
| Same fit, link muted | .783 | .818 | .793 | .605 | .625 | .598 |

The matched learned weighting comparison keeps both initializations,
frozen representations, widths, offsets and sample orders paired.
The main change came from the weight. The direct link is inserted
only at the ordinary categorical draw. This realizes a constant
shift to all destinations of the same mode, without changing the
shared row used for work, crew size, price and other conditional
choices. The [replay test](../tests/test_gate_weight.py) compares
each remaining conditional term in the original trace. The independent
frequency control uses the same lower-level learned actor, so its
eventual economic outcome can differ across architectures.

On the unfamiliar Archipelagos map 62.5% of inspected teachers ran
the economy. The equal-weight learned heads predicted 75.3%, 76.5%
and 74.2% for graph, flat and combined. The return link moved these
to 68.6%, 70.0% and 66.0%, respectively. Muting the link at fixed
weights improved the teacher likelihood in all three models on that
map and in the overall comparison. Matching a class frequency and
assigning high likelihood to the right individual choices differ.

### Conditional forecasting

Average absolute error of centered physical effects over 797
observed mode entries on decisions with at least two observed
modes. Center over those observed modes for grading. An unobserved
legal choice stays eligible at inference. The two amounts of food
and infrastructure work use the [existing physical
normalization](../src/anthropocene_rl/three_graph/landscape_data.py#L61-L92).
Infrastructure is labor over both decisions divided by exposure.
Exchange is a count of external transactions.

| Linked policy | First residents | First food | Final residents | Exchange | Infrastructure |
|---|---:|---:|---:|---:|---:|
| Predict no change | .0817 | .3352 | .1091 | .1168 | .00229 |
| Graph | .0547 | .2811 | .0775 | .1424 | .00152 |
| Flat | .0530 | .3150 | .0786 | .1424 | .00149 |
| Combined | .0535 | .3001 | .0774 | .1412 | .00148 |

The structured return heads learned a useful population and food
contrast. They missed the zero baseline on exchange. They predict
a mixture of staffing, prices and work under each of the sampled
modes. Separate price interventions have a cleaner interpretation.

See [the report](../evidence/three-graph-elder/opportunity/gate-weight.json)
and [the per-decision predictions](../evidence/three-graph-elder/opportunity/gate-weight.npz).
Recompute the report from the arrays with `gate_report.summary`.
