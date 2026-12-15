# Can the Elder learn what a cut in tool orders costs?

## Protocol before generating new edits

In the [first experiment](THREE_GRAPH_TEXTILE_INPUTS.md), none of the
fitting programs lacked hand-tool orders. Every neural model struggled
to estimate what happened on removal, even when choosing good workers.
Is this a gap in the types of decisions practiced, a gap in the target,
or a consequence of the frequency of unchanged outcomes?

This diagnostic adds training interventions, keeping the original
491 fitting openings on streams 73 and 79 and the 275 inspection
openings on 83. Inspect full removal on those same openings again.
Also collect an **unseen size of edit**, reducing the order to one
quarter of its original amount. The quarter orders never enter
training, statistics or a choice of settings. The original inspection
openings and full cancellations have already been examined.
Interpolation of a scalar amount may differ from learning that
a prerequisite no longer participates. Do not count cases from one
opening as independent worlds. No tuning, selection or new reward.

### Comparisons

* Preserve the original crew menu and all other heads including trade.
  For fitting collect the order without HandTools for every crew, and
  repeat the unchanged proposal for verification. At inspection add
  the quarter orders with the item in its original position. Bind the
  public forecast at every crew. Require full original request,
  price, population, execution and funding parity at the reference.
* Keep the same three frozen state encoders, both initializations,
  role inputs, request, bands and capacity views. Use the same
  number of optimizer steps, batch order and openings. Report the
  change in label volume. Reproduce the **intact** fit. In **exposed**
  give both lists equal weight in each update to the same level,
  centered level and dedicated labor opportunity losses. In **paired**
  add the squared error on the difference in level predictions
  between the two lists for the same role. Scale both targets in
  training units. These two fits see identical labels.
* Separately predict the signed change in the fulfilled fraction
  directly. Compare squared and absolute error objectives. Use
  both public proposals, sharing the opening and providing the
  initial inputs and signed difference. This comparison changes
  representation and target together. Repeat with zero and with
  the public midpoint difference as the initial answer, adding
  a learned correction. Never use the realized intact amount to
  score the edited plan. Direct effects answer a specific physical
  question. They are not general scores for an arbitrary program.
* Keep a zero-change estimate, the native midpoint, the optimistic
  calculation, and mean, nearest, ridge, role interactions and
  trees. Evaluate simple regressors both on the enlarged level
  dataset and directly on the change. Keep observation and target
  scaling on fitting examples. No model sees the technology state
  by inference from a postdecision outcome.

### Measurements

The common target is the change in first cloth output divided by
the unchanged cloth request. Weight each opening equally, splitting
its weight over eligible crews. Measure absolute error and root mean
square error, and decompose absolute error into contributions from
changed and unchanged outcomes. Report the two directions separately
and compare with a tie or constant direction. Keep physical-unit
checks and the separate town, generated map and Archipelagos results.
Report cost of choosing between submitting and cutting an order in
units of cloth only, splitting ties. Keep the original comparison
of ranking workers under each intervention for the level fits.
Separate insufficient opportunity to change output from errors on
active choices. Zero outcomes are informative. A quarter order can
be sufficient to deliver everything the original order would have
delivered. No result on this pretraining target determines whether
the village should give up other resources for cloth.

### Measurement checks before fitting

The quarter order retains its position. Cancellation removes that
entry, changing some later ranks. The task therefore tests an unseen
edit type as well as an unseen relative amount. An absolute amount
can occur elsewhere. The direct training comparisons always present
the intact order first. Measure spurious changes when comparing each
intact program with itself, and the absolute sum of scores when
exchanging the order of a pair. Compare the quarter prediction
against three quarters of the predicted removal effect for the
same crew. This control uses only predictions.

The intact heads use the original scaling. For exposed and paired
use the union of the two fitting lists, with the same scaling and
labels. The extra pair loss reweights an existing difference since
the mean of two squared errors equals the squared mean error plus
one quarter of the squared difference. The direct inputs use the
fitting distribution of the intact vector and its signed change.
Use one common scale from fitting fraction changes for both direct
objectives and anchors. An anchor of the public midpoint always
provides a projection, including in the request view. Cap each
public midpoint by its own request before subtraction.

Limit predicted fractions to the interval from zero to one before
subtracting levels, and direct changes to the interval from minus
one to one. Report how often the latter clips. Use the resulting
change consistently for direction, error and choice. Exclude
realized levels from clipping. Keep the dedicated labor scores
within one list, since they can have different offsets across
lists. Check changes that leave the public production band fixed
separately.

### A check on signed changes before fitting

Keep the original direct answer primary. Test two algebraic checks
on exactly the same predictions for every model. A signed change
$D(a,b)$ should vanish for an unchanged order and negate on
exchanging the two orders. Compare the original estimate with
$D(a,b)-D(a,a)$ and with $(D(a,b)-D(b,a))/2$. Apply the checks
before clipping the resulting difference to the feasible range.
Both use a second forecast call, with no additional observations or
training. A difference of two level predictions already satisfies
both identities. A direct model was given no reverse pairs during
fitting. A second call in that direction could make its answer
worse. These checks can detect dependence on the order in which
the proposals are presented, even when a direct head has very low
average error.
