# Consequences of public Elder orders

Read the [findings](../../../../docs/THREE_GRAPH_TRANSITION_RESULTS.md) and [experimental protocol](../../../../docs/THREE_GRAPH_STATE_PREDICTION.md) first. All files here are local diagnostic evidence. Training uses seeds 73 and 79. Seed 83 appears repeatedly in inspection. An opening, one candidate, one member of an initialization pair and one forecast horizon are different axes of a measurement. They are not independent samples.

## Which file answers which question?

Check the published [manifest](manifest.json) from the learner root with `PYTHONPATH=src python -m anthropocene_rl.three_graph.transition_manifest`. It records SHA-256 digests of this folder's data, all transition modules, the graph model and the local C# probe sources. Checks treat CRLF as LF for text files. Use the learner revision containing the measurements to resolve other imports. The manifest also records the Python and numerical library versions. Exact reproduction of weights may depend on the processor and linear algebra libraries.

| Question | Files | Caveat |
|---|---|---|
| Did we start from the same histories? | [histories](histories.json.gz), [fitting coverage](coverage-fit.json.gz), [inspection coverage](coverage-inspection.json.gz) | Coverage groups separate the common reference, six styles and six strengths or eight probes. The inspection coverage groups omit the extra adaptive slot and duplicate supplier futures. Use panel metadata for full counts. |
| What did the models see? | `decision-{fit,inspection}.npz` and `calendar-{fit,inspection}.npz`, with a matching `.json.gz` for each | Only the public state, action with bands and typed graph links go into the encoders. The files store outcomes alongside them for supervision and scoring. |
| What was the error for each fit? | [comparison.csv](comparison.csv), `{decision,calendar}-scores.json.gz` | CSV rows include all pairs of seeds for learned methods, controls and ablations. Full JSON reports include the 45 individual fields, grouping by age and history where applicable, standardizers, coverage, masks, fit traces and weight hashes. |
| How much do large villages matter? | [map-origins.csv](map-origins.csv) | `per_100` averages each opening's regret per 100 initial residents. `per_100_pooled` divides total regret by total starting population and multiplies by 100. Each origin keeps the four correlated prehistories together. |
| Did the order matter? | `{decision,calendar}-alignment.json.gz`, `{decision,calendar}-reversals.json.gz` | Compare with predicting no effect, reassigning the scores to different actions and always preferring one occupation. Swapping peers is possible on maps. |
| Could the model have memorized a program? | [Public dose assignments](program-strengths.npz), `{decision,calendar}-matching.json.gz` | Each group contains owners in one save with the same transfer fractions. Reassignment within each named strategy preserves its identity and dose. Only the table controls get a label. |
| What if only the focal owner changes? | [unilateral panel](unilateral.npz), [intervention metadata](unilateral.json.gz), `single` and `jointMatched` results in decision alignment | Eighteen selected owners, all peers on continuity for the isolated intervention. Separate native-peer comparisons live in [hindsight](hindsight.json.gz). |
| How much advice do public bands provide? | [Food projections](public-food.json), `no-preview` rows in the short study | Magnitudes are coarse planning advice for a plan. End-of-interval measurements include effects beyond its scope. |
| Can a policy anticipate the supplier? | [Unannounced change bounds](unannounced.json), `revisit-{fit,inspection}.npz` with matching metadata, [revisit scores](revisit-scores.json.gz) | Identical initial inputs must have identical predictions. Later observations and subsequent proposals can both change. |
| What if there is a real cattle market? | `cattle-{fit,inspection}.npz` with metadata, [cattle forecasts](cattle-forecasts.npz), [cattle scores](cattle-scores.json.gz) | Separate fixture. One seller and one buyer have explicit terms. A receipt counts animals transferred regardless of direction. |
| Do the scores transfer? | [prior inputs](prior-inputs.npz), [forecasts](prior-forecasts.npz), [results](prior-scores.json.gz), [old actions and outcomes](../preview.npz) | Use the old offsets and the first-population objective. Uniform credit among exact maxima applies only in this retrospective comparison. |
| What happens after the selected orders execute? | [deployments.csv](deployments.csv), [live trajectories](live-ledgers.json.gz), [paired comparisons](live.json), [hindsight menus](hindsight.json.gz) | One score per real WEGO submission. First exact maximum wins. The fully resolved hindsight path has additional information and never trains the models. |
| Are the next forecasts accurate after repeated play? | [repeated populations](repeated-people.npz), [replay and drift](repeated-scores.json.gz), [refused native comparisons](repeated-errors.json.gz) | The `live` score columns contain the local reference and selected order on `selector_index` rows. The three population columns contain the joint reference, actual joint selection and native, as named in `outcomes`. Individual predictor arrays apply only to `script_index` rows. Only the actual selection is continued. A refused native comparison affects the native pair count. |
| Is it the posted price or the rest of the order? | [Crossed inputs and outputs](cross-panel.npz), [crossing metadata](cross-panel.json.gz), [forecasts](cross-forecasts.npz), [scores](cross-scores.json.gz) | Crosses seven orders and seven price schedules. On maps other owners also change. The neutral schedule is local to the owner being scored. |
| What can history reveal when the supplier has already changed? | [Fixed orders](fixed-quotes.npz), [forecasts](fixed-quote-forecasts.npz), [scores](fixed-quote-scores.json.gz), `supplier-{fit,inspection}.npz` with metadata, [supplier forecasts](supplier-incoming.npz), [scores](supplier-scores.json.gz), [supplier.csv](supplier.csv) | Previous receipts are private to the submitting camp. The extra supplier test changes training history and access to per-commodity details independently. A new reversal is hidden. |
| Is the cattle bid decodable at intermediate prices? | `bid-{inspection,floor}.npz` with metadata, [forecasts](bid-forecasts.npz), [scores](bid-scores.json.gz) | The fitted readouts only see fitting prices. The main check varies hidden seller terms at each bid. The floor check fixes the ask at 140 and varies the bid around 150. |
| What if the Elder looks further ahead? | `{decision,calendar}-paths.json.gz` and `{decision,calendar}-distance.json.gz` | Compare the same first proposal with the common continuation and, for the short horizons, with repeated planning. Physical time starts at the intervention. |
| Does it help to offer access to raw materials? | `crafts-{fit,inspection}.npz` with metadata, [people](crafts-people.npz), [scores](crafts-scores.json.gz), [crafts.csv](crafts.csv) | Staffing, orders and material extraction vary independently where available. The triple is omitted in training. `full` excludes openings where the combined request aliases an original option or any of the eight corners coincide. |
| Does that change live outcomes? | [Service measures](crafts-services.csv), [ledgers](crafts-ledgers.json.gz), [paired results](crafts-play.json.gz), [chosen scores and receipts](crafts-flows.json.gz) | Compare menu expansion at fixed weights and exposure to additional orders at fixed menu. The primary replay duplicates the original histories for extra measurements. Each record in the flows file corresponds to the ledger at the same index. |
| Can we predict the steps between an order and usable production? | `services-{fit,inspection}.npz` with metadata, [service readouts](services-readouts.npz), [scores](services-scores.json.gz), [services.csv](services.csv) | Diagnostic regression on frozen predictions. The inputs omit teacher identity. These are the one-intervention factorial branches with the common continuation. |
| Can less material preparation free labor for fixed assembly? | [Housing panel](housing.npz) with [branch audit](housing.json.gz), [predictions](housing-predictions.npz) and [scores](housing-scores.json.gz) | The reference is the original all-three program. The order of the other slots is priority, quantity limit and both. The `output` and `bands` axes use `goods` for first-settlement gross production. The `y` axis uses the 45 primary targets. Saved model forecasts are standardized changes on the five listed `targets`. |

## Reading the archive

`supplier.csv` distinguishes the price grid at inspection from results pooled across grids. `buyer`, `buyerStable` and `buyerReversal` measure the high versus low buyer valuation with a changed, steady and newly reverting supplier. A rise means the supplier values food more highly. It need not mean the buyer receives more food. The supplier's rule also changes other valuations. On the production side, `observed_housing` is the denominator for the ratio `housing`. The stock `Housing` uses a separate column. Newly created settlements can have stocks without a previous service reading.

A score key such as `varied-transformer-full-73` specifies the training interventions, encoder, objective variant and initialization. `attention-average` averages scores from the paired graph and transformer models, while `combined` is one fitted network containing graph and flat pathways. `blind` is a fitted state-only ridge regression. `common-persistence-full-0` is a zero change for each transformed target. The suffix 0 is bookkeeping for a model with no fit.

The service predictions are in transformed **level** units. Invert with [the opening-only scales](../../../../src/anthropocene_rl/three_graph/transition_service_readout.py) before calculating physical differences. The `selected` array gives the original factorial indices. `Housing` means gross assembly output in this supplementary receipt panel, closing inventory in the primary panel, and `housing` measures coverage in both. The service readouts use `decision` and `crafts` for the two sources of frozen forecasts, `random` for untrained weights and `public` for direct feature controls.

* The `y` array is ordered by public opening, **local** option, horizon and field. A NaN is unobserved. A missing value never indicates that a good was physically absent. `years` measures realized time from submission. `date` is the physical time at that opening.
* `names`, `targets` and `horizons` are the axis keys. On maps, `branch` is the inverse permutation from local option to the physical all-village profile. Use `hashes` for the actual local request. Public encoding is a lossy compression of some orders.
* `{decision,calendar}-people.npz` stores the standardized population changes by run name. A positive score means predicted growth. Inverting within an opening and horizon preserves rank before clipping. Look at `populationChoice` for realized regret in people, with every original option present. The single-step-only fits have one forecast horizon.
* In the comparison CSV, `state_mae` and `effect_mae` are means over observed standardized cells. Population errors and regret are counts. `response_correct` is the numerator for direction on material population changes. Zero predictions have no directional credit. Retrieval gives fractional credit to tied nearest candidates. All denominators count rows of this specific panel.
* `metadata` records the deterministic fitting setup and model fingerprints. The compressed input panels can be used to repeat the fits. The Git checkout contains neither Python pickles nor trained model binaries for this study. Rebuilding native trajectories requires the [pinned host and historical controllers](../../../../docs/THREE_GRAPH_STATE_PREDICTION.md#regenerate-the-native-panels).
* The archived reference proposal `keep-3` was outside the short list at 381 of the 384 old openings. The models can query the public bands on that extra plan even when it is ineligible for selection. No realized reference label is used. The old native value is an external benchmark and can exceed the best offered value.

Run this from the learner repository root to check a published ranking in NumPy.

```python
from pathlib import Path
import gzip
import json
import numpy as np

root = Path("evidence/three-graph-elder/opportunity/transitions")
tag = "varied-transformer-full-73"
with gzip.open(root / "decision-scores.json.gz", "rt") as src:
    scores = json.load(src)
with np.load(root / "decision-inspection.npz", allow_pickle=False) as table:
    maps = np.char.find(table["key"], "-Towns-") < 0
    people = table["y"][maps, :, 0, list(table["targets"]).index("people")]
with np.load(root / "decision-people.npz", allow_pickle=False) as predictions:
    choice = predictions[tag][maps, :, 0].argmax(axis=1)
assert np.isfinite(people).all()
loss = people.max(axis=1) - people[np.arange(len(people)), choice]
reported = scores["results"][tag]["values"][0]["maps"]["populationChoice"]
assert reported["n"] == len(loss)
np.testing.assert_allclose(loss.mean(), reported["regret"])
print("Mean people missed per map opening", loss.mean())
```
