# What if the Elder optimized one economic quantity at a time?

The [end inspection](../../../../docs/THREE_GRAPH_DAGGER_RESULTS.md) tests a policy that always pursues first-step population. A different test asks whether the forecasts can identify the order that would deliver the most fish, grow the herd or meet another specific need. We can answer from [existing scores](inspection.npz) and [recorded native alternatives](visits/inspection/rotation-0.npz). No policy played this way in the six-decision evaluation.

The [delayed questions](../../../../docs/THREE_GRAPH_DAGGER.md#separate-test-of-delayed-economic-feedback) were specified before fitting these checkpoints. Both **Dose** and **Mechanisms** use the same DAgger examples, initialization, updates and coefficient of 0.00625 on the first population winner set. Mechanisms adds seven further sets, each at the same coefficient, one per second-decision quantity. All models still learn the broad forecast task. The comparison changes both the total classification weight and its content. The single-program and reassignment checks on these auxiliary targets are exploratory extensions after inspection.

## Gains over continuity

For each target separately, select the highest **forecast** of that target, then use the corresponding **realized native outcome**. Subtract the realized outcome under continuity on the same menu and average in the original units. Higher is better for this one question. “People now” uses the first decision and every other row uses two decisions, with the specified continuation on the second. Population and herd counts are endpoints. Food and fish are cumulative flows. Coverage and adequacy are rates. Use all 144 scripted map decisions except housing, where 110 have complete labels. All 72 town decisions qualify. Zero effects stay in the averages.

* **Available** is the mean improvement if each order could be chosen with hindsight. **Best fixed** applies one named program everywhere, optimized in hindsight for that row and domain.
* **Reassigned** is the exact expected gain if Mechanisms kept its choice mix but assigned names independently of the current village within the same starting age or town decision number. Each public program is generated at its destination. This preserves changes due to prerequisites.
* **Better / tied / worse** counts how Mechanisms did against Dose in the eight matched comparisons of mean gain, one per encoder and initialization. An absolute difference at most $10^{-9}$ counts as tied. Values close to one another may round to the same number.

### Maps

| Target | Available | Best fixed | Dose | Mechanisms | Reassigned | Better / tied / worse |
|---|---:|---:|---:|---:|---:|---:|
| People now | 63.63 | 36.21 | 19.04 | 11.55 | -23.62 | 2 / 0 / 6 |
| People later | 115.72 | 31.58 | -1.59 | -1.51 | -33.64 | 3 / 0 / 5 |
| Food imported | 85.7 | 48.7 | 20.3 | 34.3 | 36.9 | 6 / 0 / 2 |
| Gross food produced | 7246.0 | 963.7 | -3374.8 | -2507.9 | -4145.6 | 6 / 0 / 2 |
| Herd size | 2.33 | 1.99 | 1.36 | 1.96 | 1.24 | 7 / 0 / 1 |
| Fish harvest | 2377.8 | 1153.2 | 239.9 | 1219.1 | 638.4 | 8 / 0 / 0 |
| Civic coverage | 0.0736 | 0.0548 | 0.0520 | 0.0564 | 0.0386 | 7 / 0 / 1 |
| Housing adequacy | 0.0773 | 0.0528 | 0.0551 | 0.0571 | 0.0289 | 6 / 0 / 2 |

### Towns

| Target | Available | Best fixed | Dose | Mechanisms | Reassigned | Better / tied / worse |
|---|---:|---:|---:|---:|---:|---:|
| People now | 0.0556 | 0.0556 | 0.0556 | 0.0556 | 0.0496 | 0 / 8 / 0 |
| People later | 0.3056 | 0.2361 | 0.0868 | 0.1962 | 0.1817 | 7 / 0 / 1 |
| Food imported | 23.54 | 20.86 | 18.66 | 20.41 | 20.41 | 8 / 0 / 0 |
| Gross food produced | 95.07 | 36.15 | 16.63 | 41.73 | 10.94 | 8 / 0 / 0 |
| Herd size | 0.0972 | 0.0972 | 0.0365 | 0.0972 | 0.0931 | 8 / 0 / 0 |
| Fish harvest | 60.45 | 58.99 | 7.00 | 58.85 | 54.62 | 8 / 0 / 0 |
| Civic coverage | 0.7111 | 0.6970 | 0.6802 | 0.6988 | 0.6638 | 6 / 1 / 1 |
| Housing adequacy | 0.0523 | 0.0141 | -0.0012 | -0.0237 | -0.0239 | 0 / 0 / 8 |

## How much depends on the state?

**Fishing.** In every matched pair extra supervision improved selection for fish in both domains. Mean map gain increased from 240 to 1,219. Applying `water` to every map opening gained 1,153. Five of the eight Mechanisms fits did better than this fixed strategy and all eight beat reassignment. On towns the fixed strategy's 58.99 slightly exceeded the average learned gain of 58.85. A large improvement over the earlier model can still be close to the result of a simple rule.

**Trade.** On towns, Mechanisms chose `merchant` in 575 of 576 import-maximizing selections. The original mix gave 20.4132 additional food. Reassignment gave 20.4143. Repeating `high-test` gave 20.8632. When the deployed first-population rule chose the order, the corresponding mean change was +0.78. A useful forecast of which term attracts more food tells us little about when to buy, what to give up, or when a seller will change terms.

**Production.** On towns the learned gain of 41.73 beats the best fixed program, `water` at 36.15, and the reassigned mix at 10.94. This advantage held against the fixed program on six of eight pairs. The map result reversed. Even when explicitly selecting for two-step food output, Mechanisms lost 2,508 units versus continuity on average. Each architecture's mean was negative. This is a failure to rank economic alternatives on that panel.

**Housing.** Towns went backwards against Dose on all eight pairs. Mechanisms chose `capital` about 90% of the time. Its mean housing adequacy change of −.0237 is close to the reassigned result. On maps all eight Mechanisms fits beat the best fixed name. The two domains have very different elapsed years per decision. We cannot attribute this contrast to a particular cause.

### Ranking and magnitude can diverge

For map fish, teaching which order wins improved the ranking while **increasing** mean absolute error on the standardized differences from continuity, from about .096 for Dose to .181 for Mechanisms. Predicting no change scored .074. On towns the corresponding values are about .080, .199 and .039. The classification question checks which alternative does best. A policy weighing fishing against another need also needs a useful scale for benefits and losses.

<details>
<summary>Reconstruct the two tables with the published inputs</summary>

Use the [learner diagnostic environment](README.md#check-the-results-without-a-simulator) with assertions enabled. Each line prints domain, quantity, label count, available gain, best fixed name and gain, Dose gain, a Mechanisms vector and the two non-tied counts. The vector contains selected gain, reassigned gain, standardized effect MAE and zero-effect MAE. The first two exclude incomplete menus. The last two use every observed, distinct alternative relative to continuity.

```python
from pathlib import Path

import numpy as np

from anthropocene_rl.three_graph import dagger_adaptation as adapt
from anthropocene_rl.three_graph import dagger_data as data

d = Path("evidence/three-graph-elder/opportunity/dagger")
panel = data.visits(d, "rotation", 0, "inspection")
x = panel.b
valid = panel.valid()
results = data.c.read(d / "inspection.json.gz")["records"]
with np.load(d / "inspection.npz") as bundle:
    runs = bundle["runs"].tolist()
    answers = bundle["questions"]

for domain, mask in (("maps", ~panel.town), ("towns", panel.town)):
    for j, (h, key, tol) in enumerate(data.TASKS):
        field = f"{key}-{data.H[h]}"
        y = x["y"][:, :, h, data.t.INDEX[key]]
        _, eligible = data.expert(y, valid, tol)
        use = mask & eligible
        gain = y[use] - y[use, :1]
        assert np.isfinite(gain).all()
        assert (x["names"][use] == x["names"][0]).all()
        stage = (x["step"][use] if domain == "towns"
                 else np.array([k.split("-")[2] for k in x["key"][use]]))
        best = gain.max(1)
        fixed = gain.mean(0).argmax()
        summary = []
        for arm in ("dose", "mechanisms"):
            rows = []
            for kind in data.KINDS:
                for seed in data.f.SEEDS:
                    run = f"{arm}-{kind}-{seed}-3"
                    scores = answers[runs.index(run), use, :, j]
                    pick = np.where(valid[use], scores, -np.inf).argmax(1)
                    chosen = gain[np.arange(len(pick)), pick].mean()
                    info = results[run]["cross"][domain]
                    entry = info["targets"][field]
                    assert np.isclose(chosen, entry["modelChange"])
                    assert np.isclose(best.mean(), entry["hold"])
                    # A constant denominator of 100 keeps differences in the original units.
                    audit = adapt.assignment(best[:, None] - gain, pick,
                                             np.full(len(best), 100.0), stage)
                    shuffled = best.mean() - audit["withinStage100"]
                    channel = info["channels"][str(data.H[h])][key]
                    rows.append([chosen, shuffled, channel["effect"], channel["size"]])
            summary.append(np.array(rows))
        dose, mechanisms = summary
        delta = mechanisms[:, 0] - dose[:, 0]
        print(domain, field, len(best), best.mean(), x["names"][0, fixed],
              gain[:, fixed].mean(), dose[:, 0].mean(), mechanisms.mean(0),
              (delta > 1e-9).sum(), (delta < -1e-9).sum())
```

</details>
