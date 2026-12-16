"""Recompute diagnostics from the published arrays, without a host or model files."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from anthropocene_rl.three_graph import transition_cattle as herd
from anthropocene_rl.three_graph import transition_drift as drift
from anthropocene_rl.three_graph import transition_refresh as market
from anthropocene_rl.three_graph import transition_tables as tables

f = tables.f
c = f.data.c
t = f.t
out = f.DEFAULT_OUT


def array(name):
    with np.load(out / name, allow_pickle=False) as file:
        return dict(file)


def evidence(name):
    return c.read(out / (name + ".json.gz"))


def test_old_regret_uses_the_requested_menu_and_exact_tie_policy():
    data = array("../preview.npz")
    meta = evidence("prior-scores")
    assert f.data.digest(out.parent / "preview.npz") == meta["prior"]
    assert f.data.digest(out / "prior-forecasts.npz") == meta["forecasts"]
    assert f.data.digest(out / "prior-inputs.npz") == meta["inputs"]
    estimates = array("prior-forecasts.npz")
    j = list(data["fields"]).index("first_people")
    starts = np.cumsum(np.r_[0, data["sizes"][:-1]])
    assert len(starts) == 384 and data["sizes"].sum() == 10424
    ref = data["slots"][:, list(data["menu"]).index("keep-3")]
    assert (ref >= data["old"]).sum() == meta["referenceOutsideOriginal"]
    for key, forecast in estimates.items():
        assert np.isfinite(forecast).all()
        for menu, col in (("original", "old"), ("extended", "sizes")):
            losses = []
            for start, n in zip(starts, data[col], strict=True):
                y = data["truth"][start : start + n, j]
                z = forecast[start : start + n]
                losses.append(float(y.max()) - float(y[z == z.max()].mean()))
            assert np.mean(losses) == pytest.approx(
                meta["results"][menu]["pooled"][key][1], abs=1e-7
            )


def test_cattle_detection_replays_the_first_sale_and_uses_no_future_dose():
    meta = evidence("cattle-scores")
    raw, checksum = herd.load(out, True)
    assert checksum == meta["inspection"]
    assert f.data.digest(out / "cattle-forecasts.npz") == meta["sha256"]
    forecasts = array("cattle-forecasts.npz")
    scale = np.array(meta["scale"])
    units = t.units(raw["opening"], raw["scheduled"], raw["horizons"], False)
    animals = t.INDEX["animalsTraded"]
    assert tuple(meta["actions"]) == herd.OPTIONS
    actual = raw["y"][:, :, :, animals]
    assert not actual[:, :, 0].any()
    assert not actual[:, herd.OPTIONS.index("low"), 1].any()
    assert (actual[:, herd.OPTIONS.index("buy"), 1] > 0).all()
    for group, records in meta["results"].items():
        for name, metrics in records.items():
            values = forecasts[group + "-" + name]
            predicted = t.invert(values, raw["opening"], units, scale)[:, :, :, animals]
            for h, score in enumerate(metrics):
                support = np.isfinite(actual[:, :, h])
                positive = actual[:, :, h] >= 0.5
                detected = predicted[:, :, h] >= 0.5
                row = score["animalsTraded"]
                assert row["valid"] == support.sum()
                assert row["detected"] == np.sum(positive & detected)
                assert row["false"] == np.sum(support & ~positive & detected)
                assert row["detectedByAction"] == (positive & detected).sum(0).tolist()


def test_visit_history_counts_and_disclosures_match_the_actual_visible_pairs():
    scores = evidence("revisit-scores")
    panel = market.Rolling(out, True)
    assert scores["inspection"] == panel.sha
    assert scores["fit"] == market.Rolling(out, False).sha
    for age in (0, 2, 4):
        i, j, same = panel.pairs(age)
        assert same.sum() == scores["sameInput"][str(age)]
        fixed = panel.data["hashes"][i] == panel.data["hashes"][j]
        for comparison in scores["results"].values():
            for run in comparison.values():
                for horizon in run:
                    row = horizon[str(age)]
                    assert row["unchangedRequests"] == fixed.sum()
                    if not age:
                        assert row["surprise"]["people"]["predicted"] == 0.0
                        assert row["surprise"]["foodIn"]["predicted"] == 0.0


@pytest.mark.parametrize("physical", [False, True])
def test_fitting_trace_and_published_decisions_cover_all_scheduled_runs(physical):
    prefix = f.study(physical)
    panel = f.Panel(out, physical, True)
    audit = evidence(prefix + "-scores")
    repeated = evidence(prefix + "-reversals")
    assert set(audit["results"]) == set(repeated["results"])
    assert repeated["inspection"] == panel.sha and list(panel.horizons) == repeated["horizons"]
    assert set(audit["metadata"]) == {r.name for r in tables.report.predict.runs(physical)}
    for planned in f.neural(physical):
        row = audit["metadata"][planned.name]
        assert len(row["trace"]) == row["steps"] == 768
        assert np.isfinite(row["trace"]).all()
        assert row["data"] == audit["inputs"][0]
    assert not np.any(np.isfinite(panel.data["years"]) & (panel.data["years"] <= 0))
    if physical:
        assert np.all(
            (panel.data["years"] >= np.asarray(panel.horizons)) | ~np.isfinite(panel.data["years"])
        )
    for name, a in repeated["results"].items():
        for region in a.values():
            for group in region.values():
                for rows in group.values():
                    assert len(rows) == len(audit["results"][name]["values"])
                    for row in rows:
                        assert (
                            row["n"]
                            >= row["positive"] + row["negative"]
                            >= row["correct"] + row["ties"]
                        )
                        assert row["auc"] is None or 0 <= row["auc"] <= 1
    sizes = []
    lines = tables.verify(out, physical, sizes)
    for filename, expected in (("comparison.csv", lines), ("map-origins.csv", sizes)):
        with (out / filename).open() as src:
            published = [row for row in csv.DictReader(src) if row["unit"] == audit["units"]]
        assert len(published) == len(expected)
        for row, record in zip(expected, published, strict=True):
            for k, v in row.items():
                if isinstance(v, float):
                    assert float(record[k]) == pytest.approx(v, rel=2e-8, abs=1e-9)
                else:
                    assert ("" if v is None else str(v)) == record[k]


def test_hindsight_never_uses_unsettled_per_owner_maxima():
    report = evidence("hindsight")
    live = evidence("live-ledgers")
    assert len(report["worlds"]) == 9
    for key, world in report["worlds"].items():
        assert len(world["owners"]) == 2 and len(world["steps"]) == 6
        prev = sum(x.get("people", 0) for x in live[key + "/native"]["initial"].values())
        for step in world["steps"]:
            assert step["opening"] == prev
            y = [z["people"] for z in step["arms"]]
            assert len(y) == 17 and step["pick"] == np.argmax(y)
            prev = y[step["pick"]]
        for item in world["owners"]:
            assert len(item["profiles"]) == len(report["slots"])


def test_deployed_and_repeated_forecasts_match_their_own_ledgers():
    report = evidence("repeated-scores")
    errors = evidence("repeated-errors")
    data = array("repeated-people.npz")
    assert f.data.digest(out / "repeated-people.npz") == report["people"]
    assert f.data.digest(out / "live-ledgers.json.gz") == report["source"]
    assert tuple(data["outcomes"]) == tuple(report["outcomes"]) == drift.OUTCOMES
    script, learner = data["script_index"], data["selector_index"]
    np.testing.assert_equal(np.sort(np.r_[script, learner]), np.arange(len(data["step"])))
    for tag in report["scripts"]:
        assert data[tag].shape == (len(script), 2)
        assert np.isfinite(data[tag]).all()
    assert np.isnan(data["live"][script]).all()
    assert np.isfinite(data["live"][learner]).all()
    assert (data["live"][learner, 1] >= data["live"][learner, 0]).all()
    assert len(report["replay"]) == 9 * len(drift.replay.POLICIES)
    rejected = {(row["key"], row["policy"], row["step"]) for row in errors["observations"]}
    assert len(rejected) == len(errors["observations"]) == 16
    assert errors["rows"] == 60
    assert sum(bool(row["invalid"].get("unseen")) for row in errors["observations"]) == 15
    assert sum(bool(row["invalid"].get("unreachable")) for row in errors["observations"]) == 1
    assert all("Pasture destination" in row["message"] for row in errors["observations"])
    assert len(data["policy"]) == 28591 and np.isnan(data["population"][:, 2]).sum() == 416
    assert all(gap == 0 for gap in report["maxDifference"].values())
    observed = set()
    for meta in report["replay"]:
        keep = (data["key"] == meta["key"]) & (data["policy"] == meta["policy"])
        for row in meta["log"]:
            cohort = keep & (data["step"] == row["step"])
            assert cohort.any()
            alternative = data["population"][cohort, 2]
            if row["nativeFailure"]:
                assert np.isnan(alternative).all() and row["durations"][2] is None
                observed.add((meta["key"], meta["policy"], row["step"]))
            else:
                assert np.isfinite(alternative).all()
    assert observed == rejected
    for policy, summary in report["own"].items():
        y = data["population"][data["policy"] == policy]
        assert len(y) == summary["all"]["n"]
        assert np.isfinite(y[:, 2]).sum() == summary["all"]["nativePairs"]
        assert np.mean(y[:, 1] - y[:, 0]) == pytest.approx(summary["all"]["observedGain"])
    counts = tables.deployment(out)
    assert len(counts) == len(json.loads((out / "live.json").read_text())["worlds"]) * 9


def test_bid_floor_and_interior_predictions_have_one_score_per_buyer():
    from anthropocene_rl.three_graph import transition_readout as readout

    report = evidence("bid-scores")
    original = array("bid-inspection.npz")
    control = array("bid-floor.npz")
    y = original["y"]
    np.testing.assert_equal(original["key"], control["key"])
    assert f.data.digest(out / "bid-inspection.npz") == report["source"]
    assert f.data.digest(out / "bid-floor.npz") == report["floor"]
    assert f.data.digest(out / "bid-forecasts.npz") == report["forecasts"]
    assert not evidence("bid-inspection")["failures"] and not evidence("bid-floor")["failures"]
    assert readout.bounds(y[:, 1:-1]) == report["innerLimits"]
    assert report["innerLimits"]["groups"] == 324
    np.testing.assert_equal((control["y"] > 0).sum(0)[:, 0], [0, 0, 36, 36, 36])
    for bid in (141, 164):
        np.testing.assert_equal(
            control["y"][:, list(control["bids"]).index(bid), 0],
            y[:, list(original["bids"]).index(bid), 0],
        )
    train, held = report["shapes"]
    for tag, flat in array("bid-forecasts.npz").items():
        x = flat[np.prod(train) :].reshape(held)
        q = x[:, len(herd.OPTIONS) :]
        assert q.shape[1] == len(original["bids"]) + len(control["bids"])
        stats = report["results"][tag]
        actual = readout.quotes(y, q[:, : len(original["bids"])])
        assert {str(k): v for k, v in actual.items()} == stats["quotes"]
        assert (
            readout.crossing(control["y"][:, :, 0], q[:, len(original["bids"]) :]) == stats["floor"]
        )


def test_quote_control_keeps_exact_request_and_reference_at_the_previous_receipt():
    from anthropocene_rl.three_graph import transition_quotes as quotes

    b = array("fixed-quotes.npz")
    report = evidence("fixed-quote-scores")
    assert f.data.digest(out / "fixed-quotes.npz") == report["inputs"]
    assert f.data.digest(out / "fixed-quote-forecasts.npz") == report["predictions"]
    pairs = dict(quotes.pairs(b, herd.topology(b)))
    for age, (i, j, mask, identical) in pairs.items():
        assert int(mask.sum()) == {2: 108, 3: 102, 4: 84}[age]
        np.testing.assert_equal(b["previousTrade"][i[identical]], b["previousTrade"][j[identical]])
        assert np.all(b["hashes"][i, 0][mask.any(axis=1)] == b["hashes"][j, 0][mask.any(axis=1)])
    y = b["y"][:, :, :, quotes.IX]
    q = np.broadcast_to(b["previousTrade"][:, 0, None, None] * [1, 2], y.shape)
    assert json.loads(json.dumps(quotes.stats(y, q, pairs))) == report["results"]["lastReceipt"]
    forecasts = array("fixed-quote-forecasts.npz")
    for name, z in forecasts.items():
        i, j, _, _ = pairs[2]
        np.testing.assert_equal(z[i], z[j])
        assert report["results"][name]["2"][0]["fixed"]["predicted"] == 0


def test_crossed_forecasts_use_the_same_public_terms_and_reproduce_the_original_actions():
    from anthropocene_rl.three_graph import transition_cross_report as g

    report = evidence("cross-scores")
    original = f.Panel(out, False, True)
    b, signature = g.load(original, out)
    assert report["grid"] == signature
    assert report["forecasts"] == f.data.digest(out / "cross-forecasts.npz")
    features = array("cross-forecasts.npz")
    assert features.pop("source") == signature
    assert features.pop("scale").shape == (2, 3)
    assert set(features) == set(report["results"])
    j = b["index"]
    same = g.same_terms(original.data["request"][j, : g.N])
    assert same[:, g.Q, g.Q].all()
    assert np.count_nonzero(same.all((1, 2))) == 4
    for name, z in features.items():
        duplicate = np.broadcast_to(z[:, g.Q, g.Q][:, :, None], z.shape)
        np.testing.assert_equal(z[same], duplicate[same])
        for title, mask in (("towns", original.town[j]), ("maps", ~original.town[j])):
            for k, row in enumerate(report["results"][name][title]):
                actual = b["y"][mask, :, :, k, 0]
                prediction = z[mask, :, :, k, 0]
                assert (
                    g.scoring.ranking(actual[:, g.Q, g.Q], prediction[:, g.Q, g.Q])
                    == row["original"]
                )
                assert g.scoring.ranking(actual[:, :, 0], prediction[:, :, 0]) == row["neutral"]
                paid = actual[:, g.Q, g.Q]
                old = prediction[:, g.Q, g.Q].argmax(1)
                new = prediction[:, :, 0].argmax(1)
                delta = np.take_along_axis(paid, new[:, None], axis=1) - np.take_along_axis(
                    paid, old[:, None], axis=1
                )
                assert row["atOriginalTerms"] == dict(
                    observed=len(delta),
                    gains=int((delta > 0).sum()),
                    losses=int((delta < 0).sum()),
                    absolute=np.mean(abs(delta)),
                    signed=np.mean(delta),
                )
                if not k:
                    first = b["y"][mask, :, :, 0]
                    np.testing.assert_equal(first, np.broadcast_to(first[:, :, :1], first.shape))
                assert (
                    np.count_nonzero(
                        prediction[:, g.Q, g.Q].argmax(1) != prediction[:, :, 0].argmax(1)
                    )
                    == row["choiceChanged"]
                )


def test_supplier_forecasts_respond_to_the_previous_receipt_and_never_to_a_hidden_reversal():
    from anthropocene_rl.three_graph import transition_supplier_report as h

    report = evidence("supplier-scores")
    data, digest = h.study.data.load(out, f.Panel(out, False, True))
    assert digest == report["inspection"]
    assert f.data.digest(out / "supplier-incoming.npz") == report["forecasts"]
    assert all(not entry["errors"] for entry in evidence("supplier-inspection")["settings"])
    predictions = array("supplier-incoming.npz")
    y = data["y"][..., h.IX]
    expected = set()
    for g in range(len(h.study.sup.GRIDS)):
        for _, i, j, k in h.grid_pairs(data, g):
            np.testing.assert_equal(y[j, :, 0], y[k, :, 0])
            np.testing.assert_equal(data["request"][j], data["request"][k])
            assert h.matched(data, i, j).any()
    for condition, results in report["results"].items():
        for tag, trial in results.items():
            if condition == "common":
                z = np.zeros_like(y)
                if tag == "lastReceipt":
                    z = np.broadcast_to(
                        data["receipts"][:, h.study.data.FOOD, 0, None, None] * np.asarray(h.H),
                        y.shape,
                    )
            else:
                key = condition + "/" + tag
                expected.add(key)
                z = predictions[key]
                assert z.shape == y.shape and np.isfinite(z).all()
            assert h.trade(data, z) == trial["trade"]
            if "byGrid" in trial:
                for k, row in enumerate(trial["towns"]):
                    assert (
                        sum(group[k]["populationChoice"]["n"] for group in trial["byGrid"])
                        == row["populationChoice"]["n"]
                    )
    assert expected == set(predictions)
    training = report["fit"]
    for seed in ("73", "79"):
        batches = {k: v["batches"][seed] for k, v in training.items()}
        assert {v["menus"] for v in batches.values()} == {4 * f.STEPS}
        assert len({v["currentHigh"] for v in batches.values()}) == 1
        for name, counts in batches.items():
            assert (counts["changes"] > 0) == h.study.CONDITIONS[name][0]


@pytest.mark.parametrize("physical", [False, True])
def test_longer_selections_match_the_ledger_and_rank_the_same_owners(physical):
    from anthropocene_rl.three_graph import transition_distance as timing

    name = f.study(physical)
    meta = evidence(name + "-distance")
    trials = evidence(name + "-paths")
    report = evidence(name + "-scores")
    history = evidence("live-ledgers")
    outcomes = json.loads((out / "live.json").read_text())["worlds"]
    panel = f.Panel(out, physical, True)
    assert meta["paths"] == f.data.digest(out / (name + "-paths.json.gz"))
    assert meta["forecasts"] == f.data.digest(out / (name + "-people.npz"))
    assert meta["live"] == f.data.digest(out / "live-ledgers.json.gz")
    assert panel.sha == meta["inspection"]
    assert len({(q["key"], q["policy"], q["distance"]) for q in trials}) == len(trials)
    expected = 3 if physical else 9
    assert len(trials) == expected * 3 * len(timing.probe.POLICIES)
    with np.load(out / (name + "-people.npz"), allow_pickle=False) as estimates:
        models = {
            policy: timing.estimate(report, physical, policy, estimates)
            for policy in timing.probe.POLICIES
        }
    for trial, case in zip(trials, meta["cases"], strict=True):
        source = history[trial["key"] + "/native"]
        check = timing.inspect(panel, report, models[trial["policy"]], outcomes, trial, source)
        assert check == case
        assert physical == ("repeated" not in case)
        ledgers = trial["continuation"]["steps"]
        if physical and case["continuation"]["complete"]:
            target = trial["year"] * trial["distance"]
            spent = sum(row["duration"] for row in ledgers)
            assert spent - ledgers[-1]["duration"] < target <= spent
    for policy in models:
        for index in timing.probe.indices(physical):
            value = panel.horizons[index]
            subset = [q for q in meta["cases"] if q["policy"] == policy and q["distance"] == value]
            assert len(subset) == expected
            assert timing.comparisons(subset) == meta["results"][policy][str(value)]


def test_material_training_omits_the_triple_and_compares_the_same_population_menu():
    from anthropocene_rl.three_graph import transition_craft_report as study

    panel = f.Panel(out, False, True)
    meta = evidence("crafts-scores")
    b, source = study.study.data.load(out, panel)
    assert source == meta["inspection"]
    assert f.data.digest(out / "crafts-people.npz") == meta["population"]
    groups = study.groups(b, panel)
    assert meta["cohorts"] == {k: int(mask.sum()) for k, mask in groups.items()}
    assert groups["full"].any()
    np.testing.assert_equal(groups["young"].astype(int) + groups["middle"] + groups["late"], 1)
    train = study.study.Panel(out)
    assert train.sha == meta["fit"]
    assert train.data["request"].shape[1] == 7
    assert "all-three" not in array("crafts-fit.npz")["names"]
    for seed in f.SEEDS:
        draws = train.samples(seed)[:, :-4]
        assert int((draws % 2).sum()) == meta["draws"][str(seed)]
    del train
    people = study.study.union(panel, b, "y")[..., t.INDEX["people"]]
    assert people.shape == (len(b["index"]), 23, 4)
    choices = array("crafts-people.npz")
    assert set(choices) == set(meta["results"])
    for key, prediction in choices.items():
        assert prediction.shape == people.shape and np.isfinite(prediction).all()
        for cohort, mask in groups.items():
            if not mask.any():
                continue
            for h, summary in enumerate(meta["results"][key][cohort]):
                for label, indices in study.MENUS.items():
                    expected = study.score.ranking(
                        people[mask, :, h][:, indices], prediction[mask, :, h][:, indices]
                    )
                    assert expected == summary[label]["populationChoice"]
                selected = prediction[mask, :, h].argmax(1)
                assert (selected >= 16).sum() == summary["union"]["new"]
                assert (selected == 22).sum() == summary["union"]["triple"]
                pairs = summary["populationPairs"]
                assert len(pairs) == 7
                if h:
                    for term, target in (("joint", 0), ("addMaterials", 20)):
                        values = people[mask, 22] - people[mask, target]
                        scores = prediction[mask, 22] - prediction[mask, target]
                        change = (values[:, h] * values[:, 0]) < 0
                        hit = (values * scores) > 0
                        both = hit[:, 0] & hit[:, h]
                        assert pairs[term]["reversal"] == dict(
                            n=change.sum(), both=(both & change).sum()
                        )


def test_production_readouts_keep_receipt_coverage_and_every_later_maximum():
    from anthropocene_rl.three_graph import transition_craft_ledger as ledger
    from anthropocene_rl.three_graph import transition_production as audit

    report = evidence("crafts-play")
    ledgers = evidence("crafts-ledgers")
    flows = evidence("crafts-flows")
    assert f.data.digest(out / "crafts-ledgers.json.gz") == report["ledgers"] == flows["ledgers"]
    previous = evidence("live-ledgers")
    assert len(ledgers) == 9 * sum(len(audit.game.policies(g)) for g in audit.game.GROUPS)
    expected = []
    for item, trial in zip(ledgers, flows["records"], strict=True):
        audit.check(item, trial)
        tag = item["group"] + "/" + item["policy"]
        policy = item["policy"] if item["group"] == "primary" else "native"
        check = ledger.check(item, previous[item["key"] + "/" + policy])
        recorded = report["worlds"][tag][item["key"]]
        for k in ("initial", "final", "calendar", "complete", "welfare"):
            assert check[k] == recorded[k]
        expected.extend(ledger.metrics(item, check))
        for row, info in zip(item["log"], trial["steps"], strict=True):
            assert (policy == "native" and item["group"] == "primary") == (info["ordered"] is None)
            residents = row["summary"]["people"]
            assert all(0 <= v <= residents for v in row["observed"]["weights"].values())
            assert info["left"] == len(set(row["active"]) - set(row["after"]))
            for kind in ("extraction", "production"):
                actual = info["actual"]
                worked = sum(v for k, v in actual.items() if k.startswith("labor/" + kind + "."))
                assert worked == pytest.approx(actual.get(kind + "Years", 0))
    with (out / "crafts-services.csv").open() as src:
        for row, entry in zip(csv.DictReader(src), expected, strict=True):
            assert row["policy"] == entry["policy"] and row["group"] == entry["group"]
            assert int(row["observed_housing"]) == entry["observed_housing"]
            if row["housing"]:
                assert float(row["housing"]) == pytest.approx(entry["housing"], rel=2e-8, abs=1e-9)
            else:
                assert entry["housing"] is None


@pytest.mark.parametrize("physical", [False, True])
def test_matching_only_reassigns_forecasts_within_the_same_world_and_dose(physical):
    from anthropocene_rl.three_graph import transition_matching as match

    prefix = f.study(physical)
    report = evidence(prefix + "-matching")
    score = evidence(prefix + "-scores")
    assert report["inputs"] == score["inputs"]
    assert report["strengths"] == f.data.digest(out / match.STRENGTHS)
    panel = f.Panel(out, physical, True)
    j, offset = match.offsets(out, panel)
    assert j.tolist() == report["indices"]
    same = match.groups(panel.data["key"][j], offset)
    assert [x.tolist() for x in same] == report["groups"]
    indices = np.concatenate(same)
    assert len(indices) == len(set(indices))
    population = t.INDEX["people"]

    def contrast(x):
        selected = x[j][:, match.slots(panel)]
        return selected[:, 1:] - selected[:, :1]

    truth = contrast(panel.deltas()[..., population] / np.array(score["scale"])[:, population])
    with np.load(out / (prefix + "-people.npz"), allow_pickle=False) as archive:
        for key, details in report["results"].items():
            if key.startswith("label-") or key.startswith("common-"):
                assert all(abs(row["all"]["gap"]) < 1e-12 for row in details)
            else:
                z = contrast(archive[key].astype(np.float64))
                values = match.errors(truth, z, same)
                for h, row in enumerate(details):
                    metric = match.program(*(v[:, :, h] for v in values))
                    for field, value in metric.items():
                        assert row["targets"]["people"][field] == pytest.approx(value)


@pytest.mark.parametrize("inspection", [False, True])
def test_calendar_starts_use_the_same_actions_and_targets_at_overlapping_endpoints(inspection):
    short = f.Panel(out, False, inspection)
    long = f.Panel(out, True, inspection)
    a = short.data
    b = long.data
    native = np.flatnonzero((~short.town) & (np.char.find(a["key"], "-6-") >= 0))
    assert len(native) == long.n and not long.town.any()
    assert short.names == long.names
    for name in (
        "key",
        "owner",
        "opening",
        "request",
        "hashes",
        "date",
        "scheduled",
        "state",
        "branch",
    ):
        np.testing.assert_equal(a[name][native], b[name])
    for h, j in enumerate(native):
        np.testing.assert_equal(short.edges[j].endpoints, long.edges[h].endpoints)
    overlap = np.isfinite(b["years"][:, :, 0]) & (b["years"][:, :, 0] == a["years"][native, :, -1])
    assert overlap.any()
    np.testing.assert_equal(b["y"][:, :, 0][overlap], a["y"][native, :, -1][overlap])
    data = evidence("calendar-" + ("inspection" if inspection else "fit"))
    branches = [v for x in data["openings"] for v in x["branches"].values()]
    assert len(branches) == (192 if inspection else 208)
    for item in branches:
        for h, threshold in enumerate(long.horizons):
            where = item["stepsTo"][h]
            if where is not None:
                assert item["years"] >= threshold and 0 < where <= item["steps"]
            else:
                assert item["years"] < threshold


def test_services_readouts_use_only_fit_receipts_and_report_the_genuine_triple():
    from anthropocene_rl.three_graph import transition_service_report as report

    study = report.study
    train, held = study.Panel(out, False), study.Panel(out, True)
    for panel in (train, held):
        assert study.regression_features(panel.public("trees"), "trees").dtype == np.float32
        assert study.regression_features(panel.public("ridge"), "ridge").dtype == np.float64
    table = evidence("services-scores")
    assert table["inputs"] == [train.sha, held.sha]
    assert table["estimates"] == f.data.digest(out / "services-readouts.npz")
    assert table["horizons"] == list(c.HORIZONS)
    for key, panel in (("fit", train), ("inspection", held)):
        np.testing.assert_equal(table[key + "Support"], np.isfinite(panel.y).sum((0, 1)))
        np.testing.assert_allclose(
            panel.y[..., study.data.IX["housing"]],
            panel.payload["y"][..., t.INDEX["housing"]],
            rtol=1e-7,
            atol=1e-8,
            equal_nan=True,
        )
        source = evidence("crafts-" + key)
        records = evidence("services-" + key)["openings"]
        assert len(records) == len(source["openings"])
        for key2, entry in records.items():
            assert key2 in set(panel.base.data["key"])
            assert len(entry["notes"]) == panel.y.shape[1]
            for note in entry["notes"]:
                assert note["steps"] == 6 and note["error"] is None
    masks = report.craft.groups(held.payload, held.base)
    assert report.direct(held, masks["full"]) == table["bands"]["full"]
    forecast = table["clothMisses"]["full"]
    assert forecast == report.cloth_misses(held, masks["full"])
    assert forecast["missed"] == table["bands"]["full"]["Cloth"]["missed"]
    assert forecast["atLeastOne"] <= forecast["missed"] <= forecast["n"]
    assert forecast["fed"] <= forecast["withNutrition"] <= forecast["missed"]
    earlier = evidence("crafts-scores")
    predictions = array("services-readouts.npz")
    np.testing.assert_equal(predictions.pop("selected"), report.SAVED)
    assert set(predictions) == set(table["results"]) == set(table["metadata"])
    assert set(predictions) == {origin + "-" + job.name for origin, job in study.specifications()}
    y = held.y[masks["full"]][:, report.SAVED]
    units = held.units[masks["full"]]
    data = np.arcsinh(y / units)
    for origin, job in study.specifications():
        name = origin + "-" + job.name
        assert table["metadata"][name]["weights"] == report.weights(earlier, origin, job)
        z = predictions[name][masks["full"]]
        assert np.isfinite(z).all()
        estimate = study.invert(z, units)
        standard = np.arcsinh(estimate / units)
        levels = abs(data[:, 2] - standard[:, 2])
        novel = np.delete(levels, study.data.IX["housing"], axis=-1)
        for h, trial in enumerate(table["results"][name]["full"]):
            for tag, values in (("triple", levels[:, h]), ("other", novel[:, h])):
                assert trial[tag + "Observed"] == np.isfinite(values).sum()
                assert trial[tag + "Level"] == pytest.approx(np.nanmean(values))
            for key, idx in study.data.IX.items():
                field = trial["fields"][key]
                error = abs(y[:, 2, h, idx] - estimate[:, 2, h, idx])
                assert field["tripleObserved"] == np.isfinite(error).sum()
                if field["tripleObserved"]:
                    assert field["tripleLevel"] == pytest.approx(np.nanmean(error))
        for src, which in ((0, "triple"), (1, "addMaterials")):
            error = abs((data[:, 2] - data[:, src]) - (standard[:, 2] - standard[:, src]))
            for h, trial in enumerate(table["results"][name]["full"]):
                assert trial[which]["n"] == np.isfinite(error[:, h]).sum()
                assert trial[which]["error"] == pytest.approx(np.nanmean(error[:, h]))
                iy = study.data.IX["Cloth"]
                truth = y[:, 2, h, iy] - y[:, src, h, iy]
                expected = estimate[:, 2, h, iy] - estimate[:, src, h, iy]
                assert trial["fields"]["Cloth"][which] == report.score.detailed_effect(
                    truth, expected, 1.0
                )


def test_housing_scores_preserve_the_full_program_and_count_changed_orders_only_locally():
    from anthropocene_rl.three_graph import transition_housing_report as r

    base, b, digest, _ = r.load(out)
    report = evidence("housing-scores")
    assert report["inspection"] == digest
    assert report["predictions"] == f.data.digest(out / "housing-predictions.npz")
    assert r.direct(b) == report["forecasts"]
    assert r.rules(b) == report["rules"]
    for k, label in enumerate(b["names"]):
        for j, rank in enumerate(report["rules"][label]):
            counts = b["y"][:, :, j, t.INDEX["people"]]
            assert rank["regret"] == np.mean(counts.max(axis=1) - counts[:, k])
    old = array("services-inspection.npz")
    np.testing.assert_equal(b["index"], old["index"])
    for j, k in enumerate(b["goods"]):
        field = list(old["fields"]).index(k)
        band = list(old["bands"]).index(k)
        np.testing.assert_equal(b["output"][:, 0, j], old["y"][:, -1, 0, field])
        np.testing.assert_equal(b["bands"][:, 0, j], old["outlook"][:, -1, band])
    source = evidence("crafts-scores")
    assert set(source["results"]) == set(report["results"])
    assert report["weights"] == {k: v["sha256"] for k, v in source["metadata"].items()}
    saved = array("housing-predictions.npz")
    fields = saved.pop("targets").tolist()
    assert fields == list(r.GAPS)
    assert set(saved) == set(report["results"])
    index = [t.INDEX[k] for k in fields]
    archive = array("crafts-people.npz")
    ix = b["index"]
    y = b["y"]
    for name, z0 in saved.items():
        np.testing.assert_allclose(z0[:, 0, :, 0], archive[name][:, -1], rtol=1e-5, atol=3e-5)
        z = np.zeros_like(y, dtype=z0.dtype)
        z[..., index] = z0
        estimates = t.invert(
            z, base.data["opening"][ix], base.units[ix], np.asarray(report["scale"])
        )
        trial = report["results"][name]
        assert r.compare(b, z, estimates) == trial["pairs"]
        for j, item in enumerate(trial["menu"]):
            assert item["populationChoice"] == r.s.ranking(y[:, :, j, 0], z0[:, :, j, 0])
        for k, (a, other) in r.h.COMPARISONS.items():
            n = int((b["hashes"][:, a] != b["hashes"][:, other]).sum())
            assert trial["pairs"][k]["all"][0]["openings"] == len(ix)
            if n:
                assert trial["pairs"][k]["changed"][0]["openings"] == n
            else:
                assert "changed" not in trial["pairs"][k]


def test_calendar_native_and_fixed_script_controls():
    from anthropocene_rl.three_graph import transition_anchors as anchor

    data = evidence("calendar-anchors")
    deployed = evidence("calendar-distance")
    assert data["distance"] == f.data.digest(out / "calendar-distance.json.gz")
    assert len(data["keys"]) == 3
    trajectories = {(q["key"], q["program"]): q for q in data["trajectories"]}
    assert len(trajectories) == len(data["trajectories"]) == 3 * 18
    results = data["results"]
    assert set(results) == set(anchor.ALL) | {"uniform"} | set(deployed["results"])
    for j, key in enumerate(data["keys"]):
        reference = trajectories[key, "hold"]
        a, b = (trajectories[key, k] for k in anchor.NATIVE)
        assert a["steps"][0] == b["steps"][0]
        for k in anchor.ALL:
            q = trajectories[key, k]
            for field in ("checkpoint", "start", "year", "initial"):
                assert q[field] == reference[field]
            day = q["start"]
            people = sum(q["initial"].values())
            owners = sorted(map(int, q["initial"]))
            elapsed = 0
            for step in q["steps"]:
                assert day == step["start"] and step["duration"] > 0 and elapsed < 600
                assert sorted(step["active"]) == owners
                owners = sorted(step["after"])
                day += step["duration"]
                people += step["flows"]["births"] - step["flows"]["deaths"]
                assert people == sum(step["people"].values())
                elapsed = (day - q["start"]) / q["year"]
            for h in anchor.cal.YEARS:
                rows = results[k][str(h)]["worlds"]
                assert anchor.summarize(q["steps"], q["start"], q["year"], h) == rows[j]
            if q["error"]:
                assert q["error"]["at"] == len(q["steps"]) + 1 and elapsed < 600
            else:
                assert elapsed >= 600 or not owners
    for year in map(str, anchor.cal.YEARS):
        for j in range(len(data["keys"])):
            rows = [results[k][year]["worlds"][j] for k in anchor.p.HELD]
            assert len(rows) == 16
            assert results["uniform"][year]["worlds"][j] == anchor.average(rows)
        for name, slices in results.items():
            row = slices[year]
            for policy, item in row["versus"].items():
                assert item == anchor.stats(row["worlds"], results[policy][year]["worlds"])
            if name in deployed["results"]:
                left = row["versus"]["hold"]
                right = deployed["results"][name][year]["vsHold"]
                assert left["n"] == right["n"] == 3
                assert left["ratios"] == right["ratios"]
