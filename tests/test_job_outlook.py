"""Distribution inputs, sampling boundaries and fixed order priorities."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import job_projection as m


def sample():
    # Actions are competitor first and focus first. Rows contain requested
    # output, account total and the low/high of projected output and gap.
    terms = np.array(
        [
            [
                [[10, 10, 4, 8, 4, 8], [12, 12, 8, 16, 0, 0]],
                [[10, 10, 8, 16, 0, 0], [12, 12, 0, 0, 8, 16]],
            ]
        ],
        float,
    )
    return dict(
        public=terms,
        ledger=np.zeros((1, 2, 8)),
        coverage=np.ones((1, 2, 6)),
        hidden=np.zeros((1, 2, 3)),
    )


def test_coarse_gap_and_shared_account():
    raw = sample()["public"]
    z = m.estimate(raw)
    np.testing.assert_allclose(z["midpoint"], [[[0.6, 1], [1, 0]]])
    np.testing.assert_allclose(z["gap"], [[[0.5, 1], [1, 0]]])
    # Half-open upper limits cannot be met simultaneously. Lower limits can.
    raw[0, :2, 0, :2] = 16
    assert m.estimate(raw)["detail"][0, 0, 0, -2]
    raw[0, :2, 0, :2] = 8
    assert not m.estimate(raw)["detail"][0, 0, 0, -2]
    amount = m.q.account(
        {"Pots": 3, "KilnPots": 7}, {"Pots": [4, 8, 8, 16, 4, 8, 0, 0]}, "KilnPots"
    )
    assert amount == (7, 10, 4, 8, 4, 8)
    raw[0, 1, 0, -1] = 33
    with pytest.raises(ValueError, match="public band"):
        m.estimate(raw)


def test_one_acting_view_even_when_actions_reversed():
    z = sample()
    size = []
    for mode in m.MODES:
        inputs = m.features(mode, z, "hidden")
        size.append(inputs.shape)
        torch.testing.assert_close(
            inputs.flip(1), m.features(mode, {k: v[:, ::-1] for k, v in z.items()}, "hidden")
        )
        torch.testing.assert_close(
            inputs, m.features(mode, dict(z, truth=[999], future=-2), "hidden")
        )
    assert len(set(size)) == 1
    np.testing.assert_array_equal(m.features("bands", z), m.features("residual", z))
    for mode in ("base", "capacity", "direction", "magnitude"):
        assert not m.features(mode, z)[..., -14:].any()
    for stream, seed in (("held", 73), ("fit", 83)):
        with pytest.raises(ValueError, match="fitting stream"):
            m.fit_check(dict(split=stream), seed)


def test_corrected_action_preserves_untrained_formula():
    z = sample()
    prior = m.prior("residual", z)
    assert not m.prior("bands", z).any()
    x = np.zeros_like(prior)
    a, b = m.add(x, x, prior)
    np.testing.assert_array_equal(a[..., :2], m.estimate(z["public"])["gap"])
    np.testing.assert_allclose(b[:, 1] - b[:, 0], a[:, 1] - a[:, 0])
    np.testing.assert_allclose(b.sum(1), 0)
    assert not a[..., 2:].any()


def test_query_repeats_first_draft_and_rejects_extra_channels():
    proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO('{"outlook":[1,2,1]}\n'))
    assert m.q.query(proc, [1, 2]) == [1, 2]
    assert json.loads(proc.stdin.getvalue()) == [1, 2, 1]
    for reply in ('{"outlook":[1,2,3]}', '{"outlook":[1,2,1],"next":4}'):
        proc.stdout = io.StringIO(reply)
        with pytest.raises(ValueError):
            m.q.query(proc, [1, 2])


def test_use_service_coverage_rule_even_for_intersecting_bands():
    from anthropocene_rl.three_graph import job_projection_report as a

    old = sample()["public"]
    moments = a.literal(
        dict(focus=np.array(["HerdingTools"]), cases=np.array([0]), rival=np.array(["Housing"])),
        old,
    )
    # Both estimates are compatible; the conservative rule does not
    # interpret a projected equipment shortage as a pure work deficit.
    np.testing.assert_allclose(moments["outlook_conservative"], [[0.4, -1]])
    np.testing.assert_allclose(moments["outlook_gap"], [[0.5, -1]])


def test_saved_job_forecasts():
    from anthropocene_rl.three_graph import job_projection_report as a

    doc = json.loads((a.d.OUT / (a.DEST + ".json")).read_text())
    inputs = []
    for name in a.FILES:
        assert a.book.checksum(a.d.OUT / name) == doc["reference"][name]
        inputs.append(a.r.arrays(a.d.OUT / name))
    raw = a.r.arrays(a.d.OUT / (a.DEST + ".npz"))
    assert len(doc["history"]) == len(a.d.ARMS) * len(a.d.SEEDS) * len(m.MODES)
    assert len(raw["names"]) == 126
    for k, v in a.report(raw, *inputs).items():
        assert v == doc[k]
    raw["public"][0, 0, 0, 0] *= 1.25
    with pytest.raises(AssertionError):
        a.report(raw, *inputs)
