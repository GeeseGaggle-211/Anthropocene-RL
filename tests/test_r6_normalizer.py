"""Comprehensive tests for Round 6 physical-scale feature normalization."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from torch import nn

from anthropocene_rl.r6.r6_normalizer import (
    DEAD_STD_REL_TOL,
    NORMALIZER_SCHEMA,
    SYMLOG_SAFETY_CLAMP,
    FeatureSpec,
    NormalizerManifest,
    R6FeatureNormalizer,
    symexp,
    symlog,
    zero_dead_input_columns,
)


def test_symlog_symexp_roundtrip_and_dtypes() -> None:
    scalars = [-1e6, -42.5, -1e-4, 0.0, 1e-4, 42.5, 1e6]
    for x in scalars:
        y = symlog(x)
        assert isinstance(y, float)
        if x == 0.0:
            assert y == 0.0
            assert symexp(y) == 0.0
        else:
            assert math.isclose(symlog(-x), -y, rel_tol=1e-15, abs_tol=1e-15)
            assert math.isclose(symexp(y), x, rel_tol=1e-12, abs_tol=1e-12)

    for np_dtype, rtol in ((np.float32, 1e-5), (np.float64, 1e-12)):
        arr = np.asarray(scalars, dtype=np_dtype)
        encoded = symlog(arr)
        decoded = symexp(encoded)
        assert encoded.dtype == np_dtype
        assert decoded.dtype == np_dtype
        assert np.all(np.diff(encoded) > 0.0)
        atol = 1e-6 if np_dtype == np.float32 else 1e-12
        np.testing.assert_allclose(
            decoded.astype(np.float64), arr.astype(np.float64), rtol=rtol, atol=atol
        )

    for torch_dtype, rtol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
        ten = torch.tensor(scalars, dtype=torch_dtype)
        encoded_t = symlog(ten)
        decoded_t = symexp(encoded_t)
        assert encoded_t.dtype == torch_dtype
        assert decoded_t.dtype == torch_dtype
        assert bool((encoded_t[1:] > encoded_t[:-1]).all().item())
        torch.testing.assert_close(
            decoded_t, ten, rtol=rtol, atol=1e-6 if torch_dtype == torch.float32 else 1e-12
        )

    with pytest.raises(TypeError):
        symlog(torch.tensor([True, False]))
    with pytest.raises(TypeError):
        symexp(np.array([True, False]))
    with pytest.raises(TypeError):
        symlog(True)


def test_passthrough_transforms_never_zscored_and_log1p_scale_ref() -> None:
    specs = {
        "core": (
            FeatureSpec("is_village", "flag"),
            FeatureSpec("qol", "unit"),
            FeatureSpec("stratification", "signed_unit"),
            FeatureSpec("sin_season", "angle_sin"),
            FeatureSpec("cos_season", "angle_cos"),
            FeatureSpec("dt_years", "log1p", scale_ref=0.25),
        )
    }
    data = np.array(
        [
            [0.0, 0.2, -0.8, 0.0, 1.0, 0.25],
            [1.0, 0.5, 0.0, 1.0, 0.0, 1.0],
            [1.0, 0.9, 0.6, 0.0, -1.0, 20.0],
            [0.0, 0.4, -0.2, -1.0, 0.0, -5.0],
        ],
        dtype=np.float64,
    )
    normalizer = R6FeatureNormalizer.fit(specs, {"core": data}, fit_worlds=(90100, 90101))
    manifest = normalizer.manifest
    assert manifest.schema == NORMALIZER_SCHEMA
    assert manifest.fit_worlds == (90100, 90101)
    assert manifest.center["core"] == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert manifest.scale["core"] == (1.0, 1.0, 1.0, 1.0, 1.0, 0.25)
    assert manifest.dead_mask["core"] == (False, False, False, False, False, False)
    assert manifest.clip_count_report == {"core": 0}

    normed, clip_count = normalizer.transform_family("core", data)
    assert normed.dtype == torch.float32
    assert clip_count == 0
    # Columns 0..4 pass through unchanged in physical scale (never z-scored).
    torch.testing.assert_close(
        normed[:, :5], torch.tensor(data[:, :5], dtype=torch.float32), rtol=0.0, atol=1e-6
    )
    # Column 5 is log1p(max(x, 0) / 0.25).
    expected_log1p = np.log1p(np.maximum(data[:, 5], 0.0) / 0.25).astype(np.float32)
    torch.testing.assert_close(
        normed[:, 5], torch.tensor(expected_log1p, dtype=torch.float32), rtol=1e-6, atol=1e-6
    )


def test_zero_percent_rail_clipping_on_extreme_values_and_safety_clamp() -> None:
    specs = {
        "stocks": (
            FeatureSpec("food_stock", "symlog"),
            FeatureSpec("sparse_kiln", "symlog"),
            FeatureSpec("trade_rate", "log1p", scale_ref=1.0),
        )
    }
    rng = np.random.default_rng(7)
    train = np.column_stack(
        [
            rng.uniform(0.0, 10.0, size=200),
            # 90% zeros so median=0 and IQR=0 -> tests std fallback
            np.concatenate([np.zeros(180), rng.uniform(5.0, 25.0, size=20)]),
            rng.uniform(0.0, 5.0, size=200),
        ]
    )
    normalizer = R6FeatureNormalizer.fit(specs, {"stocks": train})
    assert normalizer.audit_rail_clipping({"stocks": train}) == {"stocks": 0.0}

    # Extreme OOD physical values up to +-1e6 (and 1e10) must NOT rail-clip (0.0%)
    # and must stay strictly monotonic, curing r5's +-10 rail clipping.
    extreme = np.array(
        [
            [-1e6, -1e6, 0.0],
            [0.0, 0.0, 1.0],
            [1e3, 1e3, 1e3],
            [1e6, 1e6, 1e6],
            [1e10, 1e10, 1e10],
        ],
        dtype=np.float64,
    )
    normed, clip_count = normalizer.transform_family("stocks", extreme)
    assert clip_count == 0
    assert normalizer.audit_rail_clipping({"stocks": extreme}) == {"stocks": 0.0}
    assert bool(torch.isfinite(normed).all().item())
    assert float(normed.abs().max().item()) < SYMLOG_SAFETY_CLAMP
    assert float(normed[3, 0].item()) > 10.0  # would have been rail-clipped in r5 (+-10)!
    assert bool((normed[1:, 0] > normed[:-1, 0]).all().item())
    assert bool((normed[1:, 1] > normed[:-1, 1]).all().item())

    # Beyond e^32 * scale (~7.9e13 * scale), safety clamp triggers cleanly at +-32.0.
    astronomical = np.array([[1e20, -1e20, 1e20]], dtype=np.float64)
    clamped, clamped_count = normalizer.transform_family("stocks", astronomical)
    assert clamped_count == 3
    torch.testing.assert_close(
        clamped,
        torch.tensor(
            [[SYMLOG_SAFETY_CLAMP, -SYMLOG_SAFETY_CLAMP, SYMLOG_SAFETY_CLAMP]],
            dtype=torch.float32,
        ),
    )
    assert normalizer.audit_rail_clipping({"stocks": astronomical}) == {"stocks": 1.0}


def test_dead_column_detection_emission_and_weight_zeroing() -> None:
    specs = {
        "mixed": (
            FeatureSpec("live_stock", "symlog"),
            FeatureSpec("const_zero", "symlog"),
            FeatureSpec("const_large_noise", "symlog"),
            FeatureSpec("const_flag", "flag"),
            FeatureSpec("neg_only_log1p", "log1p", scale_ref=1.0),
            FeatureSpec("live_unit", "unit"),
        )
    }
    n = 64
    train = np.column_stack(
        [
            np.linspace(1.0, 100.0, n),
            np.zeros(n),
            # Relative std ~ 1e-9 <= DEAD_STD_REL_TOL (1e-6) -> flagged dead.
            1e6 + np.linspace(-1e-3, 1e-3, n),
            np.ones(n),
            np.linspace(-10.0, -1.0, n),
            np.linspace(0.1, 0.9, n),
        ]
    )
    mean_c2 = abs(float(np.mean(train[:, 2])))
    assert float(np.std(train[:, 2])) <= DEAD_STD_REL_TOL * max(1.0, mean_c2)

    normalizer = R6FeatureNormalizer.fit(specs, {"mixed": train})
    assert normalizer.manifest.dead_mask["mixed"] == (False, True, True, True, True, False)

    # Even if OOD test data shifts dead columns dramatically (the r5 -693 sigma failure mode),
    # transform_family emits exact 0.0 on dead columns.
    ood_a = np.array([[50.0, 0.0, 1e6, 1.0, -5.0, 0.5]], dtype=np.float64)
    ood_b = np.array([[50.0, 1e5, -1e9, 0.0, 500.0, 0.5]], dtype=np.float64)
    out_a, clips_a = normalizer.transform_family("mixed", ood_a)
    out_b, clips_b = normalizer.transform_family("mixed", ood_b)
    assert clips_a == 0 and clips_b == 0
    dead_idx = [1, 2, 3, 4]
    assert bool((out_a[:, dead_idx] == 0.0).all().item())
    assert bool((out_b[:, dead_idx] == 0.0).all().item())
    torch.testing.assert_close(out_a, out_b, rtol=0.0, atol=0.0)

    # zero_dead_input_columns zeroes exact weight columns under no_grad and leaves live intact.
    torch.manual_seed(123)
    layer = nn.Linear(6, 12, bias=True)
    orig_weight = layer.weight.detach().clone()
    orig_bias = layer.bias.detach().clone()
    dead_mask = normalizer.dead_mask_tensor("mixed")

    zeroed = R6FeatureNormalizer.zero_dead_input_columns(layer, dead_mask)
    assert zeroed == 4
    assert layer.weight.requires_grad
    assert bool((layer.weight[:, dead_mask] == 0.0).all().item())
    torch.testing.assert_close(layer.weight[:, ~dead_mask], orig_weight[:, ~dead_mask])
    torch.testing.assert_close(layer.bias, orig_bias)

    # Raw OOD shift on dead columns produces bitwise identical linear output after zeroing.
    raw_1 = torch.tensor([[1.5, 0.0, 0.0, 1.0, 0.0, 0.4]], dtype=torch.float32)
    raw_2 = torch.tensor([[1.5, 999.0, -693.0, 0.0, 42.0, 0.4]], dtype=torch.float32)
    torch.testing.assert_close(layer(raw_1), layer(raw_2), rtol=0.0, atol=0.0)

    # Module-level function also accepts tuple[bool, ...] directly from manifest.
    layer2 = nn.Linear(6, 4)
    assert zero_dead_input_columns(layer2, normalizer.manifest.dead_mask["mixed"]) == 4
    assert bool((layer2.weight[:, dead_mask] == 0.0).all().item())


def test_absent_rows_force_zero_and_ignore_absent_nans() -> None:
    specs = {
        "entities": (
            FeatureSpec("stock", "symlog"),
            FeatureSpec("ratio", "unit"),
        )
    }
    # Shape [B=2, R=3, F=2] with NaN/Inf in absent slots.
    values = np.array(
        [
            [[10.0, 0.2], [30.0, 0.8], [np.nan, np.inf]],
            [[20.0, 0.5], [-np.inf, np.nan], [40.0, 0.9]],
        ],
        dtype=np.float64,
    )
    present = np.array([[True, True, False], [True, False, True]], dtype=np.bool_)

    normalizer = R6FeatureNormalizer.fit(
        specs, {"entities": values}, family_present={"entities": present}
    )
    out_np, clips_np = normalizer.transform_family("entities", values, present=present)
    out_t, clips_t = normalizer.transform_family(
        "entities",
        torch.tensor(values, dtype=torch.float64),
        present=torch.tensor(present, dtype=torch.bool),
    )
    assert clips_np == 0 and clips_t == 0
    assert out_np.shape == (2, 3, 2)
    assert bool(torch.isfinite(out_np).all().item())
    # Absent rows are exact +0.0 even though center != 0.
    assert bool((out_np[~torch.tensor(present)] == 0.0).all().item())
    torch.testing.assert_close(out_np, out_t, rtol=0.0, atol=0.0)

    # Non-finite value on a PRESENT row must raise ValueError.
    bad = values.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        normalizer.transform_family("entities", bad, present=present)
    with pytest.raises(ValueError, match="non-finite"):
        R6FeatureNormalizer.fit(specs, {"entities": bad}, family_present={"entities": present})


def test_manifest_state_dict_json_roundtrip_and_empty_present_family() -> None:
    specs = {
        "core": (
            FeatureSpec("pop", "symlog"),
            FeatureSpec("dt", "log1p", scale_ref=20.0),
        ),
        "empty_fam": (FeatureSpec("unused", "symlog"),),
    }
    arrays = {
        "core": np.array([[10.0, 1.0], [50.0, 5.0], [200.0, 20.0]], dtype=np.float64),
        "empty_fam": np.zeros((3, 2, 1), dtype=np.float64),
    }
    present = {
        "core": np.ones(3, dtype=np.bool_),
        "empty_fam": np.zeros((3, 2), dtype=np.bool_),
    }
    norm = R6FeatureNormalizer.fit(
        specs, arrays, family_present=present, fit_worlds=(90100, 90101, 90102)
    )
    assert norm.manifest.dead_mask["empty_fam"] == (True,)
    assert norm.audit_rail_clipping(arrays, family_present=present) == {
        "core": 0.0,
        "empty_fam": 0.0,
    }

    encoded = json.dumps(norm.to_state_dict())
    reloaded = R6FeatureNormalizer.from_state_dict(json.loads(encoded))
    assert reloaded.manifest == norm.manifest
    out_orig, _ = norm.transform_family("core", arrays["core"])
    out_reload, _ = reloaded.transform_family("core", arrays["core"])
    torch.testing.assert_close(out_orig, out_reload, rtol=0.0, atol=0.0)

    bad_payload = norm.to_state_dict()
    bad_payload["schema"] = "wrong-schema"
    with pytest.raises(ValueError, match="schema"):
        NormalizerManifest.from_state_dict(bad_payload)


def test_validation_guards() -> None:
    with pytest.raises(ValueError):
        FeatureSpec("", "symlog")
    with pytest.raises(ValueError):
        FeatureSpec("x", "symlog", scale_ref=0.0)
    with pytest.raises(ValueError):
        FeatureSpec("x", "invalid_kind")  # type: ignore[arg-type]

    layer = nn.Linear(4, 2)
    with pytest.raises(ValueError, match="does not match"):
        zero_dead_input_columns(layer, torch.tensor([True, False]))
    with pytest.raises(TypeError, match="bool"):
        zero_dead_input_columns(layer, torch.tensor([1, 0, 0, 1]))
    with pytest.raises(TypeError, match="Linear"):
        zero_dead_input_columns(nn.ReLU(), torch.tensor([True, False, False, False]))  # type: ignore[arg-type]
