"""Unit tests for the Round-6 long-lag non-Markovian diagnostic (r6_long_lag_diag)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from anthropocene_rl.r6.r6_long_lag_diag import (
    LONG_LAG_DIAG_SCHEMA,
    GTrXLDiagConfig,
    LongLagContingencyEnv,
    LongLagEnvConfig,
    LongLagEpisodeBatch,
    LongLagProbeModel,
    generate_long_lag_episodes,
    main,
    run_gtrxl_warrant_diagnostic,
)


def test_long_lag_generator_determinism_dt_dormancy_and_lag_integrity() -> None:
    cfg = LongLagEnvConfig(seq_len=40)
    b1 = generate_long_lag_episodes(16, seed=1234, config=cfg)
    b2 = generate_long_lag_episodes(16, seed=1234, config=cfg)
    b3 = generate_long_lag_episodes(16, seed=5678, config=cfg)

    # Bitwise determinism for identical seed
    assert torch.equal(b1.obs, b2.obs)
    assert torch.equal(b1.dt_prev_years, b2.dt_prev_years)
    assert torch.equal(b1.is_dormant, b2.is_dormant)
    assert torch.equal(b1.value_target, b2.value_target)
    assert torch.equal(b1.long_lag_event_target, b2.long_lag_event_target)
    assert torch.equal(b1.long_lag_eval_mask, b2.long_lag_eval_mask)
    assert torch.equal(b1.long_lag_turns, b2.long_lag_turns)
    assert not torch.equal(b1.obs, b3.obs)

    # SmoothCalendar dt schedule spans [20.0y -> 0.25y] with dt[0] == 0
    assert torch.all(b1.dt_prev_years[:, 0] == 0.0)
    assert torch.allclose(b1.dt_prev_years[:, 1], torch.full((16,), 20.0))
    assert torch.allclose(b1.dt_prev_years[:, -1], torch.full((16,), 0.25))
    assert torch.all(b1.dt_prev_years[:, 1:] >= 0.25)
    assert torch.all(b1.dt_prev_years[:, 1:] <= 20.0)
    assert torch.all((b1.season_phase >= 0.0) & (b1.season_phase < 1.0))

    # Episode start only at t=0
    assert torch.all(b1.episode_start[:, 0])
    assert not bool(b1.episode_start[:, 1:].any().item())

    # Dormant gaps: 2..4 turns per episode, zeroed obs, never evaluated
    dorm_counts = b1.is_dormant.sum(dim=1)
    assert torch.all((dorm_counts >= 2) & (dorm_counts <= 4))
    assert torch.equal(b1.value_eval_mask, ~b1.is_dormant)
    assert torch.count_nonzero(b1.obs[b1.is_dormant]).item() == 0
    assert not bool((b1.is_dormant & b1.long_lag_eval_mask).any().item())

    # Every episode has 2 strictly long-lag (>8 turns) discrete recall queries
    ev_counts = b1.long_lag_eval_mask.sum(dim=1)
    assert torch.all(ev_counts == 2)
    assert b1.min_lag_turns >= 9
    assert b1.mean_lag_turns > 9.0
    ev_targets = b1.long_lag_event_target[b1.long_lag_eval_mask]
    assert torch.all((ev_targets == 0.0) | (ev_targets == 1.0))


def test_probe_models_strictly_causal_no_future_leakage() -> None:
    cfg = LongLagEnvConfig(seq_len=32)
    batch = LongLagContingencyEnv(cfg).generate(4, seed=42)

    # Perturb future observations after cutoff_t = 16
    cutoff_t = 16
    obs_mod = batch.obs.clone()
    obs_mod[:, cutoff_t + 1 :, :] = obs_mod[:, cutoff_t + 1 :, :] + 5.0
    batch_mod = LongLagEpisodeBatch(
        obs=obs_mod,
        dt_prev_years=batch.dt_prev_years,
        season_phase=batch.season_phase,
        episode_start=batch.episode_start,
        is_dormant=batch.is_dormant,
        value_target=batch.value_target,
        long_lag_event_target=batch.long_lag_event_target,
        long_lag_eval_mask=batch.long_lag_eval_mask,
        value_eval_mask=batch.value_eval_mask,
        long_lag_turns=batch.long_lag_turns,
    )

    for arm in ("stateless", "option_a1", "option_c1"):
        torch.manual_seed(0)
        model = LongLagProbeModel(cfg.obs_dim, dim=32, arm=arm, episodic_window=16)
        model.eval()
        with torch.no_grad():
            v1, e1 = model(batch)
            v2, e2 = model(batch_mod)
        assert torch.allclose(v1[:, : cutoff_t + 1], v2[:, : cutoff_t + 1], atol=1e-6)
        assert torch.allclose(e1[:, : cutoff_t + 1], e2[:, : cutoff_t + 1], atol=1e-6)


def test_one_seed_smoke_diagnostic_gru_beats_stateless_and_cli(tmp_path: Path) -> None:
    cfg = GTrXLDiagConfig(
        seeds=(0,),
        env_config=LongLagEnvConfig(seq_len=32, num_partners=4, num_deposits=3),
        train_episodes=160,
        eval_episodes=96,
        epochs=20,
        batch_size=64,
        gru_small_dim=32,
        gru_large_dim=48,
        c1_dim=32,
        episodic_window=16,
        lr=4e-3,
        event_loss_weight=3.0,
    )
    report = run_gtrxl_warrant_diagnostic(cfg)

    # Well-formed finite metrics
    for metric in (
        report.stateless_mae,
        report.gru_small_mae,
        report.gru_large_mae,
        report.c1_mae,
        report.long_lag_recall_stateless,
        report.long_lag_recall_gru_small,
        report.long_lag_recall_gru_large,
        report.long_lag_recall_c1,
    ):
        assert math.isfinite(metric)
    assert 0.0 <= report.long_lag_recall_stateless <= 1.0
    assert 0.0 <= report.long_lag_recall_gru_large <= 1.0
    assert 0.0 <= report.long_lag_recall_c1 <= 1.0
    assert report.mean_lag_turns > 8.0
    assert report.verdict_summary != ""

    # GRU-dt must decisively beat Stateless on held-out episodes
    assert report.gru_beats_stateless is True
    assert report.gru_large_mae < report.stateless_mae
    assert report.long_lag_recall_gru_large > report.long_lag_recall_stateless

    # 1-seed smoke must never trigger GTrXL warrant (insufficient seeds)
    assert report.gtrxl_warranted is False

    # JSON serialization round-trip
    payload = report.to_dict()
    assert payload["schema"] == LONG_LAG_DIAG_SCHEMA
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["gru_beats_stateless"] is True
    assert decoded["gtrxl_warranted"] is False

    # CLI smoke test
    out_file = tmp_path / "diag_smoke.json"
    rc = main(
        [
            "--seeds",
            "0",
            "--train-episodes",
            "32",
            "--eval-episodes",
            "16",
            "--seq-len",
            "32",
            "--epochs",
            "2",
            "--batch-size",
            "32",
            "--gru-small-dim",
            "16",
            "--gru-large-dim",
            "32",
            "--c1-dim",
            "16",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    assert out_file.exists()
    cli_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert cli_data["schema"] == LONG_LAG_DIAG_SCHEMA
    assert cli_data["seeds"] == [0]


def test_invalid_configs_rejected() -> None:
    with pytest.raises(ValueError, match="seq_len"):
        LongLagEnvConfig(seq_len=16)
    with pytest.raises(ValueError, match="betrayal_lag_range"):
        LongLagEnvConfig(betrayal_lag_range=(5, 10))
    with pytest.raises(ValueError, match="seeds must be non-empty"):
        GTrXLDiagConfig(seeds=())
    with pytest.raises(ValueError, match="divisible by 4"):
        GTrXLDiagConfig(c1_dim=30)
