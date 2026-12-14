"""Long-lag non-Markovian diagnostic benchmark and Option A1 vs Option C1 (GTrXL) warrant gate.

Implements a deterministic, reproducible benchmark capturing the five non-Markovian
``b39ce24`` simulator mechanics (``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md``,
Sections 1.2, 1.3, 7.5, and Q6):

1. **Pasture Betrayal / Partner Reliability (lag 10-14 turns):** A partner ID defaults or
   honors early, disappears behind distractor contacts for 10-14 turns, then re-offers a
   40y pasture contract with no current-turn reliability hint.
2. **Fog-of-War Distant Deposit Exhaustion (lag 9-12 turns):** Rival shortfall sequences
   reveal whether a surveyed distant deposit is exhausted; fog-of-war hides the deposit for
   9-12 turns before an expedition query arrives.
3. **Reversible Civic Hysteresis Basin (h = 0.20, lag 6-10 turns):** Latent stratification
   evolves via ``dP/dt = lam * [E - P + 0.20 * (1 - |E|) * clamp(P / 0.15, -1, 1)]`` with
   only steering effort ``E_t`` and initial state observed.
4. **6-Turn Field Domestication Streak + 1-Turn Commissioning Lag:** Peaceful contact streak
   (reset to 0 by any hunt event) triggers a commissioned bonus one turn after reaching 6.
5. **SmoothCalendar Sub-Annual 4-Season Forcing + Dormancy Gaps:** Physical ``dt`` shrinks
   across ``[20.0y, 0.25y]`` with 4-season phase and 2-4 turn dormant gaps (masked obs)
   testing continuous-time semigroup decay preservation.

Compares matched lightweight probes across:
* Stateless (``h == 0``) baseline
* Option A1 (``SemigroupLayerNormGRU`` at ``gru_small_dim`` and scaled ``gru_large_dim``)
* Option C1 (``SemigroupLayerNormGRU`` + causal ``W=16`` ``GTrXLEpisodicCrossAttention``)

and invokes :func:`evaluate_temporal_memory_utility` and :func:`gtrxl_warrant_check` from
``r6_stability`` to emit a structured :class:`GTrXLWarrantReport`.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .r6_blocks import GTrXLEpisodicCrossAttention, RMSNorm, SemigroupLayerNormGRU
from .r6_stability import (
    GTrXLWarrantResult,
    TemporalMemoryUtilityResult,
    evaluate_temporal_memory_utility,
    gtrxl_warrant_check,
)

LONG_LAG_DIAG_SCHEMA = "elder-r6-long-lag-diag-v1"
ProbeArm = Literal["stateless", "option_a1", "option_c1"]

__all__ = [
    "LONG_LAG_DIAG_SCHEMA",
    "GTrXLDiagConfig",
    "GTrXLWarrantReport",
    "LongLagContingencyEnv",
    "LongLagEnvConfig",
    "LongLagEpisodeBatch",
    "LongLagProbeModel",
    "ProbeArm",
    "generate_long_lag_episodes",
    "main",
    "run_gtrxl_warrant_diagnostic",
]


def _require_pos_int(value: Any, name: str, *, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an int >= {min_value}, got {value!r}")
    return int(value)


def _require_pos_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {out!r}")
    return out


@dataclass(frozen=True)
class LongLagEnvConfig:
    """Configuration for the 5-mechanic ``b39ce24`` non-Markovian contingency generator."""

    seq_len: int = 40
    num_partners: int = 6
    num_deposits: int = 4
    betrayal_lag_range: tuple[int, int] = (10, 14)
    deposit_lag_range: tuple[int, int] = (9, 12)
    hysteresis_h: float = 0.20
    hysteresis_basin: float = 0.15
    domestication_streak_turns: int = 6
    dormant_gap_range: tuple[int, int] = (2, 4)

    def __post_init__(self) -> None:
        seq = _require_pos_int(self.seq_len, "seq_len", min_value=32)
        if seq > 64:
            raise ValueError(f"seq_len must be <= 64 for diagnostic episodes, got {seq}")
        _require_pos_int(self.num_partners, "num_partners", min_value=2)
        _require_pos_int(self.num_deposits, "num_deposits", min_value=2)

        for label, rng in (
            ("betrayal_lag_range", self.betrayal_lag_range),
            ("deposit_lag_range", self.deposit_lag_range),
        ):
            lo, hi = rng
            _require_pos_int(lo, f"{label}[0]", min_value=9)
            _require_pos_int(hi, f"{label}[1]", min_value=lo)
            if hi >= seq - 8:
                raise ValueError(f"{label} upper bound {hi} is too large for seq_len={seq}")

        gap_lo, gap_hi = self.dormant_gap_range
        _require_pos_int(gap_lo, "dormant_gap_range[0]", min_value=2)
        _require_pos_int(gap_hi, "dormant_gap_range[1]", min_value=gap_lo)
        _require_pos_float(self.hysteresis_h, "hysteresis_h")
        _require_pos_float(self.hysteresis_basin, "hysteresis_basin")
        _require_pos_int(
            self.domestication_streak_turns, "domestication_streak_turns", min_value=2
        )

    @property
    def obs_dim(self) -> int:
        """Exact per-step observation width across all 5 mechanics."""
        # Time/season (7): 3 log1p(dt/scale) + 4 seasonal harmonics (sin/cos theta, 2*theta)
        # Partner channel (num_partners + 3): onehot[P], event_betray, event_honor, reoffer_query
        # Deposit channel (num_deposits + 3): onehot[D], shortfall_obs, rich_obs, expedition_query
        # Civic hysteresis (2): steering_effort E_t, initial_P0_cue (non-zero only at t=0)
        # Domestication (2): peaceful_contact_t, hunt_reset_t
        # Carryover reserve impulse (2): harvest_impulse_t, dormant_flag_hint (0 on active)
        return 7 + (self.num_partners + 3) + (self.num_deposits + 3) + 2 + 2 + 2


@dataclass(frozen=True)
class LongLagEpisodeBatch:
    """Batch of deterministic multi-turn non-Markovian contingency episodes."""

    obs: torch.Tensor
    dt_prev_years: torch.Tensor
    season_phase: torch.Tensor
    episode_start: torch.Tensor
    is_dormant: torch.Tensor
    value_target: torch.Tensor
    long_lag_event_target: torch.Tensor
    long_lag_eval_mask: torch.Tensor
    value_eval_mask: torch.Tensor
    long_lag_turns: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.obs.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.obs.shape[1])

    @property
    def mean_lag_turns(self) -> float:
        lags = self.long_lag_turns[self.long_lag_eval_mask]
        if lags.numel() == 0:
            return 0.0
        return float(lags.double().mean().item())

    @property
    def min_lag_turns(self) -> int:
        lags = self.long_lag_turns[self.long_lag_eval_mask]
        if lags.numel() == 0:
            return 0
        return int(lags.min().item())

    def to(self, device: torch.device | str) -> LongLagEpisodeBatch:
        """Move all tensors in the batch onto ``device``."""
        return LongLagEpisodeBatch(
            obs=self.obs.to(device),
            dt_prev_years=self.dt_prev_years.to(device),
            season_phase=self.season_phase.to(device),
            episode_start=self.episode_start.to(device),
            is_dormant=self.is_dormant.to(device),
            value_target=self.value_target.to(device),
            long_lag_event_target=self.long_lag_event_target.to(device),
            long_lag_eval_mask=self.long_lag_eval_mask.to(device),
            value_eval_mask=self.value_eval_mask.to(device),
            long_lag_turns=self.long_lag_turns.to(device),
        )


class LongLagContingencyEnv:
    """Deterministic generator of ``b39ce24`` 5-mechanic non-Markovian episodes."""

    def __init__(self, config: LongLagEnvConfig | None = None) -> None:
        self.config: LongLagEnvConfig = LongLagEnvConfig() if config is None else config

    def _build_dt_schedule(self, rng: np.random.Generator) -> np.ndarray:
        """Build a SmoothCalendar-like shrinking ``dt`` schedule spanning ``[20.0y, 0.25y]``."""
        seq = self.config.seq_len
        dt = np.empty(seq, dtype=np.float64)
        dt[0] = 0.0
        # Early Neolithic 20y opening -> rapid transition into 2y..0.25y SmoothCalendar phase
        # so 9-14 turn lags span realistic 10-40y pasture/deposit timescales.
        jitter = float(rng.uniform(-0.10, 0.10))
        t_grid = np.linspace(0.0, 1.0, seq - 1, dtype=np.float64)
        curve = np.power(t_grid, 0.55)
        log_dt = math.log(20.0) * (1.0 - curve) + math.log(0.25) * curve + jitter
        vals = np.clip(np.exp(log_dt), 0.25, 20.0)
        vals[0] = 20.0
        vals[-1] = 0.25
        dt[1:] = vals
        return dt

    def generate(self, num_episodes: int, *, seed: int) -> LongLagEpisodeBatch:
        """Generate ``num_episodes`` independent, reproducible multi-turn episodes."""
        n_ep = _require_pos_int(num_episodes, "num_episodes")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an int, got {type(seed).__name__}")

        cfg = self.config
        seq = cfg.seq_len
        obs_dim = cfg.obs_dim
        rng = np.random.default_rng(seed)

        obs = np.zeros((n_ep, seq, obs_dim), dtype=np.float32)
        dt_arr = np.zeros((n_ep, seq), dtype=np.float32)
        phase_arr = np.zeros((n_ep, seq), dtype=np.float32)
        ep_start = np.zeros((n_ep, seq), dtype=np.bool_)
        ep_start[:, 0] = True
        is_dormant = np.zeros((n_ep, seq), dtype=np.bool_)
        val_target = np.zeros((n_ep, seq), dtype=np.float32)
        ev_target = np.zeros((n_ep, seq), dtype=np.float32)
        ev_mask = np.zeros((n_ep, seq), dtype=np.bool_)
        lag_turns = np.zeros((n_ep, seq), dtype=np.int64)

        p_off = 7
        d_off = p_off + cfg.num_partners + 3
        c_off = d_off + cfg.num_deposits + 3
        dom_off = c_off + 2
        res_off = dom_off + 2

        for b in range(n_ep):
            dt_sched = self._build_dt_schedule(rng)
            dt_arr[b] = dt_sched.astype(np.float32)

            # Pick 1 dormant gap of 2..4 turns in the middle of the episode.
            gap_len = int(rng.integers(cfg.dormant_gap_range[0], cfg.dormant_gap_range[1] + 1))
            gap_start = int(rng.integers(seq // 3, (2 * seq) // 3 - gap_len))
            dorm_set = set(range(gap_start, gap_start + gap_len))
            for t_d in dorm_set:
                is_dormant[b, t_d] = True

            # (a) Pasture betrayal event & re-offer (lag 10..14 turns, avoiding dormant turns)
            lag_betray = int(
                rng.integers(cfg.betrayal_lag_range[0], cfg.betrayal_lag_range[1] + 1)
            )
            betray_candidates = [
                t
                for t in range(3, seq - lag_betray - 1)
                if t not in dorm_set and (t + lag_betray) not in dorm_set
            ]
            t_betray = int(betray_candidates[int(rng.integers(0, len(betray_candidates)))])
            t_reoffer = t_betray + lag_betray
            p_star = int(rng.integers(0, cfg.num_partners))
            y_betray = int(rng.integers(0, 2))  # 1 = betrayed, 0 = honored

            # (b) Fog-of-war distant deposit exhaustion (lag 9..12 turns, avoiding dormant & clash)
            lag_dep = int(rng.integers(cfg.deposit_lag_range[0], cfg.deposit_lag_range[1] + 1))
            dep_candidates = [
                t
                for t in range(3, seq - lag_dep - 1)
                if t not in dorm_set
                and (t + lag_dep) not in dorm_set
                and (t + lag_dep) != t_reoffer
            ]
            if not dep_candidates:
                dep_candidates = [
                    t
                    for t in range(3, seq - lag_dep - 1)
                    if t not in dorm_set and (t + lag_dep) not in dorm_set
                ]
            t_survey = int(dep_candidates[int(rng.integers(0, len(dep_candidates)))])
            t_dep_query = t_survey + lag_dep
            d_star = int(rng.integers(0, cfg.num_deposits))
            y_exhaust = int(rng.integers(0, 2))  # 1 = exhausted by rival, 0 = rich vein

            # (c) Civic hysteresis state P_t (h = 0.20, basin = 0.15, multi-turn inertia)
            p_strat = float(rng.uniform(-0.6, 0.6))
            p_init = p_strat
            effort_seq = rng.choice([-0.8, 0.0, 0.8], size=seq, p=[0.30, 0.40, 0.30])

            # (d) 6-turn field domestication streak + 1-turn commissioning lag
            streak = 0
            commissioned_next = False
            commissioned_now = False

            # (e) SmoothCalendar 4-season capital/storage carryover (tau = 40.0y physical half-life)
            world_days = float(rng.uniform(0.0, 365.0))
            reserve = float(rng.uniform(0.2, 1.5))

            for t in range(seq):
                dt_y = float(dt_sched[t])
                world_days += dt_y * 365.0
                season_phi = (world_days % 365.0) / 365.0
                phase_arr[b, t] = float(season_phi)
                theta = 2.0 * math.pi * season_phi

                # Continuous-time capital/reserve decay (tau=40y) + 4-season forcing.
                reserve *= math.exp(-dt_y / 40.0)
                seasonal_forcing = 0.35 * math.sin(theta) + 0.15 * math.cos(2.0 * theta)

                # Civic hysteresis ODE step (slow inertia over 6-10 turns).
                e_t = 0.0 if t in dorm_set else float(effort_seq[t])
                if t > 0:
                    lam_civic = 0.05
                    hyst_term = (
                        cfg.hysteresis_h
                        * (1.0 - abs(e_t))
                        * max(-1.0, min(1.0, p_strat / cfg.hysteresis_basin))
                    )
                    dp_dt = lam_civic * (e_t - p_strat + hyst_term)
                    step_frac = min(dt_y, 2.5)
                    p_strat = max(-1.0, min(1.0, p_strat + dp_dt * step_frac))

                # Dormant turns mask out observation (camp away) while latent states decay.
                if t in dorm_set:
                    val_target[b, t] = 0.0
                    continue

                # Active turn: impulse to carryover reserve.
                harvest_imp = float(rng.uniform(-0.15, 0.35))
                reserve = max(0.0, min(2.5, reserve + harvest_imp + 0.15 * seasonal_forcing))

                # Field domestication streak + 1-turn commissioning lag.
                commissioned_now = commissioned_next
                hunt_reset = 1 if float(rng.random()) < 0.08 else 0
                peaceful = 0 if hunt_reset else (1 if float(rng.random()) < 0.88 else 0)
                if hunt_reset:
                    streak = 0
                elif peaceful:
                    streak = min(cfg.domestication_streak_turns, streak + 1)
                commissioned_next = streak >= cfg.domestication_streak_turns

                # Fill time & seasonal features (7).
                obs[b, t, 0] = math.log1p(dt_y / 0.25)
                obs[b, t, 1] = math.log1p(dt_y / 1.0)
                obs[b, t, 2] = math.log1p(dt_y / 20.0)
                obs[b, t, 3] = math.sin(theta)
                obs[b, t, 4] = math.cos(theta)
                obs[b, t, 5] = math.sin(2.0 * theta)
                obs[b, t, 6] = math.cos(2.0 * theta)

                # Fill partner channel (moderate 15% distractor contacts, never overwriting p_star).
                if t == t_betray:
                    obs[b, t, p_off + p_star] = 1.0
                    obs[b, t, p_off + cfg.num_partners + (0 if y_betray == 1 else 1)] = 1.0
                elif t == t_reoffer:
                    obs[b, t, p_off + p_star] = 1.0
                    obs[b, t, p_off + cfg.num_partners + 2] = 1.0
                    ev_target[b, t] = float(y_betray)
                    ev_mask[b, t] = True
                    lag_turns[b, t] = lag_betray
                elif float(rng.random()) < 0.15:
                    distractor = (p_star + 1 + int(rng.integers(0, cfg.num_partners - 1))) % (
                        cfg.num_partners
                    )
                    obs[b, t, p_off + distractor] = 1.0
                    obs[b, t, p_off + cfg.num_partners + int(rng.integers(0, 2))] = 1.0

                # Fill distant deposit channel (moderate 15% distractor surveys).
                if t == t_survey:
                    obs[b, t, d_off + d_star] = 1.0
                    obs[b, t, d_off + cfg.num_deposits + (0 if y_exhaust == 1 else 1)] = 1.0
                elif t == t_dep_query:
                    obs[b, t, d_off + d_star] = 1.0
                    obs[b, t, d_off + cfg.num_deposits + 2] = 1.0
                    ev_target[b, t] = float(y_exhaust)
                    ev_mask[b, t] = True
                    lag_turns[b, t] = lag_dep
                elif float(rng.random()) < 0.15:
                    distractor_d = (d_star + 1 + int(rng.integers(0, cfg.num_deposits - 1))) % (
                        cfg.num_deposits
                    )
                    obs[b, t, d_off + distractor_d] = 1.0
                    obs[b, t, d_off + cfg.num_deposits + int(rng.integers(0, 2))] = 1.0

                # Civic hysteresis inputs (initial P_0 shown only at t=0; steering E_t always).
                obs[b, t, c_off] = e_t
                obs[b, t, c_off + 1] = p_init if t == 0 else 0.0

                # Domestication step cues (counter itself is hidden!).
                obs[b, t, dom_off] = float(peaceful)
                obs[b, t, dom_off + 1] = float(hunt_reset)

                # Carryover harvest impulse & active flag.
                obs[b, t, res_off] = harvest_imp
                obs[b, t, res_off + 1] = 1.0

                # Composite non-Markovian continuous value target combining all 5 mechanics.
                betray_val = (1.0 - 2.0 * y_betray) if t == t_reoffer else 0.0
                deposit_val = (1.0 - 2.0 * y_exhaust) if t == t_dep_query else 0.0
                dom_bonus = (
                    1.0
                    if commissioned_now
                    else (0.35 * streak / cfg.domestication_streak_turns)
                )
                val_target[b, t] = float(
                    0.9 * reserve
                    + 1.0 * p_strat
                    + dom_bonus
                    + 1.2 * betray_val
                    + 1.0 * deposit_val
                )

        return LongLagEpisodeBatch(
            obs=torch.from_numpy(obs),
            dt_prev_years=torch.from_numpy(dt_arr),
            season_phase=torch.from_numpy(phase_arr),
            episode_start=torch.from_numpy(ep_start),
            is_dormant=torch.from_numpy(is_dormant),
            value_target=torch.from_numpy(val_target),
            long_lag_event_target=torch.from_numpy(ev_target),
            long_lag_eval_mask=torch.from_numpy(ev_mask),
            value_eval_mask=torch.from_numpy(~is_dormant),
            long_lag_turns=torch.from_numpy(lag_turns),
        )


def generate_long_lag_episodes(
    num_episodes: int,
    *,
    seed: int,
    config: LongLagEnvConfig | None = None,
) -> LongLagEpisodeBatch:
    """Convenience wrapper generating ``num_episodes`` deterministic ``b39ce24`` probe episodes."""
    return LongLagContingencyEnv(config).generate(num_episodes, seed=seed)


# ---------------------------------------------------------------------------
# Matched 3-Arm Probe Models (Stateless vs Option A1 vs Option C1)
# ---------------------------------------------------------------------------


def _build_causal_episodic_windows(
    mem_seq: torch.Tensor,
    active_mask: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build strictly causal ``[B, T, W, D]`` memory windows and ``[B, T, W]`` valid masks.

    For timestep ``t``, slot ``w in 0..W-1`` indexes timestep ``t - W + w`` (strictly ``< t``)
    and is valid iff ``0 <= idx < t`` and ``active_mask[:, idx]`` is ``True``.
    """
    bsz, seq_len, dim = mem_seq.shape
    device = mem_seq.device
    pad_mem = torch.zeros((bsz, window, dim), dtype=mem_seq.dtype, device=device)
    pad_act = torch.zeros((bsz, window), dtype=torch.bool, device=device)
    ext_mem = torch.cat([pad_mem, mem_seq], dim=1)  # [B, W + T, D]
    ext_act = torch.cat([pad_act, active_mask], dim=1)  # [B, W + T]

    # Unfold produces [B, T, D, W] for ext_mem[:, :-1] when seq_len >= 1.
    # For t in 0..T-1, slice ext_mem[:, t : t + W] corresponds to original [t - W .. t - 1].
    windows = ext_mem[:, : seq_len + window - 1, :].unfold(dimension=1, size=window, step=1)
    windows = windows.transpose(2, 3).contiguous()  # [B, T, W, D]
    win_masks = ext_act[:, : seq_len + window - 1].unfold(dimension=1, size=window, step=1)
    return windows, win_masks.contiguous()


class LongLagProbeModel(nn.Module):
    """Matched sequence probe implementing Stateless, Option A1, or Option C1 architectures."""

    def __init__(
        self,
        obs_dim: int,
        dim: int,
        arm: ProbeArm,
        *,
        episodic_window: int = 16,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.obs_dim = _require_pos_int(obs_dim, "obs_dim")
        self.dim = _require_pos_int(dim, "dim")
        if arm not in ("stateless", "option_a1", "option_c1"):
            raise ValueError(f"Unsupported arm {arm!r}")
        self.arm: ProbeArm = arm
        self.episodic_window = _require_pos_int(episodic_window, "episodic_window")

        self.in_proj = nn.Linear(self.obs_dim, self.dim, bias=True)
        self.in_norm = RMSNorm(self.dim)

        self.stateless_mlp: nn.Sequential | None = None
        self.gru: SemigroupLayerNormGRU | None = None
        self.episodic_attn: GTrXLEpisodicCrossAttention | None = None

        if arm == "stateless":
            self.stateless_mlp = nn.Sequential(
                nn.Linear(self.dim, self.dim * 2, bias=True),
                nn.SiLU(),
                nn.Linear(self.dim * 2, self.dim, bias=True),
                RMSNorm(self.dim),
            )
        else:
            self.gru = SemigroupLayerNormGRU(self.dim)
            if arm == "option_c1":
                self.episodic_attn = GTrXLEpisodicCrossAttention(
                    dim=self.dim,
                    num_heads=num_heads,
                    gate_bias=2.0,
                )

        self.value_head = nn.Linear(self.dim, 1, bias=True)
        self.event_head = nn.Linear(self.dim, 1, bias=True)

    def forward(
        self,
        batch: LongLagEpisodeBatch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(value_pred [B, T], event_logits [B, T])`` purely from ``batch``."""
        u_seq = F.silu(self.in_norm(self.in_proj(batch.obs)))  # [B, T, D]

        if self.arm == "stateless":
            assert self.stateless_mlp is not None
            rep = u_seq + self.stateless_mlp(u_seq)
        else:
            assert self.gru is not None
            rep, _ = self.gru.forward_sequence(
                u_seq,
                batch.dt_prev_years,
                episode_start=batch.episode_start,
                is_dormant=batch.is_dormant,
                return_gates=False,
            )
            if self.arm == "option_c1":
                assert self.episodic_attn is not None
                bsz, seq_len, dim = rep.shape
                # Store step encodings u_seq + rep in causal episodic ring buffer.
                mem_source = u_seq + rep
                mem_windows, win_masks = _build_causal_episodic_windows(
                    mem_source, ~batch.is_dormant, self.episodic_window
                )
                rep_flat = rep.reshape(bsz * seq_len, dim)
                win_flat = mem_windows.reshape(bsz * seq_len, self.episodic_window, dim)
                mask_flat = win_masks.reshape(bsz * seq_len, self.episodic_window)
                attended = self.episodic_attn(
                    rep_flat,
                    win_flat,
                    memory_valid_mask=mask_flat,
                    return_gate_z=False,
                )
                rep = attended.reshape(bsz, seq_len, dim)

        value_pred = self.value_head(rep).squeeze(-1)
        event_logits = self.event_head(rep).squeeze(-1)
        return value_pred, event_logits


# ---------------------------------------------------------------------------
# Diagnostic Runner & Structured Warrant Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GTrXLDiagConfig:
    """Hyperparameters for :func:`run_gtrxl_warrant_diagnostic`."""

    seeds: tuple[int, ...] = (0, 1, 2)
    env_config: LongLagEnvConfig = LongLagEnvConfig()
    train_episodes: int = 256
    eval_episodes: int = 128
    epochs: int = 25
    batch_size: int = 32
    gru_small_dim: int = 64
    gru_large_dim: int = 128
    c1_dim: int = 64
    episodic_window: int = 16
    lr: float = 3e-3
    weight_decay: float = 1e-4
    event_loss_weight: float = 2.0
    device: str = "cpu"
    warrant_min_seeds: int | None = None

    def __post_init__(self) -> None:
        if not self.seeds:
            raise ValueError("seeds must be non-empty")
        for idx, s in enumerate(self.seeds):
            if isinstance(s, bool) or not isinstance(s, int):
                raise ValueError(f"seeds[{idx}] must be an int, got {s!r}")
        _require_pos_int(self.train_episodes, "train_episodes")
        _require_pos_int(self.eval_episodes, "eval_episodes")
        _require_pos_int(self.epochs, "epochs")
        _require_pos_int(self.batch_size, "batch_size")
        small_d = _require_pos_int(self.gru_small_dim, "gru_small_dim", min_value=8)
        large_d = _require_pos_int(self.gru_large_dim, "gru_large_dim", min_value=small_d)
        if large_d < small_d:
            raise ValueError("gru_large_dim must be >= gru_small_dim")
        c1_d = _require_pos_int(self.c1_dim, "c1_dim", min_value=8)
        if c1_d % 4 != 0:
            raise ValueError(f"c1_dim ({c1_d}) must be divisible by 4 attention heads")
        _require_pos_int(self.episodic_window, "episodic_window")
        _require_pos_float(self.lr, "lr")
        if isinstance(self.weight_decay, bool) or not isinstance(self.weight_decay, (int, float)):
            raise ValueError("weight_decay must be a float")
        if float(self.weight_decay) < 0.0:
            raise ValueError("weight_decay must be >= 0.0")
        _require_pos_float(self.event_loss_weight, "event_loss_weight")
        if self.warrant_min_seeds is not None:
            _require_pos_int(self.warrant_min_seeds, "warrant_min_seeds")


@dataclass(frozen=True)
class GTrXLWarrantReport:
    """Structured diagnostic output assessing GRU-dt utility and Option C1 (GTrXL) warrant."""

    stateless_mae: float
    gru_small_mae: float
    gru_large_mae: float
    c1_mae: float
    long_lag_recall_stateless: float
    long_lag_recall_gru_small: float
    long_lag_recall_gru_large: float
    long_lag_recall_c1: float
    gru_beats_stateless: bool
    gtrxl_warranted: bool
    verdict_summary: str
    seeds: tuple[int, ...]
    mean_lag_turns: float
    memory_utility_result: TemporalMemoryUtilityResult
    gtrxl_warrant_result: GTrXLWarrantResult
    per_seed_metrics: tuple[dict[str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-compatible dictionary."""
        return {
            "schema": LONG_LAG_DIAG_SCHEMA,
            "seeds": list(self.seeds),
            "mean_lag_turns": float(self.mean_lag_turns),
            "stateless_mae": float(self.stateless_mae),
            "gru_small_mae": float(self.gru_small_mae),
            "gru_large_mae": float(self.gru_large_mae),
            "c1_mae": float(self.c1_mae),
            "long_lag_recall_stateless": float(self.long_lag_recall_stateless),
            "long_lag_recall_gru_small": float(self.long_lag_recall_gru_small),
            "long_lag_recall_gru_large": float(self.long_lag_recall_gru_large),
            "long_lag_recall_c1": float(self.long_lag_recall_c1),
            "gru_beats_stateless": bool(self.gru_beats_stateless),
            "gtrxl_warranted": bool(self.gtrxl_warranted),
            "verdict_summary": self.verdict_summary,
            "memory_utility": {
                "passed": self.memory_utility_result.passed,
                "n_seeds": self.memory_utility_result.n_seeds,
                "mean_calibration_gain": self.memory_utility_result.mean_calibration_gain,
                "mean_welfare_gain": self.memory_utility_result.mean_welfare_gain,
                "reasons": list(self.memory_utility_result.reasons),
            },
            "gtrxl_warrant": {
                "warranted": self.gtrxl_warrant_result.warranted,
                "lag_turns": self.gtrxl_warrant_result.lag_turns,
                "n_seeds": self.gtrxl_warrant_result.n_seeds,
                "mean_gap_d256": self.gtrxl_warrant_result.mean_gap_d256,
                "mean_gap_d512": self.gtrxl_warrant_result.mean_gap_d512,
                "scaling_closure_fraction": self.gtrxl_warrant_result.scaling_closure_fraction,
                "t_stat_d512": self.gtrxl_warrant_result.t_stat_d512,
                "reasons": list(self.gtrxl_warrant_result.reasons),
            },
            "per_seed_metrics": [dict(m) for m in self.per_seed_metrics],
        }


def _slice_batch(batch: LongLagEpisodeBatch, indices: torch.Tensor) -> LongLagEpisodeBatch:
    return LongLagEpisodeBatch(
        obs=batch.obs[indices],
        dt_prev_years=batch.dt_prev_years[indices],
        season_phase=batch.season_phase[indices],
        episode_start=batch.episode_start[indices],
        is_dormant=batch.is_dormant[indices],
        value_target=batch.value_target[indices],
        long_lag_event_target=batch.long_lag_event_target[indices],
        long_lag_eval_mask=batch.long_lag_eval_mask[indices],
        value_eval_mask=batch.value_eval_mask[indices],
        long_lag_turns=batch.long_lag_turns[indices],
    )


def _train_and_evaluate_arm(
    arm: ProbeArm,
    dim: int,
    train_batch: LongLagEpisodeBatch,
    eval_batch: LongLagEpisodeBatch,
    *,
    seed: int,
    config: GTrXLDiagConfig,
) -> tuple[float, float]:
    """Train one probe arm on ``train_batch`` and return ``(eval_mae, eval_long_lag_recall)``."""
    torch.manual_seed(seed)
    device = torch.device(config.device)
    model = LongLagProbeModel(
        obs_dim=config.env_config.obs_dim,
        dim=dim,
        arm=arm,
        episodic_window=config.episodic_window,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    n_train = train_batch.batch_size
    gen = torch.Generator().manual_seed(seed + 7919)

    model.train()
    for _ in range(config.epochs):
        perm = torch.randperm(n_train, generator=gen)
        for start in range(0, n_train, config.batch_size):
            idx = perm[start : start + config.batch_size]
            mb = _slice_batch(train_batch, idx).to(device)
            optimizer.zero_grad(set_to_none=True)
            val_pred, ev_logits = model(mb)

            v_mask = mb.value_eval_mask
            val_loss = F.smooth_l1_loss(val_pred[v_mask], mb.value_target[v_mask])
            e_mask = mb.long_lag_eval_mask
            if bool(e_mask.any().item()):
                ev_loss = F.binary_cross_entropy_with_logits(
                    ev_logits[e_mask], mb.long_lag_event_target[e_mask]
                )
            else:
                ev_loss = torch.zeros((), dtype=val_loss.dtype, device=device)

            loss = val_loss + config.event_loss_weight * ev_loss
            torch.autograd.backward(loss)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        eb = eval_batch.to(device)
        val_pred, ev_logits = model(eb)
        v_mask = eb.value_eval_mask
        mae = float(
            (val_pred[v_mask].double() - eb.value_target[v_mask].double()).abs().mean().item()
        )
        e_mask = eb.long_lag_eval_mask
        preds = (ev_logits[e_mask] >= 0.0).to(dtype=torch.float64)
        targets = eb.long_lag_event_target[e_mask].double()
        recall = float((preds == targets).double().mean().item())
    return mae, recall


def run_gtrxl_warrant_diagnostic(
    config: GTrXLDiagConfig | None = None,
) -> GTrXLWarrantReport:
    """Run matched 3-arm (Stateless, Option A1 small/large, Option C1) long-lag diagnostic."""
    cfg = GTrXLDiagConfig() if config is None else config
    env = LongLagContingencyEnv(cfg.env_config)

    stateless_maes: list[float] = []
    gru_small_maes: list[float] = []
    gru_large_maes: list[float] = []
    c1_maes: list[float] = []

    stateless_recalls: list[float] = []
    gru_small_recalls: list[float] = []
    gru_large_recalls: list[float] = []
    c1_recalls: list[float] = []

    lag_means: list[float] = []
    per_seed: list[dict[str, float]] = []

    for seed in cfg.seeds:
        train_batch = env.generate(cfg.train_episodes, seed=seed * 1000 + 17)
        eval_batch = env.generate(cfg.eval_episodes, seed=seed * 1000 + 10_007)
        lag_means.append(eval_batch.mean_lag_turns)

        st_mae, st_rec = _train_and_evaluate_arm(
            "stateless", cfg.gru_small_dim, train_batch, eval_batch, seed=seed, config=cfg
        )
        gs_mae, gs_rec = _train_and_evaluate_arm(
            "option_a1", cfg.gru_small_dim, train_batch, eval_batch, seed=seed, config=cfg
        )
        gl_mae, gl_rec = _train_and_evaluate_arm(
            "option_a1", cfg.gru_large_dim, train_batch, eval_batch, seed=seed, config=cfg
        )
        c1_mae, c1_rec = _train_and_evaluate_arm(
            "option_c1", cfg.c1_dim, train_batch, eval_batch, seed=seed, config=cfg
        )

        stateless_maes.append(st_mae)
        gru_small_maes.append(gs_mae)
        gru_large_maes.append(gl_mae)
        c1_maes.append(c1_mae)

        stateless_recalls.append(st_rec)
        gru_small_recalls.append(gs_rec)
        gru_large_recalls.append(gl_rec)
        c1_recalls.append(c1_rec)

        per_seed.append(
            {
                "seed": float(seed),
                "stateless_mae": st_mae,
                "gru_small_mae": gs_mae,
                "gru_large_mae": gl_mae,
                "c1_mae": c1_mae,
                "long_lag_recall_stateless": st_rec,
                "long_lag_recall_gru_small": gs_rec,
                "long_lag_recall_gru_large": gl_rec,
                "long_lag_recall_c1": c1_rec,
            }
        )

    n_seeds = len(cfg.seeds)
    mean_lag = math.fsum(lag_means) / n_seeds

    # Astra Section 41 memory utility gate: GRU-dt (large) vs Stateless on MAE & long-lag recall.
    utility_res = evaluate_temporal_memory_utility(
        gru_calibration_scores=gru_large_maes,
        stateless_calibration_scores=stateless_maes,
        gru_welfare_scores=gru_large_recalls,
        stateless_welfare_scores=stateless_recalls,
        min_paired_seeds=min(5, n_seeds),
        calibration_higher_is_better=False,
    )

    # Option C1 (GTrXL) warrant gate: persistent >8-turn discrete-event recall gap across D scaling.
    gaps_small = [c1 - gs for c1, gs in zip(c1_recalls, gru_small_recalls, strict=True)]
    gaps_large = [c1 - gl for c1, gl in zip(c1_recalls, gru_large_recalls, strict=True)]
    warrant_min = (
        cfg.warrant_min_seeds if cfg.warrant_min_seeds is not None else max(3, min(5, n_seeds))
    )
    warrant_res = gtrxl_warrant_check(
        gaps_small,
        gaps_large,
        lag_turns=max(1, round(mean_lag)),
        min_lag_turns=8,
        min_paired_seeds=warrant_min,
    )

    st_mae_mean = math.fsum(stateless_maes) / n_seeds
    gs_mae_mean = math.fsum(gru_small_maes) / n_seeds
    gl_mae_mean = math.fsum(gru_large_maes) / n_seeds
    c1_mae_mean = math.fsum(c1_maes) / n_seeds

    st_rec_mean = math.fsum(stateless_recalls) / n_seeds
    gs_rec_mean = math.fsum(gru_small_recalls) / n_seeds
    gl_rec_mean = math.fsum(gru_large_recalls) / n_seeds
    c1_rec_mean = math.fsum(c1_recalls) / n_seeds

    scale_note = "VM-scale (>=5 seeds)" if n_seeds >= 5 else f"local diagnostic ({n_seeds} seed(s))"
    if warrant_res.warranted:
        verdict_summary = (
            f"GTrXL Option C1 WARRANTED ({scale_note}, mean_lag={mean_lag:.1f}t): "
            f"C1 recall={c1_rec_mean:.3f} exceeds scaled GRU-dt={gl_rec_mean:.3f} "
            f"(gap_small={warrant_res.mean_gap_d256:+.3f}, "
            f"gap_large={warrant_res.mean_gap_d512:+.3f}, t={warrant_res.t_stat_d512:.2f})."
        )
    else:
        reason_str = ",".join(warrant_res.reasons) if warrant_res.reasons else "none"
        verdict_summary = (
            f"Option A1 (GRU-dt) RETAINED ({scale_note}, mean_lag={mean_lag:.1f}t): "
            f"MAE stateless={st_mae_mean:.3f} -> "
            f"GRU(small/large)={gs_mae_mean:.3f}/{gl_mae_mean:.3f} "
            f"vs C1={c1_mae_mean:.3f}; recall stateless={st_rec_mean:.3f} -> "
            f"GRU={gs_rec_mean:.3f}/{gl_rec_mean:.3f} vs C1={c1_rec_mean:.3f} "
            f"[gtrxl_not_warranted: {reason_str}]."
        )

    return GTrXLWarrantReport(
        stateless_mae=st_mae_mean,
        gru_small_mae=gs_mae_mean,
        gru_large_mae=gl_mae_mean,
        c1_mae=c1_mae_mean,
        long_lag_recall_stateless=st_rec_mean,
        long_lag_recall_gru_small=gs_rec_mean,
        long_lag_recall_gru_large=gl_rec_mean,
        long_lag_recall_c1=c1_rec_mean,
        gru_beats_stateless=utility_res.passed,
        gtrxl_warranted=warrant_res.warranted,
        verdict_summary=verdict_summary,
        seeds=cfg.seeds,
        mean_lag_turns=mean_lag,
        memory_utility_result=utility_res,
        gtrxl_warrant_result=warrant_res,
        per_seed_metrics=tuple(per_seed),
    )


def _parse_seeds(raw: str) -> tuple[int, ...]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("--seeds must specify at least one integer seed")
    return tuple(int(part) for part in parts)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: ``python -m anthropocene_rl.r6.r6_long_lag_diag --seeds 0,1,2 --out ...``."""
    parser = argparse.ArgumentParser(
        description="Run Round-6 non-Markovian long-lag diagnostic (Stateless vs A1 vs C1 GTrXL)."
    )
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated seed list.")
    parser.add_argument("--train-episodes", type=int, default=256)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gru-small-dim", type=int, default=64)
    parser.add_argument("--gru-large-dim", type=int, default=128)
    parser.add_argument("--c1-dim", type=int, default=64)
    parser.add_argument("--episodic-window", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output file path.")
    args = parser.parse_args(argv)

    cfg = GTrXLDiagConfig(
        seeds=_parse_seeds(args.seeds),
        env_config=LongLagEnvConfig(seq_len=args.seq_len),
        train_episodes=args.train_episodes,
        eval_episodes=args.eval_episodes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gru_small_dim=args.gru_small_dim,
        gru_large_dim=args.gru_large_dim,
        c1_dim=args.c1_dim,
        episodic_window=args.episodic_window,
        lr=args.lr,
        device=args.device,
    )
    report = run_gtrxl_warrant_diagnostic(cfg)
    payload = report.to_dict()
    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(report.verdict_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
