"""Core Option A1 neural building blocks for Anthropocene RL Round 6 (r6).

Implements the decision-locked neural primitives from
``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`` (Sections 1.3, 3.1, 3.2, and ``IF-3``/``IF-8``):

- Pure ``float32`` activations/weights with ``float64`` semigroup decay exponents.
- Zero dropout everywhere for exact PPO ratio parity.
- Zero mutable hidden state on any ``nn.Module`` (pure functional ``forward_step``
  and ``forward_sequence`` APIs).
- Standard ONNX-compatible tensor ops only (custom explicit ``Linear + LayerNorm``
  semigroup-exact ``SemigroupLayerNormGRU``, never cuDNN ``nn.GRU``).
- Exact single-parameter budget compliance:
  - ``GlobalRegisterReadout(4, 128, 256)`` -> ``131,840`` params.
  - ``SemigroupLayerNormGRU(256)`` -> ``397,312`` params; ``(128)`` -> ``100,352`` params.
  - ``PostGRUMemoryToEntityFiLM(256, 128)`` -> ``82,432`` params.
"""

from __future__ import annotations

import math
from typing import Literal, overload

import torch
import torch.nn.functional as F
from torch import nn

from .r6_memory import apply_semigroup_decay, log_spaced_decay_rates

DEFAULT_NORM_EPS = 1e-6
MASK_FILL_VALUE = -1e9
DEFAULT_MIN_HALF_LIFE_YEARS = 0.25
DEFAULT_MAX_HALF_LIFE_YEARS = 200.0
DEFAULT_GRU_ALPHA_INIT = 0.25
DEFAULT_GTRXL_GATE_BIAS = 2.0


def _require_pos_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _require_nonneg_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _require_pos_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {out}")
    return out


class RMSNorm(nn.Module):
    """Bias-free Root Mean Square Layer Normalization (learnable ``weight [dim]`` only)."""

    def __init__(self, dim: int, eps: float = DEFAULT_NORM_EPS) -> None:
        super().__init__()
        self.dim = _require_pos_int(dim, "dim")
        self.eps = _require_pos_float(eps, "eps")
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms_inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms_inv * self.weight


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward block: ``w_down(silu(w_gate(x)) * w_up(x))``."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model")
        self.d_ff = _require_pos_int(d_ff, "d_ff")
        self.w_gate = nn.Linear(self.d_model, self.d_ff, bias=False)
        self.w_up = nn.Linear(self.d_model, self.d_ff, bias=False)
        self.w_down = nn.Linear(self.d_ff, self.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return out


class ZeroInitBoundedFiLM(nn.Module):
    """Zero-initialized bounded FiLM centered on ``c = p - 0.5`` (r5 balanced-neutral invariant).

    Applies ``x * (1 + gamma) + beta`` where ``(gamma, beta) = bound * tanh(W(p - center) / bound)``
    with zero-initialized ``Linear(cond_dim, 2 * d_model, bias=True)``.
    """

    def __init__(
        self,
        cond_dim: int,
        d_model: int,
        bound: float = 1.0,
        *,
        center: float = 0.5,
    ) -> None:
        super().__init__()
        self.cond_dim = _require_pos_int(cond_dim, "cond_dim")
        self.d_model = _require_pos_int(d_model, "d_model")
        self.bound = _require_pos_float(bound, "bound")
        if isinstance(center, bool) or not isinstance(center, (int, float)):
            raise ValueError(f"center must be a finite float, got {center!r}")
        if not math.isfinite(float(center)):
            raise ValueError(f"center must be finite, got {center!r}")
        self.center = float(center)

        self.proj = nn.Linear(self.cond_dim, 2 * self.d_model, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def gamma_beta(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.proj(cond - self.center)
        bounded = self.bound * torch.tanh(raw / self.bound)
        gamma, beta = bounded.chunk(2, dim=-1)
        return gamma, beta

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.gamma_beta(cond)
        while gamma.ndim < x.ndim:
            gamma = gamma.unsqueeze(-2)
            beta = beta.unsqueeze(-2)
        return x * (1.0 + gamma) + beta


class QKNormMultiHeadAttention(nn.Module):
    """Bias-free Multi-Head Attention with per-head QK-RMSNorm and NaN-proof masking.

    All four projections (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``) use ``bias=False``
    to eliminate zero-gradient key-bias gauge drift. Safe masked softmax uses ``-1e9`` fill
    and explicit post-softmax zeroing so completely masked rows remain finite and zero-grad.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        *,
        eps: float = DEFAULT_NORM_EPS,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model")
        self.num_heads = _require_pos_int(num_heads, "num_heads")
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        self.d_head = self.d_model // self.num_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head, eps=eps)
        self.k_norm = RMSNorm(self.d_head, eps=eps)

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        key_valid_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv: torch.Tensor | None = None,
        return_attn_entropy: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        key_valid_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv: torch.Tensor | None = None,
        return_attn_entropy: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        x: torch.Tensor,
        *,
        key_valid_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv: torch.Tensor | None = None,
        return_attn_entropy: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"x must have shape [B, S_q, d_model], got {tuple(x.shape)}")
        kv_in = x if kv is None else kv
        if kv_in.ndim != 3:
            raise ValueError(f"kv must have shape [B, S_k, d_model], got {tuple(kv_in.shape)}")

        bsz, seq_q, _ = x.shape
        seq_k = kv_in.shape[1]

        q = self.q_proj(x).view(bsz, seq_q, self.num_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, seq_k, self.num_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, seq_k, self.num_heads, self.d_head).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, S_q, S_k]

        valid: torch.Tensor | None = None
        if key_valid_mask is not None:
            if key_valid_mask.dtype != torch.bool or tuple(key_valid_mask.shape) != (bsz, seq_k):
                raise ValueError(
                    f"key_valid_mask must be bool of shape {(bsz, seq_k)}, "
                    f"got {key_valid_mask.dtype} {tuple(key_valid_mask.shape)}"
                )
            valid = key_valid_mask[:, None, None, :]
        if attn_mask is not None:
            if attn_mask.dtype != torch.bool:
                raise ValueError(f"attn_mask must have bool dtype, got {attn_mask.dtype}")
            if attn_mask.ndim == 2:
                am = attn_mask[None, None, :, :]
            elif attn_mask.ndim == 3:
                am = attn_mask[:, None, :, :]
            elif attn_mask.ndim == 4:
                am = attn_mask
            else:
                raise ValueError(
                    f"attn_mask must have rank 2, 3, or 4, got shape {tuple(attn_mask.shape)}"
                )
            valid = am if valid is None else (valid & am)

        if valid is not None:
            fill = torch.full_like(logits, MASK_FILL_VALUE)
            masked_logits = torch.where(valid, logits, fill)
            weights = torch.softmax(masked_logits, dim=-1)
            # Zero out masked positions (and completely masked rows) cleanly without NaN.
            weights = torch.where(valid, weights, torch.zeros_like(weights))
        else:
            weights = torch.softmax(logits, dim=-1)

        attended = torch.matmul(weights, v)  # [B, H, S_q, d_head]
        merged = attended.transpose(1, 2).contiguous().view(bsz, seq_q, self.d_model)
        out: torch.Tensor = self.o_proj(merged)

        if not return_attn_entropy:
            return out

        # Normalized per-head attention entropy in [0, 1] for r6_stability tripwire #3.
        safe_log_p = torch.log(weights.clamp_min(1e-12))
        raw_entropy = -(weights * safe_log_p).sum(dim=-1)  # [B, H, S_q]
        if valid is not None:
            valid_counts = valid.expand(bsz, self.num_heads, seq_q, seq_k).sum(dim=-1)  # [B,H,S_q]
            multi_key = valid_counts >= 2
            denom = torch.log(valid_counts.clamp_min(2).to(dtype=raw_entropy.dtype))
            norm_ent = torch.where(multi_key, raw_entropy / denom, torch.zeros_like(raw_entropy))
            num_multi = multi_key.sum(dim=-1)  # [B, H]
            head_entropy = torch.where(
                num_multi > 0,
                norm_ent.sum(dim=-1) / num_multi.clamp_min(1).to(dtype=raw_entropy.dtype),
                torch.zeros((bsz, self.num_heads), dtype=raw_entropy.dtype, device=x.device),
            )
        else:
            if seq_k >= 2:
                head_entropy = (raw_entropy / math.log(float(seq_k))).mean(dim=-1)
            else:
                head_entropy = torch.zeros(
                    (bsz, self.num_heads), dtype=raw_entropy.dtype, device=x.device
                )
        return out, head_entropy


class EntityTransformerBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm MHA + SwiGLU block with optional ZeroInitBoundedFiLM."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        cond_dim: int = 2,
        *,
        film_bound: float = 1.0,
        eps: float = DEFAULT_NORM_EPS,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model")
        self.num_heads = _require_pos_int(num_heads, "num_heads")
        self.d_ff = _require_pos_int(d_ff, "d_ff")
        self.cond_dim = _require_nonneg_int(cond_dim, "cond_dim")

        self.norm_attn = RMSNorm(self.d_model, eps=eps)
        self.film: ZeroInitBoundedFiLM | None = (
            ZeroInitBoundedFiLM(self.cond_dim, self.d_model, bound=film_bound)
            if self.cond_dim > 0
            else None
        )
        self.attn = QKNormMultiHeadAttention(self.d_model, self.num_heads, eps=eps)
        self.norm_ffn = RMSNorm(self.d_model, eps=eps)
        self.ffn = SwiGLU(self.d_model, self.d_ff)

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        cond: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        return_attn_entropy: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        cond: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        return_attn_entropy: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        x: torch.Tensor,
        *,
        cond: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        return_attn_entropy: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.norm_attn(x)
        if self.film is not None and cond is not None:
            h = self.film(h, cond)
        if return_attn_entropy:
            attn_out, entropy = self.attn(
                h,
                key_valid_mask=key_valid_mask,
                attn_mask=attn_mask,
                return_attn_entropy=True,
            )
            x = x + attn_out
            x = x + self.ffn(self.norm_ffn(x))
            return x, entropy

        attn_out = self.attn(
            h,
            key_valid_mask=key_valid_mask,
            attn_mask=attn_mask,
            return_attn_entropy=False,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm_ffn(x))
        return x


class GlobalRegisterReadout(nn.Module):
    """Learned global register tokens + bias-free projection + RMSNorm readout.

    At ``(num_registers=4, d_model=128, out_dim=256)``:
    ``4*128 (512) + 512*256 (131,072) + 256 = 131,840`` parameters exact.
    """

    def __init__(
        self,
        num_registers: int = 4,
        d_model: int = 128,
        out_dim: int = 256,
        *,
        eps: float = DEFAULT_NORM_EPS,
    ) -> None:
        super().__init__()
        self.num_registers = _require_pos_int(num_registers, "num_registers")
        self.d_model = _require_pos_int(d_model, "d_model")
        self.out_dim = _require_pos_int(out_dim, "out_dim")

        self.register_tokens = nn.Parameter(
            torch.empty(self.num_registers, self.d_model, dtype=torch.float32)
        )
        nn.init.normal_(self.register_tokens, std=0.02)
        self.proj = nn.Linear(self.num_registers * self.d_model, self.out_dim, bias=False)
        self.out_norm = RMSNorm(self.out_dim, eps=eps)

    @property
    def registers(self) -> nn.Parameter:
        return self.register_tokens

    def prepend(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Prepend register tokens (always present/valid) to ``tokens [B, S, d_model]``."""
        if tokens.ndim != 3 or tokens.shape[-1] != self.d_model:
            raise ValueError(
                f"tokens must have shape [B, S, {self.d_model}], got {tuple(tokens.shape)}"
            )
        bsz = tokens.shape[0]
        regs = self.register_tokens.unsqueeze(0).expand(bsz, -1, -1)
        combined = torch.cat([regs, tokens], dim=1)
        if valid_mask is None:
            return combined, None
        if valid_mask.dtype != torch.bool or tuple(valid_mask.shape) != (bsz, tokens.shape[1]):
            raise ValueError(
                f"valid_mask must be bool of shape {(bsz, tokens.shape[1])}, "
                f"got {valid_mask.dtype} {tuple(valid_mask.shape)}"
            )
        reg_valid = torch.ones((bsz, self.num_registers), dtype=torch.bool, device=tokens.device)
        return combined, torch.cat([reg_valid, valid_mask], dim=1)

    def readout(self, encoded_tokens: torch.Tensor) -> torch.Tensor:
        """Read out global summary ``z_t [B, out_dim]`` from leading register slots."""
        if encoded_tokens.ndim != 3 or encoded_tokens.shape[1] < self.num_registers:
            raise ValueError(
                f"encoded_tokens must have shape [B, >= {self.num_registers}, {self.d_model}], "
                f"got {tuple(encoded_tokens.shape)}"
            )
        reg_out = encoded_tokens[:, : self.num_registers, :].reshape(
            encoded_tokens.shape[0], self.num_registers * self.d_model
        )
        out: torch.Tensor = self.out_norm(self.proj(reg_out))
        return out

    def forward(self, encoded_tokens: torch.Tensor) -> torch.Tensor:
        return self.readout(encoded_tokens)


def _inverse_softplus_f64(rates: torch.Tensor) -> torch.Tensor:
    """Compute exact ``log(expm1(rates))`` in float64 for initializing ``b_lambda``."""
    r64 = rates.to(dtype=torch.float64)
    return torch.log(torch.expm1(r64))


def _batched_semigroup_decay(
    h_prev: torch.Tensor,
    decay_rates: torch.Tensor,
    dt_prev: float | torch.Tensor,
) -> torch.Tensor:
    """Apply semigroup-exact ``exp(-lambda * dt_prev) * h_prev`` in float64 exponent space."""
    if not isinstance(dt_prev, torch.Tensor):
        return apply_semigroup_decay(h_prev, decay_rates, float(dt_prev))

    if dt_prev.dtype == torch.bool:
        raise TypeError("dt_prev must be a numeric tensor, not bool")
    if dt_prev.ndim == 0:
        dt_f64 = dt_prev.to(device=h_prev.device, dtype=torch.float64).view(1, 1)
    elif dt_prev.ndim == 1 and dt_prev.shape[0] == h_prev.shape[0]:
        dt_f64 = dt_prev.to(device=h_prev.device, dtype=torch.float64).unsqueeze(-1)
    elif dt_prev.ndim == 2 and tuple(dt_prev.shape) == (h_prev.shape[0], 1):
        dt_f64 = dt_prev.to(device=h_prev.device, dtype=torch.float64)
    else:
        raise ValueError(
            f"dt_prev shape {tuple(dt_prev.shape)} incompatible with "
            f"h_prev {tuple(h_prev.shape)}"
        )

    if not torch.onnx.is_in_onnx_export():
        if not bool(torch.isfinite(dt_f64).all().item()):
            raise ValueError("dt_prev contains non-finite values")
        if bool((dt_f64 < 0.0).any().item()):
            raise ValueError("dt_prev must be non-negative")

    rates_f64 = decay_rates.to(device=h_prev.device, dtype=torch.float64).unsqueeze(0)
    decay = torch.exp(-rates_f64 * dt_f64)
    return (h_prev.to(dtype=torch.float64) * decay).to(dtype=h_prev.dtype)


class SemigroupLayerNormGRU(nn.Module):
    """Custom explicit ``Linear + LayerNorm`` semigroup-exact residual ``GRU-dt`` cell.

    Exact parameter formula: ``6 * dim^2 + 16 * dim``:
    - ``dim = 256`` -> ``397,312`` exact parameters.
    - ``dim = 128`` -> ``100,352`` exact parameters.

    Zero mutable state is stored on the module. Decay rates ``lambda = softplus(b_lambda)``
    are channel constants initialized to log-spaced half-lives in ``[0.25, 200.0]`` years.
    """

    def __init__(
        self,
        dim: int,
        *,
        min_half_life_years: float = DEFAULT_MIN_HALF_LIFE_YEARS,
        max_half_life_years: float = DEFAULT_MAX_HALF_LIFE_YEARS,
        alpha_init: float = DEFAULT_GRU_ALPHA_INIT,
        eps: float = DEFAULT_NORM_EPS,
    ) -> None:
        super().__init__()
        self.dim = _require_pos_int(dim, "dim")
        min_hl = _require_pos_float(min_half_life_years, "min_half_life_years")
        max_hl = _require_pos_float(max_half_life_years, "max_half_life_years")
        if max_hl < min_hl:
            raise ValueError(f"max_half_life_years ({max_hl}) must be >= {min_hl}")
        if isinstance(alpha_init, bool) or not isinstance(alpha_init, (int, float)):
            raise ValueError(f"alpha_init must be finite float, got {alpha_init!r}")
        if not math.isfinite(float(alpha_init)):
            raise ValueError(f"alpha_init must be finite, got {alpha_init!r}")

        # 6 bias-free gate projections (6 * dim^2 params); orthogonal init on recurrent U_*.
        self.w_r = nn.Linear(self.dim, self.dim, bias=False)
        self.w_z = nn.Linear(self.dim, self.dim, bias=False)
        self.w_n = nn.Linear(self.dim, self.dim, bias=False)
        self.u_r = nn.Linear(self.dim, self.dim, bias=False)
        self.u_z = nn.Linear(self.dim, self.dim, bias=False)
        self.u_n = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.orthogonal_(self.u_r.weight)
        nn.init.orthogonal_(self.u_z.weight)
        nn.init.orthogonal_(self.u_n.weight)

        # 6 LayerNorms (12 * dim params).
        self.norm_xr = nn.LayerNorm(self.dim)
        self.norm_hr = nn.LayerNorm(self.dim)
        self.norm_xz = nn.LayerNorm(self.dim)
        self.norm_hz = nn.LayerNorm(self.dim)
        self.norm_xn = nn.LayerNorm(self.dim)
        self.norm_hn = nn.LayerNorm(self.dim)

        # 3 channel vectors (3 * dim params): update bias, residual skip alpha, decay log-param.
        self.b_z = nn.Parameter(torch.zeros(self.dim, dtype=torch.float32))
        self.alpha = nn.Parameter(torch.full((self.dim,), float(alpha_init), dtype=torch.float32))
        target_rates = log_spaced_decay_rates(
            self.dim,
            min_half_life_years=min_hl,
            max_half_life_years=max_hl,
        )
        self.b_lambda = nn.Parameter(_inverse_softplus_f64(target_rates).to(dtype=torch.float32))

        # Output RMSNorm (dim params).
        self.out_norm = RMSNorm(self.dim, eps=eps)

    def decay_rates(self) -> torch.Tensor:
        """Strictly positive channel decay rates ``lambda = softplus(b_lambda)``."""
        return F.softplus(self.b_lambda)

    def half_lives_years(self) -> torch.Tensor:
        """Per-channel physical half-lives ``ln(2) / lambda`` in years."""
        return math.log(2.0) / self.decay_rates()

    @overload
    def forward_step(
        self,
        u_t: torch.Tensor,
        h_prev: torch.Tensor,
        dt_prev: float | torch.Tensor,
        *,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | bool | None = None,
        is_zero_time_retry: torch.Tensor | bool = False,
        return_gates: Literal[False] = False,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def forward_step(
        self,
        u_t: torch.Tensor,
        h_prev: torch.Tensor,
        dt_prev: float | torch.Tensor,
        *,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | bool | None = None,
        is_zero_time_retry: torch.Tensor | bool = False,
        return_gates: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]: ...

    def forward_step(
        self,
        u_t: torch.Tensor,
        h_prev: torch.Tensor,
        dt_prev: float | torch.Tensor,
        *,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | bool | None = None,
        is_zero_time_retry: torch.Tensor | bool = False,
        return_gates: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[
        torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        """Execute one pure functional ``GRU-dt`` step on ``u_t [B, dim]``."""
        if u_t.ndim != 2 or u_t.shape[-1] != self.dim:
            raise ValueError(f"u_t must have shape [B, {self.dim}], got {tuple(u_t.shape)}")
        if tuple(h_prev.shape) != tuple(u_t.shape):
            raise ValueError(
                f"h_prev shape {tuple(h_prev.shape)} must match u_t shape {tuple(u_t.shape)}"
            )
        bsz = u_t.shape[0]

        h_eff = h_prev
        if episode_start is not None:
            if episode_start.dtype != torch.bool or tuple(episode_start.shape) != (bsz,):
                raise ValueError(
                    f"episode_start must be bool of shape {(bsz,)}, "
                    f"got {episode_start.dtype} {tuple(episode_start.shape)}"
                )
            h_eff = torch.where(episode_start.unsqueeze(-1), torch.zeros_like(h_eff), h_eff)

        if isinstance(is_zero_time_retry, bool) and is_zero_time_retry:
            if isinstance(is_dormant, bool) and is_dormant:
                raise ValueError("a step cannot be both dormant and a zero-time retry")
            if (
                isinstance(is_dormant, torch.Tensor)
                and not torch.onnx.is_in_onnx_export()
                and bool(is_dormant.any().item())
            ):
                raise ValueError("a step cannot be both dormant and a zero-time retry")
            s_t = self.out_norm(u_t + self.alpha * h_eff)
            if return_gates:
                gates = {
                    "r": torch.full_like(h_eff, 0.5),
                    "z": torch.zeros_like(h_eff),
                    "h": h_eff,
                }
                return s_t, h_eff, gates
            return s_t, h_eff

        h_tilde = _batched_semigroup_decay(h_eff, self.decay_rates(), dt_prev)

        r_t = torch.sigmoid(self.norm_xr(self.w_r(u_t)) + self.norm_hr(self.u_r(h_tilde)))
        z_t = torch.sigmoid(
            self.norm_xz(self.w_z(u_t)) + self.norm_hz(self.u_z(h_tilde)) + self.b_z
        )
        n_t = torch.tanh(self.norm_xn(self.w_n(u_t)) + r_t * self.norm_hn(self.u_n(h_tilde)))
        h_gru = (1.0 - z_t) * h_tilde + z_t * n_t

        h_next = h_gru
        if isinstance(is_dormant, bool):
            if is_dormant:
                h_next = h_tilde
        elif is_dormant is not None:
            if is_dormant.dtype != torch.bool or tuple(is_dormant.shape) != (bsz,):
                raise ValueError(
                    f"is_dormant must be bool of shape {(bsz,)}, "
                    f"got {is_dormant.dtype} {tuple(is_dormant.shape)}"
                )
            h_next = torch.where(is_dormant.unsqueeze(-1), h_tilde, h_next)

        if isinstance(is_zero_time_retry, torch.Tensor):
            if is_zero_time_retry.dtype != torch.bool or tuple(is_zero_time_retry.shape) != (bsz,):
                raise ValueError(
                    f"is_zero_time_retry must be bool of shape {(bsz,)}, "
                    f"got {is_zero_time_retry.dtype} {tuple(is_zero_time_retry.shape)}"
                )
            if (
                isinstance(is_dormant, torch.Tensor)
                and not torch.onnx.is_in_onnx_export()
                and bool((is_dormant & is_zero_time_retry).any().item())
            ):
                raise ValueError("a step cannot be both dormant and a zero-time retry")
            if (
                isinstance(is_dormant, bool)
                and is_dormant
                and not torch.onnx.is_in_onnx_export()
                and bool(is_zero_time_retry.any().item())
            ):
                raise ValueError("a step cannot be both dormant and a zero-time retry")
            h_next = torch.where(is_zero_time_retry.unsqueeze(-1), h_eff, h_next)

        s_t = self.out_norm(u_t + self.alpha * h_next)
        if return_gates:
            return s_t, h_next, {"r": r_t, "z": z_t, "h": h_next}
        return s_t, h_next

    @overload
    def forward_sequence(
        self,
        u_seq: torch.Tensor,
        dt_prev_seq: torch.Tensor,
        *,
        h_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
        return_gates: Literal[False] = False,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def forward_sequence(
        self,
        u_seq: torch.Tensor,
        dt_prev_seq: torch.Tensor,
        *,
        h_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
        return_gates: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]: ...

    def forward_sequence(
        self,
        u_seq: torch.Tensor,
        dt_prev_seq: torch.Tensor,
        *,
        h_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
        return_gates: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[
        torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        """Scan ``forward_step`` over ``u_seq [B, T, dim]`` with bit-exact step parity."""
        if u_seq.ndim != 3 or u_seq.shape[-1] != self.dim:
            raise ValueError(
                f"u_seq must have shape [B, T, {self.dim}], got {tuple(u_seq.shape)}"
            )
        bsz, seq_len, _ = u_seq.shape
        if tuple(dt_prev_seq.shape) != (bsz, seq_len):
            raise ValueError(
                f"dt_prev_seq must have shape {(bsz, seq_len)}, got {tuple(dt_prev_seq.shape)}"
            )
        for name, mask in (
            ("episode_start", episode_start),
            ("is_dormant", is_dormant),
            ("is_zero_time_retry", is_zero_time_retry),
        ):
            if mask is not None and (
                mask.dtype != torch.bool or tuple(mask.shape) != (bsz, seq_len)
            ):
                raise ValueError(
                    f"{name} must be bool of shape {(bsz, seq_len)}, "
                    f"got {mask.dtype} {tuple(mask.shape)}"
                )

        h = (
            torch.zeros((bsz, self.dim), dtype=u_seq.dtype, device=u_seq.device)
            if h_init is None
            else h_init
        )
        if tuple(h.shape) != (bsz, self.dim):
            raise ValueError(f"h_init must have shape {(bsz, self.dim)}, got {tuple(h.shape)}")

        if seq_len == 0:
            empty_s = torch.empty((bsz, 0, self.dim), dtype=u_seq.dtype, device=u_seq.device)
            if return_gates:
                empty_g = torch.empty((bsz, 0, self.dim), dtype=u_seq.dtype, device=u_seq.device)
                return empty_s, h, {"r": empty_g, "z": empty_g.clone(), "h": empty_g.clone()}
            return empty_s, h

        outputs: list[torch.Tensor] = []
        r_list: list[torch.Tensor] = []
        z_list: list[torch.Tensor] = []
        h_list: list[torch.Tensor] = []

        for t in range(seq_len):
            ep_t = None if episode_start is None else episode_start[:, t]
            dorm_t = None if is_dormant is None else is_dormant[:, t]
            retry_t: torch.Tensor | bool = (
                False if is_zero_time_retry is None else is_zero_time_retry[:, t]
            )
            if return_gates:
                s_t, h, gates = self.forward_step(
                    u_seq[:, t, :],
                    h,
                    dt_prev_seq[:, t],
                    episode_start=ep_t,
                    is_dormant=dorm_t,
                    is_zero_time_retry=retry_t,
                    return_gates=True,
                )
                outputs.append(s_t)
                r_list.append(gates["r"])
                z_list.append(gates["z"])
                h_list.append(gates["h"])
            else:
                s_t, h = self.forward_step(
                    u_seq[:, t, :],
                    h,
                    dt_prev_seq[:, t],
                    episode_start=ep_t,
                    is_dormant=dorm_t,
                    is_zero_time_retry=retry_t,
                    return_gates=False,
                )
                outputs.append(s_t)

        s_seq = torch.stack(outputs, dim=1)
        if return_gates:
            return s_seq, h, {
                "r": torch.stack(r_list, dim=1),
                "z": torch.stack(z_list, dim=1),
                "h": torch.stack(h_list, dim=1),
            }
        return s_seq, h

    def forward(
        self,
        u_seq: torch.Tensor,
        dt_prev_seq: torch.Tensor,
        *,
        h_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_sequence(
            u_seq,
            dt_prev_seq,
            h_init=h_init,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_zero_time_retry,
            return_gates=False,
        )


class PostGRUMemoryToEntityFiLM(nn.Module):
    """Post-GRU Memory-to-Entity FiLM conditioning block.

    Computes ``RMSNorm(e + (1 + gamma_m) * entity_proj(e) + beta_m)`` where
    ``(gamma_m, beta_m) = film_proj(s_t)`` (zero-initialized).

    At ``(mem_dim=256, entity_dim=128)``:
    ``Linear(256, 256, bias=True) [65,792] + Linear(128, 128, bias=True) [16,512]
    + RMSNorm(128) [128] = 82,432`` exact parameters.
    """

    def __init__(
        self,
        mem_dim: int = 256,
        entity_dim: int = 128,
        *,
        eps: float = DEFAULT_NORM_EPS,
    ) -> None:
        super().__init__()
        self.mem_dim = _require_pos_int(mem_dim, "mem_dim")
        self.entity_dim = _require_pos_int(entity_dim, "entity_dim")

        self.film_proj = nn.Linear(self.mem_dim, 2 * self.entity_dim, bias=True)
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)
        self.entity_proj = nn.Linear(self.entity_dim, self.entity_dim, bias=True)
        self.out_norm = RMSNorm(self.entity_dim, eps=eps)

    def forward(self, entities: torch.Tensor, mem_state: torch.Tensor) -> torch.Tensor:
        if entities.ndim < 2 or entities.shape[-1] != self.entity_dim:
            raise ValueError(
                f"entities must have trailing dim {self.entity_dim}, got {tuple(entities.shape)}"
            )
        if mem_state.shape[-1] != self.mem_dim:
            raise ValueError(
                f"mem_state must have trailing dim {self.mem_dim}, got {tuple(mem_state.shape)}"
            )
        gamma, beta = self.film_proj(mem_state).chunk(2, dim=-1)
        while gamma.ndim < entities.ndim:
            gamma = gamma.unsqueeze(-2)
            beta = beta.unsqueeze(-2)
        modulated = (1.0 + gamma) * self.entity_proj(entities) + beta
        out: torch.Tensor = self.out_norm(entities + modulated)
        return out


class GTrXLEpisodicCrossAttention(nn.Module):
    """Dormant Phase-2 Option C1 episodic cross-attention with Parisotto et al. GRU gating.

    Instantiated only if the Phase-2 long-lag discrete-event recall gate triggers.
    Uses Pre-RMSNorm bias-free QK-Norm cross-attention over ``episodic_memory [B, W, dim]``
    followed by a Parisotto et al. (2020) GRU-style residual gate initialized with
    ``gate_bias = 2.0`` (``z = sigmoid(W_z y + U_z x - b_g)``, zero-init ``W_z, U_z``)
    so the block starts strongly identity-preserving (and exact identity when
    ``episodic_memory is None`` or all-masked).
    """

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        *,
        gate_bias: float = DEFAULT_GTRXL_GATE_BIAS,
        eps: float = DEFAULT_NORM_EPS,
    ) -> None:
        super().__init__()
        self.dim = _require_pos_int(dim, "dim")
        self.num_heads = _require_pos_int(num_heads, "num_heads")
        if isinstance(gate_bias, bool) or not isinstance(gate_bias, (int, float)):
            raise ValueError(f"gate_bias must be a finite float, got {gate_bias!r}")
        if not math.isfinite(float(gate_bias)):
            raise ValueError(f"gate_bias must be finite, got {gate_bias!r}")

        self.norm_q = RMSNorm(self.dim, eps=eps)
        self.norm_kv = RMSNorm(self.dim, eps=eps)
        self.cross_attn = QKNormMultiHeadAttention(self.dim, self.num_heads, eps=eps)

        # Parisotto et al. GRU-style residual gate parameters.
        self.w_r = nn.Linear(self.dim, self.dim, bias=False)
        self.u_r = nn.Linear(self.dim, self.dim, bias=False)
        self.w_z = nn.Linear(self.dim, self.dim, bias=False)
        self.u_z = nn.Linear(self.dim, self.dim, bias=False)
        self.w_g = nn.Linear(self.dim, self.dim, bias=False)
        self.u_g = nn.Linear(self.dim, self.dim, bias=False)
        self.b_g = nn.Parameter(torch.full((self.dim,), float(gate_bias), dtype=torch.float32))

        # Zero-init update gate projections so z = sigmoid(-gate_bias) cleanly at init.
        nn.init.zeros_(self.w_z.weight)
        nn.init.zeros_(self.u_z.weight)

    @overload
    def forward(
        self,
        x: torch.Tensor,
        episodic_memory: torch.Tensor | None,
        *,
        memory_valid_mask: torch.Tensor | None = None,
        return_gate_z: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        x: torch.Tensor,
        episodic_memory: torch.Tensor | None,
        *,
        memory_valid_mask: torch.Tensor | None = None,
        return_gate_z: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        x: torch.Tensor,
        episodic_memory: torch.Tensor | None,
        *,
        memory_valid_mask: torch.Tensor | None = None,
        return_gate_z: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.ndim not in (2, 3) or x.shape[-1] != self.dim:
            raise ValueError(
                f"x must have shape [B, {self.dim}] or [B, S, {self.dim}], got {tuple(x.shape)}"
            )
        if episodic_memory is None:
            if return_gate_z:
                return x, torch.zeros_like(x)
            return x
        if episodic_memory.ndim != 3 or episodic_memory.shape[-1] != self.dim:
            raise ValueError(
                f"episodic_memory must have shape [B, W, {self.dim}], "
                f"got {tuple(episodic_memory.shape)}"
            )

        was_2d = x.ndim == 2
        q_seq = x.unsqueeze(1) if was_2d else x
        y_seq = self.cross_attn(
            self.norm_q(q_seq),
            kv=self.norm_kv(episodic_memory),
            key_valid_mask=memory_valid_mask,
            return_attn_entropy=False,
        )
        y = y_seq.squeeze(1) if was_2d else y_seq

        r = torch.sigmoid(self.w_r(y) + self.u_r(x))
        z = torch.sigmoid(self.w_z(y) + self.u_z(x) - self.b_g)
        h = torch.tanh(self.w_g(y) + self.u_g(r * x))
        gated = (1.0 - z) * x + z * h

        if memory_valid_mask is not None:
            has_mem = memory_valid_mask.any(dim=-1, keepdim=True)  # [B, 1]
            if not was_2d:
                has_mem = has_mem.unsqueeze(-1)  # [B, 1, 1]
            gated = torch.where(has_mem, gated, x)
            z = torch.where(has_mem, z, torch.zeros_like(z))

        if return_gate_z:
            return gated, z
        return gated


__all__ = [
    "DEFAULT_GRU_ALPHA_INIT",
    "DEFAULT_GTRXL_GATE_BIAS",
    "DEFAULT_MAX_HALF_LIFE_YEARS",
    "DEFAULT_MIN_HALF_LIFE_YEARS",
    "DEFAULT_NORM_EPS",
    "MASK_FILL_VALUE",
    "EntityTransformerBlock",
    "GTrXLEpisodicCrossAttention",
    "GlobalRegisterReadout",
    "PostGRUMemoryToEntityFiLM",
    "QKNormMultiHeadAttention",
    "RMSNorm",
    "SemigroupLayerNormGRU",
    "SwiGLU",
    "ZeroInitBoundedFiLM",
]
