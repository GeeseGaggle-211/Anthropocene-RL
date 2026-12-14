"""Comprehensive tests for Round 6 Option A1 neural building blocks."""

from __future__ import annotations

import math

import pytest
import torch

from anthropocene_rl.r6.r6_blocks import (
    EntityTransformerBlock,
    GlobalRegisterReadout,
    GTrXLEpisodicCrossAttention,
    PostGRUMemoryToEntityFiLM,
    QKNormMultiHeadAttention,
    RMSNorm,
    SemigroupLayerNormGRU,
    SwiGLU,
    ZeroInitBoundedFiLM,
)
from anthropocene_rl.r6.r6_memory import apply_semigroup_decay


def _count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_exact_single_parameter_counts_and_no_k_bias() -> None:
    # 1. RMSNorm: learnable weight only (no bias).
    norm = RMSNorm(128)
    assert _count_params(norm) == 128
    assert dict(norm.named_parameters()).keys() == {"weight"}

    # 2. SwiGLU: 3 * d_model * d_ff bias-free.
    ffn = SwiGLU(128, 192)
    assert _count_params(ffn) == 3 * 128 * 192 == 73_728
    assert all("bias" not in name for name, _ in ffn.named_parameters())

    # 3. QKNormMultiHeadAttention: bias-free q/k/v/o + per-head RMSNorm(d_head).
    mha = QKNormMultiHeadAttention(128, 4)
    assert _count_params(mha) == 4 * 128 * 128 + 2 * 32 == 65_600
    assert mha.q_proj.bias is None
    assert mha.k_proj.bias is None
    assert mha.v_proj.bias is None
    assert mha.o_proj.bias is None
    assert all("bias" not in name for name, _ in mha.named_parameters())

    # 4. EntityTransformerBlock at d=128, H=4, d_ff=192 with FiLM (~140,288 spec).
    block = EntityTransformerBlock(128, 4, 192, cond_dim=2)
    assert _count_params(block) == 140_352
    assert abs(_count_params(block) - 140_288) <= 64
    assert all("k_proj.bias" not in name for name, _ in block.named_parameters())

    # Optional cond_dim=0 disables FiLM cleanly.
    block_nofilm = EntityTransformerBlock(128, 4, 192, cond_dim=0)
    assert block_nofilm.film is None
    assert _count_params(block_nofilm) == 139_584

    # 5. GlobalRegisterReadout(4, 128, 256): exact 131,840 params.
    readout = GlobalRegisterReadout(num_registers=4, d_model=128, out_dim=256)
    assert _count_params(readout) == 131_840

    # 6. SemigroupLayerNormGRU: exact 397,312 at D=256 and exact 100,352 at D=128.
    gru_256 = SemigroupLayerNormGRU(256)
    gru_128 = SemigroupLayerNormGRU(128)
    assert _count_params(gru_256) == 397_312
    assert _count_params(gru_128) == 100_352
    assert not any(isinstance(m, torch.nn.GRU) for m in gru_256.modules())

    # 7. PostGRUMemoryToEntityFiLM(256, 128): exact 82,432 params.
    m2e = PostGRUMemoryToEntityFiLM(mem_dim=256, entity_dim=128)
    assert _count_params(m2e) == 82_432

    # 8. GTrXLEpisodicCrossAttention also has zero K bias parameter anywhere.
    gtrxl = GTrXLEpisodicCrossAttention(dim=256, num_heads=4, gate_bias=2.0)
    assert gtrxl.cross_attn.k_proj.bias is None
    assert all("k_proj.bias" not in name for name, _ in gtrxl.named_parameters())


def test_zero_init_bounded_film_neutral_and_bounded() -> None:
    film = ZeroInitBoundedFiLM(cond_dim=2, d_model=16, bound=1.0)
    x = torch.randn(4, 7, 16)
    p_balanced = torch.full((4, 2), 0.5)
    p_extreme = torch.tensor([[0.9, 0.1], [0.1, 0.9], [1.0, 0.0], [0.0, 1.0]])

    # Zero init -> exact identity for every personality.
    torch.testing.assert_close(film(x, p_balanced), x, rtol=0.0, atol=0.0)
    torch.testing.assert_close(film(x, p_extreme), x, rtol=0.0, atol=0.0)

    # With huge weights, gamma and beta remain strictly bounded within (-bound, +bound),
    # and with zero bias balanced p = (0.5, 0.5) keeps c = p - 0.5 = 0 -> exact identity!
    with torch.no_grad():
        film.proj.weight[:, 0] = 100.0
        film.proj.weight[:, 1] = -100.0
        film.proj.bias.zero_()
    torch.testing.assert_close(film(x, p_balanced), x, rtol=0.0, atol=0.0)
    gamma, beta = film.gamma_beta(p_extreme)
    assert float(gamma.abs().max().item()) <= 1.0
    assert float(beta.abs().max().item()) <= 1.0
    assert float(gamma.abs().max().item()) > 0.99


def test_qk_norm_attention_all_masked_nan_proof_and_entropy() -> None:
    torch.manual_seed(7)
    mha = QKNormMultiHeadAttention(d_model=32, num_heads=4)
    x = torch.randn(3, 6, 32, requires_grad=True)
    # Row 0: normal valid mask; Row 1: ALL keys masked; Row 2: single valid key.
    valid_mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [False, False, False, False, False, False],
            [True, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    out, entropy = mha(x, key_valid_mask=valid_mask, return_attn_entropy=True)
    assert out.shape == (3, 6, 32)
    assert entropy.shape == (3, 4)
    assert bool(torch.isfinite(out).all().item())
    assert bool(torch.isfinite(entropy).all().item())
    # All-masked row produces exact 0.0 output and finite zero gradients.
    assert bool((out[1] == 0.0).all().item())
    assert bool((entropy[1] == 0.0).all().item())
    assert bool((entropy[2] == 0.0).all().item())
    assert bool((entropy[0] >= 0.0).all().item()) and bool((entropy[0] <= 1.0 + 1e-6).all().item())

    (grad_x,) = torch.autograd.grad(out.sum(), (x,))
    assert bool(torch.isfinite(grad_x).all().item())
    assert bool((grad_x[1] == 0.0).all().item())


def test_entity_permutation_equivariance_and_register_invariance() -> None:
    torch.manual_seed(11)
    block1 = EntityTransformerBlock(d_model=64, num_heads=4, d_ff=96, cond_dim=2)
    block2 = EntityTransformerBlock(d_model=64, num_heads=4, d_ff=96, cond_dim=2)
    readout = GlobalRegisterReadout(num_registers=4, d_model=64, out_dim=128)

    with torch.no_grad():
        # Give FiLM non-zero weights so personality conditioning is also exercised.
        assert block1.film is not None and block2.film is not None
        block1.film.proj.weight.normal_(std=0.1)
        block2.film.proj.weight.normal_(std=0.1)

    bsz, seq = 3, 10
    entities = torch.randn(bsz, seq, 64)
    valid = torch.tensor(
        [
            [True, True, True, True, True, True, False, False, False, False],
            [True, False, True, True, False, True, True, True, False, True],
            [True] * 10,
        ],
        dtype=torch.bool,
    )
    cond = torch.tensor([[0.5, 0.5], [0.9, 0.1], [0.2, 0.8]])

    perm = torch.tensor([7, 2, 9, 0, 4, 8, 1, 6, 3, 5], dtype=torch.long)
    inv_perm = torch.argsort(perm)

    # Original order
    x1, m1 = readout.prepend(entities, valid)
    x1 = block1(x1, cond=cond, key_valid_mask=m1)
    x1 = block2(x1, cond=cond, key_valid_mask=m1)
    z1 = readout(x1)
    ent_out1 = x1[:, 4:, :]

    # Permuted entity order
    x2, m2 = readout.prepend(entities[:, perm, :], valid[:, perm])
    x2 = block1(x2, cond=cond, key_valid_mask=m2)
    x2 = block2(x2, cond=cond, key_valid_mask=m2)
    z2 = readout(x2)
    ent_out2 = x2[:, 4:, :][:, inv_perm, :]

    # Global register readout is invariant and valid entity outputs are equivariant (< 1e-5).
    torch.testing.assert_close(z1, z2, rtol=0.0, atol=1e-5)
    for b in range(bsz):
        v_idx = valid[b]
        torch.testing.assert_close(ent_out1[b, v_idx], ent_out2[b, v_idx], rtol=0.0, atol=1e-5)


def test_semigroup_gru_half_life_init_and_dormant_semigroup_exactness() -> None:
    torch.manual_seed(42)
    gru = SemigroupLayerNormGRU(dim=64)
    rates = gru.decay_rates()
    half_lives = gru.half_lives_years()
    assert bool((rates > 0.0).all().item())
    assert math.isclose(float(half_lives[0].item()), 0.25, rel_tol=1e-5)
    assert math.isclose(float(half_lives[-1].item()), 200.0, rel_tol=1e-5)
    assert bool((half_lives[1:] > half_lives[:-1]).all().item())

    # Semigroup dormant decay exactness: 20y == 2*10y == 4*5y and matches r6_memory bitwise!
    bsz = 4
    h0 = torch.randn(bsz, 64, dtype=torch.float32)
    u_dummy = torch.randn(bsz, 64, dtype=torch.float32)
    dorm_all = torch.ones(bsz, dtype=torch.bool)

    _, h_20 = gru.forward_step(u_dummy, h0, torch.full((bsz,), 20.0), is_dormant=dorm_all)

    h_2x10 = h0
    for _ in range(2):
        _, h_2x10 = gru.forward_step(u_dummy, h_2x10, torch.full((bsz,), 10.0), is_dormant=dorm_all)

    h_4x5 = h0
    for _ in range(4):
        _, h_4x5 = gru.forward_step(u_dummy, h_4x5, torch.full((bsz,), 5.0), is_dormant=dorm_all)

    h_mem_20 = apply_semigroup_decay(h0, gru.decay_rates(), 20.0)

    # Bit-exact parity with r6_memory.apply_semigroup_decay and tight semigroup equivalence.
    torch.testing.assert_close(h_20, h_mem_20, rtol=0.0, atol=0.0)
    torch.testing.assert_close(h_20, h_2x10, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(h_20, h_4x5, rtol=0.0, atol=1e-6)

    # dt = 0 dormant step preserves h0 bitwise.
    _, h_dt0 = gru.forward_step(u_dummy, h0, torch.zeros(bsz), is_dormant=dorm_all)
    torch.testing.assert_close(h_dt0, h0, rtol=0.0, atol=0.0)

    # Zero-time retry leaves h_prev completely frozen (bitwise) and computes out_norm(u + alpha*h).
    s_retry, h_retry = gru.forward_step(u_dummy, h0, 20.0, is_zero_time_retry=True)
    torch.testing.assert_close(h_retry, h0, rtol=0.0, atol=0.0)
    expected_s_retry = gru.out_norm(u_dummy + gru.alpha * h0)
    torch.testing.assert_close(s_retry, expected_s_retry, rtol=0.0, atol=0.0)


def test_semigroup_gru_forward_step_vs_forward_sequence_parity_t32() -> None:
    torch.manual_seed(99)
    bsz, seq_len, dim = 5, 32, 64
    gru = SemigroupLayerNormGRU(dim=dim)
    u_seq = torch.randn(bsz, seq_len, dim)
    dt_seq = torch.tensor(
        [
            [20.0, 5.0, 1.0, 100.0 / 365.0, 10.0 / 365.0, 1.0 / 365.0, 0.0, 20.0] * 4
            for _ in range(bsz)
        ],
        dtype=torch.float32,
    )
    h_init = torch.randn(bsz, dim)

    # Mix episode_start, is_dormant, and is_zero_time_retry across B and T (never dormant+retry).
    episode_start = torch.zeros((bsz, seq_len), dtype=torch.bool)
    episode_start[:, 0] = True
    episode_start[1, 12] = True
    episode_start[3, 21] = True

    is_dormant = torch.zeros((bsz, seq_len), dtype=torch.bool)
    is_dormant[0, 5:9] = True
    is_dormant[2, 15:18] = True
    is_dormant[4, 25] = True

    is_retry = torch.zeros((bsz, seq_len), dtype=torch.bool)
    is_retry[0, 3] = True
    is_retry[1, 14] = True
    is_retry[2, 10] = True
    is_retry[3, 28] = True
    dt_seq = torch.where(is_retry, torch.zeros_like(dt_seq), dt_seq)

    s_seq, h_last_seq, gates_seq = gru.forward_sequence(
        u_seq,
        dt_seq,
        h_init=h_init,
        episode_start=episode_start,
        is_dormant=is_dormant,
        is_zero_time_retry=is_retry,
        return_gates=True,
    )

    h = h_init
    step_s: list[torch.Tensor] = []
    step_h: list[torch.Tensor] = []
    for t in range(seq_len):
        s_t, h, g_t = gru.forward_step(
            u_seq[:, t, :],
            h,
            dt_seq[:, t],
            episode_start=episode_start[:, t],
            is_dormant=is_dormant[:, t],
            is_zero_time_retry=is_retry[:, t],
            return_gates=True,
        )
        step_s.append(s_t)
        step_h.append(g_t["h"])
    s_step_all = torch.stack(step_s, dim=1)
    h_step_all = torch.stack(step_h, dim=1)

    torch.testing.assert_close(s_seq, s_step_all, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(h_last_seq, h, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(gates_seq["h"], h_step_all, rtol=0.0, atol=1e-5)
    # Check retry step froze hidden state exactly equal to previous step.
    torch.testing.assert_close(gates_seq["h"][0, 3], gates_seq["h"][0, 2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(gates_seq["h"][1, 14], gates_seq["h"][1, 13], rtol=0.0, atol=0.0)

    # Confirm zero mutable hidden state: repeated forward calls with same inputs are identical.
    s_seq_repeat, h_last_repeat = gru(
        u_seq,
        dt_seq,
        h_init=h_init,
        episode_start=episode_start,
        is_dormant=is_dormant,
        is_zero_time_retry=is_retry,
    )
    torch.testing.assert_close(s_seq_repeat, s_seq, rtol=0.0, atol=0.0)
    torch.testing.assert_close(h_last_repeat, h_last_seq, rtol=0.0, atol=0.0)

    # Simultaneously dormant + retry raises ValueError.
    with pytest.raises(ValueError, match="both dormant and a zero-time retry"):
        gru.forward_step(
            u_seq[:, 0, :],
            h_init,
            dt_seq[:, 0],
            is_dormant=torch.tensor([True, False, False, False, False]),
            is_zero_time_retry=torch.tensor([True, False, False, False, False]),
        )


def test_post_gru_m2e_film_and_gtrxl_identity_preserving_init() -> None:
    torch.manual_seed(17)
    m2e = PostGRUMemoryToEntityFiLM(mem_dim=256, entity_dim=128)
    entities = torch.randn(3, 15, 128)
    mem_a = torch.randn(3, 256)
    mem_b = torch.randn(3, 256)
    # Zero-init film_proj -> independent of mem_state at initialization.
    out_a = m2e(entities, mem_a)
    out_b = m2e(entities, mem_b)
    torch.testing.assert_close(out_a, out_b, rtol=0.0, atol=0.0)
    # Also broadcasts cleanly over 4D local activity tensors [B, R, A, entity_dim].
    activities = torch.randn(3, 14, 32, 128)
    act_out = m2e(activities, mem_a)
    assert act_out.shape == (3, 14, 32, 128)

    # GTrXLEpisodicCrossAttention identity-preserving init checks.
    gtrxl = GTrXLEpisodicCrossAttention(dim=64, num_heads=4, gate_bias=2.0)
    x = torch.randn(4, 64, requires_grad=True)
    mem = torch.randn(4, 16, 64)

    # 1. episodic_memory=None -> exact identity (pure Option A1).
    out_none, z_none = gtrxl(x, None, return_gate_z=True)
    torch.testing.assert_close(out_none, x, rtol=0.0, atol=0.0)
    assert bool((z_none == 0.0).all().item())

    # 2. All-masked memory -> exact identity (zero NaNs).
    all_masked = torch.zeros((4, 16), dtype=torch.bool)
    out_masked, z_masked = gtrxl(x, mem, memory_valid_mask=all_masked, return_gate_z=True)
    torch.testing.assert_close(out_masked, x, rtol=0.0, atol=0.0)
    assert bool((z_masked == 0.0).all().item())

    # 3. With valid episodic memory at gate_bias=2.0: update gate z == sigmoid(-2.0) ~ 0.1192
    #    (strongly identity-preserving) and gradients flow into x, cross_attn, and b_g.
    valid_mem = torch.ones((4, 16), dtype=torch.bool)
    out_mem, z_mem = gtrxl(x, mem, memory_valid_mask=valid_mem, return_gate_z=True)
    expected_z = 1.0 / (1.0 + math.exp(2.0))
    torch.testing.assert_close(
        z_mem, torch.full_like(z_mem, expected_z), rtol=1e-6, atol=1e-6
    )
    cos_sim = torch.nn.functional.cosine_similarity(out_mem, x, dim=-1)
    assert float(cos_sim.min().item()) > 0.90
    grads = torch.autograd.grad(out_mem.sum(), (x, gtrxl.b_g, gtrxl.cross_attn.o_proj.weight))
    assert all(bool(torch.isfinite(g).all().item()) for g in grads)
    assert float(grads[2].abs().max().item()) > 0.0

    # 4. High gate_bias approaches exact identity asymptotically.
    gtrxl_hi = GTrXLEpisodicCrossAttention(dim=64, num_heads=4, gate_bias=12.0)
    out_hi = gtrxl_hi(x.detach(), mem, memory_valid_mask=valid_mem)
    torch.testing.assert_close(out_hi, x.detach(), rtol=0.0, atol=1e-4)
