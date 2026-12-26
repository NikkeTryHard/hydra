"""Fast CPU unit tests for Opt-In 4x4 Permanent Assignment-Family Critic (`--critic-assign4x4`)."""

# ruff: noqa: E402
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import importlib.util
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open as st_safe_open

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
for _p in (str(_TPU_PKG_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hydra3_tpu.config import (
    PRIV_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
    infer_model_cfg_from_ckpt,
    payoff_vector,
)
from hydra3_tpu.model import (
    assignment4x4_perm24_and_marginals,
    forward_model,
    value_head_forward,
    value_head_forward_sb,
)
from hydra3_tpu.rl_loss import (
    critic_assign4x4_ce_loss,
    privq_minibatch_loss,
    privq_tv_loss,
    rank4_soft_ce_loss,
)
from hydra3_tpu.safetensors_io import (
    count_params,
    expected_param_specs,
    init_model_params,
    load_safetensors_metadata,
    load_safetensors_params,
    save_safetensors_params,
)

from hydra3_v8.pl120_decomp import (
    HYDRA_ARENA_CONSTANT_SUM,
    HYDRA_ARENA_UTILITY,
    S4_PERM_MATRICES,
    assignment_cross_entropy_and_grad,
    assignment_perm24_probs,
    assignment_rank_marginals,
    project_assignment_gauge,
)

_TRAIN_MOD_CACHE: Any = None


def _load_train_tpu_v72_module() -> Any:
    global _TRAIN_MOD_CACHE
    if _TRAIN_MOD_CACHE is None:
        script_path = _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py"
        spec = importlib.util.spec_from_file_location("train_tpu_v72_assign4x4_test", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _TRAIN_MOD_CACHE = mod
    return _TRAIN_MOD_CACHE


def _make_tiny_cfg(
    *,
    is_priv_qcritic: bool = True,
    critic_assign4x4: bool = False,
    critic_perm24: bool = False,
) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_assign4x4",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=is_priv_qcritic,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        critic_perm24=critic_perm24,
        critic_assign4x4=critic_assign4x4,
    )


@jax.jit
def _jit_assign_vmap_loss(a_batch: jax.Array, tgt: jax.Array) -> jax.Array:
    return jax.vmap(lambda x: critic_assign4x4_ce_loss(x, tgt))(a_batch)


def _central_fd_grad(
    x_np: np.ndarray,
    tgt_j: jax.Array,
    *,
    eps: float = 3.0e-3,
) -> np.ndarray:
    flat_x = x_np.reshape(-1)
    n = flat_x.size
    eye = np.eye(n, dtype=np.float32) * np.float32(eps)
    xp = (flat_x[None, :] + eye).reshape((n, *x_np.shape))
    xm = (flat_x[None, :] - eye).reshape((n, *x_np.shape))
    fp = np.asarray(_jit_assign_vmap_loss(jnp.asarray(xp), tgt_j), dtype=np.float32)
    fm = np.asarray(_jit_assign_vmap_loss(jnp.asarray(xm), tgt_j), dtype=np.float32)
    return ((fp - fm) / np.float32(2.0 * eps)).reshape(x_np.shape)


def test_a_doubly_stochastic_and_constant_sum() -> None:
    """Test (a): Doubly stochastic marginals (< 1e-6), constant-sum V=M@u (0.4), zero new params."""
    rng = np.random.default_rng(20261226)
    u_arena = np.asarray(HYDRA_ARENA_UTILITY, dtype=np.float32)
    u_tenhou7 = payoff_vector("tenhou", lambda_4th=9.0)

    # Check zero, moderate, and sharp high-variance logits (both unbatched [4, 4] and batched [B, 4, 4])
    test_batches = [
        np.zeros((4, 4), dtype=np.float32),
        rng.normal(0.0, 1.5, size=(16, 4, 4)).astype(np.float32),
        rng.normal(0.0, 4.0, size=(16, 4, 4)).astype(np.float32),
    ]
    for a_np in test_batches:
        a_c, s_24, log_q24, m_jax = assignment4x4_perm24_and_marginals(jnp.asarray(a_np))
        m_np = np.asarray(m_jax, dtype=np.float32)
        assert s_24.shape == (*a_np.shape[:-2], 24)
        assert log_q24.shape == (*a_np.shape[:-2], 24)
        assert m_np.shape == a_np.shape
        assert float(np.min(m_np)) >= -1.0e-7

        row_err = float(np.max(np.abs(np.sum(m_np, axis=-1) - 1.0)))
        col_err = float(np.max(np.abs(np.sum(m_np, axis=-2) - 1.0)))
        assert row_err < 1.0e-6, f"row sum error {row_err}"
        assert col_err < 1.0e-6, f"col sum error {col_err}"

        # Exact double-centering on A_c
        ac_np = np.asarray(a_c, dtype=np.float32)
        assert float(np.max(np.abs(np.sum(ac_np, axis=-1)))) < 1.0e-5
        assert float(np.max(np.abs(np.sum(ac_np, axis=-2)))) < 1.0e-5

        # Constant-sum V = M @ u (Arena sum == 0.4, Tenhou 7d sum == 0.0)
        v_arena = np.sum(m_np * u_arena, axis=-1)
        assert float(np.max(np.abs(np.sum(v_arena, axis=-1) - HYDRA_ARENA_CONSTANT_SUM))) < 1.0e-6
        v_t7 = np.sum(m_np * u_tenhou7, axis=-1)
        assert float(np.max(np.abs(np.sum(v_t7, axis=-1) - float(np.sum(u_tenhou7))))) < 1.0e-6

        # Downstream softmax(log(clip(M, 1e-7, 1.0))) reproduces M and constant-sum V
        rk4_logits = jnp.log(jnp.clip(m_jax, 1.0e-7, 1.0))
        m_via_sm = np.asarray(jax.nn.softmax(rk4_logits, axis=-1), dtype=np.float32)
        np.testing.assert_allclose(m_via_sm, m_np, atol=1.0e-6)
        v_via_sm = np.sum(m_via_sm * u_arena, axis=-1)
        assert float(np.max(np.abs(np.sum(v_via_sm, axis=-1) - HYDRA_ARENA_CONSTANT_SUM))) < 1.0e-6

    # Zero new parameters and exact value_head_forward / value_head_forward_sb parity
    cfg_on = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=True)
    cfg_off = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=False)
    assert expected_param_specs(cfg_on) == expected_param_specs(cfg_off)
    p_on = init_model_params(cfg_on, seed=17)
    p_off = init_model_params(cfg_off, seed=17)
    assert count_params(p_on) == count_params(p_off)
    p_on["critic.w_rank4"] = jnp.asarray(
        rng.normal(0.0, 2.0, size=(16, cfg_on.width)).astype(np.float32)
    )
    p_on["critic.b_rank4"] = jnp.asarray(rng.normal(0.0, 1.5, size=(16,)).astype(np.float32))

    B = 7
    enc = jnp.asarray(
        rng.normal(0.0, 0.5, size=(B, SEQ_LEN, cfg_on.width)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    rk4, hlg, p24, a4 = value_head_forward(
        p_on, cfg_on, enc, return_perm24=True, return_assign4x4=True
    )
    assert p24 is None
    assert a4 is not None and a4.shape == (B, 4, 4)
    assert rk4.shape == (B, 4, 4)
    m_vh = np.asarray(jax.nn.softmax(rk4, axis=-1), dtype=np.float32)
    assert float(np.max(np.abs(np.sum(m_vh, axis=-1) - 1.0))) < 1.0e-6
    assert float(np.max(np.abs(np.sum(m_vh, axis=-2) - 1.0))) < 1.0e-6
    v_vh = np.sum(m_vh * u_arena[None, None, :], axis=-1)
    assert float(np.max(np.abs(np.sum(v_vh, axis=-1) - HYDRA_ARENA_CONSTANT_SUM))) < 1.0e-6

    n_sb = (B + 2) // 3
    enc_np = np.asarray(enc, dtype=np.float32)
    enc_sb = np.zeros((n_sb, 128, cfg_on.width), dtype=np.float32)
    for b_i in range(B):
        sb_i, slot = divmod(b_i, 3)
        enc_sb[sb_i, slot * SEQ_LEN : (slot + 1) * SEQ_LEN, :] = enc_np[b_i]
    rk4_sb, hlg_sb, p24_sb, a4_sb = value_head_forward_sb(
        p_on,
        cfg_on,
        jnp.asarray(enc_sb, dtype=jnp.bfloat16),
        B,
        use_pallas=False,
        return_perm24=True,
        return_assign4x4=True,
    )
    assert p24_sb is None and a4_sb is not None
    np.testing.assert_allclose(np.asarray(rk4_sb), np.asarray(rk4), atol=1.0e-4)
    np.testing.assert_allclose(np.asarray(hlg_sb), np.asarray(hlg), atol=1.0e-4)
    np.testing.assert_allclose(np.asarray(a4_sb), np.asarray(a4), atol=1.0e-4)


def test_b_exact_parity_against_pl120_decomp() -> None:
    """Test (b): Exact < 1e-6 parity against hydra3_v8/pl120_decomp.py and A=0 scale calibration."""
    rng = np.random.default_rng(20261227)
    a_np = rng.normal(0.0, 2.0, size=(24, 4, 4)).astype(np.float32)
    a_jax = jnp.asarray(a_np)

    a_c, _, log_q24, m_jax = assignment4x4_perm24_and_marginals(a_jax)
    ref_ac = project_assignment_gauge(a_np)
    ref_log_q24, _ = assignment_perm24_probs(a_np)
    ref_m, ref_v = assignment_rank_marginals(a_np)

    np.testing.assert_allclose(np.asarray(a_c), ref_ac, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(log_q24), ref_log_q24, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(m_jax), ref_m, atol=1.0e-6)
    got_v = np.asarray(m_jax, dtype=np.float64) @ HYDRA_ARENA_UTILITY
    np.testing.assert_allclose(got_v, ref_v, atol=1.0e-6)

    # Exact permutation targets across all 24 permutations in S_4
    perm_targets = S4_PERM_MATRICES.astype(np.float32)
    ref_losses, ref_grads = assignment_cross_entropy_and_grad(a_np, perm_targets)
    got_loss, got_grad = jax.value_and_grad(
        lambda x: critic_assign4x4_ce_loss(x, jnp.asarray(perm_targets), scale=0.25)
    )(a_jax)
    assert math.isclose(float(got_loss), float(0.25 * np.mean(ref_losses)), abs_tol=1.0e-6)
    np.testing.assert_allclose(np.asarray(got_grad), (0.25 / 24.0) * ref_grads, atol=1.0e-6)

    # Doubly-stochastic soft targets (random convex combinations of S_4 permutations, same B=24 shape)
    w_raw = rng.exponential(1.0, size=(24, 24))
    w_q24 = w_raw / np.sum(w_raw, axis=-1, keepdims=True)
    m_ds_soft = np.einsum("bk,kir->bir", w_q24, S4_PERM_MATRICES).astype(np.float32)
    a_soft_np = rng.normal(0.0, 1.8, size=(24, 4, 4)).astype(np.float32)
    ref_l_ds, ref_g_ds = assignment_cross_entropy_and_grad(a_soft_np, m_ds_soft)
    got_l_ds, got_g_ds = jax.value_and_grad(
        lambda x: critic_assign4x4_ce_loss(x, jnp.asarray(m_ds_soft), scale=0.25)
    )(jnp.asarray(a_soft_np))
    assert math.isclose(float(got_l_ds), float(0.25 * np.mean(ref_l_ds)), abs_tol=1.0e-6)
    np.testing.assert_allclose(np.asarray(got_g_ds), (0.25 / 24.0) * ref_g_ds, atol=1.0e-6)

    # Verify scale=0.25 matches 4-seat-mean rank4_soft_ce_loss gradient norm 1.000x at A=0
    a_zero = jnp.zeros((24, 4, 4), dtype=jnp.float32)
    g_assign_0 = np.asarray(
        jax.grad(lambda x: critic_assign4x4_ce_loss(x, jnp.asarray(perm_targets), scale=0.25))(
            a_zero
        ),
        dtype=np.float32,
    )
    g_rk4_0 = np.asarray(
        jax.grad(lambda x: rank4_soft_ce_loss(x, jnp.asarray(perm_targets)))(a_zero),
        dtype=np.float32,
    )
    np.testing.assert_allclose(g_assign_0, g_rk4_0, atol=1.0e-7)
    norm_ratio = float(np.linalg.norm(g_assign_0) / np.linalg.norm(g_rk4_0))
    assert math.isclose(norm_ratio, 1.0, abs_tol=1.0e-6)


def test_c_exact_9dof_gauge_invariance() -> None:
    """Test (c): Exact 9-DoF gauge invariance under A + row[:, None] + col[None, :] (< 1e-5)."""
    rng = np.random.default_rng(20261228)
    B = 12
    a_np = rng.normal(0.0, 2.0, size=(B, 4, 4)).astype(np.float32)
    row_shift = rng.normal(0.0, 8.0, size=(B, 4, 1)).astype(np.float32)
    col_shift = rng.normal(0.0, 8.0, size=(B, 1, 4)).astype(np.float32)
    a_shifted = a_np + row_shift + col_shift

    ac_1, s_1, lq_1, m_1 = assignment4x4_perm24_and_marginals(jnp.asarray(a_np))
    ac_2, s_2, lq_2, m_2 = assignment4x4_perm24_and_marginals(jnp.asarray(a_shifted))
    np.testing.assert_allclose(np.asarray(ac_1), np.asarray(ac_2), atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(s_1), np.asarray(s_2), atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(lq_1), np.asarray(lq_2), atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(m_1), np.asarray(m_2), atol=1.0e-6)

    tgt = jnp.asarray(S4_PERM_MATRICES[rng.integers(0, 24, size=(B,))], dtype=jnp.float32)
    l_1, g_1 = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt))(jnp.asarray(a_np))
    l_2, g_2 = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt))(
        jnp.asarray(a_shifted)
    )
    assert math.isclose(float(l_1), float(l_2), abs_tol=1.0e-5)
    np.testing.assert_allclose(np.asarray(g_1), np.asarray(g_2), atol=1.0e-5)

    # Analytical gradient is strictly orthogonal to row/col gauge subspace
    g1_np = np.asarray(g_1, dtype=np.float32)
    assert float(np.max(np.abs(np.sum(g1_np, axis=-1)))) < 1.0e-6
    assert float(np.max(np.abs(np.sum(g1_np, axis=-2)))) < 1.0e-6


def test_d_gradient_fd_autodiff_soft_fallback_and_zero_rows() -> None:
    """Test (d): Central FD & autodiff parity (< 1e-4), non-DS soft fallback, all-zero rows."""
    rng = np.random.default_rng(20261229)

    # 1. Exact perm + doubly-stochastic soft rows: custom_vjp vs JAX autodiff vs central FD
    a_ds = rng.normal(0.0, 1.3, size=(4, 4, 4)).astype(np.float32)
    w_q = rng.dirichlet(np.ones(24), size=(2,))
    ds_soft = np.einsum("bk,kir->bir", w_q, S4_PERM_MATRICES).astype(np.float32)
    tgt_ds = np.concatenate([S4_PERM_MATRICES[[3, 19]].astype(np.float32), ds_soft], axis=0)
    tgt_ds_j = jnp.asarray(tgt_ds)

    def _pure_autodiff_ds(x: jax.Array) -> jax.Array:
        a_c, s_24, _, _ = assignment4x4_perm24_and_marginals(x)
        lse = jax.nn.logsumexp(s_24, axis=-1)
        dot = jnp.sum(a_c * tgt_ds_j, axis=(-2, -1))
        return jnp.float32(0.25) * jnp.mean(lse - dot)

    l_vjp, g_vjp = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_ds_j))(
        jnp.asarray(a_ds)
    )
    l_ad, g_ad = jax.value_and_grad(_pure_autodiff_ds)(jnp.asarray(a_ds))
    g_fd = _central_fd_grad(a_ds, tgt_ds_j)

    assert math.isclose(float(l_vjp), float(l_ad), abs_tol=1.0e-6)
    np.testing.assert_allclose(np.asarray(g_vjp), np.asarray(g_ad), atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(g_vjp), g_fd, atol=1.0e-4)

    # 2. Non-doubly-stochastic soft targets (same B=4 shape -> zero recompile): exact fallback + FD
    a_soft = rng.normal(0.0, 1.0, size=(4, 4, 4)).astype(np.float32)
    tgt_nonds = np.array(
        [
            [
                [0.7, 0.2, 0.1, 0.0],
                [0.6, 0.2, 0.1, 0.1],
                [0.5, 0.3, 0.1, 0.1],
                [0.4, 0.3, 0.2, 0.1],
            ],
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.0, 0.0, 0.0, 0.0],
                [0.2, 0.5, 0.2, 0.1],
                [0.0, 0.0, 0.0, 0.0],
            ],
            [
                [0.25, 0.25, 0.25, 0.25],
                [0.8, 0.1, 0.05, 0.05],
                [0.8, 0.1, 0.05, 0.05],
                [0.8, 0.1, 0.05, 0.05],
            ],
            [
                [0.5, 0.5, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.5],
                [0.2, 0.3, 0.2, 0.3],
            ],
        ],
        dtype=np.float32,
    )
    tgt_nonds_j = jnp.asarray(tgt_nonds)

    def _ref_soft_fallback(x: jax.Array) -> jax.Array:
        _, _, _, m = assignment4x4_perm24_and_marginals(x)
        return rank4_soft_ce_loss(jnp.log(jnp.clip(m, 1.0e-7, 1.0)), tgt_nonds_j)

    l_fb, g_fb = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_nonds_j))(
        jnp.asarray(a_soft)
    )
    l_ref_fb, g_ref_fb = jax.value_and_grad(_ref_soft_fallback)(jnp.asarray(a_soft))
    g_fb_fd = _central_fd_grad(a_soft, tgt_nonds_j)
    assert math.isclose(float(l_fb), float(l_ref_fb), abs_tol=1.0e-6)
    np.testing.assert_allclose(np.asarray(g_fb), np.asarray(g_ref_fb), atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(g_fb), g_fb_fd, atol=1.0e-4)

    # 3. Mixed batch (DS + non-DS soft + all-zero held-out rows): FD parity + exact 0.0 held-out grad
    a_mix = rng.normal(0.0, 1.1, size=(4, 4, 4)).astype(np.float32)
    tgt_mix = np.zeros((4, 4, 4), dtype=np.float32)
    tgt_mix[0] = S4_PERM_MATRICES[7].astype(np.float32)
    tgt_mix[1] = tgt_nonds[0]
    tgt_mix[2] = ds_soft[0]
    # tgt_mix[3] stays all-zero (held-out lane)
    tgt_mix_j = jnp.asarray(tgt_mix)

    l_mix, g_mix = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_mix_j))(
        jnp.asarray(a_mix)
    )
    g_mix_fd = _central_fd_grad(a_mix, tgt_mix_j)
    np.testing.assert_allclose(np.asarray(g_mix), g_mix_fd, atol=1.0e-4)
    np.testing.assert_array_equal(np.asarray(g_mix[3]), np.zeros((4, 4), dtype=np.float32))

    # Mutating logits of held-out zero row produces exact 0.0 loss and grad delta
    a_mix_mut = a_mix.copy()
    a_mix_mut[3] = rng.normal(0.0, 25.0, size=(4, 4)).astype(np.float32)
    l_mix_mut, g_mix_mut = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_mix_j))(
        jnp.asarray(a_mix_mut)
    )
    assert float(l_mix_mut) == float(l_mix)
    np.testing.assert_array_equal(np.asarray(g_mix_mut), np.asarray(g_mix))

    # 4. All-zero batch gives exact 0.0 loss & exact 0.0 gradient; extreme sharp DS logits have zero NaNs
    l_zero, g_zero = jax.value_and_grad(
        lambda x: critic_assign4x4_ce_loss(x, jnp.zeros((4, 4, 4), dtype=jnp.float32))
    )(jnp.asarray(a_mix))
    assert float(l_zero) == 0.0
    np.testing.assert_array_equal(np.asarray(g_zero), np.zeros((4, 4, 4), dtype=np.float32))

    a_sharp = jnp.asarray(rng.normal(0.0, 40.0, size=(8, 4, 4)).astype(np.float32))
    t_sharp = jnp.asarray(S4_PERM_MATRICES[:8].astype(np.float32))
    l_sharp, g_sharp = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, t_sharp))(a_sharp)
    assert math.isfinite(float(l_sharp)) and float(l_sharp) >= 0.0
    assert bool(jnp.all(jnp.isfinite(g_sharp)))


def test_e_config_mutual_exclusion_and_safetensors_roundtrip() -> None:
    """Test (e): Mutual-exclusion fail-closed, safetensors metadata save & infer round-trip, CLI."""
    tmod = _load_train_tpu_v72_module()

    # Config mutual-exclusion fail-closed
    for factory in (
        lambda: V72ModelConfig(is_priv_qcritic=True, critic_perm24=True, critic_assign4x4=True),
        lambda: V72ModelConfig.from_preset(
            "4m_nogru", is_priv_qcritic=True, critic_perm24=True, critic_assign4x4=True
        ),
        lambda: V72ModelConfig(is_priv_qcritic=False, critic_perm24=True, critic_assign4x4=True),
    ):
        try:
            factory()
            raise AssertionError("Expected ValueError when both critic_perm24 and critic_assign4x4")
        except ValueError:
            pass

    # Actor isolation when critic_assign4x4=True on non-privq config
    actor_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False, critic_assign4x4=True)
    assert actor_cfg.uses_critic_assign4x4 is False

    with tempfile.TemporaryDirectory(prefix="test_critic_assign4x4_") as td:
        tmp = Path(td)
        for assign_flag in (True, False):
            cfg = V72ModelConfig.from_preset(
                "4m_nogru", is_priv_qcritic=True, critic_assign4x4=assign_flag
            )
            assert cfg.uses_critic_assign4x4 is assign_flag
            params = init_model_params(cfg, seed=200 + int(assign_flag))
            ckpt_path = tmp / f"privq_assign4x4_{int(assign_flag)}.safetensors"
            save_safetensors_params(ckpt_path, params, cfg=cfg)

            meta = load_safetensors_metadata(ckpt_path)
            if assign_flag:
                assert meta.get("critic_assign4x4") == "true"
            else:
                assert "critic_assign4x4" not in meta

            with st_safe_open(str(ckpt_path), framework="numpy") as fh:
                keys = list(fh.keys())
                shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
                raw_meta = dict(fh.metadata() or {})

            inf_cfg = infer_model_cfg_from_ckpt(
                keys, shapes, preset="auto", is_priv_qcritic=True, metadata=raw_meta
            )
            assert inf_cfg.critic_assign4x4 is assign_flag
            assert inf_cfg.uses_critic_assign4x4 is assign_flag
            assert inf_cfg.critic_perm24 is False

            loaded = load_safetensors_params(ckpt_path, inf_cfg, strict=True)
            assert set(loaded) == set(params)
            for k in params:
                np.testing.assert_array_equal(np.asarray(loaded[k]), np.asarray(params[k]))

            # Verify _cfg_meta_flags + _build_ckpt_metadata round-trip
            built_meta = tmod._build_ckpt_metadata(
                git_sha="deadbeef",
                preset="4m_nogru",
                backend="xla",
                is_ema=False,
                ema_kind="privq",
                gen=1,
                total_decisions=65536,
                opt_mode="adamw",
                use_muon=False,
                **tmod._cfg_meta_flags(cfg),
            )
            if assign_flag:
                assert built_meta.get("critic_assign4x4") == "true"
            else:
                assert "critic_assign4x4" not in built_meta

        # CLI checks in train_tpu_v72.py
        base_argv = ["--tables-dir", str(tmp), "--out-dir", str(tmp / "out")]
        args_default = tmod.parse_args(base_argv)
        assert args_default.critic_assign4x4 is False
        assert "critic_assign4x4" not in args_default._explicit_arch_flags

        args_flag = tmod.parse_args([*base_argv, "--critic-assign4x4"])
        assert args_flag.critic_assign4x4 is True
        assert "critic_assign4x4" in args_flag._explicit_arch_flags

        try:
            tmod.parse_args([*base_argv, "--critic-perm24", "--critic-assign4x4"])
            raise AssertionError("Expected ValueError on --critic-perm24 + --critic-assign4x4")
        except ValueError:
            pass

        assign_ckpt = tmp / "privq_assign4x4_1.safetensors"
        assert (
            tmod.resolve_privq_critic_assign4x4(args_default, init_privq_path=str(assign_ckpt))
            is True
        )
        assert args_default.critic_assign4x4 is True

        args_resume = tmod.parse_args(base_argv)
        tmod._reconcile_resume_arch_flags(
            args_resume, {"critic_assign4x4": True}, {}, resume_dir=tmp
        )
        assert args_resume.critic_assign4x4 is True


def test_f_warmstart_065_rescale_helper() -> None:
    """Test (f): One-time 0.65x warm-start rescale reduces CE shock and is no-op on assign4x4 ckpt."""
    rng = np.random.default_rng(20261230)
    tmod = _load_train_tpu_v72_module()

    # Construct mid-skewed Bayes-optimal independent-softmax `bc_privq` logits A_bc = log(M_true)
    # for true doubly-stochastic state marginals M_true: plugging independent log(M_true) directly
    # into the permanent energy over-sharpens marginals, and the verified 0.65x warm-start rescale
    # strictly lowers the initial assign4x4 CE shock.
    B = 64
    a_true = rng.normal(0.0, 1.2, size=(B, 4, 4)).astype(np.float32)
    _, _, _, m_true_j = assignment4x4_perm24_and_marginals(jnp.asarray(a_true))
    a_bc = jnp.log(jnp.clip(m_true_j, 1.0e-6, 1.0))
    ce_unscaled = float(critic_assign4x4_ce_loss(a_bc, m_true_j))
    ce_rescaled = float(
        critic_assign4x4_ce_loss(
            a_bc * jnp.float32(tmod.CRITIC_ASSIGN4X4_WARMSTART_SCALE), m_true_j
        )
    )
    assert ce_rescaled < ce_unscaled, (
        "Expected 0.65x warm-start rescale to reduce CE shock: "
        f"ce_rescaled={ce_rescaled:.4f} >= ce_unscaled={ce_unscaled:.4f}"
    )

    cfg_assign = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=True)
    cfg_plain = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=False)
    p_src = init_model_params(cfg_plain, seed=31)
    p_src["critic.w_rank4"] = jnp.asarray(
        rng.normal(0.0, 1.0, size=(16, cfg_plain.width)).astype(np.float32)
    )
    p_src["critic.b_rank4"] = jnp.asarray(rng.normal(0.0, 0.5, size=(16,)).astype(np.float32))

    with tempfile.TemporaryDirectory(prefix="test_assign4x4_warmstart_") as td:
        tmp = Path(td)
        plain_ckpt = tmp / "bc_privq_plain.safetensors"
        assign_ckpt = tmp / "privq_already_assign4x4.safetensors"
        save_safetensors_params(plain_ckpt, p_src, cfg=cfg_plain)
        save_safetensors_params(assign_ckpt, p_src, cfg=cfg_assign)

        # 1. Non-assign4x4 source ckpt + fresh warm-start -> applies exact 0.65x rescale
        p_out, applied = tmod.maybe_rescale_privq_assign4x4_warmstart(
            p_src, cfg_assign, source_ckpt_path=str(plain_ckpt), is_resume=False
        )
        assert applied is True
        np.testing.assert_allclose(
            np.asarray(p_out["critic.w_rank4"]),
            np.asarray(p_src["critic.w_rank4"]) * 0.65,
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            np.asarray(p_out["critic.b_rank4"]),
            np.asarray(p_src["critic.b_rank4"]) * 0.65,
            atol=1.0e-6,
        )
        for k in p_src:
            if k not in ("critic.w_rank4", "critic.b_rank4"):
                np.testing.assert_array_equal(np.asarray(p_out[k]), np.asarray(p_src[k]))

        # 2. Already-assign4x4 source ckpt -> strict no-op
        p_noop_meta, applied_meta = tmod.maybe_rescale_privq_assign4x4_warmstart(
            p_src, cfg_assign, source_ckpt_path=str(assign_ckpt), is_resume=False
        )
        assert applied_meta is False
        np.testing.assert_array_equal(
            np.asarray(p_noop_meta["critic.w_rank4"]), np.asarray(p_src["critic.w_rank4"])
        )
        np.testing.assert_array_equal(
            np.asarray(p_noop_meta["critic.b_rank4"]), np.asarray(p_src["critic.b_rank4"])
        )

        # 3. Resume -> strict no-op even if source lacks assign4x4 metadata
        p_noop_res, applied_res = tmod.maybe_rescale_privq_assign4x4_warmstart(
            p_src, cfg_assign, source_ckpt_path=str(plain_ckpt), is_resume=True
        )
        assert applied_res is False
        np.testing.assert_array_equal(
            np.asarray(p_noop_res["critic.w_rank4"]), np.asarray(p_src["critic.w_rank4"])
        )

        # 4. Disabled critic_assign4x4 -> strict no-op
        p_noop_off, applied_off = tmod.maybe_rescale_privq_assign4x4_warmstart(
            p_src, cfg_plain, source_ckpt_path=str(plain_ckpt), is_resume=False
        )
        assert applied_off is False
        np.testing.assert_array_equal(
            np.asarray(p_noop_off["critic.w_rank4"]), np.asarray(p_src["critic.w_rank4"])
        )


def test_g_zero_delta_regression_when_disabled() -> None:
    """Test (g): Exact zero-delta regression when critic_assign4x4=False and wired loss parity."""
    rng = np.random.default_rng(20261231)
    B = 4
    cfg_off = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=False)
    cfg_on = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=True)
    p = init_model_params(cfg_off, seed=77)
    p["critic.w_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.8, size=(16, cfg_off.width)).astype(np.float32)
    )
    p["critic.b_rank4"] = jnp.asarray(rng.normal(0.0, 0.4, size=(16,)).astype(np.float32))

    tok = jnp.asarray(
        rng.normal(0.0, 0.35, size=(B, SEQ_LEN, PRIV_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ev = jnp.zeros((B, cfg_off.max_events), dtype=jnp.uint32)
    el = jnp.zeros((B,), dtype=jnp.int32)
    ch_desc = np.full((B, 16), -1, dtype=np.int8)
    ch_desc[:, 0] = 0
    ch_desc[:, 1] = 1
    ch_desc[:, 3] = 0
    ch_desc[:, 7] = 0
    ch_desc_j = jnp.asarray(ch_desc)

    out_off = forward_model(
        p,
        cfg_off,
        tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc_j,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_off.assign4x4_logits is None
    assert out_off.perm24_logits is None
    assert out_off.rank4_logits is not None and out_off.hlgauss_logits is not None

    # Backward-compatible 2-tuple and 3-tuple return contracts of value_head_forward stay intact
    rk4_2, hlg_2 = value_head_forward(p, cfg_off, out_off.encoded)
    rk4_3, hlg_3, p24_3 = value_head_forward(p, cfg_off, out_off.encoded, return_perm24=True)
    assert p24_3 is None
    np.testing.assert_array_equal(np.asarray(rk4_2), np.asarray(out_off.rank4_logits))
    np.testing.assert_array_equal(np.asarray(rk4_3), np.asarray(out_off.rank4_logits))
    np.testing.assert_array_equal(np.asarray(hlg_2), np.asarray(out_off.hlgauss_logits))
    np.testing.assert_array_equal(np.asarray(hlg_3), np.asarray(out_off.hlgauss_logits))

    # Wired privq_minibatch_loss and privq_tv_loss exact checks for both off and on
    rl_cfg = V72RlConfig(
        q_rk4_weight=0.0,
        q_mse_weight=0.0,
        hlgauss_weight=0.0,
        rank4_weight=1.0,
    )
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    term_oh = jnp.asarray(S4_PERM_MATRICES[[1, 6, 14, 22]].astype(np.float32))
    term_ret = jnp.sum(term_oh[:, 0, :] * u4[None, :], axis=-1)
    hlg_tgt = jnp.zeros((B,), dtype=jnp.float32)
    hlg_mask = jnp.zeros((B,), dtype=jnp.float32)

    l_mb_off, aux_mb_off = privq_minibatch_loss(
        p,
        cfg_off,
        rl_cfg,
        tokens_priv_bf16=tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc_j,
        returns=term_ret,
        rank4_soft_tgt=term_oh,
        hlgauss_tgt=hlg_tgt,
        hlgauss_mask=hlg_mask,
        u4=u4,
        kernel_ops={},
    )
    ref_rk4_off = float(rank4_soft_ce_loss(out_off.rank4_logits, term_oh))
    assert math.isclose(float(l_mb_off), ref_rk4_off, abs_tol=1.0e-6)
    assert math.isclose(float(aux_mb_off["v_rk4_ce"]), ref_rk4_off, abs_tol=1.0e-6)

    out_on = forward_model(
        p,
        cfg_on,
        tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc_j,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_on.assign4x4_logits is not None and out_on.perm24_logits is None
    (l_mb_on, aux_mb_on), g_mb_on = jax.value_and_grad(
        lambda params: privq_minibatch_loss(
            params,
            cfg_on,
            rl_cfg,
            tokens_priv_bf16=tok,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc_j,
            returns=term_ret,
            rank4_soft_tgt=term_oh,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            kernel_ops={},
        ),
        has_aux=True,
    )(p)
    ref_assign_on = float(critic_assign4x4_ce_loss(out_on.assign4x4_logits, term_oh))
    assert math.isclose(float(l_mb_on), ref_assign_on, abs_tol=1.0e-6)
    assert math.isclose(float(aux_mb_on["v_rk4_ce"]), ref_assign_on, abs_tol=1.0e-6)
    assert bool(jnp.all(jnp.isfinite(g_mb_on["critic.w_rank4"])))
    assert float(jnp.linalg.norm(g_mb_on["critic.w_rank4"])) > 1.0e-5

    (l_tv_on, aux_tv_on), g_tv_on = jax.value_and_grad(
        lambda params: privq_tv_loss(
            params,
            cfg_on,
            rl_cfg,
            tokens_priv_bf16=tok,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc_j,
            term_returns=term_ret,
            term_rank4_onehot=term_oh,
            u4=u4,
            kernel_ops={},
        ),
        has_aux=True,
    )(p)
    assert math.isclose(float(l_tv_on), ref_assign_on, abs_tol=1.0e-6)
    assert math.isclose(float(aux_tv_on["tv_v_rk4_ce"]), ref_assign_on, abs_tol=1.0e-6)
    assert bool(jnp.all(jnp.isfinite(g_tv_on["critic.w_rank4"])))

    # Actor with critic_assign4x4=True has exact bit-identical value_head outputs to False
    cfg_act_off = _make_tiny_cfg(is_priv_qcritic=False, critic_assign4x4=False)
    cfg_act_on = _make_tiny_cfg(is_priv_qcritic=False, critic_assign4x4=True)
    p_act = init_model_params(cfg_act_off, seed=88)
    enc_act = jnp.asarray(
        rng.normal(0.0, 0.35, size=(B, SEQ_LEN, cfg_act_off.width)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    rk4_a_off, hlg_a_off, p24_a_off, a4_a_off = value_head_forward(
        p_act, cfg_act_off, enc_act, return_perm24=True, return_assign4x4=True
    )
    rk4_a_on, hlg_a_on, p24_a_on, a4_a_on = value_head_forward(
        p_act, cfg_act_on, enc_act, return_perm24=True, return_assign4x4=True
    )
    assert p24_a_off is None and p24_a_on is None
    assert a4_a_off is None and a4_a_on is None
    np.testing.assert_array_equal(np.asarray(rk4_a_off), np.asarray(rk4_a_on))
    np.testing.assert_array_equal(np.asarray(hlg_a_off), np.asarray(hlg_a_on))


def main() -> None:
    test_a_doubly_stochastic_and_constant_sum()
    test_b_exact_parity_against_pl120_decomp()
    test_c_exact_9dof_gauge_invariance()
    test_d_gradient_fd_autodiff_soft_fallback_and_zero_rows()
    test_e_config_mutual_exclusion_and_safetensors_roundtrip()
    test_f_warmstart_065_rescale_helper()
    test_g_zero_delta_regression_when_disabled()
    print("ALL 7 test_critic_assign4x4 tests PASSED!")


if __name__ == "__main__":
    main()
