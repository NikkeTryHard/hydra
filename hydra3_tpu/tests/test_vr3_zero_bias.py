"""Exhaustive fast CPU zero-bias & P0-invariant tests for VR-3, ABC-1b/2, DrawCV-37, and h_BSPO_v2.

Verifies every Wave-3 hostile audit invariant:
1. DrawCV-37: exact 0.0 expectation over all 37 outcomes (< 1e-6), exact 0.0 policy-gradient
   bias under GAE lambda=0.98, exact centered-MSE gauge invariance (d_hat + c(b)), and exact
   zeroing on invalid/empty-wall ticks.
2. OTB + VR-3: split gamma_chance (omega) vs gamma_state (uncentered w_OTB) preventing
   gamma_chance collapse when phi_kuba is present, post-scan isolation of otb_phi_state_tb,
   exact 0.0 gradient bias at rho=1, [0.0, 1.0] clamp on opp_cv4_cat Ridge weights, dynamic
   aivat_cols (20/28), and 0-byte overhead when Vr3HostBuffers / AbcDistillBuffers are disabled.
3. ABC-1b & ABC-2: exact beh_p0 pi_old*min(1, pi_old/p0) and taken_only soft-CE weights,
   actor_qpub_active warmup gating, and Wave-3 BUG-ABC2-2 valid_rk4 / hlgauss_mask isolation
   so held-out 1/8 TV rows (qsum==0) stay exact 0.0 loss & grad even at beta=0.5..0.9.
4. h_BSPO_v2: exact <= 3|x| logit-gradient bound on BOTH x > 0 and x < 0 up to r = 50.0,
   C^1 continuity across r = r_max = 2.0 (zero cliff), non-zero restoring pullback at r = 50.0,
   and exact zero-bias DR cancellation E[grad h_BSPO(r(a), Q-V)] == sum_a p_old(a) grad h_BSPO.
5. bench_grad_snr_tpu.py: exact split-batch SNR recovery and paired zero-bias t-test sensitivity.
"""

from __future__ import annotations

# ruff: noqa: E402  # Pin CPU platform before importing JAX
import math
import os
import sys
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1.0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TPU_SCRIPTS_DIR = _TPU_PKG_ROOT / "scripts"
for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_grad_snr_tpu as snr_bench  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
import train_tpu_v72  # type: ignore[import-not-found]
from hydra3_tpu.config import (
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
)
from hydra3_tpu.model import (
    draw_cv37_forward,
    extract_chosen_sc_mid_act,
    forward_model,
)
from hydra3_tpu.optim import init_opt_state
from hydra3_tpu.rl_loss import (
    _eval_hbspo_surr,
    actor_minibatch_loss,
    actor_qpub_rank4_distill_loss,
    build_otb_phi_state_11,
    compute_draw_cv37_trace,
    compute_vr2_trace_and_gram,
    draw_cv37_centered_mse_loss,
    hlgauss_soft_blend_ce_loss,
    privq_minibatch_loss,
    rank4_soft_blend_ce_loss,
    split_draw_cv37_own_opp,
)
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import (
    AbcDistillBuffers,
    CriticReplayGroup,
    Vr2AivatEstimator,
    Vr3HostBuffers,
    solve_vr2_ridge_corr,
)
from hydra3_tpu.trainer import (
    BootRawPacket,
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    StepOutcome,
    make_initial_train_state,
)
from jax import lax


def _tiny_actor_cfg() -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_vr3",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
    )


def _make_dense_actor_batch(B: int = 8, seed: int = 42) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok = rng.normal(0.0, 0.2, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    lc = np.full((B,), 4, dtype=np.int32)
    for k in range(4):
        desc_bk[:, k, 0] = k
        desc_bk[:, k, 1] = 1
    raw_old = rng.normal(0.0, 0.8, size=(B, 4)).astype(np.float32)
    old_lp = np.full((B, 32), -1.0e30, dtype=np.float32)
    old_lp[:, :4] = raw_old - np.log(np.sum(np.exp(raw_old), axis=-1, keepdims=True))
    q_priv = np.zeros((B, 32), dtype=np.float32)
    q_priv[:, :4] = rng.normal(0.0, 0.6, size=(B, 4)).astype(np.float32)
    rk4_tgt = np.zeros((B, 4, 4), dtype=np.float32)
    rk4_tgt[:, :, 0] = 0.25
    rk4_tgt[:, :, 1] = 0.25
    rk4_tgt[:, :, 2] = 0.25
    rk4_tgt[:, :, 3] = 0.25
    b1_tgt = np.zeros((B, 4, 37), dtype=np.uint8)
    b1_tgt[:, :, 0] = 1
    return {
        "tokens_bf16": jnp.asarray(tok, dtype=jnp.bfloat16),
        "events_u32": jnp.zeros((B, 72), dtype=jnp.uint32),
        "event_lens": jnp.ones((B,), dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk),
        "legal_counts": jnp.asarray(lc),
        "chosen_local": jnp.asarray(rng.integers(0, 4, size=(B,)), dtype=jnp.int32),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(old_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(rng.normal(0.0, 0.7, size=(B,)).astype(np.float32)),
        "hero_mask": jnp.ones((B,), dtype=jnp.bool_),
        "rank4_soft_tgt": jnp.asarray(rk4_tgt),
        "hlgauss_tgt": jnp.asarray(rng.normal(0.0, 4000.0, size=(B,)).astype(np.float32)),
        "hlgauss_mask": jnp.ones((B,), dtype=jnp.float32),
        "b1_target_u8": jnp.asarray(b1_tgt),
        "b2_wait_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(0.5),
        "ent_scale": jnp.float32(0.0),
    }


def test_draw_cv37_exact_zero_expectation_all_37_outcomes() -> None:
    """DrawCV-37 has exact 0.0 expectation over all 37 tile outcomes and 0.0 on invalid rows."""
    rng = np.random.default_rng(101)
    B = 32
    d_hat = jnp.asarray(rng.normal(0.0, 1.5, size=(B, 37, 4)).astype(np.float32))
    u37 = rng.integers(0, 5, size=(B, 37)).astype(np.uint8)
    # Include red-5s absent (use_red_fives=False), sparse late-wall (|U|=3), and empty wall (|U|=0)
    u37[0:8, 34:37] = 0
    u37[8:12, :] = 0
    u37[8:12, [0, 13, 35]] = 1
    u37[30, :] = 0  # empty wall -> must emit exact 0.0
    draw_valid = np.ones((B,), dtype=np.uint8)
    draw_valid[31] = 0  # invalid draw (kyoku_done / claim window) -> must emit exact 0.0
    draw_seat = rng.integers(0, 4, size=(B,)).astype(np.uint8)
    actor_seat = rng.integers(0, 4, size=(B,)).astype(np.int32)

    u37_j = jnp.asarray(u37)
    u_sum = np.sum(u37.astype(np.float64), axis=-1)
    probs = np.where(
        u_sum[:, None] > 0.0, u37.astype(np.float64) / np.maximum(u_sum[:, None], 1.0), 0.0
    )

    exp_rel = np.zeros((B, 4), dtype=np.float64)
    exp_abs = np.zeros((B, 4), dtype=np.float64)
    all_tiles = jnp.arange(37, dtype=jnp.int8)
    draw_seat_j = jnp.asarray(draw_seat)
    draw_valid_j = jnp.asarray(draw_valid)
    actor_seat_j = jnp.asarray(actor_seat)

    @jax.jit
    def _eval_all_37() -> tuple[jax.Array, jax.Array]:
        def _one_tile(tile_i: jax.Array) -> tuple[jax.Array, jax.Array]:
            obs_t = jnp.full((B,), tile_i, dtype=jnp.int8)
            d_rel = compute_draw_cv37_trace(d_hat, obs_t, u37_j, draw_seat_j, draw_valid_j)
            d_abs = compute_draw_cv37_trace(
                d_hat, obs_t, u37_j, draw_seat_j, draw_valid_j, actor_seat_b=actor_seat_j
            )
            return d_rel, d_abs

        return jax.vmap(_one_tile)(all_tiles)

    all_rel_j, all_abs_j = _eval_all_37()
    all_rel = np.asarray(all_rel_j, dtype=np.float64)  # [37, B, 4]
    all_abs = np.asarray(all_abs_j, dtype=np.float64)
    # Empty-wall row 30 and draw_valid==0 row 31 MUST be identically 0.0 for all 37 tiles
    assert np.all(all_rel[:, 30] == 0.0) and np.all(all_rel[:, 31] == 0.0)
    assert np.all(all_abs[:, 30] == 0.0) and np.all(all_abs[:, 31] == 0.0)
    exp_rel = np.einsum("bt,tbc->bc", probs, all_rel)
    exp_abs = np.einsum("bt,tbc->bc", probs, all_abs)

    assert float(np.max(np.abs(exp_rel))) < 1.0e-6, (
        f"Non-zero DrawCV-37 rel E: {np.max(np.abs(exp_rel))}"
    )
    assert float(np.max(np.abs(exp_abs))) < 1.0e-6, (
        f"Non-zero DrawCV-37 abs E: {np.max(np.abs(exp_abs))}"
    )

    # Verify obs_tile37 == -1 also yields exact 0.0
    neg_obs = compute_draw_cv37_trace(
        d_hat,
        jnp.full((B,), -1, dtype=jnp.int8),
        u37_j,
        jnp.asarray(draw_seat),
        jnp.ones((B,), dtype=jnp.uint8),
    )
    assert float(jnp.max(jnp.abs(neg_obs))) == 0.0


def test_draw_cv37_zero_pg_bias_under_gae_lambda_098() -> None:
    """Exact 0.0 policy-gradient bias under GAE lambda=0.98 across all 37 realizations of X_k."""
    rng = np.random.default_rng(202)
    T, B = 12, 6
    k_draw = 7
    actor_seat = jnp.asarray(((np.arange(T)[:, None] + np.arange(B)[None, :]) & 3).astype(np.int32))
    term_done = jnp.zeros((T, B), dtype=jnp.bool_)
    kyoku_done = jnp.zeros((T, B), dtype=jnp.bool_)
    delta_base = jnp.zeros((T, B, 4, 21), dtype=jnp.float32)
    hero_tb = jnp.ones((T, B), dtype=jnp.bool_)
    lc_tb = jnp.full((T, B), 4, dtype=jnp.int32)
    desc_tb = jnp.zeros((T, B, 32, 16), dtype=jnp.int8)
    old_lp = jnp.full((T, B, 32), -1.0e30, dtype=jnp.float32).at[:, :, :4].set(math.log(0.25))
    q_priv = jnp.zeros((T, B, 32), dtype=jnp.float32)
    ch_local = jnp.asarray(rng.integers(0, 4, size=(T, B)), dtype=jnp.int32)

    # Arbitrary G^-_k-measurable score gradients for all decisions t <= k_draw
    score_grad = rng.normal(0.0, 1.0, size=(T, B, 8)).astype(np.float64)
    d_hat_k = jnp.asarray(rng.normal(0.0, 2.0, size=(B, 37, 4)).astype(np.float32))
    u37_k = rng.integers(1, 5, size=(B, 37)).astype(np.uint8)
    u37_k[:, 34:37] = rng.integers(0, 2, size=(B, 3)).astype(np.uint8)
    u_sum = np.sum(u37_k.astype(np.float64), axis=-1)
    p37 = u37_k.astype(np.float64) / u_sum[:, None]
    draw_seat_k = jnp.asarray(rng.integers(0, 4, size=(B,)), dtype=jnp.uint8)
    draw_valid_k = jnp.ones((B,), dtype=jnp.uint8)

    w_lag = jnp.zeros((23,), dtype=jnp.float32).at[21].set(0.85).at[22].set(-0.65)
    u37_k_j = jnp.asarray(u37_k)
    zero_adv = jnp.zeros((T, B), dtype=jnp.float32)
    zero_draw_tb = jnp.zeros((T, B, 4, 2), dtype=jnp.float32)

    @jax.jit
    def _eval_gae_all_37() -> jax.Array:
        def _one_x(tile_x: jax.Array) -> jax.Array:
            obs_k = jnp.full((B,), tile_x, dtype=jnp.int8)
            delta_abs_k = compute_draw_cv37_trace(
                d_hat_k, obs_k, u37_k_j, draw_seat_k, draw_valid_k, actor_seat_b=actor_seat[k_draw]
            )
            own_opp_k = split_draw_cv37_own_opp(delta_abs_k, draw_seat_k)  # [B, 4, 2]
            draw_tb = zero_draw_tb.at[k_draw].set(own_opp_k)
            adv_cv, *_ = compute_vr2_trace_and_gram(
                adv_raw_tb=zero_adv,
                actor_seat_tb=actor_seat,
                term_done_tb=term_done,
                kyoku_done_tb=kyoku_done,
                delta_ch_tb=delta_base,
                w_lag=w_lag,
                hero_tb=hero_tb,
                legal_counts_tb=lc_tb,
                desc_bk_tb=desc_tb,
                old_lp_tb=old_lp,
                q_priv_tb=q_priv,
                ch_local_tb=ch_local,
                gamma=1.0,
                gae_lambda=0.98,
                dr_control_variate=False,
                draw_cv37_tb=draw_tb,
            )
            return adv_cv

        return jax.vmap(_one_x)(jnp.arange(37, dtype=jnp.int8))

    adv_all_37 = np.asarray(_eval_gae_all_37(), dtype=np.float64)  # [37, T, B]
    nonzero_abs_sum = float(np.sum(np.abs(adv_all_37[:, : k_draw + 1, :])))
    expected_pg_bias = np.einsum("bx,xtb,tbd->tbd", p37, adv_all_37, score_grad)

    assert nonzero_abs_sum > 10.0, "DrawCV-37 trace must be non-trivial on ticks <= k_draw"
    assert float(np.max(np.abs(expected_pg_bias))) < 1.0e-6, (
        f"Expected exact 0.0 PG bias under GAE lam=0.98, got {np.max(np.abs(expected_pg_bias))}"
    )


def test_draw_cv37_centered_mse_gauge_invariance_and_masking() -> None:
    """Centered MSE loss, Delta_draw, and gradients are exact gauge-invariant under d_hat + c(b)."""
    rng = np.random.default_rng(303)
    B = 16
    d_hat = jnp.asarray(rng.normal(0.0, 1.0, size=(B, 37, 4)).astype(np.float32))
    shift = jnp.asarray(rng.normal(0.0, 5.0, size=(B, 1, 4)).astype(np.float32))
    d_hat_shifted = d_hat + shift
    u37 = jnp.asarray(rng.integers(1, 5, size=(B, 37)).astype(np.uint8))
    obs = jnp.asarray(rng.integers(0, 37, size=(B,)).astype(np.int8))
    draw_seat = jnp.asarray(rng.integers(0, 4, size=(B,)).astype(np.uint8))
    draw_valid = jnp.asarray(np.array([1] * 12 + [0] * 4, dtype=np.uint8))
    target_dv4 = jnp.asarray(rng.normal(0.0, 0.8, size=(B, 4)).astype(np.float32))

    delta_0 = compute_draw_cv37_trace(d_hat, obs, u37, draw_seat, draw_valid)
    delta_1 = compute_draw_cv37_trace(d_hat_shifted, obs, u37, draw_seat, draw_valid)
    np.testing.assert_allclose(np.asarray(delta_0), np.asarray(delta_1), atol=1.0e-5, rtol=1.0e-5)

    def _loss_fn(dh: jax.Array) -> jax.Array:
        return draw_cv37_centered_mse_loss(dh, obs, u37, draw_seat, draw_valid, target_dv4)

    l0, g0 = jax.value_and_grad(_loss_fn)(d_hat)
    l1, g1 = jax.value_and_grad(_loss_fn)(d_hat_shifted)
    assert abs(float(l0) - float(l1)) < 1.0e-5, (
        f"Gauge invariance violated: {float(l0)} vs {float(l1)}"
    )
    np.testing.assert_allclose(np.asarray(g0), np.asarray(g1), atol=1.0e-5, rtol=1.0e-5)
    # Invalid rows (12..15) MUST receive exact 0.0 gradient
    assert float(jnp.max(jnp.abs(g0[12:]))) == 0.0


def test_otb_split_gamma_no_collapse_post_scan_and_zero_bias() -> None:
    """OTB split gamma_chance vs gamma_state prevents phi_kuba collapse & guarantees 0 bias at rho=1."""
    rng = np.random.default_rng(404)
    T, B = 8, 512
    # Asymmetric binary meld regime: p_call=0.05, p_pass=0.95, Q_call=+1.0, Q_pass=0.0
    p_call = 0.05
    p_pass = 0.95
    old_lp = np.full((T, B, 32), -1.0e30, dtype=np.float32)
    old_lp[:, :, 0] = math.log(p_pass)
    old_lp[:, :, 1] = math.log(p_call)
    q_priv = np.zeros((T, B, 32), dtype=np.float32)
    q_priv[:, :, 1] = 1.0
    desc_bk = np.zeros((T, B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 0, 1] = 0
    desc_bk[:, :, 1, 1] = 5  # meld category
    lc = np.full((T, B), 2, dtype=np.int32)
    hero = np.ones((T, B), dtype=np.bool_)
    actor_seat = ((np.arange(T)[:, None] + np.arange(B)[None, :]) & 3).astype(np.int32)
    term_done = np.zeros((T, B), dtype=np.bool_)
    kyoku_done = np.zeros((T, B), dtype=np.bool_)

    # Sample actions A_t ~ p_old
    ch_local = (rng.random((T, B)) < p_call).astype(np.int32)
    v_exp = p_call * 1.0
    q_ch = ch_local.astype(np.float32)

    # Strong chance CV signal correlated with adv_raw
    delta_ch = np.zeros((T, B, 4, 21), dtype=np.float32)
    delta_ch[:, :, :, 0] = rng.normal(0.0, 0.25, size=(T, B, 4)).astype(np.float32)
    w_true_ch = np.zeros((21,), dtype=np.float32)
    w_true_ch[0] = 1.0
    # Compute exact chance trace x_0
    c_trace, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.zeros((T, B), dtype=jnp.float32),
        actor_seat_tb=jnp.asarray(actor_seat),
        term_done_tb=jnp.asarray(term_done),
        kyoku_done_tb=jnp.asarray(kyoku_done),
        delta_ch_tb=jnp.asarray(delta_ch),
        w_lag=jnp.asarray(w_true_ch),
        hero_tb=jnp.asarray(hero),
        legal_counts_tb=jnp.asarray(lc),
        desc_bk_tb=jnp.asarray(desc_bk),
        old_lp_tb=jnp.asarray(old_lp),
        q_priv_tb=jnp.asarray(q_priv),
        ch_local_tb=jnp.asarray(ch_local),
        gamma=1.0,
        gae_lambda=0.0,
        dr_control_variate=False,
    )
    adv_raw = (q_ch - v_exp) - np.asarray(c_trace, dtype=np.float32)

    phi_state = build_otb_phi_state_11(
        desc_bk_tb=jnp.asarray(desc_bk),
        legal_counts_tb=jnp.asarray(lc),
        old_lp_tb=jnp.asarray(old_lp),
        q_priv_tb=jnp.asarray(q_priv),
        alpha_q=0.0,
    )
    # Optimal Kuba state weight is -1.0 on col 10 (phi_kuba)
    w_state = jnp.zeros((11,), dtype=jnp.float32).at[10].set(-1.0)

    _adv_vr, _g_xtx, _g_xty, _g_cnt, _vr_f, vr3_aux = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(adv_raw),
        actor_seat_tb=jnp.asarray(actor_seat),
        term_done_tb=jnp.asarray(term_done),
        kyoku_done_tb=jnp.asarray(kyoku_done),
        delta_ch_tb=jnp.asarray(delta_ch),
        w_lag=jnp.asarray(w_true_ch),
        hero_tb=jnp.asarray(hero),
        legal_counts_tb=jnp.asarray(lc),
        desc_bk_tb=jnp.asarray(desc_bk),
        old_lp_tb=jnp.asarray(old_lp),
        q_priv_tb=jnp.asarray(q_priv),
        ch_local_tb=jnp.asarray(ch_local),
        gamma=1.0,
        gae_lambda=0.0,
        dr_control_variate=False,
        otb_phi_state_tb=phi_state,
        aivat_oos_shrink=True,
        lagged_w_state=w_state,
        return_vr3_aux=True,
    )

    # 1. Prove naive combined omega shrinkage collapses whereas split gamma_chance stays ~1.0!
    b_st_np = np.asarray(jnp.einsum("tbc,c->tb", phi_state, w_state), dtype=np.float64)
    c_ch_np = np.asarray(c_trace, dtype=np.float64)
    y_np = adv_raw.astype(np.float64)
    # Naive combined CV (chance + state) evaluated under omega (constant here across all entries):
    comb_cv = c_ch_np + b_st_np
    cov_naive = float(np.mean((y_np - np.mean(y_np)) * (comb_cv - np.mean(comb_cv))))
    var_naive = float(np.mean((comb_cv - np.mean(comb_cv)) ** 2))
    # Also uncentered naive (since b_st is constant across identical meld states)
    cov_naive_u = float(np.mean(y_np * comb_cv))
    var_naive_u = float(np.mean(comb_cv * comb_cv))
    gamma_naive_u = max(0.0, min(1.0, -cov_naive_u / (var_naive_u + 1.0e-8)))
    assert gamma_naive_u < 0.25, (
        f"Expected naive combined omega gamma to collapse, got {gamma_naive_u}"
    )
    assert float(vr3_aux["gamma_chance"]) > 0.85, (
        f"Split gamma_chance must NOT collapse when phi_kuba is present, got {float(vr3_aux['gamma_chance'])}"
    )
    assert float(vr3_aux["gamma_state"]) > 0.80, (
        f"Split gamma_state under uncentered w_OTB must be high, got {float(vr3_aux['gamma_state'])}"
    )
    assert float(vr3_aux["vr_factor_otb"]) > 5.0
    del cov_naive, var_naive

    # 2. Post-scan isolation proof (Wave-3 BUG-OTB-2): perturbing phi_state[t+1] NEVER affects adv_vr[t]!
    phi_pert = phi_state.at[1].add(100.0)
    adv_base_98, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(adv_raw),
        actor_seat_tb=jnp.asarray(actor_seat),
        term_done_tb=jnp.asarray(term_done),
        kyoku_done_tb=jnp.asarray(kyoku_done),
        delta_ch_tb=jnp.asarray(delta_ch),
        w_lag=jnp.asarray(w_true_ch),
        hero_tb=jnp.asarray(hero),
        legal_counts_tb=jnp.asarray(lc),
        desc_bk_tb=jnp.asarray(desc_bk),
        old_lp_tb=jnp.asarray(old_lp),
        q_priv_tb=jnp.asarray(q_priv),
        ch_local_tb=jnp.asarray(ch_local),
        gamma=1.0,
        gae_lambda=0.98,
        dr_control_variate=False,
        otb_phi_state_tb=phi_state,
        lagged_w_state=w_state,
    )
    adv_pert_98, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(adv_raw),
        actor_seat_tb=jnp.asarray(actor_seat),
        term_done_tb=jnp.asarray(term_done),
        kyoku_done_tb=jnp.asarray(kyoku_done),
        delta_ch_tb=jnp.asarray(delta_ch),
        w_lag=jnp.asarray(w_true_ch),
        hero_tb=jnp.asarray(hero),
        legal_counts_tb=jnp.asarray(lc),
        desc_bk_tb=jnp.asarray(desc_bk),
        old_lp_tb=jnp.asarray(old_lp),
        q_priv_tb=jnp.asarray(q_priv),
        ch_local_tb=jnp.asarray(ch_local),
        gamma=1.0,
        gae_lambda=0.98,
        dr_control_variate=False,
        otb_phi_state_tb=phi_pert,
        lagged_w_state=w_state,
    )
    np.testing.assert_allclose(
        np.asarray(adv_base_98[0]), np.asarray(adv_pert_98[0]), atol=0.0, rtol=0.0
    )
    assert float(jnp.max(jnp.abs(adv_pert_98[1] - adv_base_98[1]))) > 50.0

    # 3. Exact 0.0 policy-gradient bias at rho=1 over exact action enumeration
    logits_z = jnp.array([1.2, -0.4, 0.3, -1.1], dtype=jnp.float32)
    probs_z = jax.nn.softmax(logits_z)
    b_state_val = jnp.float32(-2.345)  # arbitrary A_t-independent lagged w_state^T phi_state(w_t)

    def _pg_for_a(z: jax.Array, a_idx: int) -> jax.Array:
        return jax.nn.log_softmax(z)[a_idx] * b_state_val

    exp_grad = jnp.zeros_like(logits_z)
    for a_i in range(4):
        exp_grad = exp_grad + probs_z[a_i] * jax.grad(_pg_for_a)(logits_z, a_i)
    assert float(jnp.max(jnp.abs(exp_grad))) < 1.0e-6


def test_vr3_opp_cv_clamp_dynamic_aivat28_and_zero_overhead_buffers() -> None:
    """Verify [0, 1] clamp on opp_cv4_cat Ridge weights, AIVAT-28 dim, and 0-byte off-mode buffers."""
    rng = np.random.default_rng(505)
    n_samples = 2048
    # 28 AIVAT + 1 ImagDeal + 4 opp_cv4_cat + 2 draw_cv37 = 35 cols
    est = Vr2AivatEstimator(
        imag_deal_m=8,
        aivat_cols=28,
        opp_cv4_cat=True,
        draw_cv37_cols=2,
        otb_state_dim=11,
        aivat_oos_shrink=True,
    )
    assert est.dim == 35
    assert est.imag_deal_col == 28
    assert est.opp_col_slice == (29, 33)
    assert abs(float(est.w_lag[28]) - (8.0 / 9.0)) < 1.0e-6

    x = rng.normal(0.0, 1.0, size=(n_samples, est.dim))
    w_true = np.zeros((est.dim,), dtype=np.float64)
    w_true[0] = 2.5
    w_true[28] = 0.88
    w_true[29] = -1.8  # negative opp weight -> MUST clamp to 0.0
    w_true[30] = 2.7  # >1.0 opp weight -> MUST clamp to 1.0
    w_true[31] = 0.45  # in-range opp weight -> stays ~0.45
    w_true[32] = 0.0
    w_true[33] = -1.2  # DrawCV-37 allowed in [-4, 4]
    adv = -(x @ w_true) + rng.normal(0.0, 1.0e-3, size=(n_samples,))
    xtx = x.T @ x
    xty = x.T @ (-adv)

    w_solved, _, active_ch = solve_vr2_ridge_corr(
        xtx, xty, float(n_samples), max_abs_w=4.0, corr_ridge=0.002, opp_col_slice=(29, 33)
    )
    assert active_ch == est.dim
    assert float(w_solved[29]) == 0.0, f"Opp col 29 must clamp to 0.0, got {w_solved[29]}"
    assert float(w_solved[30]) == 1.0, f"Opp col 30 must clamp to 1.0, got {w_solved[30]}"
    assert 0.40 <= float(w_solved[31]) <= 0.50
    assert abs(float(w_solved[0]) - 2.5) < 0.05
    assert abs(float(w_solved[33]) - (-1.2)) < 0.05

    est.update_from_gram(xtx, xty, float(n_samples))
    assert float(est.w_lag[29]) == 0.0 and float(est.w_lag[30]) == 1.0
    est.update_oos_shrinkage(-10.0, 12.0, -5.0, 6.0)
    assert abs(est.gamma_chance_lag - (10.0 / 12.0)) < 1.0e-5
    assert abs(est.gamma_state_lag - (5.0 / 6.0)) < 1.0e-5

    # Export / restore round-trip
    blob = est.export_state()
    est2 = Vr2AivatEstimator(
        imag_deal_m=8,
        aivat_cols=28,
        opp_cv4_cat=True,
        draw_cv37_cols=2,
        otb_state_dim=11,
        aivat_oos_shrink=True,
    )
    est2.restore_state(blob)
    np.testing.assert_allclose(est2.w_lag, est.w_lag, atol=0.0, rtol=0.0)
    assert est2.gamma_chance_lag == est.gamma_chance_lag
    assert est2.gamma_state_lag == est.gamma_state_lag

    # Zero-overhead disabled buffers check (0 bytes allocated when disabled!)
    vr3_off = Vr3HostBuffers(2, 16, 8)
    abc_off = AbcDistillBuffers(4, 16)
    assert vr3_off.allocated_bytes == 0
    assert abc_off.allocated_bytes == 0

    vr3_on = Vr3HostBuffers(
        2, 16, 8, enable_aivat=True, aivat_cols=28, enable_draw_cv37=True, enable_opp_cv4_cat=True
    )
    assert vr3_on.aivat_delta is not None and vr3_on.aivat_delta.shape == (2, 16, 8, 4, 28)
    assert vr3_on.draw_u37_u8 is not None and vr3_on.draw_u37_u8.shape == (2, 16, 8, 37)
    assert vr3_on.opp_cv4_cat_tb is not None and vr3_on.opp_cv4_cat_tb.shape == (16, 16, 4)

    abc_on = AbcDistillBuffers(4, 16, enable_qpub=True, qpub_mode="beh_p0", enable_vh_blend=True)
    assert abc_on.priv_q_rank4_probs is not None and abc_on.priv_q_rank4_probs.shape == (
        4,
        16,
        32,
        4,
    )
    assert abc_on.priv_v_rank4_probs is not None and abc_on.priv_v_rank4_probs.shape == (
        4,
        16,
        4,
        4,
    )
    assert abc_on.priv_v_hlg_probs is not None and abc_on.priv_v_hlg_probs.shape == (4, 16, 21)


def test_abc1b_beh_p0_and_abc2_heldout_tv_masking() -> None:
    """ABC-1b exact beh_p0/taken_only weights + ABC-2 valid_rk4 held-out TV masking at beta=0.5."""
    rng = np.random.default_rng(606)
    B, K = 6, 32
    lc = np.array([4, 3, 1, 4, 4, 2], dtype=np.int32)
    hero = np.array([True, True, True, False, True, True], dtype=np.bool_)
    active_b = hero & (lc >= 2)
    valid_bk = np.arange(K)[None, :] < lc[:, None]

    # Build peaked p_old with rare actions < p0=0.05 to verify min(1, pi_old/p0) attenuation
    p_old = np.zeros((B, K), dtype=np.float32)
    p_old[0, :4] = [0.80, 0.17, 0.02, 0.01]
    p_old[1, :3] = [0.60, 0.38, 0.02]
    p_old[2, :1] = [1.0]
    p_old[3, :4] = [0.25, 0.25, 0.25, 0.25]
    p_old[4, :4] = [0.50, 0.40, 0.08, 0.02]
    p_old[5, :2] = [0.97, 0.03]

    qpub_logits = jnp.asarray(rng.normal(0.0, 0.7, size=(B, K, 4)).astype(np.float32))
    priv_logits = rng.normal(0.0, 0.9, size=(B, K, 4)).astype(np.float32)
    priv_probs = np.exp(priv_logits - np.max(priv_logits, axis=-1, keepdims=True))
    priv_probs = (priv_probs / np.sum(priv_probs, axis=-1, keepdims=True)).astype(np.float32)
    ch_local = np.array([1, 0, 0, 2, 3, 0], dtype=np.int32)
    ch_mask = np.arange(K)[None, :] == ch_local[:, None]

    # Hand-computed exact beh_p0 reference
    p0 = 0.05
    w_raw = np.where(valid_bk, p_old * np.minimum(1.0, p_old / p0), 0.0)
    w_ref = w_raw / np.maximum(np.sum(w_raw, axis=-1, keepdims=True), 1.0e-30)
    log_q_np = np.asarray(jax.nn.log_softmax(qpub_logits, axis=-1), dtype=np.float64)
    ce_np = -np.sum(priv_probs.astype(np.float64) * log_q_np, axis=-1)
    ref_beh = float(
        np.sum(np.where(active_b, np.sum(w_ref * ce_np, axis=-1), 0.0)) / np.sum(active_b)
    )
    ref_taken = float(
        np.sum(np.where(active_b, np.sum(ch_mask * ce_np, axis=-1), 0.0)) / np.sum(active_b)
    )

    got_beh = actor_qpub_rank4_distill_loss(
        qpub_logits,
        jnp.asarray(priv_probs),
        jnp.asarray(p_old),
        jnp.asarray(valid_bk),
        jnp.asarray(active_b),
        mode="beh_p0",
        p0=p0,
        ch_mask=jnp.asarray(ch_mask),
        qpub_active=True,
    )
    got_taken = actor_qpub_rank4_distill_loss(
        qpub_logits,
        jnp.asarray(priv_probs),
        jnp.asarray(p_old),
        jnp.asarray(valid_bk),
        jnp.asarray(active_b),
        mode="taken_only",
        p0=p0,
        ch_mask=jnp.asarray(ch_mask),
        qpub_active=True,
    )
    got_off, g_off = jax.value_and_grad(
        lambda lg: actor_qpub_rank4_distill_loss(
            lg,
            jnp.asarray(priv_probs),
            jnp.asarray(p_old),
            jnp.asarray(valid_bk),
            jnp.asarray(active_b),
            mode="beh_p0",
            p0=p0,
            ch_mask=jnp.asarray(ch_mask),
            qpub_active=False,
        )
    )(qpub_logits)
    assert abs(float(got_beh) - ref_beh) < 1.0e-5
    assert abs(float(got_taken) - ref_taken) < 1.0e-5
    assert float(got_off) == 0.0 and float(jnp.max(jnp.abs(g_off))) == 0.0

    # Non-hero (row 3) and lc < 2 (row 2) MUST get exact 0.0 gradient
    g_beh = jax.grad(
        lambda lg: actor_qpub_rank4_distill_loss(
            lg,
            jnp.asarray(priv_probs),
            jnp.asarray(p_old),
            jnp.asarray(valid_bk),
            jnp.asarray(active_b),
            mode="beh_p0",
            p0=p0,
            ch_mask=jnp.asarray(ch_mask),
            qpub_active=True,
        )
    )(qpub_logits)
    assert float(jnp.max(jnp.abs(g_beh[2]))) == 0.0
    assert float(jnp.max(jnp.abs(g_beh[3]))) == 0.0

    # ABC-2 Wave-3 BUG-ABC2-2 Proof: held-out 1/8 TV rows (qsum == 0) & non-hero rows MUST stay
    # strictly masked (exact 0.0 loss & gradient) even at beta=0.5 and beta=0.9!
    rk4_logits = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 4, 4)).astype(np.float32))
    rk4_tgt = np.zeros((B, 4, 4), dtype=np.float32)
    rk4_tgt[0, :, 0] = 1.0  # valid hero row
    rk4_tgt[1, :, 1] = 1.0  # valid hero row
    # row 2: held-out 1/8 TV lane (rank4_soft_tgt == 0.0 everywhere!)
    # row 3: non-hero row with non-zero tgt (hero_mask == False!)
    rk4_tgt[3, :, 2] = 1.0
    # row 4 & 5: held-out 1/8 TV lanes (qsum == 0.0)
    # Deliberately give BF16-like slight oversum (1.004) in priv_v_rank4_probs!
    priv_v_rk4 = jnp.full((B, 4, 4), 0.251, dtype=jnp.float32)
    for beta_test in (0.5, 0.9):
        g_rk4 = jax.grad(
            lambda lg, b_t=beta_test: rank4_soft_blend_ce_loss(
                lg, jnp.asarray(rk4_tgt), priv_v_rk4, jnp.asarray(hero), b_t
            )
        )(rk4_logits)
        assert float(jnp.max(jnp.abs(g_rk4[0]))) > 1.0e-3
        assert float(jnp.max(jnp.abs(g_rk4[1]))) > 1.0e-3
        # Held-out TV rows (2, 4, 5) and non-hero row (3) MUST have exact 0.0 gradient!
        for masked_r in (2, 3, 4, 5):
            assert float(jnp.max(jnp.abs(g_rk4[masked_r]))) == 0.0, (
                f"ABC-2 BUG-ABC2-2 mask leak on row {masked_r} at beta={beta_test}!"
            )

    # HL-Gauss soft blend masking proof (hlgauss_mask == 0 or hero == False -> exact 0.0 grad)
    hlg_logits = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 21)).astype(np.float32))
    hlg_tgt = jnp.asarray(rng.normal(0.0, 4000.0, size=(B,)).astype(np.float32))
    priv_v_hlg = jnp.full((B, 21), 1.0 / 21.0, dtype=jnp.float32)
    hlg_mask = jnp.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=jnp.float32) * jnp.asarray(
        hero, dtype=jnp.float32
    )
    g_hlg = jax.grad(lambda lg: hlgauss_soft_blend_ce_loss(lg, hlg_tgt, priv_v_hlg, hlg_mask, 0.5))(
        hlg_logits
    )
    assert float(jnp.max(jnp.abs(g_hlg[0]))) > 1.0e-4
    for masked_r in (2, 3, 4, 5):
        assert float(jnp.max(jnp.abs(g_hlg[masked_r]))) == 0.0

    # End-to-end actor_minibatch_loss integration for ABC-1b + ABC-2 (with actor_qpub_active gate)
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=77)
    batch = _make_dense_actor_batch(B=6, seed=88)
    rl_abc = V72RlConfig(
        gens=1,
        batch_per_cohort=6,
        num_cohorts=1,
        horizon=4,
        actor_rank4_weight=0.05,
        actor_hlgauss_weight=0.03,
        actor_qpub_rank4_weight=0.05,
        actor_qpub_p0=0.05,
        actor_qpub_mode="beh_p0",
        actor_vh_priv_blend=0.5,
    )
    # Attach actor_q_pub_rank4_logits on ModelOutputs cleanly via wrapper so test works both
    # before and after W4-2 lands model.py!
    from hydra3_tpu import rl_loss as rl_mod

    orig_fwd = rl_mod.forward_model

    def _wrapped_fwd(*f_args, **f_kwargs):
        out = orig_fwd(*f_args, **f_kwargs)
        if getattr(out, "actor_q_pub_rank4_logits", None) is not None:
            return out
        # Lightweight differentiable projection off encoded to emulate w_q_pub_rank4 [4, W]
        qpub_sim = jnp.broadcast_to(out.encoded[:, :1, :4].astype(jnp.float32), (6, 32, 4))

        class _OutWithQPub:
            def __getattr__(self, name: str):
                if name == "actor_q_pub_rank4_logits":
                    return qpub_sim
                return getattr(out, name)

        return _OutWithQPub()

    with mock.patch.object(rl_mod, "forward_model", side_effect=_wrapped_fwd):
        l_off, aux_off = actor_minibatch_loss(
            params,
            cfg,
            rl_abc,
            **batch,
            skip_actor_value_head=False,
            priv_q_rank4_probs=jnp.asarray(priv_probs),
            priv_v_rank4_probs=priv_v_rk4,
            priv_v_hlg_probs=priv_v_hlg,
            actor_qpub_active=False,
        )
        l_on, aux_on = actor_minibatch_loss(
            params,
            cfg,
            rl_abc,
            **batch,
            skip_actor_value_head=False,
            priv_q_rank4_probs=jnp.asarray(priv_probs),
            priv_v_rank4_probs=priv_v_rk4,
            priv_v_hlg_probs=priv_v_hlg,
            actor_qpub_active=True,
        )
    assert "actor/loss_qpub_rk4" in aux_on and "loss_qpub_rk4" in aux_on
    assert float(aux_off["actor/loss_qpub_rk4"]) == 0.0
    assert float(aux_on["actor/loss_qpub_rk4"]) > 0.1
    assert np.isfinite(float(l_off)) and np.isfinite(float(l_on))


def test_hbspo_v2_logit_gradient_bound_and_zero_bias_dr_cancellation() -> None:
    """h_BSPO_v2 obeys |d_surr/d_z| <= 3|x| on x>0 & x<0 up to r=50, no cliff, exact 0-bias DR."""
    eps_lo = 0.05 * 1.4
    eps_hi = 0.08 * 1.4
    r_max = 2.0

    # 1. Exhaustive ratio sweep from r=0.01 to r=50.0 (including knots & r=2.0 boundary!)
    ratios = np.concatenate(
        [
            np.linspace(0.01, 2.5, 400),
            np.array([1.0, 1.9999, 2.0, 2.0001, 3.0, 5.0, 10.0, 25.0, 50.0]),
        ]
    ).astype(np.float32)
    log_r = jnp.log(jnp.asarray(ratios))

    for x_val in (1.7, -1.7, 0.35, -0.35):
        x_arr = jnp.float32(x_val)

        def _hbspo_of_log_r(z: jax.Array, xv: jax.Array = x_arr) -> jax.Array:
            return _eval_hbspo_surr(jnp.exp(z), xv, eps_lo, eps_hi, r_max)

        grad_logp = jax.vmap(jax.grad(_hbspo_of_log_r))(log_r)
        g_np = np.asarray(grad_logp, dtype=np.float64)
        assert np.all(np.isfinite(g_np)), "Non-finite gradient in h_BSPO_v2!"
        max_abs = float(np.max(np.abs(g_np)))
        bound = 3.0 * abs(x_val) + 1.0e-4
        assert max_abs <= bound, f"h_BSPO_v2 exceeded 3|x| ({bound}) for x={x_val}: got {max_abs}"

        # Exact identity at r = 1.0: d_surr / d_logp == x
        g_at_1 = float(jax.grad(_hbspo_of_log_r)(jnp.float32(0.0)))
        assert abs(g_at_1 - x_val) < 1.0e-5, f"At r=1 expected {x_val}, got {g_at_1}"

        # Zero cliff across r = r_max = 2.0 (C^1 continuity!)
        g_below = float(jax.grad(_hbspo_of_log_r)(jnp.log(jnp.float32(1.9999))))
        g_above = float(jax.grad(_hbspo_of_log_r)(jnp.log(jnp.float32(2.0001))))
        assert abs(g_below - g_above) < 1.0e-3 * abs(x_val), (
            f"Cliff detected at r=2.0 for x={x_val}: {g_below} vs {g_above}"
        )

        # Non-vanishing restoring pullback at r = 50.0
        g_50 = float(jax.grad(_hbspo_of_log_r)(jnp.log(jnp.float32(50.0))))
        if x_val > 0.0:
            assert abs(g_50 - (-1.0 * abs(x_val))) < 1.0e-4, (
                f"Expected -|x| pullback at r=50, got {g_50}"
            )
        else:
            assert abs(g_50 - (-3.0 * abs(x_val))) < 1.0e-4, (
                f"Expected -3|x| bound at r=50, got {g_50}"
            )

    # 2. Softmax logit gradient |d_surr / d_z_j| <= 3|x| even when r_k reaches 50.0
    old_lp_sm = jnp.log(jnp.array([0.005, 0.495, 0.25, 0.25], dtype=jnp.float32))
    z_sm = jnp.array([2.0, -0.5, -0.2, -0.3], dtype=jnp.float32)  # makes r_0 > 50!
    for x_val in (2.0, -2.0):
        x_sm = jnp.float32(x_val)
        g_z = jax.grad(
            lambda z, xv=x_sm: _eval_hbspo_surr(
                jnp.exp(jax.nn.log_softmax(z)[0] - old_lp_sm[0]),
                xv,
                eps_lo,
                eps_hi,
                r_max,
            )
        )(z_sm)
        assert float(jnp.max(jnp.abs(g_z))) <= 3.0 * abs(x_val) + 1.0e-4

    # 3. Exact zero-bias DR cancellation: E_{a ~ p_old}[grad_z h_BSPO(r_a, Q_a-V)] == sum_a p_old(a) grad_z h_BSPO
    p_old_dr = jnp.array([0.08, 0.52, 0.25, 0.15], dtype=jnp.float32)
    old_lp_dr = jnp.log(p_old_dr)
    z_dr = jnp.array(
        [1.9, -0.6, 0.4, -1.2], dtype=jnp.float32
    )  # strongly off-policy (r != 1, r_0 > 2!)
    q_dr = jnp.array([1.2, -0.4, 0.7, -0.9], dtype=jnp.float32)
    v_exp_dr = jnp.sum(p_old_dr * q_dr)
    a_q_dr = q_dr - v_exp_dr
    w_q_dr = jnp.array([0.6, 1.0, 1.0, 0.8], dtype=jnp.float32)

    def _dr_cv_for_action(z: jax.Array, a_idx: int) -> jax.Array:
        r_all = jnp.exp(jax.nn.log_softmax(z) - old_lp_dr)
        h_all = _eval_hbspo_surr(r_all, a_q_dr, eps_lo, eps_hi, r_max)
        return w_q_dr[a_idx] * h_all[a_idx] - jnp.sum(p_old_dr * w_q_dr * h_all)

    exp_dr_grad = jnp.zeros_like(z_dr)
    for a_i in range(4):
        exp_dr_grad = exp_dr_grad + p_old_dr[a_i] * jax.grad(_dr_cv_for_action)(z_dr, a_i)
    assert float(jnp.max(jnp.abs(exp_dr_grad))) < 1.0e-6, (
        f"h_BSPO_v2 DR cancellation bias non-zero: {exp_dr_grad}"
    )

    # 4. End-to-end actor_minibatch_loss DR exact zero-bias check with use_hbspo=True
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=91)
    rl_hb = V72RlConfig(
        gens=1,
        batch_per_cohort=1,
        num_cohorts=1,
        horizon=4,
        clip_lo=0.05,
        clip_hi=0.08,
        use_hbspo=True,
        hbspo_eps_mult=1.4,
        hbspo_r_max=2.0,
        dr_control_variate=True,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.0,
    )
    base_b = _make_dense_actor_batch(B=1, seed=92)
    desc_hb = np.array(base_b["desc_bk"])
    for k_i in range(4):
        desc_hb[0, k_i, 3] = k_i * 3  # distinct primary tiles so logits differ across actions
    base_b["desc_bk"] = jnp.asarray(desc_hb)
    base_b["adv_td"] = jnp.zeros((1,), dtype=jnp.float32)  # isolate pure DR control variate term!
    p_old_b0 = np.exp(np.asarray(base_b["old_logp"][0, :4], dtype=np.float64))
    p_old_b0 /= np.sum(p_old_b0)

    @jax.jit
    def _hbspo_actor_val_and_grad(
        p: dict[str, jax.Array], ch_loc: jax.Array
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        def _loss_p(pp: dict[str, jax.Array]) -> jax.Array:
            b_call = dict(base_b)
            b_call["chosen_local"] = ch_loc
            return actor_minibatch_loss(pp, cfg, rl_hb, **b_call)[0]

        return jax.value_and_grad(_loss_p)(p)

    exp_param_grad = jax.tree.map(jnp.zeros_like, params)
    exp_loss = 0.0
    max_single_grad = 0.0
    for a_i in range(4):
        w_ai = jnp.float32(p_old_b0[a_i])
        l_i, g_i = _hbspo_actor_val_and_grad(params, jnp.array([a_i], dtype=jnp.int32))
        exp_loss += float(p_old_b0[a_i]) * float(l_i)
        max_single_grad = max(
            max_single_grad, max(float(jnp.max(jnp.abs(v))) for v in jax.tree.leaves(g_i))
        )
        exp_param_grad = jax.tree.map(lambda acc, gi, w=w_ai: acc + w * gi, exp_param_grad, g_i)
    max_dr_param_bias = max(float(jnp.max(jnp.abs(v))) for v in jax.tree.leaves(exp_param_grad))
    # Exact FP32 expected DR loss cancels to ~1e-8; BF16 parameter gradients cancel to BF16 half-ULP (~2e-3 rel)
    assert abs(exp_loss) < 1.0e-6, f"End-to-end h_BSPO E[loss] non-zero: {exp_loss}"
    assert max_single_grad > 0.05
    assert max_dr_param_bias < 5.0e-4 and max_dr_param_bias < 5.0e-3 * max_single_grad, (
        f"End-to-end h_BSPO DR param bias: {max_dr_param_bias} (single={max_single_grad})"
    )


def test_bench_grad_snr_tpu_statistics_and_smoke() -> None:
    """Verify split-batch eSNR/s estimator accuracy, paired zero-bias t-test power, and CLI smoke."""
    rng = np.random.default_rng(707)
    K, D = 24, 256
    signal = rng.normal(0.0, 1.0, size=(D,))
    signal /= np.linalg.norm(signal)
    # Construct waves with known rho = ||s||^2 / (||s||^2 + sigma^2 * D)
    sigma = 0.08
    ga_list = [signal + rng.normal(0.0, sigma, size=(D,)) for _ in range(K)]
    gb_list = [signal + rng.normal(0.0, sigma, size=(D,)) for _ in range(K)]
    snr = snr_bench.compute_split_batch_snr(ga_list, gb_list, [0.5] * K)
    rho_expected = 1.0 / (1.0 + (sigma**2) * D)
    assert abs(snr["rho"] - rho_expected) < 0.08
    assert snr["esnr_per_s"] > 0.0

    # Zero-bias noise passes; constant injected bias fails cleanly
    dg_unbiased = [rng.normal(0.0, 0.1, size=(D,)) for _ in range(K)]
    zb_ok = snr_bench.compute_paired_zero_bias_test(dg_unbiased, signal, slice(0, 16), seed=11)
    assert zb_ok["passed"] is True
    dg_biased = [v + 0.25 * signal for v in dg_unbiased]
    zb_bad = snr_bench.compute_paired_zero_bias_test(dg_biased, signal, slice(0, 16), seed=11)
    assert zb_bad["passed"] is False and zb_bad["max_abs_z"] > 5.0

    # Fast synthetic-smoke run of bench_grad_snr_tpu.py (2 waves, 1 warmup, 2 arms)
    rc = snr_bench.main(
        [
            "--synthetic-smoke",
            "--arms",
            "vr2_base,a6a,hbspo",
            "--waves",
            "3",
            "--warmup-waves",
            "1",
            "--batch-half",
            "4",
            "--horizon",
            "4",
        ]
    )
    assert rc == 0


def _tiny_privq_cfg(*, enable_draw_cv37_head: bool = True) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_vr3_q",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
        enable_draw_cv37_head=enable_draw_cv37_head,
    )


def test_draw_cv37_single_pass_privq_loss_parity_and_zero_leak() -> None:
    """Single-pass privq_minibatch_loss matches two-pass <1e-6, leaks 0.0 grad, calls forward_model 1x."""
    from hydra3_tpu import rl_loss as rl_mod

    q_cfg = _tiny_privq_cfg(enable_draw_cv37_head=True)
    rng = np.random.default_rng(808)
    q_params = init_model_params(q_cfg, seed=809)
    q_params["draw_cv37.w_out"] = jnp.asarray(
        rng.normal(0.0, 0.25, size=q_params["draw_cv37.w_out"].shape).astype(np.float32)
    )
    q_params["draw_cv37.b_out"] = jnp.asarray(
        rng.normal(0.0, 0.1, size=q_params["draw_cv37.b_out"].shape).astype(np.float32)
    )
    q_params["draw_cv37.w_red5"] = jnp.asarray(
        rng.normal(0.0, 0.2, size=q_params["draw_cv37.w_red5"].shape).astype(np.float32)
    )

    B = 4
    tok_pub = jnp.asarray(
        rng.normal(0.0, 0.25, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    tok_priv_ex = jnp.asarray(
        rng.normal(0.0, 0.25, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    ch_desc = np.zeros((B, 16), dtype=np.int8)
    ch_desc[:, 0] = np.arange(B, dtype=np.int8)
    ch_desc[:, 1] = 1
    ch_desc[:, 3] = np.array([0, 4, 13, 22], dtype=np.int8)
    ch_desc_j = jnp.asarray(ch_desc)
    returns = jnp.asarray(rng.normal(0.0, 0.5, size=(B,)).astype(np.float32))
    rk4_tgt = np.zeros((B, 4, 4), dtype=np.float32)
    for b_i in range(B):
        rk4_tgt[b_i, :, b_i % 4] = 1.0
    rk4_tgt_j = jnp.asarray(rk4_tgt)
    hlg_tgt = jnp.asarray(rng.normal(0.0, 3500.0, size=(B,)).astype(np.float32))
    hlg_mask = jnp.ones((B,), dtype=jnp.float32)
    u4 = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)

    obs_d = jnp.array([2, 13, 35, -1], dtype=jnp.int8)
    u37_d = jnp.asarray(rng.integers(1, 5, size=(B, 37)).astype(np.uint8))
    seat_d = jnp.array([0, 1, 2, 3], dtype=jnp.uint8)
    val_d = jnp.array([True, True, True, False], dtype=jnp.bool_)
    tgt_dv4_d = jnp.asarray(rng.normal(0.0, 0.6, size=(B, 4)).astype(np.float32))
    dcv_batch = (obs_d, u37_d, seat_d, val_d, tgt_dv4_d)

    rl_dcv = V72RlConfig(
        gens=1,
        batch_per_cohort=B,
        num_cohorts=1,
        horizon=4,
        draw_cv37_weight=0.25,
        privq_factorization_a=True,
    )

    fwd_calls = 0
    orig_fwd = rl_mod.forward_model

    def _counting_fwd(*f_args: Any, **f_kwargs: Any) -> Any:
        nonlocal fwd_calls
        fwd_calls += 1
        return orig_fwd(*f_args, **f_kwargs)

    with mock.patch.object(rl_mod, "forward_model", side_effect=_counting_fwd):
        (loss_1p, aux_1p), g_1p = jax.value_and_grad(
            lambda p: privq_minibatch_loss(
                p,
                q_cfg,
                rl_dcv,
                tokens_priv_bf16=tok_pub,
                tokens_priv_extra_bf16=tok_priv_ex,
                events_u32=ev,
                event_lens=el,
                chosen_desc_i8=ch_desc_j,
                returns=returns,
                rank4_soft_tgt=rk4_tgt_j,
                hlgauss_tgt=hlg_tgt,
                hlgauss_mask=hlg_mask,
                u4=u4,
                draw_cv37_batch=dcv_batch,
            ),
            has_aux=True,
        )(q_params)
    assert fwd_calls == 1, f"Single-pass DrawCV-37 must call forward_model 1x, got {fwd_calls}"

    def _two_pass_loss(p: dict[str, jax.Array]) -> tuple[jax.Array, dict[str, jax.Array]]:
        l_base, aux_base = privq_minibatch_loss(
            p,
            q_cfg,
            rl_dcv,
            tokens_priv_bf16=tok_pub,
            tokens_priv_extra_bf16=tok_priv_ex,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc_j,
            returns=returns,
            rank4_soft_tgt=rk4_tgt_j,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            draw_cv37_batch=None,
        )
        enc_out = forward_model(
            p,
            q_cfg,
            tok_pub,
            tokens_priv_extra_bf16=tok_priv_ex,
            events_u32=ev,
            event_lens=el,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        sc_mid = extract_chosen_sc_mid_act(
            p, q_cfg, lax.stop_gradient(enc_out.encoded), ch_desc_j, None
        )
        d_hat = draw_cv37_forward(p, enc_out.encoded, sc_mid)
        l_dcv = draw_cv37_centered_mse_loss(d_hat, obs_d, u37_d, seat_d, val_d, tgt_dv4_d)
        l_tot = l_base + jnp.float32(rl_dcv.draw_cv37_weight) * l_dcv
        return l_tot, {**aux_base, "loss_draw_cv37": l_dcv, "loss_critic": l_tot}

    (loss_2p, aux_2p), g_2p = jax.value_and_grad(_two_pass_loss, has_aux=True)(q_params)
    assert abs(float(loss_1p) - float(loss_2p)) < 1.0e-6
    assert abs(float(aux_1p["loss_draw_cv37"]) - float(aux_2p["loss_draw_cv37"])) < 1.0e-6
    assert float(aux_1p["loss_draw_cv37"]) > 1.0e-4
    for k in q_params:
        diff_k = float(jnp.max(jnp.abs(g_1p[k] - g_2p[k])))
        assert diff_k < 1.0e-6, f"Single-pass vs two-pass grad mismatch on {k}: {diff_k}"

    # Verify exact 0.0 gradient leak into backbone/scorer and non-zero grad on draw_cv37.*
    g_base = jax.grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_dcv,
            tokens_priv_bf16=tok_pub,
            tokens_priv_extra_bf16=tok_priv_ex,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc_j,
            returns=returns,
            rank4_soft_tgt=rk4_tgt_j,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            draw_cv37_batch=None,
        )[0]
    )(q_params)
    for k in q_params:
        if k.startswith("draw_cv37."):
            assert float(jnp.max(jnp.abs(g_base[k]))) == 0.0
        else:
            leak_k = float(jnp.max(jnp.abs(g_1p[k] - g_base[k])))
            assert leak_k == 0.0, f"DrawCV-37 leaked gradient {leak_k} into {k}!"
    assert float(jnp.max(jnp.abs(g_1p["draw_cv37.w_out"]))) > 1.0e-5


def test_draw_cv37_trainer_2col_sign_parity_and_fact_a_guard() -> None:
    """Trainer sweep emits 2-col (own, opp) with unified obs-E sign, and guards privq_factorization_a."""
    a_cfg = _tiny_actor_cfg()
    q_cfg = _tiny_privq_cfg(enable_draw_cv37_head=True)

    # 1. privq_factorization_a=False MUST raise ValueError when draw_cv37_weight > 0
    rl_bad = V72RlConfig(
        gens=2,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        draw_cv37_weight=0.25,
        privq_factorization_a=False,
    )
    raised = False
    try:
        Hydra3TpuTrainer(a_cfg, q_cfg, rl_bad, pack_steps=2, seed=901, auto_warmup_compile=False)
    except ValueError as exc:
        raised = "privq_factorization_a" in str(exc)
    assert raised, "Expected ValueError when draw_cv37_weight > 0 with privq_factorization_a=False"

    # 2. Valid trainer wires 2-col DrawCV-37 estimator and sweep produces exact obs - E split
    rl_ok = V72RlConfig(
        gens=2,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        aivat_in_rl=True,
        aivat_v28=True,
        imag_deal_m=4,
        draw_cv37_weight=0.25,
        privq_factorization_a=True,
        kl_ema_beta=0.0,
        unify_trunc_head=False,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_ok, pack_steps=2, seed=902, auto_warmup_compile=False
    )
    assert trainer._vr2_estimator is not None
    assert trainer._vr2_estimator.draw_cv37_cols == 2
    assert trainer._vr2_dim == 28 + 1 + 2

    rng = np.random.default_rng(903)
    ap = init_model_params(a_cfg, seed=904)
    qp = init_model_params(q_cfg, seed=905)
    qp["draw_cv37.w_out"] = jnp.asarray(
        rng.normal(0.0, 0.35, size=qp["draw_cv37.w_out"].shape).astype(np.float32)
    )
    qp["draw_cv37.b_out"] = jnp.asarray(
        rng.normal(0.0, 0.1, size=qp["draw_cv37.b_out"].shape).astype(np.float32)
    )

    T, Bc = 2, 4
    B_micro = T * Bc  # pack_steps=2 -> n_grp_total=1, B_micro=8
    tok_pub = jnp.asarray(
        rng.normal(0.0, 0.25, size=(1, B_micro, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    priv_ex = jnp.asarray(
        rng.normal(0.0, 0.25, size=(1, B_micro, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    desc_bk = np.zeros((1, B_micro, 32, 16), dtype=np.int8)
    for k_i in range(4):
        desc_bk[:, :, k_i, 0] = k_i
        desc_bk[:, :, k_i, 1] = 1
        desc_bk[:, :, k_i, 3] = k_i * 5
    actor_seat = np.arange(B_micro, dtype=np.int32).reshape(1, B_micro) & 3
    pkts_all = PackedRolloutGroup(
        tok_pub_bf16=tok_pub,
        priv_extra_bf16=priv_ex,
        events_u32=jnp.zeros((1, B_micro, 72), dtype=jnp.uint32),
        event_lens=jnp.ones((1, B_micro), dtype=jnp.int32),
        desc_bk=jnp.asarray(desc_bk),
        legal_counts=jnp.full((1, B_micro), 4, dtype=jnp.int32),
        b1_cd1_u8=jnp.zeros((1, B_micro, 4, 37), dtype=jnp.uint8),
        b2_wait_u32=jnp.zeros((1, B_micro, 3, 2), dtype=jnp.uint32),
        b2_danger_u32=jnp.zeros((1, B_micro, 3, 2), dtype=jnp.uint32),
        actor_seat=jnp.asarray(actor_seat),
    )
    ch_local = jnp.asarray(rng.integers(0, 4, size=(1, B_micro)), dtype=jnp.int32)
    old_lp = (
        jnp.full((1, B_micro, 32), -1.0e30, dtype=jnp.float32)
        .at[:, :, :4]
        .set(jnp.float32(math.log(0.25)))
    )
    hero_all = jnp.ones((1, B_micro), dtype=jnp.bool_)

    obs_tb = jnp.asarray(rng.integers(0, 37, size=(T, Bc)), dtype=jnp.int8)
    u37_tb = jnp.asarray(rng.integers(1, 5, size=(T, Bc, 37)), dtype=jnp.uint8)
    is_new_tb = jnp.ones((T, Bc), dtype=jnp.uint8)
    draw_seat_tb = jnp.asarray(
        ((np.arange(T)[:, None] + np.arange(Bc)[None, :] + 1) & 3), jnp.uint8
    )
    outcomes_tb = StepOutcome(
        term_done=jnp.zeros((T, Bc), dtype=jnp.bool_),
        kyoku_done=jnp.zeros((T, Bc), dtype=jnp.bool_),
        term_rank4=jnp.zeros((T, Bc, 4), dtype=jnp.int32),
        ds4_pts=jnp.zeros((T, Bc, 4), dtype=jnp.float32),
        draw_obs_tile37=obs_tb,
        draw_u37_u8=u37_tb,
        draw_is_new=is_new_tb,
        draw_seat=draw_seat_tb,
    )
    boot_pkt = BootRawPacket(
        tok_pub_pad128_u16=jnp.zeros((Bc, SEQ_LEN, 128), dtype=jnp.uint16),
        priv_extra_u16=jnp.zeros((Bc, SEQ_LEN, PRIV_EXTRA_COLS), dtype=jnp.uint16),
        events_u32=jnp.zeros((Bc, 72), dtype=jnp.uint32),
        event_lens=jnp.ones((Bc,), dtype=jnp.int32),
        actor_seat=jnp.arange(Bc, dtype=jnp.int32) & 3,
    )

    sweep_out = trainer._sweep_and_gae_no_ema(
        ap, qp, pkts_all, ch_local, old_lp, hero_all, outcomes_tb, (boot_pkt,)
    )
    draw_cv37_tb = sweep_out[-2]
    assert draw_cv37_tb.shape == (T, Bc, 4, 2), f"Expected (T, B, 4, 2), got {draw_cv37_tb.shape}"

    # Direct obs - E reference via compute_draw_cv37_trace + split_draw_cv37_own_opp
    ch_desc_ref = desc_bk[0, np.arange(B_micro), np.asarray(ch_local[0])]
    q_ref_out = forward_model(
        qp,
        q_cfg,
        tok_pub[0],
        tokens_priv_extra_bf16=priv_ex[0],
        events_u32=pkts_all.events_u32[0],
        event_lens=pkts_all.event_lens[0],
        desc_bk=pkts_all.desc_bk[0],
        legal_counts=pkts_all.legal_counts[0],
        return_dense_bk=True,
        u4=trainer.u4,
        skip_belief_heads=True,
    )
    sc_mid_ref = extract_chosen_sc_mid_act(qp, q_cfg, q_ref_out.encoded, jnp.asarray(ch_desc_ref))
    d_hat_ref = draw_cv37_forward(qp, q_ref_out.encoded, sc_mid_ref)
    delta_abs_ref = compute_draw_cv37_trace(
        d_hat_ref,
        obs_tb.reshape(B_micro),
        u37_tb.reshape(B_micro, 37),
        draw_seat_tb.reshape(B_micro),
        jnp.ones((B_micro,), dtype=jnp.bool_),
        actor_seat_b=pkts_all.actor_seat[0],
    )
    ref_tb = split_draw_cv37_own_opp(delta_abs_ref, draw_seat_tb.reshape(B_micro)).reshape(
        T, Bc, 4, 2
    )
    assert float(jnp.max(jnp.abs(draw_cv37_tb))) > 1.0e-4
    np.testing.assert_allclose(
        np.asarray(draw_cv37_tb), np.asarray(ref_tb), atol=1.0e-5, rtol=1.0e-5
    )


def test_draw_cv37_replay_slot_guard_zero_loss_and_grad() -> None:
    """Out-of-slot g_idx or slot_start=-1 masks val_b==False -> exact 0.0 loss_draw_cv37 & 0.0 grad."""
    a_cfg = _tiny_actor_cfg()
    q_cfg = _tiny_privq_cfg(enable_draw_cv37_head=True)
    rl_rep = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        critic_replay_gens=2,
        critic_replay_passes=1,
        draw_cv37_weight=0.25,
        privq_factorization_a=True,
        critic_wd=0.0,
        region_b_wd=0.0,
        muon_wd=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        aivat_in_rl=False,
        unify_trunc_head=False,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_rep, pack_steps=2, seed=910, auto_warmup_compile=False
    )
    rng = np.random.default_rng(911)
    qp0 = init_model_params(q_cfg, seed=912)
    qp0["draw_cv37.w_out"] = jnp.asarray(
        rng.normal(0.0, 0.3, size=qp0["draw_cv37.w_out"].shape).astype(np.float32)
    )
    qp0["draw_cv37.b_out"] = jnp.asarray(
        rng.normal(0.0, 0.1, size=qp0["draw_cv37.b_out"].shape).astype(np.float32)
    )

    n_onpol_g = trainer._crit_n_grp_total
    s_total = 2 * n_onpol_g
    B_micro = trainer.pack_steps * trainer.rl_cfg.batch_per_cohort
    rk4_1h = np.zeros((s_total, B_micro, 4, 4), dtype=np.float32)
    rk4_1h[:, :, :, 0] = 1.0
    ch_desc = np.zeros((s_total, B_micro, 16), dtype=np.int8)
    ch_desc[:, :, 1] = 1
    crit_slab = CriticReplayGroup(
        tok_pub_bf16=jnp.asarray(
            rng.normal(0.0, 0.25, size=(s_total, B_micro, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(
                np.float32
            ),
            dtype=jnp.bfloat16,
        ),
        priv_extra_bf16=jnp.asarray(
            rng.normal(0.0, 0.25, size=(s_total, B_micro, SEQ_LEN, PRIV_EXTRA_COLS)).astype(
                np.float32
            ),
            dtype=jnp.bfloat16,
        ),
        events_u32=jnp.zeros((s_total, B_micro, 72), dtype=jnp.uint32),
        event_lens=jnp.ones((s_total, B_micro), dtype=jnp.int32),
        chosen_desc_i8=jnp.asarray(ch_desc),
        returns=jnp.asarray(rng.normal(0.0, 0.4, size=(s_total, B_micro)).astype(np.float32)),
        rank4_soft_tgt=jnp.asarray(rk4_1h),
        hlgauss_tgt=jnp.asarray(
            rng.normal(0.0, 3000.0, size=(s_total, B_micro)).astype(np.float32)
        ),
        hlgauss_mask=jnp.ones((s_total, B_micro), dtype=jnp.float32),
    )
    dcv_base = (
        jnp.asarray(rng.integers(0, 37, size=(n_onpol_g, B_micro)), dtype=jnp.int8),
        jnp.asarray(rng.integers(1, 5, size=(n_onpol_g, B_micro, 37)), dtype=jnp.uint8),
        jnp.asarray(rng.integers(0, 4, size=(n_onpol_g, B_micro)), dtype=jnp.uint8),
        jnp.ones((n_onpol_g, B_micro), dtype=jnp.bool_),
        jnp.asarray(rng.normal(0.0, 0.7, size=(n_onpol_g, B_micro, 4)).astype(np.float32)),
    )

    def _run_case(grp_idx_val: int, slot_start_val: int) -> tuple[dict[str, jax.Array], float]:
        p_in = jax.tree.map(lambda x: jnp.array(x, copy=True), qp0)
        opt_in = init_opt_state(p_in, q_cfg, use_muon=True, opt_mode="muon")
        new_p, _, mb_aux, *_ = trainer._critic_mb_step(
            p_in,
            opt_in,
            crit_slab,
            jnp.full((trainer._crit_n_grp_mb,), grp_idx_val, dtype=jnp.int32),
            jnp.float32(1.0e-2),
            None,
            jnp.int32(1),
            jnp.bool_(False),
            jax.random.PRNGKey(0),
            jnp.int32(1),
            jnp.float32(0.0),
            None,
            jnp.bool_(False),
            None,
            None,
            None,
            None,
            dcv_base + (jnp.int32(slot_start_val),),
        )
        return new_p, float(mb_aux["loss_draw_cv37"])

    # Case A: in-slot (g_idx=0, slot_start=0) -> active DrawCV-37 loss & non-zero draw_cv37 update
    p_in_slot, l_in_slot = _run_case(0, 0)
    assert l_in_slot > 1.0e-4, f"Expected active DrawCV-37 loss in-slot, got {l_in_slot}"
    assert float(jnp.max(jnp.abs(p_in_slot["draw_cv37.w_out"] - qp0["draw_cv37.w_out"]))) > 1.0e-5

    # Case B: out-of-slot g_idx (g_idx=n_onpol_g, slot_start=0) -> exact 0.0 loss & 0.0 grad
    p_out_slot, l_out_slot = _run_case(n_onpol_g, 0)
    assert l_out_slot == 0.0, f"Expected exact 0.0 out-of-slot DrawCV-37 loss, got {l_out_slot}"
    for k in qp0:
        if k.startswith("draw_cv37."):
            np.testing.assert_array_equal(np.asarray(p_out_slot[k]), np.asarray(qp0[k]))

    # Case C: replay pass (g_idx=0, slot_start=-1) -> exact 0.0 loss & 0.0 grad
    p_replay, l_replay = _run_case(0, -1)
    assert l_replay == 0.0, f"Expected exact 0.0 replay DrawCV-37 loss, got {l_replay}"
    for k in qp0:
        if k.startswith("draw_cv37."):
            np.testing.assert_array_equal(np.asarray(p_replay[k]), np.asarray(qp0[k]))


def test_standalone_abc2_activates_actor_qpub_active_gate() -> None:
    """Standalone ABC-2 (qpub_weight=0, vh_priv_blend=0.5) activates actor_qpub_active cleanly."""
    a_cfg = _tiny_actor_cfg()
    q_cfg = _tiny_privq_cfg(enable_draw_cv37_head=False)
    rl_abc2 = V72RlConfig(
        gens=50,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        actor_rank4_weight=0.05,
        actor_hlgauss_weight=0.03,
        actor_qpub_rank4_weight=0.0,
        actor_vh_priv_blend=0.5,
        skip_actor_value_head=False,
        kl_ema_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        aivat_in_rl=False,
        unify_trunc_head=False,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_abc2, pack_steps=2, seed=920, auto_warmup_compile=False
    )
    assert trainer._use_actor_qpub is False
    assert trainer._use_actor_vh_priv is True

    class _MiniPool:
        def __init__(self, bc: int = 4) -> None:
            self.bc = bc
            self._rng = np.random.default_rng(921)
            self._step = 0
            M = bc * 8
            self._v: dict[str, Any] = {
                "tok_pub_u16": np.zeros((bc, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
                "tok_pub_pad128_u16": np.zeros((bc, SEQ_LEN, 128), dtype=np.uint16),
                "priv_extra_u16": np.zeros((bc, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16),
                "events_u32": np.zeros((bc, 72), dtype=np.uint32),
                "event_lens": np.ones((bc,), dtype=np.int32),
                "desc_compact": np.zeros((M, 16), dtype=np.int8),
                "desc_bk": np.zeros((bc, 32, 16), dtype=np.int8),
                "cand_action_id_bk": np.zeros((bc, 32), dtype=np.int32),
                "cand_game_id": np.full((M,), bc, dtype=np.int32),
                "cand_action_id": np.zeros((M,), dtype=np.int32),
                "cand_offsets": np.arange(bc, dtype=np.int32) * 8,
                "legal_counts": np.full((bc,), 4, dtype=np.int32),
                "b1_cd1_u8": np.zeros((bc, 4, 37), dtype=np.uint8),
                "b2_wait_u64": np.zeros((bc, 3), dtype=np.uint64),
                "b2_danger_u64": np.zeros((bc, 3), dtype=np.uint64),
                "actor_seat": np.arange(bc, dtype=np.int32) & 3,
                "term_done": np.zeros((bc,), dtype=np.uint8),
                "kyoku_done": np.zeros((bc,), dtype=np.uint8),
                "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (bc, 1)),
                "ds4_pts": np.zeros((bc, 4), dtype=np.float32),
                "scores4": np.full((bc, 4), 250.0, dtype=np.float32),
                "step_stats_u32": np.zeros((10,), dtype=np.uint32),
            }
            self._fill()

        def _fill(self) -> None:
            v = self._v
            bf16_dt = np.dtype(jnp.bfloat16)
            v["tok_pub_u16"][:] = (
                self._rng.normal(0.0, 0.2, size=(self.bc, SEQ_LEN, PUBLIC_WIRE_WIDTH))
                .astype(bf16_dt)
                .view(np.uint16)
            )
            v["tok_pub_pad128_u16"][:, :, :PUBLIC_WIRE_WIDTH] = v["tok_pub_u16"]
            v["priv_extra_u16"][:] = (
                self._rng.normal(0.0, 0.2, size=(self.bc, SEQ_LEN, PRIV_EXTRA_COLS))
                .astype(bf16_dt)
                .view(np.uint16)
            )
            for k_i in range(4):
                v["desc_bk"][:, k_i, 0] = k_i
                v["desc_bk"][:, k_i, 1] = 1
                v["cand_action_id_bk"][:, k_i] = k_i
            v["actor_seat"][:] = (np.arange(self.bc, dtype=np.int32) + self._step) & 3

        def views(self, cohort: int) -> dict[str, Any]:
            del cohort
            return self._v

        def step_and_encode(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self._step += 1
            self._fill()

    pool = _MiniPool(bc=4)
    ap = init_model_params(a_cfg, seed=922)
    qp = init_model_params(q_cfg, seed=923)
    state = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=924)

    seen_gates: list[bool | None] = []
    orig_actor_mb = trainer._actor_mb_step

    def _spy_actor_mb(*f_args: Any, **f_kwargs: Any) -> Any:
        gate_arg = f_args[-1]
        seen_gates.append(None if gate_arg is None else bool(np.asarray(gate_arg)))
        return orig_actor_mb(*f_args, **f_kwargs)

    trainer._actor_mb_step = _spy_actor_mb
    state, _ = trainer.run_generation(state, pool, 1)
    state, _ = trainer.run_generation(state, pool, 45)
    assert seen_gates == [False, True], (
        f"Expected standalone ABC-2 actor_qpub_active=[False, True] at gen=1,45, got {seen_gates}"
    )

    # Also verify train_tpu_v72 startup hard guard rejects skip_actor_value_head=True + vh_blend > 0
    bad_ns = mock.Mock(
        actor_gpa_mu_x=0.0,
        actor_gpa_mu_y=0.0,
        enable_hyperball=False,
        s34_reset_prob=0.0,
        crn_group=1,
        draw_cv37_weight=0.0,
        privq_factorization_a=True,
        actor_vh_priv_blend=0.5,
        skip_actor_value_head=True,
    )
    raised_vh = False
    try:
        train_tpu_v72._validate_wave4_startup_args(bad_ns)
    except ValueError as exc:
        raised_vh = "skip-actor-value-head" in str(exc)
    assert raised_vh, (
        "Expected startup ValueError for actor_vh_priv_blend > 0 with skip_actor_value_head"
    )


if __name__ == "__main__":
    import time

    _t0 = time.perf_counter()
    for _fn in (
        test_draw_cv37_exact_zero_expectation_all_37_outcomes,
        test_draw_cv37_zero_pg_bias_under_gae_lambda_098,
        test_draw_cv37_centered_mse_gauge_invariance_and_masking,
        test_otb_split_gamma_no_collapse_post_scan_and_zero_bias,
        test_vr3_opp_cv_clamp_dynamic_aivat28_and_zero_overhead_buffers,
        test_abc1b_beh_p0_and_abc2_heldout_tv_masking,
        test_hbspo_v2_logit_gradient_bound_and_zero_bias_dr_cancellation,
        test_bench_grad_snr_tpu_statistics_and_smoke,
        test_draw_cv37_single_pass_privq_loss_parity_and_zero_leak,
        test_draw_cv37_trainer_2col_sign_parity_and_fact_a_guard,
        test_draw_cv37_replay_slot_guard_zero_loss_and_grad,
        test_standalone_abc2_activates_actor_qpub_active_gate,
    ):
        _ts = time.perf_counter()
        _fn()
        print(f"[PASS] {_fn.__name__} ({time.perf_counter() - _ts:.2f}s)", flush=True)
    print(f"ALL 12 VR-3 ZERO-BIAS TESTS PASSED in {time.perf_counter() - _t0:.2f}s!", flush=True)
