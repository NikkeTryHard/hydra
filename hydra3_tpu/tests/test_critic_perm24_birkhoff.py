"""Unit tests for Opt-In Standalone 24-Perm Birkhoff Joint-CE Pure-V Critic (`--critic-perm24`)."""

# ruff: noqa: E402
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".pixi",
        "jax-cache-tpu-v1",
    ),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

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
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

from hydra3_tpu.config import (
    PRIV_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
    infer_model_cfg_from_ckpt,
    payoff_vector,
)
from hydra3_tpu.model import forward_model, value_head_forward, value_head_forward_sb
from hydra3_tpu.optim import init_opt_state, optimizer_step, param_allows_wd
from hydra3_tpu.rl_loss import (
    PERM24_LOSS_SCALE,
    critic_perm24_ce_loss,
    privq_minibatch_loss,
    privq_tv_loss,
    rank4_soft_ce_loss,
)
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    count_params,
    expected_param_specs,
    init_model_params,
    load_safetensors_metadata,
    load_safetensors_params,
    muon_slice_map,
    save_safetensors_params,
)
from hydra3_tpu.trainer import boot_val_infer_params_to_dict, pack_boot_val_infer_params
from hydra3_tpu.vgrp_h3grp2 import (
    _PERM24_MAT_4X4_NP,
    K_PERMS_24,
    perm4_to_index,
    perms24_to_marginals4x4,
    ranks4_to_perm_index,
)


def _load_train_tpu_v72_module() -> Any:
    script_path = _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("train_tpu_v72_perm24_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_privq_inputs(
    rng: np.random.Generator,
    cfg: V72ModelConfig,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    tok = jnp.asarray(
        rng.normal(0.0, 0.35, size=(batch_size, SEQ_LEN, PRIV_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ev = jnp.zeros((batch_size, cfg.max_events), dtype=jnp.uint32)
    el = jnp.zeros((batch_size,), dtype=jnp.int32)
    ch_desc = np.full((batch_size, 16), -1, dtype=np.int8)
    ch_desc[:, 0] = 0
    ch_desc[:, 1] = 1
    ch_desc[:, 3] = 0
    ch_desc[:, 7] = 0
    return tok, ev, el, jnp.asarray(ch_desc)


def _onehot_from_perm_indices(perm_indices: np.ndarray) -> np.ndarray:
    return _PERM24_MAT_4X4_NP[np.asarray(perm_indices, dtype=np.int32)].copy()


def test_birkhoff_doubly_stochastic_and_constant_sum() -> None:
    """Test 1: Exact Birkhoff doubly-stochastic marginals and constant-sum V across utilities."""
    rng = np.random.default_rng(20261226)
    cfg_on = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True, critic_perm24=True)
    cfg_off = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True, critic_perm24=False)
    assert cfg_on.uses_critic_perm24 is True
    assert cfg_off.uses_critic_perm24 is False

    specs_on = expected_param_specs(cfg_on)
    specs_off = expected_param_specs(cfg_off)
    assert "critic.w_perm24" in specs_on and specs_on["critic.w_perm24"] == (24, cfg_on.width)
    assert "critic.b_perm24" in specs_on and specs_on["critic.b_perm24"] == (24,)
    assert "critic.w_rank4" not in specs_on and "critic.b_rank4" not in specs_on
    assert "critic.w_rank4" in specs_off and "critic.b_rank4" in specs_off

    p_on = init_model_params(cfg_on, seed=11)
    p_off = init_model_params(cfg_off, seed=11)
    assert count_params(p_on) - count_params(p_off) == 8 * cfg_on.width + 8
    assert float(jnp.max(jnp.abs(p_on["critic.w_perm24"]))) == 0.0
    assert float(jnp.max(jnp.abs(p_on["critic.b_perm24"]))) == 0.0

    B = 12
    tok, ev, el, ch_desc = _make_synthetic_privq_inputs(rng, cfg_on, B)
    out_init = forward_model(
        p_on,
        cfg_on,
        tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_init.perm24_logits is not None and out_init.perm24_logits.shape == (B, 24)
    assert out_init.rank4_logits is not None and out_init.rank4_logits.shape == (B, 4, 4)
    np.testing.assert_allclose(np.asarray(out_init.perm24_logits), 0.0, atol=1.0e-7)
    p_init = np.asarray(jax.nn.softmax(out_init.rank4_logits, axis=-1), dtype=np.float32)
    np.testing.assert_allclose(p_init, 0.25, atol=1.0e-6)

    # Random high-variance head weights/biases (including sharp near-vertex distributions)
    p_rand = dict(p_on)
    p_rand["critic.w_perm24"] = jnp.asarray(
        rng.normal(0.0, 2.5, size=(24, cfg_on.width)).astype(np.float32)
    )
    p_rand["critic.b_perm24"] = jnp.asarray(rng.normal(0.0, 3.0, size=(24,)).astype(np.float32))

    out_rand = forward_model(
        p_rand,
        cfg_on,
        tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_rand.perm24_logits is not None and out_rand.rank4_logits is not None
    q_24 = jax.nn.softmax(out_rand.perm24_logits, axis=-1)
    p_direct = np.asarray(perms24_to_marginals4x4(q_24), dtype=np.float32)
    p_from_logits = np.asarray(jax.nn.softmax(out_rand.rank4_logits, axis=-1), dtype=np.float32)
    np.testing.assert_allclose(p_from_logits, p_direct, atol=1.0e-6)

    # Also check packed 3-game value_head_forward_sb parity
    n_sb = (B + 2) // 3
    enc_np = np.asarray(out_rand.encoded, dtype=np.float32)
    enc_sb = np.zeros((n_sb, 128, cfg_on.width), dtype=np.float32)
    for b_i in range(B):
        sb_i, slot = divmod(b_i, 3)
        enc_sb[sb_i, slot * SEQ_LEN : (slot + 1) * SEQ_LEN, :] = enc_np[b_i]
    rk4_sb, hlg_sb, p24_sb = value_head_forward_sb(
        p_rand,
        cfg_on,
        jnp.asarray(enc_sb, dtype=jnp.bfloat16),
        B,
        use_pallas=False,
        return_perm24=True,
    )
    assert p24_sb is not None
    np.testing.assert_allclose(np.asarray(p24_sb), np.asarray(out_rand.perm24_logits), atol=1.0e-4)
    np.testing.assert_allclose(np.asarray(rk4_sb), np.asarray(out_rand.rank4_logits), atol=1.0e-4)
    assert out_rand.hlgauss_logits is not None
    np.testing.assert_allclose(np.asarray(hlg_sb), np.asarray(out_rand.hlgauss_logits), atol=1.0e-4)

    # Exact doubly-stochastic row/col sums and constant-sum V across Arena & Tenhou 7d/9d
    for mat in (p_direct, p_from_logits):
        row_err = float(np.max(np.abs(np.sum(mat, axis=-1) - 1.0)))
        col_err = float(np.max(np.abs(np.sum(mat, axis=-2) - 1.0)))
        assert row_err < 1.0e-6, f"row_sum error too large: {row_err}"
        assert col_err < 1.0e-6, f"col_sum error too large: {col_err}"

    utilities = (
        payoff_vector("arena"),
        payoff_vector("tenhou", lambda_4th=9.0),  # Tenhou 7d (+90/+45/0/-135 normalized)
        payoff_vector("tenhou", lambda_4th=11.0),  # Tenhou 9d (+90/+45/0/-165 normalized)
        np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float32),
        np.array([90.0, 45.0, 0.0, -165.0], dtype=np.float32),
        rng.normal(0.0, 5.0, size=(4,)).astype(np.float32),
    )
    for u4 in utilities:
        v_seats = np.sum(p_from_logits * u4[None, None, :], axis=-1)  # [B, 4]
        v_sum_err = float(np.max(np.abs(np.sum(v_seats, axis=-1) - float(np.sum(u4)))))
        assert v_sum_err < 1.0e-4 * max(1.0, float(np.max(np.abs(u4)))), (
            f"constant-sum error {v_sum_err} for u4={u4.tolist()}"
        )
        if float(np.max(np.abs(u4))) <= 2.5:
            assert v_sum_err < 1.0e-5, (
                f"constant-sum error {v_sum_err} >= 1e-5 for u4={u4.tolist()}"
            )


def test_s4_ranks4_perm_index_bijection_matches_vgrp() -> None:
    """Test 2: Exact ranks4 <-> perm_idx bijection for all 24 permutations matching vgrp_h3grp2."""
    seen_indices: set[int] = set()
    all_ranks4 = np.zeros((24, 4), dtype=np.int32)
    for p_idx, perm in enumerate(K_PERMS_24):
        assert perm4_to_index(perm) == p_idx
        ranks4 = np.empty((4,), dtype=np.int32)
        for rk0, seat in enumerate(perm):
            ranks4[seat] = rk0
        all_ranks4[p_idx] = ranks4
        got_idx = int(ranks4_to_perm_index(ranks4))
        assert got_idx == p_idx, f"perm={perm} ranks4={ranks4.tolist()}: got {got_idx} != {p_idx}"
        seen_indices.add(got_idx)

        onehot = np.eye(4, dtype=np.float32)[ranks4]
        np.testing.assert_array_equal(onehot, _PERM24_MAT_4X4_NP[p_idx])
        marg = np.asarray(perms24_to_marginals4x4(jax.nn.one_hot(p_idx, 24)), dtype=np.float32)
        np.testing.assert_allclose(marg, onehot, atol=1.0e-7)

    assert seen_indices == set(range(24))
    vec_idx = np.asarray(ranks4_to_perm_index(all_ranks4), dtype=np.int32)
    np.testing.assert_array_equal(vec_idx, np.arange(24, dtype=np.int32))

    # Exact 24-perm CE matches analytic PERM24_LOSS_SCALE * (-log_softmax[p_idx]) on all 24 perms
    logits24 = jnp.asarray(np.eye(24, dtype=np.float32) * 8.0)
    q24 = jax.nn.softmax(logits24, axis=-1)
    rk4_logits = jnp.log(jnp.clip(perms24_to_marginals4x4(q24), 1.0e-7, 1.0))
    targets = jnp.asarray(_PERM24_MAT_4X4_NP, dtype=jnp.float32)
    got_ce = float(critic_perm24_ce_loss(rk4_logits, logits24, targets))
    exp_ce = float(
        PERM24_LOSS_SCALE
        * (-jax.nn.log_softmax(logits24, axis=-1)[jnp.arange(24), jnp.arange(24)].mean())
    )
    assert math.isclose(got_ce, exp_ce, abs_tol=1.0e-6), f"got={got_ce} expected={exp_ce}"


def test_privq_loss_perm24_gradients_convergence_and_soft_fallback() -> None:
    """Test 3: Zero-init ln(24)-scaled loss, finite grads, convergence, held-out mask, soft fallback."""
    rng = np.random.default_rng(20260727)
    cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True, critic_perm24=True)
    rl_cfg = V72RlConfig(
        gens=160,
        q_rk4_weight=0.0,
        q_mse_weight=0.0,
        hlgauss_weight=0.0,
        rank4_weight=1.0,
        use_muon=False,
        opt_mode="adamw",
        critic_wd=0.0,
        max_grad_norm=5.0,
    )
    params = init_model_params(cfg, seed=7)

    # Verify optimizer parameter routing matches critic.w_rank4 / b_rank4
    assert param_allows_wd("critic.w_perm24") is True
    assert param_allows_wd("critic.b_perm24") is False
    assert "critic.w_perm24" not in muon_slice_map(cfg)
    assert "critic.b_perm24" not in muon_slice_map(cfg)

    B = 16
    tok, ev, el, ch_desc = _make_synthetic_privq_inputs(rng, cfg, B)
    perm_ids = rng.integers(0, 24, size=(B,), dtype=np.int32)
    term_oh = jnp.asarray(_onehot_from_perm_indices(perm_ids), dtype=jnp.float32)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    term_ret = jnp.sum(term_oh[:, 0, :] * u4[None, :], axis=-1)
    hlg_tgt = jnp.zeros((B,), dtype=jnp.float32)
    hlg_mask = jnp.zeros((B,), dtype=jnp.float32)

    # 3a. Exact zero-init loss = PERM24_LOSS_SCALE * ln(24) == ln(4), finite non-zero grads
    def _mb_loss(p: dict[str, jax.Array]) -> tuple[jax.Array, dict[str, jax.Array]]:
        return privq_minibatch_loss(
            p,
            cfg,
            rl_cfg,
            tokens_priv_bf16=tok,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc,
            returns=term_ret,
            rank4_soft_tgt=term_oh,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            kernel_ops={},
        )

    (loss0, aux0), grads0 = jax.value_and_grad(_mb_loss, has_aux=True)(params)
    expected_unif = PERM24_LOSS_SCALE * math.log(24.0)
    assert math.isclose(expected_unif, math.log(4.0), abs_tol=1.0e-7)
    assert math.isclose(float(loss0), expected_unif, abs_tol=1.0e-5), (
        f"zero-init loss={float(loss0)} != {expected_unif}"
    )
    assert math.isclose(float(aux0["v_rk4_ce"]), expected_unif, abs_tol=1.0e-5)
    assert math.isclose(float(aux0["q_act_rk4_ce"]), math.log(4.0), abs_tol=1.0e-5)

    gw = grads0["critic.w_perm24"]
    gb = grads0["critic.b_perm24"]
    assert bool(jnp.all(jnp.isfinite(gw))) and float(jnp.linalg.norm(gw)) > 1.0e-5
    assert bool(jnp.all(jnp.isfinite(gb))) and float(jnp.linalg.norm(gb)) > 1.0e-5

    # Matching privq_tv_loss at zero-init
    tv_loss0, tv_aux0 = privq_tv_loss(
        params,
        cfg,
        rl_cfg,
        tokens_priv_bf16=tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        term_returns=term_ret,
        term_rank4_onehot=term_oh,
        u4=u4,
        kernel_ops={},
    )
    assert math.isclose(float(tv_loss0), expected_unif, abs_tol=1.0e-5)
    assert math.isclose(float(tv_aux0["tv_v_rk4_ce"]), expected_unif, abs_tol=1.0e-5)
    assert math.isclose(float(tv_aux0["tv_q_rk4_ce"]), math.log(4.0), abs_tol=1.0e-5)

    # 3b. Held-out all-zero lane isolation: mutating masked rows produces exact 0.0 grad delta
    term_oh_masked = term_oh.at[:4].set(0.0)
    tok_mut = tok.at[:4].set(tok[:4] * jnp.bfloat16(-2.0) + jnp.bfloat16(1.5))

    def _mb_masked(p: dict[str, jax.Array], t_in: jax.Array) -> jax.Array:
        l_val, _ = privq_minibatch_loss(
            p,
            cfg,
            rl_cfg,
            tokens_priv_bf16=t_in,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc,
            returns=term_ret,
            rank4_soft_tgt=term_oh_masked,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            kernel_ops={},
        )
        return l_val

    g_m1 = jax.grad(_mb_masked)(params, tok)
    g_m2 = jax.grad(_mb_masked)(params, tok_mut)
    for k in ("critic.w_perm24", "critic.b_perm24", "critic.w_in"):
        assert float(jnp.max(jnp.abs(g_m1[k] - g_m2[k]))) == 0.0

    # 3c. Synthetic optimization converges cleanly toward 0.0 loss with optimizer_step
    cfg_conv = V72ModelConfig(
        preset="tiny_perm24",
        width=128,
        depth=1,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=False,
        critic_perm24=True,
    )
    p_conv = init_model_params(cfg_conv, seed=19)
    opt_state = init_opt_state(p_conv, cfg_conv, use_muon=False, opt_mode="adamw")
    step_fn = jax.jit(
        lambda p, st: _train_one_step(
            p,
            st,
            cfg_conv,
            rl_cfg,
            tok,
            ev,
            el,
            ch_desc,
            term_ret,
            term_oh,
            hlg_tgt,
            hlg_mask,
            u4,
            lr=1.5e-2,
        )
    )
    cur_p = p_conv
    cur_st = opt_state
    losses: list[float] = []
    for _ in range(60):
        cur_p, cur_st, l_cur = step_fn(cur_p, cur_st)
        losses.append(float(l_cur))
    assert math.isclose(losses[0], expected_unif, abs_tol=1.0e-5)
    assert losses[-1] < 0.05, (
        f"Expected convergence toward 0.0, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    )
    out_end = forward_model(
        cur_p,
        cfg_conv,
        tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_end.perm24_logits is not None
    pred_ids = np.asarray(jnp.argmax(out_end.perm24_logits, axis=-1), dtype=np.int32)
    np.testing.assert_array_equal(pred_ids, perm_ids)

    # 3d. Soft-target fallback (pure soft, degenerate duplicate-rank, and mixed exact+soft+zero)
    p_nz = dict(params)
    p_nz["critic.w_perm24"] = jnp.asarray(
        rng.normal(0.0, 0.3, size=(24, cfg.width)).astype(np.float32)
    )
    p_nz["critic.b_perm24"] = jnp.asarray(rng.normal(0.0, 0.2, size=(24,)).astype(np.float32))
    raw_soft = rng.uniform(0.05, 1.0, size=(B, 4, 4)).astype(np.float32)
    soft_tgt = jnp.asarray(raw_soft / np.sum(raw_soft, axis=-1, keepdims=True))

    def _soft_mb(p: dict[str, jax.Array], tgt: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        return privq_minibatch_loss(
            p,
            cfg,
            rl_cfg,
            tokens_priv_bf16=tok,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc,
            returns=term_ret,
            rank4_soft_tgt=tgt,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            kernel_ops={},
        )

    (l_soft, _), g_soft = jax.value_and_grad(_soft_mb, has_aux=True)(p_nz, soft_tgt)
    out_nz = forward_model(
        p_nz,
        cfg,
        tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_nz.rank4_logits is not None
    exp_soft = float(rank4_soft_ce_loss(out_nz.rank4_logits, soft_tgt))
    assert math.isclose(float(l_soft), exp_soft, abs_tol=1.0e-5)
    for k in ("critic.w_perm24", "critic.b_perm24"):
        assert bool(jnp.all(jnp.isfinite(g_soft[k]))) and float(jnp.linalg.norm(g_soft[k])) > 0.0

    # Mixed batch: [0..5]=exact perm, [6..11]=soft, [12..13]=degenerate duplicate rank, [14..15]=all-zero
    mixed_tgt = np.asarray(soft_tgt, dtype=np.float32).copy()
    mixed_tgt[:6] = np.asarray(term_oh[:6], dtype=np.float32)
    mixed_tgt[12:14] = 0.0
    mixed_tgt[12:14, :, 0] = (
        1.0  # Invalid duplicate rank 0 across all 4 seats -> falls back to soft
    )
    mixed_tgt[14:16] = 0.0
    (l_mix, _), g_mix = jax.value_and_grad(_soft_mb, has_aux=True)(p_nz, jnp.asarray(mixed_tgt))
    assert math.isfinite(float(l_mix)) and float(l_mix) > 0.0
    for k in ("critic.w_perm24", "critic.b_perm24"):
        assert bool(jnp.all(jnp.isfinite(g_mix[k]))) and float(jnp.linalg.norm(g_mix[k])) > 0.0


def _train_one_step(
    params: dict[str, jax.Array],
    opt_state: Any,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    tok: jax.Array,
    ev: jax.Array,
    el: jax.Array,
    ch_desc: jax.Array,
    term_ret: jax.Array,
    term_oh: jax.Array,
    hlg_tgt: jax.Array,
    hlg_mask: jax.Array,
    u4: jax.Array,
    *,
    lr: float = 3.0e-3,
) -> tuple[dict[str, jax.Array], Any, jax.Array]:
    def _lfn(p: dict[str, jax.Array]) -> jax.Array:
        lv, _ = privq_minibatch_loss(
            p,
            cfg,
            rl_cfg,
            tokens_priv_bf16=tok,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc,
            returns=term_ret,
            rank4_soft_tgt=term_oh,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            kernel_ops={},
        )
        return lv

    lv, grads = jax.value_and_grad(_lfn)(params)
    new_p, new_st, _ = optimizer_step(
        params,
        grads,
        opt_state,
        cfg,
        lr=jnp.float32(lr),
        region_b_wd=0.0,
        rl_cfg=rl_cfg,
    )
    return new_p, new_st, lv


def test_safetensors_roundtrip_infer_cfg_boot_val_and_cli() -> None:
    """Test 4: Safetensors round-trip, infer_model_cfg_from_ckpt, BootValInferParams, and CLI."""
    rng = np.random.default_rng(20260728)
    tmod = _load_train_tpu_v72_module()

    with tempfile.TemporaryDirectory(prefix="test_critic_perm24_") as td:
        tmp = Path(td)
        for perm24_flag in (True, False):
            cfg = V72ModelConfig.from_preset(
                "4m_nogru", is_priv_qcritic=True, critic_perm24=perm24_flag
            )
            params = init_model_params(cfg, seed=101 + int(perm24_flag))
            if perm24_flag:
                params["critic.w_perm24"] = jnp.asarray(
                    rng.normal(0.0, 0.2, size=(24, cfg.width)).astype(np.float32)
                )
                params["critic.b_perm24"] = jnp.asarray(
                    rng.normal(0.0, 0.1, size=(24,)).astype(np.float32)
                )
            canary_before = compute_canary_logit_hash(params, cfg)
            ckpt_path = tmp / f"privq_perm24_{int(perm24_flag)}.safetensors"
            save_safetensors_params(ckpt_path, params, cfg=cfg)

            meta = load_safetensors_metadata(ckpt_path)
            if perm24_flag:
                assert meta.get("critic_perm24") == "true"
            else:
                assert "critic_perm24" not in meta

            with st_safe_open(str(ckpt_path), framework="numpy") as fh:
                keys = list(fh.keys())
                shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
                raw_meta = dict(fh.metadata() or {})

            # Auto-detect works BOTH with metadata and with metadata=None (keys-only)
            cfg_meta = infer_model_cfg_from_ckpt(
                keys, shapes, preset="auto", is_priv_qcritic=True, metadata=raw_meta
            )
            cfg_keys = infer_model_cfg_from_ckpt(
                keys, shapes, preset="auto", is_priv_qcritic=True, metadata=None
            )
            for inf_cfg in (cfg_meta, cfg_keys):
                assert inf_cfg.critic_perm24 is perm24_flag
                assert inf_cfg.uses_critic_perm24 is perm24_flag

            loaded = load_safetensors_params(ckpt_path, cfg_meta, strict=True)
            assert set(loaded) == set(params)
            for k in params:
                np.testing.assert_array_equal(np.asarray(loaded[k]), np.asarray(params[k]))
            assert compute_canary_logit_hash(loaded, cfg_meta) == canary_before

            # Strict fail-closed on opposite critic_perm24 setting
            opp_cfg = V72ModelConfig.from_preset(
                "4m_nogru", is_priv_qcritic=True, critic_perm24=not perm24_flag
            )
            try:
                load_safetensors_params(ckpt_path, opp_cfg, strict=True)
                raise AssertionError("Expected KeyError on mismatched critic_perm24 strict load")
            except KeyError:
                pass

            # BootValInferParams pack -> unpack round-trip (inside jax.jit + forward parity)
            tok, ev, el, _ = _make_synthetic_privq_inputs(rng, cfg, 4)

            @jax.jit
            def _boot_fwd(
                p_in: dict[str, jax.Array],
                c: V72ModelConfig = cfg,
                t_in: jax.Array = tok,
                ev_in: jax.Array = ev,
                el_in: jax.Array = el,
            ) -> jax.Array:
                inf = pack_boot_val_infer_params(p_in, c, None)
                unpacked = boot_val_infer_params_to_dict(inf)
                out = forward_model(
                    unpacked,
                    c,
                    t_in,
                    events_u32=ev_in,
                    event_lens=el_in,
                    skip_belief_heads=True,
                    kernel_ops={},
                )
                assert out.rank4_logits is not None
                return out.rank4_logits

            boot_inf = pack_boot_val_infer_params(loaded, cfg, None)
            boot_d = boot_val_infer_params_to_dict(boot_inf)
            if perm24_flag:
                assert "critic.w_perm24" in boot_d and "critic.b_perm24" in boot_d
                assert "critic.w_rank4" not in boot_d and "critic.b_rank4" not in boot_d
            else:
                assert "critic.w_rank4" in boot_d and "critic.b_rank4" in boot_d
                assert "critic.w_perm24" not in boot_d and "critic.b_perm24" not in boot_d

            ref_out = forward_model(
                loaded,
                cfg,
                tok,
                events_u32=ev,
                event_lens=el,
                skip_belief_heads=True,
                kernel_ops={},
            )
            assert ref_out.rank4_logits is not None
            np.testing.assert_allclose(
                np.asarray(_boot_fwd(loaded)), np.asarray(ref_out.rank4_logits), atol=1.0e-6
            )

        # CLI & auto-detection checks in train_tpu_v72.py
        base_argv = ["--tables-dir", str(tmp), "--out-dir", str(tmp / "out")]
        args_default = tmod.parse_args(base_argv)
        assert args_default.critic_perm24 is False
        assert "critic_perm24" not in args_default._explicit_arch_flags

        args_flag = tmod.parse_args([*base_argv, "--critic-perm24"])
        assert args_flag.critic_perm24 is True
        assert "critic_perm24" in args_flag._explicit_arch_flags

        perm24_ckpt = tmp / "privq_perm24_1.safetensors"
        assert (
            tmod.resolve_privq_critic_perm24(args_default, init_privq_path=str(perm24_ckpt)) is True
        )
        assert args_default.critic_perm24 is True

        # Resume arch flag restoration
        args_resume = tmod.parse_args(base_argv)
        tmod._reconcile_resume_arch_flags(args_resume, {"critic_perm24": True}, {}, resume_dir=tmp)
        assert args_resume.critic_perm24 is True


def test_zero_regression_when_critic_perm24_false() -> None:
    """Test 5: Zero regression when critic_perm24=False and Actor isolation."""
    rng = np.random.default_rng(20260729)
    cfg_priv_off = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True)
    assert cfg_priv_off.critic_perm24 is False
    assert cfg_priv_off.uses_critic_perm24 is False

    p_priv = init_model_params(cfg_priv_off, seed=55)
    assert "critic.w_rank4" in p_priv and "critic.b_rank4" in p_priv
    assert "critic.w_perm24" not in p_priv and "critic.b_perm24" not in p_priv

    tok, ev, el, ch_desc = _make_synthetic_privq_inputs(rng, cfg_priv_off, 6)
    out = forward_model(
        p_priv,
        cfg_priv_off,
        tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out.perm24_logits is None
    assert out.rank4_logits is not None and out.rank4_logits.shape == (6, 4, 4)

    # Default 2-tuple return contract of value_head_forward remains intact
    rk4_2, hlg_2 = value_head_forward(p_priv, cfg_priv_off, out.encoded)
    np.testing.assert_allclose(np.asarray(rk4_2), np.asarray(out.rank4_logits), atol=1.0e-6)
    assert out.hlgauss_logits is not None
    np.testing.assert_allclose(np.asarray(hlg_2), np.asarray(out.hlgauss_logits), atol=1.0e-6)

    # Actor config always keeps critic.w_rank4 untouched even if critic_perm24=True is passed
    cfg_actor = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False, critic_perm24=True)
    assert cfg_actor.uses_critic_perm24 is False
    specs_actor = expected_param_specs(cfg_actor)
    assert "critic.w_rank4" in specs_actor and "critic.b_rank4" in specs_actor
    assert "critic.w_perm24" not in specs_actor and "critic.b_perm24" not in specs_actor


def main() -> None:
    test_birkhoff_doubly_stochastic_and_constant_sum()
    test_s4_ranks4_perm_index_bijection_matches_vgrp()
    test_privq_loss_perm24_gradients_convergence_and_soft_fallback()
    test_safetensors_roundtrip_infer_cfg_boot_val_and_cli()
    test_zero_regression_when_critic_perm24_false()
    print("ALL 5 test_critic_perm24_birkhoff tests PASSED!")


if __name__ == "__main__":
    main()
