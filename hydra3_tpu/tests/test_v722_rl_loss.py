"""Fast pure-CPU unit tests for Hydra3 v7.2.2 Core RL Losses & Stage-S3 Buffer-OPD.

Covers all 5 S2/S3 Track B components:
1. Per-action p-gated symmetric DR exact zero-bias identity (< 1e-6), dense/ragged parity,
   cstar phi_bk scaling, and compute_vr2_trace_and_gram dr_phi_ch match.
2. Wave-3 decoupled off-policy PPO IS 20,000-sample MC test (zero sign-flip for negative-EV
   rare actions A*=-0.15/-0.30, positive E[sign] & E[Adam] for A*=+0.08) + V-trace
   compute_semimdp_gae trace-cutting.
3. Algo-BUG-2 one-sided yaku-gated kl_riichi_dama (0.0 grad on zero-yaku & p_d >= 0.15,
   positive pull toward Dama when yaku-live & p_d < 0.15, uint16 col-112 bitcast, dense/ragged).
4. Actor ReadingTarget aux loss (8 sub-targets, hero masking, 4x danger/pos weighting,
   end-to-end actor_minibatch_loss wiring) & PrivQ TQL attention-entropy loss (end-to-end
   privq_minibatch_loss wiring).
5. Stage-S3 opd_buffer_minibatch_loss (EV-weighted ST-FKL overrides vs anchor SRKL/SKL,
   opd_buf_kl_drift, opd_buf_ov_retention, opd_buf_g_sq) + OPD-P0-6 / P1-6 / P1-7 / P1-9 fixes.
"""

from __future__ import annotations

# ruff: noqa: E402
import itertools
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    MAX_EVENTS,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from hydra3_tpu.optim import generation_schedule
from hydra3_tpu.rl_loss import (
    _conditional_riichi_dama_fkl_dense,
    _conditional_riichi_dama_fkl_ragged,
    _eval_ppo_surr,
    actor_minibatch_loss,
    compute_semimdp_gae,
    compute_vr2_trace_and_gram,
    opd_buffer_minibatch_loss,
    privq_minibatch_loss,
    privq_tql_attn_entropy_loss,
    reading_target_aux_loss,
)
from hydra3_tpu.safetensors_io import ensure_reading_head_params, init_model_params
from jax import lax


def _tiny_actor_cfg(*, depth: int = 1) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_v722",
        width=64,
        depth=depth,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=True,
        enable_graph_bias=True,
    )


def _tiny_privq_cfg(*, depth: int = 3) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_v722_q",
        width=64,
        depth=depth,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=True,
        enable_graph_bias=True,
    )


def _f32_to_bf16_u16(arr: np.ndarray) -> jnp.ndarray:
    bf = jnp.asarray(arr, dtype=jnp.bfloat16)
    return lax.bitcast_convert_type(bf, jnp.uint16)


def _make_actor_batch(
    b_sz: int = 4,
    *,
    seed: int = 17,
    lc_vals: list[int] | None = None,
    as_u16: bool = False,
) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok_f = rng.normal(scale=0.15, size=(b_sz, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tok_j = _f32_to_bf16_u16(tok_f) if as_u16 else jnp.asarray(tok_f, dtype=jnp.bfloat16)
    events = jnp.asarray(rng.integers(0, 512, size=(b_sz, MAX_EVENTS), dtype=np.uint32))
    ev_lens = jnp.full((b_sz,), 4, dtype=jnp.int32)

    lc_np = np.array(lc_vals if lc_vals is not None else [4] * b_sz, dtype=np.int32)
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    for b in range(b_sz):
        for k in range(int(lc_np[b])):
            desc[b, k, 1] = 1  # Discard
            desc[b, k, 3] = (b * 5 + k) % 34
            desc[b, k, 6] = 0
    valid = np.arange(32)[None, :] < lc_np[:, None]
    raw_logits = np.where(valid, rng.normal(scale=1.5, size=(b_sz, 32)), -1.0e30).astype(np.float32)
    old_lp = jax.nn.log_softmax(jnp.asarray(raw_logits), axis=-1)
    old_lp = jnp.where(jnp.asarray(valid), old_lp, -1.0e30)
    ema_logits = np.where(valid, rng.normal(scale=1.2, size=(b_sz, 32)), -1.0e30).astype(np.float32)
    ema_lp = jnp.where(
        jnp.asarray(valid), jax.nn.log_softmax(jnp.asarray(ema_logits), axis=-1), -1.0e30
    )
    q_priv = jnp.asarray(
        np.where(valid, rng.normal(scale=0.6, size=(b_sz, 32)), 0.0), dtype=jnp.float32
    )
    adv_td = jnp.asarray(rng.normal(scale=0.3, size=(b_sz,)), dtype=jnp.float32)
    return {
        "tokens_bf16": tok_j,
        "events_u32": events,
        "event_lens": ev_lens,
        "desc_bk": jnp.asarray(desc),
        "legal_counts": jnp.asarray(lc_np),
        "chosen_local": jnp.zeros((b_sz,), dtype=jnp.int32),
        "old_logp": old_lp,
        "ema_logp": ema_lp,
        "q_priv": q_priv,
        "adv_td": adv_td,
        "hero_mask": jnp.ones((b_sz,), dtype=jnp.bool_),
        "rank4_soft_tgt": jnp.full((b_sz, 4, 4), 0.25, dtype=jnp.float32),
        "hlgauss_tgt": jnp.zeros((b_sz,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((b_sz,), dtype=jnp.float32),
        "b1_target_u8": jnp.zeros((b_sz, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(1.0),
        "ent_scale": jnp.float32(1.0),
    }


def _dense_to_ragged(batch: dict[str, jax.Array]) -> dict[str, jax.Array]:
    desc_np = np.asarray(batch["desc_bk"])
    lc_np = np.asarray(batch["legal_counts"], dtype=np.int32)
    old_np = np.asarray(batch["old_logp"], dtype=np.float32)
    ema_np = np.asarray(batch["ema_logp"], dtype=np.float32)
    q_np = np.asarray(batch["q_priv"], dtype=np.float32)
    ch_np = np.asarray(batch["chosen_local"], dtype=np.int32)
    B = len(lc_np)

    desc_list, gid_list, old_list, ema_list, q_list = [], [], [], [], []
    offs = np.zeros((B,), dtype=np.int32)
    cur = 0
    for b in range(B):
        offs[b] = cur
        for k in range(int(lc_np[b])):
            desc_list.append(desc_np[b, k])
            gid_list.append(b)
            old_list.append(old_np[b, k])
            ema_list.append(ema_np[b, k])
            q_list.append(q_np[b, k])
            cur += 1
    out = dict(batch)
    out.pop("desc_bk")
    out.pop("chosen_local")
    out["desc_i8"] = jnp.asarray(np.stack(desc_list, axis=0), dtype=jnp.int8)
    out["cand_game_id"] = jnp.asarray(gid_list, dtype=jnp.int32)
    out["chosen_flat"] = jnp.asarray(offs + ch_np, dtype=jnp.int32)
    out["old_logp"] = jnp.asarray(old_list, dtype=jnp.float32)
    out["ema_logp"] = jnp.asarray(ema_list, dtype=jnp.float32)
    out["q_priv"] = jnp.asarray(q_list, dtype=jnp.float32)
    return out


def test_p_gated_symmetric_dr_zero_bias_and_vr2_cstar_parity() -> None:
    """1. Per-action p-gated symmetric DR exact zero-bias (<1e-6), dense/ragged, cstar & VR-2."""
    # 1a. Exact Jacobian zero-bias identity across asymmetric PPO clip & rare/common p_old
    p_old = jnp.array([0.72, 0.247, 0.030, 0.003], dtype=jnp.float32)
    old_lp = jnp.log(p_old)
    logits = old_lp + jnp.array([0.07, -0.05, 0.09, -0.08], dtype=jnp.float32)  # off-policy!
    a_q = jnp.array([0.12, -0.25, 0.45, -0.80], dtype=jnp.float32)
    p0 = 0.05
    w_q_scalar = jnp.float32(0.85)
    phi = jnp.minimum(jnp.float32(1.0), p_old / jnp.float32(p0))
    assert abs(float(phi[0]) - 1.0) < 1.0e-7
    assert abs(float(phi[2]) - 0.6) < 1.0e-6
    assert abs(float(phi[3]) - 0.06) < 1.0e-6
    w_q_k = w_q_scalar * phi

    def _dr_cv_for_action(z: jax.Array, a_idx: int) -> jax.Array:
        lp = jax.nn.log_softmax(z)
        ratio = jnp.exp(lp - old_lp)
        ratio_c = jnp.clip(ratio, 0.96, 1.06)
        h_q, _ = _eval_ppo_surr(ratio, ratio_c, a_q, dual_clip=3.0)
        return w_q_k[a_idx] * h_q[a_idx] - jnp.sum(p_old * w_q_k * h_q)

    exp_grad = jnp.zeros_like(logits)
    for a_i in range(4):
        g_a = jax.grad(lambda z, idx=a_i: _dr_cv_for_action(z, idx))(logits)
        exp_grad = exp_grad + p_old[a_i] * g_a
    max_bias = float(jnp.max(jnp.abs(exp_grad)))
    assert max_bias < 1.0e-6, f"p-gated symmetric DR bias too large: {max_bias}"

    # 1b. End-to-end actor_minibatch_loss dense vs ragged parity + cstar phi_bk scaling
    cfg = _tiny_actor_cfg(depth=1)
    params = init_model_params(cfg, seed=31)
    batch = _make_actor_batch(b_sz=4, seed=33, lc_vals=[4, 5, 3, 4])
    # Force one rare action with p_old << 0.05 in every row
    p_custom = np.zeros((4, 32), dtype=np.float32)
    p_custom[0, :4] = [0.80, 0.167, 0.030, 0.003]
    p_custom[1, :5] = [0.70, 0.25, 0.03, 0.015, 0.005]
    p_custom[2, :3] = [0.95, 0.045, 0.005]
    p_custom[3, :4] = [0.60, 0.37, 0.025, 0.005]
    valid_m = np.arange(32)[None, :] < np.asarray(batch["legal_counts"])[:, None]
    batch["old_logp"] = jnp.asarray(
        np.where(valid_m, np.log(np.maximum(p_custom, 1.0e-30)), -1.0e30), dtype=jnp.float32
    )
    batch["chosen_local"] = jnp.array([3, 4, 2, 3], dtype=jnp.int32)  # rare actions chosen!

    rl_gated = V72RlConfig(
        dr_control_variate=True,
        adaptive_dr_cstar=True,
        dr_p_gate_p0=0.05,
        clip_lo=0.04,
        clip_hi=0.06,
        dual_clip=3.0,
    )
    rl_ungated = V72RlConfig(
        dr_control_variate=True,
        adaptive_dr_cstar=True,
        dr_p_gate_p0=0.0,
        clip_lo=0.04,
        clip_hi=0.06,
        dual_clip=3.0,
    )
    cstar_in = jnp.array([0.85, 0.85, 0.65, 0.80], dtype=jnp.float32)

    (l_d, aux_d), g_d = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_gated, cstar_cat=cstar_in, **batch),
        has_aux=True,
    )(params)
    rag_batch = _dense_to_ragged(batch)
    (l_r, aux_r), g_r = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_gated, cstar_cat=cstar_in, **rag_batch),
        has_aux=True,
    )(params)
    assert abs(float(l_d - l_r)) < 1.0e-5, f"Dense/ragged loss diff: {abs(float(l_d - l_r))}"
    assert float(jnp.max(jnp.abs(aux_d["cstar_num4"] - aux_r["cstar_num4"]))) < 1.0e-5
    assert float(jnp.max(jnp.abs(aux_d["cstar_den4"] - aux_r["cstar_den4"]))) < 1.0e-5
    g_diff = max(
        float(jnp.max(jnp.abs(gd - gr)))
        for gd, gr in zip(jax.tree.leaves(g_d), jax.tree.leaves(g_r), strict=True)
    )
    assert g_diff < 1.0e-4, f"Dense/ragged grad diff: {g_diff}"

    # Verify cstar_den4 shrinks on rare actions under dr_p_gate_p0=0.05 vs 0.0
    _, aux_un = actor_minibatch_loss(params, cfg, rl_ungated, cstar_cat=cstar_in, **batch)
    assert float(jnp.sum(aux_d["cstar_den4"])) < float(jnp.sum(aux_un["cstar_den4"])) * 0.5

    # 1c. compute_vr2_trace_and_gram dr_phi_ch matches dr_p_gate_p0 identically
    T, B, K_ch = 3, 4, 4
    rng = np.random.default_rng(39)
    adv_raw = jnp.asarray(rng.normal(scale=0.4, size=(T, B)), dtype=jnp.float32)
    seat_tb = jnp.zeros((T, B), dtype=jnp.int32)
    td_tb = jnp.zeros((T, B), dtype=jnp.bool_)
    kd_tb = jnp.zeros((T, B), dtype=jnp.bool_)
    dch_tb = jnp.asarray(rng.normal(scale=0.2, size=(T, B, 4, K_ch)), dtype=jnp.float32)
    w_lag = jnp.zeros((K_ch,), dtype=jnp.float32)
    hero_tb = jnp.ones((T, B), dtype=jnp.bool_)
    lc_tb = jnp.broadcast_to(batch["legal_counts"][None, :], (T, B))
    desc_tb = jnp.broadcast_to(batch["desc_bk"][None, :, :, :], (T, B, 32, 16))
    old_lp_tb = jnp.broadcast_to(batch["old_logp"][None, :, :], (T, B, 32))
    q_tb = jnp.broadcast_to(batch["q_priv"][None, :, :], (T, B, 32))
    ch_tb = jnp.broadcast_to(batch["chosen_local"][None, :], (T, B))

    p_ch_tb = jnp.asarray(
        np.broadcast_to(p_custom[np.arange(4), np.asarray(batch["chosen_local"])][None, :], (T, B))
    )
    phi_ch_tb = jnp.minimum(jnp.float32(1.0), p_ch_tb / jnp.float32(0.05))
    _, xtx_phi, xty_phi, _, _ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=seat_tb,
        term_done_tb=td_tb,
        kyoku_done_tb=kd_tb,
        delta_ch_tb=dch_tb,
        w_lag=w_lag,
        hero_tb=hero_tb,
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_tb,
        ch_local_tb=ch_tb,
        dr_control_variate=True,
        alpha_q=1.0,
        dr_phi_ch=phi_ch_tb,
    )
    _, xtx_p0, xty_p0, _, _ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=seat_tb,
        term_done_tb=td_tb,
        kyoku_done_tb=kd_tb,
        delta_ch_tb=dch_tb,
        w_lag=w_lag,
        hero_tb=hero_tb,
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_tb,
        ch_local_tb=ch_tb,
        dr_control_variate=True,
        alpha_q=1.0,
        dr_p_gate_p0=0.05,
    )
    _, _, xty_un, _, _ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=seat_tb,
        term_done_tb=td_tb,
        kyoku_done_tb=kd_tb,
        delta_ch_tb=dch_tb,
        w_lag=w_lag,
        hero_tb=hero_tb,
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_tb,
        ch_local_tb=ch_tb,
        dr_control_variate=True,
        alpha_q=1.0,
    )
    assert float(jnp.max(jnp.abs(xtx_phi - xtx_p0))) < 1.0e-6
    assert float(jnp.max(jnp.abs(xty_phi - xty_p0))) < 1.0e-6
    assert float(jnp.max(jnp.abs(xty_phi - xty_un))) > 1.0e-4


def test_decoupled_off_policy_ppo_is_mc_and_vtrace_gae() -> None:
    """2. Wave-3 Decoupled Off-Policy PPO IS 20k-sample MC proof + V-trace compute_semimdp_gae."""
    # 2a. 20,000-sample MC test matching Wave-3 Override #1 regime
    p_rare = 0.003
    q_rare = 0.025
    p_old = np.array([1.0 - p_rare, p_rare], dtype=np.float64)
    q_beh = np.array([1.0 - q_rare, q_rare], dtype=np.float64)
    rho_off = np.clip(p_old / q_beh, 0.0, 2.0)  # [1.022564, 0.12]
    p0 = 0.05
    w_q = 0.90 * np.minimum(1.0, p_old / p0)  # [0.90, 0.054]
    r_lo, r_hi = 0.96, 1.06

    def _run_mc(
        a_star_rare: float,
        *,
        q_bias: float,
        sigma: float,
        n_batches: int = 20_000,
        batch_n: int = 50,
        seed: int = 2026,
    ) -> tuple[float, float, float, float]:
        rng = np.random.default_rng(seed)
        # Centered true advantages under p_old: E_{p_old}[A*] = 0
        a_star_0 = -p_rare * a_star_rare / (1.0 - p_rare)
        a_true = np.array([a_star_0, a_star_rare], dtype=np.float64)
        q_hat = np.array([a_star_0, a_star_rare + q_bias], dtype=np.float64)
        v_hat = float(np.dot(p_old, q_hat))
        a_q = q_hat - v_hat

        # Analytical epoch-0 decoupled DR ascent gradient on rare logit z_1:
        # d(-L)/dz_1 = rho_off[a] * (A_eff - w_q[a] * a_q[a]) * (I(a=1) - p_1)
        #            + sum_k p_old[k] * w_q[k] * a_q[k] * (I(k=1) - p_1)
        dr_const = float(
            p_old[0] * w_q[0] * a_q[0] * (-p_rare) + p_old[1] * w_q[1] * a_q[1] * (1.0 - p_rare)
        )
        # Vectorized 20,000 batches of size batch_n sampled from q_beh
        is_rare = rng.random((n_batches, batch_n)) < q_rare
        noise = rng.normal(0.0, sigma, size=(n_batches, batch_n))
        a_idx = is_rare.astype(np.int32)
        adv_sample = a_true[a_idx] + noise
        score_1 = np.where(is_rare, 1.0 - p_rare, -p_rare)
        # Decoupled Off-Policy PPO IS (r_ppo == 1.0 at epoch 0 -> unclipped!)
        g_dec_samples = rho_off[a_idx] * (adv_sample - w_q[a_idx] * a_q[a_idx]) * score_1 + dr_const
        g_batch = np.mean(g_dec_samples, axis=-1)

        # Contrast: buggy naive h_DAPO(r_beh, A) at epoch 0 (r_beh[rare] = 0.12 << 0.96 clips A<0!)
        r_beh_s = rho_off[a_idx]
        # Derivative of min(r*A, clip(r, r_lo, r_hi)*A) w.r.t. r is 0 when clipped:
        active_naive = np.where(adv_sample >= 0.0, r_beh_s <= r_hi, r_beh_s >= r_lo).astype(
            np.float64
        )
        g_naive_samples = active_naive * r_beh_s * adv_sample * score_1
        mean_naive = float(np.mean(g_naive_samples))

        # Running Adam (beta1=0.90, beta2=0.95) expectation over batch stream
        beta1, beta2, eps = 0.90, 0.95, 1.0e-8
        m, v = 0.0, 0.0
        adam_steps = np.empty(n_batches, dtype=np.float64)
        for i in range(n_batches):
            gi = float(g_batch[i])
            m = beta1 * m + (1.0 - beta1) * gi
            v = beta2 * v + (1.0 - beta2) * gi * gi
            m_hat = m / (1.0 - beta1 ** (i + 1))
            v_hat_t = v / (1.0 - beta2 ** (i + 1))
            adam_steps[i] = m_hat / (math.sqrt(v_hat_t) + eps)

        return (
            float(np.mean(g_batch)),
            float(np.mean(np.sign(g_batch))),
            float(np.mean(adam_steps[100:])),
            mean_naive,
        )

    # Negative-EV rare actions: Decoupled IS stays strictly negative (zero sign-flip!),
    # while naive h_DAPO(pi/q_beh) flips to the WRONG positive sign!
    for a_neg in (-0.15, -0.30):
        mean_g, e_sign, e_adam, mean_naive = _run_mc(a_neg, q_bias=-0.10, sigma=0.35, seed=2026)
        exact_true = p_rare * a_neg * (1.0 - p_rare)
        assert mean_g < 0.0, f"Sign flip on A*={a_neg}: mean_g={mean_g}"
        assert abs(mean_g - exact_true) < 1.0e-4, (
            f"Biased mean_g={mean_g:.6f} vs exact={exact_true:.6f}"
        )
        assert e_sign < 0.0, f"E[sign] flipped on A*={a_neg}: {e_sign}"
        assert e_adam < 0.0, f"E[Adam] flipped on A*={a_neg}: {e_adam}"
        assert mean_naive > 0.0, (
            f"Sanity check: naive h_DAPO(pi/q_beh) should flip sign: {mean_naive}"
        )

    # Positive-EV rare action with pessimistic critic bias: BOTH E[sign] and E[Adam] strictly > 0!
    mean_pos, e_sign_pos, e_adam_pos, _ = _run_mc(+0.08, q_bias=-0.55, sigma=0.80, seed=2027)
    assert mean_pos > 0.0, f"Expected positive mean_g for A*=+0.08, got {mean_pos}"
    assert e_sign_pos > 0.0, f"Expected positive E[sign] for A*=+0.08, got {e_sign_pos}"
    assert e_adam_pos > 0.0, f"Expected positive E[Adam] for A*=+0.08, got {e_adam_pos}"

    # 2b. Exact epoch-0 unbiasedness: FP32 logit-space (<1e-6) + actor_minibatch_loss BF16 + ragged
    p0_vec = jnp.array([0.70, 0.297, 0.003], dtype=jnp.float32)
    qbeh_vec = jnp.array([0.685, 0.290, 0.025], dtype=jnp.float32)
    old_lp_vec = jnp.log(p0_vec)
    rho_vec = jnp.clip(p0_vec / qbeh_vec, 0.0, 2.0)
    phi_vec = jnp.minimum(jnp.float32(1.0), p0_vec / jnp.float32(0.05))
    wq_vec = jnp.float32(0.85) * phi_vec
    adv_vec = jnp.array([0.25, -0.40, -0.30], dtype=jnp.float32)
    aq_vec = jnp.array([0.10, -0.15, -0.60], dtype=jnp.float32)

    def _pg_logit_loss(z: jax.Array, a_idx: int, rho_s: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z)
        rat = jnp.exp(lp - old_lp_vec)
        rat_c = jnp.clip(rat, 0.96, 1.06)
        h_q, _ = _eval_ppo_surr(rat, rat_c, aq_vec, dual_clip=3.0)
        h_dapo, _ = _eval_ppo_surr(rat[a_idx], rat_c[a_idx], adv_vec[a_idx], dual_clip=3.0)
        return -rho_s * h_dapo + rho_s * wq_vec[a_idx] * h_q[a_idx] - jnp.sum(p0_vec * wq_vec * h_q)

    g_on_fp32 = jnp.zeros_like(old_lp_vec)
    g_of_fp32 = jnp.zeros_like(old_lp_vec)
    for a_i in range(3):
        g_on_fp32 = g_on_fp32 + p0_vec[a_i] * jax.grad(
            lambda z, idx=a_i: _pg_logit_loss(z, idx, jnp.float32(1.0))
        )(old_lp_vec)
        g_of_fp32 = g_of_fp32 + qbeh_vec[a_i] * jax.grad(
            lambda z, idx=a_i: _pg_logit_loss(z, idx, rho_vec[idx])
        )(old_lp_vec)
    assert float(jnp.max(jnp.abs(g_on_fp32 - g_of_fp32))) < 1.0e-6

    cfg = _tiny_actor_cfg(depth=1)
    params = init_model_params(cfg, seed=41)
    batch = _make_actor_batch(b_sz=2, seed=43, lc_vals=[3, 3])
    from hydra3_tpu.model import forward_model

    out0 = forward_model(
        params,
        cfg,
        batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out0.action_logits is not None
    valid_bk = jnp.arange(32)[None, :] < batch["legal_counts"][:, None]
    lp0 = jnp.where(
        valid_bk,
        jax.nn.log_softmax(jnp.where(valid_bk, out0.action_logits, -1.0e30), axis=-1),
        -1.0e30,
    )
    p0_bk = jnp.where(valid_bk, jnp.exp(lp0), 0.0)
    unif3 = jnp.where(valid_bk, jnp.float32(1.0 / 3.0), jnp.float32(0.0))
    q_beh_bk = 0.8 * p0_bk + 0.2 * unif3
    batch["old_logp"] = lp0
    batch["ema_logp"] = lp0
    rl_off_is = V72RlConfig(
        dr_control_variate=True,
        dr_p_gate_p0=0.05,
        clip_lo=0.04,
        clip_hi=0.06,
        dual_clip=3.0,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        kl_ema_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
    )
    adv_table = jnp.array([[0.25, -0.40, 0.15], [-0.30, 0.50, -0.20]], dtype=jnp.float32)

    # Exact FP32 loss expectation & BF16 parameter-grad expectation match on row 0
    b0 = {
        k: (v[0:1] if isinstance(v, jax.Array) and v.ndim >= 1 and v.shape[0] == 2 else v)
        for k, v in batch.items()
    }
    q0 = q_beh_bk[0:1]
    l_on_exp = 0.0
    l_of_exp = 0.0
    g_onpol_exp = jax.tree.map(jnp.zeros_like, params)
    g_offis_exp = jax.tree.map(jnp.zeros_like, params)
    for a_i in range(3):
        b_r = dict(b0)
        b_r["chosen_local"] = jnp.array([a_i], dtype=jnp.int32)
        b_r["adv_td"] = adv_table[0:1, a_i]
        l_on, g_on = jax.value_and_grad(
            lambda p, br=b_r: actor_minibatch_loss(p, cfg, rl_off_is, **br)[0]
        )(params)
        l_of, g_of = jax.value_and_grad(
            lambda p, br=b_r: actor_minibatch_loss(p, cfg, rl_off_is, q_beh_bk=q0, **br)[0]
        )(params)
        w_on = float(p0_bk[0, a_i])
        w_of = float(q_beh_bk[0, a_i])
        l_on_exp += w_on * float(l_on)
        l_of_exp += w_of * float(l_of)
        g_onpol_exp = jax.tree.map(lambda acc, g, w=w_on: acc + w * g, g_onpol_exp, g_on)
        g_offis_exp = jax.tree.map(lambda acc, g, w=w_of: acc + w * g, g_offis_exp, g_of)

    assert abs(l_on_exp - l_of_exp) < 1.0e-6, (
        f"FP32 expected loss mismatch: {l_on_exp} vs {l_of_exp}"
    )
    g_on_norm = math.sqrt(sum(float(jnp.sum(g * g)) for g in jax.tree.leaves(g_onpol_exp)))
    g_diff_norm = math.sqrt(
        sum(
            float(jnp.sum((a - b) * (a - b)))
            for a, b in zip(jax.tree.leaves(g_onpol_exp), jax.tree.leaves(g_offis_exp), strict=True)
        )
    )
    assert g_diff_norm / max(g_on_norm, 1.0e-12) < 1.0e-2, (
        f"BF16 param-grad relative mismatch: {g_diff_norm / max(g_on_norm, 1e-12)}"
    )

    # Dense vs ragged parity with q_beh_bk active
    l_q_dense, _ = actor_minibatch_loss(params, cfg, rl_off_is, q_beh_bk=q_beh_bk, **batch)
    rag_b = _dense_to_ragged(batch)
    q_beh_rag = jnp.concatenate([q_beh_bk[0, :3], q_beh_bk[1, :3]], axis=0)
    l_q_rag, _ = actor_minibatch_loss(params, cfg, rl_off_is, q_beh_bk=q_beh_rag, **rag_b)
    assert abs(float(l_q_dense - l_q_rag)) < 1.0e-5

    # 2c. V-trace compute_semimdp_gae trace-cutting check
    T, B = 4, 3
    u4 = payoff_vector("arena")
    seat = jnp.zeros((T, B), dtype=jnp.int32)  # seat 0 acts every step
    rew4 = jnp.zeros((T, B, 4), dtype=jnp.float32).at[2, :, 0].set(1.0)  # +1.0 shock at t=2
    ds4 = jnp.zeros((T, B, 4), dtype=jnp.float32)
    td = jnp.zeros((T, B), dtype=jnp.bool_)
    kd = jnp.zeros((T, B), dtype=jnp.bool_)
    trk = jnp.zeros((T, B, 4), dtype=jnp.int32)
    v_exp = jnp.array(
        [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.3, 0.3, 0.3], [0.4, 0.4, 0.4]], dtype=jnp.float32
    )
    q_ch = v_exp + jnp.float32(0.05)
    boot_rp = jnp.full((B, 4, 4), 0.25, dtype=jnp.float32)
    boot_v = jnp.zeros((B, 4), dtype=jnp.float32)

    gae_none = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew4,
        ds4_pts=ds4,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.9,
        gae_lambda_critic=1.0,
        use_q_boost=True,
        boot_v_exp_abs=boot_v,
    )
    # q_beh_is_ratio == 1.0 everywhere => bit-exact match to None
    gae_ones = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew4,
        ds4_pts=ds4,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.9,
        gae_lambda_critic=1.0,
        use_q_boost=True,
        boot_v_exp_abs=boot_v,
        q_beh_is_ratio=jnp.ones((T, B), dtype=jnp.float32),
    )
    assert float(jnp.max(jnp.abs(gae_none.adv_td - gae_ones.adv_td))) == 0.0
    assert float(jnp.max(jnp.abs(gae_none.returns - gae_ones.returns))) == 0.0

    # Lane 0: c_2 = 0.0 (cuts t=2 shock completely at t=1); Lane 1: c_2 = 0.25; Lane 2: c_2 = 2.5 (capped at 1.0)
    is_rat = jnp.ones((T, B), dtype=jnp.float32)
    is_rat = is_rat.at[2, 0].set(0.0).at[2, 1].set(0.25).at[2, 2].set(2.5)
    gae_cut = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew4,
        ds4_pts=ds4,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.9,
        gae_lambda_critic=1.0,
        use_q_boost=True,
        boot_v_exp_abs=boot_v,
        q_beh_is_ratio=is_rat,
    )
    # At t=1, lane 0 (c_2=0.0) has exact 1-step advantage v_exp[2]-v_exp[1] and return v_exp[2]
    assert abs(float(gae_cut.adv_td[1, 0]) - (0.3 - 0.2)) < 1.0e-6
    assert abs(float(gae_cut.returns[1, 0]) - 0.3) < 1.0e-6
    # Lane 2 (c_2=2.5 clipped to 1.0) matches gae_none identically
    assert float(jnp.max(jnp.abs(gae_cut.adv_td[:, 2] - gae_none.adv_td[:, 2]))) < 1.0e-6
    assert float(jnp.max(jnp.abs(gae_cut.returns[:, 2] - gae_none.returns[:, 2]))) < 1.0e-6
    # Lane 1 (c_2=0.25) linearly interpolates 0.25 of the future trace between lane 0 and lane 2
    expected_adv_11 = float(gae_cut.adv_td[1, 0]) + 0.25 * float(
        gae_cut.adv_td[1, 2] - gae_cut.adv_td[1, 0]
    )
    assert abs(float(gae_cut.adv_td[1, 1]) - expected_adv_11) < 1.0e-6


def test_one_sided_yaku_gated_kl_riichi_dama() -> None:
    """3. Algo-BUG-2 one-sided yaku-gated kl_riichi_dama (dense, ragged & actor_minibatch_loss)."""
    # 4 states:
    # 0: dama_yaku_live=0.0 (zero-yaku tenpai, p_d < 0.15) -> 0.0 loss, 0.0 grad!
    # 1: dama_yaku_live=1.0, p_d >= 0.15 (p_d ~= 0.50) -> 0.0 loss, 0.0 grad (zero restoring pull!)
    # 2: dama_yaku_live=1.0, p_d < 0.15 (p_d ~= 0.018) -> positive loss, pulls Dama UP, Riichi DOWN!
    # 3: has_win=True, dama_yaku_live=1.0, p_d < 0.15 -> 0.0 loss, 0.0 grad!
    desc = np.full((4, 32, 16), -1, dtype=np.int8)
    lc = np.array([4, 4, 4, 5], dtype=np.int32)
    for b in range(4):
        desc[b, 0, [1, 3, 6]] = [3, 5, 1]  # Riichi(face=5)
        desc[b, 1, [1, 3, 6]] = [1, 5, 0]  # Dama(face=5)
        desc[b, 2, [1, 3, 6]] = [1, 12, 0]  # Junk fold(face=12)
        desc[b, 3, [1, 3, 6]] = [7, 20, 0]  # Ankan(face=20)
    desc[3, 4, [1, 3, 6]] = [10, 5, 0]  # Tsumo win

    z = (
        jnp.zeros((4, 32), dtype=jnp.float32)
        .at[0, 0]
        .set(3.0)
        .at[0, 1]
        .set(-1.0)  # p_d = sigmoid(-4) ~= 0.018
        .at[1, 0]
        .set(0.0)
        .at[1, 1]
        .set(0.0)  # p_d = 0.50 >= 0.15
        .at[2, 0]
        .set(3.0)
        .at[2, 1]
        .set(-1.0)  # p_d = sigmoid(-4) ~= 0.018 < 0.15
        .at[3, 0]
        .set(3.0)
        .at[3, 1]
        .set(-1.0)  # has_win=True
    )
    yaku34 = (
        jnp.zeros((4, 34), dtype=jnp.float32).at[1, 5].set(1.0).at[2, 5].set(1.0).at[3, 5].set(1.0)
    )
    valid = jnp.arange(32, dtype=jnp.int32)[None, :] < jnp.asarray(lc)[:, None]
    desc_j = jnp.asarray(desc)
    kind = desc_j[:, :, 1].astype(jnp.int32)
    face = desc_j[:, :, 3].astype(jnp.int32)
    decl = desc_j[:, :, 6].astype(jnp.int32)
    has_win = jnp.any(valid & ((kind == 9) | (kind == 10)), axis=-1)

    p_t = 0.15
    loss_d, act_d = _conditional_riichi_dama_fkl_dense(
        z, valid, kind, face, decl, has_win, p_t, dama_yaku_live_34=yaku34, one_sided=True
    )
    g_d = jax.grad(
        lambda zz: jnp.sum(
            _conditional_riichi_dama_fkl_dense(
                zz, valid, kind, face, decl, has_win, p_t, dama_yaku_live_34=yaku34, one_sided=True
            )[0]
        )
    )(z)

    # Row 0 (zero-yaku): inactive, 0.0 loss, 0.0 grad
    assert not bool(act_d[0])
    assert float(loss_d[0]) == 0.0
    assert float(jnp.max(jnp.abs(g_d[0]))) == 0.0
    # Row 1 (yaku-live, p_d=0.50 >= 0.15): active, 0.0 loss, 0.0 grad (no pull back to Riichi!)
    assert bool(act_d[1])
    assert float(loss_d[1]) == 0.0
    assert float(jnp.max(jnp.abs(g_d[1]))) == 0.0
    # Row 2 (yaku-live, p_d < 0.15): positive loss, Dama grad < 0, Riichi grad > 0, junk/ankan == 0
    assert bool(act_d[2])
    expected_l2 = math.log(p_t) - float(jax.nn.log_sigmoid(jnp.float32(-4.0)))
    assert abs(float(loss_d[2]) - expected_l2) < 1.0e-5
    assert float(g_d[2, 1]) < 0.0, f"Expected Dama logit pull UP (grad < 0), got {g_d[2, 1]}"
    assert float(g_d[2, 0]) > 0.0, f"Expected Riichi logit pull DOWN (grad > 0), got {g_d[2, 0]}"
    assert abs(float(g_d[2, 0] + g_d[2, 1])) < 1.0e-6
    assert float(g_d[2, 2]) == 0.0 and float(g_d[2, 3]) == 0.0
    # Row 3 (has_win): inactive, 0.0 loss, 0.0 grad
    assert not bool(act_d[3])
    assert float(loss_d[3]) == 0.0
    assert float(jnp.max(jnp.abs(g_d[3]))) == 0.0

    # Dense vs ragged exact parity
    g_rag_l, desc_rag_l, z_rag_l = [], [], []
    for b in range(4):
        for k in range(int(lc[b])):
            g_rag_l.append(b)
            desc_rag_l.append(desc[b, k])
            z_rag_l.append(float(z[b, k]))
    g_rag = jnp.asarray(g_rag_l, dtype=jnp.int32)
    z_rag = jnp.asarray(z_rag_l, dtype=jnp.float32)
    desc_rag = jnp.asarray(np.stack(desc_rag_l, axis=0), dtype=jnp.int8)
    valid_rag = jnp.ones((len(g_rag_l),), dtype=jnp.bool_)
    loss_r, act_r = _conditional_riichi_dama_fkl_ragged(
        z_rag,
        valid_rag,
        g_rag,
        g_rag,
        desc_rag,
        has_win,
        4,
        p_t,
        dama_yaku_live_34=yaku34,
        one_sided=True,
    )
    assert bool(jnp.array_equal(act_d, act_r))
    assert float(jnp.max(jnp.abs(loss_d - loss_r))) < 1.0e-6

    # End-to-end actor_minibatch_loss wiring with uint16-packed tokens_bf16 col 112
    cfg = _tiny_actor_cfg(depth=1)
    params = init_model_params(cfg, seed=51)
    batch = _make_actor_batch(b_sz=4, seed=53, lc_vals=lc.tolist(), as_u16=False)
    tok_np = np.array(batch["tokens_bf16"].astype(jnp.float32), copy=True)
    tok_np[:, 0:34, 112] = 0.0  # all zero-yaku -> kl_riichi_dama must be exact 0.0!
    batch["tokens_bf16"] = _f32_to_bf16_u16(tok_np)
    batch["desc_bk"] = desc_j
    rl_rd_os = V72RlConfig(
        kl_riichi_dama_beta=0.05,
        p_dama_target=0.15,
        kl_riichi_dama_one_sided=True,
    )
    _, aux_zero_yaku = actor_minibatch_loss(params, cfg, rl_rd_os, **batch)
    assert float(aux_zero_yaku["kl_riichi_dama"]) == 0.0


def test_reading_target_and_privq_tql_losses() -> None:
    """4. reading_target_aux_loss & privq_tql_attn_entropy_loss (standalone + model wiring)."""
    rng = np.random.default_rng(61)
    B = 4
    opp_out = jnp.asarray(rng.normal(scale=0.5, size=(B, 3, 8)), dtype=jnp.float32)
    tile_out = jnp.asarray(rng.normal(scale=0.5, size=(B, 34, 3)), dtype=jnp.float32)
    priv_np = np.zeros((B, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32)
    priv_np[:, 35:38, 0] = rng.integers(0, 7, size=(B, 3)) / 7.0  # shanten / 7
    priv_np[:, 35:38, 2] = (rng.random((B, 3)) > 0.6).astype(np.float32)  # tenpai
    priv_np[:, 35:38, 10] = (rng.random((B, 3)) > 0.8).astype(np.float32)  # dama tenpai
    priv_np[:, 35:38, 11] = rng.uniform(0.0, 0.75, size=(B, 3))  # opp dora
    priv_np[:, 35:38, 12] = rng.uniform(0.0, 0.5, size=(B, 3))  # opp live waits
    priv_np[:, 0:34, 11] = (rng.random((B, 34)) > 0.85).astype(np.float32)  # danger mask
    priv_np[:, 0:34, 12] = priv_np[:, 0:34, 11] * rng.uniform(0.125, 0.75, size=(B, 34))
    priv_np[:, 0:34, 13] = (rng.random((B, 34)) > 0.9).astype(np.float32)  # any rii wait
    priv_np[:, 0:34, 14] = (rng.random((B, 34)) > 0.92).astype(np.float32)  # any dama wait
    priv_bf16 = jnp.asarray(priv_np, dtype=jnp.bfloat16)
    priv_u16 = _f32_to_bf16_u16(priv_np)
    hero_mask = jnp.array([True, False, True, False], dtype=jnp.bool_)

    (l_bf, aux_bf), (g_opp, g_tile) = jax.value_and_grad(
        lambda o, t: reading_target_aux_loss(o, t, priv_bf16, hero_mask),
        argnums=(0, 1),
        has_aux=True,
    )(opp_out, tile_out)
    l_u16, _ = reading_target_aux_loss(opp_out, tile_out, priv_u16, hero_mask)
    assert math.isfinite(float(l_bf)) and float(l_bf) > 0.0
    assert abs(float(l_bf - l_u16)) < 1.0e-6, "bf16 vs u16 bitcast parity mismatch"
    for k in ("loss_reading", "reading_tenpai_bce", "reading_shanten_ce", "reading_dpts_huber"):
        assert k in aux_bf and math.isfinite(float(aux_bf[k]))
    assert bool(jnp.all(jnp.isfinite(g_opp))) and bool(jnp.all(jnp.isfinite(g_tile)))
    # Non-hero rows 1 & 3 must have EXACT 0.0 gradient!
    assert float(jnp.max(jnp.abs(g_opp[1]))) == 0.0 and float(jnp.max(jnp.abs(g_opp[3]))) == 0.0
    assert float(jnp.max(jnp.abs(g_tile[1]))) == 0.0 and float(jnp.max(jnp.abs(g_tile[3]))) == 0.0
    # Hero rows 0 & 2 must have non-zero gradients
    assert float(jnp.max(jnp.abs(g_opp[0]))) > 0.0 and float(jnp.max(jnp.abs(g_tile[0]))) > 0.0

    # All-False hero mask => exact 0.0 loss & 0.0 grad
    zero_mask = jnp.zeros((B,), dtype=jnp.bool_)
    (l_z, _), (gz_opp, gz_tile) = jax.value_and_grad(
        lambda o, t: reading_target_aux_loss(o, t, priv_bf16, zero_mask),
        argnums=(0, 1),
        has_aux=True,
    )(opp_out, tile_out)
    assert float(l_z) == 0.0
    assert float(jnp.max(jnp.abs(gz_opp))) == 0.0 and float(jnp.max(jnp.abs(gz_tile))) == 0.0

    # Verify 4x danger weighting on tile_dpts_out[:, :, 0]
    priv_w_test = np.zeros((1, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32)
    priv_w_test[0, 0, 11] = 1.0  # tile 0 danger (4x)
    priv_w_test[0, 1, 11] = 0.0  # tile 1 safe (1x)
    tile_w_in = jnp.zeros((1, 34, 3), dtype=jnp.float32).at[0, 0, 0].set(0.1).at[0, 1, 0].set(0.1)
    g_w_tile = jax.grad(
        lambda t: reading_target_aux_loss(
            jnp.zeros((1, 3, 8), dtype=jnp.float32),
            t,
            jnp.asarray(priv_w_test, dtype=jnp.bfloat16),
            jnp.ones((1,), dtype=jnp.bool_),
        )[0]
    )(tile_w_in)
    assert abs(float(g_w_tile[0, 0, 0]) / float(g_w_tile[0, 1, 0]) - 4.0) < 1.0e-5

    # End-to-end actor_minibatch_loss wiring with real Track A ensure_reading_head_params
    a_cfg = _tiny_actor_cfg(depth=1)
    a_params = ensure_reading_head_params(init_model_params(a_cfg, seed=67), a_cfg)
    a_batch = _make_actor_batch(b_sz=B, seed=69)
    rl_read = V72RlConfig(reading_target_weight=0.10)
    (l_read_tot, aux_read), g_read = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p, a_cfg, rl_read, tokens_priv_extra_bf16=priv_u16, **a_batch
        ),
        has_aux=True,
    )(a_params)
    assert math.isfinite(float(l_read_tot))
    assert "loss_reading" in aux_read and float(aux_read["loss_reading"]) > 0.0
    for rk in (
        "reading.w_opp_seat",
        "reading.b_opp_seat",
        "reading.w_tile_dpts",
        "reading.b_tile_dpts",
    ):
        assert bool(jnp.all(jnp.isfinite(g_read[rk])))
        assert float(jnp.max(jnp.abs(g_read[rk]))) > 0.0, f"Zero grad on {rk}"

    # 4b. privq_tql_attn_entropy_loss standalone + end-to-end privq_minibatch_loss wiring
    ent_above = jnp.array([0.20, 0.30, 0.45, 0.55, 0.60, 0.70], dtype=jnp.float32)
    (l_ab, aux_ab), g_ab = jax.value_and_grad(
        lambda e: privq_tql_attn_entropy_loss(e, target=0.45, start_layer=2), has_aux=True
    )(ent_above)
    assert float(l_ab) == 0.0 and float(jnp.max(jnp.abs(g_ab))) == 0.0
    for i in range(6):
        assert f"privq_attn_ent_l{i}" in aux_ab
    assert "loss_privq_tql_ent" in aux_ab

    ent_low = jnp.array([0.20, 0.30, 0.50, 0.35, 0.30, 0.45], dtype=jnp.float32)
    (l_lo, _), g_lo = jax.value_and_grad(
        lambda e: privq_tql_attn_entropy_loss(e, target=0.45, start_layer=2), has_aux=True
    )(ent_low)
    expected_tql = (0.0 + 0.10**2 + 0.15**2 + 0.0) / 4.0
    assert abs(float(l_lo) - expected_tql) < 1.0e-6
    assert float(g_lo[0]) == 0.0 and float(g_lo[1]) == 0.0 and float(g_lo[2]) == 0.0
    assert float(g_lo[3]) < 0.0 and float(g_lo[4]) < 0.0

    # End-to-end privq_minibatch_loss wiring with Track A privq_tql_attn_entropy_probe
    q_cfg = _tiny_privq_cfg(depth=3)
    q_params = init_model_params(q_cfg, seed=71)
    tok_pub = a_batch["tokens_bf16"]
    ev_u32 = a_batch["events_u32"]
    ev_len = a_batch["event_lens"]
    ch_desc = a_batch["desc_bk"][:, 0, :]
    u4 = payoff_vector("arena")
    # Use target=0.999 so L2 entropy is guaranteed < target for non-zero gradient check
    rl_tql = V72RlConfig(privq_tql_attn_ent_beta=0.5, privq_tql_attn_ent_target=0.999)
    tql_sub = (tok_pub[:2], priv_u16[:2], ev_u32[:2], ev_len[:2])
    (l_q, aux_q), g_q = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_tql,
            tokens_priv_bf16=tok_pub,
            tokens_priv_extra_bf16=priv_bf16,
            events_u32=ev_u32,
            event_lens=ev_len,
            chosen_desc_i8=ch_desc,
            returns=jnp.zeros((B,), dtype=jnp.float32),
            rank4_soft_tgt=jnp.full((B, 4, 4), 0.25, dtype=jnp.float32),
            hlgauss_tgt=jnp.zeros((B,), dtype=jnp.float32),
            hlgauss_mask=jnp.ones((B,), dtype=jnp.float32),
            u4=u4,
            tql_sub_batch=tql_sub,
        ),
        has_aux=True,
    )(q_params)
    assert math.isfinite(float(l_q))
    assert float(aux_q["loss_privq_tql_ent"]) > 0.0
    assert "privq_attn_ent_l0" in aux_q and "privq_attn_ent_l2" in aux_q
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(g_q))


def test_opd_buffer_loss_and_opd_p0_p1_fixes() -> None:
    """5. opd_buffer_minibatch_loss + OPD-P0-6, OPD-P1-6, OPD-P1-7, OPD-P1-9 fixes."""
    cfg = _tiny_actor_cfg(depth=1)
    params = init_model_params(cfg, seed=81)
    B = 6
    batch = _make_actor_batch(b_sz=B, seed=83, lc_vals=[4, 5, 3, 4, 4, 4], as_u16=True)

    # Get live actor logits to construct exact drift / retention / override tests
    from hydra3_tpu.model import forward_model

    out0 = forward_model(
        params,
        cfg,
        batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out0.action_logits is not None
    cur_logits = out0.action_logits.astype(jnp.float32)
    lc = batch["legal_counts"]
    valid_bk = jnp.arange(32)[None, :] < lc[:, None]
    cur_t1 = jnp.argmax(jnp.where(valid_bk, cur_logits, -1.0e30), axis=-1)

    # Construct sigma_star:
    # rows 0, 1: overrides (row 0 matches cur_t1 -> retained; row 1 shifts to (cur_t1+1)%lc -> unretained)
    # rows 2, 3, 4: non-override anchors
    # row 5: invalid padded row (valid_row_mask=False)
    sig_np = np.zeros((B, 32), dtype=np.float32)
    for b in range(B):
        k_n = int(lc[b])
        t1 = int(cur_t1[b])
        tgt = t1 if b == 0 else ((t1 + 1) % k_n)
        sig_np[b, :k_n] = 0.05 / max(k_n - 1, 1)
        sig_np[b, tgt] = 0.95
    sigma_star = jnp.asarray(sig_np, dtype=jnp.float32)
    q_comp = jnp.where(valid_bk, sigma_star * 0.5, 0.0)
    ov_mask = jnp.array([True, True, False, False, False, True], dtype=jnp.bool_)
    dq_gain = jnp.array([0.02, 0.06, 0.0, 0.0, 0.0, 0.10], dtype=jnp.float32)
    gamma_p = jnp.array([1.0, 0.8, 1.0, 0.5, 1.0, 1.0], dtype=jnp.float32)
    valid_rows = jnp.array([True, True, True, True, True, False], dtype=jnp.bool_)

    rl_buf = V72RlConfig(opd_buffer_anchor_weight=0.35, opd_skew_alpha=0.10)
    # 5a. Zero KL drift when old_logits == cur_logits; exact 0.5 override retention (row 0 vs row 1)
    (l_buf, aux_buf), g_buf = jax.value_and_grad(
        lambda p: opd_buffer_minibatch_loss(
            p,
            cfg,
            rl_buf,
            tok_pub_u16=batch["tokens_bf16"],
            events_u32=batch["events_u32"],
            event_lens=batch["event_lens"],
            desc_bk=batch["desc_bk"],
            legal_counts=lc,
            sigma_star=sigma_star,
            q_completed=q_comp,
            old_logits=cur_logits,
            override_mask=ov_mask,
            dq_gain=dq_gain,
            gamma_purif=gamma_p,
            valid_row_mask=valid_rows,
        ),
        has_aux=True,
    )(params)
    assert math.isfinite(float(l_buf)) and float(l_buf) > 0.0
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(g_buf))
    assert float(aux_buf["opd_buf_kl_drift"]) < 1.0e-6
    assert abs(float(aux_buf["opd_buf_ov_retention"]) - 0.5) < 1.0e-6
    assert abs(float(aux_buf["opd_buf_active_rows"]) - 5.0) < 1.0e-6
    assert float(aux_buf["opd_buf_g_sq"]) > 0.0

    # Perturbed old_logits => strictly positive opd_buf_kl_drift
    old_shifted = cur_logits.at[:, 0].add(1.5)
    _, aux_drift = opd_buffer_minibatch_loss(
        params,
        cfg,
        rl_buf,
        tok_pub_u16=batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=lc,
        sigma_star=sigma_star,
        q_completed=q_comp,
        old_logits=old_shifted,
        override_mask=ov_mask,
        dq_gain=dq_gain,
        gamma_purif=gamma_p,
        valid_row_mask=valid_rows,
    )
    assert float(aux_drift["opd_buf_kl_drift"]) > 0.05

    # EV-gain scaling check on pure override batch: dq_gain 0.02 (w=1.0) vs 0.06 (w=3.0) => exact 3x!
    ov_only = jnp.ones((B,), dtype=jnp.bool_)
    l_ev1, aux_ev1 = opd_buffer_minibatch_loss(
        params,
        cfg,
        rl_buf,
        tok_pub_u16=batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=lc,
        sigma_star=sigma_star,
        q_completed=q_comp,
        old_logits=cur_logits,
        override_mask=ov_only,
        dq_gain=jnp.full((B,), 0.02, dtype=jnp.float32),
        gamma_purif=jnp.ones((B,), dtype=jnp.float32),
        valid_row_mask=valid_rows,
    )
    l_ev3, aux_ev3 = opd_buffer_minibatch_loss(
        params,
        cfg,
        rl_buf,
        tok_pub_u16=batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=lc,
        sigma_star=sigma_star,
        q_completed=q_comp,
        old_logits=cur_logits,
        override_mask=ov_only,
        dq_gain=jnp.full((B,), 0.06, dtype=jnp.float32),
        gamma_purif=jnp.ones((B,), dtype=jnp.float32),
        valid_row_mask=valid_rows,
    )
    assert abs(float(l_ev3) / float(l_ev1) - 3.0) < 1.0e-5
    assert abs(float(aux_ev3["opd_buf_g_sq"]) / float(aux_ev1["opd_buf_g_sq"]) - 9.0) < 1.0e-4

    # Anchor weight check on pure anchor batch: anchor_weight 0.35 vs 0.70 => exact 2x!
    anc_only = jnp.zeros((B,), dtype=jnp.bool_)
    l_anc1, _ = opd_buffer_minibatch_loss(
        params,
        cfg,
        V72RlConfig(opd_buffer_anchor_weight=0.35),
        tok_pub_u16=batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=lc,
        sigma_star=sigma_star,
        q_completed=q_comp,
        old_logits=cur_logits,
        override_mask=anc_only,
        dq_gain=jnp.zeros((B,), dtype=jnp.float32),
        gamma_purif=jnp.ones((B,), dtype=jnp.float32),
        valid_row_mask=valid_rows,
    )
    l_anc2, _ = opd_buffer_minibatch_loss(
        params,
        cfg,
        V72RlConfig(opd_buffer_anchor_weight=0.70),
        tok_pub_u16=batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=lc,
        sigma_star=sigma_star,
        q_completed=q_comp,
        old_logits=cur_logits,
        override_mask=anc_only,
        dq_gain=jnp.zeros((B,), dtype=jnp.float32),
        gamma_purif=jnp.ones((B,), dtype=jnp.float32),
        valid_row_mask=valid_rows,
    )
    assert abs(float(l_anc2) / float(l_anc1) - 2.0) < 1.0e-5

    # 5b. OPD-P1-6 (kl_ema masking), OPD-P1-7 (opd_g_opd_sq / opd_g_pg_sq), OPD-P0-6 (q_completed),
    #     OPD-P1-9 (100% override routing to EV-weighted ST-FKL even when q_at_tgt >= 0.15)
    b_opd = _make_actor_batch(b_sz=4, seed=91, lc_vals=[4, 4, 4, 4])
    # Set prior best = slot 0, target override = slot 1 (with moderate prior prob ~0.30 >= 0.15!)
    lp_mod = jnp.where(
        jnp.arange(32)[None, :] < 4,
        jnp.log(jnp.array([0.45, 0.30, 0.15, 0.10] + [1.0e-30] * 28, dtype=jnp.float32))[None, :],
        -1.0e30,
    )
    b_opd["old_logp"] = lp_mod
    b_opd["chosen_local"] = jnp.array([1, 1, 0, 0], dtype=jnp.int32)
    b_opd["adv_td"] = jnp.array([0.40, 0.20, -0.35, -0.15], dtype=jnp.float32)
    # 1-ply rollout q_priv is INVERTED (slot 1 < slot 0), while search q_completed is POSITIVE (slot 1 > slot 0)
    q_1ply = jnp.zeros((4, 32), dtype=jnp.float32).at[:, 0].set(0.5).at[:, 1].set(0.1)
    q_search = (
        jnp.zeros((4, 32), dtype=jnp.float32)
        .at[:, 0]
        .set(0.1)
        .at[:, 1]
        .set(jnp.array([0.50, 0.30, 0.45, 0.25], dtype=jnp.float32))
    )
    b_opd["q_priv"] = q_1ply
    sig_opd = jnp.zeros((4, 32), dtype=jnp.float32).at[:, 0].set(0.15).at[:, 1].set(0.85)
    hard_all = jnp.ones((4,), dtype=jnp.bool_)

    # OPD-P1-6: with opd_lambda=1.0 on all hard rows, changing ema_logp MUST produce 0.0 loss diff!
    rl_p16 = V72RlConfig(opd_mode="1ply", opd_lambda=1.0, kl_ema_beta=0.25, kl_ema_forward=True)
    b_opd_ema2 = dict(b_opd)
    b_opd_ema2["ema_logp"] = jnp.where(
        jnp.arange(32)[None, :] < 4,
        jnp.log(jnp.array([0.05, 0.05, 0.05, 0.85] + [1.0e-30] * 28, dtype=jnp.float32))[None, :],
        -1.0e30,
    )
    l_e1, _ = actor_minibatch_loss(
        params, cfg, rl_p16, opd_sigma_star=sig_opd, opd_hard_mask=hard_all, **b_opd
    )
    l_e2, _ = actor_minibatch_loss(
        params, cfg, rl_p16, opd_sigma_star=sig_opd, opd_hard_mask=hard_all, **b_opd_ema2
    )
    assert abs(float(l_e1 - l_e2)) < 1.0e-6, (
        f"OPD-P1-6 kl_ema leaked on hard rows: {float(l_e1 - l_e2)}"
    )

    # OPD-P0-6 + P1-7 + P1-9
    rl_p09 = V72RlConfig(opd_mode="1ply", opd_lambda=0.70, opd_ts_override_fkl=True)
    _, aux_1ply = actor_minibatch_loss(
        params,
        cfg,
        rl_p09,
        opd_sigma_star=sig_opd,
        opd_hard_mask=hard_all,
        **b_opd,
    )
    _, aux_search = actor_minibatch_loss(
        params,
        cfg,
        rl_p09,
        opd_sigma_star=sig_opd,
        opd_hard_mask=hard_all,
        opd_q_completed_bk=q_search,
        opd_override_mask=hard_all,
        opd_dq_gain=jnp.array([0.04, 0.04, 0.04, 0.04], dtype=jnp.float32),
        opd_gamma_purif=jnp.ones((4,), dtype=jnp.float32),
        **b_opd,
    )
    # OPD-P0-6: cal_sx flips from negative (inverted 1-ply q_priv) to positive (search q_completed)
    assert float(aux_1ply["opd_cal_sx"]) < 0.0
    assert float(aux_search["opd_cal_sx"]) > 0.0
    # OPD-P1-7: exact global RMS sufficient statistics exported & match opd_grad_ratio
    assert "opd_g_opd_sq" in aux_search and "opd_g_pg_sq" in aux_search
    ratio_check = math.sqrt(float(aux_search["opd_g_opd_sq"])) / max(
        math.sqrt(float(aux_search["opd_g_pg_sq"])), 1.0e-12
    )
    assert abs(ratio_check - float(aux_search["opd_grad_ratio"])) < 1.0e-5
    # OPD-P1-9: 100% of SPARTA-accepted overrides routed to ST-FKL regardless of prior prob >= 0.15
    assert abs(float(aux_search["opd_ts_fkl_rate"]) - 1.0) < 1.0e-6


def test_one_sided_kl_riichi_dama_mixed_face_symmetry() -> None:
    """6. Mixed-face symmetry: zero-yaku Riichi(A) gets exact 0.0 grad when yaku Dama(B) exists."""
    # Row 0: face A=5 (zero-yaku: Riichi(5) + Dama(5)), face B=8 (yaku-live: Riichi(8) + Dama(8)),
    #        plus junk fold Discard(12). Only face B may compete; Riichi(5) must get exact 0.0 grad.
    # Row 1: face A=5 (zero-yaku: Riichi(5) + Dama(5)), face B=8 (yaku-live: Dama(8) ONLY, no Riichi(8)).
    #        Must be completely inactive with exact 0.0 loss and 0.0 grad.
    desc = np.full((2, 32, 16), -1, dtype=np.int8)
    lc = np.array([5, 4], dtype=np.int32)
    desc[0, 0, [1, 3, 6]] = [3, 5, 1]  # Riichi(A=5), zero-yaku
    desc[0, 1, [1, 3, 6]] = [1, 5, 0]  # Dama(A=5), zero-yaku
    desc[0, 2, [1, 3, 6]] = [3, 8, 1]  # Riichi(B=8), yaku-live
    desc[0, 3, [1, 3, 6]] = [1, 8, 0]  # Dama(B=8), yaku-live
    desc[0, 4, [1, 3, 6]] = [1, 12, 0]  # Junk fold(12)

    desc[1, 0, [1, 3, 6]] = [3, 5, 1]  # Riichi(A=5), zero-yaku
    desc[1, 1, [1, 3, 6]] = [1, 5, 0]  # Dama(A=5), zero-yaku
    desc[1, 2, [1, 3, 6]] = [1, 8, 0]  # Dama(B=8), yaku-live (no matching Riichi(8))
    desc[1, 3, [1, 3, 6]] = [1, 12, 0]  # Junk fold(12)

    z = (
        jnp.zeros((2, 32), dtype=jnp.float32)
        .at[0, 0]
        .set(4.0)
        .at[0, 1]
        .set(-2.0)
        .at[0, 2]
        .set(2.0)
        .at[0, 3]
        .set(-2.0)  # p_d(B) = sigmoid(-4.0) ~= 0.018 < 0.15
        .at[1, 0]
        .set(3.0)
        .at[1, 1]
        .set(-1.0)
        .at[1, 2]
        .set(-2.0)
    )
    yaku34 = jnp.zeros((2, 34), dtype=jnp.float32).at[0, 8].set(1.0).at[1, 8].set(1.0)
    valid = jnp.arange(32, dtype=jnp.int32)[None, :] < jnp.asarray(lc)[:, None]
    desc_j = jnp.asarray(desc)
    kind = desc_j[:, :, 1].astype(jnp.int32)
    face = desc_j[:, :, 3].astype(jnp.int32)
    decl = desc_j[:, :, 6].astype(jnp.int32)
    has_win = jnp.zeros((2,), dtype=jnp.bool_)
    p_t = 0.15

    loss_d, act_d = _conditional_riichi_dama_fkl_dense(
        z, valid, kind, face, decl, has_win, p_t, dama_yaku_live_34=yaku34, one_sided=True
    )
    g_d = jax.grad(
        lambda zz: jnp.sum(
            _conditional_riichi_dama_fkl_dense(
                zz, valid, kind, face, decl, has_win, p_t, dama_yaku_live_34=yaku34, one_sided=True
            )[0]
        )
    )(z)

    expected_l0 = math.log(p_t) - float(jax.nn.log_sigmoid(jnp.float32(-4.0)))
    assert bool(act_d[0]) and (not bool(act_d[1]))
    assert abs(float(loss_d[0]) - expected_l0) < 1.0e-5
    assert float(loss_d[1]) == 0.0
    # Zero-yaku Riichi(A), zero-yaku Dama(A), and junk fold MUST receive exact 0.0 grad!
    assert float(g_d[0, 0]) == 0.0, f"Zero-yaku Riichi(A) got non-zero grad: {g_d[0, 0]}"
    assert float(g_d[0, 1]) == 0.0, f"Zero-yaku Dama(A) got non-zero grad: {g_d[0, 1]}"
    assert float(g_d[0, 4]) == 0.0
    # Yaku-bearing face B competes symmetrically: Riichi(B) pulled down, Dama(B) pulled up
    assert float(g_d[0, 2]) > 0.0 and float(g_d[0, 3]) < 0.0
    assert abs(float(g_d[0, 2] + g_d[0, 3])) < 1.0e-6
    assert float(jnp.max(jnp.abs(g_d[1]))) == 0.0

    # Ragged parity for both loss and per-candidate gradient
    g_rag_l, desc_rag_l, z_rag_l = [], [], []
    for b in range(2):
        for k in range(int(lc[b])):
            g_rag_l.append(b)
            desc_rag_l.append(desc[b, k])
            z_rag_l.append(float(z[b, k]))
    g_rag = jnp.asarray(g_rag_l, dtype=jnp.int32)
    z_rag = jnp.asarray(z_rag_l, dtype=jnp.float32)
    desc_rag = jnp.asarray(np.stack(desc_rag_l, axis=0), dtype=jnp.int8)
    valid_rag = jnp.ones((len(g_rag_l),), dtype=jnp.bool_)

    loss_r, act_r = _conditional_riichi_dama_fkl_ragged(
        z_rag,
        valid_rag,
        g_rag,
        g_rag,
        desc_rag,
        has_win,
        2,
        p_t,
        dama_yaku_live_34=yaku34,
        one_sided=True,
    )
    g_r = jax.grad(
        lambda zz: jnp.sum(
            _conditional_riichi_dama_fkl_ragged(
                zz,
                valid_rag,
                g_rag,
                g_rag,
                desc_rag,
                has_win,
                2,
                p_t,
                dama_yaku_live_34=yaku34,
                one_sided=True,
            )[0]
        )
    )(z_rag)

    assert bool(jnp.array_equal(act_d, act_r))
    assert float(jnp.max(jnp.abs(loss_d - loss_r))) < 1.0e-6
    assert float(g_r[0]) == 0.0, f"Ragged zero-yaku Riichi(A) got non-zero grad: {g_r[0]}"
    assert float(g_r[1]) == 0.0
    assert float(g_r[4]) == 0.0
    assert float(g_r[2]) > 0.0 and float(g_r[3]) < 0.0
    assert abs(float(g_r[2] - g_d[0, 2])) < 1.0e-6
    assert abs(float(g_r[3] - g_d[0, 3])) < 1.0e-6
    assert float(jnp.max(jnp.abs(g_r[5:]))) == 0.0


def test_reading_target_balanced_prior_init_and_cosine_anneal() -> None:
    """7. ReadingTarget prior-bias init, balanced 8-term weighting, and cosine schedule anneal."""
    cfg = _tiny_actor_cfg(depth=1)
    exp_b_opp = np.asarray([-2.0, -2.0, -1.0, -0.5, 1.0, -3.5, 0.15, 0.01], dtype=np.float32)
    exp_b_tile = np.asarray([0.01, -3.5, -3.5], dtype=np.float32)

    p_init = init_model_params(cfg, seed=101, include_reading_heads=True)
    p_ens = ensure_reading_head_params(init_model_params(cfg, seed=101), cfg)
    for p_cur in (p_init, p_ens):
        assert float(jnp.max(jnp.abs(p_cur["reading.w_opp_seat"]))) == 0.0
        assert float(jnp.max(jnp.abs(p_cur["reading.w_tile_dpts"]))) == 0.0
        assert np.allclose(np.asarray(p_cur["reading.b_opp_seat"]), exp_b_opp, atol=1.0e-7)
        assert np.allclose(np.asarray(p_cur["reading.b_tile_dpts"]), exp_b_tile, atol=1.0e-7)

    # Pre-existing reading biases must be preserved untouched by ensure_reading_head_params
    p_trained = dict(p_ens)
    custom_b = jnp.full((8,), 0.42, dtype=jnp.float32)
    p_trained["reading.b_opp_seat"] = custom_b
    p_kept = ensure_reading_head_params(p_trained, cfg)
    assert np.array_equal(np.asarray(p_kept["reading.b_opp_seat"]), np.asarray(custom_b))

    # Balanced 8-term weighting: l_shanten down-weighted 0.25x vs l_tenpai and 16x vs l_dpts_huber
    priv_np = np.zeros((1, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32)
    opp_in = jnp.zeros((1, 3, 8), dtype=jnp.float32)
    tile_in = jnp.zeros((1, 34, 3), dtype=jnp.float32).at[0, :, 0].set(0.1)
    hero_m = jnp.ones((1,), dtype=jnp.bool_)
    (l_bal, aux_bal), (g_opp, g_tile) = jax.value_and_grad(
        lambda o, t: reading_target_aux_loss(
            o, t, jnp.asarray(priv_np, dtype=jnp.bfloat16), hero_m
        ),
        argnums=(0, 1),
        has_aux=True,
    )(opp_in, tile_in)
    assert math.isfinite(float(l_bal)) and float(l_bal) > 0.0
    for k in (
        "loss_reading",
        "reading_tenpai_bce",
        "reading_shanten_ce",
        "reading_dama_tenpai_bce",
        "reading_dpts_huber",
        "reading_rii_wait_bce",
    ):
        assert k in aux_bal and math.isfinite(float(aux_bal[k]))
    # Exact analytical weights: tenpai = 1/8, shanten = 0.25/8, dpts_huber = 4/8
    tenpai_w = float(jnp.sum(g_opp[0, :, 0])) / 0.5
    shanten_w = float(jnp.sum(g_opp[0, :, 1])) / (-0.75)
    dpts_w = float(jnp.sum(g_tile[0, :, 0])) / 0.1
    assert abs(tenpai_w - 0.125) < 1.0e-5, f"Unexpected tenpai weight: {tenpai_w}"
    assert abs(shanten_w - 0.03125) < 1.0e-5, f"Unexpected shanten weight: {shanten_w}"
    assert abs(dpts_w - 0.5) < 1.0e-5, f"Unexpected dpts_huber weight: {dpts_w}"

    # generation_schedule: constant when reading_target_end < 0, smooth cosine when >= 0
    rl_const = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        reading_target_weight=0.04,
        reading_target_end=-1.0,
    )
    for g_chk in (1, 640, 1280):
        assert (
            abs(float(generation_schedule(g_chk, rl_const)["reading_target_weight"]) - 0.04) < 1e-7
        )

    rl_cos = V72RlConfig(
        gens=1280,
        stage_target_gens=1280,
        critic_warmup_gens=0,
        reading_target_weight=0.10,
        reading_target_end=0.015,
    )
    gens_probe = (1, 320, 640, 960, 1280)
    vals = [
        float(generation_schedule(g_chk, rl_cos)["reading_target_weight"]) for g_chk in gens_probe
    ]
    assert abs(vals[0] - 0.10) < 1.0e-7
    assert abs(vals[-1] - 0.015) < 1.0e-7
    for prev_v, next_v in itertools.pairwise(vals):
        assert prev_v > next_v, f"Expected monotonic cosine anneal, got {vals}"
    expected_mid = 0.015 + (0.10 - 0.015) * 0.5 * (1.0 + math.cos(math.pi * (639.0 / 1279.0)))
    assert abs(vals[2] - expected_mid) < 1.0e-6

    # actor_minibatch_loss respects dynamic scalar reading_target_weight argument
    batch = _make_actor_batch(b_sz=4, seed=103)
    priv_u16 = _f32_to_bf16_u16(np.repeat(priv_np, 4, axis=0))
    l_hi, aux_hi = actor_minibatch_loss(
        p_ens,
        cfg,
        rl_cos,
        tokens_priv_extra_bf16=priv_u16,
        reading_target_weight=jnp.float32(0.10),
        **batch,
    )
    l_lo, aux_lo = actor_minibatch_loss(
        p_ens,
        cfg,
        rl_cos,
        tokens_priv_extra_bf16=priv_u16,
        reading_target_weight=jnp.float32(0.015),
        **batch,
    )
    assert abs(float(aux_hi["loss_reading"] - aux_lo["loss_reading"])) < 1.0e-6
    assert abs(float(l_hi - l_lo) - (0.10 - 0.015) * float(aux_hi["loss_reading"])) < 1.0e-5


def test_ataraxos_coupled_dynamic_damping_schedule_and_fwd_kl_scaling() -> None:
    """8. Ataraxos coupled dynamic damping (clip_power/clip_min, kl_ema_power, fwd-KL scale)."""
    # 8a. Legacy defaults preserve exact legacy schedules bit-for-bit
    rl_default = V72RlConfig()
    assert rl_default.clip_power == 0.0
    assert rl_default.clip_min == 0.015
    assert rl_default.kl_ema_power == 0.0
    assert rl_default.kl_unif_fwd_scale_end == 1.0

    rl_legacy_const = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        clip_lo=0.04,
        clip_hi=0.06,
        decay_clip=False,
        kl_ema_beta=0.005,
        kl_ema_end=-1.0,
    )
    for g_chk in (1, 40, 160, 640, 1280):
        sc = generation_schedule(g_chk, rl_legacy_const)
        assert float(sc["clip_lo"]) == 0.04
        assert float(sc["clip_hi"]) == 0.06
        assert float(sc["kl_ema_beta"]) == 0.005
        assert float(sc["kl_unif_fwd_scale"]) == 1.0

    rl_legacy_decay = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        schedule_mode="cosine",
        actor_lr=1.0e-4,
        lr_min_ratio=0.10,
        clip_lo=0.04,
        clip_hi=0.06,
        decay_clip=True,
        kl_ema_beta=0.005,
        kl_ema_end=0.0005,
    )
    sc_end_leg = generation_schedule(1280, rl_legacy_decay)
    # actor_lr_ratio = 0.10 -> 0.04*0.10=0.004 and 0.06*0.10=0.006 both clamp at legacy floor 0.015
    assert float(sc_end_leg["clip_lo"]) == 0.015
    assert float(sc_end_leg["clip_hi"]) == 0.015
    assert abs(float(sc_end_leg["kl_ema_beta"]) - 0.0005) < 1.0e-12
    assert float(sc_end_leg["kl_unif_fwd_scale"]) == 1.0

    # 8b. Exact Ataraxos coupled power-law mode
    rl_ataraxos = V72RlConfig(
        gens=5000,
        stage_target_gens=5000,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        schedule_mode="powerlaw",
        lr_power=1.0,
        lr_min_ratio=0.01,
        actor_lr=8.0e-5,
        critic_lr=1.0e-4,
        critic_lr_exp=0.5,
        clip_lo=0.03,
        clip_hi=0.045,
        clip_power=1.0,
        clip_min=0.005,
        kl_ema_beta=0.005,
        kl_ema_end=0.0005,
        kl_ema_power=0.5,
        kl_unif_power=0.3,
        kl_unif_fwd_scale_end=0.25,
    )
    for g_w in (1, 20, 40):
        sc_w = generation_schedule(g_w, rl_ataraxos)
        assert float(sc_w["clip_lo"]) == 0.03
        assert float(sc_w["clip_hi"]) == 0.045
        assert float(sc_w["kl_ema_beta"]) == 0.005
        assert float(sc_w["kl_unif_fwd_scale"]) == 1.0

    probe_gens = (40, 80, 160, 320, 640, 1280, 4000, 5000)
    clip_los: list[float] = []
    clip_his: list[float] = []
    kl_emas: list[float] = []
    fwd_scales: list[float] = []
    for g_chk in probe_gens:
        sc = generation_schedule(g_chk, rl_ataraxos)
        c_lo = float(sc["clip_lo"])
        c_hi = float(sc["clip_hi"])
        k_ema = float(sc["kl_ema_beta"])
        f_sc = float(sc["kl_unif_fwd_scale"])
        clip_los.append(c_lo)
        clip_his.append(c_hi)
        kl_emas.append(k_ema)
        fwd_scales.append(f_sc)

        r_lin = 40.0 / float(g_chk)
        assert abs(c_lo - max(0.005, 0.03 * r_lin)) < 1.0e-12
        assert abs(c_hi - max(0.005, 0.045 * r_lin)) < 1.0e-12
        assert abs(k_ema - max(0.0005, 0.005 * (r_lin**0.5))) < 1.0e-12
        assert abs(f_sc - max(0.25, r_lin**0.3)) < 1.0e-12

    for seq in (clip_los, clip_his, kl_emas, fwd_scales):
        for prev_v, next_v in itertools.pairwise(seq):
            assert prev_v >= next_v - 1.0e-12, f"Expected monotonic non-increasing decay: {seq}"

    # Verify clip decays strictly below legacy 0.015 floor down to exact 0.005 floor
    assert clip_los[2] < 0.015 and clip_his[2] < 0.015
    assert clip_los[-1] == 0.005 and clip_his[-1] == 0.005
    # Verify kl_ema decays as t^-0.5 down to exact 0.0005 floor
    assert abs(kl_emas[2] - 0.0025) < 1.0e-12
    assert abs(kl_emas[4] - 0.00125) < 1.0e-12
    assert kl_emas[-1] == 0.0005
    # Verify fwd-KL scale decays down to exact 0.25 floor
    assert fwd_scales[2] < 1.0 and fwd_scales[-1] == 0.25

    # Edge cases: kl_ema_beta <= 0 -> 0.0; kl_ema_end == 0 -> unfloored; WSD clip_power; cosine fwd-KL
    rl_zero_ema = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        kl_ema_beta=0.0,
        kl_ema_end=0.0005,
        kl_ema_power=0.5,
    )
    assert float(generation_schedule(160, rl_zero_ema)["kl_ema_beta"]) == 0.0

    rl_unfloored_ema = V72RlConfig(
        gens=5000,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        kl_ema_beta=0.005,
        kl_ema_end=0.0,
        kl_ema_power=0.5,
    )
    assert abs(float(generation_schedule(4000, rl_unfloored_ema)["kl_ema_beta"]) - 0.0005) < 1.0e-12
    assert (
        abs(float(generation_schedule(16000, rl_unfloored_ema)["kl_ema_beta"]) - 0.00025) < 1.0e-12
    )

    rl_wsd_clip = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        schedule_mode="wsd",
        wsd_stable_frac=0.82,
        actor_lr=1.0e-4,
        clip_lo=0.03,
        clip_hi=0.045,
        clip_power=1.0,
        clip_min=0.005,
    )
    sc_wsd_mid = generation_schedule(320, rl_wsd_clip)
    assert abs(float(sc_wsd_mid["actor_lr"]) - 1.0e-4) < 1.0e-12
    assert abs(float(sc_wsd_mid["clip_lo"]) - 0.005) < 1.0e-12
    assert abs(float(sc_wsd_mid["clip_hi"]) - (0.045 * 40.0 / 320.0)) < 1.0e-12

    rl_cos_fwd = V72RlConfig(
        gens=1280,
        stage_target_gens=1280,
        critic_warmup_gens=0,
        kl_unif_power=0.0,
        kl_unif_fwd_scale_end=0.25,
    )
    assert abs(float(generation_schedule(1, rl_cos_fwd)["kl_unif_fwd_scale"]) - 1.0) < 1.0e-12
    assert abs(float(generation_schedule(1280, rl_cos_fwd)["kl_unif_fwd_scale"]) - 0.25) < 1.0e-12

    # Config validation rejects negative damping knobs
    for bad_kw in (
        {"clip_power": -0.1},
        {"clip_min": -0.001},
        {"kl_ema_power": -0.5},
        {"kl_unif_fwd_scale_end": -0.25},
    ):
        raised = False
        try:
            V72RlConfig(**bad_kw)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {bad_kw}"

    # 8c. actor_minibatch_loss Forward-KL term scales linearly with kl_unif_fwd_scale (dense + ragged)
    cfg = _tiny_actor_cfg(depth=1)
    params = init_model_params(cfg, seed=107)
    # Sharpen scorer.w_out so policy is decisively non-uniform and KL(U || pi) is well above noise
    params = {**params, "scorer.w_out": params["scorer.w_out"] * jnp.float32(15.0)}
    batch = _make_actor_batch(b_sz=4, seed=109, lc_vals=[4, 5, 3, 4])
    rl_nofwd = V72RlConfig(
        kl_unif_fwd_cat_weights=(0.0, 0.0, 0.0, 0.0),
        kl_ema_beta=0.0,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        b1_weight=0.0,
        b2_weight=0.0,
    )
    rl_fwd = V72RlConfig(
        kl_unif_fwd_cat_weights=(0.02, 0.02, 0.04, 0.01),
        kl_ema_beta=0.0,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        b1_weight=0.0,
        b2_weight=0.0,
    )

    (l_base, _), g_base = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_nofwd, **batch), has_aux=True
    )(params)
    (l_10, aux_10), g_10 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_fwd, **batch), has_aux=True
    )(params)
    l_none, _ = actor_minibatch_loss(params, cfg, rl_fwd, kl_unif_fwd_scale=None, **batch)
    (l_025, aux_025), g_025 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p, cfg, rl_fwd, kl_unif_fwd_scale=jnp.float32(0.25), **batch
        ),
        has_aux=True,
    )(params)
    (l_000, aux_000), g_000 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_fwd, kl_unif_fwd_scale=jnp.float32(0.0), **batch),
        has_aux=True,
    )(params)

    l_025_py, _ = actor_minibatch_loss(params, cfg, rl_fwd, kl_unif_fwd_scale=0.25, **batch)

    fwd_delta_10 = float(l_10 - l_base)
    assert fwd_delta_10 > 1.0e-4, f"Expected strictly positive Forward-KL loss, got {fwd_delta_10}"
    assert float(l_10) == float(l_none)
    assert abs(float(l_025 - l_025_py)) < 1.0e-6
    assert abs(float(l_000 - l_base)) < 1.0e-6
    assert abs(float(l_025 - l_base) - 0.25 * fwd_delta_10) < 1.0e-6
    assert abs(float(aux_10["kl_unif_fwd"] - aux_025["kl_unif_fwd"])) < 1.0e-6
    assert abs(float(aux_10["kl_unif_fwd"] - aux_000["kl_unif_fwd"])) < 1.0e-6

    g_zero_diff = max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(jax.tree.leaves(g_000), jax.tree.leaves(g_base), strict=True)
    )
    assert g_zero_diff < 1.0e-4, f"Expected zero Forward-KL grad at scale=0.0, got {g_zero_diff}"
    b_out_lin_diff = float(
        jnp.max(
            jnp.abs(
                (g_025["scorer.b_out"] - g_base["scorer.b_out"])
                - 0.25 * (g_10["scorer.b_out"] - g_base["scorer.b_out"])
            )
        )
    )
    assert b_out_lin_diff < 1.0e-7, (
        f"Expected exact FP32 0.25x Forward-KL scaling on scorer.b_out, got {b_out_lin_diff}"
    )
    g_lin_diff = max(
        float(jnp.max(jnp.abs((g25 - gb) - 0.25 * (g10 - gb))))
        for g25, g10, gb in zip(
            jax.tree.leaves(g_025), jax.tree.leaves(g_10), jax.tree.leaves(g_base), strict=True
        )
    )
    assert g_lin_diff < 1.0e-3, (
        f"Expected 0.25x Forward-KL grad scaling within BF16 backward ULP, got {g_lin_diff}"
    )

    # Ragged path linear scaling parity
    rag_batch = _dense_to_ragged(batch)
    l_rag_025, _ = actor_minibatch_loss(
        params, cfg, rl_fwd, kl_unif_fwd_scale=jnp.float32(0.25), **rag_batch
    )
    l_rag_000, _ = actor_minibatch_loss(
        params, cfg, rl_fwd, kl_unif_fwd_scale=jnp.float32(0.0), **rag_batch
    )
    assert abs(float(l_rag_025 - l_025)) < 1.0e-5
    assert abs(float(l_rag_000 - l_base)) < 1.0e-5


def main() -> None:
    tests = [
        test_p_gated_symmetric_dr_zero_bias_and_vr2_cstar_parity,
        test_decoupled_off_policy_ppo_is_mc_and_vtrace_gae,
        test_one_sided_yaku_gated_kl_riichi_dama,
        test_reading_target_and_privq_tql_losses,
        test_opd_buffer_loss_and_opd_p0_p1_fixes,
        test_one_sided_kl_riichi_dama_mixed_face_symmetry,
        test_reading_target_balanced_prior_init_and_cosine_anneal,
        test_ataraxos_coupled_dynamic_damping_schedule_and_fwd_kl_scaling,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} v7.2.2 RL loss tests PASSED.")


if __name__ == "__main__":
    main()
