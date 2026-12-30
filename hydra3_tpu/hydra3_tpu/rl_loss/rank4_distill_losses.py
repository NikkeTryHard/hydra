"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ..model import (
    assignment4x4_perm24_and_marginals,
)
from .segment_ops import _assign4x4_ds_nll_per_row, _decode_probs_f32_sg


def critic_assign4x4_ce_loss(
    A_logits: jax.Array,
    rank4_targets: jax.Array,
    *,
    scale: float = 0.25,
) -> jax.Array:
    """Exact 4x4 assignment-family structured NLL with analytical `custom_vjp` (Lean 4 Thm 90).

    - Masks out all-zero rows (`sum(|rank4_targets|) <= 1e-6`) with exact 0.0 loss and 0.0 grad.
    - For doubly-stochastic rows (`|sum_r M[i,r] - 1| < 1e-4` and `|sum_i M[i,r] - 1| < 1e-4`,
      covering 100% of exact terminal permutations and doubly-stochastic soft targets): computes
      `scale * (logsumexp(s_24) - <A_c, M_tgt>)` with exact analytical `custom_vjp` gradient
      `scale * (M_A - M_tgt)` (zero autograd through `log(clip(M))`, exact gauge orthogonality).
    - For any non-doubly-stochastic soft target rows: falls back cleanly to marginal soft-CE
      `rank4_soft_ce_loss(log(clip(M_A, 1e-7, 1.0)), M_tgt)`.
    - Default `scale=0.25` matches 4-seat-mean `rank4_soft_ce_loss` gradient norm `1.000x` at A=0.
    """
    a_f = A_logits.astype(jnp.float32)
    tgt_f = lax.stop_gradient(rank4_targets.astype(jnp.float32))
    row_sum = jnp.sum(tgt_f, axis=-1)
    col_sum = jnp.sum(tgt_f, axis=-2)
    row_valid = jnp.sum(jnp.abs(tgt_f), axis=(-2, -1)) > 1.0e-6
    is_ds = (
        row_valid
        & jnp.all(tgt_f >= -1.0e-5, axis=(-2, -1))
        & jnp.all(jnp.abs(row_sum - 1.0) < 1.0e-4, axis=-1)
        & jnp.all(jnp.abs(col_sum - 1.0) < 1.0e-4, axis=-1)
    )

    a_ds = jnp.where(is_ds[..., None, None], a_f, jnp.float32(0.0))
    m_ds = jnp.where(is_ds[..., None, None], tgt_f, jnp.float32(0.25))
    ds_row_loss = _assign4x4_ds_nll_per_row(a_ds, m_ds, float(scale))

    soft_active = (~is_ds[..., None]) & row_valid[..., None] & (row_sum > 0.5)
    has_soft_row = jnp.any(soft_active, axis=-1)
    a_soft = jnp.where(has_soft_row[..., None, None], a_f, jnp.float32(0.0))
    _, _, _, marg_soft = assignment4x4_perm24_and_marginals(a_soft)
    log_p4_soft = jax.nn.log_softmax(jnp.log(jnp.clip(marg_soft, 1.0e-7, 1.0)), axis=-1)
    q_soft = jnp.where(
        soft_active[..., None],
        tgt_f / jnp.maximum(row_sum[..., None], 1.0e-30),
        jnp.float32(0.0),
    )
    per_seat_soft = -jnp.sum(q_soft * log_p4_soft, axis=-1)

    ds_sum = jnp.sum(jnp.where(is_ds, jnp.float32(4.0) * ds_row_loss, jnp.float32(0.0)))
    soft_sum = jnp.sum(jnp.where(soft_active, per_seat_soft, jnp.float32(0.0)))
    n_active_seats = jnp.float32(4.0) * jnp.sum(is_ds.astype(jnp.float32)) + jnp.sum(
        soft_active.astype(jnp.float32)
    )
    return (ds_sum + soft_sum) / jnp.maximum(n_active_seats, jnp.float32(1.0))


def rank4_soft_blend_ce_loss(
    logits: jax.Array,
    soft_targets: jax.Array,
    priv_v_rank4_probs: jax.Array | None,
    hero_mask: jax.Array,
    beta: jax.Array | float,
) -> jax.Array:
    """ABC-2 4-seat rank4 soft-CE with mandatory pre-blend `valid_rk4` mask (Wave-3 BUG-ABC2-2).

    Computes `valid_rk4 = hero_b[:, None] & (sum(soft_targets, -1) > 0.5)` strictly BEFORE
    blending with `priv_v_rank4_probs`, guaranteeing held-out 1/8 TV lanes and non-hero rows
    stay strictly 0.0 even at beta=0.5 or 1.0.
    """
    tgt_f = soft_targets.astype(jnp.float32)
    qsum = jnp.sum(tgt_f, axis=-1, keepdims=True)
    hero_b = hero_mask.astype(jnp.bool_)
    valid_rk4 = hero_b[:, None] & (qsum[..., 0] > 0.5)
    q_base = jnp.where(
        valid_rk4[..., None],
        tgt_f / jnp.maximum(qsum, jnp.float32(1.0e-30)),
        jnp.float32(0.0),
    )
    beta_f = jnp.clip(jnp.asarray(beta, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
    if priv_v_rank4_probs is not None:
        p_priv = _decode_probs_f32_sg(priv_v_rank4_probs, uniform_val=0.25)
        q_blend = (jnp.float32(1.0) - beta_f) * q_base + beta_f * p_priv
        q_eff = jnp.where(valid_rk4[..., None], q_blend, jnp.float32(0.0))
    else:
        q_eff = q_base
    log_p = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    per_seat = -jnp.sum(q_eff * log_p, axis=-1)
    n_active = jnp.maximum(jnp.sum(valid_rk4.astype(jnp.float32)), jnp.float32(1.0))
    return jnp.sum(jnp.where(valid_rk4, per_seat, jnp.float32(0.0))) / n_active


def actor_qpub_rank4_distill_loss(
    qpub_logits: jax.Array,
    priv_q_rank4_probs: jax.Array,
    p_old: jax.Array,
    valid_mask: jax.Array,
    active_b: jax.Array,
    *,
    mode: str = "beh_p0",
    p0: float = 0.05,
    ch_mask: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    batch_size: int | None = None,
    qpub_active: jax.Array | bool = True,
) -> jax.Array:
    """ABC-1b on-policy Q_pub_rank4 soft-CE distillation from detached `privq_ema`.

    Supports both dense `[B, 32, 4]` and ragged `[TC, 4]` layouts, and both `"beh_p0"`
    (`w_k = pi_old * min(1, pi_old / p0)` normalized over legal actions) and `"taken_only"`
    (`1{k == ch_local}`), strictly weighted by `active_b = hero_b & (lc >= 2)` and `qpub_active`.
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm == "behavior_pi_old":
        mode_norm = "beh_p0"
    if mode_norm not in ("beh_p0", "taken_only"):
        raise ValueError(f"Unsupported actor_qpub_mode={mode!r}; expected 'beh_p0' or 'taken_only'")

    gate = jnp.clip(jnp.asarray(qpub_active, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
    log_qp = jax.nn.log_softmax(qpub_logits.astype(jnp.float32), axis=-1)
    p_priv = _decode_probs_f32_sg(priv_q_rank4_probs, uniform_val=0.25)
    p_old_sg = lax.stop_gradient(p_old.astype(jnp.float32))
    act_b = active_b.astype(jnp.bool_)
    n_act = jnp.maximum(jnp.sum(act_b.astype(jnp.float32)), jnp.float32(1.0))

    if qpub_logits.ndim == 3:
        if p_priv.ndim == 2:
            assert ch_mask is not None
            p_priv = jnp.where(ch_mask[..., None], p_priv[:, None, :], jnp.float32(0.25))
        ce_bk = -jnp.sum(p_priv * log_qp, axis=-1)
        if mode_norm == "beh_p0":
            p0_f = float(p0)
            if p0_f > 0.0:
                w_raw = jnp.where(
                    valid_mask,
                    p_old_sg * jnp.minimum(jnp.float32(1.0), p_old_sg / jnp.float32(p0_f)),
                    jnp.float32(0.0),
                )
            else:
                w_raw = jnp.where(valid_mask, p_old_sg, jnp.float32(0.0))
            w_sum = jnp.sum(w_raw, axis=-1, keepdims=True)
            w_k = jnp.where(
                valid_mask & (w_sum > 1.0e-12),
                w_raw / jnp.maximum(w_sum, jnp.float32(1.0e-30)),
                jnp.float32(0.0),
            )
        else:
            assert ch_mask is not None
            w_k = jnp.where(valid_mask & ch_mask, jnp.float32(1.0), jnp.float32(0.0))
        row_ce = jnp.sum(w_k * ce_bk, axis=-1)
        return gate * (jnp.sum(jnp.where(act_b, row_ce, jnp.float32(0.0))) / n_act)

    assert cand_game_id is not None and batch_size is not None
    B = int(batch_size)
    g = cand_game_id.astype(jnp.int32)
    g_safe = jnp.minimum(g, max(B - 1, 0))
    ce_c = -jnp.sum(p_priv * log_qp, axis=-1)
    if mode_norm == "beh_p0":
        p0_f = float(p0)
        if p0_f > 0.0:
            w_raw_c = jnp.where(
                valid_mask,
                p_old_sg * jnp.minimum(jnp.float32(1.0), p_old_sg / jnp.float32(p0_f)),
                jnp.float32(0.0),
            )
        else:
            w_raw_c = jnp.where(valid_mask, p_old_sg, jnp.float32(0.0))
        w_sum_b = jax.ops.segment_sum(w_raw_c, g, num_segments=B + 1)[:B]
        w_sum_g = w_sum_b[g_safe]
        w_c = jnp.where(
            valid_mask & (w_sum_g > 1.0e-12),
            w_raw_c / jnp.maximum(w_sum_g, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
    else:
        assert ch_mask is not None
        w_c = jnp.where(valid_mask & ch_mask, jnp.float32(1.0), jnp.float32(0.0))
    row_ce = jax.ops.segment_sum(jnp.where(valid_mask, w_c * ce_c, 0.0), g, num_segments=B + 1)[:B]
    return gate * (jnp.sum(jnp.where(act_b, row_ce, jnp.float32(0.0))) / n_act)


def _gather_seat4_f32(arr_b4: jax.Array, m_s_bool: jax.Array) -> jax.Array:
    """Pure-VPU zero-gather seat select on `[B, 4]` f32 (0-ULP bit-exact and NaN-safe)."""
    return jnp.sum(jnp.where(m_s_bool, arr_b4, jnp.float32(0.0)), axis=1)


def _barrel_left_roll_axis1_4(arr_b4x: jax.Array, s_i32: jax.Array) -> jax.Array:
    """Pure-VPU 2-stage barrel left-roll on `[B, 4, 4]` along axis 1 by `(s_i32 & 3)` (0 gather).

    Computes `out[b, r, :] = arr_b4x[b, (s_i32[b] + r) & 3, :]` using static slice/concatenate
    plus 2 VPU selects so XLA never emits `gather` or SparseCore `gather_offload_custom_fusion`.
    """
    rot1 = jnp.where(
        ((s_i32 & 1) != 0)[:, None, None],
        jnp.concatenate([arr_b4x[:, 1:, :], arr_b4x[:, :1, :]], axis=1),
        arr_b4x,
    )
    return jnp.where(
        ((s_i32 & 2) != 0)[:, None, None],
        jnp.concatenate([rot1[:, 2:, :], rot1[:, :2, :]], axis=1),
        rot1,
    )


def _barrel_right_roll_last4(arr_x4: jax.Array, s_i32: jax.Array) -> jax.Array:
    """Pure-VPU 2-stage barrel right-roll along last axis (len 4) by `(s_i32 & 3)` (0 gather).

    Computes `out[..., a] = arr_x4[..., (a - s_i32[...]) & 3]` using static slice/concatenate
    plus 2 VPU selects with zero dynamic gather ops.
    """
    rot1 = jnp.where(
        ((s_i32 & 1) != 0)[..., None],
        jnp.concatenate([arr_x4[..., 3:4], arr_x4[..., 0:3]], axis=-1),
        arr_x4,
    )
    return jnp.where(
        ((s_i32 & 2) != 0)[..., None],
        jnp.concatenate([rot1[..., 2:4], rot1[..., 0:2]], axis=-1),
        rot1,
    )


def compute_draw_cv37_trace(
    d_hat_b37_4: jax.Array,
    obs_tile37_b: jax.Array,
    u37_b37: jax.Array,
    draw_seat_b: jax.Array,
    draw_valid_b: jax.Array,
    *,
    actor_seat_b: jax.Array | None = None,
) -> jax.Array:
    """Compute exact zero-mean DrawCV-37 shift `Delta_draw [..., 4]`.

    For each valid draw `(draw_valid_b != 0, |U_k| > 0, 0 <= obs_tile37 < 37, 0 <= draw_seat < 4)`:
      `c_hat = d_hat[..., X_k, :] - sum_{t=0}^{36} (U_k[t] / |U_k|) * d_hat[..., t, :]`
    Returns exact `0.0` wherever invalid. When `actor_seat_b` is provided, rotates `c_hat` from
    `actor_seat_b`-relative seats into absolute 4-seat order `(0..3)` cleanly.
    """
    d_f = d_hat_b37_4.astype(jnp.float32)
    obs_i32 = obs_tile37_b.astype(jnp.int32)
    seat_i32 = draw_seat_b.astype(jnp.int32)
    u37_f = jnp.maximum(u37_b37.astype(jnp.float32), jnp.float32(0.0))
    u_sum = jnp.sum(u37_f, axis=-1)
    valid = (
        (draw_valid_b.astype(jnp.float32) > 0.5)
        & (u_sum > 0.5)
        & (obs_i32 >= 0)
        & (obs_i32 < 37)
        & (seat_i32 >= 0)
        & (seat_i32 < 4)
    )
    p37 = jnp.where(
        (u_sum > 0.5)[..., None],
        u37_f / jnp.maximum(u_sum[..., None], jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    d_mean = jnp.sum(p37[..., None] * d_f, axis=-2)
    obs_safe = jnp.clip(obs_i32, 0, 36)
    obs_oh = jax.nn.one_hot(obs_safe, 37, dtype=jnp.float32)
    d_obs = jnp.sum(obs_oh[..., None] * d_f, axis=-2)
    delta = jnp.where(valid[..., None], d_obs - d_mean, jnp.float32(0.0))
    if actor_seat_b is not None:
        s_act = actor_seat_b.astype(jnp.int32) & 3
        delta = _barrel_right_roll_last4(delta, s_act)
    return delta


def split_draw_cv37_own_opp(
    delta_draw_abs_4: jax.Array,
    draw_seat: jax.Array,
) -> jax.Array:
    """Split absolute-seat `Delta_draw [..., 4]` into `[..., 4, 2]` `(own_draw, opp_draw)` channels."""
    d_f = delta_draw_abs_4.astype(jnp.float32)
    s_i32 = draw_seat.astype(jnp.int32)
    seat_ar = jnp.arange(4, dtype=jnp.int32)
    is_own = seat_ar == (s_i32 & 3)[..., None]
    valid_s = (s_i32 >= 0) & (s_i32 < 4)
    own_ch = jnp.where(valid_s[..., None] & is_own, d_f, jnp.float32(0.0))
    opp_ch = jnp.where(valid_s[..., None] & (~is_own), d_f, jnp.float32(0.0))
    return jnp.stack([own_ch, opp_ch], axis=-1)


def draw_cv37_centered_mse_loss(
    d_hat_b37_4: jax.Array,
    obs_tile37_b: jax.Array,
    u37_b37: jax.Array,
    draw_seat_b: jax.Array,
    draw_valid_b: jax.Array,
    target_dv4_b4: jax.Array,
    *,
    gauge_weight: float = 0.0,
) -> jax.Array:
    """Exact centered MSE loss for detached DrawCV-37 head (gauge-invariant when gauge_weight=0).

    Computes `0.5 * mean((c_hat - target_dv4)^2)` over all valid draw ticks where
    `c_hat = d_hat[b, X_k, :] - E_{t ~ U_k}[d_hat[b, t, :]]`. Adding any per-sample constant
    shift `c(b)` to `d_hat[b, :, :]` leaves `c_hat`, the loss, and its gradient identical.
    """
    obs_i32 = obs_tile37_b.astype(jnp.int32)
    seat_i32 = draw_seat_b.astype(jnp.int32)
    u37_f = jnp.maximum(u37_b37.astype(jnp.float32), jnp.float32(0.0))
    u_sum = jnp.sum(u37_f, axis=-1)
    valid = (
        (draw_valid_b.astype(jnp.float32) > 0.5)
        & (u_sum > 0.5)
        & (obs_i32 >= 0)
        & (obs_i32 < 37)
        & (seat_i32 >= 0)
        & (seat_i32 < 4)
    )
    c_hat = compute_draw_cv37_trace(d_hat_b37_4, obs_tile37_b, u37_b37, draw_seat_b, draw_valid_b)
    tgt = lax.stop_gradient(target_dv4_b4.astype(jnp.float32))
    sq_err = jnp.mean((c_hat - tgt) ** 2, axis=-1)
    w = valid.astype(jnp.float32)
    w_sum = jnp.sum(w)
    loss = jnp.where(
        w_sum > 0.0,
        jnp.float32(0.5)
        * jnp.sum(jnp.where(valid, sq_err, jnp.float32(0.0)))
        / jnp.maximum(w_sum, jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    gw = float(gauge_weight)
    if gw > 0.0:
        p37 = jnp.where(
            (u_sum > 0.5)[..., None],
            u37_f / jnp.maximum(u_sum[..., None], jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        d_mean = jnp.sum(p37[..., None] * d_hat_b37_4.astype(jnp.float32), axis=-2)
        g_pen = jnp.where(
            w_sum > 0.0,
            jnp.float32(0.5)
            * jnp.sum(jnp.where(valid, jnp.mean(d_mean * d_mean, axis=-1), jnp.float32(0.0)))
            / jnp.maximum(w_sum, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        loss = loss + jnp.float32(gw) * g_pen
    return loss


def build_otb_phi_state_11(
    *,
    desc_bk_tb: jax.Array,
    legal_counts_tb: jax.Array,
    old_lp_tb: jax.Array,
    q_priv_tb: jax.Array,
    v_state_tb: jax.Array | None = None,
    wall_rem_tb: jax.Array | None = None,
    is_dealer_tb: jax.Array | None = None,
    any_opp_rii_tb: jax.Array | None = None,
    cstar_cat: jax.Array | None = None,
    alpha_q: jax.Array | float = 0.0,
) -> jax.Array:
    """Build strictly A_t-independent 11-col OTB state/Kuba baseline features `[T, B, 11]`.

    Columns: `[1, 1_{cat=0..3}, V_exp, V_state - V_exp, wall_rem/70, 1_dealer, 1_{opp_rii}, phi_kuba]`.
    Every feature depends solely on `(w_t, pi_old(.|o_t), Q_priv(w_t, .))`, never on `A_t`.
    """
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, None, :]
    lc_i32 = legal_counts_tb.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, :, None]
    p_raw = jnp.where(valid_bk, jnp.exp(old_lp_tb.astype(jnp.float32)), jnp.float32(0.0))
    z_old = jnp.sum(p_raw, axis=-1, keepdims=True)
    p_old = jnp.where(
        valid_bk,
        jnp.where(z_old > 1.0e-7, p_raw / jnp.maximum(z_old, jnp.float32(1.0e-30)), p_raw),
        jnp.float32(0.0),
    )
    q_f = q_priv_tb.astype(jnp.float32)
    v_exp = jnp.sum(p_old * q_f, axis=-1)
    p2 = p_old * p_old
    s2 = jnp.sum(p2, axis=-1)
    e2 = jnp.sum(p2 * q_f, axis=-1)
    one_m_s2 = jnp.float32(1.0) - s2
    b_kuba = jnp.where(
        one_m_s2 > 1.0e-4,
        ((jnp.float32(1.0) + s2) * v_exp - jnp.float32(2.0) * e2)
        / jnp.maximum(one_m_s2, jnp.float32(1.0e-4)),
        v_exp,
    )
    kind_bk = desc_bk_tb[:, :, :, 1].astype(jnp.int32)
    has_rii = jnp.any(valid_bk & (kind_bk == 3), axis=-1)
    has_mld = jnp.any(valid_bk & (kind_bk >= 4) & (kind_bk <= 8), axis=-1)
    has_dsc = jnp.any(valid_bk & ((kind_bk == 1) | (kind_bk == 2)), axis=-1)
    cat = jnp.where(has_rii, 1, jnp.where(has_mld, 2, jnp.where(has_dsc, 0, 3)))
    cat_oh = jax.nn.one_hot(cat, 4, dtype=jnp.float32)
    aq_f = jnp.asarray(alpha_q, dtype=jnp.float32)
    if cstar_cat is not None:
        w_q = jnp.minimum(aq_f, cstar_cat.astype(jnp.float32)[cat])
    else:
        w_q = aq_f
    phi_kuba = (jnp.float32(1.0) - w_q) * (b_kuba - v_exp)
    ones = jnp.ones_like(v_exp)
    v_diff = (
        (v_state_tb.astype(jnp.float32) - v_exp)
        if v_state_tb is not None
        else jnp.zeros_like(v_exp)
    )
    w_rem = (
        wall_rem_tb.astype(jnp.float32) / jnp.float32(70.0)
        if wall_rem_tb is not None
        else jnp.zeros_like(v_exp)
    )
    dlr = is_dealer_tb.astype(jnp.float32) if is_dealer_tb is not None else jnp.zeros_like(v_exp)
    opp_r = (
        any_opp_rii_tb.astype(jnp.float32) if any_opp_rii_tb is not None else jnp.zeros_like(v_exp)
    )
    return lax.stop_gradient(
        jnp.concatenate(
            [
                ones[..., None],
                cat_oh,
                v_exp[..., None],
                v_diff[..., None],
                w_rem[..., None],
                dlr[..., None],
                opp_r[..., None],
                phi_kuba[..., None],
            ],
            axis=-1,
        )
    )


def unpack_b2_bits(mask_u32_pair: jax.Array) -> jax.Array:
    """Unpack little-endian uint32 [B, 3, 2] (lo=bits 0..31, hi=bits 32..33) into [B, 3, 34] f32.

    Avoids JAX's default uint64 -> uint32 truncation (which would otherwise drop bits 32-33!).
    """
    if mask_u32_pair.ndim == 2:
        # Backward compatibility if uint64 [B, 3] is passed with x64 enabled
        bits = jnp.arange(34, dtype=mask_u32_pair.dtype)[None, None, :]
        return (((mask_u32_pair[..., None] >> bits) & 1) != 0).astype(jnp.float32)
    lo = mask_u32_pair[..., 0].astype(jnp.uint32)
    hi = mask_u32_pair[..., 1].astype(jnp.uint32)
    bits32 = jnp.arange(32, dtype=jnp.uint32)[None, None, :]
    bits2 = jnp.arange(2, dtype=jnp.uint32)[None, None, :]
    b_lo = (((lo[..., None] >> bits32) & jnp.uint32(1)) != 0).astype(jnp.float32)
    b_hi = (((hi[..., None] >> bits2) & jnp.uint32(1)) != 0).astype(jnp.float32)
    return jnp.concatenate([b_lo, b_hi], axis=-1)


def bce_with_logits_mean(
    logits: jax.Array,
    targets: jax.Array,
    mask: jax.Array | None = None,
    pos_weight: float = 1.0,
) -> jax.Array:
    """Exact elementwise BCE-with-logits mean over [B, 3, 34] (with optional [B] hero mask & pos_weight)."""
    x = logits.astype(jnp.float32)
    y = targets.astype(jnp.float32)
    pw = float(pos_weight)
    if abs(pw - 1.0) <= 1.0e-7:
        loss = jnp.maximum(x, 0.0) - x * y + jnp.log1p(jnp.exp(-jnp.abs(x)))
    else:
        log1p_exp = jnp.log1p(jnp.exp(-jnp.abs(x)))
        neg_log_p = jnp.maximum(-x, 0.0) + log1p_exp
        neg_log_1mp = jnp.maximum(x, 0.0) + log1p_exp
        loss = (jnp.float32(pw) * y) * neg_log_p + (jnp.float32(1.0) - y) * neg_log_1mp
    if mask is None:
        return jnp.mean(loss)
    w = jnp.maximum(mask.astype(jnp.float32), 0.0)
    w_tot = jnp.sum(w)
    denom_scale = float(loss.shape[1] * loss.shape[2])
    inv_denom = jnp.where(w_tot > 0.0, 1.0 / jnp.maximum(w_tot * denom_scale, 1.0e-30), 0.0)
    return jnp.sum(loss * w[:, None, None]) * inv_denom
