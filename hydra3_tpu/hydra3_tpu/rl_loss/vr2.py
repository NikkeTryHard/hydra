"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

from typing import Literal, overload

import jax
import jax.numpy as jnp
from jax import lax


def estimate_opp_cv_cstar(
    adv_raw: jax.Array,
    opp_cv_unit: jax.Array,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Compute optimal variance-minimizing 4-seat QBoost shrinkage `clip(-Cov(a, c) / (Var(c) + 1e-8), 0, 1)`."""
    a = lax.stop_gradient(adv_raw.astype(jnp.float32))
    c = lax.stop_gradient(opp_cv_unit.astype(jnp.float32))
    if mask is None:
        w = jnp.ones_like(a, dtype=jnp.float32)
    else:
        w = jnp.maximum(mask.astype(jnp.float32), 0.0)
    w_sum = jnp.sum(w)
    inv_w = 1.0 / jnp.maximum(w_sum, 1.0e-12)
    ma = jnp.sum(w * a) * inv_w
    mc = jnp.sum(w * c) * inv_w
    cov = jnp.sum(w * (a - ma) * (c - mc)) * inv_w
    var_c = jnp.sum(w * (c - mc) ** 2) * inv_w
    raw_c = -cov / (var_c + jnp.float32(1.0e-8))
    return jnp.where(
        (w_sum > 1.0) & (var_c > 1.0e-12),
        jnp.clip(raw_c, jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )


@overload
def compute_vr2_trace_and_gram(
    *,
    adv_raw_tb: jax.Array,
    actor_seat_tb: jax.Array,
    term_done_tb: jax.Array,
    kyoku_done_tb: jax.Array,
    delta_ch_tb: jax.Array,
    w_lag: jax.Array,
    hero_tb: jax.Array,
    legal_counts_tb: jax.Array,
    desc_bk_tb: jax.Array,
    old_lp_tb: jax.Array,
    q_priv_tb: jax.Array,
    ch_local_tb: jax.Array,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lam_inter: jax.Array | float | None = None,
    dr_control_variate: bool = True,
    adaptive_dr_cstar: bool = False,
    adv_clip: float = 5.0,
    alpha_q: jax.Array | float = 0.0,
    cstar_cat: jax.Array | None = None,
    use_vgrp: bool = False,
    vgrp_blend: float = 0.0,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    dr_phi_ch: jax.Array | None = None,
    dr_p_gate_p0: float = 0.0,
    profile_id_tb: jax.Array | None = None,
    opp_cv4_cat_tb: jax.Array | None = None,
    draw_cv37_tb: jax.Array | None = None,
    otb_phi_state_tb: jax.Array | None = None,
    aivat_oos_shrink: bool = False,
    lagged_w_state: jax.Array | None = None,
    gamma_chance_lag: jax.Array | float | None = None,
    gamma_state_lag: jax.Array | float | None = None,
    return_vr3_aux: Literal[False] = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


@overload
def compute_vr2_trace_and_gram(
    *,
    adv_raw_tb: jax.Array,
    actor_seat_tb: jax.Array,
    term_done_tb: jax.Array,
    kyoku_done_tb: jax.Array,
    delta_ch_tb: jax.Array,
    w_lag: jax.Array,
    hero_tb: jax.Array,
    legal_counts_tb: jax.Array,
    desc_bk_tb: jax.Array,
    old_lp_tb: jax.Array,
    q_priv_tb: jax.Array,
    ch_local_tb: jax.Array,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lam_inter: jax.Array | float | None = None,
    dr_control_variate: bool = True,
    adaptive_dr_cstar: bool = False,
    adv_clip: float = 5.0,
    alpha_q: jax.Array | float = 0.0,
    cstar_cat: jax.Array | None = None,
    use_vgrp: bool = False,
    vgrp_blend: float = 0.0,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    dr_phi_ch: jax.Array | None = None,
    dr_p_gate_p0: float = 0.0,
    profile_id_tb: jax.Array | None = None,
    opp_cv4_cat_tb: jax.Array | None = None,
    draw_cv37_tb: jax.Array | None = None,
    otb_phi_state_tb: jax.Array | None = None,
    aivat_oos_shrink: bool = False,
    lagged_w_state: jax.Array | None = None,
    gamma_chance_lag: jax.Array | float | None = None,
    gamma_state_lag: jax.Array | float | None = None,
    return_vr3_aux: Literal[True],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]: ...


def compute_vr2_trace_and_gram(
    *,
    adv_raw_tb: jax.Array,  # [T, B] f32 (un-VR2'd GAE advantage)
    actor_seat_tb: jax.Array,  # [T, B] i32 (0..3)
    term_done_tb: jax.Array,  # [T, B] bool
    kyoku_done_tb: jax.Array,  # [T, B] bool
    delta_ch_tb: jax.Array,  # [T, B, 4, K] f32 (20/28 AIVAT + imag_deal raw_cv)
    w_lag: jax.Array,  # [K_chance] or [P, K_chance] f32 (strictly lagged previous-gen VR-2/3 weights)
    hero_tb: jax.Array,  # [T, B] bool
    legal_counts_tb: jax.Array,  # [T, B] i32
    desc_bk_tb: jax.Array,  # [T, B, 32, 16] i8
    old_lp_tb: jax.Array,  # [T, B, 32] f32
    q_priv_tb: jax.Array,  # [T, B, 32] f32
    ch_local_tb: jax.Array,  # [T, B] i32
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lam_inter: jax.Array | float | None = None,
    dr_control_variate: bool = True,
    adaptive_dr_cstar: bool = False,
    adv_clip: float = 5.0,
    alpha_q: jax.Array | float = 0.0,
    cstar_cat: jax.Array | None = None,
    use_vgrp: bool = False,
    vgrp_blend: float = 0.0,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    dr_phi_ch: jax.Array | None = None,
    dr_p_gate_p0: float = 0.0,
    profile_id_tb: jax.Array
    | None = None,  # optional [T, B] i32 per-step utility profile id (0..K-1)
    opp_cv4_cat_tb: jax.Array | None = None,  # optional [T, B, 4] or [T, B, 4, 4] A6b opp CV
    draw_cv37_tb: jax.Array
    | None = None,  # optional [T, B], [T, B, 4], or [T, B, 4, 2] A6c draw CV
    otb_phi_state_tb: jax.Array
    | None = None,  # optional [T, B, 11] post-scan OTB state/Kuba baseline
    aivat_oos_shrink: bool = False,  # compute split lagged OOS shrinkage (gamma_chance vs gamma_state)
    lagged_w_state: jax.Array | None = None,  # optional [11] or [P, 11] lagged OTB state weights
    gamma_chance_lag: jax.Array | float | None = None,  # lagged F_{g-1} chance shrinkage in [0, 1]
    gamma_state_lag: jax.Array | float | None = None,  # lagged F_{g-1} state shrinkage in [0, 1]
    return_vr3_aux: bool = False,
) -> (
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]
):
    """Exact 1:1 CUDA VR-2 / VR-3 backward Semi-MDP trace, lagged CV subtraction, and score-weighted Gram.

    Matches `v72_rl_ops.cu:1076-1134` (`chance_cv4` trace inside GAE, NEVER touching `returns`)
    and `v72_rl_ops.cu:2494-2622` (`v72_aivat_rl_accum_gram_kernel` with `omega = 1 - sum(p^2)`
    and DR residual `adv_raw - w_q * clip(q_ch - v_exp, -adv_clip, adv_clip)`).

    VR-3 extensions (100% backwards compatible when default None/False):
    - `opp_cv4_cat_tb` and `draw_cv37_tb` append strictly zero-mean chance/opp-action columns
      entering `_rev_step` (with acting seat zeroed on `opp_cv4_cat_tb`).
    - `otb_phi_state_tb` NEVER enters `_rev_step`: applied & solved strictly post-scan at `[T, B, K_st]`
      under uncentered `w_OTB = 1 - 2 * p_old(A_t) + ||p_old||^2` (arXiv:2602.07078 Eq. 7).
    - Split OOS shrinkage (`aivat_oos_shrink=True`): computes `gamma_chance` strictly under `omega`
      on chance+opp columns ONLY and `gamma_state` separately under uncentered `w_OTB` on
      `otb_phi_state_tb` ONLY (preventing `cov_omega(y, phi_kuba) = 0` from collapsing `gamma_chance`).

    Returns `(adv_vr2_tb, gram_xtx, gram_xty, gram_cnt, vr_factor)` (or 6-tuple with `vr3_aux`
    when `return_vr3_aux=True`).
    """
    B = actor_seat_tb.shape[1]
    k_base = int(delta_ch_tb.shape[-1])
    # On kd && !td, pre-step ura-dora belongs to kyoku k (ch 0 for AIVAT-28; ch 0..2 for AIVAT-20),
    # whereas post-step AIVAT + imag_deal channels (post_start_col..k_base-1) belong strictly to
    # kyoku k+1 and must scale by vgrp_keep when V_GRP truncates kyoku k's future return.
    post_start_col = 1 if k_base >= 28 else 3

    slot_k = jnp.arange(32, dtype=jnp.int32)[None, None, :]
    lc_i32 = legal_counts_tb.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, :, None]

    need_cat = (opp_cv4_cat_tb is not None and opp_cv4_cat_tb.ndim == 3) or (
        dr_control_variate and adaptive_dr_cstar and (cstar_cat is not None)
    )
    cat_tb: jax.Array | None = None
    if need_cat:
        kind_bk = desc_bk_tb[:, :, :, 1].astype(jnp.int32)
        has_riichi = jnp.any(valid_bk & (kind_bk == 3), axis=-1)
        has_meld = jnp.any(valid_bk & (kind_bk >= 4) & (kind_bk <= 8), axis=-1)
        has_disc = jnp.any(valid_bk & ((kind_bk == 1) | (kind_bk == 2)), axis=-1)
        cat_tb = jnp.where(has_riichi, 1, jnp.where(has_meld, 2, jnp.where(has_disc, 0, 3)))

    d_parts: list[jax.Array] = [delta_ch_tb.astype(jnp.float32)]
    if opp_cv4_cat_tb is not None:
        s_act_tb = actor_seat_tb.astype(jnp.int32) & 3
        non_act_mask = jnp.arange(4, dtype=jnp.int32)[None, None, :] != s_act_tb[:, :, None]
        if opp_cv4_cat_tb.ndim == 4:
            d_opp = jnp.where(
                non_act_mask[..., None], opp_cv4_cat_tb.astype(jnp.float32), jnp.float32(0.0)
            )
        elif opp_cv4_cat_tb.ndim == 3:
            assert cat_tb is not None
            opp_abs = jnp.where(non_act_mask, opp_cv4_cat_tb.astype(jnp.float32), jnp.float32(0.0))
            cat_oh = jax.nn.one_hot(cat_tb, 4, dtype=jnp.float32)  # [T, B, 4_cat]
            d_opp = opp_abs[:, :, :, None] * cat_oh[:, :, None, :]  # [T, B, 4_abs, 4_cat]
        else:
            raise ValueError(
                f"opp_cv4_cat_tb expected ndim 3 ([T,B,4]) or 4 ([T,B,4,4]), got {opp_cv4_cat_tb.shape}"
            )
        d_parts.append(d_opp)

    if draw_cv37_tb is not None:
        d_draw_f = draw_cv37_tb.astype(jnp.float32)
        if d_draw_f.ndim == 2:
            seat_oh_tb = jax.nn.one_hot(actor_seat_tb.astype(jnp.int32) & 3, 4, dtype=jnp.float32)
            d_draw = (d_draw_f[:, :, None] * seat_oh_tb)[:, :, :, None]  # [T, B, 4, 1]
        elif d_draw_f.ndim == 3:
            d_draw = d_draw_f[:, :, :, None]  # [T, B, 4, 1]
        elif d_draw_f.ndim == 4:
            d_draw = d_draw_f  # [T, B, 4, K_draw]
        else:
            raise ValueError(
                f"draw_cv37_tb expected ndim 2, 3, or 4, got shape {draw_cv37_tb.shape}"
            )
        d_parts.append(d_draw)

    delta_all_tb = jnp.concatenate(d_parts, axis=-1) if len(d_parts) > 1 else d_parts[0]
    K_dim = int(delta_all_tb.shape[-1])
    decay = jnp.float32(gamma * gae_lambda)
    vgrp_active = bool(use_vgrp and (float(vgrp_blend) > 0.0))
    vgrp_has_rp = vgrp_active and (kyoku_vgrp_rp_abs is not None)
    vgrp_keep = jnp.float32(1.0 - min(max(float(vgrp_blend), 0.0), 1.0))
    c_inter: jax.Array | None = (
        jnp.asarray(gae_lam_inter, dtype=jnp.float32) / jnp.float32(max(float(gae_lambda), 1.0e-6))
        if ((not vgrp_active) and (gae_lam_inter is not None))
        else None
    )

    init_carry = (
        jnp.zeros((B, 4, K_dim), dtype=jnp.float32),
        jnp.zeros((B, 4, K_dim), dtype=jnp.float32),
    )
    post_col_mask = (
        (jnp.arange(K_dim, dtype=jnp.int32) >= post_start_col)
        & (jnp.arange(K_dim, dtype=jnp.int32) < k_base)
    )[None, None, :]

    def _rev_step(carry, xs):
        tr, ar = carry
        if vgrp_has_rp:
            s_t, td_t, kd_t, d_t, lc_t, vgrp_rp_t = xs
        else:
            s_t, td_t, kd_t, d_t, lc_t = xs
            vgrp_rp_t = None
        td_b = td_t[:, None, None]
        tr = jnp.where(td_b, 0.0, tr)
        ar = jnp.where(td_b, 0.0, ar)
        if vgrp_active:
            kd_only = (kd_t & (~td_t))[:, None]
            if vgrp_rp_t is not None:
                kd_vgrp = (
                    kd_only & (jnp.sum(vgrp_rp_t.astype(jnp.float32), axis=(-1, -2)) > 0.5)[:, None]
                )
            else:
                kd_vgrp = kd_only
            kd_vgrp_3 = kd_vgrp[:, :, None]
            tr = jnp.where(kd_vgrp_3, vgrp_keep * tr, tr)
            ar = jnp.where(kd_vgrp_3, vgrp_keep * ar, ar)
            if k_base > post_start_col:
                d_t = jnp.where(kd_vgrp_3 & post_col_mask, vgrp_keep * d_t, d_t)
        elif c_inter is not None:
            # VC-PPO Decoupled-GAE exact VR-2 cancellation: multiply ONLY tr by c_inter;
            # leave ar and d_t (including imag_deal_m) untouched at 1.0!
            kd_only_3 = (kd_t & (~td_t))[:, None, None]
            tr = jnp.where(kd_only_3, c_inter * tr, tr)
        ar = ar + d_t.astype(jnp.float32)
        seat_oh = jax.nn.one_hot(s_t.astype(jnp.int32) & 3, 4, dtype=jnp.float32)  # [B, 4]
        ar_s = jnp.einsum("bs,bsc->bc", seat_oh, ar)
        tr_s = jnp.einsum("bs,bsc->bc", seat_oh, tr)
        x_t = ar_s + decay * tr_s
        is_real = lc_t > 1
        x_t = jnp.where(is_real[:, None], x_t, jnp.float32(0.0))
        seat_m = (seat_oh[:, :, None] > 0.5) & is_real[:, None, None]
        tr = jnp.where(seat_m, x_t[:, None, :], tr)
        ar = jnp.where(seat_m, 0.0, ar)
        return (tr, ar), x_t

    scan_xs = (
        (actor_seat_tb, term_done_tb, kyoku_done_tb, delta_all_tb, lc_i32, kyoku_vgrp_rp_abs)
        if vgrp_has_rp
        else (actor_seat_tb, term_done_tb, kyoku_done_tb, delta_all_tb, lc_i32)
    )
    _, x_tb = lax.scan(
        _rev_step,
        init_carry,
        scan_xs,
        reverse=True,
    )

    k_state = int(otb_phi_state_tb.shape[-1]) if otb_phi_state_tb is not None else 0
    w_lag_f = w_lag.astype(jnp.float32)
    if (
        otb_phi_state_tb is not None
        and lagged_w_state is None
        and w_lag_f.shape[-1] == K_dim + k_state
    ):
        w_chance_eff = w_lag_f[..., :K_dim]
        w_state_eff: jax.Array | None = w_lag_f[..., K_dim:]
    else:
        w_chance_eff = w_lag_f
        w_state_eff = lagged_w_state.astype(jnp.float32) if lagged_w_state is not None else None

    use_multi_profile = (profile_id_tb is not None) and (w_chance_eff.ndim == 2)
    if use_multi_profile:
        assert profile_id_tb is not None
        k_prof = int(w_chance_eff.shape[0])
        pid_tb = jnp.clip(profile_id_tb.astype(jnp.int32), 0, k_prof - 1)
        w_tb = w_chance_eff[pid_tb]
        cv_chance_tb = jnp.einsum("tbc,tbc->tb", x_tb, w_tb, precision=lax.Precision.HIGHEST)
    else:
        k_prof = 0
        pid_tb = None
        cv_chance_tb = jnp.einsum("tbc,c->tb", x_tb, w_chance_eff, precision=lax.Precision.HIGHEST)

    eff_gamma_ch = (
        jnp.clip(
            jnp.asarray(gamma_chance_lag, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0)
        )
        if (aivat_oos_shrink and (gamma_chance_lag is not None))
        else jnp.float32(1.0)
    )
    eff_gamma_st = (
        jnp.clip(
            jnp.asarray(gamma_state_lag, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0)
        )
        if (aivat_oos_shrink and (gamma_state_lag is not None))
        else jnp.float32(1.0)
    )
    eff_cv_chance_tb = eff_gamma_ch * cv_chance_tb

    # Post-scan strictly A_t-independent OTB state baseline (NEVER enters _rev_step!)
    if otb_phi_state_tb is not None:
        phi_st_f = lax.stop_gradient(otb_phi_state_tb.astype(jnp.float32))
        if w_state_eff is not None:
            if use_multi_profile and (pid_tb is not None) and (w_state_eff.ndim == 2):
                b_state_tb = jnp.einsum(
                    "tbc,tbc->tb", phi_st_f, w_state_eff[pid_tb], precision=lax.Precision.HIGHEST
                )
            else:
                b_state_tb = jnp.einsum(
                    "tbc,c->tb", phi_st_f, w_state_eff, precision=lax.Precision.HIGHEST
                )
        else:
            b_state_tb = jnp.zeros_like(cv_chance_tb)
        eff_b_state_tb = eff_gamma_st * b_state_tb
    else:
        phi_st_f = None
        b_state_tb = jnp.zeros_like(cv_chance_tb)
        eff_b_state_tb = jnp.zeros_like(cv_chance_tb)

    adv_raw_f = adv_raw_tb.astype(jnp.float32)
    adv_vr2_tb = adv_raw_f + eff_cv_chance_tb + eff_b_state_tb

    p_raw = jnp.where(valid_bk, jnp.exp(old_lp_tb.astype(jnp.float32)), 0.0)
    z_old = jnp.sum(p_raw, axis=-1)
    p_old = jnp.where(
        valid_bk,
        jnp.where(
            z_old[:, :, None] > 1.0e-7, p_raw / jnp.maximum(z_old[:, :, None], 1.0e-30), p_raw
        ),
        0.0,
    )
    sum_p2 = jnp.sum(p_old * p_old, axis=-1)
    is_active = (lc_i32 >= 2) & hero_tb.astype(jnp.bool_)
    omega = jnp.where(is_active, jnp.maximum(0.0, 1.0 - sum_p2), 0.0)
    cl_safe = jnp.clip(ch_local_tb.astype(jnp.int32), 0, 31)
    ch_mask = slot_k == cl_safe[:, :, None]
    p_old_ch = jnp.sum(jnp.where(ch_mask, p_old, 0.0), axis=-1)
    # OTB logit-energy weight ||e_{A_t} - pi_old||_2^2 = 1 - 2*pi_old(A_t) + ||pi_old||^2 (2602.07078 Eq. 7)
    w_otb = jnp.where(
        is_active,
        jnp.maximum(jnp.float32(0.0), jnp.float32(1.0) - jnp.float32(2.0) * p_old_ch + sum_p2),
        jnp.float32(0.0),
    )

    target_adv = adv_raw_f
    if dr_control_variate:
        q_f = q_priv_tb.astype(jnp.float32)
        v_exp = jnp.sum(p_old * q_f, axis=-1)
        q_ch = jnp.sum(jnp.where(ch_mask, q_f, 0.0), axis=-1)
        a_q_ch = q_ch - v_exp
        if adv_clip > 0.0:
            a_q_ch = jnp.clip(a_q_ch, -float(adv_clip), float(adv_clip))
        if dr_phi_ch is not None:
            a_q_ch = a_q_ch * lax.stop_gradient(dr_phi_ch.astype(jnp.float32))
        elif float(dr_p_gate_p0) > 0.0:
            phi_ch = lax.stop_gradient(
                jnp.minimum(jnp.float32(1.0), p_old_ch / jnp.float32(dr_p_gate_p0))
            )
            a_q_ch = a_q_ch * phi_ch
        aq_f = jnp.asarray(alpha_q, dtype=jnp.float32)
        if adaptive_dr_cstar and (cstar_cat is not None):
            assert cat_tb is not None
            w_q = jnp.minimum(aq_f, cstar_cat.astype(jnp.float32)[cat_tb])
            target_adv = jnp.where(aq_f > 1.0e-6, target_adv - w_q * a_q_ch, target_adv)
        else:
            target_adv = jnp.where(aq_f > 1.0e-6, target_adv - aq_f * a_q_ch, target_adv)

    p_oh: jax.Array | None = None
    if use_multi_profile and (pid_tb is not None):
        p_oh = jax.nn.one_hot(pid_tb, k_prof, dtype=jnp.float32)
        w_pk = p_oh * omega[:, :, None]
        gram_xtx = jnp.einsum("tbp,tbc,tbd->pcd", w_pk, x_tb, x_tb, precision=lax.Precision.HIGHEST)
        gram_xty = jnp.einsum(
            "tbp,tbc,tb->pc", w_pk, x_tb, -target_adv, precision=lax.Precision.HIGHEST
        )
        gram_cnt = jnp.sum(w_pk, axis=(0, 1))
        total_cnt = jnp.sum(gram_cnt)
    else:
        x_w = x_tb * omega[:, :, None]
        xtx_per_t = jnp.einsum("tbc,tbd->tcd", x_w, x_tb, precision=lax.Precision.HIGHEST)
        gram_xtx = jnp.sum(xtx_per_t, axis=0)
        xty_per_t = jnp.einsum("tbc,tb->tc", x_w, -target_adv, precision=lax.Precision.HIGHEST)
        gram_xty = jnp.sum(xty_per_t, axis=0)
        gram_cnt = jnp.sum(jnp.sum(omega, axis=1), axis=0)
        total_cnt = gram_cnt

    y_raw = target_adv
    y_after_chance = target_adv + eff_cv_chance_tb
    inv_cnt = 1.0 / jnp.maximum(total_cnt, 1.0e-12)
    m_raw = jnp.sum(omega * y_raw) * inv_cnt
    m_vr2 = jnp.sum(omega * y_after_chance) * inv_cnt
    v_raw = jnp.sum(omega * (y_raw - m_raw) ** 2) * inv_cnt
    v_vr2 = jnp.sum(omega * (y_after_chance - m_vr2) ** 2) * inv_cnt
    vr_factor = jnp.where(
        (total_cnt > 1.0e-6) & (v_vr2 > 1.0e-12),
        v_raw / jnp.maximum(v_vr2, 1.0e-12),
        jnp.float32(1.0),
    )

    if not return_vr3_aux:
        return adv_vr2_tb, gram_xtx, gram_xty, gram_cnt, vr_factor

    # Split OOS shrinkage: gamma_chance under omega on chance+opp ONLY; gamma_state under uncentered w_OTB ONLY
    m_cv_ch = jnp.sum(omega * cv_chance_tb) * inv_cnt
    cov_oos_ch = jnp.sum(omega * (y_raw - m_raw) * (cv_chance_tb - m_cv_ch))
    var_oos_ch = jnp.sum(omega * (cv_chance_tb - m_cv_ch) ** 2)
    gamma_chance = jnp.where(
        (total_cnt > 1.0e-6) & (var_oos_ch > 1.0e-12),
        jnp.clip(
            -cov_oos_ch / (var_oos_ch + jnp.float32(1.0e-8)), jnp.float32(0.0), jnp.float32(1.0)
        ),
        jnp.float32(0.0),
    )

    otb_tot_cnt = jnp.sum(w_otb)
    cov_oos_st = jnp.sum(w_otb * y_after_chance * b_state_tb)
    var_oos_st = jnp.sum(w_otb * b_state_tb * b_state_tb)
    gamma_state = jnp.where(
        (otb_tot_cnt > 1.0e-6) & (var_oos_st > 1.0e-12),
        jnp.clip(
            -cov_oos_st / (var_oos_st + jnp.float32(1.0e-8)), jnp.float32(0.0), jnp.float32(1.0)
        ),
        jnp.float32(0.0),
    )
    y_full = y_after_chance + eff_b_state_tb
    v_otb_raw = jnp.sum(w_otb * y_raw * y_raw)
    v_otb_full = jnp.sum(w_otb * y_full * y_full)
    vr_factor_otb = jnp.where(
        (otb_tot_cnt > 1.0e-6) & (v_otb_full > 1.0e-12),
        v_otb_raw / jnp.maximum(v_otb_full, jnp.float32(1.0e-12)),
        jnp.float32(1.0),
    )

    vr3_aux: dict[str, jax.Array] = {
        "gamma_chance": gamma_chance,
        "cov_oos_chance": cov_oos_ch,
        "var_oos_chance": var_oos_ch,
        "gamma_state": gamma_state,
        "cov_oos_state": cov_oos_st,
        "var_oos_state": var_oos_st,
        "vr_factor_otb": vr_factor_otb,
        "state_cnt": otb_tot_cnt,
    }
    if phi_st_f is not None:
        if use_multi_profile and (p_oh is not None):
            w_otb_pk = p_oh * w_otb[:, :, None]
            vr3_aux["state_xtx"] = jnp.einsum(
                "tbp,tbc,tbd->pcd", w_otb_pk, phi_st_f, phi_st_f, precision=lax.Precision.HIGHEST
            )
            vr3_aux["state_xty"] = jnp.einsum(
                "tbp,tbc,tb->pc",
                w_otb_pk,
                phi_st_f,
                -y_after_chance,
                precision=lax.Precision.HIGHEST,
            )
            vr3_aux["state_cnt"] = jnp.sum(w_otb_pk, axis=(0, 1))
        else:
            phi_w = phi_st_f * w_otb[:, :, None]
            vr3_aux["state_xtx"] = jnp.einsum(
                "tbc,tbd->cd", phi_w, phi_st_f, precision=lax.Precision.HIGHEST
            )
            vr3_aux["state_xty"] = jnp.einsum(
                "tbc,tb->c", phi_w, -y_after_chance, precision=lax.Precision.HIGHEST
            )
    return adv_vr2_tb, gram_xtx, gram_xty, gram_cnt, vr_factor, vr3_aux
