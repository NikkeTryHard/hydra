"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

from typing import Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
from jax import lax

from .rank4_distill_losses import (
    _barrel_left_roll_axis1_4,
    _barrel_right_roll_last4,
    _gather_seat4_f32,
)


class GaeOutputs(NamedTuple):
    adv_td: jax.Array  # [T, B] f32
    returns: jax.Array  # [T, B] f32
    rank4_soft_tgt: jax.Array  # [T, B, 4, 4] f32 (actor-relative)
    hlgauss_tgt: jax.Array  # [T, B] f32
    hlgauss_mask: jax.Array  # [T, B] f32


@overload
def compute_semimdp_gae(
    *,
    actor_seat: jax.Array,
    rewards4: jax.Array,
    ds4_pts: jax.Array,
    term_done: jax.Array,
    kyoku_done: jax.Array,
    term_rank4_abs: jax.Array,
    v_exp: jax.Array,
    q_chosen: jax.Array,
    boot_rp_abs: jax.Array,
    u4: jax.Array,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lambda_critic: float = 1.0,
    gae_lam_inter: jax.Array | float | None = None,
    use_q_boost: bool = True,
    boot_v_exp_abs: jax.Array | None = None,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    vgrp_blend: float = 1.0,
    q_beh_is_ratio: jax.Array | None = None,
    v_exp4_rel: jax.Array | None = None,
    q_chosen4_rel: jax.Array | None = None,
    opp_cv_scale: float | jax.Array = 1.0,
    u4_seat_b44: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_opp_cv_trace: Literal[False] = False,
) -> GaeOutputs: ...


@overload
def compute_semimdp_gae(
    *,
    actor_seat: jax.Array,
    rewards4: jax.Array,
    ds4_pts: jax.Array,
    term_done: jax.Array,
    kyoku_done: jax.Array,
    term_rank4_abs: jax.Array,
    v_exp: jax.Array,
    q_chosen: jax.Array,
    boot_rp_abs: jax.Array,
    u4: jax.Array,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lambda_critic: float = 1.0,
    gae_lam_inter: jax.Array | float | None = None,
    use_q_boost: bool = True,
    boot_v_exp_abs: jax.Array | None = None,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    vgrp_blend: float = 1.0,
    q_beh_is_ratio: jax.Array | None = None,
    v_exp4_rel: jax.Array | None = None,
    q_chosen4_rel: jax.Array | None = None,
    opp_cv_scale: float | jax.Array = 1.0,
    u4_seat_b44: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_opp_cv_trace: Literal[True],
) -> tuple[GaeOutputs, jax.Array]: ...


def compute_semimdp_gae(
    *,
    actor_seat: jax.Array,  # [T, B] int32 (0..3)
    rewards4: jax.Array,  # [T, B, 4] f32 (absolute seat rewards)
    ds4_pts: jax.Array,  # [T, B, 4] f32 (absolute seat score delta in points)
    term_done: jax.Array,  # [T, B] bool
    kyoku_done: jax.Array,  # [T, B] bool
    term_rank4_abs: jax.Array,  # [T, B, 4] int32 (final rank 0..3 per absolute seat)
    v_exp: jax.Array,  # [T, B] f32 (E_{beh}[Q_priv])
    q_chosen: jax.Array,  # [T, B] f32 (Q_priv(a_ch))
    boot_rp_abs: jax.Array,  # [B, 4, 4] f32 (post-horizon privq_ema rank probs, absolute seats)
    u4: jax.Array,  # [4] f32
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lambda_critic: float = 1.0,
    gae_lam_inter: jax.Array | float | None = None,
    use_q_boost: bool = True,
    boot_v_exp_abs: jax.Array
    | None = None,  # optional [B, 4] f32 (VR-1C unified Q_scorer bootstrap)
    kyoku_vgrp_rp_abs: jax.Array
    | None = None,  # optional [T, B, 4, 4] f32 stationary kyoku-end V_GRP
    vgrp_blend: float = 1.0,
    q_beh_is_ratio: jax.Array
    | None = None,  # optional [T, B] f32 per-step p_old(a_t) / q_beh(a_t) V-trace cut
    v_exp4_rel: jax.Array
    | None = None,  # optional [T, B, 4] f32 (VR-1C 4-seat QBoost E_{beh}[Q^(r)])
    q_chosen4_rel: jax.Array
    | None = None,  # optional [T, B, 4] f32 (VR-1C 4-seat QBoost Q^(r)(a_ch))
    opp_cv_scale: float | jax.Array = 1.0,  # smooth scale (e.g. lagged cstar_opp * alpha_q)
    u4_seat_b44: jax.Array
    | None = None,  # optional [B, 4_abs, 4_rank] f32 per-seat multi-utility payoff vectors
    legal_counts: jax.Array
    | None = None,  # optional [T, B] int32; lc<=1 forced turns skip V_priv bootstrap & lam decay
    return_opp_cv_trace: bool = False,
) -> GaeOutputs | tuple[GaeOutputs, jax.Array]:
    """Exact reverse-time 4-seat Semi-MDP VC-PPO Decoupled-GAE & Q-Boosting (arXiv:2503.01491)."""
    B = actor_seat.shape[1]
    u4_f = u4.astype(jnp.float32)
    u4_eff = u4_seat_b44.astype(jnp.float32) if u4_seat_b44 is not None else u4_f[None, None, :]
    use_vgrp = (kyoku_vgrp_rp_abs is not None) and (float(vgrp_blend) > 0.0)
    use_is_trace = q_beh_is_ratio is not None
    use_qb4 = (v_exp4_rel is not None) and (q_chosen4_rel is not None)
    use_lc_skip = legal_counts is not None
    opp_cv_s: jax.Array | None = jnp.asarray(opp_cv_scale, dtype=jnp.float32) if use_qb4 else None
    vgrp_b = float(min(max(vgrp_blend, 0.0), 1.0))
    use_c_inter = (not use_vgrp) and (gae_lam_inter is not None)
    c_inter: jax.Array | None = (
        jnp.asarray(gae_lam_inter, dtype=jnp.float32) / jnp.float32(max(float(gae_lambda), 1.0e-6))
        if use_c_inter
        else None
    )
    if boot_v_exp_abs is not None:
        init_nv = boot_v_exp_abs.astype(jnp.float32)  # [B, 4]
    else:
        init_nv = jnp.sum(boot_rp_abs * u4_eff, axis=-1)  # [B, 4]
    init_carry_base = (
        jnp.zeros((B, 4), dtype=jnp.float32),  # gae_a[B, 4] (Actor)
        jnp.zeros((B, 4), dtype=jnp.float32),  # gae_c[B, 4] (Critic, lam_critic=1.0 untruncated)
        init_nv,  # nv[B, 4]
        jnp.zeros((B, 4), dtype=jnp.float32),  # ar[B, 4]
        boot_rp_abs.astype(jnp.float32),  # rp[B, 4, 4]
        jnp.zeros((B, 4), dtype=jnp.float32),  # kp[B, 4]
        jnp.zeros((B, 4), dtype=jnp.bool_),  # kres_mask[B, 4]
        jnp.ones((B, 4), dtype=jnp.float32),  # c_next[B, 4] (V-trace cut for next step of seat)
    )
    init_carry: tuple[jax.Array, ...] = (
        init_carry_base
        + (
            jnp.zeros((B, 4), dtype=jnp.float32),  # opp_cv_ar[B, 4] (actor-only opponent CV ar)
            jnp.zeros((B, 4), dtype=jnp.float32),  # opp_cv_gae[B, 4] (actor-only opponent CV gae)
        )
        if use_qb4
        else init_carry_base
    )

    seat_ar = jnp.arange(4, dtype=jnp.int32)[None, :]  # [1, 4]

    def _rev_step(carry, xs):
        if use_qb4:
            gae_a, gae_c, nv, ar, rp, kp, kres, c_next, opp_cv_ar, opp_cv_gae = carry
        else:
            gae_a, gae_c, nv, ar, rp, kp, kres, c_next = carry
            opp_cv_ar = None
            opp_cv_gae = None
        s_t, rew_t, ds_t, tdone_t, kdone_t, trk_t, v_t, q_t = xs[:8]
        xs_idx = 8
        if use_vgrp:
            vgrp_rp_t = xs[xs_idx]
            xs_idx += 1
        else:
            vgrp_rp_t = None
        if use_is_trace:
            is_rat_t = xs[xs_idx]
            xs_idx += 1
        else:
            is_rat_t = None
        if use_qb4:
            ve4_t = xs[xs_idx]
            qc4_t = xs[xs_idx + 1]
            xs_idx += 2
        else:
            ve4_t = None
            qc4_t = None
        if use_lc_skip:
            lc_t = xs[xs_idx]
            is_forced = lc_t.astype(jnp.int32) <= 1
        else:
            is_forced = None

        # 1. Terminal hanchan reset
        td_b = tdone_t[:, None]  # [B, 1]
        gae_a = jnp.where(td_b, 0.0, gae_a)
        gae_c = jnp.where(td_b, 0.0, gae_c)
        nv = jnp.where(td_b, 0.0, nv)
        ar = jnp.where(td_b, 0.0, ar)
        if use_qb4 and (opp_cv_ar is not None) and (opp_cv_gae is not None):
            opp_cv_ar = jnp.where(td_b, 0.0, opp_cv_ar)
            opp_cv_gae = jnp.where(td_b, 0.0, opp_cv_gae)
        if use_is_trace:
            c_next = jnp.where(td_b, jnp.float32(1.0), c_next)
        term_oh = jax.nn.one_hot(jnp.clip(trk_t, 0, 3), 4, dtype=jnp.float32)  # [B, 4, 4]
        rp = jnp.where(td_b[:, :, None], term_oh, rp)

        # 2. Kyoku boundary reset (+ optional V_GRP or VC-PPO Decoupled-GAE c_inter on gae_a ONLY)
        is_kyoku = (tdone_t | kdone_t)[:, None]  # [B, 1]
        kp = jnp.where(is_kyoku, 0.0, kp)
        kres = jnp.where(is_kyoku, True, kres)
        if use_vgrp and (vgrp_rp_t is not None):
            kd_only = (kdone_t & (~tdone_t))[:, None]  # [B, 1]
            vgrp_rp_f = vgrp_rp_t.astype(jnp.float32)
            kd_vgrp = kd_only & (jnp.sum(vgrp_rp_f, axis=(-1, -2)) > 0.5)[:, None]
            vgrp_u = jnp.sum(vgrp_rp_f * u4_eff, axis=-1)  # [B, 4]
            gae_a = jnp.where(kd_vgrp, (1.0 - vgrp_b) * gae_a, gae_a)
            gae_c = jnp.where(kd_vgrp, (1.0 - vgrp_b) * gae_c, gae_c)
            nv = jnp.where(kd_vgrp, (1.0 - vgrp_b) * nv + vgrp_b * vgrp_u, nv)
            # P0-08: scale accumulated un-visited future rewards `ar` alongside gae/nv/rp so
            # `< 4`-turn terminal kyokus never double-count `term_u + vgrp_u` (2.16x return bug!).
            ar = jnp.where(kd_vgrp, (1.0 - vgrp_b) * ar, ar)
            if use_qb4 and (opp_cv_ar is not None) and (opp_cv_gae is not None):
                opp_cv_ar = jnp.where(kd_vgrp, (1.0 - vgrp_b) * opp_cv_ar, opp_cv_ar)
                opp_cv_gae = jnp.where(kd_vgrp, (1.0 - vgrp_b) * opp_cv_gae, opp_cv_gae)
            rp = jnp.where(
                kd_vgrp[:, :, None],
                (1.0 - vgrp_b) * rp + vgrp_b * vgrp_rp_f,
                rp,
            )
        elif c_inter is not None:
            kd_only = (kdone_t & (~tdone_t))[:, None]  # [B, 1]
            # Multiply ONLY actor gae_a (and actor-only opp_cv_gae) by exact c_inter = lam_inter / lam_intra;
            # leave critic gae_c, nv, ar, opp_cv_ar, and rp untouched at 1.0 (zero bias + exact VR-2 match).
            gae_a = jnp.where(kd_only, c_inter * gae_a, gae_a)
            if use_qb4 and (opp_cv_gae is not None):
                opp_cv_gae = jnp.where(kd_only, c_inter * opp_cv_gae, opp_cv_gae)

        # 3. Accumulate all 4 seats' rewards & kyoku score deltas
        ar = ar + rew_t
        kp = kp + ds_t

        # 4. Acting seat s_t Decoupled-GAE / Q-Boosting update (+ V-trace cut when q_beh_is_ratio set)
        # Pure-VPU zero-gather masks: `s_gather` preserves exact JAX clip+neg-wrap semantics for any
        # out-of-range s_t while `seat_mask` matches `one_hot(s_t, 4)` (all-False for out-of-range).
        s_i32 = s_t.astype(jnp.int32)
        s_gather = jnp.clip(jnp.where(s_i32 < 0, s_i32 + 4, s_i32), 0, 3)
        m_s_bool = seat_ar == s_gather[:, None]  # [B, 4] bool
        ar_s = _gather_seat4_f32(ar, m_s_bool)
        nv_s = _gather_seat4_f32(nv, m_s_bool)
        gae_a_s = _gather_seat4_f32(gae_a, m_s_bool)
        gae_c_s = _gather_seat4_f32(gae_c, m_s_bool)
        if use_is_trace:
            c_next_s = _gather_seat4_f32(c_next, m_s_bool)
            gae_a_eff = c_next_s * gae_a_s
            gae_c_eff = c_next_s * gae_c_s
        else:
            c_next_s = None
            gae_a_eff = gae_a_s
            gae_c_eff = gae_c_s

        if use_q_boost:
            delta_plus = ar_s + gamma * nv_s - q_t
            trace_a = delta_plus + (gamma * gae_lambda) * gae_a_eff
            trace_c = delta_plus + (gamma * gae_lambda_critic) * gae_c_eff
            adv_t = (q_t - v_t) + trace_a
            ret_t = q_t + trace_c
        else:
            delta = ar_s + gamma * nv_s - v_t
            trace_a = delta + (gamma * gae_lambda) * gae_a_eff
            trace_c = delta + (gamma * gae_lambda_critic) * gae_c_eff
            adv_t = trace_a
            ret_t = trace_c + v_t

        # 5. Update ONLY acting seat s_t on real decision turns (lc >= 2); forced lc <= 1
        # post-Riichi tsumogiri ticks pass rewards & VR-2 CVs straight through without
        # bootstrapping OOD V_priv(s_t) or applying spurious gae_lambda decay.
        seat_mask = seat_ar == s_i32[:, None]  # [B, 4] bool
        if is_forced is not None:
            adv_t = jnp.where(is_forced, jnp.float32(0.0), adv_t)
            ret_t = jnp.where(
                is_forced,
                ar_s + gamma * nv_s + (gamma * gae_lambda_critic) * gae_c_eff,
                ret_t,
            )
            seat_mask = seat_mask & (~is_forced[:, None])
        gae_a = jnp.where(seat_mask, trace_a[:, None], gae_a)
        gae_c = jnp.where(seat_mask, trace_c[:, None], gae_c)
        ar = jnp.where(seat_mask, 0.0, ar)
        nv = jnp.where(seat_mask, v_t[:, None], nv)
        if use_is_trace and (is_rat_t is not None):
            c_t = jnp.minimum(
                jnp.float32(1.0), jnp.maximum(is_rat_t.astype(jnp.float32), jnp.float32(0.0))
            )
            c_next = jnp.where(seat_mask, c_t[:, None], c_next)

        opp_trace_unit: jax.Array | None = None
        if (
            use_qb4
            and (opp_cv_ar is not None)
            and (opp_cv_gae is not None)
            and (ve4_t is not None)
            and (qc4_t is not None)
            and (opp_cv_s is not None)
        ):
            # P0-4 Decoupled Actor-Only 4-Seat All-Ply Q-Boosting (mirror of VR-2):
            # Opponent action-sampling CVs flow strictly through actor-only (opp_cv_ar, opp_cv_gae)
            # and are added ONLY to adv_t — NEVER to critic returns ret_t or gae_c!
            opp_cv_ar_s = _gather_seat4_f32(opp_cv_ar, m_s_bool)
            opp_cv_gae_s = _gather_seat4_f32(opp_cv_gae, m_s_bool)
            opp_cv_gae_eff = (c_next_s * opp_cv_gae_s) if (c_next_s is not None) else opp_cv_gae_s
            opp_trace_unit = opp_cv_ar_s + (gamma * gae_lambda) * opp_cv_gae_eff
            if is_forced is not None:
                opp_trace_unit = jnp.where(is_forced, jnp.float32(0.0), opp_trace_unit)
            adv_t = adv_t + opp_cv_s * opp_trace_unit
            opp_cv_ar = jnp.where(seat_mask, 0.0, opp_cv_ar)
            opp_cv_gae = jnp.where(seat_mask, opp_trace_unit[:, None], opp_cv_gae)

            valid_seat = (s_i32 >= 0) & (s_i32 < 4)
            if is_forced is not None:
                valid_seat = valid_seat & (~is_forced)
            s_safe = jnp.where(valid_seat, s_i32 & 3, 0)
            opp_mask4 = jnp.asarray((0.0, 1.0, 1.0, 1.0), dtype=jnp.float32)[None, :]
            d_rel4_unit = (qc4_t.astype(jnp.float32) - ve4_t.astype(jnp.float32)) * opp_mask4
            d_rel4_unit = jnp.where(valid_seat[:, None], d_rel4_unit, jnp.float32(0.0))
            d_abs4_unit = _barrel_right_roll_last4(d_rel4_unit, s_safe)  # [B, 4]
            opp_cv_ar = opp_cv_ar - d_abs4_unit

        # 6. Rotate rp from absolute seats to actor-relative seats [B, 4, 4] (pure VPU barrel roll)
        rk4_rel = _barrel_left_roll_axis1_4(rp, s_i32)  # [B, 4, 4]
        hlg_tgt = _gather_seat4_f32(kp, m_s_bool)
        hlg_mask = jnp.any(m_s_bool & kres, axis=1).astype(jnp.float32)

        next_carry: tuple[jax.Array, ...] = (
            (gae_a, gae_c, nv, ar, rp, kp, kres, c_next, opp_cv_ar, opp_cv_gae)
            if (use_qb4 and (opp_cv_ar is not None) and (opp_cv_gae is not None))
            else (gae_a, gae_c, nv, ar, rp, kp, kres, c_next)
        )
        if return_opp_cv_trace and (opp_trace_unit is not None):
            return next_carry, (adv_t, ret_t, rk4_rel, hlg_tgt, hlg_mask, opp_trace_unit)
        return next_carry, (adv_t, ret_t, rk4_rel, hlg_tgt, hlg_mask)

    scan_xs_list: list[jax.Array] = [
        actor_seat,
        rewards4,
        ds4_pts,
        term_done,
        kyoku_done,
        term_rank4_abs,
        v_exp,
        q_chosen,
    ]
    if use_vgrp:
        assert kyoku_vgrp_rp_abs is not None
        scan_xs_list.append(kyoku_vgrp_rp_abs)
    if use_is_trace:
        assert q_beh_is_ratio is not None
        scan_xs_list.append(q_beh_is_ratio)
    if use_qb4:
        assert v_exp4_rel is not None and q_chosen4_rel is not None
        scan_xs_list.append(v_exp4_rel)
        scan_xs_list.append(q_chosen4_rel)
    if use_lc_skip:
        assert legal_counts is not None
        scan_xs_list.append(legal_counts)
    scan_xs = tuple(scan_xs_list)
    _, scan_out = lax.scan(
        _rev_step,
        init_carry,
        scan_xs,
        reverse=True,
    )
    if return_opp_cv_trace and use_qb4:
        adv_td, returns, rank4_soft_tgt, hlgauss_tgt, hlgauss_mask, opp_cv_unit_tb = scan_out
        return (
            GaeOutputs(
                adv_td=adv_td,
                returns=returns,
                rank4_soft_tgt=rank4_soft_tgt,
                hlgauss_tgt=hlgauss_tgt,
                hlgauss_mask=hlgauss_mask,
            ),
            opp_cv_unit_tb,
        )
    adv_td, returns, rank4_soft_tgt, hlgauss_tgt, hlgauss_mask = scan_out
    gae_out = GaeOutputs(
        adv_td=adv_td,
        returns=returns,
        rank4_soft_tgt=rank4_soft_tgt,
        hlgauss_tgt=hlgauss_tgt,
        hlgauss_mask=hlgauss_mask,
    )
    if return_opp_cv_trace:
        return gae_out, jnp.zeros_like(adv_td)
    return gae_out
