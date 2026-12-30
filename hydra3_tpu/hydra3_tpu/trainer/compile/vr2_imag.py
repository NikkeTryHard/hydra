from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...config import PUBLIC_WIRE_WIDTH, SEQ_LEN, VR2_AIVAT_CHANNELS, VR2_RIDGE_DIM
from ...kernels.stem_pack_3g_packed_vmem import TOK_META_ROWS as _TOK_META_ROWS
from ...model import ParamsDict, forward_model
from ...rl_loss import apply_crn_group_loo, compute_vr2_trace_and_gram
from ..constants_sampling import _fn_accepts_kwarg
from ..infer_params import BootValInferParams, _as_params_dict
from ..packets import PackedRolloutGroup
from ..raw_views import _build_otb_phi_state_tb
from .compiled_fns import CompileInputs


@dataclass
class Vr2ImagFns:
    imag_ch20_scatter_add_fn: Any
    imag_ch20_std_fn: Any
    imag_deal_val_chunk_fn: Any
    vr2_apply_and_gram_fn: Any


def build_vr2_imag(
    inputs: CompileInputs,
    *,
    B_micro: Any,
    Bc: Any,
    n_grp_total: Any,
    privq_cfg: Any,
    rkops: Any,
    rl_cfg: Any,
    u4: Any,
    use_vr3_otb: Any,
) -> Vr2ImagFns:
    vr2_apply_and_gram_fn: Any = None
    imag_deal_val_chunk_fn: Any = None
    imag_ch20_scatter_add_fn: Any = None
    imag_ch20_std_fn: Any = None
    if inputs._use_vr2:
        num_cohorts_v = rl_cfg.num_cohorts
        T_v = rl_cfg.horizon
        B_tot_v = num_cohorts_v * Bc

        use_vr2_prof = inputs._use_vr2_by_profile
        mu_k_vr2 = inputs._mu_k

        @jax.jit
        def _vr2_apply_and_gram_impl(
            adv_raw_all: jax.Array,  # [n_grp_total, B_micro] f32
            pkts_all: PackedRolloutGroup,
            ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
            old_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
            q_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
            hero_all: jax.Array,  # [n_grp_total, B_micro] bool
            term_done_ns: jax.Array,  # [n_steps, Bc] bool
            kyoku_done_ns: jax.Array,  # [n_steps, Bc] bool
            delta_ch_ctb: jax.Array,  # [C, T, Bc, 4, 20] f32 (or legacy [..., 21])
            w_lag_21: jax.Array,  # [21] f32 (or [K, 21] f32 when multi-utility K > 1)
            alpha_q_d: jax.Array,  # scalar f32
            cstar_cat_d: jax.Array,  # [4] f32
            crn_key_ns: jax.Array | None = None,  # optional [n_steps, Bc] i32 (crn_group==4)
            crn_beta_lag_d: jax.Array | None = None,  # optional [] f32
            ch20_ctb: jax.Array | None = None,  # optional [C, T, Bc, 4] f32 opening-deal ch 20
            kyoku_vgrp_rp_ns: jax.Array | None = None,  # optional [n_steps, Bc, 4, 4] f32
            gae_lam_inter_d: jax.Array | None = None,  # optional scalar f32 Decoupled-GAE lam_inter
            prof_seat_ns: jax.Array
            | None = None,  # optional [n_steps, Bc, 4] i32 (multi-utility K > 1)
            opp_cv4_cat_tb: jax.Array | None = None,  # optional [T, B, 4] f32 (A6b)
            draw_cv37_tb: jax.Array | None = None,  # optional [T, B, 4, 2] f32 (A6c)
            v_state_all: jax.Array | None = None,  # optional [n_grp_total, B_micro] f32 (OTB)
            w_state_lag_d: jax.Array | None = None,  # optional [11] f32 lagged OTB weights
            gamma_chance_lag_d: jax.Array | None = None,  # optional [] f32 lagged OOS chance gate
            gamma_state_lag_d: jax.Array | None = None,  # optional [] f32 lagged OOS state gate
        ):
            def _merge_ctb(x: jax.Array) -> jax.Array:
                x = jnp.swapaxes(x, 0, 1)
                return x.reshape((T_v, B_tot_v) + x.shape[3:])

            def _unmerge_tb(x: jax.Array) -> jax.Array:
                x = x.reshape((T_v, num_cohorts_v, Bc) + x.shape[2:])
                x = jnp.swapaxes(x, 0, 1)
                return x.reshape((n_grp_total, B_micro) + x.shape[3:])

            def _hero_mean_std(x_tb: jax.Array) -> tuple[jax.Array, jax.Array]:
                hf = hero_tb.astype(jnp.float32)
                hn = jnp.maximum(jnp.sum(hf), jnp.float32(1.0))
                mu = jnp.sum(x_tb * hf) / hn
                var = jnp.sum(((x_tb - mu) ** 2) * hf) / hn
                return mu, jnp.sqrt(jnp.maximum(var, jnp.float32(0.0)))

            adv_raw_tb = _merge_ctb(adv_raw_all.reshape(num_cohorts_v, T_v, Bc))
            seat_tb = _merge_ctb(pkts_all.actor_seat.reshape(num_cohorts_v, T_v, Bc))
            td_tb = _merge_ctb(term_done_ns.reshape(num_cohorts_v, T_v, Bc))
            kd_tb = _merge_ctb(kyoku_done_ns.reshape(num_cohorts_v, T_v, Bc))
            hero_tb = _merge_ctb(hero_all.reshape(num_cohorts_v, T_v, Bc))
            lc_tb = _merge_ctb(pkts_all.legal_counts.reshape(num_cohorts_v, T_v, Bc))
            dbk_tb = _merge_ctb(pkts_all.desc_bk.reshape(num_cohorts_v, T_v, Bc, 32, 16))
            old_tb = _merge_ctb(old_all.reshape(num_cohorts_v, T_v, Bc, 32))
            q_tb = _merge_ctb(q_all.reshape(num_cohorts_v, T_v, Bc, 32))
            ch_tb = _merge_ctb(ch_local_all.reshape(num_cohorts_v, T_v, Bc))
            dch_in_tb = _merge_ctb(delta_ch_ctb)
            if dch_in_tb.shape[-1] in (VR2_AIVAT_CHANNELS, 28):
                ch20_tb = (
                    _merge_ctb(ch20_ctb)[..., None]
                    if ch20_ctb is not None
                    else jnp.zeros((T_v, B_tot_v, 4, 1), dtype=dch_in_tb.dtype)
                )
                dch_tb = jnp.concatenate([dch_in_tb, ch20_tb], axis=-1)
            else:
                dch_tb = dch_in_tb
            vgrp_rp_tb_v = (
                _merge_ctb(kyoku_vgrp_rp_ns.reshape(num_cohorts_v, T_v, Bc, 4, 4))
                if kyoku_vgrp_rp_ns is not None
                else None
            )
            otb_phi_state_tb: jax.Array | None = None
            if use_vr3_otb:
                if pkts_all.tok_meta_bf16 is not None:
                    tok_pub_tb_v = _merge_ctb(
                        pkts_all.tok_meta_bf16.reshape(num_cohorts_v, T_v, Bc, _TOK_META_ROWS, 128)
                    )
                else:
                    assert pkts_all.tok_pub_bf16 is not None
                    tok_pub_tb_v = _merge_ctb(
                        pkts_all.tok_pub_bf16.reshape(
                            num_cohorts_v, T_v, Bc, SEQ_LEN, PUBLIC_WIRE_WIDTH
                        )
                    )
                v_st_tb_v = (
                    _merge_ctb(v_state_all.reshape(num_cohorts_v, T_v, Bc))
                    if v_state_all is not None
                    else None
                )
                otb_phi_state_tb = _build_otb_phi_state_tb(
                    tok_pub_tb_v,
                    dbk_tb,
                    lc_tb,
                    old_tb,
                    q_tb,
                    v_st_tb_v,
                    cstar_cat_d if rl_cfg.adaptive_dr_cstar else None,
                )
            vr3_kw: dict[str, Any] = {}
            if (opp_cv4_cat_tb is not None) and _fn_accepts_kwarg(
                compute_vr2_trace_and_gram, "opp_cv4_cat_tb"
            ):
                vr3_kw["opp_cv4_cat_tb"] = opp_cv4_cat_tb
            if (draw_cv37_tb is not None) and _fn_accepts_kwarg(
                compute_vr2_trace_and_gram, "draw_cv37_tb"
            ):
                vr3_kw["draw_cv37_tb"] = draw_cv37_tb
            if (otb_phi_state_tb is not None) and _fn_accepts_kwarg(
                compute_vr2_trace_and_gram, "otb_phi_state_tb"
            ):
                vr3_kw["otb_phi_state_tb"] = otb_phi_state_tb
            use_vr3_aux_in = inputs._use_vr3_aux
            if bool(getattr(rl_cfg, "aivat_oos_shrink", False)) and _fn_accepts_kwarg(
                compute_vr2_trace_and_gram, "aivat_oos_shrink"
            ):
                vr3_kw["aivat_oos_shrink"] = True
                if gamma_chance_lag_d is not None:
                    vr3_kw["gamma_chance_lag"] = gamma_chance_lag_d
                if gamma_state_lag_d is not None:
                    vr3_kw["gamma_state_lag"] = gamma_state_lag_d
            if (w_state_lag_d is not None) and _fn_accepts_kwarg(
                compute_vr2_trace_and_gram, "lagged_w_state"
            ):
                vr3_kw["lagged_w_state"] = w_state_lag_d
            if use_vr3_aux_in:
                vr3_kw["return_vr3_aux"] = True

            if (
                use_vr2_prof
                and (prof_seat_ns is not None)
                and (w_lag_21.ndim == 2)
                and (not vr3_kw)
                and (dch_tb.shape[-1] == VR2_RIDGE_DIM)
            ):
                # Profile-indexed VR-2 trace & [K, 21, 21] Gram accumulation (exact parity with compute_vr2_trace_and_gram)
                k_dim_v = dch_tb.shape[-1]
                decay_v = jnp.float32(rl_cfg.gamma * rl_cfg.gae_lambda)
                vgrp_act_v = bool(rl_cfg.use_vgrp and (float(rl_cfg.vgrp_blend) > 0.0))
                vgrp_has_rp_v = vgrp_act_v and (vgrp_rp_tb_v is not None)
                vgrp_keep_v = jnp.float32(1.0 - min(max(float(rl_cfg.vgrp_blend), 0.0), 1.0))
                c_inter_v: jax.Array | None = (
                    jnp.asarray(gae_lam_inter_d, dtype=jnp.float32)
                    / jnp.float32(max(float(rl_cfg.gae_lambda), 1.0e-6))
                    if ((not vgrp_act_v) and (gae_lam_inter_d is not None))
                    else None
                )
                init_carry_v = (
                    jnp.zeros((B_tot_v, 4, k_dim_v), dtype=jnp.float32),
                    jnp.zeros((B_tot_v, 4, k_dim_v), dtype=jnp.float32),
                )

                lc_i32_v = lc_tb.astype(jnp.int32)

                def _rev_step_prof(carry, xs):
                    tr, ar = carry
                    if vgrp_has_rp_v:
                        s_t, td_t, kd_t, d_t, lc_t, vgrp_rp_t = xs
                    else:
                        s_t, td_t, kd_t, d_t, lc_t = xs
                        vgrp_rp_t = None
                    td_b = td_t[:, None, None]
                    tr = jnp.where(td_b, 0.0, tr)
                    ar = jnp.where(td_b, 0.0, ar)
                    if vgrp_act_v:
                        kd_only = (kd_t & (~td_t))[:, None]
                        if vgrp_rp_t is not None:
                            kd_vgrp = (
                                kd_only
                                & (jnp.sum(vgrp_rp_t.astype(jnp.float32), axis=(-1, -2)) > 0.5)[
                                    :, None
                                ]
                            )
                        else:
                            kd_vgrp = kd_only
                        kd_vgrp_3 = kd_vgrp[:, :, None]
                        tr = jnp.where(kd_vgrp_3, vgrp_keep_v * tr, tr)
                        ar = jnp.where(kd_vgrp_3, vgrp_keep_v * ar, ar)
                        if k_dim_v > 3:
                            d_post_v = d_t[:, :, 3:k_dim_v]
                            d_t = d_t.at[:, :, 3:k_dim_v].set(
                                jnp.where(kd_vgrp_3, vgrp_keep_v * d_post_v, d_post_v)
                            )
                    elif c_inter_v is not None:
                        kd_only_3 = (kd_t & (~td_t))[:, None, None]
                        tr = jnp.where(kd_only_3, c_inter_v * tr, tr)
                    ar = ar + d_t.astype(jnp.float32)
                    seat_oh = jax.nn.one_hot(s_t.astype(jnp.int32) & 3, 4, dtype=jnp.float32)
                    ar_s = jnp.einsum("bs,bsc->bc", seat_oh, ar)
                    tr_s = jnp.einsum("bs,bsc->bc", seat_oh, tr)
                    x_t = ar_s + decay_v * tr_s
                    is_real_v = lc_t > 1
                    x_t = jnp.where(is_real_v[:, None], x_t, jnp.float32(0.0))
                    seat_m = (seat_oh[:, :, None] > 0.5) & is_real_v[:, None, None]
                    tr = jnp.where(seat_m, x_t[:, None, :], tr)
                    ar = jnp.where(seat_m, 0.0, ar)
                    return (tr, ar), x_t

                scan_xs_v = (
                    (seat_tb, td_tb, kd_tb, dch_tb, lc_i32_v, vgrp_rp_tb_v)
                    if vgrp_has_rp_v
                    else (seat_tb, td_tb, kd_tb, dch_tb, lc_i32_v)
                )
                _, x_tb = lax.scan(_rev_step_prof, init_carry_v, scan_xs_v, reverse=True)
                prof_tb_v = _merge_ctb(prof_seat_ns.reshape(num_cohorts_v, T_v, Bc, 4))
                act_prof_tb = jnp.take_along_axis(
                    prof_tb_v, (seat_tb.astype(jnp.int32) & 3)[..., None], axis=-1
                )[..., 0]
                w_per_tb = w_lag_21.astype(jnp.float32)[act_prof_tb]  # [T, B, 21]
                cv_trace_tb = jnp.sum(x_tb * w_per_tb, axis=-1)
                adv_raw_f = adv_raw_tb.astype(jnp.float32)
                adv_vr2_tb = adv_raw_f + cv_trace_tb

                slot_k_v = jnp.arange(32, dtype=jnp.int32)[None, None, :]
                valid_bk_v = slot_k_v < lc_i32_v[:, :, None]
                p_raw_v = jnp.where(valid_bk_v, jnp.exp(old_tb.astype(jnp.float32)), 0.0)
                z_old_v = jnp.sum(p_raw_v, axis=-1)
                p_old_v = jnp.where(
                    valid_bk_v,
                    jnp.where(
                        z_old_v[:, :, None] > 1.0e-7,
                        p_raw_v / jnp.maximum(z_old_v[:, :, None], 1.0e-30),
                        p_raw_v,
                    ),
                    0.0,
                )
                sum_p2_v = jnp.sum(p_old_v * p_old_v, axis=-1)
                omega_v = jnp.where(
                    (lc_i32_v >= 2) & hero_tb.astype(jnp.bool_),
                    jnp.maximum(0.0, 1.0 - sum_p2_v),
                    0.0,
                )
                target_adv_v = adv_raw_f
                if rl_cfg.dr_control_variate:
                    q_f_v = q_tb.astype(jnp.float32)
                    v_exp_v = jnp.sum(p_old_v * q_f_v, axis=-1)
                    cl_safe_v = jnp.clip(ch_tb.astype(jnp.int32), 0, 31)
                    ch_mask_v = slot_k_v == cl_safe_v[:, :, None]
                    q_ch_v = jnp.sum(jnp.where(ch_mask_v, q_f_v, 0.0), axis=-1)
                    a_q_ch_v = q_ch_v - v_exp_v
                    if rl_cfg.adv_clip > 0.0:
                        a_q_ch_v = jnp.clip(
                            a_q_ch_v, -float(rl_cfg.adv_clip), float(rl_cfg.adv_clip)
                        )
                    dr_p0 = float(getattr(rl_cfg, "dr_p_gate_p0", 0.0))
                    if dr_p0 > 0.0:
                        p_old_ch_v = jnp.sum(jnp.where(ch_mask_v, p_old_v, 0.0), axis=-1)
                        phi_ch_v = lax.stop_gradient(
                            jnp.minimum(jnp.float32(1.0), p_old_ch_v / jnp.float32(dr_p0))
                        )
                        a_q_ch_v = a_q_ch_v * phi_ch_v
                    aq_f_v = jnp.asarray(alpha_q_d, dtype=jnp.float32)
                    if rl_cfg.adaptive_dr_cstar:
                        kind_bk_v = dbk_tb[:, :, :, 1].astype(jnp.int32)
                        has_rii_v = jnp.any(valid_bk_v & (kind_bk_v == 3), axis=-1)
                        has_mld_v = jnp.any(
                            valid_bk_v & (kind_bk_v >= 4) & (kind_bk_v <= 8), axis=-1
                        )
                        has_dsc_v = jnp.any(
                            valid_bk_v & ((kind_bk_v == 1) | (kind_bk_v == 2)), axis=-1
                        )
                        cat_v = jnp.where(
                            has_rii_v, 1, jnp.where(has_mld_v, 2, jnp.where(has_dsc_v, 0, 3))
                        )
                        w_q_v = jnp.minimum(aq_f_v, cstar_cat_d.astype(jnp.float32)[cat_v])
                        target_adv_v = jnp.where(
                            aq_f_v > 1.0e-6, target_adv_v - w_q_v * a_q_ch_v, target_adv_v
                        )
                    else:
                        target_adv_v = jnp.where(
                            aq_f_v > 1.0e-6, target_adv_v - aq_f_v * a_q_ch_v, target_adv_v
                        )
                omega_k = omega_v[:, :, None] * jax.nn.one_hot(
                    act_prof_tb, mu_k_vr2, dtype=jnp.float32
                )
                g_xtx_k = jnp.einsum(
                    "tbk,tbc,tbd->kcd", omega_k, x_tb, x_tb, precision=lax.Precision.HIGHEST
                )
                g_xty_k = jnp.einsum(
                    "tbk,tbc,tb->kc",
                    omega_k,
                    x_tb,
                    -target_adv_v,
                    precision=lax.Precision.HIGHEST,
                )
                g_cnt_k = jnp.sum(omega_k, axis=(0, 1))
                tot_cnt_v = jnp.sum(omega_v)
                inv_cnt_v = 1.0 / jnp.maximum(tot_cnt_v, 1.0e-12)
                y_vr2_v = target_adv_v + cv_trace_tb
                m_raw_v = jnp.sum(omega_v * target_adv_v) * inv_cnt_v
                m_vr2_v = jnp.sum(omega_v * y_vr2_v) * inv_cnt_v
                v_raw_v = jnp.sum(omega_v * (target_adv_v - m_raw_v) ** 2) * inv_cnt_v
                v_vr2_v = jnp.sum(omega_v * (y_vr2_v - m_vr2_v) ** 2) * inv_cnt_v
                vr_fac = jnp.where(
                    (tot_cnt_v > 1.0e-6) & (v_vr2_v > 1.0e-12),
                    v_raw_v / jnp.maximum(v_vr2_v, 1.0e-12),
                    jnp.float32(1.0),
                )
                gram_pack = jnp.concatenate(
                    [
                        g_xtx_k.reshape(-1),
                        g_xty_k.reshape(-1),
                        g_cnt_k.reshape(-1),
                        vr_fac.reshape(1),
                    ],
                    axis=0,
                ).astype(jnp.float32)
            else:
                prof_id_tb_vr3: jax.Array | None = None
                if use_vr2_prof and (prof_seat_ns is not None) and (w_lag_21.ndim == 2):
                    prof_tb_v3 = _merge_ctb(prof_seat_ns.reshape(num_cohorts_v, T_v, Bc, 4))
                    prof_id_tb_vr3 = jnp.take_along_axis(
                        prof_tb_v3, (seat_tb.astype(jnp.int32) & 3)[..., None], axis=-1
                    )[..., 0]
                vr2_res = compute_vr2_trace_and_gram(
                    adv_raw_tb=adv_raw_tb,
                    actor_seat_tb=seat_tb,
                    term_done_tb=td_tb,
                    kyoku_done_tb=kd_tb,
                    delta_ch_tb=dch_tb,
                    w_lag=w_lag_21,
                    hero_tb=hero_tb,
                    legal_counts_tb=lc_tb,
                    desc_bk_tb=dbk_tb,
                    old_lp_tb=old_tb,
                    q_priv_tb=q_tb,
                    ch_local_tb=ch_tb,
                    gamma=rl_cfg.gamma,
                    gae_lambda=rl_cfg.gae_lambda,
                    gae_lam_inter=gae_lam_inter_d,
                    dr_control_variate=rl_cfg.dr_control_variate,
                    adaptive_dr_cstar=rl_cfg.adaptive_dr_cstar,
                    adv_clip=rl_cfg.adv_clip,
                    alpha_q=alpha_q_d,
                    cstar_cat=cstar_cat_d if rl_cfg.adaptive_dr_cstar else None,
                    dr_p_gate_p0=float(getattr(rl_cfg, "dr_p_gate_p0", 0.0)),
                    use_vgrp=rl_cfg.use_vgrp,
                    vgrp_blend=rl_cfg.vgrp_blend,
                    kyoku_vgrp_rp_abs=vgrp_rp_tb_v,
                    profile_id_tb=prof_id_tb_vr3,
                    **vr3_kw,
                )
                adv_vr2_tb, g_xtx, g_xty, g_cnt, vr_fac = vr2_res[:5]
                gp_parts: list[jax.Array] = [
                    g_xtx.reshape(-1),
                    g_xty.reshape(-1),
                    g_cnt.reshape(-1),
                    vr_fac.reshape(1),
                ]
                if use_vr3_aux_in and len(vr2_res) >= 6:
                    vr3_aux_d = vr2_res[5]
                    gp_parts.extend(
                        [
                            vr3_aux_d["cov_oos_chance"].reshape(1),
                            vr3_aux_d["var_oos_chance"].reshape(1),
                            vr3_aux_d["cov_oos_state"].reshape(1),
                            vr3_aux_d["var_oos_state"].reshape(1),
                        ]
                    )
                    if (
                        ("state_xtx" in vr3_aux_d)
                        and ("state_xty" in vr3_aux_d)
                        and ("state_cnt" in vr3_aux_d)
                    ):
                        gp_parts.extend(
                            [
                                vr3_aux_d["state_xtx"].reshape(-1),
                                vr3_aux_d["state_xty"].reshape(-1),
                                vr3_aux_d["state_cnt"].reshape(-1),
                            ]
                        )
                gram_pack = jnp.concatenate(gp_parts, axis=0).astype(jnp.float32)
            if rl_cfg.crn_group == 4 and crn_key_ns is not None:
                # Sequential Residual order: lane-local VR-2 removes wall luck FIRST,
                # then CRN-4 LOO subtracts only residual shared luck on adv_vr2_tb!
                crn_key_tb = _merge_ctb(crn_key_ns.reshape(num_cohorts_v, T_v, Bc))
                adv_final_tb, crn_b_d, crn_m_d, crn_n_d, crn_d_d = apply_crn_group_loo(
                    adv_vr2_tb,
                    crn_key_tb,
                    hero_tb.astype(jnp.bool_) & (lc_tb >= 2),
                    crn_group=4,
                    shrink=rl_cfg.crn_loo_shrink,
                    beta_lag=(crn_beta_lag_d if rl_cfg.crn_loo_shrink else None),
                    return_cov_stats=True,
                )
                adv_final_all = _unmerge_tb(adv_final_tb)
                adv_m_h, adv_s_h = _hero_mean_std(adv_final_tb)
                return (
                    adv_final_all,
                    adv_m_h,
                    adv_s_h,
                    gram_pack,
                    crn_b_d,
                    crn_m_d,
                    crn_n_d,
                    crn_d_d,
                )
            adv_vr2_all = _unmerge_tb(adv_vr2_tb)
            adv_m_v, adv_s_v = _hero_mean_std(adv_vr2_tb)
            return adv_vr2_all, adv_m_v, adv_s_v, gram_pack

        vr2_apply_and_gram_fn = _vr2_apply_and_gram_impl

        if inputs._use_imag_deal:

            @jax.jit
            def _imag_deal_val_chunk_impl(
                privq_ema: BootValInferParams | ParamsDict,
                tok_pad128_u16: jax.Array,  # [chunk_b, 39, 128] u16
                priv_ex_u16: jax.Array,  # [chunk_b, 39, 16] u16
                ev: jax.Array,  # [chunk_b, max_ev] u32
                el: jax.Array,  # [chunk_b] i32
                dealer_seat: jax.Array,  # [chunk_b] i32
                tok_ext_u16: jax.Array | None = None,  # [chunk_b, 39, 16] u16 (v7.3)
                u4_seat_abs: jax.Array
                | None = None,  # [chunk_b, 4_abs, 4_rank] f32 (multi-utility)
            ) -> jax.Array:  # [chunk_b, 4] f32 abs-seat expected utility
                out = forward_model(
                    _as_params_dict(privq_ema),
                    privq_cfg,
                    tok_pad128_u16,
                    tokens_priv_extra_bf16=priv_ex_u16,
                    tokens_ext_bf16=tok_ext_u16,
                    events_u32=ev,
                    event_lens=el,
                    skip_value_head=False,
                    skip_belief_heads=True,
                    skip_encoded_output=True,
                    kernel_ops=rkops,
                )
                assert out.rank4_logits is not None
                rp_rel = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                abs_seats = jnp.arange(4, dtype=jnp.int32)[None, :]
                dlr_m = dealer_seat.astype(jnp.int32)[:, None] & 3
                if u4_seat_abs is not None:
                    abs_for_rel = (dlr_m + abs_seats) & 3
                    b_ar_im = jnp.arange(rp_rel.shape[0], dtype=jnp.int32)[:, None]
                    u4_rel4_im = u4_seat_abs.astype(jnp.float32)[b_ar_im, abs_for_rel]
                    v_rel = jnp.sum(rp_rel * u4_rel4_im, axis=-1)
                else:
                    v_rel = jnp.einsum("brp,p->br", rp_rel, u4.astype(jnp.float32))
                rel_for_abs = (abs_seats - dlr_m) & 3
                return jnp.take_along_axis(v_rel, rel_for_abs, axis=-1)

            @jax.jit
            def _imag_ch20_scatter_add_impl(
                ch20_ctb: jax.Array,  # [C, T, Bc, 4] f32
                v_chunk: jax.Array,  # [chunk_b, 4] f32
                flat_idx: jax.Array,  # [chunk_b] i32
                row_w: jax.Array,  # [chunk_b] f32
            ) -> jax.Array:
                flat = ch20_ctb.reshape(num_cohorts_v * T_v * Bc, 4)
                contrib = jnp.where(
                    row_w[:, None] != 0.0,
                    v_chunk * row_w[:, None],
                    jnp.float32(0.0),
                )
                flat = flat.at[flat_idx].add(contrib, mode="drop")
                return flat.reshape(num_cohorts_v, T_v, Bc, 4)

            @jax.jit
            def _imag_ch20_std_impl(
                ch20_ctb: jax.Array,  # [C, T, Bc, 4] f32
                n_elems_f32: jax.Array,  # scalar f32 (= 4 * n_kyoku)
            ) -> jax.Array:
                denom = jnp.maximum(n_elems_f32, jnp.float32(1.0))
                mu = jnp.sum(ch20_ctb) / denom
                sq = jnp.sum(ch20_ctb * ch20_ctb) / denom
                return jnp.sqrt(jnp.maximum(sq - mu * mu, jnp.float32(0.0)))

            imag_deal_val_chunk_fn = _imag_deal_val_chunk_impl
            imag_ch20_scatter_add_fn = _imag_ch20_scatter_add_impl
            imag_ch20_std_fn = _imag_ch20_std_impl
    return Vr2ImagFns(
        imag_ch20_scatter_add_fn=imag_ch20_scatter_add_fn,
        imag_ch20_std_fn=imag_ch20_std_fn,
        imag_deal_val_chunk_fn=imag_deal_val_chunk_fn,
        vr2_apply_and_gram_fn=vr2_apply_and_gram_fn,
    )
