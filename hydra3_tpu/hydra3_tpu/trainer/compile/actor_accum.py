from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...model import ParamsDict
from ...rl_loss import SingleIntervActorBatch, actor_minibatch_loss
from ..constants_sampling import _fn_accepts_kwarg
from ..packets import OpdTargetsAll, PackedRolloutGroup, _pkt_tokens_args
from ..sampling_helpers import build_commitment_gate_q_beh_bk
from .compiled_fns import CompileInputs


@dataclass
class ActorAccumFns:
    _actor_accum_grads_impl: Any


def build_actor_accum(
    inputs: CompileInputs,
    *,
    B_micro: Any,
    _stack_bb: Any,
    _unstack_bb: Any,
    actor_bb_keys: Any,
    actor_cfg: Any,
    bb_vert_op: Any,
    can_hoist_actor_bb: Any,
    kops: Any,
    n_grp_mb: Any,
    n_grp_total: Any,
    q_beh_floor: Any,
    rl_cfg: Any,
    skip_belief_targets: Any,
    use_q_beh: Any,
) -> ActorAccumFns:
    def _actor_accum_grads_impl(
        actor_params: ParamsDict,
        pkts_all: PackedRolloutGroup,
        ch_local_all: jax.Array,
        old_all: jax.Array,
        ema_all: jax.Array,
        q_all: jax.Array,
        hero_all: jax.Array,
        adv_all: jax.Array,
        rk4_all: jax.Array,
        hlg_all: jax.Array,
        hlgm_all: jax.Array,
        mb_start: jax.Array,
        alpha_q: jax.Array,
        ent_scale: jax.Array,
        kl_unif: jax.Array,
        cstar_cat: jax.Array | None = None,
        adv_spread_thr: jax.Array | None = None,
        clip_lo: jax.Array | None = None,
        clip_hi: jax.Array | None = None,
        is_on_policy_ep0: jax.Array | None = None,
        v_state_all: jax.Array | None = None,
        opd_targets_all: OpdTargetsAll | None = None,
        kl_ema_cur: jax.Array | None = None,
        reading_w_cur: jax.Array | None = None,
        kl_unif_fwd_scale: jax.Array | None = None,
        priv_q_rank4_probs_all: jax.Array | None = None,
        priv_v_rank4_probs_all: jax.Array | None = None,
        priv_v_hlg_probs_all: jax.Array | None = None,
        actor_qpub_active: jax.Array | None = None,
        *,
        ks_teacher_logp_all: jax.Array | None = None,
        ks_beta: jax.Array | None = None,
        si_batch_all: SingleIntervActorBatch | None = None,
    ) -> tuple[ParamsDict, dict[str, jax.Array]]:
        grp_indices = (
            jnp.arange(n_grp_mb, dtype=jnp.int32) + mb_start
            if mb_start.ndim == 0
            else mb_start.astype(jnp.int32)
        )
        # P0-02 FIX: precompute global OPD weight denominator across all groups BEFORE
        # lax.scan so a sparse 1-root microbatch group never gets 17.3x inflated gradient.
        opd_inv_global_w: jax.Array | None = None
        if opd_targets_all is not None:
            lc_all_i32 = pkts_all.legal_counts.astype(jnp.int32)
            opd_valid_sig = jnp.where(
                jnp.arange(32, dtype=jnp.int32)[None, None, :] < lc_all_i32[:, :, None],
                jnp.maximum(opd_targets_all.sigma_star.astype(jnp.float32), 0.0),
                0.0,
            )
            opd_mask_all = (
                (lc_all_i32 >= 2)
                & hero_all.astype(jnp.bool_)
                & opd_targets_all.hard_mask.astype(jnp.bool_)
                & (jnp.sum(opd_valid_sig, axis=-1) > 1.0e-30)
            )
            opd_w_all = jnp.where(
                opd_mask_all,
                jnp.maximum(opd_targets_all.surp_w.astype(jnp.float32), 0.0),
                0.0,
            )
            opd_w_sum = jnp.sum(opd_w_all)
            opd_global_w = jnp.maximum(opd_w_sum, jnp.float32(1.0))
            opd_inv_global_w = lax.stop_gradient(
                jnp.where(
                    opd_w_sum > 0.0,
                    jnp.float32(n_grp_total) / opd_global_w,
                    jnp.float32(0.0),
                )
            )

        pure_vhead_trainer = (
            (not rl_cfg.use_q_boost)
            and (float(rl_cfg.alpha_q_start) <= 0.0)
            and (float(rl_cfg.alpha_q_end) <= 0.0)
        )
        act_rk4_w_tr = (
            float(rl_cfg.actor_rank4_weight)
            if float(getattr(rl_cfg, "actor_rank4_weight", -1.0)) >= 0.0
            else float(rl_cfg.rank4_weight)
        )
        act_hlg_w_tr = (
            float(rl_cfg.actor_hlgauss_weight)
            if float(getattr(rl_cfg, "actor_hlgauss_weight", -1.0)) >= 0.0
            else float(rl_cfg.hlgauss_weight)
        )
        skip_vh_tr = bool(
            rl_cfg.skip_actor_value_head or (act_rk4_w_tr <= 0.0 and act_hlg_w_tr <= 0.0)
        )
        fuse_env = os.environ.get("HYDRA3_ACTOR_FUSE_GROUPS", "").strip()
        req_fuse = int(fuse_env) if fuse_env else (4 if B_micro == 2048 else 1)
        can_fuse_actor = (
            req_fuse > 1
            and (n_grp_mb % req_fuse) == 0
            and skip_vh_tr
            and skip_belief_targets
            and (not use_q_beh)
            and (not inputs._use_reading_target)
            and (opd_targets_all is None)
            and (si_batch_all is None)
            and (ks_teacher_logp_all is None)
            and (priv_q_rank4_probs_all is None)
            and (priv_v_rank4_probs_all is None)
            and (priv_v_hlg_probs_all is None)
            and (float(getattr(rl_cfg, "cand_target_weight", 0.0)) <= 0.0)
            and (
                not (
                    float(getattr(rl_cfg, "adv_spread_filter_q", 0.0)) > 0.0
                    and adv_spread_thr is not None
                )
            )
            and (
                not (
                    float(getattr(rl_cfg, "kl_cov_frac", 0.0)) > 0.0
                    and float(getattr(rl_cfg, "kl_cov_coef", 0.0)) > 0.0
                )
            )
            and (
                not (
                    rl_cfg.dr_control_variate and rl_cfg.adaptive_dr_cstar and cstar_cat is not None
                )
            )
            and (not (inputs._loop_kd_weight is not None and float(inputs._loop_kd_weight) > 0.0))
        )
        fuse_k = req_fuse if can_fuse_actor else 1
        n_scan = n_grp_mb // fuse_k
        inv_nscan = jnp.float32(1.0 / float(n_scan))

        def _slice_fused(arr: jax.Array, idx: jax.Array) -> jax.Array:
            if mb_start.ndim == 0:
                sl = lax.dynamic_slice_in_dim(arr, idx, fuse_k, axis=0)
                return sl.reshape((fuse_k * arr.shape[1], *arr.shape[2:]))
            parts = [
                lax.dynamic_index_in_dim(arr, idx[j], axis=0, keepdims=False) for j in range(fuse_k)
            ]
            return jnp.concatenate(parts, axis=0)

        def _fetch_actor_grp(g_idx: jax.Array):
            if fuse_k > 1:
                pkt_m = jax.tree.map(lambda x: _slice_fused(x, g_idx), pkts_all)
                ch_m = _slice_fused(ch_local_all, g_idx)
                old_m = _slice_fused(old_all, g_idx)
                ema_m = _slice_fused(ema_all, g_idx)
                q_m = _slice_fused(q_all, g_idx)
                hero_m = _slice_fused(hero_all, g_idx)
                adv_m = _slice_fused(adv_all, g_idx)
                rk4_m = _slice_fused(rk4_all, g_idx)
                hlg_m = _slice_fused(hlg_all, g_idx)
                hlgm_m = _slice_fused(hlgm_all, g_idx)
                v_st_m = _slice_fused(v_state_all, g_idx) if v_state_all is not None else None
                return (
                    pkt_m,
                    ch_m,
                    old_m,
                    ema_m,
                    q_m,
                    hero_m,
                    adv_m,
                    rk4_m,
                    hlg_m,
                    hlgm_m,
                    v_st_m,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            pkt_m = jax.tree.map(
                lambda x: lax.dynamic_index_in_dim(x, g_idx, axis=0, keepdims=False), pkts_all
            )
            ch_m = lax.dynamic_index_in_dim(ch_local_all, g_idx, axis=0, keepdims=False)
            old_m = lax.dynamic_index_in_dim(old_all, g_idx, axis=0, keepdims=False)
            ema_m = lax.dynamic_index_in_dim(ema_all, g_idx, axis=0, keepdims=False)
            q_m = lax.dynamic_index_in_dim(q_all, g_idx, axis=0, keepdims=False)
            hero_m = lax.dynamic_index_in_dim(hero_all, g_idx, axis=0, keepdims=False)
            adv_m = lax.dynamic_index_in_dim(adv_all, g_idx, axis=0, keepdims=False)
            rk4_m = lax.dynamic_index_in_dim(rk4_all, g_idx, axis=0, keepdims=False)
            hlg_m = lax.dynamic_index_in_dim(hlg_all, g_idx, axis=0, keepdims=False)
            hlgm_m = lax.dynamic_index_in_dim(hlgm_all, g_idx, axis=0, keepdims=False)
            v_st_m = (
                lax.dynamic_index_in_dim(v_state_all, g_idx, axis=0, keepdims=False)
                if v_state_all is not None
                else None
            )
            opd_m = (
                jax.tree.map(
                    lambda x: lax.dynamic_index_in_dim(x, g_idx, axis=0, keepdims=False),
                    opd_targets_all,
                )
                if opd_targets_all is not None
                else None
            )
            pq_rk4_m = (
                lax.dynamic_index_in_dim(priv_q_rank4_probs_all, g_idx, axis=0, keepdims=False)
                if priv_q_rank4_probs_all is not None
                else None
            )
            pv_rk4_m = (
                lax.dynamic_index_in_dim(priv_v_rank4_probs_all, g_idx, axis=0, keepdims=False)
                if priv_v_rank4_probs_all is not None
                else None
            )
            pv_hlg_m = (
                lax.dynamic_index_in_dim(priv_v_hlg_probs_all, g_idx, axis=0, keepdims=False)
                if priv_v_hlg_probs_all is not None
                else None
            )
            ks_lp_m = (
                lax.dynamic_index_in_dim(ks_teacher_logp_all, g_idx, axis=0, keepdims=False)
                if ks_teacher_logp_all is not None
                else None
            )
            si_m = (
                jax.tree.map(
                    lambda x: lax.dynamic_index_in_dim(x, g_idx, axis=0, keepdims=False),
                    si_batch_all,
                )
                if si_batch_all is not None
                else None
            )
            return (
                pkt_m,
                ch_m,
                old_m,
                ema_m,
                q_m,
                hero_m,
                adv_m,
                rk4_m,
                hlg_m,
                hlgm_m,
                v_st_m,
                opd_m,
                pq_rk4_m,
                pv_rk4_m,
                pv_hlg_m,
                ks_lp_m,
                si_m,
            )

        def _eval_actor_loss(p_eff, grp_t):
            # Hook note: `actor_minibatch_loss` delegates to `model.py:forward_model`, which holds
            # `enc_sb` and `orig_B` directly after `bvt_s1_fwd` for opportunistic
            # `belief_heads_forward_sb(params, enc_sb, orig_B, ...)` dispatch once landed.
            (
                pkt_m,
                ch_m,
                old_m,
                ema_m,
                q_m,
                hero_m,
                adv_m,
                rk4_m,
                hlg_m,
                hlgm_m,
                v_st_m,
                opd_m,
                pq_rk4_m,
                pv_rk4_m,
                pv_hlg_m,
                ks_lp_m,
                si_m,
            ) = grp_t
            tok_bf_m, tok_pk_m = _pkt_tokens_args(pkt_m)
            q_beh_m = (
                build_commitment_gate_q_beh_bk(
                    old_m,
                    pkt_m.legal_counts,
                    pkt_m.desc_bk,
                    tok_bf_m,
                    q_beh_floor,
                    hero_mask=hero_m,
                    tokens_packed=tok_pk_m,
                )[0]
                if use_q_beh
                else None
            )
            abc_kw: dict[str, Any] = {}
            if pq_rk4_m is not None and _fn_accepts_kwarg(
                actor_minibatch_loss, "priv_q_rank4_probs"
            ):
                abc_kw["priv_q_rank4_probs"] = pq_rk4_m
            if pv_rk4_m is not None and _fn_accepts_kwarg(
                actor_minibatch_loss, "priv_v_rank4_probs"
            ):
                abc_kw["priv_v_rank4_probs"] = pv_rk4_m
            if pv_hlg_m is not None and _fn_accepts_kwarg(actor_minibatch_loss, "priv_v_hlg_probs"):
                abc_kw["priv_v_hlg_probs"] = pv_hlg_m
            if actor_qpub_active is not None and _fn_accepts_kwarg(
                actor_minibatch_loss, "actor_qpub_active"
            ):
                abc_kw["actor_qpub_active"] = actor_qpub_active
            return actor_minibatch_loss(
                p_eff,
                actor_cfg,
                rl_cfg,
                tokens_bf16=tok_bf_m,
                tokens_packed=tok_pk_m,
                tokens_priv_extra_bf16=(
                    pkt_m.priv_extra_bf16 if inputs._use_reading_target else None
                ),
                tokens_ext_bf16=pkt_m.tok_ext_bf16,
                events_u32=pkt_m.events_u32,
                event_lens=pkt_m.event_lens,
                desc_bk=pkt_m.desc_bk,
                cand_feat_bf16=pkt_m.cand_feat_bf16,
                legal_counts=pkt_m.legal_counts,
                chosen_local=ch_m,
                old_logp=old_m,
                ema_logp=ema_m,
                q_priv=q_m,
                adv_td=adv_m,
                hero_mask=hero_m,
                rank4_soft_tgt=rk4_m,
                hlgauss_tgt=hlg_m,
                hlgauss_mask=hlgm_m,
                b1_target_u8=pkt_m.b1_cd1_u8,
                b2_wait_u64=pkt_m.b2_wait_u32,
                b2_danger_u64=pkt_m.b2_danger_u32,
                alpha_q=(0.0 if pure_vhead_trainer else alpha_q),
                ent_scale=ent_scale,
                kl_unif_beta=kl_unif,
                kl_ema_beta=kl_ema_cur,
                reading_target_weight=reading_w_cur,
                kl_unif_fwd_scale=kl_unif_fwd_scale,
                cstar_cat=cstar_cat,
                adv_spread_thr=adv_spread_thr,
                clip_lo_override=clip_lo,
                clip_hi_override=clip_hi,
                is_on_policy_ep0=True if is_on_policy_ep0 is None else is_on_policy_ep0,
                v_state=v_st_m,
                skip_actor_value_head=rl_cfg.skip_actor_value_head,
                opd_sigma_star=opd_m.sigma_star if opd_m is not None else None,
                opd_hard_mask=opd_m.hard_mask if opd_m is not None else None,
                opd_surp_w=opd_m.surp_w if opd_m is not None else None,
                opd_delta_jensen=opd_m.delta_jensen if opd_m is not None else None,
                opd_gamma_purif=opd_m.gamma_purif if opd_m is not None else None,
                opd_inv_global_w=opd_inv_global_w,
                q_beh_bk=q_beh_m,
                loop_kd_weight=inputs._loop_kd_weight,
                ks_teacher_logp=ks_lp_m,
                ks_beta=ks_beta,
                si_batch=si_m,
                sub_group_size=(B_micro if fuse_k > 1 else None),
                kernel_ops=kops,
                **abc_kw,
            )

        scan_xs = (
            (
                (mb_start + jnp.arange(n_scan, dtype=jnp.int32) * jnp.int32(fuse_k))
                if mb_start.ndim == 0
                else grp_indices.reshape(n_scan, fuse_k)
            )
            if fuse_k > 1
            else grp_indices
        )

        if can_hoist_actor_bb:
            assert bb_vert_op is not None
            sw_a = _stack_bb(actor_params, actor_cfg)
            nbb_a = {k: v for k, v in actor_params.items() if k not in actor_bb_keys}

            def _scan_body_hoisted(g_acc, g_idx: jax.Array):
                grp_t = _fetch_actor_grp(g_idx)

                def _loss_fn(sw_arg, nbb_arg):
                    return _eval_actor_loss({**nbb_arg, "_stacked_backbone_w": sw_arg}, grp_t)

                (_, aux), (g_sw, g_nbb) = jax.value_and_grad(
                    _loss_fn, argnums=(0, 1), has_aux=True
                )(sw_a, nbb_a)
                g_sw_new = jax.tree.map(lambda a, g: a + g, g_acc[0], g_sw)
                g_nbb_new = jax.tree.map(lambda a, g: a + g, g_acc[1], g_nbb)
                return (g_sw_new, g_nbb_new), aux

            g_init_h = (jax.tree.map(jnp.zeros_like, sw_a), jax.tree.map(jnp.zeros_like, nbb_a))
            (g_sw_sum, g_nbb_sum), aux_stack = lax.scan(_scan_body_hoisted, g_init_h, scan_xs)
            g_sw_acc = jax.tree.map(lambda g: g * inv_nscan, g_sw_sum)
            g_nbb_acc = jax.tree.map(lambda g: g * inv_nscan, g_nbb_sum)
            g_bb_a = _unstack_bb(g_sw_acc, actor_cfg)
            if len(g_bb_a) != len(actor_bb_keys):
                g_bb_a = {k: g_bb_a[k] for k in actor_bb_keys}
            g_acc_flat = {**g_nbb_acc, **g_bb_a}
        else:

            def _scan_body_plain(g_acc, g_idx: jax.Array):
                grp_t = _fetch_actor_grp(g_idx)
                (_, aux), grads = jax.value_and_grad(
                    lambda p: _eval_actor_loss(p, grp_t), has_aux=True
                )(actor_params)
                g_new = jax.tree.map(lambda a, g: a + g, g_acc, grads)
                return g_new, aux

            g_init = jax.tree.map(jnp.zeros_like, actor_params)
            g_sum_flat, aux_stack = lax.scan(_scan_body_plain, g_init, scan_xs)
            g_acc_flat = jax.tree.map(lambda g: g * inv_nscan, g_sum_flat)

        _opd_weighted_keys = (
            "loss_opd",
            "opd_kl_rev",
            "opd_kl_fwd",
            "opd_top1_overlap",
            "opd_override_rate",
            "opd_jensen_gap",
            "opd_purif_gamma",
            "opd_ts_fkl_rate",
        )
        _opd_sum_keys = (
            "opd_active_rows",
            "opd_active_weight",
            "opd_g_opd_sq",
            "opd_g_pg_sq",
            "opd_cal_n",
            "opd_cal_sx",
            "opd_cal_sy",
            "opd_cal_sxx",
            "opd_cal_sxy",
        )
        _ks_sum_keys = ("ks_g_ks_sq", "ks_g_pg_sq", "si_psi_sum")
        _si_max_keys = ("si_w_traj_max",)
        if "opd_active_rows" in aux_stack:
            opd_rows_s = jnp.maximum(aux_stack["opd_active_rows"].astype(jnp.float32), 0.0)
            opd_w_s = (
                jnp.maximum(aux_stack["opd_active_weight"].astype(jnp.float32), 0.0)
                if "opd_active_weight" in aux_stack
                else opd_rows_s
            )
            opd_grp_w = jnp.where(
                opd_rows_s > 0.0, jnp.where(opd_w_s > 0.0, opd_w_s, opd_rows_s), 0.0
            )
            opd_grp_w_sum = jnp.sum(opd_grp_w)
            opd_inv_w_sum = jnp.where(
                opd_grp_w_sum > 0.0, 1.0 / jnp.maximum(opd_grp_w_sum, 1.0e-30), 0.0
            )
            mb_aux = {}
            for k, v in aux_stack.items():
                if (
                    (rl_cfg.adaptive_dr_cstar and k in ("cstar_num4", "cstar_den4"))
                    or (k in _opd_sum_keys)
                    or (k in _ks_sum_keys)
                ):
                    mb_aux[k] = jnp.sum(v, axis=0)
                elif k in _si_max_keys:
                    mb_aux[k] = jnp.max(v, axis=0)
                elif k in _opd_weighted_keys:
                    mb_aux[k] = jnp.sum(opd_grp_w * v, axis=0) * opd_inv_w_sum
                else:
                    mb_aux[k] = jnp.mean(v, axis=0)
            if "opd_g_opd_sq" in mb_aux and "opd_g_pg_sq" in mb_aux:
                g_opd_rms = jnp.sqrt(jnp.maximum(mb_aux["opd_g_opd_sq"], jnp.float32(0.0)))
                g_pg_rms = jnp.sqrt(jnp.maximum(mb_aux["opd_g_pg_sq"], jnp.float32(0.0)))
                mb_aux["opd_grad_ratio"] = jnp.where(
                    opd_grp_w_sum > 0.0,
                    g_opd_rms / jnp.maximum(g_pg_rms, jnp.float32(1.0e-12)),
                    jnp.float32(0.0),
                )
            if "opd_cal_n" in mb_aux:
                cal_n = mb_aux["opd_cal_n"].astype(jnp.float32)
                cal_sx = mb_aux["opd_cal_sx"].astype(jnp.float32)
                cal_sy = mb_aux["opd_cal_sy"].astype(jnp.float32)
                cal_sxx = mb_aux["opd_cal_sxx"].astype(jnp.float32)
                cal_sxy = mb_aux["opd_cal_sxy"].astype(jnp.float32)
                inv_cn = jnp.float32(1.0) / jnp.maximum(cal_n, jnp.float32(1.0))
                cal_vx = cal_sxx - (cal_sx * cal_sx) * inv_cn
                cal_cxy = cal_sxy - (cal_sx * cal_sy) * inv_cn
                cal_sl = jnp.where(
                    cal_vx > jnp.float32(1.0e-10),
                    cal_cxy / jnp.maximum(cal_vx, jnp.float32(1.0e-12)),
                    jnp.where(
                        cal_sxx > jnp.float32(1.0e-10),
                        cal_sxy / jnp.maximum(cal_sxx, jnp.float32(1.0e-12)),
                        jnp.float32(0.0),
                    ),
                )
                mb_aux["opd_override_calibration_slope"] = jnp.where(
                    cal_n >= jnp.float32(2.0), cal_sl, jnp.float32(0.0)
                )
        elif rl_cfg.adaptive_dr_cstar or ("ks_g_ks_sq" in aux_stack) or (si_batch_all is not None):
            mb_aux = {
                k: (
                    jnp.sum(v, axis=0)
                    if (
                        (rl_cfg.adaptive_dr_cstar and k in ("cstar_num4", "cstar_den4"))
                        or (k in _ks_sum_keys)
                    )
                    else (jnp.max(v, axis=0) if k in _si_max_keys else jnp.mean(v, axis=0))
                )
                for k, v in aux_stack.items()
            }
        else:
            mb_aux = jax.tree.map(lambda x: jnp.mean(x, axis=0), aux_stack)
        if "ks_g_ks_sq" in mb_aux and "ks_g_pg_sq" in mb_aux:
            g_ks_rms = jnp.sqrt(jnp.maximum(mb_aux["ks_g_ks_sq"], jnp.float32(0.0)))
            g_pg_rms_ks = jnp.sqrt(jnp.maximum(mb_aux["ks_g_pg_sq"], jnp.float32(0.0)))
            mb_aux["ks_grad_ratio"] = jnp.where(
                g_ks_rms > jnp.float32(0.0),
                g_ks_rms / jnp.maximum(g_pg_rms_ks, jnp.float32(1.0e-12)),
                jnp.float32(0.0),
            )
        return g_acc_flat, mb_aux

    return ActorAccumFns(_actor_accum_grads_impl=_actor_accum_grads_impl)
