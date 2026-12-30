from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...kernels.stem_pack_3g_packed_vmem import TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS
from ...kernels.stem_pack_3g_packed_vmem import unpack_tok_pub_packed_jax
from ...model import ParamsDict
from ...optim import OptState, optimizer_step
from ...rl_loss import privq_minibatch_loss
from ...s3_symmetry import (
    S3_COMPOSE,
    S3_NUM_PERMS,
    S3_TILE37_GATHER,
    S3_TILE37_LUT,
    permute_privq_batch,
    permute_tok_pub_packed,
)
from ...tpu_buffers import CriticReplayGroup
from .critic_tv_phase import _critic_tv_phase


@dataclass
class CriticMbFns:
    critic_mb_step_fn: Any
    make_critic_mb_step_phase: Any


def build_critic_mb(
    *,
    B_micro: Any,
    _stack_bb: Any,
    _unstack_bb: Any,
    actor_opt_extra_kw: Any,
    b_sub_tv: Any,
    bb_vert_op: Any,
    can_hoist_crit_eff: Any,
    can_run_draw_cv37: Any,
    critic_l2_init_wd: Any,
    draw_cv37_loss_fn: Any,
    has_extra_grad_input: Any,
    kops: Any,
    max_ev: Any,
    n_sub_tv: Any,
    privq_bb_keys: Any,
    privq_cfg: Any,
    rl_cfg: Any,
    tql_idx_np: Any,
    u4: Any,
    use_contig_tv: Any,
    use_privq_tql: Any,
    use_s3_privq_replay: Any,
    use_unified_tv: Any,
) -> CriticMbFns:
    def _make_critic_mb_step_fn(
        pion_ov: bool | None = None,
        hb_ov: bool | None = None,
    ):
        @jax.jit(donate_argnums=(0, 1))
        def _critic_mb_step_impl(
            privq_params: ParamsDict,
            privq_opt: OptState,
            crit_slab: CriticReplayGroup | None,  # [S_total, B_micro, ...] or None (pure-TV)
            grp_indices: jax.Array,  # [n_grp_mb] i32
            lr: jax.Array,
            tv_ring: tuple[jax.Array, ...]
            | None,  # fixed [cap, ...] HBM ring or None (used iff unified TV)
            tv_fill: jax.Array,  # scalar i32
            tv_active: jax.Array,  # scalar bool
            tv_rng_key: jax.Array,  # PRNG key
            tv_n_passes: jax.Array,  # scalar i32
            tv_weight: jax.Array,  # scalar f32
            extra_grads: ParamsDict | None,  # co-accumulated fork / non-matching-B TV grads or None
            has_extra_grads: jax.Array,  # scalar bool
            region_a_lr_mult: jax.Array | None = None,
            reset_muon_m: jax.Array | None = None,
            v73_new_layer_lr_mult: jax.Array | None = None,
            l2_init_params: ParamsDict | None = None,
            draw_cv37_onpol: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
            | None = None,
        ):
            """Wave-8.5 Zero-Copy Unified Critic Step: 1 backbone_vert_train site, 0 slab-copy cond!"""
            n_crit_mb = int(grp_indices.shape[0])
            inv_ncrit = jnp.float32(1.0 / float(n_crit_mb))
            z0 = jnp.float32(0.0)
            has_draw_cv37_step = bool(
                can_run_draw_cv37 and callable(draw_cv37_loss_fn) and (draw_cv37_onpol is not None)
            )
            rep_aux_init = {
                "loss_critic": z0,
                "q_act_rk4_ce": z0,
                "q_mse": z0,
                "v_rk4_ce": z0,
                "v_hlg_ce": z0,
                "critic_ev": z0,
                "critic_bias": z0,
            }
            if (
                privq_cfg.is_priv_qcritic
                and privq_cfg.enable_dist_q_rank4
                and privq_cfg.enable_qboost_4seat
                and ("scorer.w_q_rank4_opp" in privq_params)
            ):
                rep_aux_init["q_opp_rk4_ce"] = z0
            if rl_cfg.regret_head:
                rep_aux_init["regret_loss"] = z0
            if use_privq_tql:
                for l_tql in range(privq_cfg.eff_depth):
                    rep_aux_init[f"privq_attn_ent_l{l_tql}"] = z0
                rep_aux_init["loss_privq_tql_ent"] = z0
                rep_aux_init["privq_attn_ent_min"] = z0
            if has_draw_cv37_step:
                rep_aux_init["loss_draw_cv37"] = z0
            tv_aux_init = {
                "tv_q_mse": z0,
                "tv_q_rk4_ce": z0,
                "tv_v_rk4_ce": z0,
                "tv_critic_ev": z0,
                "tv_critic_bias": z0,
            }
            crit_ro_w_cfg = float(getattr(rl_cfg, "critic_rollout_weight", 1.0))
            tql_idx_d = jnp.asarray(tql_idx_np, dtype=jnp.int32) if use_privq_tql else None
            crit_is_packed = bool(
                (
                    crit_slab is not None
                    and crit_slab.tok_tile_u32 is not None
                    and crit_slab.tok_meta_bf16 is not None
                )
                or (
                    crit_slab is None
                    and use_unified_tv
                    and tv_ring is not None
                    and tv_ring[0].dtype == jnp.uint32
                    and tv_ring[0].ndim == 2
                    and int(tv_ring[0].shape[-1]) == _TOK_TILE_U32_COLS
                )
            )

            def _fetch_replay_batch(idx_i: jax.Array):
                assert crit_slab is not None
                g_idx = grp_indices[jnp.minimum(idx_i, jnp.int32(n_crit_mb - 1))]
                cg = jax.tree.map(
                    lambda x: lax.dynamic_index_in_dim(x, g_idx, axis=0, keepdims=False),
                    crit_slab,
                )
                dcv_b = None
                if has_draw_cv37_step and draw_cv37_onpol is not None:
                    d_obs_all, d_u37_all, d_seat_all, d_val_all, d_tgt_all, dcv_slot_start = (
                        draw_cv37_onpol
                    )
                    n_onpol_g = jnp.int32(d_obs_all.shape[0])
                    d_slot = dcv_slot_start.astype(jnp.int32)
                    in_onpol = (
                        (d_slot >= jnp.int32(0)) & (g_idx >= d_slot) & (g_idx < d_slot + n_onpol_g)
                    )
                    d_idx = jnp.clip(
                        g_idx - jnp.maximum(d_slot, jnp.int32(0)),
                        jnp.int32(0),
                        jnp.maximum(n_onpol_g - jnp.int32(1), jnp.int32(0)),
                    )
                    obs_b = lax.dynamic_index_in_dim(d_obs_all, d_idx, axis=0, keepdims=False)
                    u37_b = lax.dynamic_index_in_dim(d_u37_all, d_idx, axis=0, keepdims=False)
                    seat_b = lax.dynamic_index_in_dim(d_seat_all, d_idx, axis=0, keepdims=False)
                    val_b = (
                        lax.dynamic_index_in_dim(d_val_all, d_idx, axis=0, keepdims=False)
                        & in_onpol
                    )
                    tgt_b = lax.dynamic_index_in_dim(d_tgt_all, d_idx, axis=0, keepdims=False)
                    dcv_b = (obs_b, u37_b, seat_b, val_b, tgt_b)
                tok_item: Any = (
                    (cg.tok_tile_u32, cg.tok_meta_bf16) if crit_is_packed else cg.tok_pub_bf16
                )
                return (
                    tok_item,
                    cg.priv_extra_bf16,
                    cg.events_u32,
                    cg.event_lens,
                    cg.chosen_desc_i8,
                    cg.returns,
                    cg.rank4_soft_tgt,
                    cg.hlgauss_tgt,
                    cg.hlgauss_mask,
                    cg.tok_ext_bf16,
                    cg.chosen_cand_feat_bf16,
                    cg.u4_act,
                    dcv_b,
                )

            def _maybe_s3_permute_batch(batch_t, step_idx: jax.Array):
                if not use_s3_privq_replay:
                    return batch_t
                (
                    tok_p,
                    priv_ex,
                    ev,
                    el,
                    ch_desc,
                    ret,
                    rk4,
                    hlg,
                    hlgm,
                    tok_ext,
                    ch_cf,
                    u4_act_b,
                    dcv_b,
                ) = batch_t
                # Stratified scalar S_3 perm_id per microbatch: each 6-MB block visits all 6
                # elements of S_3 via group left-multiplication S3_COMPOSE[r_blk, pos], giving
                # exact Uniform(0..5) marginal per MB and taking the fast vectorized scalar
                # jnp.take path in s3_symmetry.py (eliminates 104.7 ms/gen dynamic gather).
                step_i32 = step_idx.astype(jnp.int32)
                blk_idx = step_i32 // jnp.int32(S3_NUM_PERMS)
                pos_in_blk = step_i32 % jnp.int32(S3_NUM_PERMS)
                s3_key = jax.random.fold_in(
                    jax.random.fold_in(tv_rng_key, jnp.int32(0x5333)),
                    blk_idx,
                )
                r_blk = jax.random.randint(s3_key, (), 0, S3_NUM_PERMS, dtype=jnp.int32)
                perm_id = jnp.asarray(S3_COMPOSE)[r_blk, pos_in_blk]
                if crit_is_packed:
                    tok_out: Any = permute_tok_pub_packed(tok_p[0], tok_p[1], perm_id)
                    perm_d = permute_privq_batch(
                        {
                            "priv_extra_bf16": priv_ex,
                            "tok_ext_bf16": tok_ext,
                            "events_u32": ev,
                            "chosen_desc_i8": ch_desc,
                        },
                        perm_id,
                    )
                else:
                    perm_d = permute_privq_batch(
                        {
                            "tok_pub_bf16": tok_p,
                            "priv_extra_bf16": priv_ex,
                            "tok_ext_bf16": tok_ext,
                            "events_u32": ev,
                            "chosen_desc_i8": ch_desc,
                        },
                        perm_id,
                    )
                    tok_out = perm_d["tok_pub_bf16"]
                if dcv_b is not None:
                    obs_d, u37_d, seat_d, val_d, tgt_dv4_d = dcv_b
                    obs_i = obs_d.astype(jnp.int32)
                    obs_p = jnp.where(
                        obs_i >= 0,
                        jnp.asarray(S3_TILE37_LUT)[perm_id, jnp.clip(obs_i, 0, 36)].astype(
                            obs_d.dtype
                        ),
                        obs_d,
                    )
                    u37_p = jnp.take(u37_d, jnp.asarray(S3_TILE37_GATHER)[perm_id], axis=-1)
                    dcv_b = (obs_p, u37_p, seat_d, val_d, tgt_dv4_d)
                return (
                    tok_out,
                    perm_d["priv_extra_bf16"],
                    perm_d["events_u32"],
                    el,
                    perm_d["chosen_desc_i8"],
                    ret,
                    rk4,
                    hlg,
                    hlgm,
                    perm_d["tok_ext_bf16"],
                    ch_cf,
                    u4_act_b,
                    dcv_b,
                )

            def _eval_crit_loss(p_eff, batch_t):
                (
                    tok_p,
                    priv_ex,
                    ev,
                    el,
                    ch_desc,
                    ret,
                    rk4,
                    hlg,
                    hlgm,
                    tok_ext,
                    ch_cf,
                    u4_act_b,
                    dcv_b,
                ) = batch_t
                if use_privq_tql and tql_idx_d is not None:
                    tok_tql = (
                        unpack_tok_pub_packed_jax(
                            tok_p[0][tql_idx_d],
                            tok_p[1][tql_idx_d],
                            s3_zero_suited_green=bool(privq_cfg.enable_s3_equiv),
                        )
                        if crit_is_packed
                        else tok_p[tql_idx_d]
                    )
                    tql_sub: tuple[jax.Array, ...] | None = (
                        (
                            tok_tql,
                            priv_ex[tql_idx_d],
                            ev[tql_idx_d],
                            el[tql_idx_d],
                            tok_ext[tql_idx_d],
                        )
                        if tok_ext is not None
                        else (
                            tok_tql,
                            priv_ex[tql_idx_d],
                            ev[tql_idx_d],
                            el[tql_idx_d],
                        )
                    )
                else:
                    tql_sub = None
                loss_c, aux_c = privq_minibatch_loss(
                    p_eff,
                    privq_cfg,
                    rl_cfg,
                    tokens_priv_bf16=None if crit_is_packed else tok_p,
                    tokens_packed=tok_p if crit_is_packed else None,
                    tokens_priv_extra_bf16=priv_ex,
                    tokens_ext_bf16=tok_ext,
                    events_u32=ev,
                    event_lens=el,
                    chosen_desc_i8=ch_desc,
                    chosen_cand_feat_bf16=ch_cf,
                    returns=ret,
                    rank4_soft_tgt=rk4,
                    hlgauss_tgt=hlg,
                    hlgauss_mask=hlgm,
                    u4=u4,
                    u4_act_b4=u4_act_b,
                    tql_sub_batch=tql_sub,
                    draw_cv37_batch=(dcv_b if has_draw_cv37_step else None),
                    kernel_ops=kops,
                )
                return loss_c, aux_c

            g_acc_flat, mb_aux, tv_aux = _critic_tv_phase(
                B_micro=B_micro,
                _eval_crit_loss=_eval_crit_loss,
                _fetch_replay_batch=_fetch_replay_batch,
                _maybe_s3_permute_batch=_maybe_s3_permute_batch,
                _stack_bb=_stack_bb,
                _unstack_bb=_unstack_bb,
                b_sub_tv=b_sub_tv,
                bb_vert_op=bb_vert_op,
                can_hoist_crit_eff=can_hoist_crit_eff,
                crit_is_packed=crit_is_packed,
                crit_ro_w_cfg=crit_ro_w_cfg,
                crit_slab=crit_slab,
                has_draw_cv37_step=has_draw_cv37_step,
                inv_ncrit=inv_ncrit,
                max_ev=max_ev,
                n_crit_mb=n_crit_mb,
                n_sub_tv=n_sub_tv,
                privq_bb_keys=privq_bb_keys,
                privq_cfg=privq_cfg,
                privq_params=privq_params,
                rep_aux_init=rep_aux_init,
                tv_active=tv_active,
                tv_aux_init=tv_aux_init,
                tv_fill=tv_fill,
                tv_n_passes=tv_n_passes,
                tv_ring=tv_ring,
                tv_rng_key=tv_rng_key,
                tv_weight=tv_weight,
                u4=u4,
                use_contig_tv=use_contig_tv,
                use_unified_tv=use_unified_tv,
                z0=z0,
            )

            if has_extra_grad_input:
                assert extra_grads is not None
                g_acc_flat = jax.tree.map(
                    lambda a, e: jnp.where(has_extra_grads, a + e, a),
                    g_acc_flat,
                    extra_grads,
                )

            eff_critic_muon_wd = (
                float(rl_cfg.critic_muon_wd)
                if float(rl_cfg.critic_muon_wd) >= 0.0
                else float(rl_cfg.muon_wd)
            )
            new_p, new_opt, om = optimizer_step(
                privq_params,
                g_acc_flat,
                privq_opt,
                privq_cfg,
                lr=lr,
                region_b_wd=rl_cfg.critic_wd,
                rl_cfg=rl_cfg,
                muon_wd=eff_critic_muon_wd,
                pion_active_override=pion_ov,
                hb_active_override=hb_ov,
                region_a_lr_mult=region_a_lr_mult,
                reset_muon_m=reset_muon_m,
                v73_new_layer_lr_mult=v73_new_layer_lr_mult,
                l2_init_params=(l2_init_params if critic_l2_init_wd > 0.0 else None),
                l2_init_wd=critic_l2_init_wd,
                **actor_opt_extra_kw,
            )
            return (
                new_p,
                new_opt,
                mb_aux,
                tv_aux,
                om.grad_norm_total,
                om.grad_norm_region_a,
                om.grad_norm_region_b,
                om.nonfinite,
            )

        return _critic_mb_step_impl

    critic_mb_step_fn = _make_critic_mb_step_fn(None, None)
    return CriticMbFns(
        critic_mb_step_fn=critic_mb_step_fn,
        make_critic_mb_step_phase=_make_critic_mb_step_fn,
    )
