from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from ...model import ParamsDict, forward_model, reprice_q4_rel_from_rank4
from ...rl_loss import compute_draw_cv37_trace, split_draw_cv37_own_opp
from ..misc_helpers import _project_v4_constant_sum
from ..packets import PackedRolloutGroup, _pkt_tokens_args
from ..sampling_helpers import build_commitment_gate_q_beh_bk


@dataclass
class SweepOneGroup:
    _sweep_one_group: Any


def build_sweep_one_group(
    *,
    B_micro: Any,
    actor_cfg: Any,
    can_run_draw_cv37: Any,
    draw_cv37_fwd_fn: Any,
    extract_sc_mid_fn: Any,
    mu_u4_tbl: Any,
    need_v_state_out: Any,
    privq_cfg: Any,
    pure_v_sweep: Any,
    q_beh_floor: Any,
    rkops: Any,
    rl_cfg: Any,
    run_actor_ema: Any,
    skip_q_pub_kw: Any,
    u4: Any,
    use_actor_qpub: Any,
    use_actor_vh_priv: Any,
    use_ema_bucket: Any,
    use_mu: Any,
    use_q_beh: Any,
    use_qb4: Any,
    use_single_interv: Any,
    use_vr3_otb: Any,
) -> SweepOneGroup:
    def _sweep_one_group(
        actor_ema: ParamsDict,
        privq_ema: ParamsDict,
        pkt_m: PackedRolloutGroup,
        ch_local_m: jax.Array,  # [B_micro] i32
        old_m: jax.Array,  # [B_micro, 32] f32
        hero_m: jax.Array,  # [B_micro] bool
        prof_seat_m: jax.Array | None = None,  # optional [B_micro, 4] i32 (multi-utility)
        draw_m: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
        | None = None,  # optional same-tick t DrawCV-37 (obs, u37, is_new, seat, td, kd)
    ):
        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        lc_i32 = pkt_m.legal_counts.astype(jnp.int32)
        valid_bk = slot_k < lc_i32[:, None]
        active_b = (lc_i32 >= 2) & hero_m.astype(jnp.bool_)

        tok_bf_m, tok_pk_m = _pkt_tokens_args(pkt_m)

        if run_actor_ema and (not use_ema_bucket):
            a_out = forward_model(
                actor_ema,
                actor_cfg,
                tok_bf_m,
                tokens_packed=tok_pk_m,
                tokens_ext_bf16=pkt_m.tok_ext_bf16,
                events_u32=pkt_m.events_u32,
                event_lens=pkt_m.event_lens,
                desc_bk=pkt_m.desc_bk,
                cand_feat_bf16=pkt_m.cand_feat_bf16,
                legal_counts=pkt_m.legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
                **skip_q_pub_kw,
            )
            assert a_out.action_logits is not None
            ema_masked = jnp.where(valid_bk, a_out.action_logits, -1.0e30)
            lp = jnp.where(valid_bk, jax.nn.log_softmax(ema_masked, axis=-1), -1.0e30)
            ema_lp_bk = jnp.where(active_b[:, None], lp, 0.0)
        else:
            ema_lp_bk = jnp.zeros((B_micro, 32), dtype=jnp.float32)

        u4_act_m: jax.Array = u4
        u4_rel4_m: jax.Array = u4
        if use_mu and (prof_seat_m is not None) and (mu_u4_tbl is not None):
            u4_seat_m = mu_u4_tbl[prof_seat_m]  # [B_micro, 4_abs, 4_rank]
            seat_m = pkt_m.actor_seat.astype(jnp.int32) & 3
            b_ar_m = jnp.arange(B_micro, dtype=jnp.int32)
            u4_act_m = u4_seat_m[b_ar_m, seat_m]  # [B_micro, 4]
            rel4_abs_m = (seat_m[:, None] + jnp.arange(4, dtype=jnp.int32)[None, :]) & 3
            u4_rel4_m = u4_seat_m[b_ar_m[:, None], rel4_abs_m]  # [B_micro, 4_rel, 4_rank]

        # Wave-3 #1 P0 FIX: widen need_v_state for ABC-2, DrawCV-37, OTB, and Single-Interv!
        need_v_state = bool(
            rl_cfg.adaptive_dr_cstar
            or use_actor_vh_priv
            or can_run_draw_cv37
            or use_vr3_otb
            or (not rl_cfg.use_q_boost)
            or use_single_interv
        )
        q_out = forward_model(
            privq_ema,
            privq_cfg,
            tok_bf_m,
            tokens_packed=tok_pk_m,
            tokens_priv_extra_bf16=pkt_m.priv_extra_bf16,
            tokens_ext_bf16=pkt_m.tok_ext_bf16,
            events_u32=pkt_m.events_u32,
            event_lens=pkt_m.event_lens,
            desc_bk=None if pure_v_sweep else pkt_m.desc_bk,
            cand_feat_bf16=None if pure_v_sweep else pkt_m.cand_feat_bf16,
            legal_counts=None if pure_v_sweep else pkt_m.legal_counts,
            return_dense_bk=not pure_v_sweep,
            u4=None if pure_v_sweep else u4_act_m,
            skip_value_head=not need_v_state,
            skip_belief_heads=True,
            kernel_ops=rkops,
        )
        if need_v_state_out:
            assert q_out.rank4_logits is not None
            if not rl_cfg.use_q_boost:
                # Exact zero-bias orthogonal projection onto the constant-sum hyperplane
                # sum_{s=0}^3 V_s(s) == sum(u4) (e.g. mean(u4) == +0.10 for arena).
                rk4_probs_m = jax.nn.softmax(q_out.rank4_logits.astype(jnp.float32), axis=-1)
                v_state_m: jax.Array | None = _project_v4_constant_sum(
                    rk4_probs_m,
                    u4_rel4_m,
                    u4_rel4_m if u4_rel4_m.ndim >= 2 else None,
                )[:, 0]
            else:
                u4_vs = u4_act_m if u4_act_m.ndim >= 2 else u4_act_m.astype(jnp.float32)[None, :]
                v_state_m = jnp.sum(
                    jax.nn.softmax(q_out.rank4_logits[:, 0, :].astype(jnp.float32), axis=-1)
                    * u4_vs,
                    axis=-1,
                )
        else:
            v_state_m = None
        cl_safe = jnp.clip(ch_local_m.astype(jnp.int32), 0, 31)
        ch_mask = slot_k == cl_safe[:, None]
        ch_desc_m = jnp.sum(
            jnp.where(ch_mask[:, :, None], pkt_m.desc_bk.astype(jnp.int32), jnp.int32(0)),
            axis=1,
        ).astype(jnp.int8)
        if pure_v_sweep:
            out_t: tuple[Any, ...] = (ch_desc_m,) if use_ema_bucket else (ema_lp_bk, ch_desc_m)
            p_old_bk: jax.Array | None = None
            z_old: jax.Array | None = None
            q_priv_bk: jax.Array | None = None
            v_exp_m: jax.Array | None = None
        else:
            assert q_out.action_logits is not None
            q_priv_bk = q_out.action_logits  # [B_micro, 32] f32
            p_old_bk = jnp.where(valid_bk, jnp.exp(old_m), 0.0)
            z_old = jnp.sum(p_old_bk, axis=-1)
            v_num = jnp.sum(p_old_bk * q_priv_bk, axis=-1)
            v_exp_m = jnp.where(z_old > 1.0e-7, v_num / jnp.maximum(z_old, 1.0e-30), v_num)
            q_ch_m = jnp.sum(jnp.where(ch_mask, q_priv_bk, 0.0), axis=-1)
            out_t = (
                (q_priv_bk, v_exp_m, q_ch_m, ch_desc_m)
                if use_ema_bucket
                else (ema_lp_bk, q_priv_bk, v_exp_m, q_ch_m, ch_desc_m)
            )
        ch_cf_m: jax.Array | None = None
        if pkt_m.cand_feat_bf16 is not None:
            ch_cf_m = jnp.sum(
                jnp.where(
                    ch_mask[:, :, None],
                    pkt_m.cand_feat_bf16.astype(jnp.float32),
                    jnp.float32(0.0),
                ),
                axis=1,
            ).astype(jnp.bfloat16)
            out_t = out_t + (ch_cf_m,)
        if rl_cfg.adv_spread_filter_q > 0.0:
            assert (
                p_old_bk is not None
                and z_old is not None
                and q_priv_bk is not None
                and v_exp_m is not None
            )
            p_old_norm = jnp.where(
                valid_bk,
                jnp.where(
                    z_old[:, None] > 1.0e-7,
                    p_old_bk / jnp.maximum(z_old[:, None], 1.0e-30),
                    p_old_bk,
                ),
                0.0,
            )
            dq_old = jnp.where(valid_bk, q_priv_bk - v_exp_m[:, None], 0.0)
            s_spread_m = jnp.sqrt(jnp.maximum(jnp.sum(p_old_norm * dq_old * dq_old, axis=-1), 0.0))
            out_t = out_t + (s_spread_m,)
        if need_v_state_out:
            assert v_state_m is not None
            out_t = out_t + (v_state_m,)
        q_beh_m: jax.Array | None = None
        if use_q_beh:
            q_beh_m, p_old_norm_q = build_commitment_gate_q_beh_bk(
                old_m,
                pkt_m.legal_counts,
                pkt_m.desc_bk,
                tok_bf_m,
                q_beh_floor,
                hero_mask=hero_m,
                tokens_packed=tok_pk_m,
            )
            p_old_ch = jnp.sum(jnp.where(ch_mask, p_old_norm_q, 0.0), axis=-1)
            q_beh_ch = jnp.sum(jnp.where(ch_mask, q_beh_m, 0.0), axis=-1)
            q_beh_is_m = jnp.where(
                (q_beh_ch > jnp.float32(1.0e-12)) & hero_m.astype(jnp.bool_),
                p_old_ch / jnp.maximum(q_beh_ch, jnp.float32(1.0e-12)),
                jnp.float32(1.0),
            )
            out_t = out_t + (q_beh_is_m,)
        if use_qb4:
            assert q_out.q_rank4_logits is not None and q_out.q_opp_rank4_logits is not None
            q4_rel = reprice_q4_rel_from_rank4(
                q_out.q_rank4_logits,
                q_out.q_opp_rank4_logits,
                u4_rel4_m,
                valid_mask=valid_bk,
            )
            if q_beh_m is not None:
                p_beh_bk = q_beh_m
            else:
                assert p_old_bk is not None and z_old is not None
                p_beh_bk = jnp.where(
                    valid_bk,
                    jnp.where(
                        z_old[:, None] > 1.0e-7,
                        p_old_bk / jnp.maximum(z_old[:, None], 1.0e-30),
                        p_old_bk,
                    ),
                    0.0,
                )
            v_exp4_rel_m = jnp.sum(p_beh_bk[..., None] * q4_rel, axis=1)
            q_ch4_rel_m = jnp.sum(jnp.where(ch_mask[:, :, None], q4_rel, jnp.float32(0.0)), axis=1)
            out_t = out_t + (v_exp4_rel_m, q_ch4_rel_m)
        if use_actor_qpub:
            assert q_out.q_rank4_logits is not None
            priv_q_rk4_probs_m = jax.nn.softmax(
                q_out.q_rank4_logits.astype(jnp.float32), axis=-1
            ).astype(jnp.bfloat16)
            out_t = out_t + (priv_q_rk4_probs_m,)
        if use_actor_vh_priv:
            assert q_out.rank4_logits is not None and q_out.hlgauss_logits is not None
            priv_v_rk4_probs_m = jax.nn.softmax(
                q_out.rank4_logits.astype(jnp.float32), axis=-1
            ).astype(jnp.bfloat16)
            priv_v_hlg_probs_m = jax.nn.softmax(
                q_out.hlgauss_logits.astype(jnp.float32), axis=-1
            ).astype(jnp.bfloat16)
            out_t = out_t + (priv_v_rk4_probs_m, priv_v_hlg_probs_m)
        if can_run_draw_cv37:
            assert draw_cv37_fwd_fn is not None and extract_sc_mid_fn is not None
            assert q_out.rank4_logits is not None
            sc_mid_m = extract_sc_mid_fn(privq_ema, privq_cfg, q_out.encoded, ch_desc_m, ch_cf_m)
            d_hat_m = draw_cv37_fwd_fn(privq_ema, q_out.encoded, sc_mid_m)
            abs_s_m = jnp.arange(4, dtype=jnp.int32)[None, :]
            act_s_m = (pkt_m.actor_seat.astype(jnp.int32) & 3)[:, None]
            rel_for_abs_m = (abs_s_m - act_s_m) & 3
            if draw_m is not None:
                d_obs_m, d_u37_m, d_new_m, d_seat_m, td_dm, kd_dm = draw_m
                draw_valid_m = (
                    (~td_dm.astype(jnp.bool_))
                    & (~kd_dm.astype(jnp.bool_))
                    & (d_new_m.astype(jnp.int32) > 0)
                )
                delta_draw_abs_4 = compute_draw_cv37_trace(
                    d_hat_m,
                    d_obs_m,
                    d_u37_m,
                    d_seat_m,
                    draw_valid_m,
                    actor_seat_b=pkt_m.actor_seat,
                )
                delta_draw_abs_m = split_draw_cv37_own_opp(delta_draw_abs_4, d_seat_m)
            else:
                delta_draw_abs_m = jnp.zeros((B_micro, 4, 2), dtype=jnp.float32)
            rp_v_m = jax.nn.softmax(q_out.rank4_logits.astype(jnp.float32), axis=-1)
            u4_v4_m = (
                u4_rel4_m.astype(jnp.float32)
                if u4_rel4_m.ndim == 3
                else u4_rel4_m.astype(jnp.float32)[None, None, :]
            )
            v_priv4_rel_m = jnp.sum(rp_v_m * u4_v4_m, axis=-1)
            v_priv4_abs_m = jnp.take_along_axis(v_priv4_rel_m, rel_for_abs_m, axis=-1)
            out_t = out_t + (delta_draw_abs_m, v_priv4_abs_m)
        return out_t

    return SweepOneGroup(_sweep_one_group=_sweep_one_group)
