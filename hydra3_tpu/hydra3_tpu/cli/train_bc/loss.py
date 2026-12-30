"""Actor and PrivQCritic masked microbatch BC loss functions."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.cli.train_bc.loss_common import (
    _as_bf16_opt,
    _as_bf16_u16,
    _bce_elem_with_logits,
    _decode_b1_target_4x37,
    _decode_b2_target_3x34,
    _huber_loss,
    _row_masks_from_batch,
    compute_global_denoms,
    compute_privq_denoms,
)
from hydra3_tpu.cli.train_bc.types import (
    K_MAX,
    BcBatch,
    BcGlobalDenoms,
    BcPrivqDeviceBatch,
    BcTrainConfig,
)
from hydra3_tpu.config import SEQ_LEN, V72ModelConfig
from hydra3_tpu.kernels.attn_s39_packed import unpack_games_3_3d
from hydra3_tpu.model import (
    ParamsDict,
    _f32,
    _gemm_bf16_to_f32,
    b1_cd1_fused_kl_loss,
    cand_target_head_forward,
    forward_model,
)
from hydra3_tpu.rl_loss import (
    critic_assign4x4_ce_loss,
    critic_perm24_ce_loss,
    hlgauss_open_tail_10k_probs,
    hlgauss_target_probs,
)


def _hlgauss_probs_for_mode(targets: jax.Array, mode: str) -> jax.Array:
    if str(mode).strip().lower() == "open_tail_10k":
        return hlgauss_open_tail_10k_probs(targets)
    return hlgauss_target_probs(targets)


def actor_bc_microbatch_loss(
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    mb: BcBatch,
    denoms: BcGlobalDenoms | None = None,
    *,
    kernel_ops: dict[str, Any] | None = None,
    label_smoothing: jax.Array | float | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute exact masked Actor BC loss (Policy CE + optional B1/B2/CandTarget/VH) for 1 microbatch."""
    B = int(mb.tok_pub_u16.shape[0])
    eff_denoms = compute_global_denoms(mb, bc_cfg) if denoms is None else denoms

    valid_bk, lc, lc_for_fwd, ch_safe, aux_valid, active_pol, w_pol = _row_masks_from_batch(
        mb.cand_mask_u8,
        mb.chosen_idx_i32,
        mb.actor_weight_f32,
        mb.forced_u8,
    )
    tok_pub_bf16 = _as_bf16_u16(mb.tok_pub_u16)
    tok_ext_bf16 = _as_bf16_opt(mb.tok_ext_u16) if actor_cfg.has_tok_ext else None
    cand_feat_bf16 = _as_bf16_opt(mb.cand_feat_u16) if actor_cfg.has_cand_feat else None
    ev_u32 = mb.events_u32 if actor_cfg.enable_event_gru else None
    ev_lens = mb.event_lens_i32 if actor_cfg.enable_event_gru else None

    want_cand_target = bool(
        bc_cfg.need_cand_target
        and ("cand_target.w" in actor_params)
        and (mb.kyoku_dpts_f32 is not None)
        and (bc_cfg.cand_target_all_rows or mb.critic_mask_f32 is not None)
    )
    ct_valid: jax.Array | None = None
    emit_ch_idx: jax.Array | None = None
    if want_cand_target:
        if bc_cfg.cand_target_all_rows:
            ct_valid = aux_valid
        else:
            assert mb.critic_mask_f32 is not None
            ct_valid = aux_valid & (mb.critic_mask_f32.astype(jnp.float32) > 0.0)
        emit_ch_idx = jnp.where(ct_valid, ch_safe, jnp.int32(-1))

    out = forward_model(
        actor_params,
        actor_cfg,
        tok_pub_bf16,
        tokens_ext_bf16=tok_ext_bf16,
        events_u32=ev_u32,
        event_lens=ev_lens,
        desc_bk=mb.cand_desc_i8,
        cand_feat_bf16=cand_feat_bf16,
        legal_counts=lc_for_fwd,
        return_dense_bk=True,
        skip_value_head=not bc_cfg.need_actor_value_head,
        skip_belief_heads=not (bc_cfg.need_b1 or bc_cfg.need_b2),
        skip_q_pub_head=True,
        kernel_ops=kernel_ops,
        emit_chosen_idx=emit_ch_idx,
    )
    assert out.action_logits is not None

    # Masked FP32 policy CE, win-masked label smoothing, top1/top3, entropy (pure VPU, zero SparseCore)
    logits_f = out.action_logits.astype(jnp.float32)
    masked_logits = jnp.where(valid_bk, logits_f, jnp.float32(-1.0e9))
    log_p = jax.nn.log_softmax(masked_logits, axis=-1)
    p = jnp.where(valid_bk, jax.nn.softmax(masked_logits, axis=-1), jnp.float32(0.0))

    ch_oh = jax.nn.one_hot(ch_safe, K_MAX, dtype=jnp.float32)
    ce_hard_row = -jnp.sum(ch_oh * log_p, axis=-1)
    if label_smoothing is not None:
        ls_val = jnp.clip(
            jnp.asarray(label_smoothing, dtype=jnp.float32),
            jnp.float32(0.0),
            jnp.float32(1.0),
        )
        kind_bk = mb.cand_desc_i8[:, :, 1].astype(jnp.int32)
        has_win = jnp.any(valid_bk & ((kind_bk == 9) | (kind_bk == 10)), axis=-1)
        eps_row = jnp.where((lc > 2) & (~has_win), ls_val, jnp.float32(0.0))
        mean_valid_logp = jnp.sum(
            jnp.where(valid_bk, log_p, jnp.float32(0.0)), axis=-1
        ) / jnp.maximum(lc.astype(jnp.float32), jnp.float32(1.0))
        ce_smooth_row = (jnp.float32(1.0) - eps_row) * ce_hard_row - eps_row * mean_valid_logp
        ce_loss_row = jnp.where(eps_row > 0.0, ce_smooth_row, ce_hard_row)
    elif float(bc_cfg.label_smoothing) > 0.0:
        ls = float(bc_cfg.label_smoothing)
        kind_bk = mb.cand_desc_i8[:, :, 1].astype(jnp.int32)
        has_win = jnp.any(valid_bk & ((kind_bk == 9) | (kind_bk == 10)), axis=-1)
        eps_row = jnp.where(
            (lc > 2) & (~has_win),
            jnp.float32(min(ls, 1.0)),
            jnp.float32(0.0),
        )
        mean_valid_logp = jnp.sum(
            jnp.where(valid_bk, log_p, jnp.float32(0.0)), axis=-1
        ) / jnp.maximum(lc.astype(jnp.float32), jnp.float32(1.0))
        ce_loss_row = (jnp.float32(1.0) - eps_row) * ce_hard_row - eps_row * mean_valid_logp
    else:
        ce_loss_row = ce_hard_row

    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    z_ch = jnp.sum(ch_oh * lax.stop_gradient(masked_logits), axis=-1)[:, None]
    better_mask = (
        valid_bk
        & (slot_k != ch_safe[:, None])
        & ((masked_logits > z_ch) | ((masked_logits == z_ch) & (slot_k < ch_safe[:, None])))
    )
    n_better = jnp.sum(better_mask.astype(jnp.int32), axis=-1)
    top1_row = (n_better == 0).astype(jnp.float32)
    top3_row = (n_better < 3).astype(jnp.float32)
    ent_row = -jnp.sum(jnp.where(valid_bk, p * log_p, jnp.float32(0.0)), axis=-1)

    inv_pol_w = jnp.where(
        eff_denoms.pol_w > 0.0,
        jnp.float32(1.0) / jnp.maximum(eff_denoms.pol_w, jnp.float32(1.0e-30)),
        jnp.float32(0.0),
    )
    sum_w_ce_hard = jnp.sum(jnp.where(active_pol, w_pol * ce_hard_row, jnp.float32(0.0)))
    sum_w_ce_smooth = jnp.sum(jnp.where(active_pol, w_pol * ce_loss_row, jnp.float32(0.0)))
    sum_w_top1 = jnp.sum(jnp.where(active_pol, w_pol * top1_row, jnp.float32(0.0)))
    sum_w_top3 = jnp.sum(jnp.where(active_pol, w_pol * top3_row, jnp.float32(0.0)))
    sum_w_ent = jnp.sum(jnp.where(active_pol, w_pol * ent_row, jnp.float32(0.0)))
    sum_w_pol = jnp.sum(w_pol)

    l_pol = sum_w_ce_smooth * inv_pol_w
    total_loss = l_pol

    # B1_CD1 belief auxiliary loss
    l_b1 = jnp.float32(0.0)
    if bc_cfg.need_b1 and (mb.b1_target_u8 is not None) and (out.b1_logits is not None):
        b1_raw = _decode_b1_target_4x37(mb.b1_target_u8)
        b1_tgt = jnp.where(aux_valid[:, None, None], b1_raw, jnp.float32(0.0))
        b1_row = jnp.sum(b1_tgt, axis=-1)
        b1_col = jnp.sum(b1_tgt, axis=-2)
        b1_row_act = aux_valid & (jnp.sum(b1_row, axis=-1) > 0.0)
        micro_b1_n = jnp.sum(b1_row_act.astype(jnp.float32))
        l_b1_micro = b1_cd1_fused_kl_loss(
            out.b1_logits,
            b1_tgt,
            b1_row,
            b1_col,
            valid_mask=b1_row_act.astype(jnp.float32),
        )
        b1_scale = jnp.where(
            eff_denoms.b1_n > 0.0,
            micro_b1_n / jnp.maximum(eff_denoms.b1_n, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        l_b1 = l_b1_micro * b1_scale
        total_loss = total_loss + jnp.float32(bc_cfg.b1_weight) * l_b1

    # B2a wait & B2b danger auxiliary losses
    l_b2a = jnp.float32(0.0)
    l_b2b = jnp.float32(0.0)
    if (
        bc_cfg.need_b2
        and (mb.b2_wait_u8 is not None)
        and (mb.b2_danger_u8 is not None)
        and (out.b2_wait_logits is not None)
        and (out.b2_danger_logits is not None)
    ):
        aux_f = aux_valid.astype(jnp.float32)
        inv_b2_denom = jnp.where(
            eff_denoms.aux_n > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.aux_n * jnp.float32(102.0), jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        b2w_tgt = _decode_b2_target_3x34(mb.b2_wait_u8)
        b2d_tgt = _decode_b2_target_3x34(mb.b2_danger_u8)
        e_w = _bce_elem_with_logits(out.b2_wait_logits, b2w_tgt, pos_weight=bc_cfg.b2_pos_weight)
        e_d = _bce_elem_with_logits(out.b2_danger_logits, b2d_tgt, pos_weight=bc_cfg.b2_pos_weight)
        l_b2a = jnp.sum(e_w * aux_f[:, None, None]) * inv_b2_denom
        l_b2b = jnp.sum(e_d * aux_f[:, None, None]) * inv_b2_denom
        if bc_cfg.b2_mean_weight:
            total_loss = total_loss + jnp.float32(0.5 * bc_cfg.b2_weight) * (l_b2a + l_b2b)
        else:
            total_loss = (
                total_loss
                + jnp.float32(bc_cfg.b2_weight) * l_b2a
                + jnp.float32(bc_cfg.b2_weight) * l_b2b
            )

    # Optional Actor CandidateTarget auxiliary head
    l_ct = jnp.float32(0.0)
    if want_cand_target:
        assert ct_valid is not None and mb.kyoku_dpts_f32 is not None
        if out.chosen_mid_act is not None:
            ch_mid = (
                lax.stop_gradient(out.chosen_mid_act)
                if bc_cfg.cand_target_stop_grad
                else out.chosen_mid_act
            )
            ct_logits = _gemm_bf16_to_f32(ch_mid, actor_params["cand_target.w"]) + _f32(
                actor_params["cand_target.b"]
            )
        else:
            enc_b39 = (
                unpack_games_3_3d(out.encoded, int(out.encoded.shape[0]), B)
                if int(out.encoded.shape[1]) != SEQ_LEN
                else out.encoded
            )
            b_ar = jnp.arange(B, dtype=jnp.int32)
            chosen_desc_b = mb.cand_desc_i8[b_ar, ch_safe]
            chosen_cf_b = cand_feat_bf16[b_ar, ch_safe] if cand_feat_bf16 is not None else None
            ct_logits = cand_target_head_forward(
                actor_params,
                actor_cfg,
                enc_b39,
                chosen_desc_b,
                chosen_cand_feat_bf16=chosen_cf_b,
                stop_grad_scorer=bool(bc_cfg.cand_target_stop_grad),
            )
        h_f = lax.stop_gradient(mb.kyoku_dpts_f32.astype(jnp.float32))
        t_gain = (h_f >= 1000.0).astype(jnp.float32)
        t_bigwin = (h_f >= 3900.0).astype(jnp.float32)
        t_loss = (h_f <= -2000.0).astype(jnp.float32)
        t_dpts = jnp.clip(h_f / jnp.float32(8000.0), jnp.float32(-3.0), jnp.float32(3.0))
        per_row_ct = jnp.float32(0.25) * (
            _bce_elem_with_logits(ct_logits[:, 0], t_gain)
            + _bce_elem_with_logits(ct_logits[:, 1], t_bigwin)
            + _bce_elem_with_logits(ct_logits[:, 2], t_loss)
            + _huber_loss(ct_logits[:, 3] - t_dpts, 1.0)
        )
        inv_ct = jnp.where(
            eff_denoms.ct_n > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.ct_n, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        l_ct = jnp.sum(jnp.where(ct_valid, per_row_ct, jnp.float32(0.0))) * inv_ct
        total_loss = total_loss + jnp.float32(bc_cfg.cand_target_weight) * l_ct

    # Optional Actor ValueHead (off by default in BC)
    if (
        bc_cfg.actor_rank4_weight > 0.0
        and (out.rank4_logits is not None)
        and (mb.final_rank4_u8 is not None)
        and (bc_cfg.actor_vh_all_rows or mb.critic_mask_f32 is not None)
    ):
        rk4_i32 = mb.final_rank4_u8.astype(jnp.int32)
        if bc_cfg.actor_vh_all_rows:
            act_row_valid = aux_valid
        else:
            assert mb.critic_mask_f32 is not None
            act_row_valid = aux_valid & (mb.critic_mask_f32.astype(jnp.float32) > 0.0)
        act_v_valid = act_row_valid[:, None] & (rk4_i32 >= 0) & (rk4_i32 < 4)
        rk4_oh = jax.nn.one_hot(jnp.clip(rk4_i32, 0, 3), 4, dtype=jnp.float32)
        log_pv = jax.nn.log_softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
        v_ce_b4 = -jnp.sum(rk4_oh * log_pv, axis=-1)
        inv_av = jnp.where(
            eff_denoms.actor_v_seat_n > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.actor_v_seat_n, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        l_av = jnp.sum(jnp.where(act_v_valid, v_ce_b4, jnp.float32(0.0))) * inv_av
        total_loss = total_loss + jnp.float32(bc_cfg.actor_rank4_weight) * l_av

    if (
        bc_cfg.actor_hlgauss_weight > 0.0
        and (out.hlgauss_logits is not None)
        and (mb.kyoku_dpts_f32 is not None)
        and (bc_cfg.actor_vh_all_rows or mb.critic_mask_f32 is not None)
    ):
        if bc_cfg.actor_vh_all_rows:
            ah_valid = aux_valid
            ah_w = aux_valid.astype(jnp.float32)
        else:
            assert mb.critic_mask_f32 is not None
            crit_w = jnp.maximum(mb.critic_mask_f32.astype(jnp.float32), jnp.float32(0.0))
            ah_valid = aux_valid & (crit_w > 0.0)
            ah_w = crit_w
        p_hlg = _hlgauss_probs_for_mode(mb.kyoku_dpts_f32, bc_cfg.hlgauss_mode)
        log_ph = jax.nn.log_softmax(out.hlgauss_logits.astype(jnp.float32), axis=-1)
        hlg_b = -jnp.sum(p_hlg * log_ph, axis=-1)
        inv_ah = jnp.where(
            eff_denoms.actor_hlg_w > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.actor_hlg_w, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        l_ah = jnp.sum(jnp.where(ah_valid, ah_w * hlg_b, jnp.float32(0.0))) * inv_ah
        total_loss = total_loss + jnp.float32(bc_cfg.actor_hlgauss_weight) * l_ah

    aux = {
        "actor_loss": total_loss,
        "sum_w_ce_hard": sum_w_ce_hard,
        "sum_w_ce_smooth": sum_w_ce_smooth,
        "sum_w_top1": sum_w_top1,
        "sum_w_top3": sum_w_top3,
        "sum_w_ent": sum_w_ent,
        "sum_w_pol": sum_w_pol,
        "l_b1": l_b1,
        "l_b2": jnp.float32(0.5) * (l_b2a + l_b2b),
        "l_cand_target": l_ct,
    }
    return total_loss, aux


def privq_bc_microbatch_loss(
    privq_params: ParamsDict,
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    mb: BcBatch | BcPrivqDeviceBatch,
    u4: jax.Array,
    denoms: BcGlobalDenoms | None = None,
    *,
    kernel_ops: dict[str, Any] | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute exact masked PrivQCritic BC loss (chosen Q_rk4/Q_mse + V_rk4 + HL-Gauss) with Pure-V Skip."""
    B = int(mb.tok_pub_u16.shape[0])
    eff_denoms = compute_privq_denoms(mb) if denoms is None else denoms

    tok_pub_bf16 = _as_bf16_u16(mb.tok_pub_u16)
    priv_extra_bf16 = _as_bf16_opt(mb.priv_extra_u16)
    tok_ext_bf16 = _as_bf16_opt(mb.tok_ext_u16) if privq_cfg.has_tok_ext else None
    cand_feat_bf16 = _as_bf16_opt(mb.cand_feat_u16) if privq_cfg.has_cand_feat else None
    ev_u32 = mb.events_u32 if privq_cfg.enable_event_gru else None
    ev_lens = mb.event_lens_i32 if privq_cfg.enable_event_gru else None

    ch_i32 = mb.chosen_idx_i32.astype(jnp.int32)
    ch_in_bounds = (ch_i32 >= 0) & (ch_i32 < K_MAX)
    ch_safe = jnp.clip(ch_i32, 0, K_MAX - 1)
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    ch_is_legal = jnp.any((mb.cand_mask_u8 != 0) & (slot_k == ch_safe[:, None]), axis=-1)

    pure_v = bc_cfg.pure_v_mode
    if pure_v:
        chosen_desc_b = None
        chosen_cf_b = None
    else:
        b_ar = jnp.arange(B, dtype=jnp.int32)
        chosen_desc_b = mb.cand_desc_i8[b_ar, ch_safe]
        chosen_cf_b = None if cand_feat_bf16 is None else cand_feat_bf16[b_ar, ch_safe]

    out = forward_model(
        privq_params,
        privq_cfg,
        tok_pub_bf16,
        tokens_priv_extra_bf16=priv_extra_bf16,
        tokens_ext_bf16=tok_ext_bf16,
        events_u32=ev_u32,
        event_lens=ev_lens,
        chosen_desc_i8=chosen_desc_b,
        chosen_cand_feat_bf16=chosen_cf_b,
        u4=u4,
        skip_value_head=not bc_cfg.need_critic_value_head,
        skip_belief_heads=True,
        skip_q_pub_head=True,
        fix_qmse_jacobian=True,
        kernel_ops=kernel_ops,
    )

    assert mb.critic_mask_f32 is not None and mb.final_rank4_u8 is not None
    crit_w = jnp.maximum(mb.critic_mask_f32.astype(jnp.float32), jnp.float32(0.0))
    crit_valid = crit_w > 0.0
    rk4_i32 = mb.final_rank4_u8.astype(jnp.int32)
    rk4_in_range = (rk4_i32 >= 0) & (rk4_i32 < 4)
    rk4_safe = jnp.clip(rk4_i32, 0, 3)
    rk4_oh = jax.nn.one_hot(rk4_safe, 4, dtype=jnp.float32)  # [B, 4, 4]

    total_loss = jnp.float32(0.0)
    l_q_ce = jnp.float32(0.0)
    l_q_mse = jnp.float32(0.0)
    sum_w_q_ce = jnp.float32(0.0)
    sum_w_q_mse = jnp.float32(0.0)
    sum_w_q = jnp.float32(0.0)

    if not pure_v:
        assert out.q_rank4_logits is not None and out.action_logits is not None
        q_valid = crit_valid & ch_in_bounds & ch_is_legal & rk4_in_range[:, 0]
        q_w = jnp.where(q_valid, crit_w, jnp.float32(0.0))
        inv_q_w = jnp.where(
            eff_denoms.q_w > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.q_w, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        log_pq = jax.nn.log_softmax(out.q_rank4_logits.astype(jnp.float32), axis=-1)
        q_ce_b = -jnp.sum(rk4_oh[:, 0, :] * log_pq, axis=-1)
        sum_w_q_ce = jnp.sum(jnp.where(q_valid, q_w * q_ce_b, jnp.float32(0.0)))
        l_q_ce = sum_w_q_ce * inv_q_w

        u4_f = u4.astype(jnp.float32)
        u_tgt = u4_f[rk4_safe[:, 0]]
        q_u = out.action_logits.astype(jnp.float32)
        err = q_u - u_tgt
        q_huber = float(bc_cfg.q_huber_delta)
        q_err_b = _huber_loss(err, q_huber) if q_huber > 0.0 else (jnp.float32(0.5) * err * err)
        sum_w_q_mse = jnp.sum(jnp.where(q_valid, q_w * q_err_b, jnp.float32(0.0)))
        l_q_mse = sum_w_q_mse * inv_q_w
        sum_w_q = jnp.sum(q_w)

        if bc_cfg.q_rk4_weight > 0.0:
            total_loss = total_loss + jnp.float32(bc_cfg.q_rk4_weight) * l_q_ce
        if bc_cfg.q_mse_weight > 0.0:
            total_loss = total_loss + jnp.float32(bc_cfg.q_mse_weight) * l_q_mse

    l_v_ce = jnp.float32(0.0)
    sum_w_v_ce = jnp.float32(0.0)
    sum_w_v_seat = jnp.float32(0.0)
    if bc_cfg.critic_rank4_weight > 0.0 and (out.rank4_logits is not None):
        v_valid = crit_valid[:, None] & rk4_in_range
        v_w = jnp.where(v_valid, crit_w[:, None], jnp.float32(0.0))
        inv_v_w = jnp.where(
            eff_denoms.v_seat_w > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.v_seat_w, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        sum_w_v_seat = jnp.sum(v_w)
        if privq_cfg.uses_critic_perm24 and (out.perm24_logits is not None):
            rk4_tgt_masked = jnp.where(v_valid[..., None], rk4_oh, jnp.float32(0.0))
            l_v_ce_micro = critic_perm24_ce_loss(
                out.rank4_logits,
                out.perm24_logits,
                rk4_tgt_masked,
            )
            sum_w_v_ce = l_v_ce_micro * sum_w_v_seat
            l_v_ce = sum_w_v_ce * inv_v_w
        elif privq_cfg.uses_critic_assign4x4 and (out.assign4x4_logits is not None):
            rk4_tgt_masked = jnp.where(v_valid[..., None], rk4_oh, jnp.float32(0.0))
            l_v_ce_micro = critic_assign4x4_ce_loss(
                out.assign4x4_logits,
                rk4_tgt_masked,
            )
            sum_w_v_ce = l_v_ce_micro * sum_w_v_seat
            l_v_ce = sum_w_v_ce * inv_v_w
        else:
            log_pv = jax.nn.log_softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
            v_ce_b4 = -jnp.sum(rk4_oh * log_pv, axis=-1)
            sum_w_v_ce = jnp.sum(jnp.where(v_valid, v_w * v_ce_b4, jnp.float32(0.0)))
            l_v_ce = sum_w_v_ce * inv_v_w
        total_loss = total_loss + jnp.float32(bc_cfg.critic_rank4_weight) * l_v_ce

    l_v_hlg = jnp.float32(0.0)
    sum_w_hlg = jnp.float32(0.0)
    sum_hlg_w = jnp.float32(0.0)
    if (
        bc_cfg.critic_hlgauss_weight > 0.0
        and (out.hlgauss_logits is not None)
        and (mb.kyoku_dpts_f32 is not None)
    ):
        p_hlg = _hlgauss_probs_for_mode(mb.kyoku_dpts_f32, bc_cfg.hlgauss_mode)
        log_ph = jax.nn.log_softmax(out.hlgauss_logits.astype(jnp.float32), axis=-1)
        hlg_b = -jnp.sum(p_hlg * log_ph, axis=-1)
        inv_hlg_w = jnp.where(
            eff_denoms.hlg_w > 0.0,
            jnp.float32(1.0) / jnp.maximum(eff_denoms.hlg_w, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        sum_w_hlg = jnp.sum(jnp.where(crit_valid, crit_w * hlg_b, jnp.float32(0.0)))
        sum_hlg_w = jnp.sum(jnp.where(crit_valid, crit_w, jnp.float32(0.0)))
        l_v_hlg = sum_w_hlg * inv_hlg_w
        total_loss = total_loss + jnp.float32(bc_cfg.critic_hlgauss_weight) * l_v_hlg

    aux = {
        "critic_loss": total_loss,
        "sum_w_q_ce": sum_w_q_ce,
        "sum_w_q_mse": sum_w_q_mse,
        "sum_w_q": sum_w_q,
        "sum_w_v_ce": sum_w_v_ce,
        "sum_w_v_seat": sum_w_v_seat,
        "sum_w_hlg": sum_w_hlg,
        "sum_hlg_w": sum_hlg_w,
    }
    return total_loss, aux
