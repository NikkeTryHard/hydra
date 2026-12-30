"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
)
from ..model import (
    ParamsDict,
    _apply_chi_geom_emb,
    _decode_chi_geom_onehot,
    _decode_edit_desc,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _pack_shared_scorer_table,
    forward_model,
)


def opd_buffer_minibatch_loss(
    actor_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tok_pub_u16: jax.Array,  # [B_opd, 39, 128] u16 (or bf16)
    events_u32: jax.Array,  # [B_opd, max_events] u32 (72 or 96)
    event_lens: jax.Array,  # [B_opd] i32
    desc_bk: jax.Array,  # [B_opd, 32, 16] i8
    legal_counts: jax.Array,  # [B_opd] i32
    sigma_star: jax.Array,  # [B_opd, 32] f32 (guard-clean!)
    q_completed: jax.Array,  # [B_opd, 32] f32
    old_logits: jax.Array,  # [B_opd, 32] f32
    override_mask: jax.Array,  # [B_opd] bool/u8
    dq_gain: jax.Array,  # [B_opd] f32
    gamma_purif: jax.Array,  # [B_opd] f32
    tok_ext_u16: jax.Array | None = None,  # [B_opd, 39, 16] u16/bf16 (v7.3)
    cand_feat_u16: jax.Array | None = None,  # [B_opd, 32, 16] u16/bf16 (v7.3)
    valid_row_mask: jax.Array | None = None,
    kernel_ops: dict[str, Any] | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Stage-S3 dense Buffer-OPD loss over offloaded tactical search shards.

    - Override rows (`override_mask > 0.5`): EV-gain-weighted straight-through FKL with
      `w_ov = clip(dq_gain / 0.02, 0.5, 4.0) * gamma_purif` and exact bounded gradient `pi - sigma*`.
    - Matched non-override anchor rows (`override_mask <= 0.5`):
      `anchor_weight * (0.85 * SRKL(0.10) + 0.15 * SKL(0.10))` weighted by `gamma_purif`.
    - Emits staleness drift `opd_buf_kl_drift = mean(KL(pi_theta || pi_old))`,
      `opd_buf_ov_retention`, and exact logit gradient norm squared `opd_buf_g_sq`.
    """
    from ..search_opd_tpu import opd_skew_kl_per_row

    out = forward_model(
        actor_params,
        cfg,
        tok_pub_u16,
        tokens_ext_bf16=tok_ext_u16,
        events_u32=events_u32,
        event_lens=event_lens,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat_u16,
        legal_counts=legal_counts,
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=kernel_ops,
    )
    assert out.action_logits is not None
    logits_bk = out.action_logits.astype(jnp.float32)  # [B_opd, 32]
    k_max = int(logits_bk.shape[-1])
    lc = legal_counts.astype(jnp.int32)
    slot_k = jnp.arange(k_max, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < lc[:, None]

    masked_logits = jnp.where(valid_bk, logits_bk, jnp.float32(-1.0e30))
    log_pi_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked_logits, axis=-1), jnp.float32(0.0))
    pi_bk = jnp.where(valid_bk, jax.nn.softmax(masked_logits, axis=-1), jnp.float32(0.0))

    sig_raw = lax.stop_gradient(
        jnp.where(valid_bk, jnp.maximum(sigma_star.astype(jnp.float32), 0.0), 0.0)
    )
    sig_sum = jnp.sum(sig_raw, axis=-1, keepdims=True)
    row_ok = (lc >= 2) & (sig_sum[:, 0] > 1.0e-30)
    if valid_row_mask is not None:
        row_ok = row_ok & (valid_row_mask.astype(jnp.float32) > 0.5)
    p_tgt = jnp.where(valid_bk & row_ok[:, None], sig_raw / jnp.maximum(sig_sum, 1.0e-30), 0.0)
    p_pos = valid_bk & (p_tgt > 0.0)
    log_p_s = jnp.log(jnp.where(p_pos, p_tgt, jnp.float32(1.0)))

    ov_b = row_ok & (override_mask.astype(jnp.float32) > 0.5)
    anc_b = row_ok & (~ov_b)
    gam_b = lax.stop_gradient(jnp.maximum(gamma_purif.astype(jnp.float32), 0.0))
    dq_b = lax.stop_gradient(dq_gain.astype(jnp.float32))
    anchor_w = float(getattr(rl_cfg, "opd_buffer_anchor_weight", 0.35))
    skew_alpha = float(getattr(rl_cfg, "opd_skew_alpha", 0.10))
    srkl_w = float(getattr(rl_cfg, "opd_srkl_weight", 0.85))
    skl_w = float(getattr(rl_cfg, "opd_skl_weight", 0.15))

    w_ov = jnp.clip(dq_b / jnp.float32(0.02), jnp.float32(0.5), jnp.float32(4.0)) * gam_b
    w_anc = jnp.float32(anchor_w) * gam_b
    row_w = jnp.where(ov_b, w_ov, jnp.where(anc_b, w_anc, jnp.float32(0.0)))

    # Straight-through FKL on overrides: exact gradient `pi_theta - sigma_star` (identical to
    # `-sum(sigma_star * log_pi_theta)`), zero dead-zone clip, and 0.0 loss at `pi_theta == sigma*`.
    lr_fwd_raw = jnp.where(p_pos, log_p_s - log_pi_bk, jnp.float32(0.0))
    lr_fwd_st = lr_fwd_raw + lax.stop_gradient(jnp.clip(lr_fwd_raw, -3.0, 3.0) - lr_fwd_raw)
    fkl_ov_row = jnp.sum(jnp.where(p_pos, p_tgt * lr_fwd_st, jnp.float32(0.0)), axis=-1)

    anc_per_row, srkl_row, skl_row, _, act_t1, tgt_t1 = opd_skew_kl_per_row(
        logits_bk,
        p_tgt,
        lc,
        alpha=skew_alpha,
        srkl_weight=srkl_w,
        skl_weight=skl_w,
        clip_log_ratio=3.0,
        ts_override_fkl=False,
    )

    n_valid = jnp.sum(row_ok.astype(jnp.float32))
    inv_n = jnp.where(n_valid > 0.0, 1.0 / jnp.maximum(n_valid, 1.0e-30), jnp.float32(0.0))
    n_ov = jnp.sum(ov_b.astype(jnp.float32))
    inv_ov = jnp.where(n_ov > 0.0, 1.0 / jnp.maximum(n_ov, 1.0e-30), jnp.float32(0.0))
    n_anc = jnp.sum(anc_b.astype(jnp.float32))
    inv_anc = jnp.where(n_anc > 0.0, 1.0 / jnp.maximum(n_anc, 1.0e-30), jnp.float32(0.0))

    per_row = jnp.where(ov_b, fkl_ov_row, jnp.where(anc_b, anc_per_row, jnp.float32(0.0)))
    loss = jnp.sum(row_w * per_row) * inv_n

    # Exact logit-space gradient norm squared ||dL/dlogits||^2 for global RMS scaling in trainer.py
    logits_sg = lax.stop_gradient(logits_bk)
    row_w_sg = lax.stop_gradient(row_w)
    inv_n_sg = lax.stop_gradient(inv_n)

    def _buf_logits_loss(z_bk: jax.Array) -> jax.Array:
        m_z = jnp.where(valid_bk, z_bk, jnp.float32(-1.0e30))
        lp_z = jnp.where(valid_bk, jax.nn.log_softmax(m_z, axis=-1), jnp.float32(0.0))
        lr_z_raw = jnp.where(p_pos, log_p_s - lp_z, jnp.float32(0.0))
        lr_z_st = lr_z_raw + lax.stop_gradient(jnp.clip(lr_z_raw, -3.0, 3.0) - lr_z_raw)
        fkl_z = jnp.sum(jnp.where(p_pos, p_tgt * lr_z_st, jnp.float32(0.0)), axis=-1)
        anc_z, *_ = opd_skew_kl_per_row(
            z_bk,
            p_tgt,
            lc,
            alpha=skew_alpha,
            srkl_weight=srkl_w,
            skl_weight=skl_w,
            clip_log_ratio=3.0,
            ts_override_fkl=False,
        )
        pr_z = jnp.where(ov_b, fkl_z, jnp.where(anc_b, anc_z, jnp.float32(0.0)))
        return jnp.sum(row_w_sg * pr_z) * inv_n_sg

    g_buf_bk = jax.grad(_buf_logits_loss)(logits_sg)
    opd_buf_g_sq = lax.stop_gradient(jnp.sum(g_buf_bk * g_buf_bk))

    # Staleness telemetry KL(pi_theta || pi_old), override retention, and search Q EV lift
    old_masked = jnp.where(
        valid_bk, lax.stop_gradient(old_logits.astype(jnp.float32)), jnp.float32(-1.0e30)
    )
    log_pi_old = jnp.where(valid_bk, jax.nn.log_softmax(old_masked, axis=-1), jnp.float32(0.0))
    pi_old = jnp.where(valid_bk, jax.nn.softmax(old_masked, axis=-1), jnp.float32(0.0))
    kl_drift_row = jnp.sum(
        jnp.where(valid_bk, pi_bk * (log_pi_bk - log_pi_old), jnp.float32(0.0)), axis=-1
    )
    opd_buf_kl_drift = lax.stop_gradient(
        jnp.sum(jnp.where(row_ok, kl_drift_row, jnp.float32(0.0))) * inv_n
    )
    opd_buf_ov_retention = lax.stop_gradient(
        jnp.sum(jnp.where(ov_b, (act_t1 == tgt_t1).astype(jnp.float32), jnp.float32(0.0))) * inv_ov
    )
    opd_buf_top1_overlap = lax.stop_gradient(
        jnp.sum(jnp.where(row_ok, (act_t1 == tgt_t1).astype(jnp.float32), jnp.float32(0.0))) * inv_n
    )
    q_comp_f = lax.stop_gradient(
        jnp.where(valid_bk, q_completed.astype(jnp.float32), jnp.float32(0.0))
    )
    ev_lift_row = jnp.sum(jnp.where(valid_bk, (pi_bk - pi_old) * q_comp_f, 0.0), axis=-1)
    opd_buf_q_ev_lift = lax.stop_gradient(jnp.sum(jnp.where(row_ok, ev_lift_row, 0.0)) * inv_n)

    aux = {
        "loss_opd_buf": loss,
        "opd_buf_fkl_ov": lax.stop_gradient(jnp.sum(jnp.where(ov_b, fkl_ov_row, 0.0)) * inv_ov),
        "opd_buf_kl_anc": lax.stop_gradient(jnp.sum(jnp.where(anc_b, anc_per_row, 0.0)) * inv_anc),
        "opd_buf_kl_rev": lax.stop_gradient(jnp.sum(jnp.where(anc_b, srkl_row, 0.0)) * inv_anc),
        "opd_buf_kl_fwd": lax.stop_gradient(jnp.sum(jnp.where(anc_b, skl_row, 0.0)) * inv_anc),
        "opd_buf_kl_drift": opd_buf_kl_drift,
        "opd_buf_ov_retention": opd_buf_ov_retention,
        "opd_buf_top1_overlap": opd_buf_top1_overlap,
        "opd_buf_g_sq": opd_buf_g_sq,
        "opd_buf_q_ev_lift": opd_buf_q_ev_lift,
        "opd_buf_active_rows": lax.stop_gradient(n_valid),
        "opd_buf_ov_rows": lax.stop_gradient(n_ov),
        "opd_buf_anc_rows": lax.stop_gradient(n_anc),
        "opd_buf_purif_gamma": lax.stop_gradient(jnp.sum(jnp.where(row_ok, gam_b, 0.0)) * inv_n),
    }
    return loss, aux


def _chosen_q_rank4_opp_ce_loss(
    privq_params: ParamsDict,
    encoded: jax.Array,
    chosen_desc: jax.Array,
    opp_rank4_tgt: jax.Array,  # [B, 3, 4] f32 (relative seats 1..3)
    active_b: jax.Array,  # [B] bool
    n_act: jax.Array,  # scalar f32 >= 1
    chosen_cand_feat_bf16: jax.Array | None = None,
) -> jax.Array:
    """Exact 3-opponent DistQ-Rank4 CE scaled by 1/3 (matches CUDA v72_model_bwd.cu:1351)."""
    B = chosen_desc.shape[0]
    enc_b39 = (
        encoded[:, : 3 * SEQ_LEN, :].reshape(-1, SEQ_LEN, encoded.shape[-1])[:B]
        if encoded.shape[1] != SEQ_LEN
        else encoded
    )
    tiles = enc_b39[:, 0:34, :]
    seats = enc_b39[:, 34:38, :]
    glob = enc_b39[:, 38, :]

    r = chosen_desc.astype(jnp.int32)
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(r)
    shared_tbl = _pack_shared_scorer_table(privq_params)

    oh_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.bfloat16) * pri_ok[:, None].astype(jnp.bfloat16)
    t_pri = jnp.einsum("bt,btw->bw", oh_pri, tiles, preferred_element_type=jnp.float32).astype(
        jnp.bfloat16
    )
    p_pri = _gemm_bf16(t_pri, privq_params["scorer.w_tile_prim"]).astype(jnp.float32) * pri_ok[
        :, None
    ].astype(jnp.float32)

    oh_ed0 = jax.nn.one_hot(rem_f_safe[:, 0], 34, dtype=jnp.bfloat16) * is_first[:, 0:1].astype(
        jnp.bfloat16
    )
    oh_ed1 = jax.nn.one_hot(rem_f_safe[:, 1], 34, dtype=jnp.bfloat16) * is_first[:, 1:2].astype(
        jnp.bfloat16
    )
    t_ed01 = jnp.einsum(
        "bkt,btw->bkw",
        jnp.stack([oh_ed0, oh_ed1], axis=1),
        tiles,
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    p_ed01 = _gemm_bf16(t_ed01, privq_params["scorer.w_tile_edit"]).astype(jnp.float32)
    p_ed = p_ed01[:, 0, :] * is_first[:, 0:1].astype(jnp.float32) + p_ed01[:, 1, :] * is_first[
        :, 1:2
    ].astype(jnp.float32)

    oh_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.bfloat16) * src_ok[:, None].astype(jnp.bfloat16)
    s_src = jnp.einsum("bs,bsw->bw", oh_src, seats, preferred_element_type=jnp.float32).astype(
        jnp.bfloat16
    )
    p_src = _gemm_bf16(s_src, privq_params["scorer.w_seat"]).astype(jnp.float32) * src_ok[
        :, None
    ].astype(jnp.float32)

    p_glob = _gemm_bf16(glob, privq_params["scorer.w_glob"]).astype(jnp.float32)
    p_shared = lax.dot_general(
        w_shared.astype(jnp.bfloat16),
        shared_tbl,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    a_c = p_glob + p_pri + p_ed + p_src + p_shared
    if "scorer.w_hero_seat" in privq_params:
        a_c = a_c + _gemm_bf16(enc_b39[:, 34, :], privq_params["scorer.w_hero_seat"]).astype(
            jnp.float32
        )
    if "scorer.chi_geom_emb" in privq_params:
        chi_oh = _decode_chi_geom_onehot(r)
        a_c = a_c + _apply_chi_geom_emb(chi_oh, privq_params["scorer.chi_geom_emb"])
    if chosen_cand_feat_bf16 is not None and ("scorer.w_cand_feat" in privq_params):
        ch_cf = (
            lax.bitcast_convert_type(chosen_cand_feat_bf16, jnp.bfloat16)
            if chosen_cand_feat_bf16.dtype == jnp.uint16
            else chosen_cand_feat_bf16.astype(jnp.bfloat16)
        )
        a_c = a_c + _gemm_bf16_to_f32(ch_cf, privq_params["scorer.w_cand_feat"])
    sc_hact = jax.nn.silu(a_c).astype(jnp.bfloat16)
    mid_mm = _gemm_bf16(sc_hact, privq_params["scorer.w_mid"])
    v_c = (
        mid_mm.astype(jnp.float32)
        + privq_params["scorer.b_mid"].astype(jnp.bfloat16).astype(jnp.float32)
        + sc_hact.astype(jnp.float32)
    )
    sc_mid_act = jax.nn.silu(v_c).astype(jnp.bfloat16)

    q_rk4_opp = (
        _gemm_bf16_to_f32(sc_mid_act, privq_params["scorer.w_q_rank4_opp"])
        + privq_params["scorer.b_q_rank4_opp"].astype(jnp.float32)[None, :]
    ).reshape(B, 3, 4)

    y_opp = opp_rank4_tgt.astype(jnp.float32)
    ysum = jnp.sum(y_opp, axis=-1, keepdims=True)
    opp_act = active_b[:, None] & (ysum[..., 0] > 0.5)
    y_norm = jnp.where(ysum > 0.5, y_opp / jnp.maximum(ysum, 1.0e-30), 0.0)
    log_p = jax.nn.log_softmax(q_rk4_opp, axis=-1)
    ce_per = jnp.where(opp_act, -jnp.sum(y_norm * log_p, axis=-1), 0.0)  # [B, 3]
    # Scale 3-opponent rank-4 CE by 1/3 so 3 opponent seats balance 1:1 with hero seat
    return (jnp.sum(ce_per) / n_act) * jnp.float32(1.0 / 3.0)
