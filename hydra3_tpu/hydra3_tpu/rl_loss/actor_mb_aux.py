"""Auxiliary heads and RLTT terms for ``actor_minibatch_loss``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ..config import SEQ_LEN
from ..model import (
    _f32,
    _fn_accepts_kwarg,
    _gemm_bf16_to_f32,
    b1_cd1_fused_kl_loss,
    backbone_forward,
    cand_target_head_forward,
    reading_target_heads_forward,
    reading_target_heads_forward_sb,
)
from .actor_mb_common import ActorMbState
from .kl_cov import _score_tapped_loop_logits
from .ppo_aux import (
    _bce_elem_with_logits,
    _huber_loss,
    reading_target_aux_loss,
)
from .rank4_distill_losses import (
    actor_qpub_rank4_distill_loss,
    bce_with_logits_mean,
    rank4_soft_blend_ce_loss,
    unpack_b2_bits,
)
from .segment_ops import (
    hlgauss_ce_loss,
    hlgauss_soft_blend_ce_loss,
    rank4_soft_ce_loss,
    segment_log_softmax,
)


def actor_mb_aux(state: ActorMbState) -> ActorMbState:
    B = state.B
    active_b = state.active_b
    actor_params = state.actor_params
    actor_qpub_active = state.actor_qpub_active
    b1_col = state.b1_col
    b1_row = state.b1_row
    b1_tgt = state.b1_tgt
    b2_danger_u64 = state.b2_danger_u64
    b2_wait_u64 = state.b2_wait_u64
    cand_feat_bf16 = state.cand_feat_bf16
    cand_game_id = state.cand_game_id
    cand_offsets = state.cand_offsets
    cfg = state.cfg
    ch_local = state.ch_local
    ch_mask = state.ch_mask
    chosen_flat = state.chosen_flat
    desc_bk = state.desc_bk
    desc_i8 = state.desc_i8
    event_lens = state.event_lens
    events_u32 = state.events_u32
    flat_src = state.flat_src
    g_rag = state.g_rag
    g_safe_rag = state.g_safe_rag
    hero_b = state.hero_b
    hero_f = state.hero_f
    hlgauss_mask = state.hlgauss_mask
    hlgauss_tgt = state.hlgauss_tgt
    kernel_ops = state.kernel_ops
    legal_counts = state.legal_counts
    logp_bk = state.logp_bk
    logp_rag = state.logp_rag
    n_act = state.n_act
    out = state.out
    p_old_bk = state.p_old_bk
    p_old_c_rag = state.p_old_c_rag
    pi_bk = state.pi_bk
    pi_rag = state.pi_rag
    priv_q_rank4_probs = state.priv_q_rank4_probs
    priv_v_hlg_probs = state.priv_v_hlg_probs
    priv_v_rank4_probs = state.priv_v_rank4_probs
    rank4_soft_tgt = state.rank4_soft_tgt
    reading_target_weight = state.reading_target_weight
    rl_cfg = state.rl_cfg
    skip_bh = state.skip_bh
    skip_vh = state.skip_vh
    tap_sink = state.tap_sink
    tap_stage_rltt = state.tap_stage_rltt
    tokens_bf16 = state.tokens_bf16
    tokens_ext_bf16 = state.tokens_ext_bf16
    tokens_packed = state.tokens_packed
    tokens_priv_extra_bf16 = state.tokens_priv_extra_bf16
    use_dense_bk = state.use_dense_bk
    use_rltt = state.use_rltt
    valid_bk = state.valid_bk
    valid_c = state.valid_c
    want_qpub = state.want_qpub
    qpub_gate = jnp.clip(
        jnp.asarray(actor_qpub_active, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0)
    )
    vh_blend_cfg = float(getattr(rl_cfg, "actor_vh_priv_blend", 0.0))
    vh_beta = jnp.clip(jnp.float32(vh_blend_cfg), jnp.float32(0.0), jnp.float32(1.0)) * qpub_gate
    if skip_vh:
        l_rk4 = jnp.float32(0.0)
        l_hlg = jnp.float32(0.0)
    else:
        assert out.rank4_logits is not None and out.hlgauss_logits is not None
        if vh_blend_cfg > 0.0 and (priv_v_rank4_probs is not None):
            l_rk4 = rank4_soft_blend_ce_loss(
                out.rank4_logits, rank4_soft_tgt, priv_v_rank4_probs, hero_b, vh_beta
            )
        else:
            rk4_hero_tgt = jnp.where(hero_b[:, None, None], rank4_soft_tgt.astype(jnp.float32), 0.0)
            l_rk4 = rank4_soft_ce_loss(out.rank4_logits, rk4_hero_tgt)
        if vh_blend_cfg > 0.0 and (priv_v_hlg_probs is not None):
            l_hlg = hlgauss_soft_blend_ce_loss(
                out.hlgauss_logits,
                hlgauss_tgt,
                priv_v_hlg_probs,
                hlgauss_mask.astype(jnp.float32) * hero_f,
                vh_beta,
            )
        else:
            l_hlg = hlgauss_ce_loss(
                out.hlgauss_logits, hlgauss_tgt, hlgauss_mask.astype(jnp.float32) * hero_f
            )

    qpub_logits = getattr(out, "actor_q_pub_rank4_logits", None)
    use_qpub = bool(want_qpub and (qpub_logits is not None))
    l_qpub = jnp.float32(0.0)
    if use_qpub:
        assert priv_q_rank4_probs is not None and qpub_logits is not None
        qpub_mode = str(getattr(rl_cfg, "actor_qpub_mode", "beh_p0"))
        qpub_p0 = float(getattr(rl_cfg, "actor_qpub_p0", 0.05))
        if use_dense_bk:
            assert p_old_bk is not None and valid_bk is not None and ch_mask is not None
            pq_tgt = priv_q_rank4_probs
            if pq_tgt.ndim == 2 and int(pq_tgt.shape[0]) != B and flat_src is not None:
                pq_tgt = pq_tgt[flat_src]
            l_qpub = actor_qpub_rank4_distill_loss(
                qpub_logits,
                pq_tgt,
                p_old_bk,
                valid_bk,
                active_b,
                mode=qpub_mode,
                p0=qpub_p0,
                ch_mask=ch_mask,
                qpub_active=qpub_gate,
            )
        else:
            assert (
                p_old_c_rag is not None
                and valid_c is not None
                and g_rag is not None
                and g_safe_rag is not None
                and chosen_flat is not None
            )
            ch_mask_c = valid_c & (
                jnp.arange(qpub_logits.shape[0], dtype=jnp.int32) == chosen_flat[g_safe_rag]
            )
            l_qpub = actor_qpub_rank4_distill_loss(
                qpub_logits,
                priv_q_rank4_probs,
                p_old_c_rag,
                valid_c,
                active_b,
                mode=qpub_mode,
                p0=qpub_p0,
                ch_mask=ch_mask_c,
                cand_game_id=g_rag,
                batch_size=B,
                qpub_active=qpub_gate,
            )
    if skip_bh:
        l_b1 = jnp.float32(0.0)
        l_b2a = jnp.float32(0.0)
        l_b2b = jnp.float32(0.0)
    else:
        assert (
            out.b1_logits is not None
            and out.b2_wait_logits is not None
            and out.b2_danger_logits is not None
            and b1_tgt is not None
            and b1_row is not None
            and b1_col is not None
        )
        b2_pw = float(getattr(rl_cfg, "b2_pos_weight", 1.0))
        l_b1 = b1_cd1_fused_kl_loss(out.b1_logits, b1_tgt, b1_row, b1_col)
        l_b2a = bce_with_logits_mean(
            out.b2_wait_logits, unpack_b2_bits(b2_wait_u64), mask=hero_f, pos_weight=b2_pw
        )
        l_b2b = bce_with_logits_mean(
            out.b2_danger_logits, unpack_b2_bits(b2_danger_u64), mask=hero_f, pos_weight=b2_pw
        )
    reading_w_cfg = float(getattr(rl_cfg, "reading_target_weight", 0.0))
    reading_end_cfg = float(getattr(rl_cfg, "reading_target_end", -1.0))
    if reading_target_weight is None:
        reading_w: jax.Array | float = reading_w_cfg
        has_reading_w = (reading_w_cfg > 0.0) or (reading_end_cfg > 0.0)
    elif isinstance(reading_target_weight, (int, float)):
        reading_w = float(reading_target_weight)
        has_reading_w = reading_w > 0.0
    else:
        reading_w = reading_target_weight.astype(jnp.float32)
        has_reading_w = True
    use_reading = bool(
        has_reading_w
        and (tokens_priv_extra_bf16 is not None)
        and ("reading.w_opp_seat" in actor_params)
    )
    reading_aux_extra: dict[str, jax.Array] = {}
    l_reading = jnp.float32(0.0)
    if use_reading:
        assert tokens_priv_extra_bf16 is not None
        if out.encoded.shape[1] != SEQ_LEN:
            opp_seat_out, tile_dpts_out = reading_target_heads_forward_sb(
                actor_params, out.encoded, B
            )
        else:
            opp_seat_out, tile_dpts_out = reading_target_heads_forward(actor_params, out.encoded)
        l_reading, reading_aux_extra = reading_target_aux_loss(
            opp_seat_out, tile_dpts_out, tokens_priv_extra_bf16, hero_f
        )

    cand_tgt_w = float(getattr(rl_cfg, "cand_target_weight", 0.0))
    use_cand_tgt = bool((cand_tgt_w > 0.0) and ("cand_target.w" in actor_params))
    l_cand_tgt = jnp.float32(0.0)
    if use_cand_tgt:
        chosen_mid_act = getattr(out, "chosen_mid_act", None)
        if chosen_mid_act is not None:
            ch_mid = (
                lax.stop_gradient(chosen_mid_act)
                if bool(getattr(rl_cfg, "cand_target_stop_grad", False))
                else chosen_mid_act
            )
            ct_logits = _gemm_bf16_to_f32(ch_mid, actor_params["cand_target.w"]) + _f32(
                actor_params["cand_target.b"]
            )
        else:
            b_ar_ct = jnp.arange(B, dtype=jnp.int32)
            if use_dense_bk:
                assert ch_local is not None
                if desc_bk is not None:
                    chosen_desc_b = desc_bk[b_ar_ct, ch_local]
                else:
                    assert desc_i8 is not None and cand_offsets is not None
                    ch_f_idx = (
                        chosen_flat.astype(jnp.int32)
                        if chosen_flat is not None
                        else jnp.minimum(
                            cand_offsets.astype(jnp.int32) + ch_local, desc_i8.shape[0] - 1
                        )
                    )
                    chosen_desc_b = desc_i8[ch_f_idx]
                if cand_feat_bf16 is None:
                    chosen_cf_b: jax.Array | None = None
                elif cand_feat_bf16.ndim == 3:
                    chosen_cf_b = cand_feat_bf16[b_ar_ct, ch_local]
                else:
                    assert chosen_flat is not None or cand_offsets is not None
                    ch_cf_idx = (
                        chosen_flat.astype(jnp.int32)
                        if chosen_flat is not None
                        else jnp.minimum(
                            cand_offsets.astype(jnp.int32) + ch_local,
                            cand_feat_bf16.shape[0] - 1,
                        )
                    )
                    chosen_cf_b = cand_feat_bf16[ch_cf_idx]
            else:
                assert desc_i8 is not None and chosen_flat is not None
                ch_f_idx = chosen_flat.astype(jnp.int32)
                chosen_desc_b = desc_i8[ch_f_idx]
                chosen_cf_b = cand_feat_bf16[ch_f_idx] if cand_feat_bf16 is not None else None

            if out.encoded.shape[1] != SEQ_LEN:
                from ..kernels.attn_s39_packed import unpack_games_3_3d

                enc_b39w = unpack_games_3_3d(out.encoded, out.encoded.shape[0], B)
            else:
                enc_b39w = out.encoded

            ct_logits = cand_target_head_forward(
                actor_params,
                cfg,
                enc_b39w,
                chosen_desc_b,
                chosen_cand_feat_bf16=chosen_cf_b,
                stop_grad_scorer=bool(getattr(rl_cfg, "cand_target_stop_grad", False)),
            )
        hlg_f = lax.stop_gradient(hlgauss_tgt.astype(jnp.float32))
        w_ct = jnp.maximum(hlgauss_mask.astype(jnp.float32), 0.0) * hero_f
        t_gain = (hlg_f >= 1000.0).astype(jnp.float32)
        t_bigwin = (hlg_f >= 3900.0).astype(jnp.float32)
        t_loss = (hlg_f <= -2000.0).astype(jnp.float32)
        t_dpts = jnp.clip(hlg_f / jnp.float32(8000.0), jnp.float32(-3.0), jnp.float32(3.0))
        bce0 = _bce_elem_with_logits(ct_logits[:, 0], t_gain)
        bce1 = _bce_elem_with_logits(ct_logits[:, 1], t_bigwin)
        bce2 = _bce_elem_with_logits(ct_logits[:, 2], t_loss)
        huber3 = _huber_loss(ct_logits[:, 3] - t_dpts, 1.0)
        per_row_ct = jnp.float32(0.25) * (bce0 + bce1 + bce2 + huber3)
        w_ct_sum = jnp.sum(w_ct)
        l_cand_tgt = jnp.where(
            w_ct_sum > 0.0,
            jnp.sum(jnp.where(w_ct > 0.0, w_ct * per_row_ct, jnp.float32(0.0)))
            / jnp.maximum(w_ct_sum, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )

    l_rltt = jnp.float32(0.0)
    rltt_kl_k1_k2 = jnp.float32(0.0)
    rltt_early_exit_1e3 = jnp.float32(0.0)
    if use_rltt:
        assert tap_stage_rltt is not None
        tap_raw: jax.Array | None = getattr(out, "loop_tap", None)
        if tap_raw is None:
            tap_raw = getattr(out, "tap_encoded", None)
        if tap_raw is None and tap_sink:
            tap_raw = tap_sink[0]
        if tap_raw is None and _fn_accepts_kwarg(backbone_forward, "tap_stage"):
            bb_tap_out = backbone_forward(
                actor_params,
                cfg,
                tokens_bf16,
                tokens_packed=tokens_packed,
                events_u32=events_u32,
                event_lens=event_lens,
                tokens_ext_bf16=tokens_ext_bf16,
                kernel_ops=kernel_ops,
                tap_stage=tap_stage_rltt,
            )
            if isinstance(bb_tap_out, tuple) and len(bb_tap_out) == 2:
                tap_raw = bb_tap_out[1]
        if tap_raw is not None:
            logits_k1 = _score_tapped_loop_logits(
                actor_params,
                cfg,
                tap_raw,
                B,
                desc_i8=desc_i8,
                cand_game_id=cand_game_id,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat_bf16,
                cand_offsets=cand_offsets,
                legal_counts=legal_counts,
                use_dense_bk=use_dense_bk,
                kernel_ops=kernel_ops,
            )
            if use_dense_bk:
                assert valid_bk is not None and logp_bk is not None and pi_bk is not None
                masked_k1 = jnp.where(valid_bk, logits_k1.astype(jnp.float32), -1.0e30)
                logp_k1_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked_k1, axis=-1), -1.0e30)
                pi_k_sg = lax.stop_gradient(pi_bk)
                logp_k_sg = lax.stop_gradient(logp_bk)
                kl_k1_k2_b = jnp.maximum(
                    jnp.sum(
                        jnp.where(valid_bk, pi_k_sg * (logp_k_sg - logp_k1_bk), 0.0),
                        axis=-1,
                    ),
                    jnp.float32(0.0),
                )
            else:
                assert (
                    valid_c is not None
                    and g_rag is not None
                    and logp_rag is not None
                    and pi_rag is not None
                )
                logp_k1_c, _ = segment_log_softmax(logits_k1.astype(jnp.float32), g_rag, B)
                pi_k_sg_c = lax.stop_gradient(pi_rag)
                logp_k_sg_c = lax.stop_gradient(logp_rag)
                kl_k1_k2_b = jnp.maximum(
                    jax.ops.segment_sum(
                        jnp.where(valid_c, pi_k_sg_c * (logp_k_sg_c - logp_k1_c), 0.0),
                        g_rag,
                        num_segments=B + 1,
                    )[:B],
                    jnp.float32(0.0),
                )
            rltt_kl_k1_k2 = jnp.sum(jnp.where(active_b, kl_k1_k2_b, 0.0)) / n_act
            rltt_early_exit_1e3 = (
                jnp.sum(
                    jnp.where(
                        active_b,
                        (kl_k1_k2_b < jnp.float32(1.0e-3)).astype(jnp.float32),
                        0.0,
                    )
                )
                / n_act
            )
            l_rltt = rltt_kl_k1_k2

    state.l_rk4 = l_rk4
    state.l_hlg = l_hlg
    state.use_qpub = use_qpub
    state.l_qpub = l_qpub
    state.l_b1 = l_b1
    state.l_b2a = l_b2a
    state.l_b2b = l_b2b
    state.reading_w = reading_w
    state.use_reading = use_reading
    state.l_reading = l_reading
    state.reading_aux_extra = reading_aux_extra
    state.cand_tgt_w = cand_tgt_w
    state.use_cand_tgt = use_cand_tgt
    state.l_cand_tgt = l_cand_tgt
    state.l_rltt = l_rltt
    state.rltt_kl_k1_k2 = rltt_kl_k1_k2
    state.rltt_early_exit_1e3 = rltt_early_exit_1e3
    return state
