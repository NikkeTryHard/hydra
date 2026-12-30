from __future__ import annotations

from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
from jax import lax

from ..config import SEQ_LEN, V72ModelConfig
from .belief_cd1 import belief_heads_forward_sb
from .edit_scorer import (
    _apply_chi_geom_emb,
    _decode_chi_geom_onehot,
    _decode_edit_desc,
    _edit_scorer_mlp_tail,
    _pack_shared_scorer_table,
)
from .scorer_post import _cand_direct_delta, _center_valid_logits_tc_fp32
from .stem import (
    ModelOutputs,
    ParamsDict,
    _bf16,
    _f32,
    _gemm_bf16,
    _gemm_bf16_to_f32,
)
from .value_critic import (
    _has_qboost_4seat_head,
    reprice_q_rank4_st,
    value_head_forward_sb,
)


@overload
def edit_scorer_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    legal_mask: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[False] = False,
    skip_q_pub_head: bool = False,
    skip_score_center: bool = False,
    custom_gather_fn: Any = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def edit_scorer_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    legal_mask: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[True],
    skip_q_pub_head: bool = False,
    skip_score_center: bool = False,
    custom_gather_fn: Any = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]: ...


def edit_scorer_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,  # [B, 32, 16] or [TC, 16] bf16/u16 (v7.3)
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    legal_mask: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: bool = False,
    skip_q_pub_head: bool = False,
    skip_score_center: bool = False,
    custom_gather_fn: Any = None,
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Exact Hydra3 v7.2/v7.3 EditScorer (desc_i8/desc_bk decode + pre-act residual inside SiLU).

    When `desc_bk` (or `cand_offsets` and `legal_counts`) are provided, executes the zero-scatter
    dense MXU [B, 32] path (guaranteed >= 30 mathematical max legal actions in Riichi
    Mahjong), eliminating 163k-row VPU scatter-add bottlenecks in backward (~10x faster
    on TPU v6e while remaining 100% bit-faithful to CUDA).

    When `return_q_opp_rank4=True`, returns a 4-tuple appending `q_opp_rank4_logits`
    (`[B, 32, 3, 4]` dense or `[TC, 3, 4]` compact f32, masked to `0.0` on illegal slots) when
    `cfg.enable_qboost_4seat` is enabled and `scorer.w_q_rank4_opp` is present, else `None`.
    """
    B = encoded.shape[0]
    W_dim = encoded.shape[-1]
    tiles = encoded[:, 0:34, :]  # [B, 34, W]
    seats = encoded[:, 34:38, :]  # [B, 4, W]
    glob = encoded[:, 38, :]  # [B, W]
    if cand_feat_bf16 is not None and cand_feat_bf16.dtype == jnp.uint16:
        cand_feat_bf16 = lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)

    # Fuse w_tile_prim + w_tile_edit into ONE [2W, W] GEMM on tiles [B, 34, W]
    w_tile_pe = jnp.concatenate(
        [params["scorer.w_tile_prim"], params["scorer.w_tile_edit"]], axis=0
    )
    tile_pe = _gemm_bf16(tiles, w_tile_pe)  # [B, 34, 2W] bf16
    tile_prim = tile_pe[:, :, :W_dim]  # [B, 34, W] bf16
    tile_edit = tile_pe[:, :, W_dim:]  # [B, 34, W] bf16
    seat_proj = _gemm_bf16(seats, params["scorer.w_seat"])  # [B, 4, W] bf16
    glob_proj = _gemm_bf16(glob, params["scorer.w_glob"])  # [B, W] bf16
    hero_proj = (
        _gemm_bf16(encoded[:, 34, :], params["scorer.w_hero_seat"])
        if "scorer.w_hero_seat" in params
        else None
    )

    if custom_gather_fn is None and (
        desc_bk is not None or (cand_offsets is not None and legal_counts is not None)
    ):
        # Dense MXU [B, 32] path: hard max legal actions in 4p Riichi Mahjong is 30 <= 32.
        K_MAX = int(desc_bk.shape[1]) if desc_bk is not None else 32
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]  # [1, K_MAX]
        if legal_mask is not None:
            valid_bk = legal_mask.astype(jnp.bool_)
        elif legal_counts is not None:
            lc_i32 = legal_counts.astype(jnp.int32)[:, None]  # [B, 1]
            valid_bk = slot_k < lc_i32  # [B, K_MAX]
        else:
            valid_bk = jnp.ones((B, K_MAX), dtype=jnp.bool_)

        if desc_bk is not None:
            r_bk = desc_bk.astype(jnp.int32)  # [B, 32, 16]
        else:
            assert desc_i8 is not None and cand_offsets is not None
            TC = desc_i8.shape[0]
            offs_i32 = cand_offsets.astype(jnp.int32)[:, None]  # [B, 1]
            flat_src = jnp.where(valid_bk, jnp.minimum(offs_i32 + slot_k, TC - 1), 0)  # [B, 32]
            # Gather ONLY 16-byte integer descriptors (no backward scatter!)
            r_bk = desc_i8[flat_src].astype(jnp.int32)  # [B, 32, 16]
        w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(
            r_bk
        )
        shared_tbl = _pack_shared_scorer_table(params)

        vf_bf = valid_bk[..., None].astype(jnp.bfloat16)
        vf_f32 = valid_bk.astype(jnp.float32)
        m_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.bfloat16) * (valid_bk & pri_ok)[
            ..., None
        ].astype(jnp.bfloat16)
        # At most 2 distinct removed tile faces in Riichi Mahjong (Chi=2; Pon/Kan/Disc<=1);
        # _decode_edit_desc still evaluates all 4 slots so cnt_idx & red_sum remain bit-exact!
        m_ed = jnp.sum(
            jax.nn.one_hot(rem_f_safe[:, :, :2], 34, dtype=jnp.bfloat16)
            * (valid_bk[:, :, None] & is_first[:, :, :2])[..., None].astype(jnp.bfloat16),
            axis=2,
        )  # [B, 32, 34] bf16
        m_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.bfloat16) * (valid_bk & src_ok)[
            ..., None
        ].astype(jnp.bfloat16)

        # Single batched MXU contraction for tile_prim + tile_edit + seat_proj + glob_proj!
        state_73 = jnp.concatenate(
            [tile_prim, tile_edit, seat_proj, glob_proj[:, None, :]], axis=1
        )  # [B, 73, W] bf16
        M_all = jnp.concatenate([m_pri, m_ed, m_src, vf_bf], axis=-1)  # [B, 32, 73] bf16
        s_state = lax.dot_general(
            M_all, state_73, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
        )
        s_shared = lax.dot_general(
            _bf16(w_shared) * vf_bf,
            shared_tbl,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        a_bk = s_state + s_shared
        if hero_proj is not None:
            a_bk = a_bk + _f32(hero_proj)[:, None, :] * vf_f32[..., None]
        if "scorer.chi_geom_emb" in params:
            chi_oh_bk = _decode_chi_geom_onehot(r_bk) * vf_f32[..., None]
            a_bk = a_bk + _apply_chi_geom_emb(chi_oh_bk, params["scorer.chi_geom_emb"])
        cf_bk: jax.Array | None = None
        if cand_feat_bf16 is not None:
            if cand_feat_bf16.ndim == 3:
                cf_bk = cand_feat_bf16
            else:
                assert cand_offsets is not None
                cf_bk = cand_feat_bf16[
                    jnp.where(
                        valid_bk,
                        jnp.minimum(
                            cand_offsets.astype(jnp.int32)[:, None] + slot_k,
                            cand_feat_bf16.shape[0] - 1,
                        ),
                        0,
                    )
                ]
        if cf_bk is not None and ("scorer.w_cand_feat" in params):
            a_bk = a_bk + _gemm_bf16_to_f32(_bf16(cf_bk) * vf_bf, params["scorer.w_cand_feat"])
        direct_delta_bk = (
            _cand_direct_delta(params, r_bk[..., 1], cf_bk, valid_bk)
            if (
                (not cfg.is_priv_qcritic)
                and ("scorer.w_cand_direct" in params)
                and (cf_bk is not None)
            )
            else None
        )

        q_opp_rk4_bk: jax.Array | None = None
        if return_q_opp_rank4:
            logits_bk, q_rk4_bk, regret_bk, q_opp_rk4_bk = _edit_scorer_mlp_tail(
                params,
                cfg,
                a_bk,
                u4=u4,
                emit_regret_head=emit_regret_head,
                fix_qmse_jacobian=fix_qmse_jacobian,
                return_q_opp_rank4=True,
                direct_delta=direct_delta_bk,
                skip_q_pub_head=skip_q_pub_head,
                valid_mask=valid_bk,
                skip_score_center=skip_score_center,
            )
        else:
            logits_bk, q_rk4_bk, regret_bk = _edit_scorer_mlp_tail(
                params,
                cfg,
                a_bk,
                u4=u4,
                emit_regret_head=emit_regret_head,
                fix_qmse_jacobian=fix_qmse_jacobian,
                direct_delta=direct_delta_bk,
                skip_q_pub_head=skip_q_pub_head,
                valid_mask=valid_bk,
                skip_score_center=skip_score_center,
            )
        if return_dense_bk or desc_i8 is None or cand_offsets is None:
            out_logits = logits_bk * vf_f32
            out_q4 = (q_rk4_bk * vf_f32[..., None]) if q_rk4_bk is not None else None
            out_reg = (regret_bk * vf_f32) if regret_bk is not None else None
            if return_q_opp_rank4:
                out_q_opp = (
                    (q_opp_rk4_bk * vf_f32[..., None, None]) if q_opp_rk4_bk is not None else None
                )
                return out_logits, out_q4, out_reg, out_q_opp
            return out_logits, out_q4, out_reg
        TC = desc_i8.shape[0]
        offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
        flat_dst = jnp.where(valid_bk, offs_i32 + slot_k, TC)  # [B, 32] -> dummy TC slot
        # Injective scalar scatter [B, 32] -> [TC] (256 KB; VJP is pure gather!)
        action_logits = (
            jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(logits_bk * vf_f32)[:TC]
        )
        q_rk4 = None
        if q_rk4_bk is not None:
            q_rk4 = (
                jnp.zeros((TC + 1, 4), dtype=jnp.float32)
                .at[flat_dst]
                .add(q_rk4_bk * vf_f32[..., None])[:TC]
            )
        regret_logits = None
        if regret_bk is not None:
            regret_logits = (
                jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(regret_bk * vf_f32)[:TC]
            )
        if return_q_opp_rank4:
            q_opp_rk4: jax.Array | None = None
            if q_opp_rk4_bk is not None:
                q_opp_rk4 = (
                    jnp.zeros((TC + 1, 3, 4), dtype=jnp.float32)
                    .at[flat_dst]
                    .add(q_opp_rk4_bk * vf_f32[..., None, None])[:TC]
                )
            return action_logits, q_rk4, regret_logits, q_opp_rk4
        return action_logits, q_rk4, regret_logits

    assert desc_i8 is not None and cand_game_id is not None
    TC = desc_i8.shape[0]
    valid_g = cand_game_id.astype(jnp.int32) < B

    if custom_gather_fn is not None:
        if cfg.enable_scorer_pre_rmsnorm:
            raise ValueError(
                "enable_scorer_pre_rmsnorm=True is not supported with legacy custom_gather_fn"
            )
        sc_hact = custom_gather_fn(
            tile_prim, tile_edit, seat_proj, glob_proj, params, desc_i8, cand_game_id
        )
        use_fp32_head = bool(cfg.scorer_fp32_head and (not cfg.is_priv_qcritic))
        mid_mm = _gemm_bf16(sc_hact, params["scorer.w_mid"])
        b_mid_f = (
            _f32(params["scorer.b_mid"]) if use_fp32_head else _f32(_bf16(params["scorer.b_mid"]))
        )
        v_c = _f32(mid_mm) + b_mid_f[None, :] + _f32(sc_hact)
        sc_mid_act = jax.nn.silu(v_c) if use_fp32_head else _bf16(jax.nn.silu(v_c))
        if cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params):
            q_rk4 = (
                _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_rank4"])
                + _f32(params["scorer.b_q_rank4"])[None, :]
            )
            u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
            if u4_vec.ndim == 2 and u4_vec.shape[0] != TC:
                u4_vec = u4_vec[jnp.clip(cand_game_id.astype(jnp.int32), 0, max(B - 1, 0))]
            if fix_qmse_jacobian:
                action_logits = reprice_q_rank4_st(q_rk4, u4_vec, eta=0.25)
            else:
                q_probs = jax.nn.softmax(q_rk4, axis=-1)
                action_logits = jnp.sum(
                    q_probs * (u4_vec[None, :] if u4_vec.ndim == 1 else u4_vec), axis=-1
                )
            regret_logits = None
            if emit_regret_head:
                w_out = _bf16(params["scorer.w_out"])[None, :]
                regret_logits = (
                    _gemm_bf16_to_f32(sc_mid_act, w_out)[:, 0] + _f32(params["scorer.b_out"])[0]
                )
            if not return_q_opp_rank4:
                return action_logits, q_rk4, regret_logits
            q_opp_cg: jax.Array | None = None
            if _has_qboost_4seat_head(params, cfg):
                q_opp_cg = (
                    _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_rank4_opp"])
                    + _f32(params["scorer.b_q_rank4_opp"])[None, :]
                ).reshape(TC, 3, 4) * valid_g[:, None, None].astype(jnp.float32)
            return action_logits, q_rk4, regret_logits, q_opp_cg
        if use_fp32_head:
            logits_raw = (
                jnp.sum(_f32(sc_mid_act) * _f32(params["scorer.w_out"]), axis=-1)
                + _f32(params["scorer.b_out"])[0]
            )
        else:
            w_out = _bf16(params["scorer.w_out"])[None, :]
            logits_raw = (
                _gemm_bf16_to_f32(sc_mid_act, w_out)[:, 0] + _f32(params["scorer.b_out"])[0]
            )
        if (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_cand_direct" in params)
            and (cand_feat_bf16 is not None)
        ):
            logits_raw = logits_raw + _cand_direct_delta(
                params, desc_i8[:, 1].astype(jnp.int32), cand_feat_bf16, valid_g
            )
        if use_fp32_head and (not skip_score_center):
            logits_raw = _center_valid_logits_tc_fp32(logits_raw, cand_game_id, B)
        cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
        out_l = cap * jnp.tanh(logits_raw / cap) if cap > 0.0 else logits_raw
        q_pub_cg: jax.Array | None = None
        if (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_q_pub_rank4" in params)
            and (not skip_q_pub_head)
        ):
            b_q_pub = (
                _f32(params["scorer.b_q_pub_rank4"])[None, :]
                if "scorer.b_q_pub_rank4" in params
                else jnp.zeros((1, 4), dtype=jnp.float32)
            )
            q_pub_cg = (
                _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_pub_rank4"]) + b_q_pub
            ) * valid_g[:, None].astype(jnp.float32)
        if return_q_opp_rank4:
            return out_l, q_pub_cg, None, None
        return out_l, q_pub_cg, None

    # Fallback ragged gather path (when cand_offsets/legal_counts are omitted)
    r = desc_i8.astype(jnp.int32)  # [TC, 16]
    g = jnp.clip(cand_game_id.astype(jnp.int32), 0, B - 1)
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(r)
    shared_tbl = _pack_shared_scorer_table(params)

    W_dim = tile_prim.shape[-1]
    state_74 = jnp.concatenate(
        [
            _f32(tile_prim),
            _f32(tile_edit),
            _f32(seat_proj),
            _f32(glob_proj)[:, None, :],
            jnp.zeros((B, 1, W_dim), dtype=jnp.float32),
        ],
        axis=1,
    )
    state_flat = state_74.reshape(B * 74, W_dim)

    tc_idx = jnp.arange(TC, dtype=jnp.int32)
    sent_g = jnp.where(valid_g, g, tc_idx % jnp.int32(B))
    sentinel = sent_g * jnp.int32(74) + jnp.int32(73)
    base = g * jnp.int32(74)

    idx_glob = jnp.where(valid_g, base + jnp.int32(72), sentinel)
    idx_pri = jnp.where(valid_g & pri_ok, base + pri_safe, sentinel)
    idx_src = jnp.where(valid_g & src_ok, base + jnp.int32(68) + src_safe, sentinel)
    idx_ed0 = jnp.where(valid_g & is_first[:, 0], base + jnp.int32(34) + rem_f_safe[:, 0], sentinel)
    idx_ed1 = jnp.where(valid_g & is_first[:, 1], base + jnp.int32(34) + rem_f_safe[:, 1], sentinel)

    idx5 = jnp.stack([idx_glob, idx_pri, idx_src, idx_ed0, idx_ed1], axis=-1)
    gathered_5 = state_flat[idx5.reshape(-1)].reshape(TC, 5, W_dim)
    state_sum = jnp.sum(_f32(gathered_5), axis=1)

    a_c = state_sum + lax.dot_general(
        _bf16(w_shared), shared_tbl, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    if hero_proj is not None:
        a_c = a_c + _f32(hero_proj)[g] * valid_g[:, None].astype(jnp.float32)
    if "scorer.chi_geom_emb" in params:
        chi_oh_c = _decode_chi_geom_onehot(r) * valid_g[:, None].astype(jnp.float32)
        a_c = a_c + _apply_chi_geom_emb(chi_oh_c, params["scorer.chi_geom_emb"])
    if cand_feat_bf16 is not None and ("scorer.w_cand_feat" in params):
        cf_c = _bf16(cand_feat_bf16) * valid_g[:, None].astype(jnp.bfloat16)
        a_c = a_c + _gemm_bf16_to_f32(cf_c, params["scorer.w_cand_feat"])
    direct_delta_c = (
        _cand_direct_delta(params, r[:, 1], cand_feat_bf16, valid_g)
        if (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_cand_direct" in params)
            and (cand_feat_bf16 is not None)
        )
        else None
    )
    if return_q_opp_rank4:
        out_l, out_q4, out_reg, out_q_opp = _edit_scorer_mlp_tail(
            params,
            cfg,
            a_c,
            u4=u4,
            emit_regret_head=emit_regret_head,
            fix_qmse_jacobian=fix_qmse_jacobian,
            return_q_opp_rank4=True,
            direct_delta=direct_delta_c,
            skip_q_pub_head=skip_q_pub_head,
            cand_game_id=cand_game_id,
            batch_size=B,
            skip_score_center=skip_score_center,
        )
        if out_q4 is not None and (not cfg.is_priv_qcritic):
            out_q4 = out_q4 * valid_g[:, None].astype(jnp.float32)
        if out_q_opp is not None:
            out_q_opp = out_q_opp * valid_g[:, None, None].astype(jnp.float32)
        return out_l, out_q4, out_reg, out_q_opp
    out_l, out_q4, out_reg = _edit_scorer_mlp_tail(
        params,
        cfg,
        a_c,
        u4=u4,
        emit_regret_head=emit_regret_head,
        fix_qmse_jacobian=fix_qmse_jacobian,
        direct_delta=direct_delta_c,
        skip_q_pub_head=skip_q_pub_head,
        cand_game_id=cand_game_id,
        batch_size=B,
        skip_score_center=skip_score_center,
    )
    if out_q4 is not None and (not cfg.is_priv_qcritic):
        out_q4 = out_q4 * valid_g[:, None].astype(jnp.float32)
    return out_l, out_q4, out_reg


def _tiled_outputs(
    params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    enc_sb: jax.Array,
    orig_B: int,
    ops: dict[str, Any],
    use_interpret: bool,
    skip_value_head: bool,
    skip_belief_heads: bool,
    cd1_row_sums: jax.Array | None,
    cd1_col_sums: jax.Array | None,
    action_logits: jax.Array | None,
    q_rank4_logits: jax.Array | None,
    actor_q_pub_rank4_logits: jax.Array | None,
    regret_logits: jax.Array | None,
    q_opp_rank4_logits: jax.Array | None,
    tap_sb: jax.Array | None,
    n_sb: int,
    enc_b39_cache: jax.Array | None,
    chosen_mid_act: jax.Array | None = None,
) -> ModelOutputs:
    # 5. Zero-copy enc_sb ValueHead (XLA batched PMA-4 + single-dot K=16 VJP; beats Pallas on v6e!)
    rank4_logits = None
    hlgauss_logits = None
    perm24_logits = None
    assign4x4_logits = None
    if not skip_value_head:
        rank4_logits, hlgauss_logits, perm24_logits, assign4x4_logits = value_head_forward_sb(
            params,
            cfg,
            enc_sb,
            orig_B,
            use_pallas=False,
            return_perm24=True,
            return_assign4x4=True,
        )

    # 6. Zero-copy enc_sb BeliefHeads (single-HBM-read Pallas VMEM kernel; avoids +25.8 ms/gen XLA layout thrash!)
    b1_logits = None
    b1_probs = None
    b2_wait_logits = None
    b2_danger_logits = None
    run_belief_heads = (not cfg.is_priv_qcritic) and (not skip_belief_heads)
    if run_belief_heads:
        b1_logits, b1_probs, b2_wait_logits, b2_danger_logits = belief_heads_forward_sb(
            params,
            enc_sb,
            orig_B,
            cfg,
            cd1_row_sums=cd1_row_sums,
            cd1_col_sums=cd1_col_sums,
            use_pallas=True,
            interpret=use_interpret,
        )

    loop_tap_out: jax.Array | None = tap_sb
    if tap_sb is not None and enc_b39_cache is not None:
        unpack_fn = ops.get("unpack_games_3")
        if unpack_fn is not None:
            loop_tap_out = unpack_fn(tap_sb, n_sb, orig_B)
        else:
            loop_tap_out = tap_sb[:, : 3 * SEQ_LEN, :].reshape(n_sb * 3, SEQ_LEN, tap_sb.shape[-1])[
                :orig_B
            ]

    return ModelOutputs(
        encoded=enc_b39_cache if enc_b39_cache is not None else enc_sb,
        action_logits=action_logits,
        q_rank4_logits=q_rank4_logits,
        regret_logits=regret_logits,
        rank4_logits=rank4_logits,
        hlgauss_logits=hlgauss_logits,
        b1_logits=b1_logits,
        b1_probs=b1_probs,
        b2_wait_logits=b2_wait_logits,
        b2_danger_logits=b2_danger_logits,
        q_opp_rank4_logits=q_opp_rank4_logits,
        actor_q_pub_rank4_logits=actor_q_pub_rank4_logits,
        loop_tap=loop_tap_out,
        perm24_logits=perm24_logits,
        assign4x4_logits=assign4x4_logits,
        chosen_mid_act=chosen_mid_act,
    )
