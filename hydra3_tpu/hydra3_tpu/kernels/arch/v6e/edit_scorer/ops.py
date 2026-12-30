from __future__ import annotations

import os
from typing import Literal, overload

import jax
import jax.numpy as jnp

from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels.arch.v6e.edit_scorer import core_all_k as _core_all_k
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _K_MAX,
    _SB_PER_TILE_K,
    _SB_PER_TILE_K_LARGE,
    _choose_n_sub_6g_all_k,
    _choose_sb_per_tile_all_k,
    _pack_shared_table_40,
    _pack_w_head_8,
    _pack_w_head_24,
    gather_desc_bk,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.core_all_k_sb import _get_all_k_sb_core_op
from hydra3_tpu.kernels.arch.v6e.edit_scorer.v73_ext import (
    _call_edit_scorer_forward_fallback,
    _run_all_k_qb4_fwd,
    _run_all_k_sb_qb4_fwd,
)
from hydra3_tpu.model import (
    ParamsDict,
    _f32,
    _unpack_desc_u32_to_bk,
    reprice_q_rank4_st,
)


def _scorer_weight_args(
    params: ParamsDict,
    shared_40: jax.Array,
    w_tail: jax.Array,
    *,
    has_v73: bool,
) -> tuple[jax.Array, ...]:
    """Assemble common EditScorer kernel weight tuple (v7.2 or v7.3)."""
    if has_v73:
        return (
            params["scorer.w_tile_prim"],
            params["scorer.w_tile_edit"],
            params["scorer.w_seat"],
            params["scorer.w_glob"],
            params["scorer.w_hero_seat"],
            params["scorer.w_cand_feat"],
            params["scorer.w_mid"],
            params["scorer.b_mid"],
            shared_40,
            w_tail,
        )
    return (
        params["scorer.w_tile_prim"],
        params["scorer.w_tile_edit"],
        params["scorer.w_seat"],
        params["scorer.w_glob"],
        params["scorer.w_mid"],
        params["scorer.b_mid"],
        shared_40,
        w_tail,
    )


@overload
def edit_scorer_all_k_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array | None = None,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    legal_mask: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_rank4: bool | None = None,
    return_q_opp_rank4: Literal[False] = False,
    w_q_rank4_opp: jax.Array | None = None,
    b_q_rank4_opp: jax.Array | None = None,
    skip_q_pub_head: bool = False,
    skip_score_center: bool = False,
    fp32_matmul: bool = False,
    interpret: bool = False,
    sb_per_tile: int | None = None,
    enc_sb: jax.Array | None = None,
    orig_B: int | None = None,
    emit_chosen_idx: jax.Array | None = None,
    chosen_mid_out: list[jax.Array | None] | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def edit_scorer_all_k_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array | None = None,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    legal_mask: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_rank4: bool | None = None,
    return_q_opp_rank4: Literal[True],
    w_q_rank4_opp: jax.Array | None = None,
    b_q_rank4_opp: jax.Array | None = None,
    skip_q_pub_head: bool = False,
    skip_score_center: bool = False,
    fp32_matmul: bool = False,
    interpret: bool = False,
    sb_per_tile: int | None = None,
    enc_sb: jax.Array | None = None,
    orig_B: int | None = None,
    emit_chosen_idx: jax.Array | None = None,
    chosen_mid_out: list[jax.Array | None] | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]: ...


def edit_scorer_all_k_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array | None = None,  # [B, 39, W] bf16/f32 (optional when enc_sb given)
    desc_i8: jax.Array
    | None = None,  # [TC, 16] i8 (legacy compact buffer; optional if desc_bk/desc_u32 given)
    cand_game_id: jax.Array | None = None,  # [TC] i32 (only used if falling back to ragged)
    *,
    desc_bk: jax.Array | None = None,  # [B, 32, 16] i8 (Wave-8 host-preformatted fast path!)
    desc_u32: jax.Array | None = None,  # [B, 32, 4] u32 (zero-i8 direct 32-bit fast path!)
    cand_feat_bf16: jax.Array | None = None,  # [B, 32, 16] bf16/u16 (Stage S4 v7.3 cand features)
    cand_offsets: jax.Array | None = None,  # [B] i32
    legal_counts: jax.Array | None = None,  # [B] i32
    legal_mask: jax.Array | None = None,  # [B, 32] bool (optional alternative to legal_counts)
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_rank4: bool | None = None,
    return_q_opp_rank4: bool = False,
    w_q_rank4_opp: jax.Array | None = None,  # optional [12, W] override for 4-seat qboost
    b_q_rank4_opp: jax.Array | None = None,  # optional [12] override for 4-seat qboost
    skip_q_pub_head: bool = False,
    skip_score_center: bool = False,
    fp32_matmul: bool = False,
    interpret: bool = False,
    sb_per_tile: int | None = None,
    enc_sb: jax.Array
    | None = None,  # [n_sb, 128, W] 3-game packed backbone output (ZERO HBM copy!)
    orig_B: int | None = None,  # Original unpadded batch size B <= n_sb * 3
    emit_chosen_idx: jax.Array | None = None,  # Optional [B] i32 chosen slot for fused `chosen_mid`
    chosen_mid_out: list[jax.Array | None] | None = None,  # Sink list receiving `[B, W]` bf16
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Wave-8.5C / Stage S4 v7.3 SOL VMEM Pallas All-K EditScorer (drop-in for `edit_scorer_forward`).

    When `enc_sb [n_sb, 128, W]` is provided, consumes 3-game backbone superblocks directly in
    `6`-game (`2`-SB = `[256, W]`) sub-blocks with ZERO outer HBM reshape/pad/slice/concat on
    `enc_sb` or `d_enc_sb`. When `scorer.w_hero_seat` is absent (`wire_version == 6`), runs the
    unmodified `v7.2` path with zero extra VMEM/FLOPs.

    When `return_q_opp_rank4=True` and 4-seat opponent rank-4 weights are active (either via
    `cfg.enable_qboost_4seat=True` with `scorer.w_q_rank4_opp` in `params`, or explicit
    `w_q_rank4_opp`), dispatches the forward-only 24-ch (`_HEAD_CH_PAD_QB4 = 24`) VMEM kernel
    and returns a 4-tuple appending `q_opp_rank4_logits` (`[B, 32, 3, 4]` dense or `[TC, 3, 4]`
    compact f32, masked to `0.0` on illegal slots). When `return_q_opp_rank4=False` (default),
    the `_HEAD_CH_PAD = 8` kernel and 3-tuple return are completely untouched.
    """
    if (w_q_rank4_opp is not None or b_q_rank4_opp is not None) and (not return_q_opp_rank4):
        raise ValueError(
            "Passing w_q_rank4_opp or b_q_rank4_opp to edit_scorer_all_k_vmem requires "
            "return_q_opp_rank4=True (or call edit_scorer_all_k_qboost4_vmem)."
        )

    if enc_sb is not None:
        if orig_B is not None:
            B = int(orig_B)
        elif desc_u32 is not None:
            B = int(desc_u32.shape[0])
        elif desc_bk is not None:
            B = int(desc_bk.shape[0])
        elif legal_mask is not None:
            B = int(legal_mask.shape[0])
        elif legal_counts is not None:
            B = int(legal_counts.shape[0])
        else:
            B = int(enc_sb.shape[0]) * 3
    else:
        assert encoded is not None, "edit_scorer_all_k_vmem requires either `encoded` or `enc_sb`."
        B = int(encoded.shape[0])

    desc_u32_use: jax.Array | None = None
    if desc_u32 is not None:
        assert desc_u32.ndim == 3 and desc_u32.shape == (B, _K_MAX, 4), (
            f"desc_u32 shape {desc_u32.shape} != {(B, _K_MAX, 4)}"
        )
        desc_u32_use = desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32)
        desc_bk_use = desc_u32_use
    elif desc_bk is None:
        if desc_i8 is None:
            raise ValueError(
                "edit_scorer_all_k_vmem requires one of `desc_u32`, `desc_bk`, or `desc_i8`."
            )
        if cand_offsets is None or legal_counts is None:
            assert cand_game_id is not None, "Ragged fallback requires `cand_game_id`."
            enc_fallback = (
                enc_sb[:, :117, :].reshape(enc_sb.shape[0] * 3, 39, enc_sb.shape[-1])[:B]
                if enc_sb is not None
                else encoded
            )
            assert enc_fallback is not None
            return _call_edit_scorer_forward_fallback(
                params,
                cfg,
                enc_fallback,
                desc_i8,
                cand_game_id,
                desc_bk=None,
                cand_feat_bf16=cand_feat_bf16,
                cand_offsets=None,
                legal_counts=None,
                legal_mask=legal_mask,
                return_dense_bk=return_dense_bk,
                u4=u4,
                emit_regret_head=emit_regret_head,
                fix_qmse_jacobian=fix_qmse_jacobian,
                return_q_rank4=return_q_rank4,
                return_q_opp_rank4=return_q_opp_rank4,
                w_q_rank4_opp=w_q_rank4_opp,
                b_q_rank4_opp=b_q_rank4_opp,
                skip_q_pub_head=skip_q_pub_head,
                skip_score_center=skip_score_center,
            )
        desc_bk_use = gather_desc_bk(desc_i8, cand_offsets, legal_counts)
    else:
        desc_bk_use = desc_bk

    slot_k = jnp.arange(_K_MAX, dtype=jnp.int32)[None, :]
    if legal_mask is not None:
        valid_bk = legal_mask.astype(jnp.bool_)
    elif legal_counts is not None:
        valid_bk = slot_k < jnp.clip(legal_counts.astype(jnp.int32), 0, _K_MAX)[:, None]
    else:
        valid_bk = jnp.ones((B, _K_MAX), dtype=jnp.bool_)

    has_q_rank4_w = "scorer.w_q_rank4" in params
    if return_q_rank4 is None:
        use_q_rank4 = bool(cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and has_q_rank4_w)
    else:
        use_q_rank4 = bool(return_q_rank4) and has_q_rank4_w
    use_actor_q_pub = bool(
        (not cfg.is_priv_qcritic)
        and (not use_q_rank4)
        and ("scorer.w_q_pub_rank4" in params)
        and (not skip_q_pub_head)
    )

    w_opp_eff: jax.Array | None = None
    b_opp_eff: jax.Array | None = None
    if return_q_opp_rank4:
        if w_q_rank4_opp is not None:
            w_opp_eff = w_q_rank4_opp
            b_opp_eff = (
                b_q_rank4_opp if b_q_rank4_opp is not None else params.get("scorer.b_q_rank4_opp")
            )
        elif use_q_rank4 and cfg.enable_qboost_4seat and ("scorer.w_q_rank4_opp" in params):
            w_opp_eff = params["scorer.w_q_rank4_opp"]
            b_opp_eff = (
                b_q_rank4_opp if b_q_rank4_opp is not None else params.get("scorer.b_q_rank4_opp")
            )
    use_q_opp_rank4 = w_opp_eff is not None

    has_v73 = "scorer.w_hero_seat" in params
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    cf_use: jax.Array | None = None
    if has_v73:
        assert "scorer.chi_geom_emb" in params and "scorer.w_cand_feat" in params, (
            "v7.3 EditScorer requires scorer.w_hero_seat, scorer.chi_geom_emb, and scorer.w_cand_feat"
        )
        if cand_feat_bf16 is None:
            cf_use = jnp.zeros((B, _K_MAX, _CAND_FEAT_COLS), dtype=mat_dtype)
        else:
            assert cand_feat_bf16.shape == (B, _K_MAX, _CAND_FEAT_COLS), (
                f"cand_feat_bf16 shape {cand_feat_bf16.shape} != {(B, _K_MAX, _CAND_FEAT_COLS)}"
            )
            cf_use = cand_feat_bf16

    use_pre_rms = bool(getattr(cfg, "enable_scorer_pre_rmsnorm", False))
    use_fp32_head = bool(getattr(cfg, "scorer_fp32_head", False)) and (not cfg.is_priv_qcritic)

    n_sub_sol: int | None = None
    if (
        enc_sb is not None
        and (int(enc_sb.shape[-1]) % 128 == 0)
        and (not use_q_rank4)
        and (not use_actor_q_pub)
        and (not use_q_opp_rank4)
        and (not fp32_matmul)
        and os.environ.get("HYDRA3_EDIT_SCORER_SOL", "1") != "0"
    ):
        from hydra3_tpu.kernels.edit_scorer_actor1ch_sol_vmem import choose_n_sub_actor1ch_sol

        assert desc_bk_use.shape[0] == B and valid_bk.shape[0] == B, (
            f"orig_B={B} mismatch with desc_bk {desc_bk_use.shape} / valid_bk {valid_bk.shape}"
        )
        n_sb_in = int(enc_sb.shape[0])
        assert n_sb_in % 2 == 0, f"enc_sb requires even n_sb, got {enc_sb.shape}"
        cand_n_sub = (
            choose_n_sub_actor1ch_sol(n_sb_in)
            if sb_per_tile is None
            else (int(sb_per_tile) if int(sb_per_tile) in (4, 8) else None)
        )
        if cand_n_sub is not None and (n_sb_in % (2 * cand_n_sub) == 0):
            n_sub_sol = cand_n_sub

    if n_sub_sol is None and (use_pre_rms or use_fp32_head):
        enc_fb = (
            enc_sb[:, :117, :].reshape(enc_sb.shape[0] * 3, 39, enc_sb.shape[-1])[:B]
            if enc_sb is not None
            else encoded
        )
        assert enc_fb is not None
        desc_bk_fb = (
            _unpack_desc_u32_to_bk(desc_u32_use) if desc_u32_use is not None else desc_bk_use
        )
        return _call_edit_scorer_forward_fallback(
            params,
            cfg,
            enc_fb,
            desc_i8,
            cand_game_id,
            desc_bk=desc_bk_fb,
            cand_feat_bf16=cf_use if has_v73 else cand_feat_bf16,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            legal_mask=legal_mask,
            return_dense_bk=return_dense_bk,
            u4=u4,
            emit_regret_head=emit_regret_head,
            fix_qmse_jacobian=fix_qmse_jacobian,
            return_q_rank4=return_q_rank4,
            return_q_opp_rank4=return_q_opp_rank4,
            w_q_rank4_opp=w_q_rank4_opp,
            b_q_rank4_opp=b_q_rank4_opp,
            skip_q_pub_head=skip_q_pub_head,
            skip_score_center=skip_score_center,
        )

    shared_40 = _pack_shared_table_40(params, fp32_matmul=fp32_matmul)
    q_opp_rk4_raw_bk: jax.Array | None = None

    if use_q_opp_rank4:
        w_head_24 = _pack_w_head_24(
            params,
            use_q_rank4=use_q_rank4,
            fp32_matmul=fp32_matmul,
            w_q_rank4_opp=w_opp_eff,
        )
        if enc_sb is not None:
            assert desc_bk_use.shape[0] == B and valid_bk.shape[0] == B, (
                f"orig_B={B} mismatch with desc_bk {desc_bk_use.shape} / valid_bk {valid_bk.shape}"
            )
            n_sb_in = int(enc_sb.shape[0])
            assert n_sb_in % 2 == 0, f"enc_sb requires even n_sb, got {enc_sb.shape}"
            n_sub = _choose_n_sub_6g_all_k(n_sb_in) if sb_per_tile is None else int(sb_per_tile)
            assert n_sub in (1, 2, 3, 4, 6, 8, 9) and (n_sb_in % (2 * n_sub) == 0), (
                f"sb_per_tile={n_sub} invalid for n_sb={n_sb_in}"
            )
            raw_out_bk, q_rk4_raw_bk, q_opp_rk4_raw_bk = _run_all_k_sb_qb4_fwd(
                enc_sb,
                None if desc_u32_use is not None else desc_bk_use,
                valid_bk,
                params,
                shared_40,
                w_head_24,
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
                has_v73=has_v73,
                cand_feat_bk=cf_use,
                desc_u32=desc_u32_use,
            )
        else:
            assert encoded is not None
            n_sb = _choose_sb_per_tile_all_k(B) if sb_per_tile is None else int(sb_per_tile)
            assert n_sb in (_SB_PER_TILE_K, _SB_PER_TILE_K_LARGE), (
                f"sb_per_tile must be 4 or 8, got {n_sb}"
            )
            raw_out_bk, q_rk4_raw_bk, q_opp_rk4_raw_bk = _run_all_k_qb4_fwd(
                encoded,
                None if desc_u32_use is not None else desc_bk_use,
                valid_bk,
                params,
                shared_40,
                w_head_24,
                n_sb=n_sb,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
                has_v73=has_v73,
                cand_feat_bk=cf_use,
                desc_u32=desc_u32_use,
            )
    elif n_sub_sol is not None:
        assert enc_sb is not None
        w_args = _scorer_weight_args(params, shared_40, params["scorer.w_out"], has_v73=has_v73)
        if (
            (not has_v73)
            and (not use_pre_rms)
            and (not use_fp32_head)
            and (emit_chosen_idx is None)
        ):
            from hydra3_tpu.kernels.edit_scorer_actor1ch_sol_vmem import get_actor1ch_sol_core_op

            sol_op = get_actor1ch_sol_core_op(n_sub=n_sub_sol, interpret=interpret)
            raw_out_bk = sol_op(enc_sb, desc_bk_use, valid_bk, *w_args)
        else:
            from hydra3_tpu.kernels.edit_scorer_actor1ch_sol_vmem import (
                get_actor1ch_sol_v73_core_op,
            )

            emit_ch = emit_chosen_idx is not None
            sol_v73_op = get_actor1ch_sol_v73_core_op(
                n_sub=n_sub_sol,
                has_v73=has_v73,
                pre_rmsnorm=use_pre_rms,
                fp32_head=use_fp32_head,
                rms_eps=float(cfg.rms_eps),
                emit_chosen_mid=emit_ch,
                interpret=interpret,
            )
            if has_v73:
                assert cf_use is not None
                sol_args = (enc_sb, desc_bk_use, valid_bk, cf_use, *w_args)
            else:
                sol_args = (enc_sb, desc_bk_use, valid_bk, *w_args)
            if emit_ch:
                assert emit_chosen_idx is not None
                raw_out_bk, chosen_mid_bk = sol_v73_op(*sol_args, emit_chosen_idx)
                if chosen_mid_out is not None:
                    chosen_mid_out.append(chosen_mid_bk)
            else:
                raw_out_bk = sol_v73_op(*sol_args)
        q_rk4_raw_bk = jnp.zeros((B, _K_MAX, 4), dtype=jnp.float32)
    else:
        w_head_8 = _pack_w_head_8(
            params,
            use_q_rank4=use_q_rank4,
            use_actor_q_pub=use_actor_q_pub,
            fp32_matmul=fp32_matmul,
        )
        w_args = _scorer_weight_args(params, shared_40, w_head_8, has_v73=has_v73)
        if enc_sb is not None:
            assert desc_bk_use.shape[0] == B and valid_bk.shape[0] == B, (
                f"orig_B={B} mismatch with desc_bk {desc_bk_use.shape} / valid_bk {valid_bk.shape}"
            )
            n_sb_in = int(enc_sb.shape[0])
            assert n_sb_in % 2 == 0, f"enc_sb requires even n_sb, got {enc_sb.shape}"
            n_sub = _choose_n_sub_6g_all_k(n_sb_in) if sb_per_tile is None else int(sb_per_tile)
            assert n_sub in (1, 2, 3, 4, 6, 8, 9) and (n_sb_in % (2 * n_sub) == 0), (
                f"sb_per_tile={n_sub} invalid for n_sb={n_sb_in}"
            )
            core_sb_op = _get_all_k_sb_core_op(
                fp32_matmul=fp32_matmul, interpret=interpret, n_sub=n_sub, has_v73=has_v73
            )
            if has_v73:
                assert cf_use is not None
                raw_out_bk, q_rk4_raw_bk = core_sb_op(
                    enc_sb, desc_bk_use, valid_bk, cf_use, *w_args
                )
            else:
                raw_out_bk, q_rk4_raw_bk = core_sb_op(enc_sb, desc_bk_use, valid_bk, *w_args)
        else:
            assert encoded is not None
            n_sb = _choose_sb_per_tile_all_k(B) if sb_per_tile is None else int(sb_per_tile)
            assert n_sb in (_SB_PER_TILE_K, _SB_PER_TILE_K_LARGE), (
                f"sb_per_tile must be 4 or 8, got {n_sb}"
            )
            core_op = _core_all_k._get_all_k_core_op(
                fp32_matmul=fp32_matmul, interpret=interpret, n_sb=n_sb, has_v73=has_v73
            )
            if has_v73:
                assert cf_use is not None
                raw_out_bk, q_rk4_raw_bk = core_op(encoded, desc_bk_use, valid_bk, cf_use, *w_args)
            else:
                raw_out_bk, q_rk4_raw_bk = core_op(encoded, desc_bk_use, valid_bk, *w_args)

    vf = valid_bk.astype(jnp.float32)
    if use_q_rank4:
        q_rk4_bk = (q_rk4_raw_bk + _f32(params["scorer.b_q_rank4"])[None, None, :]) * vf[..., None]
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
        if fix_qmse_jacobian:
            logits_bk = reprice_q_rank4_st(q_rk4_bk, u4_vec, eta=0.25) * vf
        else:
            q_probs = jax.nn.softmax(q_rk4_bk, axis=-1)
            logits_bk = jnp.sum(q_probs * u4_vec[None, None, :], axis=-1) * vf
        regret_bk = None
        if emit_regret_head:
            regret_bk = (raw_out_bk + _f32(params["scorer.b_out"])[0]) * vf
    elif use_actor_q_pub:
        raw_plus_b = raw_out_bk + _f32(params["scorer.b_out"])[0]
        cap = float(cfg.logit_softcap)
        logits_bk = ((cap * jnp.tanh(raw_plus_b / cap)) if cap > 0.0 else raw_plus_b) * vf
        b_q_pub = (
            _f32(params["scorer.b_q_pub_rank4"])[None, None, :]
            if "scorer.b_q_pub_rank4" in params
            else jnp.zeros((1, 1, 4), dtype=jnp.float32)
        )
        q_rk4_bk = (q_rk4_raw_bk + b_q_pub) * vf[..., None]
        regret_bk = None
    else:
        raw_plus_b = raw_out_bk + _f32(params["scorer.b_out"])[0]
        if use_fp32_head and (not skip_score_center):
            denom = jnp.maximum(jnp.sum(vf, axis=-1, keepdims=True), jnp.float32(1.0))
            mean_v = (
                jnp.sum(jnp.where(valid_bk, raw_plus_b, jnp.float32(0.0)), axis=-1, keepdims=True)
                / denom
            )
            raw_plus_b = jnp.where(valid_bk, raw_plus_b - mean_v, jnp.float32(0.0))
        cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
        logits_bk = ((cap * jnp.tanh(raw_plus_b / cap)) if cap > 0.0 else raw_plus_b) * vf
        q_rk4_bk = None
        regret_bk = None

    q_opp_rk4_bk: jax.Array | None = None
    if use_q_opp_rank4:
        assert q_opp_rk4_raw_bk is not None
        b_opp_vec = (
            _f32(b_opp_eff).reshape(1, 1, 3, 4)
            if b_opp_eff is not None
            else jnp.zeros((1, 1, 3, 4), dtype=jnp.float32)
        )
        q_opp_rk4_bk = (q_opp_rk4_raw_bk + b_opp_vec) * vf[..., None, None]

    if return_dense_bk or (desc_i8 is None) or (cand_offsets is None):
        if return_q_opp_rank4:
            return logits_bk, q_rk4_bk, regret_bk, q_opp_rk4_bk
        return logits_bk, q_rk4_bk, regret_bk

    TC = desc_i8.shape[0]
    offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
    flat_dst = jnp.where(valid_bk, jnp.minimum(offs_i32 + slot_k, jnp.int32(TC)), jnp.int32(TC))
    action_logits = jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(logits_bk)[:TC]
    q_rk4 = None
    if q_rk4_bk is not None:
        q_rk4 = jnp.zeros((TC + 1, 4), dtype=jnp.float32).at[flat_dst].add(q_rk4_bk)[:TC]
    regret_logits = None
    if regret_bk is not None:
        regret_logits = jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(regret_bk)[:TC]
    if return_q_opp_rank4:
        q_opp_rk4: jax.Array | None = None
        if q_opp_rk4_bk is not None:
            q_opp_rk4 = (
                jnp.zeros((TC + 1, 3, 4), dtype=jnp.float32).at[flat_dst].add(q_opp_rk4_bk)[:TC]
            )
        return action_logits, q_rk4, regret_logits, q_opp_rk4
    return action_logits, q_rk4, regret_logits
