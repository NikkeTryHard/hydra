from __future__ import annotations

import dataclasses
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _choose_n_sub_6g_chosen,
    _pack_shared_table_40,
    _pack_w_head_8,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.core_chosen import _get_chosen_core_op
from hydra3_tpu.kernels.arch.v6e.edit_scorer.core_chosen_sb import _get_chosen_sb_core_op
from hydra3_tpu.kernels.arch.v6e.edit_scorer.ops import edit_scorer_all_k_vmem
from hydra3_tpu.model import ParamsDict, _f32, edit_scorer_chosen_forward, reprice_q_rank4_st


def edit_scorer_chosen_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array | None = None,  # [B, 39, W] bf16/f32 (optional when enc_sb given)
    chosen_desc_i8: jax.Array | None = None,  # [B, 16] or [B, 1, 16] i8
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,  # [B, 16] or [B, 1, 16] bf16/u16 (v7.3)
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_rank4: bool | None = None,
    keepdims: bool = False,
    skip_q_pub_head: bool = False,
    fp32_matmul: bool = False,
    interpret: bool = False,
    enc_sb: jax.Array
    | None = None,  # [n_sb, 128, W] 3-game packed backbone output (ZERO HBM copy!)
    orig_B: int | None = None,  # Original unpadded batch size B <= n_sb * 3
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Wave-8.5C / Stage S4 v7.3 SOL VMEM Chosen-Action EditScorer (drop-in for `edit_scorer_chosen_forward`).

    When `enc_sb [n_sb, 128, W]` is provided, consumes 3-game backbone superblocks directly in
    `6`-game (`2`-SB = `[256, W]`) sub-blocks with ZERO outer HBM reshape/pad/slice/concat on
    `enc_sb` or `d_enc_sb` and ZERO `scf.for` loops. When `scorer.w_hero_seat` is absent
    (`wire_version == 6`), runs the unmodified `v7.2` path with zero extra VMEM/FLOPs.
    """
    assert chosen_desc_i8 is not None, "edit_scorer_chosen_vmem requires `chosen_desc_i8`."
    squeeze_out = (chosen_desc_i8.ndim == 2) and (not keepdims)
    if chosen_desc_i8.ndim == 3:
        assert chosen_desc_i8.shape[1] == 1, f"Expected [B, 1, 16], got {chosen_desc_i8.shape}"
        desc_2d = chosen_desc_i8[:, 0, :]
    else:
        desc_2d = chosen_desc_i8
    B = int(desc_2d.shape[0])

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

    has_v73 = "scorer.w_hero_seat" in params
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    cf_2d: jax.Array | None = None
    if has_v73:
        assert "scorer.chi_geom_emb" in params and "scorer.w_cand_feat" in params, (
            "v7.3 EditScorer requires scorer.w_hero_seat, scorer.chi_geom_emb, and scorer.w_cand_feat"
        )
        if chosen_cand_feat_bf16 is None:
            cf_2d = jnp.zeros((B, _CAND_FEAT_COLS), dtype=mat_dtype)
        elif chosen_cand_feat_bf16.ndim == 3:
            assert chosen_cand_feat_bf16.shape == (B, 1, _CAND_FEAT_COLS), (
                f"chosen_cand_feat_bf16 shape {chosen_cand_feat_bf16.shape} != {(B, 1, _CAND_FEAT_COLS)}"
            )
            cf_2d = chosen_cand_feat_bf16[:, 0, :]
        else:
            assert chosen_cand_feat_bf16.shape == (B, _CAND_FEAT_COLS), (
                f"chosen_cand_feat_bf16 shape {chosen_cand_feat_bf16.shape} != {(B, _CAND_FEAT_COLS)}"
            )
            cf_2d = chosen_cand_feat_bf16

    use_pre_rms = bool(getattr(cfg, "enable_scorer_pre_rmsnorm", False))
    use_fp32_head = bool(getattr(cfg, "scorer_fp32_head", False)) and (not cfg.is_priv_qcritic)
    if use_pre_rms or use_fp32_head:
        if enc_sb is not None:
            if orig_B is not None:
                assert int(orig_B) == B, (
                    f"orig_B={orig_B} mismatch with chosen_desc_i8 {desc_2d.shape}"
                )
            enc_fb = enc_sb[:, :117, :].reshape(enc_sb.shape[0] * 3, 39, enc_sb.shape[-1])[:B]
        else:
            assert encoded is not None, (
                "edit_scorer_chosen_vmem requires either `encoded` or `enc_sb`."
            )
            enc_fb = encoded
        p_fb = (
            {k: v for k, v in params.items() if k != "scorer.w_cand_direct"}
            if "scorer.w_cand_direct" in params
            else params
        )
        cfg_fb = (
            dataclasses.replace(cfg, enable_dist_q_rank4=bool(return_q_rank4))
            if (
                return_q_rank4 is not None
                and cfg.is_priv_qcritic
                and bool(return_q_rank4) != bool(cfg.enable_dist_q_rank4)
            )
            else cfg
        )
        cf_fb = (
            cf_2d
            if cf_2d is not None
            else (
                chosen_cand_feat_bf16[:, 0, :]
                if chosen_cand_feat_bf16 is not None and chosen_cand_feat_bf16.ndim == 3
                else chosen_cand_feat_bf16
            )
        )
        action_logits, q_rk4, regret_logits = edit_scorer_chosen_forward(
            p_fb,
            cfg_fb,
            enc_fb,
            desc_2d,
            chosen_cand_feat_bf16=cf_fb,
            u4=u4,
            emit_regret_head=emit_regret_head,
            fix_qmse_jacobian=fix_qmse_jacobian,
            skip_q_pub_head=skip_q_pub_head,
        )
        if not squeeze_out:
            action_logits = action_logits[:, None]
            if q_rk4 is not None:
                q_rk4 = q_rk4[:, None, :]
            if regret_logits is not None:
                regret_logits = regret_logits[:, None]
        return action_logits, q_rk4, regret_logits

    shared_40 = _pack_shared_table_40(params, fp32_matmul=fp32_matmul)
    w_head_8 = _pack_w_head_8(
        params,
        use_q_rank4=use_q_rank4,
        use_actor_q_pub=use_actor_q_pub,
        fp32_matmul=fp32_matmul,
    )

    if enc_sb is not None:
        if orig_B is not None:
            assert int(orig_B) == B, f"orig_B={orig_B} mismatch with chosen_desc_i8 {desc_2d.shape}"
        n_sb_in = int(enc_sb.shape[0])
        assert n_sb_in % 2 == 0, f"enc_sb requires even n_sb, got {enc_sb.shape}"
        n_sub = _choose_n_sub_6g_chosen(n_sb_in)
        core_sb_op = _get_chosen_sb_core_op(
            fp32_matmul=fp32_matmul, interpret=interpret, n_sub=n_sub, has_v73=has_v73
        )
        if has_v73:
            assert cf_2d is not None
            raw_out, q_rk4_raw = core_sb_op(
                enc_sb,
                desc_2d,
                cf_2d,
                params["scorer.w_tile_prim"],
                params["scorer.w_tile_edit"],
                params["scorer.w_seat"],
                params["scorer.w_glob"],
                params["scorer.w_hero_seat"],
                params["scorer.w_cand_feat"],
                params["scorer.w_mid"],
                params["scorer.b_mid"],
                shared_40,
                w_head_8,
            )
        else:
            raw_out, q_rk4_raw = core_sb_op(
                enc_sb,
                desc_2d,
                params["scorer.w_tile_prim"],
                params["scorer.w_tile_edit"],
                params["scorer.w_seat"],
                params["scorer.w_glob"],
                params["scorer.w_mid"],
                params["scorer.b_mid"],
                shared_40,
                w_head_8,
            )
    else:
        assert encoded is not None, "edit_scorer_chosen_vmem requires either `encoded` or `enc_sb`."
        core_op = _get_chosen_core_op(fp32_matmul=fp32_matmul, interpret=interpret, has_v73=has_v73)
        if has_v73:
            assert cf_2d is not None
            raw_out, q_rk4_raw = core_op(
                encoded,
                desc_2d,
                cf_2d,
                params["scorer.w_tile_prim"],
                params["scorer.w_tile_edit"],
                params["scorer.w_seat"],
                params["scorer.w_glob"],
                params["scorer.w_hero_seat"],
                params["scorer.w_cand_feat"],
                params["scorer.w_mid"],
                params["scorer.b_mid"],
                shared_40,
                w_head_8,
            )
        else:
            raw_out, q_rk4_raw = core_op(
                encoded,
                desc_2d,
                params["scorer.w_tile_prim"],
                params["scorer.w_tile_edit"],
                params["scorer.w_seat"],
                params["scorer.w_glob"],
                params["scorer.w_mid"],
                params["scorer.b_mid"],
                shared_40,
                w_head_8,
            )

    if use_q_rank4:
        q_rk4 = q_rk4_raw + _f32(params["scorer.b_q_rank4"])[None, :]
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
        if fix_qmse_jacobian:
            action_logits = reprice_q_rank4_st(q_rk4, u4_vec, eta=0.25)
        else:
            q_probs = jax.nn.softmax(q_rk4, axis=-1)
            action_logits = jnp.sum(q_probs * u4_vec[None, :], axis=-1)
        regret_logits = None
        if emit_regret_head:
            regret_logits = raw_out + _f32(params["scorer.b_out"])[0]
    elif use_actor_q_pub:
        raw_plus_b = raw_out + _f32(params["scorer.b_out"])[0]
        cap = float(cfg.logit_softcap)
        action_logits = (cap * jnp.tanh(raw_plus_b / cap)) if cap > 0.0 else raw_plus_b
        b_q_pub = (
            _f32(params["scorer.b_q_pub_rank4"])[None, :]
            if "scorer.b_q_pub_rank4" in params
            else jnp.zeros((1, 4), dtype=jnp.float32)
        )
        q_rk4 = q_rk4_raw + b_q_pub
        regret_logits = None
    else:
        raw_plus_b = raw_out + _f32(params["scorer.b_out"])[0]
        cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
        action_logits = (cap * jnp.tanh(raw_plus_b / cap)) if cap > 0.0 else raw_plus_b
        q_rk4 = None
        regret_logits = None

    if not squeeze_out:
        action_logits = action_logits[:, None]
        if q_rk4 is not None:
            q_rk4 = q_rk4[:, None, :]
        if regret_logits is not None:
            regret_logits = regret_logits[:, None]
    return action_logits, q_rk4, regret_logits


def make_edit_scorer_vmem_ops(
    *,
    interpret: bool = False,
    fp32_matmul: bool = False,
) -> dict[str, Any]:
    """Factory returning `dispatch.py`-ready Wave-8 Option-A VMEM EditScorer operators."""
    return {
        "edit_scorer_all_k": partial(
            edit_scorer_all_k_vmem, interpret=interpret, fp32_matmul=fp32_matmul
        ),
        "edit_scorer_chosen": partial(
            edit_scorer_chosen_vmem, interpret=interpret, fp32_matmul=fp32_matmul
        ),
    }
