from __future__ import annotations

from functools import partial
from typing import Literal, overload

import jax
import jax.numpy as jnp
from jax import lax

from ..config import READOUT_GLOB_SLOTS, SEQ_LEN, V72ModelConfig
from .edit_scorer import (
    _edit_scorer_chosen_mid_act,
    _edit_scorer_head_from_mid_act,
    _ensure_enc_b39,
)
from .stem import (
    ParamsDict,
    _bf16,
    _cand_direct_delta,
    _extract_kind_from_desc_u32,
    _f32,
    _gemm_bf16_to_f32,
)


def desc_bk_to_readout_idx(desc_bk: jax.Array, readout_tile_slots: int = 20) -> jax.Array:
    """Map MahCu v7.1+ 16-byte action descriptors `[..., 16]` i8 (or `[..., 4]` u32) -> flat per-tile readout index `[...]` i32.

    Supports both `readout_tile_slots == 20` (684 flat slots: 34 * 20 tile + 4 global) and
    `readout_tile_slots == 16` (548 flat slots: 34 * 16 tile + 4 global) with 0 collisions
    across all 123 legal MahCu v7.1+ actions (`0..124`, excluding unused `72` / `86`).
    """
    k_tile = int(readout_tile_slots)
    if k_tile not in (16, 20):
        raise ValueError(
            f"Unsupported readout_tile_slots={readout_tile_slots!r}; expected 16 or 20"
        )
    use_k20 = k_tile >= 20
    glob_base = 34 * k_tile

    if desc_bk.dtype == jnp.uint32 and desc_bk.shape[-1] == 4:
        u32 = jnp.uint32
        d0 = desc_bk[..., 0]
        d1 = desc_bk[..., 1]
        aid = (d0 & u32(0xFF)).astype(jnp.int32)
        kind = _extract_kind_from_desc_u32(desc_bk)
        pface_u = (d0 >> u32(24)).astype(jnp.int32)
        pface = jnp.clip((pface_u ^ jnp.int32(128)) - jnp.int32(128), 0, 33)
        pred_u = (d1 & u32(0xFF)).astype(jnp.int32)
        pred = ((pred_u ^ jnp.int32(128)) - jnp.int32(128)) > 0
    else:
        aid = desc_bk[..., 0].astype(jnp.int32) & jnp.int32(0xFF)
        kind = desc_bk[..., 1].astype(jnp.int32)
        pface = jnp.clip(desc_bk[..., 3].astype(jnp.int32), 0, 33)
        pred = desc_bk[..., 4].astype(jnp.int32) > 0

    red_disc_face = jnp.int32(4) + jnp.int32(9) * jnp.clip(aid - jnp.int32(34), 0, 2)
    red_rii_face = jnp.int32(4) + jnp.int32(9) * jnp.clip(aid - jnp.int32(121), 0, 2)

    is_disc_blk = aid <= 33
    is_disc_red = (aid >= 34) & (aid <= 36)
    is_self_kan = (aid >= 37) & (aid <= 70)
    is_tsumogiri = aid == 71
    is_tsumo = aid == 73
    is_ron = aid == 74
    is_pon_blk = aid == 75
    is_pon_red = aid == 76
    is_daiminkan = aid == 77
    is_chi = (aid >= 78) & (aid <= 83)
    is_pass = aid == 84
    is_kyuushu = aid == 85
    is_rii_blk = (aid >= 87) & (aid <= 120)
    is_rii_red = (aid >= 121) & (aid <= 123)
    is_rii_tsumo = aid == 124

    # Ankan (kind==7) leaves desc[..., 3] (primary_face) == -1, so self-kan ALWAYS uses aid - 37.
    face = pface
    face = jnp.where(is_disc_blk, aid, face)
    face = jnp.where(is_disc_red, red_disc_face, face)
    face = jnp.where(is_self_kan, aid - jnp.int32(37), face)
    face = jnp.where(is_rii_blk, aid - jnp.int32(87), face)
    face = jnp.where(is_rii_red, red_rii_face, face)
    face = jnp.clip(face, 0, 33)

    if use_k20:
        kan_slot = jnp.where(kind == 8, jnp.int32(7), jnp.int32(6))
        tsumo_slot = jnp.where(pred, jnp.int32(17), jnp.int32(2))
        rii_tsumo_slot = jnp.where(pred, jnp.int32(18), jnp.int32(5))
        daiminkan_slot = jnp.int32(8)
        pon_blk_slot = jnp.int32(9)
        pon_red_slot = jnp.int32(10)
        chi_base = jnp.int32(11)
    else:
        kan_slot = jnp.int32(6)
        tsumo_slot = jnp.int32(2)
        rii_tsumo_slot = jnp.int32(5)
        daiminkan_slot = jnp.int32(7)
        pon_blk_slot = jnp.int32(8)
        pon_red_slot = jnp.int32(9)
        chi_base = jnp.int32(10)

    slot = jnp.int32(0)
    slot = jnp.where(is_disc_red, jnp.int32(1), slot)
    slot = jnp.where(is_tsumogiri, tsumo_slot, slot)
    slot = jnp.where(is_rii_blk, jnp.int32(3), slot)
    slot = jnp.where(is_rii_red, jnp.int32(4), slot)
    slot = jnp.where(is_rii_tsumo, rii_tsumo_slot, slot)
    slot = jnp.where(is_self_kan, kan_slot, slot)
    slot = jnp.where(is_daiminkan, daiminkan_slot, slot)
    slot = jnp.where(is_pon_blk, pon_blk_slot, slot)
    slot = jnp.where(is_pon_red, pon_red_slot, slot)
    slot = jnp.where(is_chi, chi_base + jnp.clip(aid - jnp.int32(78), 0, 5), slot)

    is_tile_action = (
        is_disc_blk
        | is_disc_red
        | is_self_kan
        | is_tsumogiri
        | is_pon_blk
        | is_pon_red
        | is_daiminkan
        | is_chi
        | is_rii_blk
        | is_rii_red
        | is_rii_tsumo
    )
    tile_idx = face * jnp.int32(k_tile) + slot

    glob_idx = jnp.int32(glob_base + 2)
    glob_idx = jnp.where(is_tsumo, jnp.int32(glob_base + 0), glob_idx)
    glob_idx = jnp.where(is_ron, jnp.int32(glob_base + 1), glob_idx)
    glob_idx = jnp.where(is_pass, jnp.int32(glob_base + 2), glob_idx)
    glob_idx = jnp.where(is_kyuushu, jnp.int32(glob_base + 3), glob_idx)

    return jnp.where(is_tile_action, tile_idx, glob_idx)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _unpack_per_tile_sb(
    proj_sb: jax.Array,  # [n_sb, 128, K_tile + 4] f32
    orig_b: int,
    k_tile: int,
) -> tuple[jax.Array, jax.Array]:
    """Unpack 3-game `[n_sb, 128, K_tile + 4]` per-tile readout projection with 1-concat VJP."""
    n_sb = proj_sb.shape[0]
    proj_39 = proj_sb[:, : 3 * SEQ_LEN, :].reshape(n_sb * 3, SEQ_LEN, k_tile + READOUT_GLOB_SLOTS)[
        :orig_b
    ]
    return proj_39[:, 0:34, :k_tile], proj_39[:, 38, k_tile:]


def _unpack_per_tile_sb_fwd(proj_sb: jax.Array, orig_b: int, k_tile: int):
    outs = _unpack_per_tile_sb(proj_sb, orig_b, k_tile)
    return outs, (proj_sb.shape[0], jnp.empty((0,), dtype=proj_sb.dtype))


def _unpack_per_tile_sb_bwd(
    orig_b: int,
    k_tile: int,
    res: tuple[int, jax.Array],
    g_outs: tuple[jax.Array, jax.Array],
):
    n_sb, dt_carrier = res
    k_all = k_tile + READOUT_GLOB_SLOTS
    d_tile_f = _f32(g_outs[0])
    d_glob_f = _f32(g_outs[1])
    pad_b = n_sb * 3 - orig_b
    if pad_b > 0:
        d_tile_f = jnp.concatenate(
            [d_tile_f, jnp.zeros((pad_b, 34, k_tile), dtype=jnp.float32)], axis=0
        )
        d_glob_f = jnp.concatenate(
            [d_glob_f, jnp.zeros((pad_b, READOUT_GLOB_SLOTS), dtype=jnp.float32)], axis=0
        )
    d_tile_3g = d_tile_f.reshape(n_sb, 3, 34, k_tile)
    d_glob_3g = d_glob_f.reshape(n_sb, 3, 1, READOUT_GLOB_SLOTS)

    z_34_g = jnp.zeros((n_sb, 34, READOUT_GLOB_SLOTS), dtype=jnp.float32)
    z_4_all = jnp.zeros((n_sb, 4, k_all), dtype=jnp.float32)
    z_1_t = jnp.zeros((n_sb, 1, k_tile), dtype=jnp.float32)
    z_11_all = jnp.zeros((n_sb, 11, k_all), dtype=jnp.float32)

    parts: list[jax.Array] = []
    for g in range(3):
        t_blk = jnp.concatenate([d_tile_3g[:, g, :, :], z_34_g], axis=-1)
        g_blk = jnp.concatenate([z_1_t, d_glob_3g[:, g, :, :]], axis=-1)
        parts.extend([t_blk, z_4_all, g_blk])
    parts.append(z_11_all)
    d_proj_sb = jnp.concatenate(parts, axis=1)
    return (d_proj_sb.astype(dt_carrier.dtype),)


_unpack_per_tile_sb.defvjp(_unpack_per_tile_sb_fwd, _unpack_per_tile_sb_bwd)


def _per_tile_flat_logits(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_b39_or_sb: jax.Array,
    *,
    is_sb: bool = False,
    orig_b: int = 0,
) -> jax.Array:
    """Compute flat FP32 readout logits `[B, 34 * K_tile + 4]` from `y_39` or zero-copy `enc_sb`."""
    k_tile = int(cfg.readout_tile_slots)
    w_tile = params["readout.w_tile"]
    b_tile = _f32(params["readout.b_tile"])
    w_glob = params["readout.w_glob"]
    b_glob = _f32(params["readout.b_glob"])

    if is_sb:
        n_sb = int(enc_b39_or_sb.shape[0])
        B = int(orig_b) if int(orig_b) > 0 else (n_sb * 3)
        w_all = jnp.concatenate([w_tile, w_glob], axis=0)  # [K_tile + 4, W]
        proj_sb = _gemm_bf16_to_f32(enc_b39_or_sb, w_all)  # [n_sb, 128, K_tile + 4] f32
        tile_raw, glob_raw = _unpack_per_tile_sb(proj_sb, B, k_tile)
    else:
        B = int(enc_b39_or_sb.shape[0])
        tile_raw = _gemm_bf16_to_f32(enc_b39_or_sb[:, 0:34, :], w_tile)  # [B, 34, K_tile] f32
        glob_raw = _gemm_bf16_to_f32(enc_b39_or_sb[:, 38, :], w_glob)  # [B, 4] f32

    tile_logits = tile_raw + b_tile[None, None, :]  # [B, 34, K_tile] f32
    glob_logits = glob_raw + b_glob[None, :]  # [B, 4] f32
    return jnp.concatenate([tile_logits.reshape(B, 34 * k_tile), glob_logits], axis=-1)


def per_tile_readout_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_b39_or_sb: jax.Array,
    desc_bk: jax.Array | None,
    legal_counts: jax.Array | None = None,
    *,
    is_sb: bool = False,
    orig_b: int = 0,
    cand_readout_idx: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
) -> jax.Array:
    """Mikiri Shared Per-Tile Action Readout -> `[B, K]` or `[B]` FP32 action logits.

    Projects `y[:, 0:34, :]` through shared `[K_tile, W]` and `y[:, 38, :]` through `[4, W]`
    (single fused GEMM directly on `enc_sb` when `is_sb=True` -> zero `[B, 39, W]` unpack copy),
    gathers candidate logits via `take_along_axis`, applies optional `cfg.logit_softcap`, and
    masks slots `>= legal_counts` to `0.0` identically to `EditScorer`.
    """
    k_tile = int(cfg.readout_tile_slots)
    desc_src: jax.Array | None = (
        (desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32))
        if desc_u32 is not None
        else desc_bk
    )
    eff_b = int(orig_b)
    if is_sb and eff_b <= 0:
        if desc_src is not None:
            eff_b = int(desc_src.shape[0])
        elif cand_readout_idx is not None:
            eff_b = int(cand_readout_idx.shape[0])

    flat_logits = _per_tile_flat_logits(
        params, cfg, enc_b39_or_sb, is_sb=is_sb, orig_b=eff_b
    )  # [B, 34 * K_tile + 4] f32

    if cand_readout_idx is not None:
        idx = cand_readout_idx.astype(jnp.int32)
    elif desc_src is not None:
        idx = desc_bk_to_readout_idx(desc_src, k_tile)
    else:
        raise ValueError(
            "per_tile_readout_forward requires one of desc_bk, desc_u32, or cand_readout_idx"
        )

    is_single = idx.ndim == 1
    if is_single:
        logits_raw = jnp.take_along_axis(flat_logits, idx[:, None], axis=-1)[:, 0]
    else:
        logits_raw = jnp.take_along_axis(flat_logits, idx, axis=-1)

    cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
    logits = cap * jnp.tanh(logits_raw / cap) if cap > 0.0 else logits_raw

    if (not is_single) and (legal_counts is not None):
        slot_k = jnp.arange(idx.shape[-1], dtype=jnp.int32)[None, :]
        vf_f32 = (slot_k < legal_counts.astype(jnp.int32)[:, None]).astype(jnp.float32)
        logits = logits * vf_f32
    return logits


def _per_tile_readout_dispatch(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_b39_or_sb: jax.Array,
    *,
    is_sb: bool,
    orig_b: int,
    chosen_desc_i8: jax.Array | None = None,
    desc_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_dense_bk: bool = False,
    cand_readout_idx: jax.Array | None = None,
) -> jax.Array | None:
    """Unified `forward_model` dispatch for `per_tile` readout across chosen, dense `[B, 32]`, and compact `[TC]` modes."""
    desc_u32_use = (
        (desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32))
        if desc_u32 is not None
        else None
    )
    desc_dense = desc_u32_use if desc_u32_use is not None else desc_bk
    if chosen_desc_i8 is not None:
        return per_tile_readout_forward(
            params,
            cfg,
            enc_b39_or_sb,
            chosen_desc_i8,
            None,
            is_sb=is_sb,
            orig_b=orig_b,
            cand_readout_idx=cand_readout_idx,
        )
    if cand_readout_idx is not None and desc_dense is None and desc_i8 is None:
        return per_tile_readout_forward(
            params,
            cfg,
            enc_b39_or_sb,
            None,
            legal_counts,
            is_sb=is_sb,
            orig_b=orig_b,
            cand_readout_idx=cand_readout_idx,
        )
    if desc_dense is None and (desc_i8 is None or cand_game_id is None):
        return None

    if (desc_dense is not None or (cand_offsets is not None and legal_counts is not None)) and (
        cand_readout_idx is None or cand_readout_idx.ndim == 2
    ):
        B = int(orig_b) if is_sb else int(enc_b39_or_sb.shape[0])
        K_MAX = int(desc_dense.shape[1]) if desc_dense is not None else 32
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
        valid_bk = (
            slot_k < legal_counts.astype(jnp.int32)[:, None]
            if legal_counts is not None
            else jnp.ones((B, K_MAX), dtype=jnp.bool_)
        )
        if desc_u32_use is not None:
            logits_bk = per_tile_readout_forward(
                params,
                cfg,
                enc_b39_or_sb,
                None,
                legal_counts,
                is_sb=is_sb,
                orig_b=orig_b,
                cand_readout_idx=cand_readout_idx,
                desc_u32=desc_u32_use,
            )
        else:
            if desc_bk is not None:
                r_bk = desc_bk
            else:
                assert desc_i8 is not None and cand_offsets is not None
                TC = desc_i8.shape[0]
                offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
                flat_src = jnp.where(valid_bk, jnp.minimum(offs_i32 + slot_k, max(TC - 1, 0)), 0)
                r_bk = desc_i8[flat_src]
            logits_bk = per_tile_readout_forward(
                params,
                cfg,
                enc_b39_or_sb,
                r_bk,
                legal_counts,
                is_sb=is_sb,
                orig_b=orig_b,
                cand_readout_idx=cand_readout_idx,
            )
        if return_dense_bk or desc_i8 is None or cand_offsets is None:
            return logits_bk
        TC = desc_i8.shape[0]
        offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
        flat_dst = jnp.where(valid_bk, offs_i32 + slot_k, TC)
        return jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(logits_bk)[:TC]

    assert desc_i8 is not None and cand_game_id is not None
    flat_logits = _per_tile_flat_logits(params, cfg, enc_b39_or_sb, is_sb=is_sb, orig_b=orig_b)
    B = int(flat_logits.shape[0])
    g = jnp.clip(cand_game_id.astype(jnp.int32), 0, max(B - 1, 0))
    valid_g = cand_game_id.astype(jnp.int32) < B
    idx_tc = (
        cand_readout_idx.astype(jnp.int32)
        if cand_readout_idx is not None
        else desc_bk_to_readout_idx(desc_i8, int(cfg.readout_tile_slots))
    )
    logits_raw = flat_logits[g, idx_tc]
    cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
    logits = cap * jnp.tanh(logits_raw / cap) if cap > 0.0 else logits_raw
    return logits * valid_g.astype(jnp.float32)


def draw_cv37_forward(
    params: ParamsDict,
    enc_priv_bf16: jax.Array,
    chosen_sc_mid_act_bf16: jax.Array,
) -> jax.Array:
    """Detached 1-pass S3-C equivariant 37-tile next-draw CV head -> `[B, 37, 4]` FP32.

    Strictly applies `lax.stop_gradient` to BOTH `enc_priv_bf16` and `chosen_sc_mid_act_bf16`
    so DrawCV-37 loss never perturbs the PrivQ backbone or EditScorer representations.
    """
    sc_mid_sg = lax.stop_gradient(_bf16(chosen_sc_mid_act_bf16))  # [B, W] bf16
    B = int(sc_mid_sg.shape[0])
    enc_sg = lax.stop_gradient(_ensure_enc_b39(enc_priv_bf16, B))  # [B, 39, W] bf16

    glob_sg = enc_sg[:, 38, :]  # [B, W] bf16 (suit-invariant match token)
    ctx_in = jnp.concatenate([glob_sg, sc_mid_sg], axis=-1)  # [B, 2*W] bf16
    ctx = jax.nn.silu(
        _gemm_bf16_to_f32(ctx_in, params["draw_cv37.w_ctx"]) + _f32(params["draw_cv37.b_ctx"])
    )  # [B, 128] f32

    tiles_34 = enc_sg[:, 0:34, :]  # [B, 34, W] bf16
    t34 = _gemm_bf16_to_f32(tiles_34, params["draw_cv37.w_tile"])  # [B, 34, 128] f32

    # Shared red-5 adapter on black-5 faces (4=5m, 13=5p, 22=5s) -> slots 34..36 (0m, 0p, 0s).
    t_fives = jnp.stack([t34[:, 4, :], t34[:, 13, :], t34[:, 22, :]], axis=1)  # [B, 3, 128] f32
    r3 = _gemm_bf16_to_f32(_bf16(t_fives), params["draw_cv37.w_red5"])  # [B, 3, 128] f32

    t37 = jnp.concatenate([t34, r3], axis=1)  # [B, 37, 128] f32
    h_raw = t37 + ctx[:, None, :]  # [B, 37, 128] f32
    h_rms = h_raw * lax.rsqrt(jnp.mean(h_raw * h_raw, axis=-1, keepdims=True) + jnp.float32(1.0e-6))
    h = _bf16(jax.nn.silu(h_rms))  # [B, 37, 128] bf16
    return _gemm_bf16_to_f32(h, params["draw_cv37.w_out"]) + _f32(
        params["draw_cv37.b_out"]
    )  # [B, 37, 4] f32


def cand_target_head_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    chosen_desc_i8: jax.Array,
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,
    stop_grad_scorer: bool = False,
) -> jax.Array:
    """Train-only Actor CandidateTarget head -> [B, 4] FP32 (gain, bigwin, loss, dpts)."""
    if cfg.uses_per_tile_readout:
        raise ValueError(
            "cand_target_head_forward requires EditScorer (readout_mode='edit_scorer'); "
            "not supported with readout_mode='per_tile'."
        )
    sc_mid_act = _edit_scorer_chosen_mid_act(
        params,
        cfg,
        encoded,
        chosen_desc_i8,
        chosen_cand_feat_bf16=chosen_cand_feat_bf16,
    )
    if stop_grad_scorer:
        sc_mid_act = lax.stop_gradient(sc_mid_act)
    return _gemm_bf16_to_f32(sc_mid_act, params["cand_target.w"]) + _f32(params["cand_target.b"])


@overload
def edit_scorer_chosen_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    chosen_desc_i8: jax.Array,
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[False] = False,
    skip_q_pub_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def edit_scorer_chosen_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    chosen_desc_i8: jax.Array,
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[True],
    skip_q_pub_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]: ...


def edit_scorer_chosen_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,  # [B, 39, W] bf16
    chosen_desc_i8: jax.Array,  # [B, 16] i8 (one chosen action per game!)
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,  # [B, 16] bf16/u16 (v7.3)
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: bool = False,
    skip_q_pub_head: bool = False,
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Zero-scatter exact chosen-action EditScorer for PrivQCritic training (~25x less work).

    Instead of projecting all 34 tiles and scoring all TC candidates only to discard
    94% of rows via [chosen_flat], extracts the exact 1..4 referenced tokens per game
    via batched MXU dot products and projects only [B, W] rows. Bit-faithful to CUDA.
    """
    sc_mid_act = _edit_scorer_chosen_mid_act(
        params,
        cfg,
        encoded,
        chosen_desc_i8,
        chosen_cand_feat_bf16=chosen_cand_feat_bf16,
    )
    direct_delta = (
        _cand_direct_delta(params, chosen_desc_i8[:, 1].astype(jnp.int32), chosen_cand_feat_bf16)
        if (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_cand_direct" in params)
            and (chosen_cand_feat_bf16 is not None)
        )
        else None
    )
    if return_q_opp_rank4:
        return _edit_scorer_head_from_mid_act(
            params,
            cfg,
            sc_mid_act,
            u4=u4,
            emit_regret_head=emit_regret_head,
            fix_qmse_jacobian=fix_qmse_jacobian,
            return_q_opp_rank4=True,
            direct_delta=direct_delta,
            skip_q_pub_head=skip_q_pub_head,
        )
    return _edit_scorer_head_from_mid_act(
        params,
        cfg,
        sc_mid_act,
        u4=u4,
        emit_regret_head=emit_regret_head,
        fix_qmse_jacobian=fix_qmse_jacobian,
        direct_delta=direct_delta,
        skip_q_pub_head=skip_q_pub_head,
    )
