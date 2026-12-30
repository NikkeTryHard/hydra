"""Custom-VJP orchestration, VMEM estimation, and weight preparation for the v6e packed stem kernel."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import SEQ_LEN

from .common import (
    _PACKED_FEAT_LUT_U32_NP,
    _VMEM_TARGET_MIB,
    PACKED_FEAT_LUT_ROWS,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
)
from .packed_bwd import _stem_pack_3g_packed_bwd_pallas
from .packed_fwd import _stem_pack_3g_packed_fwd_pallas


def _phys_bytes(shape: tuple[int, ...], elem_bytes: int) -> int:
    """Exact TPU v6e `(8, 128)` physical VMEM byte size for a buffer shape."""
    if len(shape) == 1:
        return 8 * (((shape[0] + 127) // 128) * 128) * elem_bytes
    lead = 1
    for d in shape[:-2]:
        lead *= d
    r = ((shape[-2] + 7) // 8) * 8
    c = ((shape[-1] + 127) // 128) * 128
    return lead * r * c * elem_bytes


def _log_bytes(shape: tuple[int, ...], elem_bytes: int) -> int:
    n = 1
    for d in shape:
        n *= d
    return n * elem_bytes


def estimate_stem_pack_3g_packed_vmem_mib(
    *,
    W: int,
    bg: int = 24,
    has_eg: bool = True,
    S_eg: int = 40,
    has_priv: bool = False,
    k_priv: int = 16,
    has_ext: bool = False,
    k_ext: int = 16,
    is_bwd: bool = False,
) -> dict[str, float]:
    """Compute exact logical & `(8, 128)`-tiled physical VMEM footprint in MiB (inside 92 MiB)."""
    assert bg % 3 == 0 and bg > 0 and 24 % bg == 0, f"bg must divide 24 and 3, got {bg}"
    sb_per_tile = bg // 3
    m_tile = sb_per_tile * 128
    bg_pad8 = ((bg + 7) // 8) * 8
    n_grp4 = (bg + 3) // 4
    tile_block_rows = 24

    io_specs: list[tuple[tuple[int, ...], int]] = [
        ((tile_block_rows, TOK_TILE_U32_COLS), 4),  # tile_r u32
        ((bg, TOK_META_ROWS, 128), 2),  # meta_r bf16
        ((sb_per_tile, 128, W), 2),  # r0_out (FWD) or dr0_r (BWD) bf16
    ]
    if has_priv:
        io_specs.append(((bg, SEQ_LEN, k_priv), 2))
    if has_ext:
        io_specs.append(((bg, SEQ_LEN, k_ext), 2))
    if has_eg:
        io_specs.append(((bg, S_eg, W), 2))
        if is_bwd:
            io_specs.append(((bg, S_eg, W), 2))

    static_specs: list[tuple[tuple[int, ...], int]] = [
        ((128, W), 2),  # w_pub_t bf16
        ((128, W), 2),  # pos_sb bf16
        ((8, W), 2),  # gam_8 bf16
        ((PACKED_FEAT_LUT_ROWS, 128), 4),  # lut_feat_u32
    ]
    if has_priv:
        static_specs.append(((k_priv, W), 2))
    if has_ext:
        static_specs.append(((k_ext, W), 2))

    scratch_specs: list[tuple[tuple[int, ...], int]] = [
        ((m_tile, 128), 2),  # tok_sb bf16
        ((m_tile, W), 2),  # pre_buf bf16 (in-place d_pre in BWD)
        ((128, 128), 4),  # s2_tr_buf u32 (1x S2 transpose for all bg games)
        ((128, 128), 2),  # feat_buf bf16 (feature-major staging)
        ((64, 128), 2),  # tail_bf_buf bf16 (rows 32..33 for all bg games)
        ((n_grp4 * 128, 128), 2),  # rows32_buf bf16 (rows 0..31 for all bg games)
        ((bg_pad8, 128), 4),  # s2_pad_buf u32 (active bg S2 rows)
    ]
    if has_priv:
        scratch_specs.append(((m_tile, k_priv), 2))
    if has_ext:
        scratch_specs.append(((m_tile, k_ext), 2))
    if is_bwd:
        scratch_specs.extend(
            [
                ((W, 128), 4),
                ((128, W), 4),
                ((8, W), 4),
            ]
        )
        if has_priv:
            scratch_specs.append(((W, k_priv), 4))
        if has_ext:
            scratch_specs.append(((W, k_ext), 4))

    mib = float(1024 * 1024)
    io_phys = 2 * sum(_phys_bytes(sh, eb) for sh, eb in io_specs)
    io_log = 2 * sum(_log_bytes(sh, eb) for sh, eb in io_specs)
    st_phys = sum(_phys_bytes(sh, eb) for sh, eb in static_specs)
    st_log = sum(_log_bytes(sh, eb) for sh, eb in static_specs)
    sc_phys = sum(_phys_bytes(sh, eb) for sh, eb in scratch_specs)
    sc_log = sum(_log_bytes(sh, eb) for sh, eb in scratch_specs)
    tot_phys = (io_phys + st_phys + sc_phys) / mib
    tot_log = (io_log + st_log + sc_log) / mib
    return {
        "io_2x_mib": io_phys / mib,
        "static_1x_mib": st_phys / mib,
        "scratch_1x_mib": sc_phys / mib,
        "total_logical_mib": tot_log,
        "total_physical_mib": tot_phys,
        "total_mib": tot_phys,
    }


def _prep_stem_weights_and_tables(
    stem_w: jax.Array,
    w_ext: jax.Array | None,
    pos_emb: jax.Array,
    gamma: jax.Array,
    *,
    k_pub: int,
    has_priv: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array, jax.Array, jax.Array]:
    """Prepare VMEM-ready stem weights/pos/gamma/feature-major-LUT tables once per call."""
    W = stem_w.shape[0]
    w_pub_t = jnp.swapaxes(stem_w[:, :k_pub].astype(jnp.bfloat16), 0, 1)
    if k_pub < 128:
        w_pub_t = jnp.pad(w_pub_t, ((0, 128 - k_pub), (0, 0)), constant_values=jnp.bfloat16(0.0))
    w_priv_t = jnp.swapaxes(stem_w[:, k_pub:].astype(jnp.bfloat16), 0, 1) if has_priv else None
    w_ext_t = jnp.swapaxes(w_ext.astype(jnp.bfloat16), 0, 1) if w_ext is not None else None
    pos_bf = pos_emb.astype(jnp.bfloat16)
    pos_sb = jnp.concatenate(
        [pos_bf, pos_bf, pos_bf, jnp.zeros((11, W), dtype=jnp.bfloat16)], axis=0
    )
    gam_8 = jnp.broadcast_to(gamma.astype(jnp.bfloat16)[None, :], (8, W))
    lut_feat_u32 = jnp.asarray(_PACKED_FEAT_LUT_U32_NP)
    return w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8, lut_feat_u32


def _select_sb_per_tile(
    *,
    B: int,
    n_sb: int,
    W: int,
    has_eg: bool,
    S_eg: int,
    has_priv: bool,
    k_priv: int,
    has_ext: bool,
    k_ext: int,
    is_bwd: bool,
    bg_override: int | None,
) -> int:
    """Pick `sb_per_tile=8` (`bg=24`) with `sb_per_tile=4` (`bg=12`) VMEM/alignment fallback."""
    if bg_override is not None:
        if bg_override not in (24, 12, 6, 3):
            raise ValueError(f"bg_override must be one of (24, 12, 6, 3), got {bg_override}")
        sb_req = bg_override // 3
        if n_sb % sb_req == 0 and n_sb >= sb_req:
            return sb_req
    if B >= 24 and n_sb % 8 == 0 and n_sb >= 8:
        vmem_24 = estimate_stem_pack_3g_packed_vmem_mib(
            W=W,
            bg=24,
            has_eg=has_eg,
            S_eg=S_eg,
            has_priv=has_priv,
            k_priv=k_priv,
            has_ext=has_ext,
            k_ext=k_ext,
            is_bwd=is_bwd,
        )["total_physical_mib"]
        if vmem_24 <= _VMEM_TARGET_MIB:
            return 8
    if n_sb % 4 == 0 and n_sb >= 4:
        return 4
    if n_sb % 2 == 0 and n_sb >= 2:
        return 2
    return 1


@partial(jax.custom_vjp, nondiff_argnums=(9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19))
def _stem_pack_3g_packed_op(
    stem_w: jax.Array,
    pos_emb: jax.Array,
    gamma: jax.Array,
    eg_proj_40: jax.Array | None,
    w_ext: jax.Array | None,
    tok_tile_u32: jax.Array,
    tok_meta_u16: jax.Array,
    priv_u16: jax.Array | None,
    ext_u16: jax.Array | None,
    n_sb: int,
    sb_fwd: int,
    sb_bwd: int,
    W: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    eps: float,
    s3_zero_suited_green: bool,
    interpret: bool,
    lp_scheduler: bool | None,
) -> jax.Array:
    B = tok_tile_u32.shape[0]
    has_priv = priv_u16 is not None
    has_ext = (ext_u16 is not None) and (w_ext is not None)
    has_eg = eg_proj_40 is not None
    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    bg = sb_fwd * 3
    b_valid_pad = ((B + bg - 1) // bg) * bg
    if has_eg:
        assert eg_proj_40 is not None
        S_eg = eg_proj_40.shape[1]
        eg_bf = eg_proj_40 if eg_proj_40.dtype == jnp.bfloat16 else eg_proj_40.astype(jnp.bfloat16)
        eg_in = eg_bf[:b_valid_pad] if eg_bf.shape[0] > b_valid_pad else eg_bf
    else:
        S_eg = 0
        eg_in = None

    single_tile_pad24 = B < 24
    tok_tile_in = (
        jnp.pad(tok_tile_u32, ((0, 24 - B), (0, 0)), constant_values=jnp.uint32(0))
        if single_tile_pad24
        else tok_tile_u32
    )

    w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8, lut_feat_u32 = _prep_stem_weights_and_tables(
        stem_w,
        w_ext if has_ext else None,
        pos_emb,
        gamma,
        k_pub=k_pub,
        has_priv=has_priv,
    )
    r0_tiled = _stem_pack_3g_packed_fwd_pallas(
        tok_tile_in,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
        eg_in,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        lut_feat_u32,
        B=B,
        n_sb=n_sb,
        sb_per_tile=sb_fwd,
        W=W,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        S_eg=S_eg,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        single_tile_pad24=single_tile_pad24,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    return r0_tiled.reshape(n_sb, 128, W)


def _stem_pack_3g_packed_fwd(
    stem_w,
    pos_emb,
    gamma,
    eg_proj_40,
    w_ext,
    tok_tile_u32,
    tok_meta_u16,
    priv_u16,
    ext_u16,
    n_sb,
    sb_fwd,
    sb_bwd,
    W,
    k_pub,
    k_priv,
    k_ext,
    eps,
    s3_zero_suited_green,
    interpret,
    lp_scheduler,
):
    B = tok_tile_u32.shape[0]
    has_priv = priv_u16 is not None
    has_ext = (ext_u16 is not None) and (w_ext is not None)
    has_eg = eg_proj_40 is not None
    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    bg_fwd = sb_fwd * 3
    bg_bwd = sb_bwd * 3
    b_valid_pad_fwd = ((B + bg_fwd - 1) // bg_fwd) * bg_fwd
    b_valid_pad_bwd = ((B + bg_bwd - 1) // bg_bwd) * bg_bwd
    if has_eg:
        B_eg_orig, S_eg, _ = eg_proj_40.shape
        eg_bf = eg_proj_40 if eg_proj_40.dtype == jnp.bfloat16 else eg_proj_40.astype(jnp.bfloat16)
        eg_in_fwd = eg_bf[:b_valid_pad_fwd] if B_eg_orig > b_valid_pad_fwd else eg_bf
        eg_in_bwd = eg_bf[:b_valid_pad_bwd] if B_eg_orig > b_valid_pad_bwd else eg_bf
        dt_eg = jnp.empty((0,), dtype=eg_proj_40.dtype)
    else:
        B_eg_orig = 0
        S_eg = 0
        eg_in_fwd = None
        eg_in_bwd = None
        dt_eg = None

    single_tile_pad24 = B < 24
    tok_tile_in = (
        jnp.pad(tok_tile_u32, ((0, 24 - B), (0, 0)), constant_values=jnp.uint32(0))
        if single_tile_pad24
        else tok_tile_u32
    )

    w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8, lut_feat_u32 = _prep_stem_weights_and_tables(
        stem_w,
        w_ext if has_ext else None,
        pos_emb,
        gamma,
        k_pub=k_pub,
        has_priv=has_priv,
    )
    r0_tiled = _stem_pack_3g_packed_fwd_pallas(
        tok_tile_in,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
        eg_in_fwd,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        lut_feat_u32,
        B=B,
        n_sb=n_sb,
        sb_per_tile=sb_fwd,
        W=W,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        S_eg=S_eg,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        single_tile_pad24=single_tile_pad24,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    dt_w = jnp.empty((0,), dtype=stem_w.dtype)
    dt_pos = jnp.empty((0,), dtype=pos_emb.dtype)
    dt_gam = jnp.empty((0,), dtype=gamma.dtype)
    dt_wext = jnp.empty((0,), dtype=w_ext.dtype) if has_ext else None
    res = (
        tok_tile_in,
        tok_meta_u16,
        priv_u16,
        ext_u16 if has_ext else None,
        eg_in_bwd,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        lut_feat_u32,
        dt_w,
        dt_pos,
        dt_gam,
        dt_eg,
        dt_wext,
        B,
        B_eg_orig,
        S_eg,
        single_tile_pad24,
    )
    return r0_tiled.reshape(n_sb, 128, W), res


def _stem_pack_3g_packed_bwd(
    n_sb,
    sb_fwd,
    sb_bwd,
    W,
    k_pub,
    k_priv,
    k_ext,
    eps,
    s3_zero_suited_green,
    interpret,
    lp_scheduler,
    res,
    d_r0_sb,
):
    del sb_fwd
    (
        tok_tile_in,
        tok_meta_u16,
        priv_u16,
        ext_u16,
        eg_in_bwd,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        lut_feat_u32,
        dt_w,
        dt_pos,
        dt_gam,
        dt_eg,
        dt_wext,
        B,
        B_eg_orig,
        S_eg,
        single_tile_pad24,
    ) = res
    has_priv = priv_u16 is not None
    has_ext = ext_u16 is not None
    has_eg = eg_in_bwd is not None
    n_tiles = n_sb // sb_bwd
    B_eg_eff = eg_in_bwd.shape[0] if has_eg else 0

    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    d_r0_bf = d_r0_sb if d_r0_sb.dtype == jnp.bfloat16 else d_r0_sb.astype(jnp.bfloat16)
    d_r0_tiled = d_r0_bf.reshape(n_tiles, sb_bwd, 128, W)

    outs = _stem_pack_3g_packed_bwd_pallas(
        tok_tile_in,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
        eg_in_bwd,
        d_r0_tiled,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        lut_feat_u32,
        B=B,
        B_eg_eff=B_eg_eff,
        n_sb=n_sb,
        sb_per_tile=sb_bwd,
        W=W,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        S_eg=S_eg,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        single_tile_pad24=single_tile_pad24,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    o_i = 0
    d_eg_raw = outs[o_i] if has_eg else None
    if has_eg:
        o_i += 1
    dw_pub_raw = outs[o_i]
    o_i += 1
    dw_priv_raw = outs[o_i] if has_priv else None
    if has_priv:
        o_i += 1
    dw_ext_raw = outs[o_i] if has_ext else None
    if has_ext:
        o_i += 1
    dpos_sb = outs[o_i]
    o_i += 1
    dgam_8 = outs[o_i]

    dw_pub = dw_pub_raw[:, :k_pub] if k_pub < 128 else dw_pub_raw
    if has_priv:
        assert dw_priv_raw is not None
        d_stem_w = jnp.concatenate([dw_pub, dw_priv_raw], axis=1).astype(dt_w.dtype)
    else:
        d_stem_w = dw_pub.astype(dt_w.dtype)
    d_w_ext = dw_ext_raw.astype(dt_wext.dtype) if (has_ext and dt_wext is not None) else None
    d_pos_emb = (dpos_sb[0:39, :] + dpos_sb[39:78, :] + dpos_sb[78:117, :]).astype(dt_pos.dtype)
    d_gamma = jnp.sum(dgam_8, axis=0).astype(dt_gam.dtype)

    if has_eg:
        assert d_eg_raw is not None and dt_eg is not None
        d_eg_out = d_eg_raw if d_eg_raw.dtype == dt_eg.dtype else d_eg_raw.astype(dt_eg.dtype)
        if B_eg_orig > B_eg_eff:
            d_eg_out = jnp.pad(
                d_eg_out,
                ((0, B_eg_orig - B_eg_eff), (0, 0), (0, 0)),
                constant_values=jnp.zeros((), dtype=dt_eg.dtype),
            )
    else:
        d_eg_out = None

    return (d_stem_w, d_pos_emb, d_gamma, d_eg_out, d_w_ext, None, None, None, None)


_stem_pack_3g_packed_op.defvjp(_stem_pack_3g_packed_fwd, _stem_pack_3g_packed_bwd)
