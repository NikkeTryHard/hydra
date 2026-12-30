"""Forward Pallas kernel for the v6e 3-game packed stem."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import SEQ_LEN
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu

from .common import (
    PACKED_FEAT_LUT_ROWS,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    _lp_kw,
    _row_valid_mask_64,
)
from .packed_unpack import _load_eg_sb_chunk, _unpack_and_pack_to_sb


def _stem_pack_3g_packed_fwd_pallas(
    tok_tile_in: jax.Array,  # [B_tile_in, 384] uint32
    tok_meta_bf16: jax.Array,  # [B, 5, 128] bf16
    priv_bf16: jax.Array | None,  # [B, 39, k_priv] bf16 or None
    ext_bf16: jax.Array | None,  # [B, 39, k_ext] bf16 or None
    eg_in: jax.Array | None,  # [B_eg_eff, S_eg, W] bf16 or None
    w_pub_t: jax.Array,  # [128, W] bf16
    w_priv_t: jax.Array | None,  # [k_priv, W] bf16 or None
    w_ext_t: jax.Array | None,  # [k_ext, W] bf16 or None
    pos_sb: jax.Array,  # [128, W] bf16
    gam_8: jax.Array,  # [8, W] bf16
    lut_feat_u32: jax.Array,  # [456, 128] u32
    *,
    B: int,
    n_sb: int,
    sb_per_tile: int,
    W: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    S_eg: int,
    eps: float,
    s3_zero_suited_green: bool,
    single_tile_pad24: bool,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Forward Pallas kernel: packed `(tok_tile_u32, tok_meta_bf16)` -> `r0_sb [n_tiles, sb_per_tile, 128, W]`."""
    has_priv = priv_bf16 is not None
    has_ext = ext_bf16 is not None
    has_eg = eg_in is not None
    bg = sb_per_tile * 3
    assert 24 % bg == 0, f"bg={bg} must divide 24"
    tiles_per_24 = 24 // bg
    bg_pad8 = ((bg + 7) // 8) * 8
    n_grp4 = (bg + 3) // 4
    m_tile = sb_per_tile * 128
    n_tiles = n_sb // sb_per_tile
    n_valid_tiles = (B + bg - 1) // bg
    has_tail_tiles = n_tiles > n_valid_tiles
    inv_w = 1.0 / float(W)
    need_b_mask = (B % bg) != 0
    eg_divisible = (not has_eg) or (eg_in.shape[0] >= n_valid_tiles * bg)
    tile_divisible = (tok_tile_in.shape[0] % 24 == 0) and (
        tok_tile_in.shape[0] >= ((n_valid_tiles * bg + 23) // 24) * 24
    )
    disable_bc = (not need_b_mask) and eg_divisible and tile_divisible

    def _kernel(*refs):
        idx = 0
        tile_r = refs[idx]
        idx += 1
        meta_r = refs[idx]
        idx += 1
        priv_r = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        ext_r = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        eg_r = refs[idx] if has_eg else None
        if has_eg:
            idx += 1
        wp_t_r = refs[idx]
        idx += 1
        wpr_t_r = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        wext_t_r = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        pos_r = refs[idx]
        idx += 1
        gam_r = refs[idx]
        idx += 1
        lut_r = refs[idx]
        idx += 1
        r0_out = refs[idx]
        idx += 1
        tok_sb = refs[idx]
        idx += 1
        priv_sb = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        ext_sb = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        pre_buf = refs[idx]
        idx += 1
        s2_tr_buf = refs[idx]
        idx += 1
        feat_buf = refs[idx]
        idx += 1
        tail_bf_buf = refs[idx]
        idx += 1
        rows32_buf = refs[idx]
        idx += 1
        s2_pad_buf = refs[idx]

        pid = pl.program_id(0)

        def _run_valid_tile() -> None:
            _unpack_and_pack_to_sb(
                tile_r,
                meta_r,
                tok_sb,
                priv_r,
                priv_sb,
                ext_r,
                ext_sb,
                s2_tr_buf,
                feat_buf,
                tail_bf_buf,
                rows32_buf,
                s2_pad_buf,
                lut_r,
                pid,
                sb_per_tile=sb_per_tile,
                bg=bg,
                B=B,
                k_pub=k_pub,
                k_priv=k_priv,
                k_ext=k_ext,
                has_priv=has_priv,
                has_ext=has_ext,
                tiles_per_24=tiles_per_24,
                need_b_mask=need_b_mask,
                s3_zero_suited_green=s3_zero_suited_green,
            )

            sp_f32 = lax.dot_general(
                tok_sb[...],
                wp_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if has_priv:
                sp_f32 = sp_f32 + lax.dot_general(
                    priv_sb[...],
                    wpr_t_r[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            if has_ext:
                sp_f32 = sp_f32 + lax.dot_general(
                    ext_sb[...],
                    wext_t_r[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            pre_buf[...] = sp_f32.astype(jnp.bfloat16)

            for sb in range(sb_per_tile):
                g0 = sb * 3
                s0 = sb * 128
                for c0 in range(0, W, 128):
                    eg_c = (
                        _load_eg_sb_chunk(
                            eg_r, g0, c0, pid, bg=bg, B=B, S_eg=S_eg, need_b_mask=need_b_mask
                        )
                        if has_eg
                        else None
                    )
                    for r_off in (0, 64):
                        s_f = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(
                            jnp.float32
                        ) + pos_r[r_off : r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                        if has_eg:
                            assert eg_c is not None
                            s_f = s_f + eg_c[r_off : r_off + 64, :].astype(jnp.float32)
                        pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128] = s_f.astype(
                            jnp.bfloat16
                        )

                for r_off in (0, 64):
                    v_mask_b = _row_valid_mask_64(
                        pid, g0, r_off, bg=bg, B=B, need_b_mask=need_b_mask
                    )
                    sq_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                    for c0 in range(0, W, 128):
                        sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(
                            jnp.float32
                        )
                        sq_acc = sq_acc + sf * sf
                    rstd = jnp.where(
                        v_mask_b,
                        lax.rsqrt(jnp.sum(sq_acc, axis=-1, keepdims=True) * inv_w + eps),
                        jnp.float32(0.0),
                    )
                    for c0 in range(0, W, 128):
                        sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(
                            jnp.float32
                        )
                        gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
                        out_f = jnp.where(v_mask_b, sf * rstd * gh, jnp.float32(0.0))
                        r0_out[sb, r_off : r_off + 64, c0 : c0 + 128] = out_f.astype(jnp.bfloat16)

        if has_tail_tiles:

            @pl.when(pid < n_valid_tiles)
            def _valid_tile():
                _run_valid_tile()

            @pl.when(pid >= n_valid_tiles)
            def _zero_tail_tile():
                z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
                for sb in range(sb_per_tile):
                    for c0 in range(0, W, 128):
                        for r_off in (0, 64):
                            r0_out[sb, r_off : r_off + 64, c0 : c0 + 128] = z64
        else:
            _run_valid_tile()

    b_idx_map = (
        (lambda i: (jnp.minimum(i, n_valid_tiles - 1), 0, 0))
        if has_tail_tiles
        else (lambda i: (i, 0, 0))
    )
    if single_tile_pad24:

        def tile_idx_map(i):
            return (0, 0)
    elif tiles_per_24 > 1:

        def tile_idx_map(i):
            return (
                (jnp.minimum(i, n_valid_tiles - 1) // tiles_per_24, 0)
                if has_tail_tiles
                else (i // tiles_per_24, 0)
            )
    else:

        def tile_idx_map(i):
            return (jnp.minimum(i, n_valid_tiles - 1), 0) if has_tail_tiles else (i, 0)

    in_specs: list[Any] = [
        pl.BlockSpec((24, TOK_TILE_U32_COLS), tile_idx_map),
        pl.BlockSpec((bg, TOK_META_ROWS, 128), b_idx_map),
    ]
    in_args: list[Any] = [tok_tile_in, tok_meta_bf16]
    if has_priv:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_priv), b_idx_map))
        in_args.append(priv_bf16)
    if has_ext:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_ext), b_idx_map))
        in_args.append(ext_bf16)
    if has_eg:
        in_specs.append(pl.BlockSpec((bg, S_eg, W), b_idx_map))
        in_args.append(eg_in)
    in_specs.append(pl.BlockSpec((128, W), lambda i: (0, 0)))
    in_args.append(w_pub_t)
    if has_priv:
        in_specs.append(pl.BlockSpec((k_priv, W), lambda i: (0, 0)))
        in_args.append(w_priv_t)
    if has_ext:
        in_specs.append(pl.BlockSpec((k_ext, W), lambda i: (0, 0)))
        in_args.append(w_ext_t)
    in_specs.append(pl.BlockSpec((128, W), lambda i: (0, 0)))
    in_args.append(pos_sb)
    in_specs.append(pl.BlockSpec((8, W), lambda i: (0, 0)))
    in_args.append(gam_8)
    in_specs.append(pl.BlockSpec((PACKED_FEAT_LUT_ROWS, 128), lambda i: (0, 0)))
    in_args.append(lut_feat_u32)

    scratch_shapes: list[Any] = [pltpu.VMEM((m_tile, 128), jnp.bfloat16)]
    if has_priv:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_priv), jnp.bfloat16))
    if has_ext:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_ext), jnp.bfloat16))
    scratch_shapes.extend(
        [
            pltpu.VMEM((m_tile, W), jnp.bfloat16),
            pltpu.VMEM((128, 128), jnp.uint32),
            pltpu.VMEM((128, 128), jnp.bfloat16),
            pltpu.VMEM((64, 128), jnp.bfloat16),
            pltpu.VMEM((n_grp4 * 128, 128), jnp.bfloat16),
            pltpu.VMEM((bg_pad8, 128), jnp.uint32),
        ]
    )

    dim_sem = ("arbitrary",) if ((not single_tile_pad24) and (tiles_per_24 > 1)) else ("parallel",)
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name="hydra_stem_pack_3g_packed_fwd",
        out_shape=jax.ShapeDtypeStruct((n_tiles, sb_per_tile, 128, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, sb_per_tile, 128, W), lambda i: (i, 0, 0, 0)),
        scratch_shapes=tuple(scratch_shapes),
        compiler_params=make_tpu_compiler_params(
            dim_sem,
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            disable_bounds_checks=disable_bc,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*in_args)
