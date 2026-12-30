"""Kernel 1A (Wave-8.5C / S4 v7.3 SOL): Fused VMEM Split-Stem + Event-GRU Add + RMSNorm + 3-Game SB Pack.

Reads `tok_pub_bf16 [B, 39, 128]` (or legacy `[B, 39, 112]`), optional `priv_extra_bf16 [B, 39, 16]`,
optional `tokens_ext_bf16 [B, 39, 16]` (Stage S4 v7.3 zero-init split-stem `stem.w_ext [W, 16]`), and
optional `eg_proj_40 [B_pad, 40, W]` (or `[B, 39, W]`) directly from HBM into VMEM without any outer
HBM slice/pad/concat copies, executes the exact Hydra3 Stem GEMM (Pure-NT BF16 MXU at
full `m_tile = 512` for `B >= 12`), adds `stem.pos_emb` + `eg_proj`, applies BF16 RMSNorm,
and emits 3-game packed `r0_sb [n_sb, 128, W]` BF16 (`117` real rows + `11` zero rows per
superblock, padded to `align_sb`) directly for zero-copy ingestion by `backbone_vert_train`
and `rollout_mega_6l`.

Custom VJP Backward (`hydra_stem_pack_3g_bwd`):
- Reads `d_r0_sb [n_sb, 128, W]` directly (ZERO unpack copy).
- Recomputes `stem_spatial` and `stem_pre` in VMEM (saves 67 MB Fwd HBM write and 67 MB peak
  HBM activation memory at `B = 2048`).
- Computes exact FP32 RMSNorm backward + `d_pos_emb` + `d_gamma` (in `(64, 128)` VREG-safe
  chunks, peak <= 22 VREGs, zero spills) + `d_eg_proj_40 [B_pad, 40, W]` with row 39 zeroed
  directly inside VMEM (eliminating `pad.32.dout_ref.13` / `40<->39` slice copies).
- Computes `d_w_stem` (`d_w_pub`, plus `d_w_priv` for PrivQ and `d_w_ext` for v7.3 Split-Stem)
  strictly via pure BF16 x BF16 -> FP32 MXU matmuls (zero mixed F32 x BF16 6-pass emulated
  matmuls) and flushes all FP32 weight gradients via overlapped `make_async_copy` DMAs
  (`SemaphoreType.DMA((N,))`).
- Explicit VMEM budget <= 5.184 MiB logical / 6.258 MiB physical inside `vmem_limit_mib=92`,
  `0` `scf.for`, `0` `late_unroll`, `0` `transpose_lhs_hint = true`.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...config import SEQ_LEN, V72ModelConfig
from .. import make_tpu_compiler_params, pl, pltpu


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


def _sum8(v64: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU balanced 3-deep tree sum `(64, 128) -> (8, 128)` with zero 3D reshapes."""
    return ((v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _row_valid_mask_64(
    pid, g0: int, r_off: int, *, bg: int, B: int, need_b_mask: bool
) -> jax.Array:
    """Build `(64, 1)` boolean validity mask for rows `r_off..r_off+63` using pure `tpu.iota`."""
    r_i = jnp.arange(64, dtype=jnp.int32)[:, None] + r_off
    r_ok = r_i < 117
    if need_b_mask:
        r_g = (r_i >= 39).astype(jnp.int32) + (r_i >= 78).astype(jnp.int32)
        r_ok = r_ok & ((pid * bg + g0 + r_g) < B)
    return r_ok


def _pack_tokens_to_sb(
    tok_r,
    tok_sb,
    priv_r,
    priv_sb,
    ext_r,
    ext_sb,
    pid,
    *,
    sb_per_tile: int,
    bg: int,
    B: int,
    K_tok: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    has_priv: bool,
    has_ext: bool,
    need_b_mask: bool,
) -> None:
    """Pack `bg = 3 * sb_per_tile` games `[bg, 39, K]` (+ optional priv/ext splits) into `[m_tile, K]` SBs."""
    mask_k_pad = K_tok > k_pub
    k_mask = (jnp.arange(K_tok, dtype=jnp.int32)[None, :] < k_pub) if mask_k_pad else None
    z_tok_g = jnp.zeros((SEQ_LEN, K_tok), dtype=jnp.bfloat16)
    z11_tok = jnp.zeros((11, K_tok), dtype=jnp.bfloat16)
    z_priv_g = jnp.zeros((SEQ_LEN, k_priv), dtype=jnp.bfloat16) if has_priv else None
    z11_priv = jnp.zeros((11, k_priv), dtype=jnp.bfloat16) if has_priv else None
    z_ext_g = jnp.zeros((SEQ_LEN, k_ext), dtype=jnp.bfloat16) if has_ext else None
    z11_ext = jnp.zeros((11, k_ext), dtype=jnp.bfloat16) if has_ext else None

    for sb in range(sb_per_tile):
        g0 = sb * 3
        s0 = sb * 128
        parts_t = []
        for go in range(3):
            gi = g0 + go
            tg = tok_r[gi, :, :]
            if mask_k_pad:
                tg = jnp.where(k_mask, tg, jnp.bfloat16(0.0))
            if need_b_mask:
                tg = jnp.where((pid * bg + gi) < B, tg, z_tok_g)
            parts_t.append(tg)
        parts_t.append(z11_tok)
        tok_sb[s0 : s0 + 128, :] = jnp.concatenate(parts_t, axis=0)

        if has_priv:
            parts_p = []
            for go in range(3):
                gi = g0 + go
                pg = priv_r[gi, :, :]
                if need_b_mask:
                    pg = jnp.where((pid * bg + gi) < B, pg, z_priv_g)
                parts_p.append(pg)
            parts_p.append(z11_priv)
            priv_sb[s0 : s0 + 128, :] = jnp.concatenate(parts_p, axis=0)

        if has_ext:
            parts_e = []
            for go in range(3):
                gi = g0 + go
                eg = ext_r[gi, :, :]
                if need_b_mask:
                    eg = jnp.where((pid * bg + gi) < B, eg, z_ext_g)
                parts_e.append(eg)
            parts_e.append(z11_ext)
            ext_sb[s0 : s0 + 128, :] = jnp.concatenate(parts_e, axis=0)


def _load_eg_sb_chunk(
    eg_r, g0: int, c0: int, pid, *, bg: int, B: int, S_eg: int, need_b_mask: bool
) -> jax.Array:
    """Pack 3 games of `eg_r [bg, S_eg, W]` for one 128-lane chunk `c0..c0+127` into `[128, 128]` BF16."""
    z_eg_g = jnp.zeros((SEQ_LEN, 128), dtype=jnp.bfloat16)
    z11_128 = jnp.zeros((11, 128), dtype=jnp.bfloat16)
    parts = []
    for go in range(3):
        gi = g0 + go
        eg_full = eg_r[gi, :, c0 : c0 + 128]
        eg_g = eg_full[0:SEQ_LEN, :] if S_eg > SEQ_LEN else eg_full
        if need_b_mask:
            eg_g = jnp.where((pid * bg + gi) < B, eg_g, z_eg_g)
        parts.append(eg_g)
    parts.append(z11_128)
    return jnp.concatenate(parts, axis=0)


def _stem_pack_3g_fwd_pallas(
    tok_bf16: jax.Array,  # [B, 39, K_tok] bf16
    priv_bf16: jax.Array | None,  # [B, 39, k_priv] bf16 or None
    ext_bf16: jax.Array | None,  # [B, 39, k_ext] bf16 or None
    eg_in: jax.Array | None,  # [B_eg_eff, S_eg, W] bf16 or None
    w_pub_t: jax.Array,  # [K_tok, W] bf16
    w_priv_t: jax.Array | None,  # [k_priv, W] bf16 or None
    w_ext_t: jax.Array | None,  # [k_ext, W] bf16 or None
    pos_sb: jax.Array,  # [128, W] bf16
    gam_8: jax.Array,  # [8, W] bf16
    *,
    B: int,
    n_sb: int,
    sb_per_tile: int,
    W: int,
    K_tok: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    S_eg: int,
    eps: float,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Forward Pallas kernel: `[B, 39, K] (+ priv + ext + eg40) -> r0_sb [n_tiles, sb_per_tile, 128, W]` bf16."""
    has_priv = priv_bf16 is not None
    has_ext = ext_bf16 is not None
    has_eg = eg_in is not None
    bg = sb_per_tile * 3
    m_tile = sb_per_tile * 128
    n_tiles = n_sb // sb_per_tile
    n_valid_tiles = (B + bg - 1) // bg
    has_tail_tiles = n_tiles > n_valid_tiles
    inv_w = 1.0 / float(W)
    need_b_mask = (B % bg) != 0
    eg_divisible = (not has_eg) or (eg_in.shape[0] >= n_valid_tiles * bg)
    disable_bc = (not need_b_mask) and eg_divisible

    def _kernel(*refs):
        idx = 0
        tok_r = refs[idx]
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

        pid = pl.program_id(0)

        def _run_valid_tile() -> None:
            # 1. Pack 3-game SBs into VMEM [m_tile, K_tok] (+ optional priv/ext splits)
            _pack_tokens_to_sb(
                tok_r,
                tok_sb,
                priv_r,
                priv_sb,
                ext_r,
                ext_sb,
                pid,
                sb_per_tile=sb_per_tile,
                bg=bg,
                B=B,
                K_tok=K_tok,
                k_pub=k_pub,
                k_priv=k_priv,
                k_ext=k_ext,
                has_priv=has_priv,
                has_ext=has_ext,
                need_b_mask=need_b_mask,
            )

            # 2. Full m_tile Pure-NT BF16 MXU Stem GEMM (matches model.py bit-exact!)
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

            # 3. Fused pos_emb + eg_proj + BF16 stem_pre + RMSNorm in VREG-safe (64, 128) chunks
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
    in_specs: list[Any] = [pl.BlockSpec((bg, SEQ_LEN, K_tok), b_idx_map)]
    in_args: list[Any] = [tok_bf16]
    if has_priv:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_priv), b_idx_map))
        in_args.append(priv_bf16)
    if has_ext:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_ext), b_idx_map))
        in_args.append(ext_bf16)
    if has_eg:
        in_specs.append(pl.BlockSpec((bg, S_eg, W), b_idx_map))
        in_args.append(eg_in)
    in_specs.append(pl.BlockSpec((K_tok, W), lambda i: (0, 0)))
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

    scratch_shapes: list[Any] = [pltpu.VMEM((m_tile, K_tok), jnp.bfloat16)]
    if has_priv:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_priv), jnp.bfloat16))
    if has_ext:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_ext), jnp.bfloat16))
    scratch_shapes.append(pltpu.VMEM((m_tile, W), jnp.bfloat16))

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name="hydra_stem_pack_3g_fwd",
        out_shape=jax.ShapeDtypeStruct((n_tiles, sb_per_tile, 128, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, sb_per_tile, 128, W), lambda i: (i, 0, 0, 0)),
        scratch_shapes=tuple(scratch_shapes),
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            disable_bounds_checks=disable_bc,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*in_args)


def _stem_pack_3g_bwd_pallas(
    tok_bf16: jax.Array,  # [B, 39, K_tok] bf16
    priv_bf16: jax.Array | None,  # [B, 39, k_priv] bf16 or None
    ext_bf16: jax.Array | None,  # [B, 39, k_ext] bf16 or None
    eg_in: jax.Array | None,  # [B_eg_eff, S_eg, W] bf16 or None
    d_r0_tiled: jax.Array,  # [n_tiles, sb_per_tile, 128, W] bf16
    w_pub_t: jax.Array,  # [K_tok, W] bf16
    w_priv_t: jax.Array | None,  # [k_priv, W] bf16 or None
    w_ext_t: jax.Array | None,  # [k_ext, W] bf16 or None
    pos_sb: jax.Array,  # [128, W] bf16
    gam_8: jax.Array,  # [8, W] bf16
    *,
    B: int,
    B_eg_eff: int,
    n_sb: int,
    sb_per_tile: int,
    W: int,
    K_tok: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    S_eg: int,
    eps: float,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Backward Pallas kernel: pure BF16 MXU dW_stem (+ dW_priv + dW_ext) + FP32 d_pos/d_gamma + d_eg_40."""
    has_priv = priv_bf16 is not None
    has_ext = ext_bf16 is not None
    has_eg = eg_in is not None
    bg = sb_per_tile * 3
    m_tile = sb_per_tile * 128
    n_valid_tiles = (B + bg - 1) // bg
    assert n_sb // sb_per_tile >= n_valid_tiles
    inv_w = 1.0 / float(W)
    need_b_mask = (B % bg) != 0
    eg_divisible = (not has_eg) or (B_eg_eff >= n_valid_tiles * bg)
    disable_bc = (not need_b_mask) and eg_divisible
    n_dw_outs = 3 + int(has_priv) + int(has_ext)  # dw_pub, [dw_priv], [dw_ext], dpos_sb, dgam_8

    def _bwd_kernel(*refs):
        idx = 0
        tok_r = refs[idx]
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
        dr0_r = refs[idx]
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

        d_eg_out = refs[idx] if has_eg else None
        if has_eg:
            idx += 1
        dw_pub_out = refs[idx]
        idx += 1
        dw_priv_out = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        dw_ext_out = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        dpos_sb_out = refs[idx]
        idx += 1
        dgam_8_out = refs[idx]
        idx += 1

        dw_pub_acc = refs[idx]
        idx += 1
        dw_priv_acc = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        dw_ext_acc = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        dpos_sb_acc = refs[idx]
        idx += 1
        dgam_8_acc = refs[idx]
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
        dpre_buf = refs[idx]
        idx += 1
        dma_sems = refs[idx]

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dw_pub_acc[...] = jnp.zeros((W, K_tok), dtype=jnp.float32)
            if has_priv:
                dw_priv_acc[...] = jnp.zeros((W, k_priv), dtype=jnp.float32)
            if has_ext:
                dw_ext_acc[...] = jnp.zeros((W, k_ext), dtype=jnp.float32)
            dpos_sb_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dgam_8_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)

        # 1. Pack 3-game SBs into VMEM [m_tile, K_tok] (+ optional priv/ext splits)
        _pack_tokens_to_sb(
            tok_r,
            tok_sb,
            priv_r,
            priv_sb,
            ext_r,
            ext_sb,
            pid,
            sb_per_tile=sb_per_tile,
            bg=bg,
            B=B,
            K_tok=K_tok,
            k_pub=k_pub,
            k_priv=k_priv,
            k_ext=k_ext,
            has_priv=has_priv,
            has_ext=has_ext,
            need_b_mask=need_b_mask,
        )

        # 2. Remat stem_spatial in ONE full-m_tile Pure-NT BF16 MXU GEMM (+ priv/ext splits)
        sp_f32 = lax.dot_general(
            tok_sb[...], wp_t_r[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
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

        z1_128 = jnp.zeros((1, 128), dtype=jnp.bfloat16)

        # 3. Per-SB remat stem_pre + RMSNorm Bwd + d_pos_emb + d_gamma + direct d_eg_proj_40 write
        for sb in range(sb_per_tile):
            g0 = sb * 3
            s0 = sb * 128

            # 3a. Recompute stem_pre BF16 for this SB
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
                        s_f = s_f + eg_c[r_off : r_off + 64, :].astype(jnp.float32)
                    pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128] = s_f.astype(jnp.bfloat16)

            # 3b. RMSNorm Bwd in VREG-safe (64, 128) chunks (peak <= 20 VREGs, zero spills!)
            for r_off in (0, 64):
                v_mask_b = _row_valid_mask_64(pid, g0, r_off, bg=bg, B=B, need_b_mask=need_b_mask)
                sq_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for c0 in range(0, W, 128):
                    sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    sq_acc = sq_acc + sf * sf
                rstd = lax.rsqrt(jnp.sum(sq_acc, axis=-1, keepdims=True) * inv_w + eps)

                dot_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for c0 in range(0, W, 128):
                    sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    xu = sf * rstd
                    dy = jnp.where(
                        v_mask_b,
                        dr0_r[sb, r_off : r_off + 64, c0 : c0 + 128].astype(jnp.float32),
                        jnp.float32(0.0),
                    )
                    p = dy * xu
                    dgam_8_acc[:, c0 : c0 + 128] = dgam_8_acc[:, c0 : c0 + 128] + _sum8(p)
                    gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
                    dot_acc = dot_acc + p * gh
                dot = jnp.sum(dot_acc, axis=-1, keepdims=True) * inv_w

                for c0 in range(0, W, 128):
                    sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    xu = sf * rstd
                    dy = jnp.where(
                        v_mask_b,
                        dr0_r[sb, r_off : r_off + 64, c0 : c0 + 128].astype(jnp.float32),
                        jnp.float32(0.0),
                    )
                    gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
                    d_pre = jnp.where(v_mask_b, (dy * gh - xu * dot) * rstd, jnp.float32(0.0))
                    dpos_sb_acc[r_off : r_off + 64, c0 : c0 + 128] = (
                        dpos_sb_acc[r_off : r_off + 64, c0 : c0 + 128] + d_pre
                    )
                    dpre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128] = d_pre.astype(
                        jnp.bfloat16
                    )

            # 3c. Direct VMEM unpack of d_eg_proj_40 with row 39 zeroed (ZERO pad.32.dout_ref.13!)
            if has_eg:
                for c0 in range(0, W, 128):
                    v_128 = dpre_buf[
                        s0 : s0 + 128, c0 : c0 + 128
                    ]  # aligned (128, 128) bf16 = 8 VREGs
                    if S_eg == 40:
                        d_eg_out[g0, :, c0 : c0 + 128] = jnp.concatenate(
                            [v_128[0:39, :], z1_128], axis=0
                        )
                        d_eg_out[g0 + 1, :, c0 : c0 + 128] = jnp.concatenate(
                            [v_128[39:78, :], z1_128], axis=0
                        )
                        d_eg_out[g0 + 2, :, c0 : c0 + 128] = jnp.concatenate(
                            [v_128[78:117, :], z1_128], axis=0
                        )
                    else:
                        d_eg_out[g0, :, c0 : c0 + 128] = v_128[0:39, :]
                        d_eg_out[g0 + 1, :, c0 : c0 + 128] = v_128[39:78, :]
                        d_eg_out[g0 + 2, :, c0 : c0 + 128] = v_128[78:117, :]

        # 4. Pure BF16 x BF16 -> FP32 MXU d_w_stem accumulation (ZERO mixed F32 x BF16 matmuls!)
        dw_pub_acc[...] = dw_pub_acc[...] + lax.dot_general(
            dpre_buf[...], tok_sb[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        if has_priv:
            dw_priv_acc[...] = dw_priv_acc[...] + lax.dot_general(
                dpre_buf[...],
                priv_sb[...],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        if has_ext:
            dw_ext_acc[...] = dw_ext_acc[...] + lax.dot_general(
                dpre_buf[...],
                ext_sb[...],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        @pl.when(pid == n_valid_tiles - 1)
        def _flush():
            pairs = [(dw_pub_acc, dw_pub_out)]
            if has_priv:
                pairs.append((dw_priv_acc, dw_priv_out))
            if has_ext:
                pairs.append((dw_ext_acc, dw_ext_out))
            pairs.append((dpos_sb_acc, dpos_sb_out))
            pairs.append((dgam_8_acc, dgam_8_out))
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[i])
                for i, (src_r, dst_r) in enumerate(pairs)
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    in_specs: list[Any] = [pl.BlockSpec((bg, SEQ_LEN, K_tok), lambda i: (i, 0, 0))]
    in_args: list[Any] = [tok_bf16]
    if has_priv:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_priv), lambda i: (i, 0, 0)))
        in_args.append(priv_bf16)
    if has_ext:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_ext), lambda i: (i, 0, 0)))
        in_args.append(ext_bf16)
    if has_eg:
        in_specs.append(pl.BlockSpec((bg, S_eg, W), lambda i: (i, 0, 0)))
        in_args.append(eg_in)
    in_specs.append(pl.BlockSpec((None, sb_per_tile, 128, W), lambda i: (i, 0, 0, 0)))
    in_args.append(d_r0_tiled)
    in_specs.append(pl.BlockSpec((K_tok, W), lambda i: (0, 0)))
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

    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if has_eg:
        out_shapes.append(jax.ShapeDtypeStruct((B_eg_eff, S_eg, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((bg, S_eg, W), lambda i: (i, 0, 0)))
    out_shapes.append(jax.ShapeDtypeStruct((W, K_tok), jnp.float32))
    out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    if has_priv:
        out_shapes.append(jax.ShapeDtypeStruct((W, k_priv), jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    if has_ext:
        out_shapes.append(jax.ShapeDtypeStruct((W, k_ext), jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    out_shapes.append(jax.ShapeDtypeStruct((128, W), jnp.float32))
    out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    out_shapes.append(jax.ShapeDtypeStruct((8, W), jnp.float32))
    out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    scratch_shapes: list[Any] = [pltpu.VMEM((W, K_tok), jnp.float32)]
    if has_priv:
        scratch_shapes.append(pltpu.VMEM((W, k_priv), jnp.float32))
    if has_ext:
        scratch_shapes.append(pltpu.VMEM((W, k_ext), jnp.float32))
    scratch_shapes.extend(
        [
            pltpu.VMEM((128, W), jnp.float32),
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((m_tile, K_tok), jnp.bfloat16),
        ]
    )
    if has_priv:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_priv), jnp.bfloat16))
    if has_ext:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_ext), jnp.bfloat16))
    scratch_shapes.extend(
        [
            pltpu.VMEM((m_tile, W), jnp.bfloat16),
            pltpu.VMEM((m_tile, W), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((n_dw_outs,)),
        ]
    )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_stem_pack_3g_bwd",
        out_shape=tuple(out_shapes),
        grid=(n_valid_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=tuple(scratch_shapes),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            disable_bounds_checks=disable_bc,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*in_args)


def _prep_stem_weights_and_tables(
    stem_w: jax.Array,
    w_ext: jax.Array | None,
    pos_emb: jax.Array,
    gamma: jax.Array,
    *,
    K_tok: int,
    k_pub: int,
    has_priv: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array, jax.Array]:
    """Prepare tiny VMEM-ready stem weights/pos/gamma tables ONCE per call (<= 220 KiB total)."""
    W = stem_w.shape[0]
    w_pub_t = jnp.swapaxes(stem_w[:, :k_pub].astype(jnp.bfloat16), 0, 1)  # [k_pub, W]
    if K_tok > k_pub:
        w_pub_t = jnp.pad(w_pub_t, ((0, K_tok - k_pub), (0, 0)), constant_values=jnp.bfloat16(0.0))
    w_priv_t = jnp.swapaxes(stem_w[:, k_pub:].astype(jnp.bfloat16), 0, 1) if has_priv else None
    w_ext_t = jnp.swapaxes(w_ext.astype(jnp.bfloat16), 0, 1) if w_ext is not None else None
    pos_bf = pos_emb.astype(jnp.bfloat16)  # [39, W]
    pos_sb = jnp.concatenate(
        [pos_bf, pos_bf, pos_bf, jnp.zeros((11, W), dtype=jnp.bfloat16)], axis=0
    )  # [128, W] bf16
    gam_8 = jnp.broadcast_to(gamma.astype(jnp.bfloat16)[None, :], (8, W))  # [8, W] bf16
    return w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8


@partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11, 12, 13, 14, 15, 16))
def _stem_pack_3g_op(
    stem_w: jax.Array,
    pos_emb: jax.Array,
    gamma: jax.Array,
    eg_proj_40: jax.Array | None,
    w_ext: jax.Array | None,
    tok_u16: jax.Array,
    priv_u16: jax.Array | None,
    ext_u16: jax.Array | None,
    n_sb: int,
    sb_per_tile: int,
    W: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    eps: float,
    interpret: bool,
    lp_scheduler: bool | None,
) -> jax.Array:
    B, _, K_tok = tok_u16.shape
    has_priv = priv_u16 is not None
    has_ext = (ext_u16 is not None) and (w_ext is not None)
    has_eg = eg_proj_40 is not None
    tok_bf16 = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    bg = sb_per_tile * 3
    b_valid_pad = ((B + bg - 1) // bg) * bg
    if has_eg:
        S_eg = eg_proj_40.shape[1]
        eg_bf = eg_proj_40 if eg_proj_40.dtype == jnp.bfloat16 else eg_proj_40.astype(jnp.bfloat16)
        eg_in = eg_bf[:b_valid_pad] if eg_bf.shape[0] > b_valid_pad else eg_bf
    else:
        S_eg = 0
        eg_in = None

    w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8 = _prep_stem_weights_and_tables(
        stem_w,
        w_ext if has_ext else None,
        pos_emb,
        gamma,
        K_tok=K_tok,
        k_pub=k_pub,
        has_priv=has_priv,
    )
    r0_tiled = _stem_pack_3g_fwd_pallas(
        tok_bf16,
        priv_bf16,
        ext_bf16,
        eg_in,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        B=B,
        n_sb=n_sb,
        sb_per_tile=sb_per_tile,
        W=W,
        K_tok=K_tok,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        S_eg=S_eg,
        eps=eps,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    return r0_tiled.reshape(n_sb, 128, W)


def _stem_pack_3g_fwd(
    stem_w,
    pos_emb,
    gamma,
    eg_proj_40,
    w_ext,
    tok_u16,
    priv_u16,
    ext_u16,
    n_sb,
    sb_per_tile,
    W,
    k_pub,
    k_priv,
    k_ext,
    eps,
    interpret,
    lp_scheduler,
):
    B, _, K_tok = tok_u16.shape
    has_priv = priv_u16 is not None
    has_ext = (ext_u16 is not None) and (w_ext is not None)
    has_eg = eg_proj_40 is not None
    tok_bf16 = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    bg = sb_per_tile * 3
    b_valid_pad = ((B + bg - 1) // bg) * bg
    if has_eg:
        B_eg_orig, S_eg, _ = eg_proj_40.shape
        eg_bf = eg_proj_40 if eg_proj_40.dtype == jnp.bfloat16 else eg_proj_40.astype(jnp.bfloat16)
        eg_in = eg_bf[:b_valid_pad] if B_eg_orig > b_valid_pad else eg_bf
        dt_eg = jnp.empty((0,), dtype=eg_proj_40.dtype)
    else:
        B_eg_orig = 0
        S_eg = 0
        eg_in = None
        dt_eg = None

    w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8 = _prep_stem_weights_and_tables(
        stem_w,
        w_ext if has_ext else None,
        pos_emb,
        gamma,
        K_tok=K_tok,
        k_pub=k_pub,
        has_priv=has_priv,
    )
    r0_tiled = _stem_pack_3g_fwd_pallas(
        tok_bf16,
        priv_bf16,
        ext_bf16,
        eg_in,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        B=B,
        n_sb=n_sb,
        sb_per_tile=sb_per_tile,
        W=W,
        K_tok=K_tok,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        S_eg=S_eg,
        eps=eps,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    dt_w = jnp.empty((0,), dtype=stem_w.dtype)
    dt_pos = jnp.empty((0,), dtype=pos_emb.dtype)
    dt_gam = jnp.empty((0,), dtype=gamma.dtype)
    dt_wext = jnp.empty((0,), dtype=w_ext.dtype) if has_ext else None
    res = (
        tok_u16,
        priv_u16,
        ext_u16 if has_ext else None,
        eg_in,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        dt_w,
        dt_pos,
        dt_gam,
        dt_eg,
        dt_wext,
        B_eg_orig,
        S_eg,
    )
    return r0_tiled.reshape(n_sb, 128, W), res


def _stem_pack_3g_bwd(
    n_sb, sb_per_tile, W, k_pub, k_priv, k_ext, eps, interpret, lp_scheduler, res, d_r0_sb
):
    (
        tok_u16,
        priv_u16,
        ext_u16,
        eg_in,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        dt_w,
        dt_pos,
        dt_gam,
        dt_eg,
        dt_wext,
        B_eg_orig,
        S_eg,
    ) = res
    B, _, K_tok = tok_u16.shape
    has_priv = priv_u16 is not None
    has_ext = ext_u16 is not None
    has_eg = eg_in is not None
    n_tiles = n_sb // sb_per_tile
    B_eg_eff = eg_in.shape[0] if has_eg else 0

    tok_bf16 = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    d_r0_bf = d_r0_sb if d_r0_sb.dtype == jnp.bfloat16 else d_r0_sb.astype(jnp.bfloat16)
    d_r0_tiled = d_r0_bf.reshape(n_tiles, sb_per_tile, 128, W)

    outs = _stem_pack_3g_bwd_pallas(
        tok_bf16,
        priv_bf16,
        ext_bf16,
        eg_in,
        d_r0_tiled,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        B=B,
        B_eg_eff=B_eg_eff,
        n_sb=n_sb,
        sb_per_tile=sb_per_tile,
        W=W,
        K_tok=K_tok,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        S_eg=S_eg,
        eps=eps,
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

    dw_pub = dw_pub_raw[:, :k_pub] if K_tok > k_pub else dw_pub_raw
    if has_priv:
        d_stem_w = jnp.concatenate([dw_pub, dw_priv_raw], axis=1).astype(dt_w.dtype)
    else:
        d_stem_w = dw_pub.astype(dt_w.dtype)
    d_w_ext = dw_ext_raw.astype(dt_wext.dtype) if (has_ext and dt_wext is not None) else None
    d_pos_emb = (dpos_sb[0:39, :] + dpos_sb[39:78, :] + dpos_sb[78:117, :]).astype(dt_pos.dtype)
    d_gamma = jnp.sum(dgam_8, axis=0).astype(dt_gam.dtype)

    if has_eg:
        d_eg_out = d_eg_raw if d_eg_raw.dtype == dt_eg.dtype else d_eg_raw.astype(dt_eg.dtype)
        if B_eg_orig > B_eg_eff:
            d_eg_out = jnp.pad(
                d_eg_out,
                ((0, B_eg_orig - B_eg_eff), (0, 0), (0, 0)),
                constant_values=jnp.zeros((), dtype=dt_eg.dtype),
            )
    else:
        d_eg_out = None

    return (d_stem_w, d_pos_emb, d_gamma, d_eg_out, d_w_ext, None, None, None)


_stem_pack_3g_op.defvjp(_stem_pack_3g_fwd, _stem_pack_3g_bwd)


def _as_u16_tokens(x: jax.Array) -> jax.Array:
    """Zero-copy view of BF16/U16 tokens as `uint16` for zero-cost `custom_vjp` non-diff boundary."""
    if x.dtype == jnp.uint16:
        return x
    bf = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
    return lax.bitcast_convert_type(bf, jnp.uint16)


def stem_pack_3g_vmem(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array,  # [B, 39, 128] (or [B, 39, 144] concat) bf16/u16
    eg_proj_40: jax.Array | None = None,  # [B_pad, 40, W] bf16 (or [B, 39, W] bf16)
    *,
    tokens_priv_extra_bf16: jax.Array | None = None,  # [B, 39, 16] bf16/u16 or None
    tokens_ext_bf16: jax.Array | None = None,  # [B, 39, 16] bf16/u16 or None (v7.3 split-stem)
    align_sb: int | None = None,  # default: 8 if B >= 24 else (4 if B >= 12 else 2)
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, int, int]:
    """Fused VMEM Split-Stem + Event-GRU Add + RMSNorm + 3-game SB Pack -> `(r0_sb [n_sb, 128, W], n_sb, B)`."""
    B, S, K_tok = tokens_bf16.shape
    assert S == SEQ_LEN, f"Expected S={SEQ_LEN}, got {S}"
    W = cfg.width
    assert W % 128 == 0, f"Width W={W} must be divisible by 128"
    stem_w = params["stem.w"]
    pos_emb = params["stem.pos_emb"]
    gamma = params["stem.gamma"]
    assert stem_w.shape[0] == W and pos_emb.shape == (SEQ_LEN, W) and gamma.shape == (W,)

    if tokens_priv_extra_bf16 is not None:
        assert tokens_priv_extra_bf16.shape[0] == B and tokens_priv_extra_bf16.shape[1] == SEQ_LEN
        k_priv = tokens_priv_extra_bf16.shape[2]
        k_pub = stem_w.shape[1] - k_priv
        assert K_tok >= k_pub, f"tokens_bf16 K={K_tok} < k_pub={k_pub}"
        priv_u16 = _as_u16_tokens(tokens_priv_extra_bf16)
    else:
        k_priv = 0
        k_pub = stem_w.shape[1]
        assert K_tok >= k_pub, f"tokens_bf16 K={K_tok} < k_in={k_pub}"
        priv_u16 = None

    if tokens_ext_bf16 is not None and ("stem.w_ext" in params):
        assert tokens_ext_bf16.shape[0] == B and tokens_ext_bf16.shape[1] == SEQ_LEN
        k_ext = tokens_ext_bf16.shape[2]
        w_ext = params["stem.w_ext"]
        assert w_ext.shape == (W, k_ext), f"stem.w_ext shape {w_ext.shape} != {(W, k_ext)}"
        ext_u16 = _as_u16_tokens(tokens_ext_bf16)
    else:
        k_ext = 0
        w_ext = None
        ext_u16 = None

    if eg_proj_40 is not None:
        assert (
            eg_proj_40.shape[0] >= B
            and eg_proj_40.shape[1] in (SEQ_LEN, 40)
            and eg_proj_40.shape[2] == W
        )

    tok_u16 = _as_u16_tokens(tokens_bf16)
    align_eff = (8 if B >= 24 else (4 if B >= 12 else 2)) if align_sb is None else int(align_sb)
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_eff - 1) // align_eff) * align_eff
    if n_sb % 4 == 0 and n_sb >= 4 and (align_sb is None or align_eff >= 4):
        sb_per_tile = 4
    elif n_sb % 2 == 0 and n_sb >= 2:
        sb_per_tile = 2
    else:
        sb_per_tile = 1

    r0_sb = _stem_pack_3g_op(
        stem_w,
        pos_emb,
        gamma,
        eg_proj_40,
        w_ext,
        tok_u16,
        priv_u16,
        ext_u16,
        n_sb,
        sb_per_tile,
        W,
        k_pub,
        k_priv,
        k_ext,
        float(cfg.rms_eps),
        bool(interpret),
        lp_scheduler,
    )
    return r0_sb, n_sb, B


__all__ = [
    "stem_pack_3g_vmem",
]
