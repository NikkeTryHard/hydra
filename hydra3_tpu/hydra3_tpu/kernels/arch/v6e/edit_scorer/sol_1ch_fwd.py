from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import _fast_sigmoid_tanh
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_common import (
    _G_SUB_SB,
    _K_HALF,
    _R_DESC_HALF,
    _build_tpe_with_sg_and_sh35,
    _decode_half_compact_sb,
    _expand_half_with_shared35_into_mboth,
    _sum8,
)


def _run_l1_half_fwd(
    tpe_buf,
    mboth_buf,
    h1_buf,
    h1_t_buf,
    dsilu_a_out,
    *,
    sb_tile: int,
    n_cand_half: int,
    W: int,
) -> None:
    """Phase-1 MXU `mboth @ t_b` + SiLU L1 + fast BF16 XLU transpose into `h1_t [W, n_cand_half]`."""
    dot_kw = {"preferred_element_type": jnp.float32}
    for b in range(sb_tile):
        t_b = jnp.concatenate(
            [
                tpe_buf[b * 128 : (b + 1) * 128, 0:W],
                tpe_buf[b * 128 : (b + 1) * 128, W : 2 * W],
            ],
            axis=0,
        )
        a_b = lax.dot_general(
            mboth_buf[b * 48 : (b + 1) * 48, :], t_b, (((1,), (0,)), ((), ())), **dot_kw
        )
        r_b = b * 48
        for c in range(0, W, 128):
            ac = a_b[:, c : c + 128]
            sig = _fast_sigmoid_tanh(ac)
            h1_buf[r_b : r_b + 48, c : c + 128] = (ac * sig).astype(jnp.bfloat16)
            if dsilu_a_out is not None:
                dsilu_a_out[r_b : r_b + 48, c : c + 128] = (sig * (1.0 + ac * (1.0 - sig))).astype(
                    jnp.bfloat16
                )
    for r0 in range(0, n_cand_half, 128):
        for c0 in range(0, W, 128):
            h1_t_buf[c0 : c0 + 128, r0 : r0 + 128] = jnp.swapaxes(
                h1_buf[r0 : r0 + 128, c0 : c0 + 128], 0, 1
            )


def _run_l2_and_vpu_head_fwd(
    h1_t_buf,
    mid_t_buf,
    wmid_ref,
    bmid_t_ref,
    wout_t_ref,
    out_8xnc_ref,
    *,
    n_cand_half: int,
    W: int,
) -> None:
    """Layer-2 `[W, n_cand_half]` GEMM + fused VPU SiLU + 1-ch `w_out` dot (zero `h2` VMEM)."""
    dot_kw = {"preferred_element_type": jnp.float32}
    mid_t_buf[...] = lax.dot_general(
        wmid_ref[...], h1_t_buf[...], (((1,), (0,)), ((), ())), **dot_kw
    ).astype(jnp.bfloat16)
    for c0 in range(0, n_cand_half, 128):
        acc_8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for w0 in range(0, W, 64):
            v64 = (
                mid_t_buf[w0 : w0 + 64, c0 : c0 + 128].astype(jnp.float32)
                + h1_t_buf[w0 : w0 + 64, c0 : c0 + 128].astype(jnp.float32)
                + bmid_t_ref[w0 : w0 + 64, :]
            )
            sig = _fast_sigmoid_tanh(v64)
            h2_bf = (v64 * sig).astype(jnp.bfloat16).astype(jnp.float32)
            acc_8 = acc_8 + _sum8(h2_bf * wout_t_ref[w0 : w0 + 64, :])
        out_8xnc_ref[:, c0 : c0 + 128] = acc_8


def _edit_scorer_actor1ch_sol_fwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] bf16
    desc_lo: jax.Array,  # [n_tiles, 4, 8, 128] u32
    desc_hi: jax.Array,  # [n_tiles, 4, 8, 128] u32
    tile_has_hi: jax.Array,  # [n_tiles] i32 (SMEM)
    w_tpe: jax.Array,  # [2*W, W] bf16
    w_sg: jax.Array,  # [2*W, W] bf16
    w_mid: jax.Array,  # [W, W] bf16
    b_mid_t: jax.Array,  # [W, 128] f32
    sh_blk_6x8: jax.Array,  # [6, 8, W] bf16
    w_out_t: jax.Array,  # [W, 128] f32 (BF16-quantized w_out broadcast to [W, 128])
    *,
    n_sub: int,
    save_lo_for_bwd: bool,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    sb_tile = 2 * n_sub
    n_sb, _, W = enc_sb.shape
    n_tiles = n_sb // sb_tile
    n_cand_half = n_sub * _G_SUB_SB * _K_HALF
    n_tok = sb_tile * 128
    n_sg = sb_tile * 24

    def _kernel(*args):
        (
            enc_ref,
            dlo_ref,
            dhi_ref,
            has_hi_smem,
            wtpe_ref,
            wsg_ref,
            wmid_ref,
            bmid_t_ref,
            sh_blk_ref,
            wout_t_ref,
        ) = args[0:10]
        pos = 10
        out_lo_ref, out_hi_ref = args[pos], args[pos + 1]
        pos += 2
        if save_lo_for_bwd:
            h1_lo_t_out, dsilu_lo_out = args[pos], args[pos + 1]
            pos += 2
        else:
            h1_lo_t_out = dsilu_lo_out = None
        tpe_buf, sg_raw_buf, meta_buf, tr_buf, mboth_buf, h1_buf, h1_t_buf, mid_t_buf = args[
            pos : pos + 8
        ]
        assert pos + 8 == len(args)

        _build_tpe_with_sg_and_sh35(
            enc_ref,
            wtpe_ref,
            wsg_ref,
            sh_blk_ref,
            tpe_buf,
            sg_raw_buf,
            h1_buf,
            sb_tile=sb_tile,
            W=W,
        )

        # Unconditional K=0..15 half (12 XLUs at n_sub=8, 6 XLUs at n_sub=4)
        _decode_half_compact_sb(dlo_ref, meta_buf, n_cand_half=n_cand_half)
        _expand_half_with_shared35_into_mboth(meta_buf, tr_buf, mboth_buf, n_cand_half=n_cand_half)
        _run_l1_half_fwd(
            tpe_buf,
            mboth_buf,
            h1_buf,
            h1_t_buf,
            dsilu_lo_out,
            sb_tile=sb_tile,
            n_cand_half=n_cand_half,
            W=W,
        )
        if save_lo_for_bwd:
            h1_lo_t_out[...] = h1_t_buf[...]
        _run_l2_and_vpu_head_fwd(
            h1_t_buf,
            mid_t_buf,
            wmid_ref,
            bmid_t_ref,
            wout_t_ref,
            out_lo_ref,
            n_cand_half=n_cand_half,
            W=W,
        )

        has_hi = has_hi_smem[pl.program_id(0)]

        @pl.when(has_hi != 0)
        def _do_hi():
            _decode_half_compact_sb(dhi_ref, meta_buf, n_cand_half=n_cand_half)
            _expand_half_with_shared35_into_mboth(
                meta_buf, tr_buf, mboth_buf, n_cand_half=n_cand_half
            )
            _run_l1_half_fwd(
                tpe_buf,
                mboth_buf,
                h1_buf,
                h1_t_buf,
                None,
                sb_tile=sb_tile,
                n_cand_half=n_cand_half,
                W=W,
            )
            _run_l2_and_vpu_head_fwd(
                h1_t_buf,
                mid_t_buf,
                wmid_ref,
                bmid_t_ref,
                wout_t_ref,
                out_hi_ref,
                n_cand_half=n_cand_half,
                W=W,
            )

        @pl.when(has_hi == 0)
        def _zero_hi():
            out_hi_ref[...] = jnp.zeros((8, n_cand_half), dtype=jnp.float32)

    in_specs = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, _R_DESC_HALF, 128), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 4, _R_DESC_HALF, 128), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
        pl.BlockSpec((6, 8, W), lambda bi: (0, 0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
    ]
    out_shapes: list[Any] = [
        jax.ShapeDtypeStruct((n_tiles, 8, n_cand_half), jnp.float32),
        jax.ShapeDtypeStruct((n_tiles, 8, n_cand_half), jnp.float32),
    ]
    out_specs: list[Any] = [
        pl.BlockSpec((None, 8, n_cand_half), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 8, n_cand_half), lambda bi: (bi, 0, 0)),
    ]
    if save_lo_for_bwd:
        out_shapes.extend(
            [
                jax.ShapeDtypeStruct((n_tiles, W, n_cand_half), jnp.bfloat16),
                jax.ShapeDtypeStruct((n_tiles, n_cand_half, W), jnp.bfloat16),
            ]
        )
        out_specs.extend(
            [
                pl.BlockSpec((None, W, n_cand_half), lambda bi: (bi, 0, 0)),
                pl.BlockSpec((None, n_cand_half, W), lambda bi: (bi, 0, 0)),
            ]
        )
    # `h1_buf` must also hold `2 * n_sg` rows during `_build_tpe_with_sg_and_sh35` (768 == 2*384).
    h1_rows = max(n_cand_half, 2 * n_sg)
    scratch = (
        pltpu.VMEM((n_tok, 2 * W), jnp.bfloat16),  # tpe_buf
        pltpu.VMEM((n_sg, W), jnp.bfloat16),  # sg_raw_buf
        pltpu.VMEM((2, _R_DESC_HALF, 128), jnp.uint32),  # meta_buf
        pltpu.VMEM((2, 128, 128), jnp.uint32),  # tr_buf
        pltpu.VMEM((n_cand_half, 256), jnp.bfloat16),  # mboth_buf
        pltpu.VMEM((h1_rows, W), jnp.bfloat16),  # h1_buf
        pltpu.VMEM((W, n_cand_half), jnp.bfloat16),  # h1_t_buf
        pltpu.VMEM((W, n_cand_half), jnp.bfloat16),  # mid_t_buf
    )
    k_name = f"hydra_es_sol1ch_fwd_{'trn' if save_lo_for_bwd else 'ro'}_s{n_sub}"
    interp_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=k_name,
        out_shape=tuple(out_shapes),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(("arbitrary",), interpret=interpret),
        interpret=interp_arg,
    )(
        enc_sb,
        desc_lo,
        desc_hi,
        tile_has_hi,
        w_tpe,
        w_sg,
        w_mid,
        b_mid_t,
        sh_blk_6x8,
        w_out_t,
    )
