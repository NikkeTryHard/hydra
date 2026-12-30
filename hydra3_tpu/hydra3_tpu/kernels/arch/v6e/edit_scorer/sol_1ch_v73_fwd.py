from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _fast_sigmoid_tanh,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_common import (
    _G_SUB_SB,
    _K_HALF,
    _R_DESC_HALF,
    _sum8,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_v73_chosen import _make_chosen_sel_8x128
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_v73_common import (
    _build_tpe_with_sg_and_sh37_v73,
    _decode_half_compact_sb_v73,
    _expand_half_with_shared37_into_mboth,
)


def _run_l1_half_fwd_v73(
    tpe_buf,
    mboth_buf,
    h1_buf,
    h1_t_buf,
    aux_out,
    rstd_stage_buf,
    rstd_8_out,
    cf_ref,
    wcf_t_ref,
    *,
    sb_tile: int,
    n_cand_half: int,
    W: int,
    has_v73: bool,
    pre_rmsnorm: bool,
    rms_eps: float,
) -> None:
    """Phase-1 MXU `mboth @ t_b` (+ `cf @ wcf_t`) + optional Pre-RMSNorm + SiLU L1 -> `h1_t`."""
    dot_kw = {"preferred_element_type": jnp.float32}
    inv_w = jnp.float32(1.0 / float(W))
    eps_f32 = jnp.float32(rms_eps)
    for b in range(sb_tile):
        t_b = jnp.concatenate(
            [
                tpe_buf[b * 128 : (b + 1) * 128, 0:W],
                tpe_buf[b * 128 : (b + 1) * 128, W : 2 * W],
            ],
            axis=0,
        )
        r_b = b * 48
        a_b = lax.dot_general(mboth_buf[r_b : r_b + 48, :], t_b, (((1,), (0,)), ((), ())), **dot_kw)
        if has_v73:
            a_b = a_b + lax.dot_general(
                cf_ref[r_b : r_b + 48, :], wcf_t_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            )
        if pre_rmsnorm:
            ss_128 = jnp.zeros((48, 128), dtype=jnp.float32)
            for c in range(0, W, 128):
                ac = a_b[:, c : c + 128]
                ss_128 = ss_128 + ac * ac
            mean_sq = jnp.sum(ss_128, axis=-1, keepdims=True) * inv_w
            rstd_b = lax.rsqrt(mean_sq + eps_f32)
            for c in range(0, W, 128):
                a_hat = a_b[:, c : c + 128] * rstd_b
                sig = _fast_sigmoid_tanh(a_hat)
                h1_buf[r_b : r_b + 48, c : c + 128] = (a_hat * sig).astype(jnp.bfloat16)
                if aux_out is not None:
                    aux_out[r_b : r_b + 48, c : c + 128] = a_hat.astype(jnp.bfloat16)
            if rstd_8_out is not None:
                b_loc = b & 7
                r_loc = b_loc * 48
                rstd_stage_buf[r_loc : r_loc + 48, :] = jnp.broadcast_to(rstd_b, (48, 128))
                if b_loc == 7:
                    c_base = (b - 7) * 48
                    for j0 in (0, 128, 256):
                        rt = jnp.swapaxes(rstd_stage_buf[j0 : j0 + 128, :], 0, 1)
                        rstd_8_out[:, c_base + j0 : c_base + j0 + 128] = rt[0:8, :]
        else:
            for c in range(0, W, 128):
                ac = a_b[:, c : c + 128]
                sig = _fast_sigmoid_tanh(ac)
                h1_buf[r_b : r_b + 48, c : c + 128] = (ac * sig).astype(jnp.bfloat16)
                if aux_out is not None:
                    aux_out[r_b : r_b + 48, c : c + 128] = (sig * (1.0 + ac * (1.0 - sig))).astype(
                        jnp.bfloat16
                    )
    for r0 in range(0, n_cand_half, 128):
        for c0 in range(0, W, 128):
            h1_t_buf[c0 : c0 + 128, r0 : r0 + 128] = jnp.swapaxes(
                h1_buf[r0 : r0 + 128, c0 : c0 + 128], 0, 1
            )


def _run_l2_and_vpu_head_fwd_v73(
    h1_t_buf,
    mid_t_buf,
    wmid_ref,
    bmid_t_ref,
    wout_t_ref,
    out_8xnc_ref,
    *,
    n_cand_half: int,
    W: int,
    fp32_head: bool,
    ch_idx_ref=None,
    chosen_mid_out=None,
    half_off: int = 0,
) -> None:
    """Layer-2 `[W, n_cand_half]` GEMM + fused VPU SiLU + 1-ch `w_out` (+ optional `chosen_mid`)."""
    dot_kw = {"preferred_element_type": jnp.float32}
    want_ch = (ch_idx_ref is not None) and (chosen_mid_out is not None)
    mid_t_buf[...] = lax.dot_general(
        wmid_ref[...], h1_t_buf[...], (((1,), (0,)), ((), ())), **dot_kw
    ).astype(jnp.bfloat16)
    for c0 in range(0, n_cand_half, 128):
        acc_8 = jnp.zeros((8, 128), dtype=jnp.float32)
        g0 = c0 >> 4
        sel_8x128 = (
            _make_chosen_sel_8x128(ch_idx_ref, g0=g0, half_off=half_off) if want_ch else None
        )
        for w128 in range(0, W, 128):
            h2_pair: list[jax.Array] = []
            for sub_w in (0, 64):
                w0 = w128 + sub_w
                v64 = (
                    mid_t_buf[w0 : w0 + 64, c0 : c0 + 128].astype(jnp.float32)
                    + h1_t_buf[w0 : w0 + 64, c0 : c0 + 128].astype(jnp.float32)
                    + bmid_t_ref[w0 : w0 + 64, :]
                )
                sig = _fast_sigmoid_tanh(v64)
                h2_f = v64 * sig
                if not fp32_head:
                    h2_f = h2_f.astype(jnp.bfloat16).astype(jnp.float32)
                acc_8 = acc_8 + _sum8(h2_f * wout_t_ref[w0 : w0 + 64, :])
                if want_ch:
                    h2_pair.append(h2_f.astype(jnp.bfloat16))
            if want_ch:
                assert sel_8x128 is not None
                ch_w128 = lax.dot_general(
                    sel_8x128,
                    jnp.concatenate(h2_pair, axis=0),
                    (((1,), (1,)), ((), ())),
                    **dot_kw,
                ).astype(jnp.bfloat16)
                if half_off == 0:
                    chosen_mid_out[g0 : g0 + 8, w128 : w128 + 128] = ch_w128
                else:
                    chosen_mid_out[g0 : g0 + 8, w128 : w128 + 128] = (
                        chosen_mid_out[g0 : g0 + 8, w128 : w128 + 128].astype(jnp.float32)
                        + ch_w128.astype(jnp.float32)
                    ).astype(jnp.bfloat16)
        out_8xnc_ref[:, c0 : c0 + 128] = acc_8


def _edit_scorer_actor1ch_sol_v73_fwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] bf16
    desc_lo: jax.Array,  # [n_tiles, 4, 8, 128] u32
    desc_hi: jax.Array,  # [n_tiles, 4, 8, 128] u32
    tile_has_hi: jax.Array,  # [n_tiles] i32 (SMEM)
    w_tpe: jax.Array,  # [2*W, W] bf16
    w_sg: jax.Array,  # [2*W or 3*W, W] bf16
    w_mid: jax.Array,  # [W, W] bf16
    b_mid_t: jax.Array,  # [W, 128] f32
    b_scorer_8: jax.Array,  # [8, W] f32
    sh_blk_6x8: jax.Array,  # [6, 8, W] bf16
    w_out_t: jax.Array,  # [W, 128] f32
    *,
    n_sub: int,
    has_v73: bool,
    pre_rmsnorm: bool,
    fp32_head: bool,
    rms_eps: float,
    save_lo_for_bwd: bool,
    cf_lo: jax.Array | None = None,  # [n_tiles, n_cand_half, 16] bf16
    cf_hi: jax.Array | None = None,  # [n_tiles, n_cand_half, 16] bf16
    w_cf_t: jax.Array | None = None,  # [16, W] bf16
    ch_idx_pad: jax.Array | None = None,  # [n_tiles, bg, 128] i32
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    sb_tile = 2 * n_sub
    n_sb, _, W = enc_sb.shape
    n_tiles = n_sb // sb_tile
    bg = n_sub * _G_SUB_SB
    n_cand_half = bg * _K_HALF
    n_tok = sb_tile * 128
    n_sg = sb_tile * 24
    w_sg_rows = 3 * W if has_v73 else 2 * W
    assert w_sg.shape == (w_sg_rows, W), f"w_sg {w_sg.shape} != {(w_sg_rows, W)}"
    if has_v73:
        assert cf_lo is not None and cf_hi is not None and w_cf_t is not None
    emit_chosen = ch_idx_pad is not None
    if emit_chosen:
        assert ch_idx_pad is not None and ch_idx_pad.shape == (n_tiles, bg, 128), (
            f"ch_idx_pad {None if ch_idx_pad is None else ch_idx_pad.shape} != {(n_tiles, bg, 128)}"
        )

    def _kernel(*args):
        pos = 0
        enc_ref = args[pos]
        pos += 1
        dlo_ref = args[pos]
        pos += 1
        dhi_ref = args[pos]
        pos += 1
        has_hi_smem = args[pos]
        pos += 1
        wtpe_ref = args[pos]
        pos += 1
        wsg_ref = args[pos]
        pos += 1
        wmid_ref = args[pos]
        pos += 1
        bmid_t_ref = args[pos]
        pos += 1
        bsc_8_ref = args[pos]
        pos += 1
        sh_blk_ref = args[pos]
        pos += 1
        wout_t_ref = args[pos]
        pos += 1
        if has_v73:
            cf_lo_ref, cf_hi_ref, wcf_t_ref = args[pos], args[pos + 1], args[pos + 2]
            pos += 3
        else:
            cf_lo_ref = cf_hi_ref = wcf_t_ref = None
        if emit_chosen:
            ch_idx_ref = args[pos]
            pos += 1
        else:
            ch_idx_ref = None

        out_lo_ref, out_hi_ref = args[pos], args[pos + 1]
        pos += 2
        if save_lo_for_bwd:
            h1_lo_t_out, aux_lo_out = args[pos], args[pos + 1]
            pos += 2
            if pre_rmsnorm:
                rstd_lo_8_out = args[pos]
                pos += 1
            else:
                rstd_lo_8_out = None
        else:
            h1_lo_t_out = aux_lo_out = rstd_lo_8_out = None
        if emit_chosen:
            chosen_mid_out = args[pos]
            pos += 1
        else:
            chosen_mid_out = None

        tpe_buf, sg_raw_buf, meta_buf, tr_buf, mboth_buf, h1_buf, h1_t_buf, mid_t_buf = args[
            pos : pos + 8
        ]
        pos += 8
        if has_v73:
            hero_tmp_buf = args[pos]
            pos += 1
        else:
            hero_tmp_buf = None
        if save_lo_for_bwd and pre_rmsnorm:
            rstd_stage_buf = args[pos]
            pos += 1
        else:
            rstd_stage_buf = None
        assert pos == len(args)

        _build_tpe_with_sg_and_sh37_v73(
            enc_ref,
            wtpe_ref,
            wsg_ref,
            bsc_8_ref,
            sh_blk_ref,
            tpe_buf,
            sg_raw_buf,
            h1_buf,
            hero_tmp_buf,
            sb_tile=sb_tile,
            W=W,
            has_v73=has_v73,
        )

        # Unconditional K=0..15 half
        _decode_half_compact_sb_v73(dlo_ref, meta_buf, n_cand_half=n_cand_half, has_v73=has_v73)
        _expand_half_with_shared37_into_mboth(
            meta_buf, tr_buf, mboth_buf, n_cand_half=n_cand_half, has_v73=has_v73
        )
        _run_l1_half_fwd_v73(
            tpe_buf,
            mboth_buf,
            h1_buf,
            h1_t_buf,
            aux_lo_out,
            rstd_stage_buf,
            rstd_lo_8_out,
            cf_lo_ref,
            wcf_t_ref,
            sb_tile=sb_tile,
            n_cand_half=n_cand_half,
            W=W,
            has_v73=has_v73,
            pre_rmsnorm=pre_rmsnorm,
            rms_eps=rms_eps,
        )
        if save_lo_for_bwd:
            h1_lo_t_out[...] = h1_t_buf[...]
        _run_l2_and_vpu_head_fwd_v73(
            h1_t_buf,
            mid_t_buf,
            wmid_ref,
            bmid_t_ref,
            wout_t_ref,
            out_lo_ref,
            n_cand_half=n_cand_half,
            W=W,
            fp32_head=fp32_head,
            ch_idx_ref=ch_idx_ref,
            chosen_mid_out=chosen_mid_out,
            half_off=0,
        )

        has_hi = has_hi_smem[pl.program_id(0)]

        @pl.when(has_hi != 0)
        def _do_hi():
            _decode_half_compact_sb_v73(dhi_ref, meta_buf, n_cand_half=n_cand_half, has_v73=has_v73)
            _expand_half_with_shared37_into_mboth(
                meta_buf, tr_buf, mboth_buf, n_cand_half=n_cand_half, has_v73=has_v73
            )
            _run_l1_half_fwd_v73(
                tpe_buf,
                mboth_buf,
                h1_buf,
                h1_t_buf,
                None,
                None,
                None,
                cf_hi_ref,
                wcf_t_ref,
                sb_tile=sb_tile,
                n_cand_half=n_cand_half,
                W=W,
                has_v73=has_v73,
                pre_rmsnorm=pre_rmsnorm,
                rms_eps=rms_eps,
            )
            _run_l2_and_vpu_head_fwd_v73(
                h1_t_buf,
                mid_t_buf,
                wmid_ref,
                bmid_t_ref,
                wout_t_ref,
                out_hi_ref,
                n_cand_half=n_cand_half,
                W=W,
                fp32_head=fp32_head,
                ch_idx_ref=ch_idx_ref,
                chosen_mid_out=chosen_mid_out,
                half_off=16,
            )

        @pl.when(has_hi == 0)
        def _zero_hi():
            out_hi_ref[...] = jnp.zeros((8, n_cand_half), dtype=jnp.float32)

    in_specs: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, _R_DESC_HALF, 128), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 4, _R_DESC_HALF, 128), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((w_sg_rows, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
        pl.BlockSpec((8, W), lambda bi: (0, 0)),
        pl.BlockSpec((6, 8, W), lambda bi: (0, 0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
    ]
    in_args: list[Any] = [
        enc_sb,
        desc_lo,
        desc_hi,
        tile_has_hi,
        w_tpe,
        w_sg,
        w_mid,
        b_mid_t,
        b_scorer_8,
        sh_blk_6x8,
        w_out_t,
    ]
    if has_v73:
        in_specs.extend(
            [
                pl.BlockSpec((None, n_cand_half, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)),
                pl.BlockSpec((None, n_cand_half, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)),
                pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)),
            ]
        )
        in_args.extend([cf_lo, cf_hi, w_cf_t])
    if emit_chosen:
        in_specs.append(pl.BlockSpec((None, bg, 128), lambda bi: (bi, 0, 0)))
        in_args.append(ch_idx_pad)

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
        if pre_rmsnorm:
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, 8, n_cand_half), jnp.float32))
            out_specs.append(pl.BlockSpec((None, 8, n_cand_half), lambda bi: (bi, 0, 0)))
    if emit_chosen:
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, bg, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, bg, W), lambda bi: (bi, 0, 0)))

    h1_rows = max(n_cand_half, 2 * n_sg)
    scratch: list[Any] = [
        pltpu.VMEM((n_tok, 2 * W), jnp.bfloat16),  # tpe_buf
        pltpu.VMEM((n_sg, W), jnp.bfloat16),  # sg_raw_buf
        pltpu.VMEM((2, _R_DESC_HALF, 128), jnp.uint32),  # meta_buf
        pltpu.VMEM((2, 128, 128), jnp.uint32),  # tr_buf
        pltpu.VMEM((n_cand_half, 256), jnp.bfloat16),  # mboth_buf
        pltpu.VMEM((h1_rows, W), jnp.bfloat16),  # h1_buf
        pltpu.VMEM((W, n_cand_half), jnp.bfloat16),  # h1_t_buf
        pltpu.VMEM((W, n_cand_half), jnp.bfloat16),  # mid_t_buf
    ]
    if has_v73:
        scratch.append(pltpu.VMEM((n_sg, W), jnp.bfloat16))  # hero_tmp_buf
    if save_lo_for_bwd and pre_rmsnorm:
        scratch.append(pltpu.VMEM((384, 128), jnp.float32))  # rstd_stage_buf

    ch_sfx = "_ch" if emit_chosen else ""
    k_name = f"hydra_es_sol1ch_v73_fwd_{'trn' if save_lo_for_bwd else 'ro'}_s{n_sub}{ch_sfx}"
    interp_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=k_name,
        out_shape=tuple(out_shapes),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=tuple(scratch),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=92, interpret=interpret
        ),
        interpret=interp_arg,
    )(*in_args)
