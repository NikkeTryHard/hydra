from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _HEAD_CH_PAD,
    _choose_r_step_64,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.decode_sb import (
    _decode_chosen_compact_sb,
    _expand_chosen_subblock_sb,
    _transpose_chosen_meta_row,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_all_k import _silu_l2_fwd_all_64


def _edit_scorer_chosen_sb_fwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] mat_dtype (ZERO outer reshape/pad/slice/concat!)
    desc_w4: jax.Array,  # [n_tiles, 4, 8, 128] u32
    w_tp: jax.Array,
    w_te: jax.Array,
    w_seat: jax.Array,
    w_glob: jax.Array,
    w_mid: jax.Array,
    b_mid_8: jax.Array,  # [8, W] f32
    shared_128: jax.Array,  # [128, W] mat_dtype
    w_head_8: jax.Array,  # [8, W] mat_dtype
    *,
    n_sub: int,
    fp32_matmul: bool = False,
    interpret: bool = False,
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, m_ch, 16] mat_dtype (v7.3)
    w_hero: jax.Array | None = None,  # [W, W] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
) -> jax.Array:
    n_sb, s_sb, W = enc_sb.shape
    sb_tile = 2 * n_sub
    assert s_sb == 128 and (n_sb % sb_tile == 0), (
        f"enc_sb {enc_sb.shape} incompatible with sb_tile={sb_tile}"
    )
    has_v73 = cand_feat_pad is not None
    n_tiles = n_sb // sb_tile
    m_ch = n_sub * 8
    m_pad128 = ((m_ch + 127) // 128) * 128
    r_step = _choose_r_step_64(m_ch)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    w_tp = w_tp.astype(mat_dtype)
    w_te = w_te.astype(mat_dtype)
    w_seat = w_seat.astype(mat_dtype)
    w_glob = w_glob.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_128 = shared_128.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert w_hero is not None and w_cf_t is not None
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_hero = w_hero.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _fwd_kernel(*refs):
        idx = 0
        enc_ref = refs[idx]
        idx += 1
        desc_ref = refs[idx]
        idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wtp_ref = refs[idx]
        idx += 1
        wte_ref = refs[idx]
        idx += 1
        wseat_ref = refs[idx]
        idx += 1
        wglob_ref = refs[idx]
        idx += 1
        whero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1
        out_ref = refs[idx]
        idx += 1
        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        wsh_buf = refs[idx]
        idx += 1
        mask4_buf = refs[idx]
        idx += 1
        tpri_buf = refs[idx]
        idx += 1
        ted01_buf = refs[idx]
        idx += 1
        ssrc_buf = refs[idx]
        idx += 1
        glob_buf = refs[idx]
        idx += 1
        hero_buf = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        h1_buf = refs[idx]
        idx += 1
        h2_buf = refs[idx]
        idx += 1
        psh_buf = refs[idx]

        _decode_chosen_compact_sb(desc_ref, meta_buf, has_v73=has_v73)
        _transpose_chosen_meta_row(meta_buf, tr_buf, 0)

        # 1. Python-unrolled unified [40 or 48, 256] @ [256, W] gather of pri, ed0, ed1, seat, glob (+ hero)!
        for s in range(n_sub):
            if s == 16:
                _transpose_chosen_meta_row(meta_buf, tr_buf, 1)
            r0 = s * 8
            m_gather = _expand_chosen_subblock_sb(
                tr_buf, (s & 15) * 8, wsh_buf, mask4_buf, r0, mat_dtype=mat_dtype, has_v73=has_v73
            )
            enc_s = enc_ref[2 * s : 2 * s + 2, :, :].reshape(256, W)
            t_g = lax.dot_general(m_gather, enc_s, (((1,), (0,)), ((), ())), **dot_kw).astype(
                mat_dtype
            )
            tpri_buf[r0 : r0 + 8, :] = t_g[0:8, :]
            ted01_buf[r0 : r0 + 8, :] = t_g[8:16, :]
            ted01_buf[m_ch + r0 : m_ch + r0 + 8, :] = t_g[16:24, :]
            ssrc_buf[r0 : r0 + 8, :] = t_g[24:32, :]
            glob_buf[r0 : r0 + 8, :] = t_g[32:40, :]
            if has_v73:
                hero_buf[r0 : r0 + 8, :] = t_g[40:48, :]

        # 2. Compact [M_ch, W] / [2*M_ch, W] projections (exact BF16 rounding parity with model.py!)
        tpri_buf[...] = lax.dot_general(
            tpri_buf[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ted01_buf[...] = lax.dot_general(
            ted01_buf[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ssrc_buf[...] = lax.dot_general(
            ssrc_buf[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        h1_buf[...] = lax.dot_general(
            glob_buf[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        p_sh_acc = lax.dot_general(wsh_buf[...], sh_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
        if has_v73:
            hero_buf[...] = lax.dot_general(
                hero_buf[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            p_sh_acc = p_sh_acc + lax.dot_general(
                cf_ref[...], wcf_t_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            )
        psh_buf[...] = p_sh_acc

        # 3. Zero-spill (r_step <= 64, 128) Sum terms + Layer-1 SiLU
        for r in range(0, m_ch, r_step):
            for c in range(0, W, 128):
                a_c = (
                    h1_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    + tpri_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[0, r : r + r_step, :]
                    + ted01_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[1, r : r + r_step, :]
                    + ted01_buf[m_ch + r : m_ch + r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[2, r : r + r_step, :]
                    + ssrc_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[3, r : r + r_step, :]
                    + psh_buf[r : r + r_step, c : c + 128]
                )
                if has_v73:
                    a_c = a_c + hero_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                h1_buf[r : r + r_step, c : c + 128] = jax.nn.silu(a_c).astype(mat_dtype)

        # 4. Layer-2 pre-act residual INSIDE SiLU + pure mat_dtype Head Projection
        tpri_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if m_pad128 > m_ch:
            h2_buf[m_ch:m_pad128, :] = jnp.zeros((m_pad128 - m_ch, W), dtype=mat_dtype)
        _silu_l2_fwd_all_64(
            tpri_buf, h1_buf, bmid_ref, h2_buf, N=m_ch, W=W, mat_dtype=mat_dtype, r_step=r_step
        )

        whead_v = whead_ref[...].astype(mat_dtype)
        out_ref[...] = lax.dot_general(whead_v, h2_buf[...], (((1,), (1,)), ((), ())), **dot_kw)

    in_specs: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, 8, 128), lambda bi: (bi, 0, 0, 0)),
    ]
    in_args: list[Any] = [enc_sb, desc_w4]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, m_ch, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.append(cand_feat_pad)
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_tp, w_te, w_seat, w_glob])
    if has_v73:
        in_specs.append(pl.BlockSpec((W, W), lambda bi: (0, 0)))
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.extend([w_hero, w_cf_t])
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_128, w_head_8])

    scratch_list: list[Any] = [
        pltpu.VMEM((4, 8, 128), jnp.uint32),
        pltpu.VMEM((4, 128, 128), jnp.uint32),
        pltpu.VMEM((m_ch, 128), mat_dtype),
        pltpu.VMEM((4, m_ch, 128), jnp.float32),
        pltpu.VMEM((m_ch, W), mat_dtype),
        pltpu.VMEM((2 * m_ch, W), mat_dtype),
        pltpu.VMEM((m_ch, W), mat_dtype),
        pltpu.VMEM((m_ch, W), mat_dtype),
    ]
    if has_v73:
        scratch_list.append(pltpu.VMEM((m_ch, W), mat_dtype))  # hero_buf
    scratch_list.extend(
        [
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((m_pad128, W), mat_dtype),
            pltpu.VMEM((m_ch, W), jnp.float32),
        ]
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((n_tiles, _HEAD_CH_PAD, m_pad128), jnp.float32),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, _HEAD_CH_PAD, m_pad128), lambda bi: (bi, 0, 0)),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=92, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_chosen_sb_vmem_fwd",
    )(*in_args)
