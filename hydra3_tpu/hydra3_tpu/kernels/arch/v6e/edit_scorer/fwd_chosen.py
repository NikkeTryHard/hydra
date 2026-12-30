from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _G_SUB,
    _HEAD_CH_PAD,
    _SB_PER_TILE_CH,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.decode import _decode_chunk_2d
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_all_k import _silu_l2_fwd_all_64


def _build_chosen_selectors(
    desc_ref,  # VMEM [4, 128, 128] u32
    m3_buf,  # VMEM [16, 32, 256] mat_dtype (stacked [M_pri_8; M_ed0_8; M_ed1_8; zeros_8])
    msrc_buf,  # VMEM [2, 64, 256] mat_dtype (2 halves x 56 games -> 224<=256 seats)
    wsh_buf,  # VMEM [128, 128] mat_dtype
    mask4_buf,  # VMEM [4, 128, 128] f32 (valid masks: 0=pri, 1=ed0, 2=ed1, 3=src)
    *,
    mat_dtype: Any,
    include_chi_geom: bool = False,
) -> None:
    """Decode 112 chosen actions into `m3_buf`, `msrc_buf`, `wsh_buf`, `mask4_buf` (<= 16 VREGs)."""
    g_loc8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    cols256_8 = lax.broadcasted_iota(jnp.int32, (8, 256), 1)
    z8_256 = jnp.zeros((8, 256), dtype=mat_dtype)

    def _sb_body(s, _):
        r0 = s * 8
        w0 = desc_ref[0, pl.ds(r0, 8), :]
        w1 = desc_ref[1, pl.ds(r0, 8), :]
        w2 = desc_ref[2, pl.ds(r0, 8), :]
        w3 = desc_ref[3, pl.ds(r0, 8), :]
        m_sh8, pri_c, ed0_c, ed1_c, src_rel, m_pri, m_ed0, m_ed1 = _decode_chunk_2d(
            w0,
            w1,
            w2,
            w3,
            g_loc8,
            include_seat_glob_in_msh=False,
            mat_dtype=mat_dtype,
            include_chi_geom=include_chi_geom,
        )
        wsh_buf[pl.ds(r0, 8), :] = m_sh8
        mask4_buf[0, pl.ds(r0, 8), :] = m_pri.astype(jnp.float32)
        mask4_buf[1, pl.ds(r0, 8), :] = m_ed0.astype(jnp.float32)
        mask4_buf[2, pl.ds(r0, 8), :] = m_ed1.astype(jnp.float32)
        mask4_buf[3, pl.ds(r0, 8), :] = (src_rel >= 0).astype(jnp.float32)

        mp8 = (cols256_8 == jnp.concatenate([pri_c, pri_c], axis=1)).astype(mat_dtype)
        me0 = (cols256_8 == jnp.concatenate([ed0_c, ed0_c], axis=1)).astype(mat_dtype)
        me1 = (cols256_8 == jnp.concatenate([ed1_c, ed1_c], axis=1)).astype(mat_dtype)
        m3_buf[s, :, :] = jnp.concatenate([mp8, me0, me1, z8_256], axis=0)

        # Seat selector in half h = s // 8, sub-slot q = s % 8 (each sub-slot owns 7*4 = 28 seats!)
        h = lax.shift_right_logical(s.astype(jnp.uint32), jnp.uint32(3)).astype(jnp.int32)
        q = s - h * 8
        src_abs = jnp.where(src_rel >= 0, q * (_G_SUB * 4) + src_rel, -1)
        ms8 = (cols256_8 == jnp.concatenate([src_abs, src_abs], axis=1)).astype(mat_dtype)
        msrc_buf[h, pl.ds(q * 8, 8), :] = ms8

    lax.fori_loop(0, _SB_PER_TILE_CH, _sb_body, None)


def _edit_scorer_chosen_fwd_pallas(
    tiles_pad: jax.Array,  # [n_tiles, 16, 256, W] mat_dtype
    seats_pad: jax.Array,  # [n_tiles, 2, 256, W] mat_dtype
    glob_pad: jax.Array,  # [n_tiles, 128, W] mat_dtype
    desc_w4: jax.Array,  # [n_tiles, 4, 128, 128] u32
    w_tp: jax.Array,  # [W, W] mat_dtype
    w_te: jax.Array,  # [W, W] mat_dtype
    w_seat: jax.Array,  # [W, W] mat_dtype
    w_glob: jax.Array,  # [W, W] mat_dtype
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_128: jax.Array,  # [128, W] mat_dtype
    w_head_8: jax.Array,  # [8, W] mat_dtype
    *,
    fp32_matmul: bool = False,
    interpret: bool = False,
    hero_pad: jax.Array | None = None,  # [n_tiles, 128, W] mat_dtype (v7.3)
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, 128, 16] mat_dtype (v7.3)
    w_hero: jax.Array | None = None,  # [W, W] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
) -> jax.Array:
    n_tiles, _, _, W = tiles_pad.shape
    has_v73 = hero_pad is not None
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    # Defensive mat_dtype enforcement: zero mixed F32 x BF16 tpu.matmul!
    w_tp = w_tp.astype(mat_dtype)
    w_te = w_te.astype(mat_dtype)
    w_seat = w_seat.astype(mat_dtype)
    w_glob = w_glob.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_128 = shared_128.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert cand_feat_pad is not None and w_hero is not None and w_cf_t is not None
        hero_pad = hero_pad.astype(mat_dtype)
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_hero = w_hero.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _fwd_kernel(*refs):
        idx = 0
        tiles_ref = refs[idx]
        idx += 1
        seats_ref = refs[idx]
        idx += 1
        glob_ref = refs[idx]
        idx += 1
        hero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        desc_ref = refs[idx]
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
        m3_buf = refs[idx]
        idx += 1
        msrc_buf = refs[idx]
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
        h1_buf = refs[idx]
        idx += 1
        psh_buf = refs[idx]

        _build_chosen_selectors(
            desc_ref,
            m3_buf,
            msrc_buf,
            wsh_buf,
            mask4_buf,
            mat_dtype=mat_dtype,
            include_chi_geom=has_v73,
        )

        # 1. Gather ONLY chosen tiles via ONE [32, 256] @ [256, W] MXU matmul per 7-game sub-block!
        def _gather_sb(s, _):
            r0 = s * 8
            t32 = lax.dot_general(
                m3_buf[s, :, :], tiles_ref[s, :, :], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)  # [32, W]
            tpri_buf[pl.ds(r0, 8), :] = t32[0:8, :]
            ted01_buf[pl.ds(r0, 8), :] = t32[8:16, :]
            ted01_buf[pl.ds(128 + r0, 8), :] = t32[16:24, :]

        lax.fori_loop(0, _SB_PER_TILE_CH, _gather_sb, None)

        # 2. Gather chosen seats via TWO [64, 256] @ [256, W] MXU matmuls!
        ssrc_buf[0:64, :] = lax.dot_general(
            msrc_buf[0, :, :], seats_ref[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ssrc_buf[64:128, :] = lax.dot_general(
            msrc_buf[1, :, :], seats_ref[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        # 3. Compact [128, W] / [256, W] projections (exact BF16 rounding match to model.py!)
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
            glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        p_sh_acc = lax.dot_general(
            wsh_buf[...], sh_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        )  # [128, W] f32
        if has_v73:
            p_hero = (
                lax.dot_general(hero_ref[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw)
                .astype(mat_dtype)
                .astype(jnp.float32)
            )
            p_cf = lax.dot_general(cf_ref[...], wcf_t_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
            p_sh_acc = p_sh_acc + p_hero + p_cf
        psh_buf[...] = p_sh_acc

        # 4. Zero-spill (64, 128) Sum terms + Layer-1 SiLU (<= 20 VREGs!)
        for r in range(0, 128, 64):
            for c in range(0, W, 128):
                a_c = (
                    h1_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    + tpri_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[0, r : r + 64, :]
                    + ted01_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[1, r : r + 64, :]
                    + ted01_buf[128 + r : 192 + r, c : c + 128].astype(jnp.float32)
                    * mask4_buf[2, r : r + 64, :]
                    + ssrc_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[3, r : r + 64, :]
                    + psh_buf[r : r + 64, c : c + 128]
                )
                h1_buf[r : r + 64, c : c + 128] = jax.nn.silu(a_c).astype(mat_dtype)

        # 5. Layer-2 pre-act residual INSIDE SiLU (zero-spill (64, 128)!) + pure mat_dtype Head Projection
        tpri_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _silu_l2_fwd_all_64(tpri_buf, h1_buf, bmid_ref, ssrc_buf, N=128, W=W, mat_dtype=mat_dtype)

        whead_v = whead_ref[...].astype(mat_dtype)
        out_ref[...] = lax.dot_general(whead_v, ssrc_buf[...], (((1,), (1,)), ((), ())), **dot_kw)

    in_specs: list[Any] = [
        pl.BlockSpec((None, _SB_PER_TILE_CH, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 2, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
    ]
    in_args: list[Any] = [tiles_pad, seats_pad, glob_pad]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)))
        in_specs.append(pl.BlockSpec((None, 128, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.extend([hero_pad, cand_feat_pad])
    in_specs.extend(
        [
            pl.BlockSpec((None, 4, 128, 128), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([desc_w4, w_tp, w_te, w_seat, w_glob])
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

    scratch = (
        pltpu.VMEM((_SB_PER_TILE_CH, 32, 256), mat_dtype),  # m3_buf (0.25 MiB)
        pltpu.VMEM((2, 64, 256), mat_dtype),  # msrc_buf (0.06 MiB)
        pltpu.VMEM((128, 128), mat_dtype),  # wsh_buf (0.03 MiB)
        pltpu.VMEM((4, 128, 128), jnp.float32),  # mask4_buf (0.25 MiB)
        pltpu.VMEM((128, W), mat_dtype),  # tpri_buf (0.09 MiB, reused for mid)
        pltpu.VMEM((256, W), mat_dtype),  # ted01_buf (0.19 MiB)
        pltpu.VMEM((128, W), mat_dtype),  # ssrc_buf (0.09 MiB, reused for h2)
        pltpu.VMEM((128, W), mat_dtype),  # h1_buf (0.09 MiB)
        pltpu.VMEM((128, W), jnp.float32),  # psh_buf (0.19 MiB)
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((n_tiles, _HEAD_CH_PAD, 128), jnp.float32),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, _HEAD_CH_PAD, 128), lambda bi: (bi, 0, 0)),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=92, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_chosen_vmem_fwd",
    )(*in_args)
