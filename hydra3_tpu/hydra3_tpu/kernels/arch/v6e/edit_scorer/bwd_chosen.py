from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _HEAD_CH_PAD,
    _SB_PER_TILE_CH,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_all_k import (
    _silu_l2_bwd_cached_64,
    _silu_l2_fwd_all_64,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_chosen import _build_chosen_selectors


def _edit_scorer_chosen_bwd_pallas(
    tiles_pad: jax.Array,  # [n_tiles, 16, 256, W] mat_dtype
    seats_pad: jax.Array,  # [n_tiles, 2, 256, W] mat_dtype
    glob_pad: jax.Array,  # [n_tiles, 128, W] mat_dtype
    desc_w4: jax.Array,  # [n_tiles, 4, 128, 128] u32
    dy_8x128: jax.Array,  # [n_tiles, 8, 128] f32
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
):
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

    def _bwd_kernel(*refs):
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
        dy_ref = refs[idx]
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

        dtiles_out = refs[idx]
        idx += 1
        dseats_out = refs[idx]
        idx += 1
        dglob_out = refs[idx]
        idx += 1
        dhero_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwtp_out = refs[idx]
        idx += 1
        dwte_out = refs[idx]
        idx += 1
        dwseat_out = refs[idx]
        idx += 1
        dwglob_out = refs[idx]
        idx += 1
        dwhero_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwcf_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_out = refs[idx]
        idx += 1
        dbmid_out = refs[idx]
        idx += 1
        dsh_out = refs[idx]
        idx += 1
        dwhead_out = refs[idx]
        idx += 1

        dwtp_acc = refs[idx]
        idx += 1
        dwte_acc = refs[idx]
        idx += 1
        dwseat_acc = refs[idx]
        idx += 1
        dwglob_acc = refs[idx]
        idx += 1
        dwhero_acc = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwcf_acc = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_acc = refs[idx]
        idx += 1
        dbmid_acc = refs[idx]
        idx += 1
        dsh_acc = refs[idx]
        idx += 1
        dwhead_acc = refs[idx]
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
        a_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]
        idx += 1
        mid_buf = refs[idx]
        idx += 1
        h2_buf = refs[idx]
        idx += 1
        dv_f_buf = refs[idx]
        idx += 1
        dh1_f_buf = refs[idx]
        idx += 1
        dtpri_buf = refs[idx]
        idx += 1
        dted01_buf = refs[idx]

        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            z_ww = jnp.zeros((W, W), dtype=jnp.float32)
            dwtp_acc[...] = z_ww
            dwte_acc[...] = z_ww
            dwseat_acc[...] = z_ww
            dwglob_acc[...] = z_ww
            if has_v73:
                dwhero_acc[...] = z_ww
                dwcf_acc[...] = jnp.zeros((W, _CAND_FEAT_COLS), dtype=jnp.float32)
            dwmid_acc[...] = z_ww
            dbmid_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dsh_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwhead_acc[...] = jnp.zeros((_HEAD_CH_PAD, W), dtype=jnp.float32)

        _build_chosen_selectors(
            desc_ref,
            m3_buf,
            msrc_buf,
            wsh_buf,
            mask4_buf,
            mat_dtype=mat_dtype,
            include_chi_geom=has_v73,
        )

        # 1. Selective VMEM Remat
        def _gather_sb(s, _):
            r0 = s * 8
            t32 = lax.dot_general(
                m3_buf[s, :, :], tiles_ref[s, :, :], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            tpri_buf[pl.ds(r0, 8), :] = t32[0:8, :]
            ted01_buf[pl.ds(r0, 8), :] = t32[8:16, :]
            ted01_buf[pl.ds(128 + r0, 8), :] = t32[16:24, :]

        lax.fori_loop(0, _SB_PER_TILE_CH, _gather_sb, None)

        ssrc_buf[0:64, :] = lax.dot_general(
            msrc_buf[0, :, :], seats_ref[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ssrc_buf[64:128, :] = lax.dot_general(
            msrc_buf[1, :, :], seats_ref[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        # Store projections in temporary dead buffers so Layer-1 (64, 128) SiLU stays <= 20 VREGs!
        mid_buf[...] = lax.dot_general(
            tpri_buf[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dted01_buf[...] = lax.dot_general(
            ted01_buf[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dtpri_buf[...] = lax.dot_general(
            ssrc_buf[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        h2_buf[...] = lax.dot_general(
            glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        p_sh_acc = lax.dot_general(wsh_buf[...], sh_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
        if has_v73:
            p_hero = (
                lax.dot_general(hero_ref[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw)
                .astype(mat_dtype)
                .astype(jnp.float32)
            )
            p_cf = lax.dot_general(cf_ref[...], wcf_t_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
            p_sh_acc = p_sh_acc + p_hero + p_cf
        dv_f_buf[...] = p_sh_acc

        for r in range(0, 128, 64):
            for c in range(0, W, 128):
                a_c = (
                    h2_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    + mid_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[0, r : r + 64, :]
                    + dted01_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[1, r : r + 64, :]
                    + dted01_buf[128 + r : 192 + r, c : c + 128].astype(jnp.float32)
                    * mask4_buf[2, r : r + 64, :]
                    + dtpri_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[3, r : r + 64, :]
                    + dv_f_buf[r : r + 64, c : c + 128]
                )
                sig_a = jax.nn.sigmoid(a_c)
                h1_buf[r : r + 64, c : c + 128] = (a_c * sig_a).astype(mat_dtype)
                # Cache dsilu(a) directly in a_buf -> zero SFU exp/div in Layer-1 Bwd!
                a_buf[r : r + 64, c : c + 128] = sig_a * (1.0 + a_c * (1.0 - sig_a))

        mid_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _silu_l2_fwd_all_64(
            mid_buf,
            h1_buf,
            bmid_ref,
            h2_buf,
            N=128,
            W=W,
            mat_dtype=mat_dtype,
            dsilu_out_ref=dh1_f_buf,
        )

        # 2. Backprop Head (pure mat_dtype whead_v!) & zero-SFU (64, 128) Layer-2 SiLU Bwd
        dy_m = dy_ref[...].astype(mat_dtype)  # [8, 128]
        dwhead_acc[...] = dwhead_acc[...] + lax.dot_general(
            dy_m, h2_buf[...], (((1,), (0,)), ((), ())), **dot_kw
        )
        whead_v = whead_ref[...].astype(mat_dtype)
        dv_f_buf[...] = lax.dot_general(
            dy_m, whead_v, (((0,), (0,)), ((), ())), **dot_kw
        )  # [128, W] f32
        _silu_l2_bwd_cached_64(
            dv_f_buf, dh1_f_buf, h2_buf, dbmid_acc, N=128, W=W, mat_dtype=mat_dtype
        )

        dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
            h2_buf[...], h1_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dh1_f_buf[...] = lax.dot_general(
            h2_buf[...], wmid_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        )  # [128, W] f32

        # 3. Zero-spill, zero-SFU (64, 128) Layer-1 SiLU Bwd -> masked term gradients (<= 20 VREGs!)
        # Buffer mapping: mid_buf=da_m, h2_buf=dp_pri, dted01_buf=dp_ed01, dtpri_buf=dp_src
        for r in range(0, 128, 64):
            for c in range(0, W, 128):
                dh1_c = dh1_f_buf[r : r + 64, c : c + 128] + dv_f_buf[r : r + 64, c : c + 128]
                da_c = dh1_c * a_buf[r : r + 64, c : c + 128]
                mid_buf[r : r + 64, c : c + 128] = da_c.astype(mat_dtype)
                h2_buf[r : r + 64, c : c + 128] = (da_c * mask4_buf[0, r : r + 64, :]).astype(
                    mat_dtype
                )
                dted01_buf[r : r + 64, c : c + 128] = (da_c * mask4_buf[1, r : r + 64, :]).astype(
                    mat_dtype
                )
                dted01_buf[128 + r : 192 + r, c : c + 128] = (
                    da_c * mask4_buf[2, r : r + 64, :]
                ).astype(mat_dtype)
                dtpri_buf[r : r + 64, c : c + 128] = (da_c * mask4_buf[3, r : r + 64, :]).astype(
                    mat_dtype
                )

        # 4. Backprop Projections + Shared Table (+ Hero & cand_feat in v7.3)
        dsh_acc[...] = dsh_acc[...] + lax.dot_general(
            wsh_buf[...], mid_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwtp_acc[...] = dwtp_acc[...] + lax.dot_general(
            h2_buf[...], tpri_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwte_acc[...] = dwte_acc[...] + lax.dot_general(
            dted01_buf[...], ted01_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwseat_acc[...] = dwseat_acc[...] + lax.dot_general(
            dtpri_buf[...], ssrc_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwglob_acc[...] = dwglob_acc[...] + lax.dot_general(
            mid_buf[...], glob_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        if has_v73:
            dwhero_acc[...] = dwhero_acc[...] + lax.dot_general(
                mid_buf[...], hero_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )
            dwcf_acc[...] = dwcf_acc[...] + lax.dot_general(
                mid_buf[...], cf_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )

        # Compute d_ssrc BEFORE overwriting dtpri_buf (which currently holds dp_src!)
        d_ssrc = lax.dot_general(
            dtpri_buf[...], wseat_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dtpri_buf[...] = lax.dot_general(
            h2_buf[...], wtp_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dted01_buf[...] = lax.dot_general(
            dted01_buf[...], wte_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dglob_out[...] = lax.dot_general(
            mid_buf[...], wglob_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if has_v73:
            dhero_out[...] = lax.dot_general(
                mid_buf[...], whero_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        # 5. Zero-HBM-Scatter MXU Scatter-Add back into d_tiles & d_seats!
        z8_w = jnp.zeros((8, W), dtype=mat_dtype)

        def _scatter_sb(s, _):
            r0 = s * 8
            dt32 = jnp.concatenate(
                [
                    dtpri_buf[pl.ds(r0, 8), :],
                    dted01_buf[pl.ds(r0, 8), :],
                    dted01_buf[pl.ds(128 + r0, 8), :],
                    z8_w,
                ],
                axis=0,
            )  # [32, W]
            dtiles_out[s, :, :] = lax.dot_general(
                m3_buf[s, :, :], dt32, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        lax.fori_loop(0, _SB_PER_TILE_CH, _scatter_sb, None)

        dseats_out[0, :, :] = lax.dot_general(
            msrc_buf[0, :, :], d_ssrc[0:64, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dseats_out[1, :, :] = lax.dot_general(
            msrc_buf[1, :, :], d_ssrc[64:128, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtp_out[...] = dwtp_acc[...]
            dwte_out[...] = dwte_acc[...]
            dwseat_out[...] = dwseat_acc[...]
            dwglob_out[...] = dwglob_acc[...]
            if has_v73:
                dwhero_out[...] = dwhero_acc[...]
                dwcf_out[...] = dwcf_acc[...]
            dwmid_out[...] = dwmid_acc[...]
            dbmid_out[...] = dbmid_acc[...]
            dsh_out[...] = dsh_acc[...]
            dwhead_out[...] = dwhead_acc[...]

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
            pl.BlockSpec((None, _HEAD_CH_PAD, 128), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([desc_w4, dy_8x128, w_tp, w_te, w_seat, w_glob])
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

    out_shape_list: list[Any] = [
        jax.ShapeDtypeStruct((n_tiles, _SB_PER_TILE_CH, 256, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, 2, 256, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, 128, W), mat_dtype),
    ]
    out_specs_list: list[Any] = [
        pl.BlockSpec((None, _SB_PER_TILE_CH, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 2, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
    ]
    if has_v73:
        out_shape_list.append(jax.ShapeDtypeStruct((n_tiles, 128, W), mat_dtype))
        out_specs_list.append(pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)))
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    if has_v73:
        out_shape_list.extend(
            [
                jax.ShapeDtypeStruct((W, W), jnp.float32),
                jax.ShapeDtypeStruct((W, _CAND_FEAT_COLS), jnp.float32),
            ]
        )
        out_specs_list.extend(
            [
                pl.BlockSpec((W, W), lambda bi: (0, 0)),
                pl.BlockSpec((W, _CAND_FEAT_COLS), lambda bi: (0, 0)),
            ]
        )
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((_HEAD_CH_PAD, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )

    scratch_list: list[Any] = [
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
    ]
    if has_v73:
        scratch_list.extend(
            [
                pltpu.VMEM((W, W), jnp.float32),  # dwhero_acc
                pltpu.VMEM((W, _CAND_FEAT_COLS), jnp.float32),  # dwcf_acc
            ]
        )
    scratch_list.extend(
        [
            pltpu.VMEM((W, W), jnp.float32),
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((128, W), jnp.float32),
            pltpu.VMEM((_HEAD_CH_PAD, W), jnp.float32),
            pltpu.VMEM((_SB_PER_TILE_CH, 32, 256), mat_dtype),  # m3_buf
            pltpu.VMEM((2, 64, 256), mat_dtype),  # msrc_buf
            pltpu.VMEM((128, 128), mat_dtype),  # wsh_buf
            pltpu.VMEM((4, 128, 128), jnp.float32),  # mask4_buf
            pltpu.VMEM((128, W), mat_dtype),  # tpri_buf
            pltpu.VMEM((256, W), mat_dtype),  # ted01_buf
            pltpu.VMEM((128, W), mat_dtype),  # ssrc_buf
            pltpu.VMEM((128, W), jnp.float32),  # a_buf
            pltpu.VMEM((128, W), mat_dtype),  # h1_buf
            pltpu.VMEM((128, W), mat_dtype),  # mid_buf (-> da_m)
            pltpu.VMEM((128, W), mat_dtype),  # h2_buf (-> dv_m -> dp_pri)
            pltpu.VMEM((128, W), jnp.float32),  # dv_f_buf (p_sh -> dh2 -> dv_f)
            pltpu.VMEM((128, W), jnp.float32),  # dh1_f_buf
            pltpu.VMEM((128, W), mat_dtype),  # dtpri_buf (p_src -> dp_src -> dtpri)
            pltpu.VMEM((256, W), mat_dtype),  # dted01_buf (p_ed01 -> dp_ed01 -> dted01)
        ]
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=tuple(out_shape_list),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs_list),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=92, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_chosen_vmem_bwd",
    )(*in_args)
