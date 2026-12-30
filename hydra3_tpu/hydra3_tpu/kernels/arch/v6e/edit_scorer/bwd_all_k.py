from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _HEAD_CH_PAD,
    _SB_PER_TILE_K,
    _SHARED_PAD,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.decode import (
    _decode_all_k_compact,
    _expand_all_k_subblock,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_all_k import (
    _silu_l1_bwd_cached_sb_64,
    _silu_l1_fwd_sb_64,
    _silu_l2_bwd_cached_64,
    _silu_l2_fwd_all_64,
)


def _edit_scorer_all_k_bwd_pallas(
    tiles_pad: jax.Array,  # [n_tiles, n_sb*256, W] mat_dtype
    seats_pad: jax.Array,  # [n_tiles, n_sb*32, W] mat_dtype
    glob_pad: jax.Array,  # [n_tiles, n_sb*8, W] mat_dtype
    desc_w4: jax.Array,  # [n_tiles, 4, 2*n_sb, 128] u32
    dy_8xn: jax.Array,  # [n_tiles, 8, n_sb*256] f32 (zeroed on invalid/padded slots!)
    w_tpe: jax.Array,  # [2*W, W] mat_dtype (stacked [w_tp; w_te])
    w_seat: jax.Array,  # [W, W] mat_dtype
    w_glob: jax.Array,  # [W, W] mat_dtype
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_40: jax.Array,  # [40, W] mat_dtype
    w_head_8: jax.Array,  # [8, W] mat_dtype
    *,
    n_sb: int = _SB_PER_TILE_K,
    fp32_matmul: bool = False,
    interpret: bool = False,
    hero_pad: jax.Array | None = None,  # [n_tiles, n_sb*8, W] mat_dtype (v7.3)
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, n_sb*256, 16] mat_dtype (v7.3)
    w_hero: jax.Array | None = None,  # [W, W] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
):
    n_tiles, N, W = tiles_pad.shape
    assert N == n_sb * 256, f"Expected N={n_sb * 256}, got {N}"
    has_v73 = hero_pad is not None
    r_desc = 2 * n_sb
    n_seats = n_sb * 32
    n_glob = n_sb * 8
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    # Defensive mat_dtype enforcement: guarantees ZERO mixed F32 x BF16 tpu.matmul even on direct calls!
    w_tpe = w_tpe.astype(mat_dtype)
    w_seat = w_seat.astype(mat_dtype)
    w_glob = w_glob.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_40 = shared_40.astype(mat_dtype)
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
        wtpe_ref = refs[idx]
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
        dwtpe_out = refs[idx]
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

        # Global FP32 dW accumulators
        dwtpe_acc = refs[idx]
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

        # Per-tile VMEM working buffers
        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        mpri_buf = refs[idx]
        idx += 1
        med_buf = refs[idx]
        idx += 1
        msh_buf = refs[idx]
        idx += 1
        s128_buf = refs[idx]
        idx += 1
        s128_f_buf = refs[idx]
        idx += 1
        tpe_buf = refs[idx]
        idx += 1
        sp_buf = refs[idx]
        idx += 1
        gp_buf = refs[idx]
        idx += 1
        a_all_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]
        idx += 1
        mid_buf = refs[idx]
        idx += 1
        h2_buf = refs[idx]
        idx += 1
        dv_f_buf = refs[idx]
        idx += 1
        dh1_mm_buf = refs[idx]

        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            z_ww = jnp.zeros((W, W), dtype=jnp.float32)
            dwtpe_acc[...] = jnp.zeros((2 * W, W), dtype=jnp.float32)
            dwseat_acc[...] = z_ww
            dwglob_acc[...] = z_ww
            if has_v73:
                dwhero_acc[...] = z_ww
                dwcf_acc[...] = jnp.zeros((W, _CAND_FEAT_COLS), dtype=jnp.float32)
            dwmid_acc[...] = z_ww
            dbmid_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dsh_acc[...] = jnp.zeros((_SHARED_PAD, W), dtype=jnp.float32)
            dwhead_acc[...] = jnp.zeros((_HEAD_CH_PAD, W), dtype=jnp.float32)

        # 1. Selective VMEM Remat (fused w_tpe + compact decode + software-pipelined selectors || MXU!)
        tpe_buf[...] = lax.dot_general(
            tiles_ref[...], wtpe_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _decode_all_k_compact(desc_ref, meta_buf, n_sb=n_sb, include_chi_geom=has_v73)
        sp_buf[...] = lax.dot_general(
            seats_ref[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        gp_buf[...] = lax.dot_general(
            glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if has_v73:
            # Stage hero_proj in dead mid_buf[0:n_glob, :] (0 extra scratch VMEM!)
            mid_buf[0:n_glob, :] = lax.dot_general(
                hero_ref[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        sh40 = sh_ref[...]
        z_off = _SHARED_PAD + (48 if has_v73 else 40)
        z_tail = jnp.zeros((128 - z_off, W), dtype=mat_dtype)
        for slot_i in range(2):
            s128_buf[slot_i, 0:_SHARED_PAD, :] = sh40
            s128_buf[slot_i, z_off:128, :] = z_tail

        meta_fb_8 = meta_buf[0, 0:8, :]
        meta_cnt_8 = meta_buf[1, 0:8, :]
        meta_idx_8 = meta_buf[2, 0:8, :]
        _expand_all_k_subblock(
            meta_fb_8,
            meta_cnt_8,
            meta_idx_8,
            0,
            tr_buf,
            0,
            mpri_buf,
            med_buf,
            msh_buf,
            0,
            mat_dtype=mat_dtype,
            has_v73=has_v73,
        )

        for s in range(n_sb):
            slot = s & 1
            r0 = s * 256
            s128_buf[slot, _SHARED_PAD : _SHARED_PAD + 32, :] = sp_buf[s * 32 : s * 32 + 32, :]
            s128_buf[slot, _SHARED_PAD + 32 : _SHARED_PAD + 40, :] = gp_buf[s * 8 : s * 8 + 8, :]
            if has_v73:
                s128_buf[slot, _SHARED_PAD + 40 : _SHARED_PAD + 48, :] = mid_buf[
                    s * 8 : s * 8 + 8, :
                ]

            a_s = lax.dot_general(
                mpri_buf[s, :, :], tpe_buf[r0 : r0 + 256, 0:W], (((1,), (0,)), ((), ())), **dot_kw
            )
            a_s = a_s + lax.dot_general(
                med_buf[s, :, :],
                tpe_buf[r0 : r0 + 256, W : 2 * W],
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )
            a_s = a_s + lax.dot_general(
                msh_buf[s, :, :], s128_buf[slot, :, :], (((1,), (0,)), ((), ())), **dot_kw
            )
            if has_v73:
                a_s = a_s + lax.dot_general(
                    cf_ref[r0 : r0 + 256, :],
                    wcf_t_ref[...],
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
            a_all_buf[r0 : r0 + 256, :] = a_s

            if s + 1 < n_sb:
                ns = s + 1
                if ns == 4:
                    meta_fb_8 = meta_buf[0, 8:16, :]
                    meta_cnt_8 = meta_buf[1, 8:16, :]
                    meta_idx_8 = meta_buf[2, 8:16, :]
                _expand_all_k_subblock(
                    meta_fb_8,
                    meta_cnt_8,
                    meta_idx_8,
                    ns & 3,
                    tr_buf,
                    ns & 1,
                    mpri_buf,
                    med_buf,
                    msh_buf,
                    ns,
                    mat_dtype=mat_dtype,
                    has_v73=has_v73,
                )

            _silu_l1_fwd_sb_64(
                a_all_buf, None, h1_buf, r0, W=W, mat_dtype=mat_dtype, overwrite_a_with_dsilu=True
            )

        mid_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        # Cache dsilu(v) into unused dh1_mm_buf -> eliminates 100% of L2 Bwd exp/div & v-recompute!
        _silu_l2_fwd_all_64(
            mid_buf,
            h1_buf,
            bmid_ref,
            h2_buf,
            N=N,
            W=W,
            mat_dtype=mat_dtype,
            dsilu_out_ref=dh1_mm_buf,
        )

        # 2. Backprop Head (pure mat_dtype whead_v!) -> dwhead_acc + ONE [8, N] @ [8, W] dh2 GEMM
        dy_m = dy_ref[...].astype(mat_dtype)  # [8, N]
        dwhead_acc[...] = dwhead_acc[...] + lax.dot_general(
            dy_m, h2_buf[...], (((1,), (0,)), ((), ())), **dot_kw
        )
        whead_v = whead_ref[...].astype(mat_dtype)
        dv_f_buf[...] = lax.dot_general(
            dy_m, whead_v, (((0,), (0,)), ((), ())), **dot_kw
        )  # [N, W] f32

        # Zero-spill, zero-SFU (64, 128) L2 SiLU Bwd using cached dsilu(v) in dh1_mm_buf!
        _silu_l2_bwd_cached_64(
            dv_f_buf, dh1_mm_buf, h2_buf, dbmid_acc, N=N, W=W, mat_dtype=mat_dtype
        )

        # 3. Backprop L2 GEMM (dw_mid + ONE WS-256 [N, W] @ [W, W] dh1_mm GEMM; overwrites dead dsilu(v)!)
        dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
            h2_buf[...], h1_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dh1_mm_buf[...] = lax.dot_general(
            h2_buf[...], wmid_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        )

        # 4. Software-pipelined zero-SFU L1 SiLU Bwd (VPU) || 7-Game MXU Scatter-Add!
        _silu_l1_bwd_cached_sb_64(
            dh1_mm_buf, dv_f_buf, a_all_buf, mid_buf, 0, W=W, mat_dtype=mat_dtype
        )
        for s in range(n_sb):
            r0 = s * 256
            da_s = mid_buf[r0 : r0 + 256, :]
            tpe_buf[r0 : r0 + 256, 0:W] = lax.dot_general(
                mpri_buf[s, :, :], da_s, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            tpe_buf[r0 : r0 + 256, W : 2 * W] = lax.dot_general(
                med_buf[s, :, :], da_s, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            s128_f_buf[...] = lax.dot_general(
                msh_buf[s, :, :], da_s, (((0,), (0,)), ((), ())), **dot_kw
            )
            for c in range(0, W, 128):
                dsh_acc[:, c : c + 128] = (
                    dsh_acc[:, c : c + 128] + s128_f_buf[0:_SHARED_PAD, c : c + 128]
                )
            sp_buf[s * 32 : s * 32 + 32, :] = s128_f_buf[_SHARED_PAD : _SHARED_PAD + 32, :].astype(
                mat_dtype
            )
            gp_buf[s * 8 : s * 8 + 8, :] = s128_f_buf[
                _SHARED_PAD + 32 : _SHARED_PAD + 40, :
            ].astype(mat_dtype)
            if has_v73:
                # Stage d_hero_proj in dead h2_buf[0:n_glob, :] (0 extra scratch VMEM!)
                h2_buf[s * 8 : s * 8 + 8, :] = s128_f_buf[
                    _SHARED_PAD + 40 : _SHARED_PAD + 48, :
                ].astype(mat_dtype)

            # Overlap sub-block s+1 L1 SiLU Bwd (VPU) with sub-block s Scatter-Add (MXU)!
            if s + 1 < n_sb:
                _silu_l1_bwd_cached_sb_64(
                    dh1_mm_buf,
                    dv_f_buf,
                    a_all_buf,
                    mid_buf,
                    (s + 1) * 256,
                    W=W,
                    mat_dtype=mat_dtype,
                )

        if has_v73:
            dwcf_acc[...] = dwcf_acc[...] + lax.dot_general(
                mid_buf[...], cf_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )

        # 5. Backprop Token Projections: FUSED [2*W, N] @ [N, W] dwtpe + ONE-GEMM [N, 2*W] @ [2*W, W] dtiles!
        dwtpe_acc[...] = dwtpe_acc[...] + lax.dot_general(
            tpe_buf[...], tiles_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwseat_acc[...] = dwseat_acc[...] + lax.dot_general(
            sp_buf[...], seats_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwglob_acc[...] = dwglob_acc[...] + lax.dot_general(
            gp_buf[...], glob_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        if has_v73:
            dwhero_acc[...] = dwhero_acc[...] + lax.dot_general(
                h2_buf[0:n_glob, :], hero_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )

        dtiles_out[...] = lax.dot_general(
            tpe_buf[...], wtpe_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dseats_out[...] = lax.dot_general(
            sp_buf[...], wseat_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dglob_out[...] = lax.dot_general(
            gp_buf[...], wglob_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if has_v73:
            dhero_out[...] = lax.dot_general(
                h2_buf[0:n_glob, :], whero_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtpe_out[...] = dwtpe_acc[...]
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
        pl.BlockSpec((None, N, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_seats, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)),
    ]
    in_args: list[Any] = [tiles_pad, seats_pad, glob_pad]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)))
        in_specs.append(pl.BlockSpec((None, N, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.extend([hero_pad, cand_feat_pad])
    in_specs.extend(
        [
            pl.BlockSpec((None, 4, r_desc, 128), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((None, _HEAD_CH_PAD, N), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([desc_w4, dy_8xn, w_tpe, w_seat, w_glob])
    if has_v73:
        in_specs.append(pl.BlockSpec((W, W), lambda bi: (0, 0)))
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.extend([w_hero, w_cf_t])
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_40, w_head_8])

    out_shape_list: list[Any] = [
        jax.ShapeDtypeStruct((n_tiles, N, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, n_seats, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, n_glob, W), mat_dtype),
    ]
    out_specs_list: list[Any] = [
        pl.BlockSpec((None, N, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_seats, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)),
    ]
    if has_v73:
        out_shape_list.append(jax.ShapeDtypeStruct((n_tiles, n_glob, W), mat_dtype))
        out_specs_list.append(pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)))
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((2 * W, W), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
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
            jax.ShapeDtypeStruct((_SHARED_PAD, W), jnp.float32),
            jax.ShapeDtypeStruct((_HEAD_CH_PAD, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )

    scratch_list: list[Any] = [
        pltpu.VMEM((2 * W, W), jnp.float32),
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
            pltpu.VMEM((_SHARED_PAD, W), jnp.float32),
            pltpu.VMEM((_HEAD_CH_PAD, W), jnp.float32),
            pltpu.VMEM((3, r_desc, 128), jnp.uint32),  # meta_buf (12-24 KiB)
            pltpu.VMEM((2, 3, 128, 128), jnp.uint32),  # tr_buf (0.375 MiB ping-pong)
            pltpu.VMEM((n_sb, 256, 256), mat_dtype),  # mpri_buf
            pltpu.VMEM((n_sb, 256, 256), mat_dtype),  # med_buf
            pltpu.VMEM((n_sb, 256, 128), mat_dtype),  # msh_buf
            pltpu.VMEM((2, 128, W), mat_dtype),  # s128_buf (0.19 MiB ping-pong)
            pltpu.VMEM((128, W), jnp.float32),  # s128_f_buf (0.19 MiB)
            pltpu.VMEM((N, 2 * W), mat_dtype),  # tpe_buf ([tp|te] -> [dtp|dte])
            pltpu.VMEM((n_seats, W), mat_dtype),  # sp_buf
            pltpu.VMEM((n_glob, W), mat_dtype),  # gp_buf
            pltpu.VMEM((N, W), jnp.float32),  # a_all_buf
            pltpu.VMEM((N, W), mat_dtype),  # h1_buf
            pltpu.VMEM((N, W), mat_dtype),  # mid_buf (-> da)
            pltpu.VMEM((N, W), mat_dtype),  # h2_buf (-> dv_m -> dhp)
            pltpu.VMEM((N, W), jnp.float32),  # dv_f_buf (dh2 -> dv_f)
            pltpu.VMEM((N, W), jnp.float32),  # dh1_mm_buf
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
        name="edit_scorer_all_k_vmem_bwd",
    )(*in_args)
