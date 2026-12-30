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
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_all_k import (
    _silu_l2_bwd_cached_64,
    _silu_l2_fwd_all_64,
)


def _edit_scorer_chosen_sb_bwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] mat_dtype (ZERO outer HBM copy!)
    desc_w4: jax.Array,  # [n_tiles, 4, 8, 128] u32
    dy_8xm: jax.Array,  # [n_tiles, 8, M_pad128] f32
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
):
    n_sb, s_sb, W = enc_sb.shape
    sb_tile = 2 * n_sub
    assert s_sb == 128 and (n_sb % sb_tile == 0), (
        f"enc_sb {enc_sb.shape} incompatible with sb_tile={sb_tile}"
    )
    has_v73 = cand_feat_pad is not None
    m_rows = 48 if has_v73 else 40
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

    def _bwd_kernel(*refs):
        idx = 0
        enc_ref = refs[idx]
        idx += 1
        desc_ref = refs[idx]
        idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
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

        denc_out = refs[idx]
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

        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        m_gather_buf = refs[idx]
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

        _decode_chosen_compact_sb(desc_ref, meta_buf, has_v73=has_v73)
        _transpose_chosen_meta_row(meta_buf, tr_buf, 0)

        # 1. Selective VMEM Remat: unified [40 or 48, 256] @ [256, W] gather (ZERO scf.for!)
        for s in range(n_sub):
            if s == 16:
                _transpose_chosen_meta_row(meta_buf, tr_buf, 1)
            r0 = s * 8
            m_g = _expand_chosen_subblock_sb(
                tr_buf, (s & 15) * 8, wsh_buf, mask4_buf, r0, mat_dtype=mat_dtype, has_v73=has_v73
            )
            m_gather_buf[s, :, :] = m_g
            enc_s = enc_ref[2 * s : 2 * s + 2, :, :].reshape(256, W)
            t_g = lax.dot_general(m_g, enc_s, (((1,), (0,)), ((), ())), **dot_kw).astype(mat_dtype)
            tpri_buf[r0 : r0 + 8, :] = t_g[0:8, :]
            ted01_buf[r0 : r0 + 8, :] = t_g[8:16, :]
            ted01_buf[m_ch + r0 : m_ch + r0 + 8, :] = t_g[16:24, :]
            ssrc_buf[r0 : r0 + 8, :] = t_g[24:32, :]
            glob_buf[r0 : r0 + 8, :] = t_g[32:40, :]
            if has_v73:
                hero_buf[r0 : r0 + 8, :] = t_g[40:48, :]

        # Store projections in temporary scratch (tpri/ted01/ssrc/glob/hero preserved for Step 4 dW!)
        mid_buf[...] = lax.dot_general(
            tpri_buf[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dted01_buf[...] = lax.dot_general(
            ted01_buf[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dtpri_buf[...] = lax.dot_general(
            ssrc_buf[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        h1_buf[...] = lax.dot_general(
            glob_buf[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        p_sh_acc = lax.dot_general(wsh_buf[...], sh_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
        if has_v73:
            # Stage p_hero in dead h2_buf[0:m_ch, :] (0 extra scratch VMEM!)
            h2_buf[0:m_ch, :] = lax.dot_general(
                hero_buf[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            p_sh_acc = p_sh_acc + lax.dot_general(
                cf_ref[...], wcf_t_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            )
        dh1_f_buf[...] = p_sh_acc

        for r in range(0, m_ch, r_step):
            for c in range(0, W, 128):
                a_c = (
                    h1_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    + mid_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[0, r : r + r_step, :]
                    + dted01_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[1, r : r + r_step, :]
                    + dted01_buf[m_ch + r : m_ch + r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[2, r : r + r_step, :]
                    + dtpri_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[3, r : r + r_step, :]
                    + dh1_f_buf[r : r + r_step, c : c + 128]
                )
                if has_v73:
                    a_c = a_c + h2_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                sig_a = jax.nn.sigmoid(a_c)
                h1_buf[r : r + r_step, c : c + 128] = (a_c * sig_a).astype(mat_dtype)
                a_buf[r : r + r_step, c : c + 128] = sig_a * (1.0 + a_c * (1.0 - sig_a))

        mid_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if m_pad128 > m_ch:
            h2_buf[m_ch:m_pad128, :] = jnp.zeros((m_pad128 - m_ch, W), dtype=mat_dtype)
        _silu_l2_fwd_all_64(
            mid_buf,
            h1_buf,
            bmid_ref,
            h2_buf,
            N=m_ch,
            W=W,
            mat_dtype=mat_dtype,
            dsilu_out_ref=dh1_f_buf,
            r_step=r_step,
        )

        # 2. Backprop Head & Layer-2 SiLU
        dy_m = dy_ref[...].astype(mat_dtype)
        dwhead_acc[...] = dwhead_acc[...] + lax.dot_general(
            dy_m, h2_buf[...], (((1,), (0,)), ((), ())), **dot_kw
        )
        whead_v = whead_ref[...].astype(mat_dtype)
        dv_f_buf[...] = lax.dot_general(dy_m, whead_v, (((0,), (0,)), ((), ())), **dot_kw)
        _silu_l2_bwd_cached_64(
            dv_f_buf, dh1_f_buf, mid_buf, dbmid_acc, N=m_ch, W=W, mat_dtype=mat_dtype, r_step=r_step
        )

        dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
            mid_buf[...], h1_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dh1_f_buf[...] = lax.dot_general(
            mid_buf[...], wmid_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        )

        # 3. Zero-spill, zero-SFU (r_step <= 64, 128) Layer-1 SiLU Bwd
        # Buffer mapping: mid_buf=da_m, h1_buf=dp_pri, dted01_buf=dp_ed01, dtpri_buf=dp_src
        for r in range(0, m_ch, r_step):
            for c in range(0, W, 128):
                dh1_c = (
                    dh1_f_buf[r : r + r_step, c : c + 128] + dv_f_buf[r : r + r_step, c : c + 128]
                )
                da_c = dh1_c * a_buf[r : r + r_step, c : c + 128]
                mid_buf[r : r + r_step, c : c + 128] = da_c.astype(mat_dtype)
                h1_buf[r : r + r_step, c : c + 128] = (
                    da_c * mask4_buf[0, r : r + r_step, :]
                ).astype(mat_dtype)
                dted01_buf[r : r + r_step, c : c + 128] = (
                    da_c * mask4_buf[1, r : r + r_step, :]
                ).astype(mat_dtype)
                dted01_buf[m_ch + r : m_ch + r + r_step, c : c + 128] = (
                    da_c * mask4_buf[2, r : r + r_step, :]
                ).astype(mat_dtype)
                dtpri_buf[r : r + r_step, c : c + 128] = (
                    da_c * mask4_buf[3, r : r + r_step, :]
                ).astype(mat_dtype)

        # 4. Backprop Projections + Shared Table (+ Hero & cand_feat in v7.3)
        dsh_acc[...] = dsh_acc[...] + lax.dot_general(
            wsh_buf[...], mid_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwtp_acc[...] = dwtp_acc[...] + lax.dot_general(
            h1_buf[...], tpri_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwte_acc[...] = dwte_acc[...] + lax.dot_general(
            dted01_buf[...], ted01_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwseat_acc[...] = dwseat_acc[...] + lax.dot_general(
            dtpri_buf[...], ssrc_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwglob_acc[...] = dwglob_acc[...] + lax.dot_general(
            mid_buf[...], glob_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        if has_v73:
            dwhero_acc[...] = dwhero_acc[...] + lax.dot_general(
                mid_buf[...], hero_buf[...], (((0,), (0,)), ((), ())), **dot_kw
            )
            dwcf_acc[...] = dwcf_acc[...] + lax.dot_general(
                mid_buf[...], cf_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )

        # Compute d_ssrc BEFORE overwriting dtpri_buf (which currently holds dp_src!)
        ssrc_buf[...] = lax.dot_general(
            dtpri_buf[...], wseat_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dtpri_buf[...] = lax.dot_general(
            h1_buf[...], wtp_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dted01_buf[...] = lax.dot_general(
            dted01_buf[...], wte_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        glob_buf[...] = lax.dot_general(
            mid_buf[...], wglob_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if has_v73:
            hero_buf[...] = lax.dot_general(
                mid_buf[...], whero_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        # 5. Python-unrolled unified [256, 40 or 48] @ [40 or 48, W] MXU Scatter-Add into denc_out!
        for s in range(n_sub):
            r0 = s * 8
            dt_parts = [
                dtpri_buf[r0 : r0 + 8, :],
                dted01_buf[r0 : r0 + 8, :],
                dted01_buf[m_ch + r0 : m_ch + r0 + 8, :],
                ssrc_buf[r0 : r0 + 8, :],
                glob_buf[r0 : r0 + 8, :],
            ]
            if has_v73:
                dt_parts.append(hero_buf[r0 : r0 + 8, :])
            dt_all = jnp.concatenate(dt_parts, axis=0)  # [40 or 48, W] mat_dtype
            denc_256 = lax.dot_general(
                m_gather_buf[s, :, :], dt_all, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            denc_out[2 * s : 2 * s + 2, :, :] = denc_256.reshape(2, 128, W)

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
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, 8, 128), lambda bi: (bi, 0, 0, 0)),
    ]
    in_args: list[Any] = [enc_sb, desc_w4]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, m_ch, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.append(cand_feat_pad)
    in_specs.extend(
        [
            pl.BlockSpec((None, _HEAD_CH_PAD, m_pad128), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([dy_8xm, w_tp, w_te, w_seat, w_glob])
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
        jax.ShapeDtypeStruct((n_sb, 128, W), mat_dtype),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
    ]
    out_specs_list: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
    ]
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
            pltpu.VMEM((4, 8, 128), jnp.uint32),
            pltpu.VMEM((4, 128, 128), jnp.uint32),
            pltpu.VMEM((n_sub, m_rows, 256), mat_dtype),  # m5/m6_buf
            pltpu.VMEM((m_ch, 128), mat_dtype),
            pltpu.VMEM((4, m_ch, 128), jnp.float32),
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((2 * m_ch, W), mat_dtype),
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((m_ch, W), mat_dtype),
        ]
    )
    if has_v73:
        scratch_list.append(pltpu.VMEM((m_ch, W), mat_dtype))  # hero_buf
    scratch_list.extend(
        [
            pltpu.VMEM((m_ch, W), jnp.float32),
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((m_pad128, W), mat_dtype),
            pltpu.VMEM((m_pad128, W), jnp.float32),
            pltpu.VMEM((m_ch, W), jnp.float32),
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((2 * m_ch, W), mat_dtype),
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
        name="edit_scorer_chosen_sb_vmem_bwd",
    )(*in_args)
