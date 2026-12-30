from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _sum_v,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import StemPackedBwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.retro import _build_a_both_3g_T_into


def _run_stem_packed_bwd_scatter_res(refs: StemPackedBwdRefs) -> Any:
    W = refs.W
    _proj_add_and_rmsnorm_bwd_pair = refs._proj_add_and_rmsnorm_bwd_pair
    ab_buf = refs.ab_buf
    ab_retro_buf = refs.ab_retro_buf
    dalpha_acc = refs.dalpha_acc
    dc2_buf = refs.dc2_buf
    deg24_buf = refs.deg24_buf
    dh_stage = refs.dh_stage
    dot_kw = refs.dot_kw
    dtok_buf = refs.dtok_buf
    dw_censor_acc = refs.dw_censor_acc
    eg24_buf = refs.eg24_buf
    fp32_matmul = refs.fp32_matmul
    gm0_f = refs.gm0_f
    gm1_f = refs.gm1_f
    gm2_f = refs.gm2_f
    h_stage = refs.h_stage
    hp_buf = refs.hp_buf
    mat_dtype = refs.mat_dtype
    n_g = refs.n_g
    p_n = refs.p_n
    pre_24_buf = refs.pre_24_buf
    retro_alpha_ref = refs.retro_alpha_ref
    sc_mask = refs.sc_mask
    sc_shift = refs.sc_shift
    sc_target = refs.sc_target
    t_chunks = refs.t_chunks
    t_total = refs.t_total
    u_a_buf = refs.u_a_buf
    xg_a_buf = refs.xg_a_buf
    xg_b_buf = refs.xg_b_buf
    z40_u32 = refs.z40_u32
    z48_d = refs.z48_d
    z8_d = refs.z8_d
    z8_u32 = refs.z8_u32
    z_t_h = refs.z_t_h
    retro_alpha_1 = retro_alpha_ref[...][0:1, :]
    ones_row0_8x128 = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(mat_dtype)
    row0_m = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(jnp.float32)
    z8_f32 = jnp.zeros((8, 128), dtype=jnp.float32)

    def _accum_dw_censor_grp(
        local_src: Any, c_rate_3g: jax.Array, n_r: int, z_pad_d: jax.Array
    ) -> None:
        c_r0_m = (c_rate_3g * row0_m).astype(mat_dtype)
        r_start = local_src * _SEQ_PAD
        for w0 in range(0, W, 128):
            d_slice = pre_24_buf[pl.ds(r_start, n_r), w0 : w0 + 128]
            d_m = d_slice.astype(mat_dtype) if fp32_matmul else d_slice
            d_w = jnp.concatenate([d_m, z_pad_d], axis=0)
            dw_censor_acc[:, w0 : w0 + 128] = dw_censor_acc[:, w0 : w0 + 128] + lax.dot_general(
                c_r0_m, d_w, (((1,), (0,)), ((), ())), **dot_kw
            )

    def _finish_res_slot_bwd(
        s_i: int,
        d_off: Any,
        r_dc_off: int,
        n_r: int,
        dh_sub: Any,
        g0: int,
        g1: int,
        g2: int | None,
        pad_tail: bool,
    ) -> None:
        da_s = z8_f32
        for r0 in range(0, n_r, _SEQ_PAD):
            r_g = dc2_buf[r_dc_off + r0 : r_dc_off + r0 + _SEQ_PAD, :]
            de0_g = deg24_buf[pl.ds(d_off + r0, _SEQ_PAD), 0:128].astype(jnp.float32)
            prod_g = de0_g * r_g
            da_s = da_s + _sum_v(prod_g[0:32, :]) + prod_g[32:40, :]
        dalpha_acc[...] = dalpha_acc[...] + da_s

        dtok_buf[s_i, 0:n_r, :] = deg24_buf[pl.ds(d_off, n_r), 0:128]
        dtok_buf[s_i, 128 : 128 + n_r, :] = deg24_buf[pl.ds(d_off, n_r), 128:256]
        if pad_tail:
            dtok_buf[s_i, n_r:128, :] = z48_d
            dtok_buf[s_i, 128 + n_r : 256, :] = z48_d
        dh_base = lax.dot_general(
            ab_buf[s_i, :, :], dtok_buf[s_i, :, :], (((1,), (0,)), ((), ())), **dot_kw
        )
        xg_a_buf[0:t_total, 0:128] = dh_base[0:t_total, :]
        xg_a_buf[0:t_total, 128:256] = dh_base[t_total : 2 * t_total, :]
        if g2 is not None:
            xg_a_buf[0:t_total, 256:384] = dh_base[2 * t_total : 3 * t_total, :]

        for r0 in range(0, n_r, _SEQ_PAD):
            dtok_buf[s_i, r0 : r0 + _SEQ_PAD, :] = (
                deg24_buf[pl.ds(d_off + r0, _SEQ_PAD), 0:128].astype(jnp.float32) * retro_alpha_1
            ).astype(mat_dtype)
        dh_retro = lax.dot_general(
            ab_retro_buf[s_i, :, :],
            dtok_buf[s_i, 0:128, :],
            (((1,), (0,)), ((), ())),
            **dot_kw,
        )
        u_a_buf[0:t_total, 0:128] = dh_retro[0:t_total, :]
        u_a_buf[0:t_total, 128:256] = dh_retro[t_total : 2 * t_total, :]
        if g2 is not None:
            u_a_buf[0:t_total, 256:384] = dh_retro[2 * t_total : 3 * t_total, :]

        for t0, t1 in t_chunks:
            dh_sub[g0, t0:t1, :] = (xg_a_buf[t0:t1, 0:128] + u_a_buf[t0:t1, 0:128]).astype(
                mat_dtype
            )
            dh_sub[g1, t0:t1, :] = (xg_a_buf[t0:t1, 128:256] + u_a_buf[t0:t1, 128:256]).astype(
                mat_dtype
            )
            if g2 is not None:
                dh_sub[g2, t0:t1, :] = (xg_a_buf[t0:t1, 256:384] + u_a_buf[t0:t1, 256:384]).astype(
                    mat_dtype
                )

    def _res_fused_pair(
        p_sub: jax.Array,
        h_sub: Any,
        dh_sub: Any,
        local_base: Any,
        n_r: int,
        n_grp: int,
        a0: int,
        a1: int,
        a2: int | None,
        b0_i: int | None,
        b1_i: int | None,
        b2_i: int | None,
    ) -> None:
        dst_tok = local_base * _SEQ_PAD
        c_r0 = _build_a_both_3g_T_into(
            p_sub,
            a0,
            a1,
            a2,
            sc_shift,
            sc_mask,
            sc_target,
            gm0_f,
            gm1_f,
            gm2_f,
            z40_u32,
            z8_u32,
            h_sub,
            z_t_h,
            ab_buf,
            hp_buf,
            0,
            t_total=t_total,
            mat_dtype=mat_dtype,
            retro_residual=True,
            ab_retro_buf=ab_retro_buf,
        )
        assert c_r0 is not None
        c_col0 = lax.dot_general(
            jnp.broadcast_to(c_r0, (8, 128)).astype(mat_dtype),
            ones_row0_8x128,
            (((0,), (0,)), ((), ())),
            **dot_kw,
        )
        xg_b_buf[0:n_r, 0:128] = c_col0[0:n_r, :]

        has_s1 = (b0_i is not None) and (b1_i is not None)
        c_r1: jax.Array | None = None
        if has_s1:
            assert b0_i is not None and b1_i is not None
            c_r1 = _build_a_both_3g_T_into(
                p_sub,
                b0_i,
                b1_i,
                b2_i,
                sc_shift,
                sc_mask,
                sc_target,
                gm0_f,
                gm1_f,
                gm2_f,
                z40_u32,
                z8_u32,
                h_sub,
                z_t_h,
                ab_buf,
                hp_buf,
                1,
                t_total=t_total,
                mat_dtype=mat_dtype,
                retro_residual=True,
                ab_retro_buf=ab_retro_buf,
            )
            assert c_r1 is not None
            c_col1 = lax.dot_general(
                jnp.broadcast_to(c_r1, (8, 128)).astype(mat_dtype),
                ones_row0_8x128,
                (((0,), (0,)), ((), ())),
                **dot_kw,
            )
            xg_b_buf[n_r : 2 * n_r, 0:128] = c_col1[0:n_r, :]

        # Keep r0_m in dc2_buf[0:n_r] and r1_m in dc2_buf[128:128+n_r] for dalpha_acc
        tb0 = lax.dot_general(ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw)
        r0_m = lax.dot_general(
            ab_retro_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
        )
        dc2_buf[0:n_r, :] = r0_m[0:n_r, :]
        dc2_buf[256 : 256 + n_r, :] = tb0[0:n_r, :]
        eg24_buf[pl.ds(dst_tok, n_r), 128:256] = tb0[128 : 128 + n_r, :].astype(mat_dtype)
        for r_off in range(0, n_r, _SEQ_PAD):
            eg24_buf[pl.ds(dst_tok + r_off, _SEQ_PAD), 0:128] = (
                dc2_buf[256 + r_off : 256 + r_off + _SEQ_PAD, :]
                + dc2_buf[r_off : r_off + _SEQ_PAD, :] * retro_alpha_1
            ).astype(mat_dtype)

        if has_s1:
            tb1 = lax.dot_general(
                ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
            )
            r1_m = lax.dot_general(
                ab_retro_buf[1, :, :],
                hp_buf[1, :, :],
                (((0,), (0,)), ((), ())),
                **dot_kw,
            )
            dc2_buf[128 : 128 + n_r, :] = r1_m[0:n_r, :]
            dc2_buf[256 : 256 + n_r, :] = tb1[0:n_r, :]
            eg24_buf[pl.ds(dst_tok + n_r, n_r), 128:256] = tb1[128 : 128 + n_r, :].astype(mat_dtype)
            for r_off in range(0, n_r, _SEQ_PAD):
                eg24_buf[pl.ds(dst_tok + n_r + r_off, _SEQ_PAD), 0:128] = (
                    dc2_buf[256 + r_off : 256 + r_off + _SEQ_PAD, :]
                    + dc2_buf[128 + r_off : 128 + r_off + _SEQ_PAD, :] * retro_alpha_1
                ).astype(mat_dtype)

        _proj_add_and_rmsnorm_bwd_pair(local_base, n_grp)

        pad_tail = not has_s1
        _accum_dw_censor_grp(local_base, c_r0, n_r, z48_d if pad_tail else z8_d)
        _finish_res_slot_bwd(0, dst_tok, 0, n_r, dh_sub, a0, a1, a2, pad_tail)
        if has_s1:
            assert b0_i is not None and b1_i is not None and c_r1 is not None
            _accum_dw_censor_grp(local_base + 3, c_r1, n_r, z8_d)
            _finish_res_slot_bwd(1, dst_tok + n_r, 128, n_r, dh_sub, b0_i, b1_i, b2_i, False)

    n_r3 = 3 * _SEQ_PAD
    if n_g == 24:

        def _res_pair_loop(pi, _):
            g_b = pi * 6
            p6 = jnp.where(
                pi == 0,
                p_n[0:6, :],
                jnp.where(
                    pi == 1,
                    p_n[6:12, :],
                    jnp.where(pi == 2, p_n[12:18, :], p_n[18:24, :]),
                ),
            )
            _res_fused_pair(
                p6,
                h_stage.at[pl.ds(g_b, 6)],
                dh_stage.at[pl.ds(g_b, 6)],
                g_b,
                n_r3,
                6,
                0,
                1,
                2,
                3,
                4,
                5,
            )

        lax.fori_loop(0, 4, _res_pair_loop, None)
    else:
        _res_fused_pair(p_n, h_stage, dh_stage, 0, n_r3, 6, 0, 1, 2, 3, 4, 5)
        _res_fused_pair(p_n, h_stage, dh_stage, 6, 2 * _SEQ_PAD, 2, 6, 7, None, None, None, None)
