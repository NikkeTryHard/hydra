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
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Fused3gBwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.retro import _build_a_both_3g_T_into
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _pack_scatter_meta_n


def _run_fused_3g_bwd_retro(refs: Fused3gBwdRefs) -> Any:
    W = refs.W
    ab_buf = refs.ab_buf
    ab_retro_buf = refs.ab_retro_buf
    bt = refs.bt
    dalpha_acc = refs.dalpha_acc
    dc2_buf = refs.dc2_buf
    deg24_buf = refs.deg24_buf
    dh_buf = refs.dh_buf
    dh_stage = refs.dh_stage
    dot_kw = refs.dot_kw
    dout_ref = refs.dout_ref
    dtok_buf = refs.dtok_buf
    dw_censor_acc = refs.dw_censor_acc
    dwout_acc = refs.dwout_acc
    eg24_buf = refs.eg24_buf
    ev_ref = refs.ev_ref
    gm0_f = refs.gm0_f
    gm1_f = refs.gm1_f
    gm2_f = refs.gm2_f
    h_all_ref = refs.h_all_ref
    h_stage = refs.h_stage
    hp_buf = refs.hp_buf
    lens_ref = refs.lens_ref
    mat_dtype = refs.mat_dtype
    n_24 = refs.n_24
    n_act_chunks = refs.n_act_chunks
    retro_alpha_ref = refs.retro_alpha_ref
    sc_mask = refs.sc_mask
    sc_shift = refs.sc_shift
    sc_target = refs.sc_target
    t_chunks = refs.t_chunks
    t_eff = refs.t_eff
    u_buf = refs.u_buf
    wout = refs.wout
    xg_buf = refs.xg_buf
    z40_u32 = refs.z40_u32
    z48_d = refs.z48_d
    z8_d = refs.z8_d
    z8_u32 = refs.z8_u32
    z_t_h = refs.z_t_h
    retro_alpha_1 = retro_alpha_ref[...][0:1, :]
    row0_m = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(jnp.float32)
    z8_f32 = jnp.zeros((8, 128), dtype=jnp.float32)

    def _accum_dw_censor_triplet(
        b_tr: Any, c_rate_3g: jax.Array, n_g: int, n_r: int, z_pad_d: jax.Array
    ) -> None:
        c_r0_m = (c_rate_3g * row0_m).astype(mat_dtype)
        for w0 in range(0, W, 128):
            d_w = jnp.concatenate(
                [dout_ref[pl.ds(b_tr, n_g), :, w0 : w0 + 128].reshape(n_r, 128), z_pad_d],
                axis=0,
            )
            dw_censor_acc[:, w0 : w0 + 128] = dw_censor_acc[:, w0 : w0 + 128] + lax.dot_general(
                c_r0_m, d_w, (((1,), (0,)), ((), ())), **dot_kw
            )

    def _finish_bwd_slot_res(
        s_i: int,
        d_off: int,
        n_r: int,
        g0: int,
        g1: int,
        g2: int | None,
        pad_dtok_tail: bool,
    ) -> None:
        tb_s = lax.dot_general(
            ab_buf[s_i, :, :], hp_buf[s_i, :, :], (((0,), (0,)), ((), ())), **dot_kw
        )
        dc2_buf[0:n_r, :] = tb_s[0:n_r, :]
        eg24_buf[d_off : d_off + n_r, 128:256] = tb_s[128 : 128 + n_r, :].astype(mat_dtype)

        r_s = lax.dot_general(
            ab_retro_buf[s_i, :, :], hp_buf[s_i, :, :], (((0,), (0,)), ((), ())), **dot_kw
        )
        dc2_buf[128 : 128 + n_r, :] = r_s[0:n_r, :]
        da_s = z8_f32
        for r0 in range(0, n_r, _SEQ_PAD):
            r_g = dc2_buf[128 + r0 : 128 + r0 + _SEQ_PAD, :]
            eg24_buf[d_off + r0 : d_off + r0 + _SEQ_PAD, 0:128] = (
                dc2_buf[r0 : r0 + _SEQ_PAD, :] + r_g * retro_alpha_1
            ).astype(mat_dtype)
            de0_g = deg24_buf[d_off + r0 : d_off + r0 + _SEQ_PAD, 0:128].astype(jnp.float32)
            prod_g = de0_g * r_g
            da_s = da_s + _sum_v(prod_g[0:32, :]) + prod_g[32:40, :]
        dalpha_acc[...] = dalpha_acc[...] + da_s

        dtok_buf[s_i, 0:n_r, :] = deg24_buf[d_off : d_off + n_r, 0:128]
        dtok_buf[s_i, 128 : 128 + n_r, :] = deg24_buf[d_off : d_off + n_r, 128:256]
        if pad_dtok_tail:
            dtok_buf[s_i, n_r:128, :] = z48_d
            dtok_buf[s_i, 128 + n_r : 256, :] = z48_d
        dh_base = lax.dot_general(
            ab_buf[s_i, :, :], dtok_buf[s_i, :, :], (((1,), (0,)), ((), ())), **dot_kw
        )
        xg_buf[0:t_eff, 0:128] = dh_base[0:t_eff, :]
        xg_buf[0:t_eff, 128:256] = dh_base[t_eff : 2 * t_eff, :]
        if g2 is not None:
            xg_buf[0:t_eff, 256:384] = dh_base[2 * t_eff : 3 * t_eff, :]

        for r0 in range(0, n_r, _SEQ_PAD):
            dtok_buf[s_i, r0 : r0 + _SEQ_PAD, :] = (
                deg24_buf[d_off + r0 : d_off + r0 + _SEQ_PAD, 0:128].astype(jnp.float32)
                * retro_alpha_1
            ).astype(mat_dtype)
        dh_retro = lax.dot_general(
            ab_retro_buf[s_i, :, :],
            dtok_buf[s_i, 0:128, :],
            (((1,), (0,)), ((), ())),
            **dot_kw,
        )
        u_buf[0:t_eff, 0:128] = dh_retro[0:t_eff, :]
        u_buf[0:t_eff, 128:256] = dh_retro[t_eff : 2 * t_eff, :]
        if g2 is not None:
            u_buf[0:t_eff, 256:384] = dh_retro[2 * t_eff : 3 * t_eff, :]

        for t0, t1 in t_chunks:
            dh_stage[g0, t0:t1, :] = (xg_buf[t0:t1, 0:128] + u_buf[t0:t1, 0:128]).astype(mat_dtype)
            dh_stage[g1, t0:t1, :] = (xg_buf[t0:t1, 128:256] + u_buf[t0:t1, 128:256]).astype(
                mat_dtype
            )
            if g2 is not None:
                dh_stage[g2, t0:t1, :] = (xg_buf[t0:t1, 256:384] + u_buf[t0:t1, 256:384]).astype(
                    mat_dtype
                )

    def _run_dual_3g_bwd_pair_res(
        b_pair: Any,
        p_n: jax.Array,
        dst_tok: int,
        a0: int,
        a1: int,
        a2: int,
        b0_i: int,
        b1_i: int,
        b2_i: int,
    ) -> None:
        n_r = 3 * _SEQ_PAD
        c_rate0 = _build_a_both_3g_T_into(
            p_n,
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
            h_stage,
            z_t_h,
            ab_buf,
            hp_buf,
            0,
            t_total=t_eff,
            mat_dtype=mat_dtype,
            retro_residual=True,
            ab_retro_buf=ab_retro_buf,
        )
        assert c_rate0 is not None
        _accum_dw_censor_triplet(b_pair, c_rate0, 3, n_r, z8_d)
        c_rate1 = _build_a_both_3g_T_into(
            p_n,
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
            h_stage,
            z_t_h,
            ab_buf,
            hp_buf,
            1,
            t_total=t_eff,
            mat_dtype=mat_dtype,
            retro_residual=True,
            ab_retro_buf=ab_retro_buf,
        )
        assert c_rate1 is not None
        _accum_dw_censor_triplet(b_pair + 3, c_rate1, 3, n_r, z8_d)
        _finish_bwd_slot_res(0, dst_tok, n_r, a0, a1, a2, False)
        _finish_bwd_slot_res(1, dst_tok + n_r, n_r, b0_i, b1_i, b2_i, False)

    def _scatter_bwd_24_res_body(g24, _):
        b0 = g24 * 24
        deg24_buf[...] = lax.dot_general(
            dout_ref[pl.ds(b0, 24), :, :].reshape(24 * _SEQ_PAD, W),
            wout,
            (((1,), (0,)), ((), ())),
            **dot_kw,
        ).astype(mat_dtype)
        for c8 in range(3):
            for t0, t1 in t_chunks:
                h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                    h_all_ref[t0:t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                )
        p24 = _pack_scatter_meta_n(
            ev_ref[pl.ds(b0, 24), :],
            lens_ref[pl.ds(b0, 24), :],
            t_total=t_eff,
            retro_residual=True,
        )
        _run_dual_3g_bwd_pair_res(b0, p24, 0, 0, 1, 2, 3, 4, 5)
        _run_dual_3g_bwd_pair_res(b0 + 6, p24, 240, 6, 7, 8, 9, 10, 11)
        _run_dual_3g_bwd_pair_res(b0 + 12, p24, 480, 12, 13, 14, 15, 16, 17)
        _run_dual_3g_bwd_pair_res(b0 + 18, p24, 720, 18, 19, 20, 21, 22, 23)
        dwout_acc[...] = dwout_acc[...] + lax.dot_general(
            dout_ref[pl.ds(b0, 24), :, :].reshape(24 * _SEQ_PAD, W),
            eg24_buf[...],
            (((0,), (0,)), ((), ())),
            **dot_kw,
        )
        for c8 in range(3):
            for t0, t1 in t_chunks:
                dh_buf[t0:t1, pl.ds(b0 + c8 * 8, 8), :] = jnp.swapaxes(
                    dh_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :], 0, 1
                )

    @pl.when(n_act_chunks > 0)
    def _run_phase1_res_bwd():
        lax.fori_loop(0, n_24, _scatter_bwd_24_res_body, None)

        b_tail = n_24 * 24
        rem = bt - b_tail
        deg24_buf[0 : rem * _SEQ_PAD, :] = lax.dot_general(
            dout_ref[b_tail:bt, :, :].reshape(rem * _SEQ_PAD, W),
            wout,
            (((1,), (0,)), ((), ())),
            **dot_kw,
        ).astype(mat_dtype)
        for c8 in range(rem // 8):
            for t0, t1 in t_chunks:
                h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                    h_all_ref[t0:t1, pl.ds(b_tail + c8 * 8, 8), :], 0, 1
                )
        p_tail = _pack_scatter_meta_n(
            ev_ref[b_tail:bt, :],
            lens_ref[b_tail:bt, :],
            t_total=t_eff,
            retro_residual=True,
        )
        n_r2 = 2 * _SEQ_PAD  # 80
        if rem == 16:
            _run_dual_3g_bwd_pair_res(b_tail, p_tail, 0, 0, 1, 2, 3, 4, 5)
            _run_dual_3g_bwd_pair_res(b_tail + 6, p_tail, 240, 6, 7, 8, 9, 10, 11)
            c_r12 = _build_a_both_3g_T_into(
                p_tail,
                12,
                13,
                None,
                sc_shift,
                sc_mask,
                sc_target,
                gm0_f,
                gm1_f,
                gm2_f,
                z40_u32,
                z8_u32,
                h_stage,
                z_t_h,
                ab_buf,
                hp_buf,
                0,
                t_total=t_eff,
                mat_dtype=mat_dtype,
                retro_residual=True,
                ab_retro_buf=ab_retro_buf,
            )
            assert c_r12 is not None
            _accum_dw_censor_triplet(b_tail + 12, c_r12, 2, n_r2, z48_d)
            c_r14 = _build_a_both_3g_T_into(
                p_tail,
                14,
                15,
                None,
                sc_shift,
                sc_mask,
                sc_target,
                gm0_f,
                gm1_f,
                gm2_f,
                z40_u32,
                z8_u32,
                h_stage,
                z_t_h,
                ab_buf,
                hp_buf,
                1,
                t_total=t_eff,
                mat_dtype=mat_dtype,
                retro_residual=True,
                ab_retro_buf=ab_retro_buf,
            )
            assert c_r14 is not None
            _accum_dw_censor_triplet(b_tail + 14, c_r14, 2, n_r2, z48_d)
            _finish_bwd_slot_res(0, 480, n_r2, 12, 13, None, True)
            _finish_bwd_slot_res(1, 560, n_r2, 14, 15, None, True)
            dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                dout_ref[b_tail:bt, :, :].reshape(16 * _SEQ_PAD, W),
                eg24_buf[0 : 16 * _SEQ_PAD, :],
                (((0,), (0,)), ((), ())),
                **dot_kw,
            )
        elif rem == 8:
            _run_dual_3g_bwd_pair_res(b_tail, p_tail, 0, 0, 1, 2, 3, 4, 5)
            c_r6 = _build_a_both_3g_T_into(
                p_tail,
                6,
                7,
                None,
                sc_shift,
                sc_mask,
                sc_target,
                gm0_f,
                gm1_f,
                gm2_f,
                z40_u32,
                z8_u32,
                h_stage,
                z_t_h,
                ab_buf,
                hp_buf,
                0,
                t_total=t_eff,
                mat_dtype=mat_dtype,
                retro_residual=True,
                ab_retro_buf=ab_retro_buf,
            )
            assert c_r6 is not None
            _accum_dw_censor_triplet(b_tail + 6, c_r6, 2, n_r2, z48_d)
            _finish_bwd_slot_res(0, 240, n_r2, 6, 7, None, True)
            dwout_acc[...] = dwout_acc[...] + lax.dot_general(
                dout_ref[b_tail:bt, :, :].reshape(8 * _SEQ_PAD, W),
                eg24_buf[0 : 8 * _SEQ_PAD, :],
                (((0,), (0,)), ((), ())),
                **dot_kw,
            )
        else:
            raise ValueError(f"Unsupported Event-GRU bt={bt} (expected bt in {{32, 64, 128, 256}})")

        for c8 in range(rem // 8):
            for t0, t1 in t_chunks:
                dh_buf[t0:t1, pl.ds(b_tail + c8 * 8, 8), :] = jnp.swapaxes(
                    dh_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :], 0, 1
                )
