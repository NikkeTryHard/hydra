from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _T_CHUNK,
    _gru_fused_bwd_vpu_step,
    _sum_v,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Fused3gBwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.unpack import _unpack_oh128_chunk_into


def _make_fused_3g_bwd_remat_chunk_body(refs: Fused3gBwdRefs) -> Any:
    b1 = refs.b1
    b2 = refs.b2
    bt = refs.bt
    dc2_buf = refs.dc2_buf
    dot_kw = refs.dot_kw
    emb_128_v = refs.emb_128_v
    ev_tb_buf = refs.ev_tb_buf
    hist_a = refs.hist_a
    hist_b = refs.hist_b
    mat_dtype = refs.mat_dtype
    oh128_buf = refs.oh128_buf
    oh_mask = refs.oh_mask
    oh_shift = refs.oh_shift
    oh_target = refs.oh_target
    p1_buf = refs.p1_buf
    p2_buf = refs.p2_buf
    stripe_a = refs.stripe_a
    w1 = refs.w1
    w2 = refs.w2
    x0_buf = refs.x0_buf

    def _remat_chunk_body(ci, _):
        t_base = ci * _T_CHUNK
        row_base = t_base * bt
        _unpack_oh128_chunk_into(
            ev_tb_buf,
            oh128_buf,
            t_base,
            row_base,
            oh_shift,
            oh_mask,
            oh_target,
            bt=bt,
            mat_dtype=mat_dtype,
        )
        # Reuse dc2_buf [8*bt, 128] f32 as transient x0_chunk_buf during Phase 2
        for h4 in (0, 4):
            dc2_buf[pl.ds(h4 * bt, 4 * bt), :] = lax.dot_general(
                oh128_buf[pl.ds(row_base + h4 * bt, 4 * bt), :],
                emb_128_v,
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )

        # Stripe-outer (32, 128) DWConv1 -> DWConv2 remat (peak <= 21 VREGs, zero 3D reshapes)
        def _remat_conv_stripe(si, _):
            r0 = si * 32
            s = pl.ds(r0, 32)
            x_m4 = hist_a[0, s, :]
            x_m3 = hist_a[1, s, :]
            x_m2 = hist_a[2, s, :]
            x_m1 = hist_a[3, s, :]
            for k in range(_T_CHUNK):
                t_abs = t_base + k
                x_k = dc2_buf[pl.ds(k * bt + r0, 32), :]
                x0_buf[t_abs, s, :] = x_k.astype(mat_dtype)
                p1_k = b1 + x_m4 * w1[0]
                p1_k = p1_k + x_m3 * w1[1]
                p1_k = p1_k + x_m2 * w1[2]
                p1_k = p1_k + x_m1 * w1[3]
                p1_k = p1_k + x_k * w1[4]
                p1_buf[t_abs, s, :] = p1_k.astype(mat_dtype)
                stripe_a[k, :, :] = jax.nn.silu(p1_k)
                x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k
            hist_a[0, s, :] = x_m4
            hist_a[1, s, :] = x_m3
            hist_a[2, s, :] = x_m2
            hist_a[3, s, :] = x_m1

            c1_m4 = hist_b[0, s, :]
            c1_m3 = hist_b[1, s, :]
            c1_m2 = hist_b[2, s, :]
            c1_m1 = hist_b[3, s, :]
            for k in range(_T_CHUNK):
                t_abs = t_base + k
                c1_k = stripe_a[k, :, :]
                p2_k = b2 + c1_m4 * w2[0]
                p2_k = p2_k + c1_m3 * w2[1]
                p2_k = p2_k + c1_m2 * w2[2]
                p2_k = p2_k + c1_m1 * w2[3]
                p2_k = p2_k + c1_k * w2[4]
                p2_buf[t_abs, s, :] = p2_k.astype(mat_dtype)
                c1_m4, c1_m3, c1_m2, c1_m1 = c1_m3, c1_m2, c1_m1, c1_k
            hist_b[0, s, :] = c1_m4
            hist_b[1, s, :] = c1_m3
            hist_b[2, s, :] = c1_m2
            hist_b[3, s, :] = c1_m1

        lax.fori_loop(0, bt // 32, _remat_conv_stripe, None)

    return _remat_chunk_body


def _make_fused_3g_bwd_chunk_body(refs: Fused3gBwdRefs) -> Any:
    b_r1 = refs.b_r1
    b_z1 = refs.b_z1
    bh_n1 = refs.bh_n1
    bt = refs.bt
    bx_n1 = refs.bx_n1
    c2_buf = refs.c2_buf
    db4_acc = refs.db4_acc
    dc2_buf = refs.dc2_buf
    ddw1b_acc = refs.ddw1b_acc
    ddw1w_acc = refs.ddw1w_acc
    ddw2b_acc = refs.ddw2b_acc
    ddw2w_acc = refs.ddw2w_acc
    demb_acc = refs.demb_acc
    dh_buf = refs.dh_buf
    dh_u_buf = refs.dh_u_buf
    dh_z_buf = refs.dh_z_buf
    dot_kw = refs.dot_kw
    dpreh_buf = refs.dpreh_buf
    dprex_buf = refs.dprex_buf
    dwh_acc = refs.dwh_acc
    dwx_acc = refs.dwx_acc
    dx0_buf = refs.dx0_buf
    h_all_ref = refs.h_all_ref
    hist_a = refs.hist_a
    hist_b = refs.hist_b
    hprev_buf = refs.hprev_buf
    lens_ref = refs.lens_ref
    mat_dtype = refs.mat_dtype
    max_len = refs.max_len
    n_act_chunks = refs.n_act_chunks
    oh128_buf = refs.oh128_buf
    p1_buf = refs.p1_buf
    p2_buf = refs.p2_buf
    stripe_a = refs.stripe_a
    stripe_b = refs.stripe_b
    u_buf = refs.u_buf
    w1 = refs.w1
    w2 = refs.w2
    wh = refs.wh
    wh_t = refs.wh_t
    wx = refs.wx
    wx_t = refs.wx_t
    x0_buf = refs.x0_buf
    xg_buf = refs.xg_buf
    z_m = refs.z_m
    z_step = refs.z_step

    def _chunk_bwd_body(rc, _):
        t_base = (n_act_chunks - 1 - rc) * _T_CHUNK
        prev_idx = jnp.maximum(t_base - 1, 0)

        # Prepare contiguous single-cohort c2_buf & hprev_buf [8*bt, 128]
        for k in range(_T_CHUNK):
            t_abs = t_base + k
            for r0 in range(0, bt, z_step):
                s = slice(r0, r0 + z_step)
                dst = slice(k * bt + r0, k * bt + r0 + z_step)
                p2_s = p2_buf[t_abs, s, :].astype(jnp.float32)
                c2_buf[dst, :] = jnp.where(t_abs < lens_ref[s, :], jax.nn.silu(p2_s), 0.0).astype(
                    mat_dtype
                )
                if k == 0:
                    hprev_buf[dst, :] = jnp.where(t_base > 0, h_all_ref[prev_idx, s, :], z_m)
                else:
                    hprev_buf[dst, :] = h_all_ref[t_base + k - 1, s, :]

        # 3A: Two 4-step sub-chunks -> Dual-MXU hoisted (c2@wx || hprev@wh at M=4*bt=1024)
        # + single-cohort full-MXU dh_u + pure register-accumulated db4 + exact partial tail!
        z8 = jnp.zeros((8, 128), dtype=jnp.float32)
        z32_m = jnp.zeros((32, 128), dtype=mat_dtype)

        @pl.when(t_base + _T_CHUNK <= max_len)
        def _bwd_full8():
            def _sub4_bwd_body(sub_i, db_regs):
                sub_off = 4 - sub_i * 4
                xg_buf[...] = lax.dot_general(
                    c2_buf[pl.ds(sub_off * bt, 4 * bt), :],
                    wx,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                u_buf[...] = lax.dot_general(
                    hprev_buf[pl.ds(sub_off * bt, 4 * bt), :],
                    wh,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                for rev_s in range(4):
                    sk = 3 - rev_s
                    k = sub_off + sk
                    t_abs = t_base + k
                    db_regs = _gru_fused_bwd_vpu_step(
                        xg_buf,
                        u_buf,
                        dh_buf,
                        hprev_buf,
                        dprex_buf,
                        dpreh_buf,
                        dh_z_buf,
                        dh_u_buf,
                        db_regs,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        sk=sk,
                        t_abs=t_abs,
                        bt=bt,
                        mat_dtype=mat_dtype,
                    )
                    dh_u_buf[...] = lax.dot_general(
                        dpreh_buf[pl.ds(k * bt, bt), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )
                return db_regs

            dbr_c, dbz_c, dbn_c, dbhn_c = lax.fori_loop(0, 2, _sub4_bwd_body, (z8, z8, z8, z8))
            db4_acc[0, :, :] = db4_acc[0, :, :] + dbr_c
            db4_acc[1, :, :] = db4_acc[1, :, :] + dbz_c
            db4_acc[2, :, :] = db4_acc[2, :, :] + dbn_c
            db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn_c

        @pl.when(t_base + _T_CHUNK > max_len)
        def _bwd_tail():
            rem_steps = max_len - t_base

            def _zero_tail_dpre(k, _):
                for r0 in range(0, bt, 32):
                    s_k = pl.ds(k * bt + r0, 32)
                    dprex_buf[s_k, 0:128] = z32_m
                    dprex_buf[s_k, 128:256] = z32_m
                    dprex_buf[s_k, 256:384] = z32_m
                    dpreh_buf[s_k, 0:128] = z32_m
                    dpreh_buf[s_k, 128:256] = z32_m
                    dpreh_buf[s_k, 256:384] = z32_m

            lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_dpre, None)

            n_hi = jnp.maximum(rem_steps - jnp.int32(4), jnp.int32(0))
            n_lo = jnp.minimum(rem_steps, jnp.int32(4))

            @pl.when(n_hi > 0)
            def _hoist_hi():
                xg_buf[...] = lax.dot_general(
                    c2_buf[pl.ds(4 * bt, 4 * bt), :], wx, (((1,), (0,)), ((), ())), **dot_kw
                )
                u_buf[...] = lax.dot_general(
                    hprev_buf[pl.ds(4 * bt, 4 * bt), :], wh, (((1,), (0,)), ((), ())), **dot_kw
                )

            def _hi_step(rev_s, db_regs):
                sk = n_hi - jnp.int32(1) - rev_s
                k = jnp.int32(4) + sk
                db_regs = _gru_fused_bwd_vpu_step(
                    xg_buf,
                    u_buf,
                    dh_buf,
                    hprev_buf,
                    dprex_buf,
                    dpreh_buf,
                    dh_z_buf,
                    dh_u_buf,
                    db_regs,
                    lens_ref,
                    b_r1,
                    b_z1,
                    bh_n1,
                    bx_n1,
                    k=k,
                    sk=sk,
                    t_abs=t_base + k,
                    bt=bt,
                    mat_dtype=mat_dtype,
                )
                dh_u_buf[...] = lax.dot_general(
                    dpreh_buf[pl.ds(k * bt, bt), :],
                    wh_t,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                return db_regs

            db_regs = lax.fori_loop(0, n_hi, _hi_step, (z8, z8, z8, z8))

            xg_buf[...] = lax.dot_general(
                c2_buf[pl.ds(0, 4 * bt), :], wx, (((1,), (0,)), ((), ())), **dot_kw
            )
            u_buf[...] = lax.dot_general(
                hprev_buf[pl.ds(0, 4 * bt), :], wh, (((1,), (0,)), ((), ())), **dot_kw
            )

            def _lo_step(rev_s, db_regs):
                sk = n_lo - jnp.int32(1) - rev_s
                db_regs = _gru_fused_bwd_vpu_step(
                    xg_buf,
                    u_buf,
                    dh_buf,
                    hprev_buf,
                    dprex_buf,
                    dpreh_buf,
                    dh_z_buf,
                    dh_u_buf,
                    db_regs,
                    lens_ref,
                    b_r1,
                    b_z1,
                    bh_n1,
                    bx_n1,
                    k=sk,
                    sk=sk,
                    t_abs=t_base + sk,
                    bt=bt,
                    mat_dtype=mat_dtype,
                )
                dh_u_buf[...] = lax.dot_general(
                    dpreh_buf[pl.ds(sk * bt, bt), :],
                    wh_t,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                return db_regs

            dbr_c, dbz_c, dbn_c, dbhn_c = lax.fori_loop(0, n_lo, _lo_step, db_regs)
            db4_acc[0, :, :] = db4_acc[0, :, :] + dbr_c
            db4_acc[1, :, :] = db4_acc[1, :, :] + dbz_c
            db4_acc[2, :, :] = db4_acc[2, :, :] + dbn_c
            db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn_c

        # 3B: Chunk-level Dual-MXU GEMMs for dwh || dwx (K=8*bt=2048) and dc2_buf
        dwh_acc[...] = dwh_acc[...] + lax.dot_general(
            hprev_buf[...], dpreh_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwx_acc[...] = dwx_acc[...] + lax.dot_general(
            c2_buf[...], dprex_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        for h4 in (0, 4):
            dc2_buf[pl.ds(h4 * bt, 4 * bt), :] = lax.dot_general(
                dprex_buf[pl.ds(h4 * bt, 4 * bt), :], wx_t, (((1,), (0,)), ((), ())), **dot_kw
            )

        # 3C: Zero-spill stripe-outer (32, 128) DWConv2 + DWConv1 backward (peak <= 22 VREGs)
        def _conv_bwd_stripe(si, _):
            r0 = si * 32
            s = pl.ds(r0, 32)
            lens_s = lens_ref[s, :]

            for j in range(4):
                stripe_a[8 + j, :, :] = hist_a[j, s, :]
                stripe_b[8 + j, :, :] = hist_b[j, s, :]

            # Pass 1: dp2[0..7] & db2 (peak <= 17 VREGs)
            db2_s = z8
            for k in range(_T_CHUNK):
                t_abs = t_base + k
                p2_k = p2_buf[t_abs, s, :].astype(jnp.float32)
                sig2 = jax.nn.sigmoid(p2_k)
                dsilu2 = sig2 * (1.0 + p2_k * (1.0 - sig2))
                dp2_k = jnp.where(
                    t_abs < lens_s,
                    dc2_buf[pl.ds(k * bt + r0, 32), :] * dsilu2,
                    0.0,
                )
                stripe_a[k, :, :] = dp2_k
                db2_s = db2_s + _sum_v(dp2_k)
            ddw2b_acc[...] = ddw2b_acc[...] + db2_s

            # Pass 2: dw2[0..4], dc1, dp1[0..7] & db1 (peak <= 22 VREGs)
            dw2_s = [z8, z8, z8, z8, z8]
            db1_s = z8
            for k in range(_T_CHUNK):
                t_abs = t_base + k
                p1_k = p1_buf[t_abs, s, :].astype(jnp.float32)
                sig1 = jax.nn.sigmoid(p1_k)
                c1_k = p1_k * sig1
                dsilu1 = sig1 * (1.0 + p1_k * (1.0 - sig1))
                d_tap0 = stripe_a[k, :, :]
                dw2_s[4] = dw2_s[4] + _sum_v(c1_k * d_tap0)
                dc1_k = d_tap0 * w2[4]
                for off in range(1, 5):
                    tap = 4 - off
                    d_tap = stripe_a[k + off, :, :]
                    dw2_s[tap] = dw2_s[tap] + _sum_v(c1_k * d_tap)
                    dc1_k = dc1_k + d_tap * w2[tap]
                dp1_k = dc1_k * dsilu1
                stripe_b[k, :, :] = dp1_k
                db1_s = db1_s + _sum_v(dp1_k)
            ddw1b_acc[...] = ddw1b_acc[...] + db1_s
            for j in range(5):
                ddw2w_acc[j, :, :] = ddw2w_acc[j, :, :] + dw2_s[j]

            for j in range(4):
                hist_a[j, s, :] = stripe_a[j, :, :]
                hist_b[j, s, :] = stripe_b[j, :, :]

            # Pass 3: dw1[0..4] & dx0_buf (peak <= 18 VREGs)
            dw1_s = [z8, z8, z8, z8, z8]
            for k in range(_T_CHUNK):
                t_abs = t_base + k
                x0_k = x0_buf[t_abs, s, :].astype(jnp.float32)
                d_tap0 = stripe_b[k, :, :]
                dw1_s[4] = dw1_s[4] + _sum_v(x0_k * d_tap0)
                dx0_k = d_tap0 * w1[4]
                for off in range(1, 5):
                    tap = 4 - off
                    d_tap = stripe_b[k + off, :, :]
                    dw1_s[tap] = dw1_s[tap] + _sum_v(x0_k * d_tap)
                    dx0_k = dx0_k + d_tap * w1[tap]
                dx0_buf[pl.ds(k * bt + r0, 32), :] = dx0_k.astype(mat_dtype)
            for j in range(5):
                ddw1w_acc[j, :, :] = ddw1w_acc[j, :, :] + dw1_s[j]

        lax.fori_loop(0, bt // 32, _conv_bwd_stripe, None)

        # 3D: Chunk-level MXU GEMM for d_emb_table [128, 128] using pure-2D cached oh128_buf
        demb_acc[...] = demb_acc[...] + lax.dot_general(
            oh128_buf[pl.ds(t_base * bt, _T_CHUNK * bt), :],
            dx0_buf[...],
            (((0,), (0,)), ((), ())),
            **dot_kw,
        )

    return _chunk_bwd_body
