from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _T_CHUNK,
    _gru_fused_bwd_vpu_cohort,
    _sum_v,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Dual256BwdRefs


def _make_dual256_bwd_chunk_body(refs: Dual256BwdRefs) -> Any:
    _fill_oh_x0_slot = refs._fill_oh_x0_slot
    b1 = refs.b1
    b2 = refs.b2
    b_r1 = refs.b_r1
    b_z1 = refs.b_z1
    bh_n1 = refs.bh_n1
    bx_n1 = refs.bx_n1
    c2_a = refs.c2_a
    c2_b = refs.c2_b
    db4_acc = refs.db4_acc
    dc2_buf = refs.dc2_buf
    ddw1b_acc = refs.ddw1b_acc
    ddw1w_acc = refs.ddw1w_acc
    ddw2b_acc = refs.ddw2b_acc
    ddw2w_acc = refs.ddw2w_acc
    demb_acc = refs.demb_acc
    dh_buf = refs.dh_buf
    dh_u_a = refs.dh_u_a
    dh_u_b = refs.dh_u_b
    dh_z_a = refs.dh_z_a
    dh_z_b = refs.dh_z_b
    dot_kw = refs.dot_kw
    dpreh_a = refs.dpreh_a
    dpreh_b = refs.dpreh_b
    dprex_a = refs.dprex_a
    dprex_b = refs.dprex_b
    dwh_acc = refs.dwh_acc
    dwx_acc = refs.dwx_acc
    h_tile_buf = refs.h_tile_buf
    half_bt = refs.half_bt
    hist_a = refs.hist_a
    hist_b = refs.hist_b
    hprev_a = refs.hprev_a
    hprev_b = refs.hprev_b
    lens_ref = refs.lens_ref
    mat_dtype = refs.mat_dtype
    max_len = refs.max_len
    n_act_chunks = refs.n_act_chunks
    oh128_win = refs.oh128_win
    p1_chunk = refs.p1_chunk
    p2_chunk = refs.p2_chunk
    stripe_a = refs.stripe_a
    stripe_b = refs.stripe_b
    u_a_buf = refs.u_a_buf
    u_b_buf = refs.u_b_buf
    w1 = refs.w1
    w2 = refs.w2
    wh = refs.wh
    wh_t = refs.wh_t
    wx = refs.wx
    wx_t = refs.wx_t
    x0_win = refs.x0_win
    xg_a_buf = refs.xg_a_buf
    xg_b_buf = refs.xg_b_buf
    z32_f = refs.z32_f
    z32_m = refs.z32_m
    z64_m = refs.z64_m
    z8 = refs.z8

    def _chunk_bwd_body(rc, _):
        ci = n_act_chunks - jnp.int32(1) - rc
        t_base = ci * _T_CHUNK
        prev_idx = jnp.maximum(t_base - jnp.int32(1), jnp.int32(0))
        cur_slot = rc & jnp.int32(1)
        prev_slot = jnp.int32(1) - cur_slot
        n_fill = (rc == jnp.int32(0)).astype(jnp.int32) + (ci > jnp.int32(0)).astype(jnp.int32)

        def _do_fill(fi, _):
            is_init = (rc == jnp.int32(0)) & (fi == jnp.int32(0))
            f_slot = jnp.where(is_init, cur_slot, prev_slot)
            f_chunk = jnp.where(is_init, ci, ci - jnp.int32(1))
            _fill_oh_x0_slot(f_slot, f_chunk)

        lax.fori_loop(0, n_fill, _do_fill, None)

        # 3.0 Sliding-Window DWConv1 -> DWConv2 remat into p1_chunk, p2_chunk, c2_a/b
        for c_off, win_off, c2_dst in (
            (0, 0, c2_a),
            (half_bt, _T_CHUNK * half_bt, c2_b),
        ):

            def _remat_conv_stripe(si, _, _c_off=c_off, _win_off=win_off, _c2_dst=c2_dst):
                r0 = si * 32
                b_s = pl.ds(_c_off + r0, 32)

                @pl.when(ci > 0)
                def _halo_prev():
                    x_m4 = x0_win[prev_slot, pl.ds(_win_off + 0 * half_bt + r0, 32), :]
                    x_m3 = x0_win[prev_slot, pl.ds(_win_off + 1 * half_bt + r0, 32), :]
                    x_m2 = x0_win[prev_slot, pl.ds(_win_off + 2 * half_bt + r0, 32), :]
                    x_m1 = x0_win[prev_slot, pl.ds(_win_off + 3 * half_bt + r0, 32), :]
                    for jh in range(4):
                        x_k = x0_win[prev_slot, pl.ds(_win_off + (4 + jh) * half_bt + r0, 32), :]
                        p1_h = b1 + x_m4 * w1[0]
                        p1_h = p1_h + x_m3 * w1[1]
                        p1_h = p1_h + x_m2 * w1[2]
                        p1_h = p1_h + x_m1 * w1[3]
                        p1_h = p1_h + x_k * w1[4]
                        stripe_b[jh, :, :] = jax.nn.silu(p1_h)
                        stripe_b[4 + jh, :, :] = x_k
                        x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k

                @pl.when(ci == 0)
                def _halo_zero():
                    for jh in range(8):
                        stripe_b[jh, :, :] = z32_f

                x_m4 = stripe_b[4, :, :]
                x_m3 = stripe_b[5, :, :]
                x_m2 = stripe_b[6, :, :]
                x_m1 = stripe_b[7, :, :]
                for k in range(_T_CHUNK):
                    x_k = x0_win[cur_slot, pl.ds(_win_off + k * half_bt + r0, 32), :]
                    p1_k = b1 + x_m4 * w1[0]
                    p1_k = p1_k + x_m3 * w1[1]
                    p1_k = p1_k + x_m2 * w1[2]
                    p1_k = p1_k + x_m1 * w1[3]
                    p1_k = p1_k + x_k * w1[4]
                    p1_chunk[k, b_s, :] = p1_k.astype(mat_dtype)
                    stripe_a[k, :, :] = jax.nn.silu(p1_k)
                    x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k

                c1_m4 = stripe_b[0, :, :]
                c1_m3 = stripe_b[1, :, :]
                c1_m2 = stripe_b[2, :, :]
                c1_m1 = stripe_b[3, :, :]
                lens_s = lens_ref[b_s, :]
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    c1_k = stripe_a[k, :, :]
                    p2_k = b2 + c1_m4 * w2[0]
                    p2_k = p2_k + c1_m3 * w2[1]
                    p2_k = p2_k + c1_m2 * w2[2]
                    p2_k = p2_k + c1_m1 * w2[3]
                    p2_k = p2_k + c1_k * w2[4]
                    p2_chunk[k, b_s, :] = p2_k.astype(mat_dtype)
                    c2_k = jnp.where(t_abs < lens_s, jax.nn.silu(p2_k), 0.0)
                    _c2_dst[pl.ds(k * half_bt + r0, 32), :] = c2_k.astype(mat_dtype)
                    c1_m4, c1_m3, c1_m2, c1_m1 = c1_m3, c1_m2, c1_m1, c1_k

            lax.fori_loop(0, half_bt // 32, _remat_conv_stripe, None)

        # 3.1 Stage disjoint hprev_a / hprev_b [8*256, 128]
        for k in range(_T_CHUNK):
            for r0 in range(0, half_bt, 64):
                sa = slice(r0, r0 + 64)
                sb = slice(half_bt + r0, half_bt + r0 + 64)
                dst_c = slice(k * half_bt + r0, k * half_bt + r0 + 64)
                if k == 0:
                    hprev_a[dst_c, :] = jnp.where(t_base > 0, h_tile_buf[prev_idx, sa, :], z64_m)
                    hprev_b[dst_c, :] = jnp.where(t_base > 0, h_tile_buf[prev_idx, sb, :], z64_m)
                else:
                    hprev_a[dst_c, :] = h_tile_buf[t_base + k - 1, sa, :]
                    hprev_b[dst_c, :] = h_tile_buf[t_base + k - 1, sb, :]

        def _dual256_bwd_step(
            k: Any,
            sk: Any,
            db_regs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            t_abs = t_base + k
            db_regs = _gru_fused_bwd_vpu_cohort(
                xg_a_buf,
                u_a_buf,
                dh_buf,
                hprev_a,
                dprex_a,
                dpreh_a,
                dh_z_a,
                dh_u_a,
                db_regs,
                lens_ref,
                b_r1,
                b_z1,
                bh_n1,
                bx_n1,
                k=k,
                sk=sk,
                t_abs=t_abs,
                c_off=0,
                half_bt=half_bt,
                mat_dtype=mat_dtype,
            )
            dh_u_a[...] = lax.dot_general(
                dpreh_a[pl.ds(k * half_bt, half_bt), :],
                wh_t,
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )
            db_regs = _gru_fused_bwd_vpu_cohort(
                xg_b_buf,
                u_b_buf,
                dh_buf,
                hprev_b,
                dprex_b,
                dpreh_b,
                dh_z_b,
                dh_u_b,
                db_regs,
                lens_ref,
                b_r1,
                b_z1,
                bh_n1,
                bx_n1,
                k=k,
                sk=sk,
                t_abs=t_abs,
                c_off=half_bt,
                half_bt=half_bt,
                mat_dtype=mat_dtype,
            )
            dh_u_b[...] = lax.dot_general(
                dpreh_b[pl.ds(k * half_bt, half_bt), :],
                wh_t,
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )
            return db_regs

        # 3A: Dual-256 Ping-Pong GRU Backward (full 8-step unrolled vs exact partial tail)
        @pl.when(t_base + _T_CHUNK <= max_len)
        def _bwd_full8():
            def _sub4_bwd_body(sub_i, db_regs):
                sub_off = 4 - sub_i * 4
                xg_a_buf[...] = lax.dot_general(
                    c2_a[pl.ds(sub_off * half_bt, 4 * half_bt), :],
                    wx,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                u_a_buf[...] = lax.dot_general(
                    hprev_a[pl.ds(sub_off * half_bt, 4 * half_bt), :],
                    wh,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                xg_b_buf[...] = lax.dot_general(
                    c2_b[pl.ds(sub_off * half_bt, 4 * half_bt), :],
                    wx,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                u_b_buf[...] = lax.dot_general(
                    hprev_b[pl.ds(sub_off * half_bt, 4 * half_bt), :],
                    wh,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                for rev_s in range(4):
                    sk = 3 - rev_s
                    db_regs = _dual256_bwd_step(sub_off + sk, sk, db_regs)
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
                for r0 in range(0, half_bt, 32):
                    s_k = pl.ds(k * half_bt + r0, 32)
                    dprex_a[s_k, 0:128] = z32_m
                    dprex_a[s_k, 128:256] = z32_m
                    dprex_a[s_k, 256:384] = z32_m
                    dprex_b[s_k, 0:128] = z32_m
                    dprex_b[s_k, 128:256] = z32_m
                    dprex_b[s_k, 256:384] = z32_m
                    dpreh_a[s_k, 0:128] = z32_m
                    dpreh_a[s_k, 128:256] = z32_m
                    dpreh_a[s_k, 256:384] = z32_m
                    dpreh_b[s_k, 0:128] = z32_m
                    dpreh_b[s_k, 128:256] = z32_m
                    dpreh_b[s_k, 256:384] = z32_m

            lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_dpre, None)

            n_hi = jnp.maximum(rem_steps - jnp.int32(4), jnp.int32(0))
            n_lo = jnp.minimum(rem_steps, jnp.int32(4))

            @pl.when(n_hi > 0)
            def _hoist_hi():
                xg_a_buf[...] = lax.dot_general(
                    c2_a[pl.ds(4 * half_bt, 4 * half_bt), :],
                    wx,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                u_a_buf[...] = lax.dot_general(
                    hprev_a[pl.ds(4 * half_bt, 4 * half_bt), :],
                    wh,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                xg_b_buf[...] = lax.dot_general(
                    c2_b[pl.ds(4 * half_bt, 4 * half_bt), :],
                    wx,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                u_b_buf[...] = lax.dot_general(
                    hprev_b[pl.ds(4 * half_bt, 4 * half_bt), :],
                    wh,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )

            def _hi_step(rev_s, db_regs):
                sk = n_hi - jnp.int32(1) - rev_s
                return _dual256_bwd_step(jnp.int32(4) + sk, sk, db_regs)

            db_regs = lax.fori_loop(0, n_hi, _hi_step, (z8, z8, z8, z8))

            xg_a_buf[...] = lax.dot_general(
                c2_a[pl.ds(0, 4 * half_bt), :], wx, (((1,), (0,)), ((), ())), **dot_kw
            )
            u_a_buf[...] = lax.dot_general(
                hprev_a[pl.ds(0, 4 * half_bt), :], wh, (((1,), (0,)), ((), ())), **dot_kw
            )
            xg_b_buf[...] = lax.dot_general(
                c2_b[pl.ds(0, 4 * half_bt), :], wx, (((1,), (0,)), ((), ())), **dot_kw
            )
            u_b_buf[...] = lax.dot_general(
                hprev_b[pl.ds(0, 4 * half_bt), :], wh, (((1,), (0,)), ((), ())), **dot_kw
            )

            def _lo_step(rev_s, db_regs):
                sk = n_lo - jnp.int32(1) - rev_s
                return _dual256_bwd_step(sk, sk, db_regs)

            dbr_c, dbz_c, dbn_c, dbhn_c = lax.fori_loop(0, n_lo, _lo_step, db_regs)
            db4_acc[0, :, :] = db4_acc[0, :, :] + dbr_c
            db4_acc[1, :, :] = db4_acc[1, :, :] + dbz_c
            db4_acc[2, :, :] = db4_acc[2, :, :] + dbn_c
            db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn_c

        # 3B: Dual-MXU Chunk-level GEMMs for dwh_a||dwh_b and dwx_a||dwx_b
        dwh_a = lax.dot_general(hprev_a[...], dpreh_a[...], (((0,), (0,)), ((), ())), **dot_kw)
        dwh_b = lax.dot_general(hprev_b[...], dpreh_b[...], (((0,), (0,)), ((), ())), **dot_kw)
        dwh_acc[...] = dwh_acc[...] + (dwh_a + dwh_b)
        dwx_a = lax.dot_general(c2_a[...], dprex_a[...], (((0,), (0,)), ((), ())), **dot_kw)
        dwx_b = lax.dot_general(c2_b[...], dprex_b[...], (((0,), (0,)), ((), ())), **dot_kw)
        dwx_acc[...] = dwx_acc[...] + (dwx_a + dwx_b)

        # 3C + 3D: Cohort-by-cohort dc2 -> DWConv2/1 Bwd -> dx0 (reusing c2_a/b) -> demb
        for c_off, win_off, dprex_c, dx0_c in (
            (0, 0, dprex_a, c2_a),
            (half_bt, _T_CHUNK * half_bt, dprex_b, c2_b),
        ):
            for h4 in (0, 4):
                dc2_buf[pl.ds(h4 * half_bt, 4 * half_bt), :] = lax.dot_general(
                    dprex_c[pl.ds(h4 * half_bt, 4 * half_bt), :],
                    wx_t,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )

            def _conv_bwd_stripe(si, _, _c_off=c_off, _win_off=win_off, _dx0_c=dx0_c):
                r0 = si * 32
                b_s = pl.ds(_c_off + r0, 32)
                lens_s = lens_ref[b_s, :]

                for j in range(4):
                    stripe_a[8 + j, :, :] = hist_a[j, b_s, :]
                    stripe_b[8 + j, :, :] = hist_b[j, b_s, :]

                db2_s = z8
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    p2_k = p2_chunk[k, b_s, :].astype(jnp.float32)
                    sig2 = jax.nn.sigmoid(p2_k)
                    dsilu2 = sig2 * (1.0 + p2_k * (1.0 - sig2))
                    dp2_k = jnp.where(
                        t_abs < lens_s,
                        dc2_buf[pl.ds(k * half_bt + r0, 32), :] * dsilu2,
                        0.0,
                    )
                    stripe_a[k, :, :] = dp2_k
                    db2_s = db2_s + _sum_v(dp2_k)
                ddw2b_acc[...] = ddw2b_acc[...] + db2_s

                dw2_s = [z8, z8, z8, z8, z8]
                db1_s = z8
                for k in range(_T_CHUNK):
                    p1_k = p1_chunk[k, b_s, :].astype(jnp.float32)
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
                    hist_a[j, b_s, :] = stripe_a[j, :, :]
                    hist_b[j, b_s, :] = stripe_b[j, :, :]

                dw1_s = [z8, z8, z8, z8, z8]
                for k in range(_T_CHUNK):
                    x0_k = x0_win[cur_slot, pl.ds(_win_off + k * half_bt + r0, 32), :]
                    d_tap0 = stripe_b[k, :, :]
                    dw1_s[4] = dw1_s[4] + _sum_v(x0_k * d_tap0)
                    dx0_k = d_tap0 * w1[4]
                    for off in range(1, 5):
                        tap = 4 - off
                        d_tap = stripe_b[k + off, :, :]
                        dw1_s[tap] = dw1_s[tap] + _sum_v(x0_k * d_tap)
                        dx0_k = dx0_k + d_tap * w1[tap]
                    _dx0_c[pl.ds(k * half_bt + r0, 32), :] = dx0_k.astype(mat_dtype)
                for j in range(5):
                    ddw1w_acc[j, :, :] = ddw1w_acc[j, :, :] + dw1_s[j]

            lax.fori_loop(0, half_bt // 32, _conv_bwd_stripe, None)

            demb_acc[...] = demb_acc[...] + lax.dot_general(
                oh128_win[cur_slot, pl.ds(win_off, _T_CHUNK * half_bt), :],
                dx0_c[...],
                (((0,), (0,)), ((), ())),
                **dot_kw,
            )

    return _chunk_bwd_body
