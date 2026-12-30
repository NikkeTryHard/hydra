from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SUPPORTED_T_TOTALS,
    _T_CHUNK,
    _lp_kw,
    _resolve_interpret_arg,
    _sum_v,
    _tile_max_len_i32,
    _zero_2d_tiled,
)


def _gru_tb_bwd_vpu_cohort(
    xg_ref,
    u_buf,
    dh_ref,
    hprev_buf,
    dxg_out,
    dpreh_buf,
    dh_z_ref,
    dh_u_ref,
    db_regs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    lens_ref,
    b_r1: jax.Array,
    b_z1: jax.Array,
    bh_n1: jax.Array,
    bx_n1: jax.Array,
    *,
    k: Any,
    sk: Any,
    t_abs: Any,
    c_off: int,
    cohort_bt: int,
    v_tile: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-spill `(v_tile, 128)` cohort Bwd GRU step with pure register bias accumulation."""
    dbr, dbz, dbn, dbhn = db_regs
    for sub in range(0, cohort_bt, v_tile):
        s_c = slice(sub, sub + v_tile)
        s_b = slice(c_off + sub, c_off + sub + v_tile)
        s_sk = pl.ds(sk * cohort_bt + sub, v_tile)
        s_k = pl.ds(k * cohort_bt + sub, v_tile)

        dh_sum = dh_ref[k, s_b, :].astype(jnp.float32) + dh_z_ref[s_c, :] + dh_u_ref[s_c, :]
        dh_tot = jnp.where(t_abs < lens_ref[s_b, :], dh_sum, 0.0)

        z = jax.nn.sigmoid(
            (xg_ref[k, s_b, 128:256].astype(jnp.float32) + b_z1) + u_buf[s_sk, 128:256]
        )
        dh_z = dh_tot * z
        dh_z_ref[s_c, :] = dh_z
        dh_1mz = dh_tot - dh_z
        dz_scale = dh_z * (1.0 - z)

        r = jax.nn.sigmoid((xg_ref[k, s_b, 0:128].astype(jnp.float32) + b_r1) + u_buf[s_sk, 0:128])
        hn_in = u_buf[s_sk, 256:384] + bh_n1
        n = jnp.tanh((r * hn_in + bx_n1) + xg_ref[k, s_b, 256:384].astype(jnp.float32))

        h_prev = hprev_buf[s_k, :].astype(jnp.float32)
        dz_pre = dz_scale * (h_prev - n)
        dz_m = dz_pre.astype(jnp.bfloat16)
        dxg_out[k, s_b, 128:256] = dz_m
        dpreh_buf[s_k, 128:256] = dz_m
        dbz = dbz + _sum_v(dz_pre)

        dn_pre = dh_1mz * (1.0 - n * n)
        dxg_out[k, s_b, 256:384] = dn_pre.astype(jnp.bfloat16)
        dbn = dbn + _sum_v(dn_pre)

        dhn_pre = dn_pre * r
        dpreh_buf[s_k, 256:384] = dhn_pre.astype(jnp.bfloat16)
        dbhn = dbhn + _sum_v(dhn_pre)

        dr_pre = dhn_pre * hn_in * (1.0 - r)
        dr_m = dr_pre.astype(jnp.bfloat16)
        dxg_out[k, s_b, 0:128] = dr_m
        dpreh_buf[s_k, 0:128] = dr_m
        dbr = dbr + _sum_v(dr_pre)
    return dbr, dbz, dbn, dbhn


def _gru_bwd_pallas(
    xg_tb: jax.Array,  # [T, B_pad, 384] bf16
    h_all_tb: jax.Array,  # [T, B_pad, 128] bf16
    h_bnd_tb: jax.Array,  # [n_chunks, B_pad, 128] bf16 (exact chunk-entry h_{t_base-1})
    dh_all_tb: jax.Array,  # [T, B_pad, 128] bf16
    wh_bf: jax.Array,  # [128, 384] bf16
    bx_8: jax.Array,  # [8, 384] f32
    bh_8: jax.Array,  # [8, 384] f32
    lens_128: jax.Array,  # [B_pad, 128] i32
    *,
    bt: int,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
):
    t_total = int(xg_tb.shape[0])
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU T={t_total}"
    n_chunks = t_total // _T_CHUNK
    B_pad = xg_tb.shape[1]
    n_b = B_pad // bt
    dual256 = bt == 512
    cohort_bt = 256 if dual256 else bt
    v_tile = min(32, cohort_bt)
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_total)

    def _bwd_kernel(*refs):
        (
            xg_ref,
            h_ref,
            hbnd_ref,
            dh_ref,
            wh_ref,
            bx_ref,
            bh_ref,
            lens_ref,
            tile_max_len_ref,
        ) = refs[0:9]
        dxg_out, dwh_out, dbx_out, dbh_out = refs[9:13]
        if dual256:
            (
                dh_z_a,
                dh_z_b,
                dh_u_a,
                dh_u_b,
                dwh_acc,
                db4_acc,
                hprev_a,
                hprev_b,
                dpreh_a,
                dpreh_b,
                u_a_buf,
                u_b_buf,
                wh_t_buf,
            ) = refs[13:26]
        else:
            (
                dh_z_buf,
                dh_u_buf,
                dwh_acc,
                db4_acc,
                hprev_buf,
                dpreh_buf,
                u_buf,
                wh_t_buf,
            ) = refs[13:21]

        bi = pl.program_id(0)
        rc = pl.program_id(1)
        t_base = (n_chunks - 1 - rc) * _T_CHUNK
        max_len = tile_max_len_ref[bi]
        c_step = min(64, cohort_bt)
        z_step = min(32, cohort_bt)
        z_dxg = jnp.zeros((z_step, 128), dtype=jnp.bfloat16)

        @pl.when((bi == 0) & (rc == 0))
        def _init_global():
            dwh_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            for slot in range(4):
                db4_acc[slot, :, :] = jnp.zeros((8, 128), dtype=jnp.float32)
            wh_t_buf[...] = jnp.swapaxes(wh_ref[...], 0, 1)

        @pl.when(rc == 0)
        def _init_seq():
            if dual256:
                _zero_2d_tiled(dh_z_a, 256, 128, jnp.float32)
                _zero_2d_tiled(dh_z_b, 256, 128, jnp.float32)
                _zero_2d_tiled(dh_u_a, 256, 128, jnp.float32)
                _zero_2d_tiled(dh_u_b, 256, 128, jnp.float32)
            else:
                _zero_2d_tiled(dh_z_buf, bt, 128, jnp.float32)
                _zero_2d_tiled(dh_u_buf, bt, 128, jnp.float32)

        @pl.when(t_base >= max_len)
        def _skip_inactive_bwd():
            for k in range(_T_CHUNK):
                for r0 in range(0, bt, z_step):
                    s_r = slice(r0, r0 + z_step)
                    dxg_out[k, s_r, 0:128] = z_dxg
                    dxg_out[k, s_r, 128:256] = z_dxg
                    dxg_out[k, s_r, 256:384] = z_dxg

        @pl.when(t_base < max_len)
        def _run_active_bwd():
            wh = wh_ref[...]
            wh_t = wh_t_buf[...]
            bx_r1 = bx_ref[:, 0:128][0:1, :]
            bx_z1 = bx_ref[:, 128:256][0:1, :]
            bx_n1 = bx_ref[:, 256:384][0:1, :]
            bh_r1 = bh_ref[:, 0:128][0:1, :]
            bh_z1 = bh_ref[:, 128:256][0:1, :]
            bh_n1 = bh_ref[:, 256:384][0:1, :]
            b_r1 = bx_r1 + bh_r1
            b_z1 = bx_z1 + bh_z1

            if dual256:
                for r0 in range(0, 256, c_step):
                    hprev_a[r0 : r0 + c_step, :] = hbnd_ref[0, r0 : r0 + c_step, :]
                    hprev_b[r0 : r0 + c_step, :] = hbnd_ref[0, 256 + r0 : 256 + r0 + c_step, :]
                for k in range(1, _T_CHUNK):
                    for r0 in range(0, 256, c_step):
                        dst_c = slice(k * 256 + r0, k * 256 + r0 + c_step)
                        hprev_a[dst_c, :] = h_ref[k - 1, r0 : r0 + c_step, :]
                        hprev_b[dst_c, :] = h_ref[k - 1, 256 + r0 : 256 + r0 + c_step, :]
            else:
                for r0 in range(0, bt, c_step):
                    hprev_buf[r0 : r0 + c_step, :] = hbnd_ref[0, r0 : r0 + c_step, :]
                for k in range(1, _T_CHUNK):
                    for r0 in range(0, bt, c_step):
                        hprev_buf[k * bt + r0 : k * bt + r0 + c_step, :] = h_ref[
                            k - 1, r0 : r0 + c_step, :
                        ]

            def _bwd_step_k(
                k: Any,
                sk: Any,
                db_regs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                t_abs = t_base + k
                if dual256:
                    db_regs = _gru_tb_bwd_vpu_cohort(
                        xg_ref,
                        u_a_buf,
                        dh_ref,
                        hprev_a,
                        dxg_out,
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
                        cohort_bt=256,
                        v_tile=v_tile,
                    )
                    dh_u_a[...] = lax.dot_general(
                        dpreh_a[pl.ds(k * 256, 256), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    db_regs = _gru_tb_bwd_vpu_cohort(
                        xg_ref,
                        u_b_buf,
                        dh_ref,
                        hprev_b,
                        dxg_out,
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
                        c_off=256,
                        cohort_bt=256,
                        v_tile=v_tile,
                    )
                    dh_u_b[...] = lax.dot_general(
                        dpreh_b[pl.ds(k * 256, 256), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                else:
                    db_regs = _gru_tb_bwd_vpu_cohort(
                        xg_ref,
                        u_buf,
                        dh_ref,
                        hprev_buf,
                        dxg_out,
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
                        c_off=0,
                        cohort_bt=bt,
                        v_tile=v_tile,
                    )
                    dh_u_buf[...] = lax.dot_general(
                        dpreh_buf[pl.ds(k * bt, bt), :],
                        wh_t,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                return db_regs

            z8 = jnp.zeros((8, 128), dtype=jnp.float32)

            @pl.when(t_base + _T_CHUNK <= max_len)
            def _bwd_full8():
                db_regs = (z8, z8, z8, z8)
                for sub_off in (4, 0):
                    if dual256:
                        u_a_buf[...] = lax.dot_general(
                            hprev_a[pl.ds(sub_off * 256, 4 * 256), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        u_b_buf[...] = lax.dot_general(
                            hprev_b[pl.ds(sub_off * 256, 4 * 256), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                    else:
                        u_buf[...] = lax.dot_general(
                            hprev_buf[pl.ds(sub_off * bt, 4 * bt), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                    for rev_s in range(4):
                        sk = 3 - rev_s
                        db_regs = _bwd_step_k(sub_off + sk, sk, db_regs)
                dbr, dbz, dbn, dbhn = db_regs
                db4_acc[0, :, :] = db4_acc[0, :, :] + dbr
                db4_acc[1, :, :] = db4_acc[1, :, :] + dbz
                db4_acc[2, :, :] = db4_acc[2, :, :] + dbn
                db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn

            @pl.when(t_base + _T_CHUNK > max_len)
            def _bwd_partial_tail():
                rem_steps = max_len - t_base

                def _zero_tail_dpre(k, _):
                    for r0 in range(0, bt, z_step):
                        s_r = slice(r0, r0 + z_step)
                        dxg_out[k, s_r, 0:128] = z_dxg
                        dxg_out[k, s_r, 128:256] = z_dxg
                        dxg_out[k, s_r, 256:384] = z_dxg
                    if dual256:
                        for r0 in range(0, 256, z_step):
                            s_k = pl.ds(k * 256 + r0, z_step)
                            dpreh_a[s_k, 0:128] = z_dxg
                            dpreh_a[s_k, 128:256] = z_dxg
                            dpreh_a[s_k, 256:384] = z_dxg
                            dpreh_b[s_k, 0:128] = z_dxg
                            dpreh_b[s_k, 128:256] = z_dxg
                            dpreh_b[s_k, 256:384] = z_dxg
                    else:
                        for r0 in range(0, bt, z_step):
                            s_k = pl.ds(k * bt + r0, z_step)
                            dpreh_buf[s_k, 0:128] = z_dxg
                            dpreh_buf[s_k, 128:256] = z_dxg
                            dpreh_buf[s_k, 256:384] = z_dxg

                lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_dpre, None)

                n_hi = jnp.maximum(rem_steps - jnp.int32(4), jnp.int32(0))
                n_lo = jnp.minimum(rem_steps, jnp.int32(4))

                @pl.when(n_hi > 0)
                def _hoist_hi():
                    if dual256:
                        u_a_buf[...] = lax.dot_general(
                            hprev_a[pl.ds(4 * 256, 4 * 256), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        u_b_buf[...] = lax.dot_general(
                            hprev_b[pl.ds(4 * 256, 4 * 256), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                    else:
                        u_buf[...] = lax.dot_general(
                            hprev_buf[pl.ds(4 * bt, 4 * bt), :],
                            wh,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )

                def _hi_step(rev_s, db_regs):
                    sk = n_hi - jnp.int32(1) - rev_s
                    return _bwd_step_k(jnp.int32(4) + sk, sk, db_regs)

                db_regs = lax.fori_loop(0, n_hi, _hi_step, (z8, z8, z8, z8))

                if dual256:
                    u_a_buf[...] = lax.dot_general(
                        hprev_a[pl.ds(0, 4 * 256), :],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    u_b_buf[...] = lax.dot_general(
                        hprev_b[pl.ds(0, 4 * 256), :],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                else:
                    u_buf[...] = lax.dot_general(
                        hprev_buf[pl.ds(0, 4 * bt), :],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )

                def _lo_step(rev_s, db_regs):
                    sk = n_lo - jnp.int32(1) - rev_s
                    return _bwd_step_k(sk, sk, db_regs)

                dbr, dbz, dbn, dbhn = lax.fori_loop(0, n_lo, _lo_step, db_regs)
                db4_acc[0, :, :] = db4_acc[0, :, :] + dbr
                db4_acc[1, :, :] = db4_acc[1, :, :] + dbz
                db4_acc[2, :, :] = db4_acc[2, :, :] + dbn
                db4_acc[3, :, :] = db4_acc[3, :, :] + dbhn

            if dual256:
                dwh_a = lax.dot_general(
                    hprev_a[...],
                    dpreh_a[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                dwh_b = lax.dot_general(
                    hprev_b[...],
                    dpreh_b[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                dwh_acc[...] = dwh_acc[...] + (dwh_a + dwh_b)
            else:
                dwh_acc[...] = dwh_acc[...] + lax.dot_general(
                    hprev_buf[...],
                    dpreh_buf[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

        @pl.when((bi == n_b - 1) & (rc == n_chunks - 1))
        def _flush():
            dwh_out[...] = dwh_acc[...]
            dbx_out[:, 0:128] = db4_acc[0, :, :]
            dbx_out[:, 128:256] = db4_acc[1, :, :]
            dbx_out[:, 256:384] = db4_acc[2, :, :]
            dbh_out[:, 0:128] = db4_acc[0, :, :]
            dbh_out[:, 128:256] = db4_acc[1, :, :]
            dbh_out[:, 256:384] = db4_acc[3, :, :]

    scratch_shapes: tuple[Any, ...]
    if dual256:
        scratch_shapes = (
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((128, 384), jnp.float32),
            pltpu.VMEM((4, 8, 128), jnp.float32),
            pltpu.VMEM((_T_CHUNK * 256, 128), jnp.bfloat16),
            pltpu.VMEM((_T_CHUNK * 256, 128), jnp.bfloat16),
            pltpu.VMEM((_T_CHUNK * 256, 384), jnp.bfloat16),
            pltpu.VMEM((_T_CHUNK * 256, 384), jnp.bfloat16),
            pltpu.VMEM((4 * 256, 384), jnp.float32),
            pltpu.VMEM((4 * 256, 384), jnp.float32),
            pltpu.VMEM((384, 128), jnp.bfloat16),
        )
    else:
        scratch_shapes = (
            pltpu.VMEM((bt, 128), jnp.float32),
            pltpu.VMEM((bt, 128), jnp.float32),
            pltpu.VMEM((128, 384), jnp.float32),
            pltpu.VMEM((4, 8, 128), jnp.float32),
            pltpu.VMEM((_T_CHUNK * bt, 128), jnp.bfloat16),
            pltpu.VMEM((_T_CHUNK * bt, 384), jnp.bfloat16),
            pltpu.VMEM((4 * bt, 384), jnp.float32),
            pltpu.VMEM((384, 128), jnp.bfloat16),
        )

    interpret_arg = _resolve_interpret_arg(interpret)
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_event_gru_tb_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((t_total, B_pad, 384), jnp.bfloat16),
            jax.ShapeDtypeStruct((128, 384), jnp.float32),
            jax.ShapeDtypeStruct((8, 384), jnp.float32),
            jax.ShapeDtypeStruct((8, 384), jnp.float32),
        ),
        grid=(n_b, n_chunks),
        in_specs=[
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, rc: (n_chunks - 1 - rc, bi, 0)),
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, rc: (n_chunks - 1 - rc, bi, 0)),
            pl.BlockSpec((1, bt, 128), lambda bi, rc: (n_chunks - 1 - rc, bi, 0)),
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, rc: (n_chunks - 1 - rc, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((bt, 128), lambda bi, rc: (bi, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, rc: (n_chunks - 1 - rc, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary", "arbitrary"),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=bool(interpret),
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(xg_tb, h_all_tb, h_bnd_tb, dh_all_tb, wh_bf, bx_8, bh_8, lens_128, tile_max_len)
