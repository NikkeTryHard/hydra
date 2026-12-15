"""Kernel 2 (Wave-5/6 SOL): VMEM-Pinned 72-Step Chunked Event-GRU (Native Time-Major + Zero Concat).

Wave-5/6 TPU v6e hardware upgrades over Wave-4:
- Eliminates HBM `jnp.concatenate` (`slice.28 = 0.415 ms`) in backward by emitting tiny
  `h_bnd [9, B_pad, 128]` BF16 chunk boundaries directly from `_gru_fwd_pallas`.
- Native time-major `make_event_gru_vmem_tb_op` accepts `[72, B, 384]` BF16 + `lens [B]` i32
  and returns `[72, B, 128]` BF16 -> eliminates ALL 4x `[B, 72, 384/128]` `swapaxes`
  transposes (`~375 MB` HBM copies!) and `bf16->f32->bf16` round-trip!
- Supports `bt = 1024` for `B >= 2048` + full v6e Mosaic `CompilerParams`.
"""

from __future__ import annotations

import jax
import jax.lax as lax
import jax.numpy as jnp

from . import make_tpu_compiler_params, pl, pltpu

_T_TOTAL = 72
_T_CHUNK = 8
_N_CHUNKS = _T_TOTAL // _T_CHUNK  # 9


def _choose_bt(B: int) -> tuple[int, int]:
    if B >= 2048:
        bt = 1024
    elif B >= 512:
        bt = 512
    elif B >= 128:
        bt = 128
    else:
        bt = 16
    b_pad = ((B + bt - 1) // bt) * bt
    return bt, b_pad


def _gru_fwd_pallas(
    xg_tb: jax.Array,       # [72, B_pad, 384] bf16
    wh_bf: jax.Array,       # [128, 384] bf16
    bx_8: jax.Array,        # [8, 384] f32
    bh_8: jax.Array,        # [8, 384] f32
    lens_128: jax.Array,    # [B_pad, 128] i32
    *,
    bt: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    B_pad = xg_tb.shape[1]
    n_b = B_pad // bt

    def _kernel(xg_ref, wh_ref, bx_ref, bh_ref, lens_ref, h_out_ref, h_bnd_ref, h_carry):
        ci = pl.program_id(1)

        @pl.when(ci == 0)
        def _zero_h():
            h_carry[...] = jnp.zeros((bt, 128), dtype=jnp.float32)

        wh = wh_ref[...]
        bx_r = bx_ref[:, 0:128]
        bx_z = bx_ref[:, 128:256]
        bx_n = bx_ref[:, 256:384]
        bh_r = bh_ref[:, 0:128]
        bh_z = bh_ref[:, 128:256]
        bh_n = bh_ref[:, 256:384]
        lens_v = lens_ref[...]
        t_base = ci * _T_CHUNK

        h_cur = h_carry[...]
        # Save exact chunk-entry boundary h_{t_base - 1} (eliminates 19 MB HBM concat in bwd!)
        h_bnd_ref[0, :, :] = h_cur.astype(jnp.bfloat16)

        for k in range(_T_CHUNK):
            t_abs = t_base + k
            xg_k = xg_ref[k, :, :].astype(jnp.float32)
            u_k = lax.dot_general(
                h_cur.astype(jnp.bfloat16), wh, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            r_pre = (
                (xg_k[:, 0:128] + u_k[:, 0:128]).reshape(bt // 8, 8, 128)
                + (bx_r + bh_r)[None, :, :]
            ).reshape(bt, 128)
            z_pre = (
                (xg_k[:, 128:256] + u_k[:, 128:256]).reshape(bt // 8, 8, 128)
                + (bx_z + bh_z)[None, :, :]
            ).reshape(bt, 128)
            r = jax.nn.sigmoid(r_pre)
            z = jax.nn.sigmoid(z_pre)

            hn_in = (u_k[:, 256:384].reshape(bt // 8, 8, 128) + bh_n[None, :, :]).reshape(bt, 128)
            n_pre = (
                (xg_k[:, 256:384] + r * hn_in).reshape(bt // 8, 8, 128) + bx_n[None, :, :]
            ).reshape(bt, 128)
            n = jnp.tanh(n_pre)

            h_new = (1.0 - z) * n + z * h_cur
            h_cur = jnp.where(t_abs < lens_v, h_new, 0.0)
            h_out_ref[k, :, :] = h_cur.astype(jnp.bfloat16)

        h_carry[...] = h_cur

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((_T_TOTAL, B_pad, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((_N_CHUNKS, B_pad, 128), jnp.bfloat16),
        ),
        grid=(n_b, _N_CHUNKS),
        in_specs=[
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, ci: (ci, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((bt, 128), lambda bi, ci: (bi, 0)),
        ],
        out_specs=(
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, ci: (ci, bi, 0)),
            pl.BlockSpec((1, bt, 128), lambda bi, ci: (ci, bi, 0)),
        ),
        scratch_shapes=(pltpu.VMEM((bt, 128), jnp.float32),),
        compiler_params=make_tpu_compiler_params(
            ("parallel", "arbitrary"), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(xg_tb, wh_bf, bx_8, bh_8, lens_128)


def _gru_bwd_pallas(
    xg_tb: jax.Array,       # [72, B_pad, 384] bf16
    h_all_tb: jax.Array,    # [72, B_pad, 128] bf16
    h_bnd_tb: jax.Array,    # [9, B_pad, 128] bf16 (exact chunk-entry h_{t_base-1}!)
    dh_all_tb: jax.Array,   # [72, B_pad, 128] f32
    wh_bf: jax.Array,       # [128, 384] bf16
    bx_8: jax.Array,        # [8, 384] f32
    bh_8: jax.Array,        # [8, 384] f32
    lens_128: jax.Array,    # [B_pad, 128] i32
    *,
    bt: int,
    interpret: bool = False,
):
    B_pad = xg_tb.shape[1]
    n_b = B_pad // bt

    def _bwd_kernel(
        xg_ref, h_ref, hbnd_ref, dh_ref, wh_ref, bx_ref, bh_ref, lens_ref,
        dxg_out, dwh_out, dbx_out, dbh_out,
        dh_next, dwh_acc, dbx_acc, dbh_acc,
    ):
        bi = pl.program_id(0)
        rc = pl.program_id(1)

        @pl.when((bi == 0) & (rc == 0))
        def _init_global():
            dwh_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            dbx_acc[...] = jnp.zeros((8, 384), dtype=jnp.float32)
            dbh_acc[...] = jnp.zeros((8, 384), dtype=jnp.float32)

        @pl.when(rc == 0)
        def _init_seq():
            dh_next[...] = jnp.zeros((bt, 128), dtype=jnp.float32)

        wh = wh_ref[...]
        bx_r, bx_z, bx_n = bx_ref[:, 0:128], bx_ref[:, 128:256], bx_ref[:, 256:384]
        bh_r, bh_z, bh_n = bh_ref[:, 0:128], bh_ref[:, 128:256], bh_ref[:, 256:384]
        lens_v = lens_ref[...]
        t_base = (_N_CHUNKS - 1 - rc) * _T_CHUNK

        dh_n = dh_next[...]
        for rev_k in range(_T_CHUNK):
            k = _T_CHUNK - 1 - rev_k
            t_abs = t_base + k
            act_m = (t_abs < lens_v).astype(jnp.float32)
            dh_tot = (dh_ref[k, :, :] + dh_n) * act_m

            # Zero-concat exact h_{t-1}: chunk boundary for k==0, h_ref[k-1] for k>0!
            h_prev_bf = hbnd_ref[0, :, :] if k == 0 else h_ref[k - 1, :, :]
            h_prev = h_prev_bf.astype(jnp.float32)
            xg_k = xg_ref[k, :, :].astype(jnp.float32)

            u_k = lax.dot_general(
                h_prev_bf, wh, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            r = jax.nn.sigmoid(
                ((xg_k[:, 0:128] + u_k[:, 0:128]).reshape(bt // 8, 8, 128) + (bx_r + bh_r)[None, :, :]).reshape(bt, 128)
            )
            z = jax.nn.sigmoid(
                ((xg_k[:, 128:256] + u_k[:, 128:256]).reshape(bt // 8, 8, 128) + (bx_z + bh_z)[None, :, :]).reshape(bt, 128)
            )
            hn_in = (u_k[:, 256:384].reshape(bt // 8, 8, 128) + bh_n[None, :, :]).reshape(bt, 128)
            n = jnp.tanh(
                ((xg_k[:, 256:384] + r * hn_in).reshape(bt // 8, 8, 128) + bx_n[None, :, :]).reshape(bt, 128)
            )

            dn_pre = dh_tot * (1.0 - z) * (1.0 - n * n)
            dz_pre = dh_tot * (h_prev - n) * z * (1.0 - z)
            dr_pre = dn_pre * hn_in * r * (1.0 - r)
            dhn_pre = dn_pre * r

            dpre_x = jnp.concatenate([dr_pre, dz_pre, dn_pre], axis=-1)
            dpre_h = jnp.concatenate([dr_pre, dz_pre, dhn_pre], axis=-1)

            dxg_out[k, :, :] = dpre_x.astype(jnp.bfloat16)
            dbx_acc[...] = dbx_acc[...] + jnp.sum(dpre_x.reshape(bt // 8, 8, 384), axis=0)
            dbh_acc[...] = dbh_acc[...] + jnp.sum(dpre_h.reshape(bt // 8, 8, 384), axis=0)

            dpre_h_bf = dpre_h.astype(jnp.bfloat16)
            dwh_acc[...] = dwh_acc[...] + lax.dot_general(
                h_prev_bf, dpre_h_bf, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            dh_from_u = lax.dot_general(
                dpre_h_bf, wh, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            dh_n = dh_tot * z + dh_from_u

        dh_next[...] = dh_n

        @pl.when((bi == n_b - 1) & (rc == _N_CHUNKS - 1))
        def _flush():
            dwh_out[...] = dwh_acc[...]
            dbx_out[...] = dbx_acc[...]
            dbh_out[...] = dbh_acc[...]

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((_T_TOTAL, B_pad, 384), jnp.bfloat16),
            jax.ShapeDtypeStruct((128, 384), jnp.float32),
            jax.ShapeDtypeStruct((8, 384), jnp.float32),
            jax.ShapeDtypeStruct((8, 384), jnp.float32),
        ),
        grid=(n_b, _N_CHUNKS),
        in_specs=[
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, rc: (_N_CHUNKS - 1 - rc, bi, 0)),
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, rc: (_N_CHUNKS - 1 - rc, bi, 0)),
            pl.BlockSpec((1, bt, 128), lambda bi, rc: (_N_CHUNKS - 1 - rc, bi, 0)),
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, rc: (_N_CHUNKS - 1 - rc, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((bt, 128), lambda bi, rc: (bi, 0)),
        ],
        out_specs=(
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, rc: (_N_CHUNKS - 1 - rc, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, rc: (0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((bt, 128), jnp.float32),
            pltpu.VMEM((128, 384), jnp.float32),
            pltpu.VMEM((8, 384), jnp.float32),
            pltpu.VMEM((8, 384), jnp.float32),
        ),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary", "arbitrary"), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(xg_tb, h_all_tb, h_bnd_tb, dh_all_tb, wh_bf, bx_8, bh_8, lens_128)


def make_event_gru_vmem_tb_op(*, interpret: bool = False):
    """Native time-major [72, B, 384] bf16 -> [72, B, 128] bf16 Event-GRU (zero swapaxes!)."""

    @jax.custom_vjp
    def _gru_tb_op(
        xg_tb_in: jax.Array,  # [72, B, 384] bf16
        wh: jax.Array,        # [128, 384] f32/bf16
        bx: jax.Array,        # [384] f32
        bh: jax.Array,        # [384] f32
        lens: jax.Array,      # [B] i32
    ) -> jax.Array:
        T, B, _ = xg_tb_in.shape
        assert T == _T_TOTAL
        bt, b_pad = _choose_bt(B)
        xg_tb = xg_tb_in.astype(jnp.bfloat16)
        l_pad = lens.astype(jnp.int32)
        if b_pad > B:
            xg_tb = jnp.pad(xg_tb, ((0, 0), (0, b_pad - B), (0, 0)))
            l_pad = jnp.pad(l_pad, (0, b_pad - B))
        lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))
        wh_bf = wh.astype(jnp.bfloat16)
        bx_8 = jnp.broadcast_to(bx.astype(jnp.float32)[None, :], (8, 384))
        bh_8 = jnp.broadcast_to(bh.astype(jnp.float32)[None, :], (8, 384))
        h_tb, _ = _gru_fwd_pallas(xg_tb, wh_bf, bx_8, bh_8, lens_128, bt=bt, interpret=interpret)
        return h_tb[:, :B, :]

    def _fwd(xg_tb_in, wh, bx, bh, lens):
        T, B, _ = xg_tb_in.shape
        assert T == _T_TOTAL
        bt, b_pad = _choose_bt(B)
        xg_tb = xg_tb_in.astype(jnp.bfloat16)
        l_pad = lens.astype(jnp.int32)
        if b_pad > B:
            xg_tb = jnp.pad(xg_tb, ((0, 0), (0, b_pad - B), (0, 0)))
            l_pad = jnp.pad(l_pad, (0, b_pad - B))
        lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))
        wh_bf = wh.astype(jnp.bfloat16)
        bx_8 = jnp.broadcast_to(bx.astype(jnp.float32)[None, :], (8, 384))
        bh_8 = jnp.broadcast_to(bh.astype(jnp.float32)[None, :], (8, 384))
        h_tb, h_bnd = _gru_fwd_pallas(xg_tb, wh_bf, bx_8, bh_8, lens_128, bt=bt, interpret=interpret)
        dt_carriers = (
            jnp.empty((0,), dtype=xg_tb_in.dtype),
            jnp.empty((0,), dtype=wh.dtype),
            jnp.empty((0,), dtype=bx.dtype),
            jnp.empty((0,), dtype=bh.dtype),
        )
        return h_tb[:, :B, :], (xg_tb, h_tb, h_bnd, wh_bf, bx_8, bh_8, lens_128, dt_carriers)

    def _bwd(res, dh_tb_in):
        xg_tb, h_tb, h_bnd, wh_bf, bx_8, bh_8, lens_128, dt_carriers = res
        dt_xg, dt_wh, dt_bx, dt_bh = dt_carriers
        _, B, _ = dh_tb_in.shape
        bt, b_pad = _choose_bt(B)
        dh_tb = dh_tb_in.astype(jnp.float32)
        if b_pad > B:
            dh_tb = jnp.pad(dh_tb, ((0, 0), (0, b_pad - B), (0, 0)))
        dxg_tb, dwh, dbx_8, dbh_8 = _gru_bwd_pallas(
            xg_tb, h_tb, h_bnd, dh_tb, wh_bf, bx_8, bh_8, lens_128, bt=bt, interpret=interpret
        )
        return (
            dxg_tb[:, :B, :].astype(dt_xg.dtype),
            dwh.astype(dt_wh.dtype),
            jnp.sum(dbx_8, axis=0).astype(dt_bx.dtype),
            jnp.sum(dbh_8, axis=0).astype(dt_bh.dtype),
            None,
        )

    _gru_tb_op.defvjp(_fwd, _bwd)
    return _gru_tb_op


def make_event_gru_vmem_op(*, interpret: bool = False):
    """Legacy [B, 72, 384] f32 wrapper preserved for standalone unit tests."""
    tb_op = make_event_gru_vmem_tb_op(interpret=interpret)

    def _gru_op(x_gates, wh, bx, bh, t_active):
        xg_tb = jnp.swapaxes(x_gates.astype(jnp.bfloat16), 0, 1)
        lens = jnp.sum(t_active.astype(jnp.int32), axis=-1)
        h_tb = tb_op(xg_tb, wh, bx, bh, lens)
        return jnp.swapaxes(h_tb.astype(jnp.float32), 0, 1)

    return _gru_op
