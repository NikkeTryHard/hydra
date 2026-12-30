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
    _tile_max_len_i32,
    _zero_2d_tiled,
)


def _gru_tb_fwd_vpu_cohort(
    xg_ref,
    u_ref,
    h_carry_ref,
    h_cur_m_ref,
    h_out_ref,
    lens_ref,
    b_r1: jax.Array,
    b_z1: jax.Array,
    bh_n1: jax.Array,
    bx_n1: jax.Array,
    *,
    k: Any,
    t_abs: Any,
    c_off: int,
    cohort_bt: int,
    v_tile: int,
) -> None:
    """Zero-spill `(v_tile, 128)` cohort GRU Fwd gate update (peak <= 20 VREGs)."""
    for sub in range(0, cohort_bt, v_tile):
        s_c = slice(sub, sub + v_tile)
        s_b = slice(c_off + sub, c_off + sub + v_tile)
        r = jax.nn.sigmoid((xg_ref[k, s_b, 0:128].astype(jnp.float32) + b_r1) + u_ref[s_c, 0:128])
        n = jnp.tanh(
            (xg_ref[k, s_b, 256:384].astype(jnp.float32) + bx_n1)
            + r * (u_ref[s_c, 256:384] + bh_n1)
        )
        z = jax.nn.sigmoid(
            (xg_ref[k, s_b, 128:256].astype(jnp.float32) + b_z1) + u_ref[s_c, 128:256]
        )
        h_prev = h_carry_ref[s_c, :]
        h_new = n + z * (h_prev - n)
        h_cur = jnp.where(t_abs < lens_ref[s_b, :], h_new, 0.0)
        h_carry_ref[s_c, :] = h_cur
        h_m = h_cur.astype(jnp.bfloat16)
        h_cur_m_ref[s_c, :] = h_m
        h_out_ref[k, s_b, :] = h_m


def _gru_fwd_pallas(
    xg_tb: jax.Array,  # [T, B_pad, 384] bf16
    wh_bf: jax.Array,  # [128, 384] bf16
    bx_8: jax.Array,  # [8, 384] f32
    bh_8: jax.Array,  # [8, 384] f32
    lens_128: jax.Array,  # [B_pad, 128] i32
    *,
    bt: int,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    t_total = int(xg_tb.shape[0])
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU T={t_total}"
    n_chunks = t_total // _T_CHUNK
    B_pad = xg_tb.shape[1]
    n_b = B_pad // bt
    dual256 = bt == 512
    cohort_bt = 256 if dual256 else bt
    v_tile = min(32, cohort_bt)
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_total)

    def _kernel(*refs):
        xg_ref, wh_ref, bx_ref, bh_ref, lens_ref, tile_max_len_ref = refs[0:6]
        h_out_ref, h_bnd_ref = refs[6:8]
        bi = pl.program_id(0)
        ci = pl.program_id(1)
        t_base = ci * _T_CHUNK
        max_len = tile_max_len_ref[bi]
        c_step = min(64, cohort_bt)
        z_out = jnp.zeros((c_step, 128), dtype=jnp.bfloat16)

        if dual256:
            h_carry_a, h_carry_b, h_cur_m_a, h_cur_m_b, u_a_buf, u_b_buf = refs[8:14]

            @pl.when(ci == 0)
            def _zero_h_dual():
                _zero_2d_tiled(h_carry_a, 256, 128, jnp.float32)
                _zero_2d_tiled(h_carry_b, 256, 128, jnp.float32)
                _zero_2d_tiled(h_cur_m_a, 256, 128, jnp.bfloat16)
                _zero_2d_tiled(h_cur_m_b, 256, 128, jnp.bfloat16)
                _zero_2d_tiled(u_a_buf, 256, 384, jnp.float32)

        else:
            h_carry, h_cur_m, u_buf = refs[8:11]

            @pl.when(ci == 0)
            def _zero_h_single():
                _zero_2d_tiled(h_carry, bt, 128, jnp.float32)
                _zero_2d_tiled(h_cur_m, bt, 128, jnp.bfloat16)

        @pl.when(t_base >= max_len)
        def _skip_inactive_chunk():
            for r0 in range(0, bt, c_step):
                h_bnd_ref[0, r0 : r0 + c_step, :] = z_out
            for k in range(_T_CHUNK):
                for r0 in range(0, bt, c_step):
                    h_out_ref[k, r0 : r0 + c_step, :] = z_out

        @pl.when(t_base < max_len)
        def _run_active_chunk():
            wh = wh_ref[...]
            bx_r1 = bx_ref[:, 0:128][0:1, :]
            bx_z1 = bx_ref[:, 128:256][0:1, :]
            bx_n1 = bx_ref[:, 256:384][0:1, :]
            bh_r1 = bh_ref[:, 0:128][0:1, :]
            bh_z1 = bh_ref[:, 128:256][0:1, :]
            bh_n1 = bh_ref[:, 256:384][0:1, :]
            b_r1 = bx_r1 + bh_r1
            b_z1 = bx_z1 + bh_z1

            # Save exact chunk-entry boundary h_{t_base - 1} (VREG-safe tiled copy)
            if dual256:
                for r0 in range(0, 256, c_step):
                    h_bnd_ref[0, r0 : r0 + c_step, :] = h_cur_m_a[r0 : r0 + c_step, :]
                    h_bnd_ref[0, 256 + r0 : 256 + r0 + c_step, :] = h_cur_m_b[r0 : r0 + c_step, :]
            else:
                for r0 in range(0, bt, c_step):
                    h_bnd_ref[0, r0 : r0 + c_step, :] = h_cur_m[r0 : r0 + c_step, :]

            def _step_k(k: Any) -> None:
                t_abs = t_base + k
                if dual256:
                    u_b_buf[...] = lax.dot_general(
                        h_cur_m_b[...],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    _gru_tb_fwd_vpu_cohort(
                        xg_ref,
                        u_a_buf,
                        h_carry_a,
                        h_cur_m_a,
                        h_out_ref,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        t_abs=t_abs,
                        c_off=0,
                        cohort_bt=256,
                        v_tile=v_tile,
                    )
                    u_a_buf[...] = lax.dot_general(
                        h_cur_m_a[...],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    _gru_tb_fwd_vpu_cohort(
                        xg_ref,
                        u_b_buf,
                        h_carry_b,
                        h_cur_m_b,
                        h_out_ref,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        t_abs=t_abs,
                        c_off=256,
                        cohort_bt=256,
                        v_tile=v_tile,
                    )
                else:
                    u_buf[...] = lax.dot_general(
                        h_cur_m[...],
                        wh,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    _gru_tb_fwd_vpu_cohort(
                        xg_ref,
                        u_buf,
                        h_carry,
                        h_cur_m,
                        h_out_ref,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        t_abs=t_abs,
                        c_off=0,
                        cohort_bt=bt,
                        v_tile=v_tile,
                    )

            @pl.when(t_base + _T_CHUNK <= max_len)
            def _full8():
                for k in range(_T_CHUNK):
                    _step_k(k)

            @pl.when(t_base + _T_CHUNK > max_len)
            def _partial_tail():
                rem_steps = max_len - t_base

                def _tail_step(k, _):
                    _step_k(k)

                lax.fori_loop(0, rem_steps, _tail_step, None)

                def _zero_tail_k(k, _):
                    for r0 in range(0, bt, c_step):
                        h_out_ref[k, r0 : r0 + c_step, :] = z_out

                lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_k, None)
                if dual256:
                    _zero_2d_tiled(h_carry_a, 256, 128, jnp.float32)
                    _zero_2d_tiled(h_carry_b, 256, 128, jnp.float32)
                    _zero_2d_tiled(h_cur_m_a, 256, 128, jnp.bfloat16)
                    _zero_2d_tiled(h_cur_m_b, 256, 128, jnp.bfloat16)
                    _zero_2d_tiled(u_a_buf, 256, 384, jnp.float32)
                else:
                    _zero_2d_tiled(h_carry, bt, 128, jnp.float32)
                    _zero_2d_tiled(h_cur_m, bt, 128, jnp.bfloat16)

    scratch_shapes: tuple[Any, ...]
    if dual256:
        scratch_shapes = (
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.bfloat16),
            pltpu.VMEM((256, 128), jnp.bfloat16),
            pltpu.VMEM((256, 384), jnp.float32),
            pltpu.VMEM((256, 384), jnp.float32),
        )
    else:
        scratch_shapes = (
            pltpu.VMEM((bt, 128), jnp.float32),
            pltpu.VMEM((bt, 128), jnp.bfloat16),
            pltpu.VMEM((bt, 384), jnp.float32),
        )

    interpret_arg = _resolve_interpret_arg(interpret)
    return pl.pallas_call(
        _kernel,
        name="hydra_event_gru_tb_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((t_total, B_pad, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_chunks, B_pad, 128), jnp.bfloat16),
        ),
        grid=(n_b, n_chunks),
        in_specs=[
            pl.BlockSpec((_T_CHUNK, bt, 384), lambda bi, ci: (ci, bi, 0)),
            pl.BlockSpec((128, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi, ci: (0, 0)),
            pl.BlockSpec((bt, 128), lambda bi, ci: (bi, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((_T_CHUNK, bt, 128), lambda bi, ci: (ci, bi, 0)),
            pl.BlockSpec((1, bt, 128), lambda bi, ci: (ci, bi, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel", "arbitrary"),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=bool(interpret),
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(xg_tb, wh_bf, bx_8, bh_8, lens_128, tile_max_len)
