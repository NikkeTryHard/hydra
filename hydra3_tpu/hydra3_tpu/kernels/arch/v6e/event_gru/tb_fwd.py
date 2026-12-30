from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SUPPORTED_T_TOTALS,
    _choose_tb_bt,
    _event_gru_dual256_enabled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.recurrence_bwd import _gru_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.recurrence_fwd import _gru_fwd_pallas


def make_event_gru_vmem_tb_op(
    *,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    dual256: bool | None = None,
):
    """K2_v3 native time-major [T, B, 384] bf16 -> [T, B, 128] bf16 Event-GRU."""
    use_dual = _event_gru_dual256_enabled() if dual256 is None else bool(dual256)

    @jax.custom_vjp
    def _gru_tb_op(
        xg_tb_in: jax.Array,  # [T, B, 384] bf16
        wh: jax.Array,  # [128, 384] f32/bf16
        bx: jax.Array,  # [384] f32
        bh: jax.Array,  # [384] f32
        lens: jax.Array,  # [B] i32
    ) -> jax.Array:
        T, B, _ = xg_tb_in.shape
        assert T in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU T={T}"
        bt, b_pad = _choose_tb_bt(B, dual256=use_dual)
        xg_tb = xg_tb_in.astype(jnp.bfloat16)
        l_pad = jnp.clip(lens.astype(jnp.int32), 0, T)
        if b_pad > B:
            xg_tb = jnp.pad(
                xg_tb, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )
            l_pad = jnp.pad(l_pad, (0, b_pad - B))
        lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))
        wh_bf = wh.astype(jnp.bfloat16)
        bx_8 = jnp.broadcast_to(bx.astype(jnp.float32)[None, :], (8, 384))
        bh_8 = jnp.broadcast_to(bh.astype(jnp.float32)[None, :], (8, 384))
        h_tb, _ = _gru_fwd_pallas(
            xg_tb,
            wh_bf,
            bx_8,
            bh_8,
            lens_128,
            bt=bt,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        return h_tb[:, :B, :]

    def _fwd(xg_tb_in, wh, bx, bh, lens):
        T, B, _ = xg_tb_in.shape
        assert T in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU T={T}"
        bt, b_pad = _choose_tb_bt(B, dual256=use_dual)
        xg_tb = xg_tb_in.astype(jnp.bfloat16)
        l_pad = jnp.clip(lens.astype(jnp.int32), 0, T)
        if b_pad > B:
            xg_tb = jnp.pad(
                xg_tb, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )
            l_pad = jnp.pad(l_pad, (0, b_pad - B))
        lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))
        wh_bf = wh.astype(jnp.bfloat16)
        bx_8 = jnp.broadcast_to(bx.astype(jnp.float32)[None, :], (8, 384))
        bh_8 = jnp.broadcast_to(bh.astype(jnp.float32)[None, :], (8, 384))
        h_tb, h_bnd = _gru_fwd_pallas(
            xg_tb,
            wh_bf,
            bx_8,
            bh_8,
            lens_128,
            bt=bt,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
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
        bt, b_pad = _choose_tb_bt(B, dual256=use_dual)
        dh_tb = dh_tb_in.astype(jnp.bfloat16)
        if b_pad > B:
            dh_tb = jnp.pad(
                dh_tb, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )
        dxg_tb, dwh, dbx_8, dbh_8 = _gru_bwd_pallas(
            xg_tb,
            h_tb,
            h_bnd,
            dh_tb,
            wh_bf,
            bx_8,
            bh_8,
            lens_128,
            bt=bt,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        return (
            dxg_tb[:, :B, :].astype(dt_xg.dtype),
            dwh.astype(dt_wh.dtype),
            jnp.sum(dbx_8, axis=0).astype(dt_bx.dtype),
            jnp.sum(dbh_8, axis=0).astype(dt_bh.dtype),
            None,
        )

    _gru_tb_op.defvjp(_fwd, _bwd)
    _gru_tb_op.dual256 = use_dual  # type: ignore[attr-defined]
    return _gru_tb_op
