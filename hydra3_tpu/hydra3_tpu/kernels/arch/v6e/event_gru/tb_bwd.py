from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.event_gru.tb_fwd import make_event_gru_vmem_tb_op


def make_event_gru_vmem_op(
    *,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    dual256: bool | None = None,
):
    """Legacy [B, 72, 384] f32 wrapper preserved for standalone unit tests."""
    tb_op = make_event_gru_vmem_tb_op(
        interpret=interpret, lp_scheduler=lp_scheduler, dual256=dual256
    )

    def _gru_op(x_gates, wh, bx, bh, t_active):
        xg_tb = jnp.swapaxes(x_gates.astype(jnp.bfloat16), 0, 1)
        lens = jnp.sum(t_active.astype(jnp.int32), axis=-1)
        h_tb = tb_op(xg_tb, wh, bx, bh, lens)
        return jnp.swapaxes(h_tb.astype(jnp.float32), 0, 1)

    return _gru_op
