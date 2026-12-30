"""Operator builders for the zero-spill fused Block-AttnRes + RMSNorm + SwiGLU FFN + ResAdd kernels."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from .bwd import _ffn_fused_ar_bwd_pallas
from .fwd import _ffn_fused_ar_fwd_pallas


def _choose_tiles(m_raw: int) -> tuple[int, int, int]:
    """Choose (m_tile, m_sub, m_pad) with m_sub in {128, 256} and zero pad when m_raw % 128 == 0."""
    if m_raw >= 1024 and (m_raw % 1024 == 0):
        m_tile, m_sub = 1024, 256
    elif m_raw >= 512 and (m_raw % 512 == 0):
        m_tile, m_sub = 512, 256
    elif m_raw >= 256 and (m_raw % 256 == 0):
        m_tile, m_sub = 256, 256
    elif m_raw >= 128 and (m_raw % 128 == 0):
        m_tile, m_sub = 128, 128
    elif m_raw >= 1024:
        m_tile, m_sub = 1024, 256
    elif m_raw >= 512:
        m_tile, m_sub = 512, 256
    else:
        m_tile, m_sub = 128, 128
    m_pad = ((m_raw + m_tile - 1) // m_tile) * m_tile
    return m_tile, m_sub, m_pad


def make_ffn_fused_ar_op(*, interpret: bool = False):
    """Build Wave-7 zero-spill fused (Block-AttnRes + RMSNorm + SwiGLU + ResAdd)."""

    @partial(jax.custom_vjp, nondiff_argnums=(5, 6))
    def _op(
        srcs: tuple[jax.Array, ...],  # M x [n_sb, sb_len, W] bf16
        q_ar: jax.Array,  # [W] bf16
        gamma_ffn: jax.Array,  # [W] bf16
        w_gate_up: jax.Array,  # [2F, W] bf16
        w_down: jax.Array,  # [W, F] bf16
        eps: float,
        add_skip: bool,
    ) -> jax.Array:
        shape0 = srcs[0].shape
        W = shape0[-1]
        m_raw = int(srcs[0].size // W)
        m_tile, m_sub, m_pad = _choose_tiles(m_raw)
        srcs_flat = tuple(
            jnp.pad(s.reshape(m_raw, W).astype(jnp.bfloat16), ((0, m_pad - m_raw), (0, 0)))
            if m_pad > m_raw
            else s.reshape(m_raw, W).astype(jnp.bfloat16)
            for s in srcs
        )
        q_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        g_8w = jnp.broadcast_to(gamma_ffn.astype(jnp.bfloat16)[None, :], (8, W))
        y_pad = _ffn_fused_ar_fwd_pallas(
            srcs_flat,
            q_8w,
            g_8w,
            w_gate_up.astype(jnp.bfloat16),
            w_down.astype(jnp.bfloat16),
            eps=eps,
            m_tile=m_tile,
            m_sub=m_sub,
            add_skip=add_skip,
            interpret=interpret,
        )
        return y_pad[:m_raw].reshape(shape0)

    def _fwd(srcs, q_ar, gamma_ffn, w_gate_up, w_down, eps, add_skip):
        shape0 = srcs[0].shape
        W = shape0[-1]
        m_raw = int(srcs[0].size // W)
        m_tile, m_sub, m_pad = _choose_tiles(m_raw)
        srcs_flat = tuple(
            jnp.pad(s.reshape(m_raw, W).astype(jnp.bfloat16), ((0, m_pad - m_raw), (0, 0)))
            if m_pad > m_raw
            else s.reshape(m_raw, W).astype(jnp.bfloat16)
            for s in srcs
        )
        q_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        g_8w = jnp.broadcast_to(gamma_ffn.astype(jnp.bfloat16)[None, :], (8, W))
        w_gu_bf = w_gate_up.astype(jnp.bfloat16)
        w_dn_bf = w_down.astype(jnp.bfloat16)
        y_pad = _ffn_fused_ar_fwd_pallas(
            srcs_flat,
            q_8w,
            g_8w,
            w_gu_bf,
            w_dn_bf,
            eps=eps,
            m_tile=m_tile,
            m_sub=m_sub,
            add_skip=add_skip,
            interpret=interpret,
        )
        dt_carriers = (
            tuple(jnp.empty((0,), dtype=s.dtype) for s in srcs),
            jnp.empty((0,), dtype=q_ar.dtype),
            jnp.empty((0,), dtype=gamma_ffn.dtype),
            jnp.empty((0,), dtype=w_gate_up.dtype),
            jnp.empty((0,), dtype=w_down.dtype),
        )
        return y_pad[:m_raw].reshape(shape0), (srcs_flat, q_8w, g_8w, w_gu_bf, w_dn_bf, dt_carriers)

    def _bwd(eps, add_skip, res, dy):
        srcs_flat, q_8w, g_8w, w_gu_bf, w_dn_bf, dt_carriers = res
        dt_srcs, dt_q, dt_g, dt_wgu, dt_wdn = dt_carriers
        shape0 = dy.shape
        W = shape0[-1]
        m_raw = int(dy.size // W)
        m_tile, m_sub, m_pad = _choose_tiles(m_raw)
        # Fold 11-token 117/128 superblock pad-mask directly INSIDE _ffn_fused_ar_bwd_pallas
        # (ZERO standalone XLA HBM copy on dy!)
        mask_sb128_pad = len(shape0) == 3 and shape0[1] == 128
        dy_flat = dy.reshape(m_raw, W).astype(jnp.bfloat16)
        if m_pad > m_raw:
            dy_flat = jnp.pad(dy_flat, ((0, m_pad - m_raw), (0, 0)))
        dsrcs_pad, dq_8w, dg_8w, dw_gu_t, dw_dn = _ffn_fused_ar_bwd_pallas(
            srcs_flat,
            dy_flat,
            q_8w,
            g_8w,
            w_gu_bf,
            w_dn_bf,
            eps=eps,
            m_tile=m_tile,
            m_sub=m_sub,
            add_skip=add_skip,
            mask_sb128_pad=mask_sb128_pad,
            interpret=interpret,
        )
        dsrcs = tuple(
            d[:m_raw].reshape(shape0).astype(dt.dtype) for d, dt in zip(dsrcs_pad, dt_srcs)
        )
        dq = jnp.sum(dq_8w, axis=0).astype(dt_q.dtype)
        dg = jnp.sum(dg_8w, axis=0).astype(dt_g.dtype)
        dw_gu = jnp.swapaxes(dw_gu_t, 0, 1).astype(dt_wgu.dtype)
        return dsrcs, dq, dg, dw_gu, dw_dn.astype(dt_wdn.dtype)

    _op.defvjp(_fwd, _bwd)
    return _op


def make_ffn_selremat_op(*, interpret: bool = False):
    """Legacy standalone FFN operator (M=1, add_skip=False) matching backbone_forward."""
    fused = make_ffn_fused_ar_op(interpret=interpret)

    def _ffn_op(
        ffn_in: jax.Array,
        gamma_ffn: jax.Array,
        w_gate_up: jax.Array,
        w_down: jax.Array,
        eps: float,
    ) -> jax.Array:
        q_dummy = jnp.zeros((ffn_in.shape[-1],), dtype=jnp.bfloat16)
        return fused((ffn_in,), q_dummy, gamma_ffn, w_gate_up, w_down, eps, False)

    return _ffn_op
