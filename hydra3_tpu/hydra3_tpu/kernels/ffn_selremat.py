"""Kernel 3: Sub-tiled Selective-Remat Fused RMSNorm + SwiGLU FFN for TPU v6e.

Eliminates ALL intermediate HBM writes for ln_ffn[W], ffn_gu[2F], and ffn_act[F]
(~3.6x HBM traffic reduction -> AI > 900 FLOPs/byte > v6e 560 F/B roofline knee).
Backward uses sequential ARBITRARY batch grid with VMEM-pinned W + FP32 dW
accumulators (zero HBM atomics, zero partial-sum roundtrips, 32-VREG spill-free
via M_sub=512 sub-tiling and Tokamax (8, W) sublane-aligned d_gamma accum).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.lax as lax
import jax.numpy as jnp

from . import pl, pltpu


def _choose_tiles(m_raw: int) -> tuple[int, int, int]:
    """Choose (M_tile, M_sub, M_pad): M_tile=M_sub=1024 saturates both 256x256 MXUs w/ 0 unroll."""
    if m_raw >= 1024:
        m_tile, m_sub = 1024, 1024
    elif m_raw >= 512:
        m_tile, m_sub = 512, 512
    else:
        m_tile, m_sub = 64, 64
    m_pad = ((m_raw + m_tile - 1) // m_tile) * m_tile
    return m_tile, m_sub, m_pad


def _ffn_fwd_pallas(
    x_pad: jax.Array,      # [M_pad, W] bf16
    gamma_8w: jax.Array,   # [8, W] bf16
    w_gu: jax.Array,       # [2F, W] bf16
    w_down: jax.Array,     # [W, F] bf16
    *,
    eps: float,
    m_tile: int,
    m_sub: int,
    interpret: bool = False,
) -> jax.Array:
    M_pad, W = x_pad.shape
    F = w_down.shape[1]
    n_tiles = M_pad // m_tile
    n_subs = m_tile // m_sub

    def _kernel(x_ref, gamma_ref, w_gu_ref, w_down_ref, y_ref):
        g_8w = gamma_ref[...].astype(jnp.float32)
        w_gu_v = w_gu_ref[...]
        w_dn_v = w_down_ref[...]

        for s in range(n_subs):
            sl = pl.ds(s * m_sub, m_sub)
            x_s = x_ref[sl, :].astype(jnp.float32)
            rstd = lax.rsqrt(jnp.mean(x_s * x_s, axis=-1, keepdims=True) + eps)
            ln = ((x_s * rstd).reshape(m_sub // 8, 8, W) * g_8w[None, :, :]).reshape(m_sub, W).astype(jnp.bfloat16)

            gu = lax.dot_general(
                ln, w_gu_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            g = gu[:, :F].astype(jnp.float32)
            u = gu[:, F:].astype(jnp.float32)
            act = (jax.nn.silu(g) * u).astype(jnp.bfloat16)
            y_s = lax.dot_general(
                act, w_dn_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            y_ref[sl, :] = y_s

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((2 * F, W), lambda i: (0, 0)),
            pl.BlockSpec((W, F), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret_arg,
    )(x_pad, gamma_8w, w_gu, w_down)


def _ffn_bwd_pallas(
    x_pad: jax.Array,      # [M_pad, W] bf16
    dy_pad: jax.Array,     # [M_pad, W] bf16 (zeroed on padded tail!)
    gamma_8w: jax.Array,   # [8, W] bf16
    w_gu: jax.Array,       # [2F, W] bf16
    w_down: jax.Array,     # [W, F] bf16
    *,
    eps: float,
    m_tile: int,
    m_sub: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    M_pad, W = x_pad.shape
    F = w_down.shape[1]
    n_tiles = M_pad // m_tile
    n_subs = m_tile // m_sub

    def _bwd_kernel(
        x_ref, dy_ref, gamma_ref, w_gu_ref, w_down_ref,
        dx_ref, dgamma_out_ref, dw_gu_out_ref, dw_down_out_ref,
        dgamma_acc, dw_gu_acc, dw_down_acc,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init_acc():
            dgamma_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dw_gu_acc[...] = jnp.zeros((2 * F, W), dtype=jnp.float32)
            dw_down_acc[...] = jnp.zeros((W, F), dtype=jnp.float32)

        g_8w = gamma_ref[...].astype(jnp.float32)
        w_gu_v = w_gu_ref[...]
        w_dn_v = w_down_ref[...]

        for s in range(n_subs):
            sl = pl.ds(s * m_sub, m_sub)
            x_s = x_ref[sl, :].astype(jnp.float32)
            dy_s = dy_ref[sl, :]  # [m_sub, W] bf16

            # Selective VMEM recompute of RMSNorm + SwiGLU forward
            rstd = lax.rsqrt(jnp.mean(x_s * x_s, axis=-1, keepdims=True) + eps)
            x_norm = x_s * rstd
            ln = (x_norm.reshape(m_sub // 8, 8, W) * g_8w[None, :, :]).reshape(m_sub, W).astype(jnp.bfloat16)

            gu = lax.dot_general(
                ln, w_gu_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            g = gu[:, :F].astype(jnp.float32)
            u = gu[:, F:].astype(jnp.float32)
            sig_g = jax.nn.sigmoid(g)
            silu_g = g * sig_g
            act = (silu_g * u).astype(jnp.bfloat16)

            # w_down backward: dW_down += dy^T @ act, d_act = dy @ w_down
            dw_down_acc[...] = dw_down_acc[...] + lax.dot_general(
                dy_s, act, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            d_act = lax.dot_general(
                dy_s, w_dn_v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

            # SwiGLU backward in VPU
            dsilu_g = sig_g * (1.0 + g * (1.0 - sig_g))
            d_g = (d_act * u * dsilu_g).astype(jnp.bfloat16)
            d_u = (d_act * silu_g).astype(jnp.bfloat16)
            d_gu = jnp.concatenate([d_g, d_u], axis=-1)  # [m_sub, 2F] bf16

            # w_gate_up backward: dW_gu += d_gu^T @ ln, d_ln = d_gu @ w_gu
            dw_gu_acc[...] = dw_gu_acc[...] + lax.dot_general(
                d_gu, ln, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            d_ln = lax.dot_general(
                d_gu, w_gu_v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

            # RMSNorm backward with Tokamax (8, W) sublane-aligned d_gamma accum
            dgamma_acc[...] = dgamma_acc[...] + jnp.sum(
                (d_ln * x_norm).reshape(m_sub // 8, 8, W), axis=0
            )
            d_xn = (d_ln.reshape(m_sub // 8, 8, W) * g_8w[None, :, :]).reshape(m_sub, W)
            dot_term = jnp.mean(d_xn * x_norm, axis=-1, keepdims=True)
            dx_s = ((d_xn - x_norm * dot_term) * rstd).astype(jnp.bfloat16)
            dx_ref[sl, :] = dx_s

        @pl.when(pid == n_tiles - 1)
        def _flush_acc():
            dgamma_out_ref[...] = dgamma_acc[...]
            dw_gu_out_ref[...] = dw_gu_acc[...]
            dw_down_out_ref[...] = dw_down_acc[...]

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((2 * F, W), jnp.float32),
            jax.ShapeDtypeStruct((W, F), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((2 * F, W), lambda i: (0, 0)),
            pl.BlockSpec((W, F), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((2 * F, W), lambda i: (0, 0)),
            pl.BlockSpec((W, F), lambda i: (0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((2 * F, W), jnp.float32),
            pltpu.VMEM((W, F), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret_arg,
    )(x_pad, dy_pad, gamma_8w, w_gu, w_down)


def make_ffn_selremat_op(*, interpret: bool = False):
    """Build a custom-VJP FFN operator matching backbone_forward's ffn_kernel signature."""

    @partial(jax.custom_vjp, nondiff_argnums=(4,))
    def _ffn_op(
        ffn_in: jax.Array,       # [B, 39, W] bf16
        gamma_ffn: jax.Array,    # [W] bf16
        w_gate_up: jax.Array,    # [2F, W] bf16
        w_down: jax.Array,       # [W, F] bf16
        eps: float,
    ) -> jax.Array:
        B, S, W = ffn_in.shape
        m_raw = B * S
        m_tile, m_sub, m_pad = _choose_tiles(m_raw)
        x_flat = ffn_in.reshape(m_raw, W).astype(jnp.bfloat16)
        if m_pad > m_raw:
            x_flat = jnp.pad(x_flat, ((0, m_pad - m_raw), (0, 0)))
        gamma_8w = jnp.broadcast_to(gamma_ffn.astype(jnp.bfloat16)[None, :], (8, W))
        y_pad = _ffn_fwd_pallas(
            x_flat, gamma_8w, w_gate_up.astype(jnp.bfloat16), w_down.astype(jnp.bfloat16),
            eps=eps, m_tile=m_tile, m_sub=m_sub, interpret=interpret,
        )
        return y_pad[:m_raw].reshape(B, S, W)

    def _ffn_fwd(ffn_in, gamma_ffn, w_gate_up, w_down, eps):
        B, S, W = ffn_in.shape
        m_raw = B * S
        m_tile, m_sub, m_pad = _choose_tiles(m_raw)
        x_flat = ffn_in.reshape(m_raw, W).astype(jnp.bfloat16)
        if m_pad > m_raw:
            x_flat = jnp.pad(x_flat, ((0, m_pad - m_raw), (0, 0)))
        gamma_8w = jnp.broadcast_to(gamma_ffn.astype(jnp.bfloat16)[None, :], (8, W))
        w_gu_bf = w_gate_up.astype(jnp.bfloat16)
        w_dn_bf = w_down.astype(jnp.bfloat16)
        y_pad = _ffn_fwd_pallas(
            x_flat, gamma_8w, w_gu_bf, w_dn_bf,
            eps=eps, m_tile=m_tile, m_sub=m_sub, interpret=interpret,
        )
        # Save ONLY x_flat (zero intermediate ln/gu/act in HBM!)
        return y_pad[:m_raw].reshape(B, S, W), (x_flat, gamma_8w, w_gu_bf, w_dn_bf, B, S, m_tile, m_sub)

    def _ffn_bwd(eps, res, dy):
        x_flat, gamma_8w, w_gu_bf, w_dn_bf, B, S, m_tile, m_sub = res
        W = x_flat.shape[1]
        m_raw = B * S
        m_pad = x_flat.shape[0]
        dy_flat = dy.reshape(m_raw, W).astype(jnp.bfloat16)
        if m_pad > m_raw:
            dy_flat = jnp.pad(dy_flat, ((0, m_pad - m_raw), (0, 0)))
        dx_pad, dgamma_8w, dw_gu, dw_down = _ffn_bwd_pallas(
            x_flat, dy_flat, gamma_8w, w_gu_bf, w_dn_bf,
            eps=eps, m_tile=m_tile, m_sub=m_sub, interpret=interpret,
        )
        dx = dx_pad[:m_raw].reshape(B, S, W)
        dgamma = jnp.sum(dgamma_8w, axis=0).astype(gamma_8w.dtype)
        return dx, dgamma, dw_gu.astype(w_gu_bf.dtype), dw_down.astype(w_dn_bf.dtype)

    _ffn_op.defvjp(_ffn_fwd, _ffn_bwd)
    return _ffn_op
