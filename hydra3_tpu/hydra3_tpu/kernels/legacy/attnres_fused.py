"""Kernel 3C (Tier 2): Zero-Stack Fused Block-AttnRes Pallas Mosaic TPU Kernel.

Eliminates XLA's catastrophic jnp.stack([src_0..src_{M-1}]) HBM materialization
(~6.4 GB HBM copy per B=2048 step across 13 sublayers = ~38-42 ms wasted!).
Streams the M BF16 residual history tensors directly via separate BlockSpecs,
computes unweighted key RMSNorm + unscaled dot + softmax + weighted sum in VREGs,
saves ZERO extra HBM activations for backward, and accumulates d_q atomics-free
in Tokamax (8, W) sublane-aligned VMEM scratch.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from .. import make_tpu_compiler_params, pl, pltpu

_LOG2E = 1.4426950408889634


def _choose_tile(m_raw: int) -> tuple[int, int]:
    if m_raw >= 1024 and (m_raw % 1024 == 0):
        m_tile = 1024
    elif m_raw >= 512:
        m_tile = 512
    else:
        m_tile = 64
    m_pad = ((m_raw + m_tile - 1) // m_tile) * m_tile
    return m_tile, m_pad


def _attnres_fwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [M_pad, W] bf16
    q_8w: jax.Array,  # [8, W] bf16
    *,
    eps: float,
    m_tile: int,
    interpret: bool = False,
) -> jax.Array:
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    n_tiles = M_pad // m_tile

    def _kernel(*refs):
        s_refs = refs[:M]
        q_ref = refs[M]
        y_ref = refs[M + 1]
        qv = q_ref[...].astype(jnp.float32)[None, :, :]  # [1, 8, W]

        xs = []
        logits = []
        for k in range(M):
            xk = s_refs[k][...].astype(jnp.float32)  # [m_tile, W]
            xs.append(xk)
            rstd = lax.rsqrt(jnp.mean(xk * xk, axis=-1) + eps)  # [m_tile]
            dot = jnp.sum(xk.reshape(m_tile // 8, 8, W) * qv, axis=-1).reshape(m_tile)
            logits.append(dot * rstd)

        # Stable softmax over M <= 8 scalars per token
        mx = logits[0]
        for k in range(1, M):
            mx = jnp.maximum(mx, logits[k])
        exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
        inv_s = lax.reciprocal(sum(exps))
        acc = jnp.zeros((m_tile, W), dtype=jnp.float32)
        for k in range(M):
            acc = acc + (exps[k] * inv_s)[:, None] * xs[k]
        y_ref[...] = acc.astype(jnp.bfloat16)

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.append(pl.BlockSpec((8, W), lambda i: (0, 0)))
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(*srcs_pad, q_8w)


def _attnres_bwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [M_pad, W] bf16
    dy_pad: jax.Array,  # [M_pad, W] bf16 (zeroed on padded tail!)
    q_8w: jax.Array,  # [8, W] bf16
    *,
    eps: float,
    m_tile: int,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    n_tiles = M_pad // m_tile
    inv_w = 1.0 / float(W)

    def _bwd_kernel(*refs):
        # refs: s_0..s_{M-1}, dy, q, ds_0..ds_{M-1}, dq_out, dq_acc
        s_refs = refs[:M]
        dy_ref = refs[M]
        q_ref = refs[M + 1]
        ds_refs = refs[M + 2 : 2 * M + 2]
        dq_out_ref = refs[2 * M + 2]
        dq_acc = refs[2 * M + 3]

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dq_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)

        q_8 = q_ref[...].astype(jnp.float32)  # [8, W]
        qv = q_8[None, :, :]  # [1, 8, W]
        dy = dy_ref[...].astype(jnp.float32)  # [m_tile, W]

        xs, rstds, xunits, logits = [], [], [], []
        for k in range(M):
            xk = s_refs[k][...].astype(jnp.float32)
            rk = lax.rsqrt(jnp.mean(xk * xk, axis=-1) + eps)  # [m_tile]
            xu = xk * rk[:, None]
            lk = jnp.sum(xu.reshape(m_tile // 8, 8, W) * qv, axis=-1).reshape(m_tile)
            xs.append(xk)
            rstds.append(rk)
            xunits.append(xu)
            logits.append(lk)

        mx = logits[0]
        for k in range(1, M):
            mx = jnp.maximum(mx, logits[k])
        exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
        inv_s = lax.reciprocal(sum(exps))
        alphas = [e * inv_s for e in exps]

        d_alphas = [jnp.sum(dy * xs[k], axis=-1) for k in range(M)]
        m_da = sum(alphas[k] * d_alphas[k] for k in range(M))

        dq_local = dq_acc[...]
        for k in range(M):
            dl_k = alphas[k] * (d_alphas[k] - m_da)  # [m_tile]
            dq_local = dq_local + jnp.sum(
                (dl_k[:, None] * xunits[k]).reshape(m_tile // 8, 8, W), axis=0
            )
            # df/dx = rstd * (q - (logit / W) * x_unit)
            term_q = (
                jnp.broadcast_to(qv, (m_tile // 8, 8, W)).reshape(m_tile, W)
                - (logits[k] * inv_w)[:, None] * xunits[k]
            )
            dx_k = alphas[k][:, None] * dy + (dl_k * rstds[k])[:, None] * term_q
            ds_refs[k][...] = dx_k.astype(jnp.bfloat16)

        dq_acc[...] = dq_local

        @pl.when(pid == n_tiles - 1)
        def _flush():
            dq_out_ref[...] = dq_acc[...]

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.append(pl.BlockSpec((m_tile, W), lambda i: (i, 0)))  # dy
    in_specs.append(pl.BlockSpec((8, W), lambda i: (0, 0)))  # q_8w
    out_shapes = tuple(jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16) for _ in range(M)) + (
        jax.ShapeDtypeStruct((8, W), jnp.float32),
    )
    out_specs = tuple(pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)) + (
        pl.BlockSpec((8, W), lambda i: (0, 0)),
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=out_shapes,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=(pltpu.VMEM((8, W), jnp.float32),),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(*srcs_pad, dy_pad, q_8w)


def make_attnres_fused_op(*, interpret: bool = False):
    """Build custom-VJP zero-stack Block-AttnRes operator for any M in 2..8."""
    cache: dict[int, object] = {}

    def _get_for_m(M: int):
        if M in cache:
            return cache[M]

        @partial(jax.custom_vjp, nondiff_argnums=(M + 1,))
        def _op(*args):
            srcs = args[:M]
            q_param = args[M]
            eps = args[M + 1]
            B, S, W = srcs[0].shape
            m_raw = B * S
            m_tile, m_pad = _choose_tile(m_raw)
            pad_len = m_pad - m_raw
            srcs_pad = tuple(
                jnp.pad(s.reshape(m_raw, W).astype(jnp.bfloat16), ((0, pad_len), (0, 0)))
                if pad_len > 0
                else s.reshape(m_raw, W).astype(jnp.bfloat16)
                for s in srcs
            )
            q_8w = jnp.broadcast_to(q_param.astype(jnp.bfloat16)[None, :], (8, W))
            y_pad = _attnres_fwd_pallas(srcs_pad, q_8w, eps=eps, m_tile=m_tile, interpret=interpret)
            return y_pad[:m_raw].reshape(B, S, W)

        def _fwd(*args):
            srcs = args[:M]
            q_param = args[M]
            eps = args[M + 1]
            B, S, W = srcs[0].shape
            m_raw = B * S
            m_tile, m_pad = _choose_tile(m_raw)
            pad_len = m_pad - m_raw
            srcs_pad = tuple(
                jnp.pad(s.reshape(m_raw, W).astype(jnp.bfloat16), ((0, pad_len), (0, 0)))
                if pad_len > 0
                else s.reshape(m_raw, W).astype(jnp.bfloat16)
                for s in srcs
            )
            q_8w = jnp.broadcast_to(q_param.astype(jnp.bfloat16)[None, :], (8, W))
            y_pad = _attnres_fwd_pallas(srcs_pad, q_8w, eps=eps, m_tile=m_tile, interpret=interpret)
            dt_carriers = (
                tuple(jnp.empty((0,), dtype=s.dtype) for s in srcs),
                jnp.empty((0,), dtype=q_param.dtype),
            )
            return y_pad[:m_raw].reshape(B, S, W), (srcs_pad, q_8w, dt_carriers)

        def _bwd(eps, res, dy):
            srcs_pad, q_8w, dt_carriers = res
            dt_srcs, dt_q = dt_carriers
            B, S, W = dy.shape
            m_raw = B * S
            m_tile, m_pad = _choose_tile(m_raw)
            dy_flat = dy.reshape(m_raw, W).astype(jnp.bfloat16)
            if m_pad > m_raw:
                dy_flat = jnp.pad(dy_flat, ((0, m_pad - m_raw), (0, 0)))
            outs = _attnres_bwd_pallas(
                srcs_pad, dy_flat, q_8w, eps=eps, m_tile=m_tile, interpret=interpret
            )
            d_srcs = tuple(
                outs[k][:m_raw].reshape(B, S, W).astype(dt_srcs[k].dtype) for k in range(M)
            )
            d_q = jnp.sum(outs[M], axis=0).astype(dt_q.dtype)
            return d_srcs + (d_q,)

        _op.defvjp(_fwd, _bwd)
        cache[M] = _op
        return _op

    def attnres_call(sources: list[jax.Array], q_param: jax.Array, eps: float) -> jax.Array:
        if len(sources) == 1:
            return sources[0].astype(jnp.bfloat16)
        op = _get_for_m(len(sources))
        return op(*sources, q_param, eps)

    return attnres_call
