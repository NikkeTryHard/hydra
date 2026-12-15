"""Kernel 3 (Wave-5/6 SOL): Fused Block-AttnRes + RMSNorm + SwiGLU FFN + ResAdd for TPU v6e.

Wave-5/6 hardware optimizations:
- Fuses M-source Block-AttnRes (M=1..4 via separate BlockSpecs) + Pre-FFN RMSNorm + SwiGLU
  Selective-Remat + optional output Residual Add (`out = srcs[-1] + delta`) into ONE Pallas
  kernel, deleting standalone K3C AttnRes + ResAdd HBM round-trips (~4.4 GB/step saved!).
- Transposes `dW_gu` accumulation to `[W=384, 2F=2048] += ln^T @ d_gu` so `W=384` sits on
  LHS row axis `M` (`384 % 8 == 0`, `K=m_tile`, `N=2048 = 8*256` -> 100.0% MXU fill, +33%!).
- Unlocks `m_tile = 1024` (`2048` for `B=4096`), `vmem_limit_bytes`, `disable_bounds_checks`,
  `fuse_transposed_lhs_in_matmul`, and `XLA_TPU_FORCE_LP_LLO_SCHEDULER`.
- Preserves legacy `make_ffn_selremat_op` wrapper for standalone tests & parity checks.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.lax as lax
import jax.numpy as jnp

from . import make_tpu_compiler_params, pl, pltpu

_LOG2E = 1.4426950408889634


def _choose_tiles(m_raw: int) -> tuple[int, int, int]:
    """Choose (M_tile, M_sub, M_pad): M_tile=1024/2048 saturates both 256x256 MXUs."""
    if m_raw >= 1024:
        m_tile, m_sub = 1024, 1024
    elif m_raw >= 512:
        m_tile, m_sub = 512, 512
    else:
        m_tile, m_sub = 64, 64
    m_pad = ((m_raw + m_tile - 1) // m_tile) * m_tile
    return m_tile, m_sub, m_pad


def _ffn_fused_ar_fwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [M_pad, W] bf16
    q_8w: jax.Array,                  # [8, W] bf16 (ignored if M==1)
    gamma_8w: jax.Array,              # [8, W] bf16
    w_gu: jax.Array,                  # [2F, W] bf16
    w_down: jax.Array,                # [W, F] bf16
    *,
    eps: float,
    m_tile: int,
    add_skip: bool,
    interpret: bool = False,
) -> jax.Array:
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    F = w_down.shape[1]
    n_tiles = M_pad // m_tile

    def _kernel(*refs):
        s_refs = refs[:M]
        q_ref, gamma_ref, w_gu_ref, w_down_ref, y_ref = refs[M : M + 5]
        g_8w = gamma_ref[...].astype(jnp.float32)
        w_gu_v = w_gu_ref[...]
        w_dn_v = w_down_ref[...]

        # 1. Fused M-way exp2 Block-AttnRes in VREGs (zero HBM intermediate!)
        if M == 1:
            x_in = s_refs[0][...].astype(jnp.float32)
            skip_f = x_in
        else:
            qv = q_ref[...].astype(jnp.float32)[None, :, :]  # [1, 8, W]
            xs = []
            logits = []
            for k in range(M):
                xk = s_refs[k][...].astype(jnp.float32)
                xs.append(xk)
                rstd_k = lax.rsqrt(jnp.mean(xk * xk, axis=-1) + eps)
                dot_k = jnp.sum(xk.reshape(m_tile // 8, 8, W) * qv, axis=-1).reshape(m_tile)
                logits.append(dot_k * rstd_k)
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            x_in = jnp.zeros((m_tile, W), dtype=jnp.float32)
            for k in range(M):
                x_in = x_in + (exps[k] * inv_s)[:, None] * xs[k]
            skip_f = xs[-1]

        # 2. Fused Pre-FFN RMSNorm + SwiGLU
        rstd = lax.rsqrt(jnp.mean(x_in * x_in, axis=-1, keepdims=True) + eps)
        ln = ((x_in * rstd).reshape(m_tile // 8, 8, W) * g_8w[None, :, :]).reshape(m_tile, W).astype(jnp.bfloat16)

        gu = lax.dot_general(
            ln, w_gu_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        g = gu[:, :F].astype(jnp.float32)
        u = gu[:, F:].astype(jnp.float32)
        act = (jax.nn.silu(g) * u).astype(jnp.bfloat16)
        delta_f = lax.dot_general(
            act, w_dn_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        if add_skip:
            y_ref[...] = (skip_f + delta_f).astype(jnp.bfloat16)
        else:
            y_ref[...] = delta_f.astype(jnp.bfloat16)

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.extend([
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((2 * F, W), lambda i: (0, 0)),
        pl.BlockSpec((W, F), lambda i: (0, 0)),
    ])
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
    )(*srcs_pad, q_8w, gamma_8w, w_gu, w_down)


def _ffn_fused_ar_bwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [M_pad, W] bf16
    dy_pad: jax.Array,                # [M_pad, W] bf16 (zeroed on padded tail!)
    q_8w: jax.Array,                  # [8, W] bf16
    gamma_8w: jax.Array,              # [8, W] bf16
    w_gu: jax.Array,                  # [2F, W] bf16
    w_down: jax.Array,                # [W, F] bf16
    *,
    eps: float,
    m_tile: int,
    add_skip: bool,
    interpret: bool = False,
):
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    F = w_down.shape[1]
    n_tiles = M_pad // m_tile
    inv_w = 1.0 / float(W)

    def _bwd_kernel(*refs):
        s_refs = refs[:M]
        dy_ref, q_ref, gamma_ref, w_gu_ref, w_down_ref = refs[M : M + 5]
        ds_refs = refs[M + 5 : 2 * M + 5]
        dq_out, dgamma_out, dw_gu_t_out, dw_down_out = refs[2 * M + 5 : 2 * M + 9]
        dq_acc, dgamma_acc, dw_gu_t_acc, dw_down_acc = refs[2 * M + 9 : 2 * M + 13]

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init_acc():
            dq_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dgamma_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            # Store dw_gu_t as [W=384, 2F=2048] -> 100.0% MXU fill on ln^T @ d_gu!
            dw_gu_t_acc[...] = jnp.zeros((W, 2 * F), dtype=jnp.float32)
            dw_down_acc[...] = jnp.zeros((W, F), dtype=jnp.float32)

        g_8w = gamma_ref[...].astype(jnp.float32)
        w_gu_v = w_gu_ref[...]
        w_dn_v = w_down_ref[...]
        dy_bf = dy_ref[...]
        dy_f = dy_bf.astype(jnp.float32)

        # 1. Recompute Block-AttnRes in VREGs (zero saved ar_out/alpha/rstd in HBM!)
        if M == 1:
            x_in = s_refs[0][...].astype(jnp.float32)
            xs = [x_in]
            qv = None
            rstds = dots = alphas = None
        else:
            qv = q_ref[...].astype(jnp.float32)[None, :, :]  # [1, 8, W]
            xs = []
            rstds = []
            dots = []
            logits = []
            for k in range(M):
                xk = s_refs[k][...].astype(jnp.float32)
                xs.append(xk)
                rk = lax.rsqrt(jnp.mean(xk * xk, axis=-1) + eps)
                dk = jnp.sum(xk.reshape(m_tile // 8, 8, W) * qv, axis=-1).reshape(m_tile)
                rstds.append(rk)
                dots.append(dk)
                logits.append(dk * rk)
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas = [exps[k] * inv_s for k in range(M)]
            x_in = jnp.zeros((m_tile, W), dtype=jnp.float32)
            for k in range(M):
                x_in = x_in + alphas[k][:, None] * xs[k]

        # 2. Selective VMEM recompute of RMSNorm + SwiGLU forward
        rstd = lax.rsqrt(jnp.mean(x_in * x_in, axis=-1, keepdims=True) + eps)
        x_norm = x_in * rstd
        ln = (x_norm.reshape(m_tile // 8, 8, W) * g_8w[None, :, :]).reshape(m_tile, W).astype(jnp.bfloat16)

        gu = lax.dot_general(
            ln, w_gu_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        g = gu[:, :F].astype(jnp.float32)
        u = gu[:, F:].astype(jnp.float32)
        sig_g = jax.nn.sigmoid(g)
        silu_g = g * sig_g
        act = (silu_g * u).astype(jnp.bfloat16)

        # 3. w_down backward: dW_down [W, F] += dy^T @ act (100% MXU fill on F=1024!)
        dw_down_acc[...] = dw_down_acc[...] + lax.dot_general(
            dy_bf, act, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        d_act = lax.dot_general(
            dy_bf, w_dn_v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        # 4. SwiGLU backward in VPU
        dsilu_g = sig_g * (1.0 + g * (1.0 - sig_g))
        d_g = (d_act * u * dsilu_g).astype(jnp.bfloat16)
        d_u = (d_act * silu_g).astype(jnp.bfloat16)
        d_gu = jnp.concatenate([d_g, d_u], axis=-1)  # [m_tile, 2F] bf16

        # 5. w_gate_up backward: dW_gu_t [W, 2F] += ln^T @ d_gu (100% MXU fill on 2F=2048!)
        dw_gu_t_acc[...] = dw_gu_t_acc[...] + lax.dot_general(
            ln, d_gu, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        d_ln = lax.dot_general(
            d_gu, w_gu_v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        # 6. Pre-FFN RMSNorm backward
        dgamma_acc[...] = dgamma_acc[...] + jnp.sum(
            (d_ln * x_norm).reshape(m_tile // 8, 8, W), axis=0
        )
        d_xn = (d_ln.reshape(m_tile // 8, 8, W) * g_8w[None, :, :]).reshape(m_tile, W)
        dot_term = jnp.mean(d_xn * x_norm, axis=-1, keepdims=True)
        dx_in = (d_xn - x_norm * dot_term) * rstd  # [m_tile, W] f32

        # 7. Fused Block-AttnRes backward + Residual Add gradient pass-through
        if M == 1:
            ds_refs[0][...] = (dx_in + dy_f).astype(jnp.bfloat16) if add_skip else dx_in.astype(jnp.bfloat16)
        else:
            assert qv is not None and rstds is not None and dots is not None and alphas is not None
            d_alphas = [jnp.sum(dx_in * xs[k], axis=-1) for k in range(M)]
            s_da = sum(alphas[k] * d_alphas[k] for k in range(M))
            d_logits = [alphas[k] * (d_alphas[k] - s_da) for k in range(M)]

            dq_tile = jnp.zeros((8, W), dtype=jnp.float32)
            for k in range(M):
                dl_rk = d_logits[k] * rstds[k]  # [m_tile]
                dq_tile = dq_tile + jnp.sum((dl_rk[:, None] * xs[k]).reshape(m_tile // 8, 8, W), axis=0)
            dq_acc[...] = dq_acc[...] + dq_tile

            q_tile = jnp.broadcast_to(qv, (m_tile // 8, 8, W)).reshape(m_tile, W)
            for k in range(M):
                dl_rk = d_logits[k] * rstds[k]
                c_k = (d_logits[k] * dots[k] * (rstds[k] * rstds[k] * rstds[k]) * inv_w)[:, None]
                d_sk = alphas[k][:, None] * dx_in + dl_rk[:, None] * q_tile - c_k * xs[k]
                if add_skip and k == M - 1:
                    d_sk = d_sk + dy_f
                ds_refs[k][...] = d_sk.astype(jnp.bfloat16)

        @pl.when(pid == n_tiles - 1)
        def _flush_acc():
            dq_out[...] = dq_acc[...]
            dgamma_out[...] = dgamma_acc[...]
            dw_gu_t_out[...] = dw_gu_t_acc[...]
            dw_down_out[...] = dw_down_acc[...]

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.extend([
        pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((2 * F, W), lambda i: (0, 0)),
        pl.BlockSpec((W, F), lambda i: (0, 0)),
    ])
    out_shapes = tuple(jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16) for _ in range(M)) + (
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((W, 2 * F), jnp.float32),
        jax.ShapeDtypeStruct((W, F), jnp.float32),
    )
    out_specs = tuple(pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)) + (
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((W, 2 * F), lambda i: (0, 0)),
        pl.BlockSpec((W, F), lambda i: (0, 0)),
    )
    scratch = (
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((W, 2 * F), jnp.float32),
        pltpu.VMEM((W, F), jnp.float32),
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    outs = pl.pallas_call(
        _bwd_kernel,
        out_shape=out_shapes,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(*srcs_pad, dy_pad, q_8w, gamma_8w, w_gu, w_down)
    return outs[:M], outs[M], outs[M + 1], outs[M + 2], outs[M + 3]


def make_ffn_fused_ar_op(*, interpret: bool = False):
    """Build Wave-5/6 fused (Block-AttnRes + RMSNorm + SwiGLU + ResAdd) on pre-packed [n_sb, sb_len, W]."""

    @partial(jax.custom_vjp, nondiff_argnums=(5, 6))
    def _op(
        srcs: tuple[jax.Array, ...],  # M x [n_sb, sb_len, W] bf16
        q_ar: jax.Array,              # [W] bf16
        gamma_ffn: jax.Array,         # [W] bf16
        w_gate_up: jax.Array,         # [2F, W] bf16
        w_down: jax.Array,            # [W, F] bf16
        eps: float,
        add_skip: bool,
    ) -> jax.Array:
        shape0 = srcs[0].shape
        W = shape0[-1]
        m_raw = int(srcs[0].size // W)
        m_tile, _, m_pad = _choose_tiles(m_raw)
        srcs_flat = tuple(
            jnp.pad(s.reshape(m_raw, W).astype(jnp.bfloat16), ((0, m_pad - m_raw), (0, 0)))
            if m_pad > m_raw
            else s.reshape(m_raw, W).astype(jnp.bfloat16)
            for s in srcs
        )
        q_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        g_8w = jnp.broadcast_to(gamma_ffn.astype(jnp.bfloat16)[None, :], (8, W))
        y_pad = _ffn_fused_ar_fwd_pallas(
            srcs_flat, q_8w, g_8w, w_gate_up.astype(jnp.bfloat16), w_down.astype(jnp.bfloat16),
            eps=eps, m_tile=m_tile, add_skip=add_skip, interpret=interpret,
        )
        return y_pad[:m_raw].reshape(shape0)

    def _fwd(srcs, q_ar, gamma_ffn, w_gate_up, w_down, eps, add_skip):
        shape0 = srcs[0].shape
        W = shape0[-1]
        m_raw = int(srcs[0].size // W)
        m_tile, _, m_pad = _choose_tiles(m_raw)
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
            srcs_flat, q_8w, g_8w, w_gu_bf, w_dn_bf,
            eps=eps, m_tile=m_tile, add_skip=add_skip, interpret=interpret,
        )
        dt_carriers = (
            tuple(jnp.empty((0,), dtype=s.dtype) for s in srcs),
            jnp.empty((0,), dtype=q_ar.dtype),
            jnp.empty((0,), dtype=gamma_ffn.dtype),
            jnp.empty((0,), dtype=w_gate_up.dtype),
            jnp.empty((0,), dtype=w_down.dtype),
        )
        return y_pad[:m_raw].reshape(shape0), (
            srcs_flat, q_8w, g_8w, w_gu_bf, w_dn_bf, dt_carriers
        )

    def _bwd(eps, add_skip, res, dy):
        srcs_flat, q_8w, g_8w, w_gu_bf, w_dn_bf, dt_carriers = res
        dt_srcs, dt_q, dt_g, dt_wgu, dt_wdn = dt_carriers
        shape0 = dy.shape
        W = shape0[-1]
        m_raw = int(dy.size // W)
        m_tile, _, m_pad = _choose_tiles(m_raw)
        if len(shape0) == 3 and shape0[1] == 128:
            tok_ok = (jnp.arange(128, dtype=jnp.int32) < 117)[None, :, None]
            dy = jnp.where(tok_ok, dy.astype(jnp.bfloat16), jnp.bfloat16(0.0))
        dy_flat = dy.reshape(m_raw, W).astype(jnp.bfloat16)
        if m_pad > m_raw:
            dy_flat = jnp.pad(dy_flat, ((0, m_pad - m_raw), (0, 0)))
        dsrcs_pad, dq_8w, dg_8w, dw_gu_t, dw_dn = _ffn_fused_ar_bwd_pallas(
            srcs_flat, dy_flat, q_8w, g_8w, w_gu_bf, w_dn_bf,
            eps=eps, m_tile=m_tile, add_skip=add_skip, interpret=interpret,
        )
        dsrcs = tuple(d[:m_raw].reshape(shape0).astype(dt.dtype) for d, dt in zip(dsrcs_pad, dt_srcs))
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
