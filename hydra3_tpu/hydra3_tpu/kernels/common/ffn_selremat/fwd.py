"""Forward Pallas kernel for zero-spill fused Block-AttnRes + RMSNorm + SwiGLU FFN + ResAdd."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ... import make_tpu_compiler_params, pl, pltpu

_LOG2E = 1.4426950408889634


def _ffn_fused_ar_fwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [M_pad, W] bf16
    q_8w: jax.Array,  # [8, W] bf16 (ignored if M==1)
    gamma_8w: jax.Array,  # [8, W] bf16
    w_gu: jax.Array,  # [2F, W] bf16
    w_down: jax.Array,  # [W, F] bf16
    *,
    eps: float,
    m_tile: int,
    m_sub: int,
    add_skip: bool,
    interpret: bool = False,
) -> jax.Array:
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    F = w_down.shape[1]
    assert W % 128 == 0 and F % 128 == 0
    assert m_tile % m_sub == 0 and m_sub % 64 == 0
    n_tiles = M_pad // m_tile
    n_sub = m_tile // m_sub
    inv_w = 1.0 / float(W)
    v_ar = 32  # 4 VREGs per [32, 128] f32 chunk -> <= 16 live VREGs in AttnRes/RMSNorm
    v_sw = 64  # 8 VREGs per [64, 128] f32 chunk -> <= 16 live VREGs in SwiGLU Fwd

    def _kernel(*refs):
        s_refs = refs[:M]
        q_ref, gamma_ref, w_gu_ref, w_down_ref, y_ref = refs[M : M + 5]
        ln_buf, gu_buf, act_buf, xin_buf = refs[M + 5 : M + 9]

        g_8w = gamma_ref[...].astype(jnp.float32)  # [8, W]
        q_8w_f = q_ref[...].astype(jnp.float32)  # [8, W]
        w_gu_v = w_gu_ref[...]
        w_dn_v = w_down_ref[...]

        # Python-unrolled outer pipeline over m_sub=256 FFN chunks for LLO MXU/VPU/DMA overlap
        for s_idx in range(n_sub):
            s0 = s_idx * m_sub

            # 1. Zero-Spill AttnRes (on-demand s_refs reload) + Pre-FFN RMSNorm (3x128 pre-sum!)
            for r_off in range(0, m_sub, v_ar):
                r_abs = s0 + r_off
                if M == 1:
                    sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for c in range(0, W, 128):
                        xc = s_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                        xin_buf[r_off : r_off + v_ar, c : c + 128] = xc
                        sq_pa = sq_pa + xc * xc
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)
                else:
                    logits = []
                    for k in range(M):
                        sq_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        dot_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        for c in range(0, W, 128):
                            xc = s_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                            qc = q_8w_f[:, c : c + 128][None, :, :]
                            sq_128 = sq_128 + xc * xc
                            dot_128 = dot_128 + (xc.reshape(v_ar // 8, 8, 128) * qc).reshape(
                                v_ar, 128
                            )
                        rk = lax.rsqrt(jnp.sum(sq_128, axis=-1, keepdims=True) * inv_w + eps)
                        dk = jnp.sum(dot_128, axis=-1, keepdims=True)
                        logits.append(dk * rk)
                    mx = logits[0]
                    for k in range(1, M):
                        mx = jnp.maximum(mx, logits[k])
                    exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
                    inv_s = lax.reciprocal(sum(exps))
                    alphas = [exps[k] * inv_s for k in range(M)]

                    sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for c in range(0, W, 128):
                        xin_c = alphas[0] * s_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(
                            jnp.float32
                        )
                        for k in range(1, M):
                            xin_c = xin_c + alphas[k] * s_refs[k][
                                r_abs : r_abs + v_ar, c : c + 128
                            ].astype(jnp.float32)
                        xin_buf[r_off : r_off + v_ar, c : c + 128] = xin_c
                        sq_pa = sq_pa + xin_c * xin_c
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)

                for c in range(0, W, 128):
                    xc = xin_buf[r_off : r_off + v_ar, c : c + 128]
                    gc = g_8w[:, c : c + 128][None, :, :]
                    ln_buf[r_off : r_off + v_ar, c : c + 128] = (
                        ((xc * rstd_pa).reshape(v_ar // 8, 8, 128) * gc)
                        .reshape(v_ar, 128)
                        .astype(jnp.bfloat16)
                    )

            # 2. MXU w_gate_up [m_sub=256, W=384] @ [2F=2048, W=384]^T -> gu_buf [256, 2048] bf16
            gu_buf[...] = lax.dot_general(
                ln_buf[...], w_gu_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)

            # 3. Zero-Spill SwiGLU VPU sub-tiled at (64, 128) -> peak <= 16 VREGs!
            for r_off in range(0, m_sub, v_sw):
                for c in range(0, F, 128):
                    g = gu_buf[r_off : r_off + v_sw, c : c + 128].astype(jnp.float32)
                    silu_g = jax.nn.silu(g)
                    u = gu_buf[r_off : r_off + v_sw, F + c : F + c + 128].astype(jnp.float32)
                    act_buf[r_off : r_off + v_sw, c : c + 128] = (silu_g * u).astype(jnp.bfloat16)

            # 4. MXU w_down [m_sub=256, F=1024] @ [W=384, F=1024]^T + optional Residual Add
            delta_f = lax.dot_general(
                act_buf[...], w_dn_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            if add_skip:
                skip_bf = s_refs[-1][s0 : s0 + m_sub, :]
                y_ref[s0 : s0 + m_sub, :] = (skip_bf.astype(jnp.float32) + delta_f).astype(
                    jnp.bfloat16
                )
            else:
                y_ref[s0 : s0 + m_sub, :] = delta_f.astype(jnp.bfloat16)

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.extend(
        [
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((2 * F, W), lambda i: (0, 0)),
            pl.BlockSpec((W, F), lambda i: (0, 0)),
        ]
    )
    scratch = (
        pltpu.VMEM((m_sub, W), jnp.bfloat16),  # ln_buf
        pltpu.VMEM((m_sub, 2 * F), jnp.bfloat16),  # gu_buf
        pltpu.VMEM((m_sub, F), jnp.bfloat16),  # act_buf
        pltpu.VMEM((m_sub, W), jnp.float32),  # xin_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(*srcs_pad, q_8w, gamma_8w, w_gu, w_down)
