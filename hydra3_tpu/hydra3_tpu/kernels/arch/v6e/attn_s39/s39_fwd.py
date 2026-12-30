"""Wave-7 zero-XLU fused AttnRes + RMSNorm + 2-SB dual-head attention forward Pallas kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.attn_s39.pack_utils import _LOG2E, _init_2sb_zero_blocks


def _attn3_fused_ar_fwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [n_sb * 128, W] bf16 (n_sb EVEN!)
    q_ar_8w: jax.Array,  # [8, W] bf16
    gpa_8w: jax.Array,  # [8, W] bf16
    w_qgkv: jax.Array,  # [4W, W] bf16
    gq_t_128: jax.Array,  # [W, 128] bf16
    gk_t_128: jax.Array,  # [W, 128] bf16
    b_h_T_log2: jax.Array,  # [H, 128_key, 128_query] f32
    w_o: jax.Array,  # [W, W] bf16
    *,
    H: int,
    eps: float,
    sb_per_tile: int,
    add_skip: bool,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    n_sb = M_pad // 128
    assert n_sb % 2 == 0 and sb_per_tile % 2 == 0 and W % 128 == 0
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = ((H + 7) // 8) * 8  # 8 for H=6/8 -> native (8, 128) sublane alignment!
    n_pairs = H // 2
    inv_w = 1.0 / float(W)
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E
    v_ar = 32  # 4 VREGs per [32, 128] f32 chunk -> <= 16 live VREGs!

    def _kernel(*refs):
        s_refs = refs[:M]
        qar_ref, gpa_ref, wqgkv_ref, gqt_ref, gkt_ref, bh_ref, wo_ref = refs[M : M + 7]
        y_ref, lse_ref = refs[M + 7 : M + 9]
        (
            xin_sub,
            ln_sub,
            qgkv_sub,
            ag_sub,
            q_mat,
            k_mat,
            v_mat,
            s_buf,
            pT_buf,
        ) = refs[M + 9 : M + 18]

        gpa = gpa_ref[...].astype(jnp.float32)  # [8, W]
        qar = qar_ref[...].astype(jnp.float32)  # [8, W]
        wqgkv = wqgkv_ref[...]
        wo = wo_ref[...]
        _init_2sb_zero_blocks(q_mat, k_mat, v_mat)

        # Python-unrolled loop over 2-SB (M=256) pairs for LLO VPU+MXU+DMA pipelining
        for pair_sb in range(n_pairs_sb):
            s0 = pair_sb * 256
            sb_a = 2 * pair_sb
            sb_b = sb_a + 1

            # 1. Zero-Spill AttnRes (on-demand s_refs) + Pre-Attn RMSNorm (3x128 pre-sum!)
            for r_off in range(0, 256, v_ar):
                r_abs = s0 + r_off
                if M == 1:
                    sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for c in range(0, W, 128):
                        xc = s_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                        xin_sub[r_off : r_off + v_ar, c : c + 128] = xc
                        sq_pa = sq_pa + xc * xc
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)
                else:
                    logits = []
                    for k in range(M):
                        sq_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        dot_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        for c in range(0, W, 128):
                            xc = s_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                            qc = qar[:, c : c + 128][None, :, :]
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
                        xin_sub[r_off : r_off + v_ar, c : c + 128] = xin_c
                        sq_pa = sq_pa + xin_c * xin_c
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)

                for c in range(0, W, 128):
                    xc = xin_sub[r_off : r_off + v_ar, c : c + 128]
                    gc = gpa[:, c : c + 128][None, :, :]
                    ln_sub[r_off : r_off + v_ar, c : c + 128] = (
                        ((xc * rstd_pa).reshape(v_ar // 8, 8, 128) * gc)
                        .reshape(v_ar, 128)
                        .astype(jnp.bfloat16)
                    )

            # 2. MXU w_qgkv at M=256 (100% dual-MXU fill on 4W=1536, zero weight-load bubble!)
            qgkv_sub[...] = lax.dot_general(
                ln_sub[...], wqgkv, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)

            # 3. Zero-XLU Transposed 2-SB Dual-Head [256, 256] Attention across all head-pairs
            lse_a: list[jax.Array] = []
            lse_b: list[jax.Array] = []
            for p in range(n_pairs):
                h0 = 2 * p
                h1 = h0 + 1
                c0 = p * 128
                gq0 = gqt_ref[c0 : c0 + 64, :].astype(jnp.float32)
                gq1 = gqt_ref[c0 + 64 : c0 + 128, :].astype(jnp.float32)
                gk0 = gkt_ref[c0 : c0 + 64, :].astype(jnp.float32)
                gk1 = gkt_ref[c0 + 64 : c0 + 128, :].astype(jnp.float32)

                # Zero-XLU Q-RMSNorm (axis=0 intra-lane VPU vadd on [64, 128], <= 16 VREGs!)
                for _sb_i, sb_off in ((0, 0), (1, 128)):
                    q_t = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, c0 : c0 + 128], 0, 1)
                    q0 = q_t[0:64, :].astype(jnp.float32)
                    rq0 = lax.rsqrt(jnp.sum(q0 * q0, axis=0, keepdims=True) * inv64 + eps)
                    q_mat[sb_off : sb_off + 64, sb_off : sb_off + 128] = (q0 * rq0 * gq0).astype(
                        jnp.bfloat16
                    )

                    q1 = q_t[64:128, :].astype(jnp.float32)
                    rq1 = lax.rsqrt(jnp.sum(q1 * q1, axis=0, keepdims=True) * inv64 + eps)
                    q_mat[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (
                        q1 * rq1 * gq1
                    ).astype(jnp.bfloat16)

                # Zero-XLU K-RMSNorm (axis=0 intra-lane VPU vadd on [64, 128], <= 16 VREGs!)
                for _sb_i, sb_off in ((0, 0), (1, 128)):
                    k_t = jnp.swapaxes(
                        qgkv_sub[sb_off : sb_off + 128, 2 * W + c0 : 2 * W + c0 + 128], 0, 1
                    )
                    k0 = k_t[0:64, :].astype(jnp.float32)
                    rk0 = lax.rsqrt(jnp.sum(k0 * k0, axis=0, keepdims=True) * inv64 + eps)
                    k_mat[sb_off : sb_off + 64, 0:128] = (k0 * rk0 * gk0).astype(jnp.bfloat16)

                    k1 = k_t[64:128, :].astype(jnp.float32)
                    rk1 = lax.rsqrt(jnp.sum(k1 * k1, axis=0, keepdims=True) * inv64 + eps)
                    k_mat[sb_off + 64 : sb_off + 128, 128:256] = (k1 * rk1 * gk1).astype(
                        jnp.bfloat16
                    )

                # MXU QK^T: S_T = k_mat^T @ q_mat -> exact (256, 256, 256) tile, ZERO wasted outputs!
                s_buf[...] = lax.dot_general(
                    k_mat[...],
                    q_mat[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

                # Zero-XLU 16-VREG Quadrant Softmax (axis=0 max & sum over 128 keys -> ZERO XLU!)
                for sb_off, h_off, h_idx, lse_dst in (
                    (0, 0, h0, lse_a),
                    (0, 128, h1, lse_a),
                    (128, 0, h0, lse_b),
                    (128, 128, h1, lse_b),
                ):
                    st = (
                        s_buf[h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                        + bh_ref[h_idx, :, :]
                    )
                    mx = jnp.max(st, axis=0, keepdims=True)
                    e = jnp.exp2(st - mx)
                    sm = jnp.sum(e, axis=0, keepdims=True)
                    lse_dst.append((mx + jnp.log2(sm))[0, :])
                    pT_buf[h_off : h_off + 128, sb_off : sb_off + 128] = (
                        e * lax.reciprocal(sm)
                    ).astype(jnp.bfloat16)

                # Populate v_mat & run MXU PV: O_mat = v_mat @ pT_buf -> exact (256, 256, 256) tile!
                for sb_off in (0, 128):
                    v_t = jnp.swapaxes(
                        qgkv_sub[sb_off : sb_off + 128, 3 * W + c0 : 3 * W + c0 + 128], 0, 1
                    )
                    v_mat[sb_off : sb_off + 64, 0:128] = v_t[0:64, :]
                    v_mat[sb_off + 64 : sb_off + 128, 128:256] = v_t[64:128, :]

                s_buf[...] = lax.dot_general(
                    v_mat[...],
                    pT_buf[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

                # Zero-Spill G1 Sigmoid Gate ([64, 128] halves -> <= 20 VREGs) + BF16 transpose -> ag_sub
                for sb_off in (0, 128):
                    g_t_bf = jnp.swapaxes(
                        qgkv_sub[sb_off : sb_off + 128, W + c0 : W + c0 + 128], 0, 1
                    )
                    o0 = s_buf[sb_off : sb_off + 64, sb_off : sb_off + 128]
                    g0 = g_t_bf[0:64, :].astype(jnp.float32)
                    og0 = (o0 * jax.nn.sigmoid(g0)).astype(jnp.bfloat16)

                    o1 = s_buf[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                    g1 = g_t_bf[64:128, :].astype(jnp.float32)
                    og1 = (o1 * jax.nn.sigmoid(g1)).astype(jnp.bfloat16)

                    ag_sub[sb_off : sb_off + 128, c0 : c0 + 128] = jnp.swapaxes(
                        jnp.concatenate([og0, og1], axis=0), 0, 1
                    )

            while len(lse_a) < H_pad:
                lse_a.append(jnp.zeros((128,), dtype=jnp.float32))
                lse_b.append(jnp.zeros((128,), dtype=jnp.float32))
            lse_ref[sb_a, :, :] = jnp.stack(lse_a, axis=0)
            lse_ref[sb_b, :, :] = jnp.stack(lse_b, axis=0)

            # 4. MXU w_o at M=256 + optional Residual Add
            delta_f = lax.dot_general(
                ag_sub[...], wo, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            if add_skip:
                skip_bf = s_refs[-1][s0 : s0 + 256, :]
                y_ref[s0 : s0 + 256, :] = (skip_bf.astype(jnp.float32) + delta_f).astype(
                    jnp.bfloat16
                )
            else:
                y_ref[s0 : s0 + 256, :] = delta_f.astype(jnp.bfloat16)

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.extend(
        [
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((4 * W, W), lambda i: (0, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((H, 128, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
        ]
    )
    scratch = (
        pltpu.VMEM((256, W), jnp.float32),  # xin_sub
        pltpu.VMEM((256, W), jnp.bfloat16),  # ln_sub
        pltpu.VMEM((256, 4 * W), jnp.bfloat16),  # qgkv_sub
        pltpu.VMEM((256, W), jnp.bfloat16),  # ag_sub
        pltpu.VMEM((256, 256), jnp.bfloat16),  # q_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # k_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # v_mat
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf
        pltpu.VMEM((256, 256), jnp.bfloat16),  # pT_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_sb, H_pad, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=(
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_per_tile, H_pad, 128), lambda i: (i, 0, 0)),
        ),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(*srcs_pad, q_ar_8w, gpa_8w, w_qgkv, gq_t_128, gk_t_128, b_h_T_log2, w_o)
