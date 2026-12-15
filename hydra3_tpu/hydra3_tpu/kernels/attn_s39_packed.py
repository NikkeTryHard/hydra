"""Kernel 1 (Wave-5/6 SOL): 3-Game [128,128] Dual-Head Paired MXU Attention + Fused Block-AttnRes + ResAdd.

Wave-5/6 TPU v6e hardware optimizations:
- 3-Game [128, 128] superblocks (3*39 = 117 + 11 pad = 128 = exact 1x VPU lane width!):
  * [128, 128] FP32 scores = 16 VREGs -> fits inside v6e's 32-VREG file with ZERO spills!
  * 2.0x higher attention density (27.85% vs 13.9%), 2.0x fewer VPU/EUP/XLU elements,
    4.0x smaller b_full & dssum_acc (384 KiB vs 1.5 MiB).
- Dual-Head Paired MXU contractions: packs (h0, h1) into ONE 256-wide MXU matmul for ALL
  attention dots (Fwd: QK^T, PV; Bwd: PV, dV, dP, dQ, dK) -> 2.0x fewer MXU cycles!
- VMEM scratch-staged `lax.fori_loop` over `sb_per_tile = 8` (`m_tile = 1024`) keeps live
  VREGs <= 24, compiles in ~2s, and runs w_qgkv, w_o, dW_qgkv_t, dW_o at full M=1024.
- Fuses M-source Block-AttnRes (M=1..4) + Pre-Attn RMSNorm + optional Residual Add directly
  into Fwd & Bwd -> eliminates 6x standalone K3C AttnRes + ResAdd HBM passes (~5.5 GB saved!).
- Transposes `dW_qgkv_t [W=384, 4W=1536] += ln^T @ dqgkv` -> 100.0% MXU fill (+33.3%!).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np

from . import make_tpu_compiler_params, pl, pltpu

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def _build_packed_128_tables(
    edge_type_39: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build static [128, 128] 3-game edge/mask + MXU one-hot tables (zero gather/scatter!)."""
    edge_128 = np.full((128, 128), 16, dtype=np.int32)
    mask_128 = np.full((128, 128), -1.0e9, dtype=np.float32)
    for g in range(3):
        o = g * 39
        edge_128[o : o + 39, o : o + 39] = edge_type_39
        mask_128[o : o + 39, o : o + 39] = 0.0
    for r in range(117, 128):
        mask_128[r, r] = 0.0
    # [16, 16384] exact 0/1 indicator for zero-gather MXU b_graph expansion
    e128_oh = np.zeros((16, 128 * 128), dtype=np.float32)
    flat_e128 = edge_128.reshape(-1)
    for e in range(16):
        e128_oh[e, flat_e128 == e] = 1.0
    # [1521, 16] exact FP32 indicator for 3-block diagonal fold -> zero-scatter d_b_graph
    e39_oh = np.zeros((39 * 39, 16), dtype=np.float32)
    flat_e39 = edge_type_39.reshape(-1)
    for e in range(16):
        e39_oh[flat_e39 == e, e] = 1.0
    return edge_128, mask_128, e128_oh, e39_oh


def pack_games_3_3d(x_b39w: jax.Array, align_sb: int = 8) -> tuple[jax.Array, int, int]:
    """Pack [B, 39, W] -> [n_sb3, 128, W] with n_sb3 aligned (align_sb=8 => M_pad % 1024 == 0)."""
    B, S, W = x_b39w.shape
    assert S == 39
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 3
    if b_pad > B:
        x_b39w = jnp.pad(x_b39w, ((0, b_pad - B), (0, 0), (0, 0)))
    x_sb = x_b39w.reshape(n_sb, 117, W)
    x_sb = jnp.pad(x_sb, ((0, 0), (0, 11), (0, 0)))  # [n_sb, 128, W]
    return x_sb, n_sb, B


def unpack_games_3_3d(x_sb: jax.Array, n_sb: int, B: int) -> jax.Array:
    W = x_sb.shape[-1]
    return x_sb.reshape(n_sb, 128, W)[:, :117, :].reshape(n_sb * 3, 39, W)[:B]


# Legacy aliases preserved for backward compatibility with older tests/benchmarks
def pack_games_6_3d(x_b39w: jax.Array, align_sb: int = 4) -> tuple[jax.Array, int, int]:
    return pack_games_3_3d(x_b39w, align_sb=align_sb * 2)


def unpack_games_6_3d(x_sb: jax.Array, n_sb: int, B: int) -> jax.Array:
    return unpack_games_3_3d(x_sb, n_sb, B)


def _attn3_fused_ar_fwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [n_sb * 128, W] bf16
    q_ar_8w: jax.Array,               # [8, W] bf16
    gpa_8w: jax.Array,                # [8, W] bf16
    w_qgkv: jax.Array,                # [4W, W] bf16
    gq_8w: jax.Array,                 # [8, W] bf16
    gk_8w: jax.Array,                 # [8, W] bf16
    b_2h_log2: jax.Array,             # [H//2, 128, 256] f32 ([b_{2p} | b_{2p+1}] * LOG2E + mask)
    w_o: jax.Array,                   # [W, W] bf16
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
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    H_pad = ((H + 7) // 8) * 8  # 8 for H=6/8 -> native (8, 128) sublane alignment!
    n_pairs = H // 2

    def _kernel(*refs):
        s_refs = refs[:M]
        qar_ref, gpa_ref, wqgkv_ref, gq_ref, gk_ref, b2h_ref, wo_ref = refs[M : M + 7]
        y_ref, lse_ref = refs[M + 7 : M + 9]
        qgkv_buf, ag_buf = refs[M + 9 : M + 11]

        gpa = gpa_ref[...].astype(jnp.float32)  # [8, W]
        wqgkv = wqgkv_ref[...]
        gq = gq_ref[...].astype(jnp.float32)
        gk = gk_ref[...].astype(jnp.float32)
        wo = wo_ref[...]
        col_idx = jnp.arange(128, dtype=jnp.int32)[None, :]
        m0 = col_idx < 64
        m1 = col_idx >= 64
        scale_log2 = jnp.float32(0.125 * _LOG2E)

        # 1. Fused Block-AttnRes (M=1..4) in VREGs
        if M == 1:
            x_in = s_refs[0][...].astype(jnp.float32)
            skip_f = x_in
        else:
            qv = qar_ref[...].astype(jnp.float32)[None, :, :]  # [1, 8, W]
            xs = []
            logits = []
            for k in range(M):
                xk = s_refs[k][...].astype(jnp.float32)
                xs.append(xk)
                rk = lax.rsqrt(jnp.mean(xk * xk, axis=-1) + eps)
                dk = jnp.sum(xk.reshape(m_tile // 8, 8, W) * qv, axis=-1).reshape(m_tile)
                logits.append(dk * rk)
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            x_in = jnp.zeros((m_tile, W), dtype=jnp.float32)
            for k in range(M):
                x_in = x_in + (exps[k] * inv_s)[:, None] * xs[k]
            skip_f = xs[-1]

        # 2. Fused Pre-Attn RMSNorm + Full M_tile w_qgkv GEMM -> VMEM scratch
        rstd_pa = lax.rsqrt(jnp.mean(x_in * x_in, axis=-1, keepdims=True) + eps)
        ln_all = ((x_in * rstd_pa).reshape(m_tile // 8, 8, W) * gpa[None, :, :]).reshape(m_tile, W).astype(jnp.bfloat16)
        qgkv_buf[...] = lax.dot_general(
            ln_all, wqgkv, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        # 3. Dynamic fori_loop over 3-game [128, 128] superblocks (ZERO VREG spills!)
        def _sb_body(sb, _):
            sl = pl.ds(sb * 128, 128)
            qgkv = qgkv_buf[sl, :]  # [128, 4W] bf16
            out_pairs = []
            lse_rows = []
            for p in range(n_pairs):
                c0 = p * 128
                q_p = qgkv[:, c0 : c0 + 128].astype(jnp.float32)
                g_p = qgkv[:, W + c0 : W + c0 + 128].astype(jnp.float32)
                k_p = qgkv[:, 2 * W + c0 : 2 * W + c0 + 128].astype(jnp.float32)
                v_p = qgkv[:, 3 * W + c0 : 3 * W + c0 + 128]  # [128, 128] bf16

                gq_p = gq[:, c0 : c0 + 128]
                gk_p = gk[:, c0 : c0 + 128]

                q_sq = q_p * q_p
                qs0 = jnp.sum(jnp.where(m0, q_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                qs1 = jnp.sum(jnp.where(m1, q_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                rq = lax.rsqrt(jnp.where(m0, qs0, qs1) + eps)
                qn = ((q_p * rq).reshape(16, 8, 128) * gq_p[None, :, :]).reshape(128, 128).astype(jnp.bfloat16)

                k_sq = k_p * k_p
                ks0 = jnp.sum(jnp.where(m0, k_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                ks1 = jnp.sum(jnp.where(m1, k_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                rk = lax.rsqrt(jnp.where(m0, ks0, ks1) + eps)
                kn = ((k_p * rk).reshape(16, 8, 128) * gk_p[None, :, :]).reshape(128, 128).astype(jnp.bfloat16)

                # Dual-Head Paired QK^T: [128, 128] @ [256, 128]^T -> [128, 256] = [S0 | S1]!
                k_2h = jnp.concatenate(
                    [jnp.where(m0, kn, jnp.bfloat16(0.0)), jnp.where(m1, kn, jnp.bfloat16(0.0))], axis=0
                )
                s_2h = (
                    lax.dot_general(qn, k_2h, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                    * scale_log2
                    + b2h_ref[p, :, :]
                )
                # 16-VREG split softmax for h0 and h1 (zero spills!)
                s0 = s_2h[:, :128]
                mx0 = jnp.max(s0, axis=-1, keepdims=True)
                e0 = jnp.exp2(s0 - mx0)
                sm0 = jnp.sum(e0, axis=-1, keepdims=True)
                lse0 = (mx0 + jnp.log2(sm0))[:, 0]
                p0 = (e0 * lax.reciprocal(sm0)).astype(jnp.bfloat16)

                s1 = s_2h[:, 128:]
                mx1 = jnp.max(s1, axis=-1, keepdims=True)
                e1 = jnp.exp2(s1 - mx1)
                sm1 = jnp.sum(e1, axis=-1, keepdims=True)
                lse1 = (mx1 + jnp.log2(sm1))[:, 0]
                p1 = (e1 * lax.reciprocal(sm1)).astype(jnp.bfloat16)

                # Dual-Head Paired PV: [128, 256] @ [256, 128] -> [128, 128] = [O0 | O1]!
                p_2h = jnp.concatenate([p0, p1], axis=1)
                v_2h = jnp.concatenate(
                    [jnp.where(m0, v_p, jnp.bfloat16(0.0)), jnp.where(m1, v_p, jnp.bfloat16(0.0))], axis=0
                )
                o_raw = lax.dot_general(p_2h, v_2h, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                o_gated = (o_raw * jax.nn.sigmoid(g_p)).astype(jnp.bfloat16)
                out_pairs.append(o_gated)
                lse_rows.extend([lse0, lse1])

            while len(lse_rows) < H_pad:
                lse_rows.append(jnp.zeros((128,), dtype=jnp.float32))
            lse_ref[sb, :, :] = jnp.stack(lse_rows, axis=0)
            ag_buf[sl, :] = jnp.concatenate(out_pairs, axis=-1)
            return None

        lax.fori_loop(0, sb_per_tile, _sb_body, None)

        # 4. Full M_tile w_o GEMM + optional Residual Add
        delta_f = lax.dot_general(
            ag_buf[...], wo, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        if add_skip:
            y_ref[...] = (skip_f + delta_f).astype(jnp.bfloat16)
        else:
            y_ref[...] = delta_f.astype(jnp.bfloat16)

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.extend([
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((4 * W, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((n_pairs, 128, 256), lambda i: (0, 0, 0)),
        pl.BlockSpec((W, W), lambda i: (0, 0)),
    ])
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
        scratch_shapes=(
            pltpu.VMEM((m_tile, 4 * W), jnp.bfloat16),
            pltpu.VMEM((m_tile, W), jnp.bfloat16),
        ),
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(*srcs_pad, q_ar_8w, gpa_8w, w_qgkv, gq_8w, gk_8w, b_2h_log2, w_o)


def _attn3_fused_ar_bwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [n_sb * 128, W] bf16
    dy_pad: jax.Array,                # [n_sb * 128, W] bf16 (zeroed on padded rows!)
    lse_log2: jax.Array,              # [n_sb, H_pad, 128] f32
    q_ar_8w: jax.Array,               # [8, W] bf16
    gpa_8w: jax.Array,                # [8, W] bf16
    w_qgkv: jax.Array,                # [4W, W] bf16
    gq_8w: jax.Array,                 # [8, W] bf16
    gk_8w: jax.Array,                 # [8, W] bf16
    b_2h_log2: jax.Array,             # [H//2, 128, 256] f32
    w_o: jax.Array,                   # [W, W] bf16
    *,
    H: int,
    eps: float,
    sb_per_tile: int,
    add_skip: bool,
    interpret: bool = False,
):
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    n_sb = M_pad // 128
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    H_pad = lse_log2.shape[1]
    n_pairs = H // 2
    inv_w = 1.0 / float(W)

    def _bwd_kernel(*refs):
        s_refs = refs[:M]
        dy_ref, lse_ref, qar_ref, gpa_ref, wqgkv_ref, gq_ref, gk_ref, b2h_ref, wo_ref = refs[M : M + 9]
        ds_refs = refs[M + 9 : 2 * M + 9]
        dqar_out, dgpa_out, dwqgkv_t_out, dgq_out, dgk_out, dssum_out, dwo_out = refs[2 * M + 9 : 2 * M + 16]
        (
            dqar_acc, dgpa_acc, dwqgkv_t_acc, dgq_acc, dgk_acc, dssum_acc, dwo_acc,
            qgkv_buf, ag_buf, dog_buf, dqgkv_buf,
        ) = refs[2 * M + 16 : 2 * M + 27]

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dqar_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dgpa_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            # Transposed [W=384, 4W=1536] -> 100.0% MXU fill on ln^T @ dqgkv!
            dwqgkv_t_acc[...] = jnp.zeros((W, 4 * W), dtype=jnp.float32)
            dgq_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dgk_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((n_pairs, 128, 256), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((W, W), dtype=jnp.float32)

        gpa = gpa_ref[...].astype(jnp.float32)
        wqgkv = wqgkv_ref[...]
        gq = gq_ref[...].astype(jnp.float32)
        gk = gk_ref[...].astype(jnp.float32)
        wo = wo_ref[...]
        dy_bf = dy_ref[...]
        dy_f = dy_bf.astype(jnp.float32)

        col_idx = jnp.arange(128, dtype=jnp.int32)[None, :]
        m0 = col_idx < 64
        m1 = col_idx >= 64
        scale_log2 = jnp.float32(0.125 * _LOG2E)
        inv64 = jnp.float32(1.0 / 64.0)

        # 1. Recompute Block-AttnRes (M=1..4) in VREGs
        if M == 1:
            x_in = s_refs[0][...].astype(jnp.float32)
            xs = [x_in]
            qv = None
            rstds = dots = alphas = None
        else:
            qv = qar_ref[...].astype(jnp.float32)[None, :, :]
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

        # 2. Selective Remat of Pre-Attn RMSNorm + w_qgkv + do_gated
        rstd_pa = lax.rsqrt(jnp.mean(x_in * x_in, axis=-1, keepdims=True) + eps)
        x_unit = x_in * rstd_pa
        ln_all = (x_unit.reshape(m_tile // 8, 8, W) * gpa[None, :, :]).reshape(m_tile, W).astype(jnp.bfloat16)

        qgkv_buf[...] = lax.dot_general(
            ln_all, wqgkv, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        dog_buf[...] = lax.dot_general(
            dy_bf, wo, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        # 3. Dynamic fori_loop over 3-game [128, 128] superblocks (dual-head paired MXU!)
        def _sb_bwd_body(sb, _):
            sl = pl.ds(sb * 128, 128)
            qgkv = qgkv_buf[sl, :]
            do_gated_sb = dog_buf[sl, :].astype(jnp.float32)
            lse_sb = lse_ref[sb, :, :]  # [H_pad, 128] f32

            out_pairs = []
            dq_list = []
            dg_list = []
            dk_list = []
            dv_list = []
            dgq_pairs = []
            dgk_pairs = []

            for p in range(n_pairs):
                c0 = p * 128
                q_p = qgkv[:, c0 : c0 + 128].astype(jnp.float32)
                g_p = qgkv[:, W + c0 : W + c0 + 128].astype(jnp.float32)
                k_p = qgkv[:, 2 * W + c0 : 2 * W + c0 + 128].astype(jnp.float32)
                v_p = qgkv[:, 3 * W + c0 : 3 * W + c0 + 128]  # bf16
                do_gp = do_gated_sb[:, c0 : c0 + 128]

                gq_p = gq[:, c0 : c0 + 128]
                gk_p = gk[:, c0 : c0 + 128]

                q_sq = q_p * q_p
                qs0 = jnp.sum(jnp.where(m0, q_sq, 0.0), axis=-1, keepdims=True) * inv64
                qs1 = jnp.sum(jnp.where(m1, q_sq, 0.0), axis=-1, keepdims=True) * inv64
                rq = lax.rsqrt(jnp.where(m0, qs0, qs1) + eps)
                q_u = q_p * rq
                qn = (q_u.reshape(16, 8, 128) * gq_p[None, :, :]).reshape(128, 128).astype(jnp.bfloat16)

                k_sq = k_p * k_p
                ks0 = jnp.sum(jnp.where(m0, k_sq, 0.0), axis=-1, keepdims=True) * inv64
                ks1 = jnp.sum(jnp.where(m1, k_sq, 0.0), axis=-1, keepdims=True) * inv64
                rk = lax.rsqrt(jnp.where(m0, ks0, ks1) + eps)
                k_u = k_p * rk
                kn = (k_u.reshape(16, 8, 128) * gk_p[None, :, :]).reshape(128, 128).astype(jnp.bfloat16)

                h0 = 2 * p
                h1 = 2 * p + 1

                # Recompute paired scores + P from saved LSE
                k_2h = jnp.concatenate(
                    [jnp.where(m0, kn, jnp.bfloat16(0.0)), jnp.where(m1, kn, jnp.bfloat16(0.0))], axis=0
                )
                s_2h = (
                    lax.dot_general(qn, k_2h, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                    * scale_log2
                    + b2h_ref[p, :, :]
                )
                p0_f = jnp.exp2(s_2h[:, :128] - lse_sb[h0, :][:, None])
                p1_f = jnp.exp2(s_2h[:, 128:] - lse_sb[h1, :][:, None])
                p0 = p0_f.astype(jnp.bfloat16)
                p1 = p1_f.astype(jnp.bfloat16)
                p_2h = jnp.concatenate([p0, p1], axis=1)

                # Recompute paired O_raw
                v_2h = jnp.concatenate(
                    [jnp.where(m0, v_p, jnp.bfloat16(0.0)), jnp.where(m1, v_p, jnp.bfloat16(0.0))], axis=0
                )
                o_raw = lax.dot_general(p_2h, v_2h, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                # G1 sigmoid gate backward
                sig_g = jax.nn.sigmoid(g_p)
                out_pairs.append((o_raw * sig_g).astype(jnp.bfloat16))
                do_raw_f = do_gp * sig_g
                dg_list.append((do_gp * o_raw * sig_g * (1.0 - sig_g)).astype(jnp.bfloat16))

                do_bf = do_raw_f.astype(jnp.bfloat16)
                do_2h = jnp.concatenate(
                    [jnp.where(m0, do_bf, jnp.bfloat16(0.0)), jnp.where(m1, do_bf, jnp.bfloat16(0.0))], axis=0
                )
                # Dual-Head Paired dV = [p0^T @ do0 | p1^T @ do1]
                p_stack = jnp.concatenate([p0, p1], axis=0)
                dv_p = lax.dot_general(p_stack, do_2h, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                dv_list.append(dv_p.astype(jnp.bfloat16))

                # Dual-Head Paired dP = [do0 @ v0^T | do1 @ v1^T]
                dp_2h = lax.dot_general(do_bf, v_2h, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                D0 = jnp.sum(jnp.where(m0, do_raw_f * o_raw, 0.0), axis=-1, keepdims=True)
                D1 = jnp.sum(jnp.where(m1, do_raw_f * o_raw, 0.0), axis=-1, keepdims=True)
                ds0 = p0_f * (dp_2h[:, :128] - D0)
                ds1 = p1_f * (dp_2h[:, 128:] - D1)
                ds_2h_f = jnp.concatenate([ds0, ds1], axis=1)
                dssum_acc[p, :, :] = dssum_acc[p, :, :] + ds_2h_f

                ds0_sc = (ds0 * 0.125).astype(jnp.bfloat16)
                ds1_sc = (ds1 * 0.125).astype(jnp.bfloat16)
                # Dual-Head Paired dQ_n = [ds0_sc @ k0 | ds1_sc @ k1]
                ds_2h_bf = jnp.concatenate([ds0_sc, ds1_sc], axis=1)
                dqn_p = lax.dot_general(ds_2h_bf, k_2h, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                # Dual-Head Paired dK_n = [ds0_sc^T @ q0 | ds1_sc^T @ q1]
                ds_stack = jnp.concatenate([ds0_sc, ds1_sc], axis=0)
                q_2h = jnp.concatenate(
                    [jnp.where(m0, qn, jnp.bfloat16(0.0)), jnp.where(m1, qn, jnp.bfloat16(0.0))], axis=0
                )
                dkn_p = lax.dot_general(ds_stack, q_2h, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                # Paired-head QK-RMSNorm backward
                dgq_pairs.append(jnp.sum((dqn_p * q_u).reshape(16, 8, 128), axis=0))
                dq_x = (dqn_p.reshape(16, 8, 128) * gq_p[None, :, :]).reshape(128, 128)
                qdot0 = jnp.sum(jnp.where(m0, dq_x * q_u, 0.0), axis=-1, keepdims=True) * inv64
                qdot1 = jnp.sum(jnp.where(m1, dq_x * q_u, 0.0), axis=-1, keepdims=True) * inv64
                dq_list.append(((dq_x - q_u * jnp.where(m0, qdot0, qdot1)) * rq).astype(jnp.bfloat16))

                dgk_pairs.append(jnp.sum((dkn_p * k_u).reshape(16, 8, 128), axis=0))
                dk_x = (dkn_p.reshape(16, 8, 128) * gk_p[None, :, :]).reshape(128, 128)
                kdot0 = jnp.sum(jnp.where(m0, dk_x * k_u, 0.0), axis=-1, keepdims=True) * inv64
                kdot1 = jnp.sum(jnp.where(m1, dk_x * k_u, 0.0), axis=-1, keepdims=True) * inv64
                dk_list.append(((dk_x - k_u * jnp.where(m0, kdot0, kdot1)) * rk).astype(jnp.bfloat16))

            dgq_acc[...] = dgq_acc[...] + jnp.concatenate(dgq_pairs, axis=-1)
            dgk_acc[...] = dgk_acc[...] + jnp.concatenate(dgk_pairs, axis=-1)
            ag_buf[sl, :] = jnp.concatenate(out_pairs, axis=-1)
            dqgkv_buf[sl, :] = jnp.concatenate(dq_list + dg_list + dk_list + dv_list, axis=-1)
            return None

        lax.fori_loop(0, sb_per_tile, _sb_bwd_body, None)

        # 4. Full M_tile w_o & w_qgkv backward (dw_qgkv_t [W, 4W] hits 100% MXU fill!)
        dwo_acc[...] = dwo_acc[...] + lax.dot_general(
            dy_bf, ag_buf[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        dqgkv_all = dqgkv_buf[...]
        dwqgkv_t_acc[...] = dwqgkv_t_acc[...] + lax.dot_general(
            ln_all, dqgkv_all, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        d_ln = lax.dot_general(
            dqgkv_all, wqgkv, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        # 5. Pre-Attn RMSNorm backward
        dgpa_acc[...] = dgpa_acc[...] + jnp.sum((d_ln * x_unit).reshape(m_tile // 8, 8, W), axis=0)
        d_xu = (d_ln.reshape(m_tile // 8, 8, W) * gpa[None, :, :]).reshape(m_tile, W)
        dot_pa = jnp.mean(d_xu * x_unit, axis=-1, keepdims=True)
        dx_in = (d_xu - x_unit * dot_pa) * rstd_pa

        # 6. Fused Block-AttnRes backward + Residual Add gradient pass-through
        if M == 1:
            ds_refs[0][...] = (dx_in + dy_f).astype(jnp.bfloat16) if add_skip else dx_in.astype(jnp.bfloat16)
        else:
            assert qv is not None and rstds is not None and dots is not None and alphas is not None
            d_alphas = [jnp.sum(dx_in * xs[k], axis=-1) for k in range(M)]
            s_da = sum(alphas[k] * d_alphas[k] for k in range(M))
            d_logits = [alphas[k] * (d_alphas[k] - s_da) for k in range(M)]

            dq_tile = jnp.zeros((8, W), dtype=jnp.float32)
            for k in range(M):
                dl_rk = d_logits[k] * rstds[k]
                dq_tile = dq_tile + jnp.sum((dl_rk[:, None] * xs[k]).reshape(m_tile // 8, 8, W), axis=0)
            dqar_acc[...] = dqar_acc[...] + dq_tile

            q_tile = jnp.broadcast_to(qv, (m_tile // 8, 8, W)).reshape(m_tile, W)
            for k in range(M):
                dl_rk = d_logits[k] * rstds[k]
                c_k = (d_logits[k] * dots[k] * (rstds[k] * rstds[k] * rstds[k]) * inv_w)[:, None]
                d_sk = alphas[k][:, None] * dx_in + dl_rk[:, None] * q_tile - c_k * xs[k]
                if add_skip and k == M - 1:
                    d_sk = d_sk + dy_f
                ds_refs[k][...] = d_sk.astype(jnp.bfloat16)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            dqar_out[...] = dqar_acc[...]
            dgpa_out[...] = dgpa_acc[...]
            dwqgkv_t_out[...] = dwqgkv_t_acc[...]
            dgq_out[...] = dgq_acc[...]
            dgk_out[...] = dgk_acc[...]
            dssum_out[...] = dssum_acc[...]
            dwo_out[...] = dwo_acc[...]

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.extend([
        pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
        pl.BlockSpec((sb_per_tile, H_pad, 128), lambda i: (i, 0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((4 * W, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((n_pairs, 128, 256), lambda i: (0, 0, 0)),
        pl.BlockSpec((W, W), lambda i: (0, 0)),
    ])
    out_shapes = tuple(jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16) for _ in range(M)) + (
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((W, 4 * W), jnp.float32),
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((n_pairs, 128, 256), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
    )
    out_specs = tuple(pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)) + (
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((W, 4 * W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((8, W), lambda i: (0, 0)),
        pl.BlockSpec((n_pairs, 128, 256), lambda i: (0, 0, 0)),
        pl.BlockSpec((W, W), lambda i: (0, 0)),
    )
    scratch = (
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((W, 4 * W), jnp.float32),
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((n_pairs, 128, 256), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((m_tile, 4 * W), jnp.bfloat16),
        pltpu.VMEM((m_tile, W), jnp.bfloat16),
        pltpu.VMEM((m_tile, W), jnp.bfloat16),
        pltpu.VMEM((m_tile, 4 * W), jnp.bfloat16),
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
    )(*srcs_pad, dy_pad, lse_log2, q_ar_8w, gpa_8w, w_qgkv, gq_8w, gk_8w, b_2h_log2, w_o)
    return outs[:M], outs[M], outs[M + 1], outs[M + 2], outs[M + 3], outs[M + 4], outs[M + 5], outs[M + 6]


def make_attn3_fused_ar_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Build Wave-5/6 fused (Block-AttnRes + Pre-Attn RMSNorm + 3-Game Dual-Head Attn + ResAdd)."""
    _, mask_128_np, e128_oh_np, e39_oh_np = _build_packed_128_tables(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_bf16 = jnp.asarray(e128_oh_np, dtype=jnp.bfloat16)  # [16, 16384]
    e39_oh_f32 = jnp.asarray(e39_oh_np, dtype=jnp.float32)      # [1521, 16]

    def _expand_b_2h(b_graph: jax.Array, H: int) -> jax.Array:
        b_128 = (
            lax.dot_general(
                b_graph.astype(jnp.bfloat16), e128_oh_bf16, (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).reshape(H, 128, 128)
            * jnp.float32(_LOG2E)
            + mask_128_f32[None, :, :]
        )
        # Pack pairs [H//2, 128, 256] so b2h_ref[p] is one contiguous VMEM load!
        return jnp.concatenate([b_128[0::2], b_128[1::2]], axis=-1)

    def _fold_db_graph(dssum_2h: jax.Array, H: int) -> jax.Array:
        # Unpack [H//2, 128, 256] -> [H, 128, 128], fold 3 diagonal 39x39 blocks -> [H, 16]
        d0 = dssum_2h[:, :, :128]
        d1 = dssum_2h[:, :, 128:]
        ds_h = jnp.stack([d0, d1], axis=1).reshape(H, 128, 128)
        d39 = (
            ds_h[:, 0:39, 0:39]
            + ds_h[:, 39:78, 39:78]
            + ds_h[:, 78:117, 78:117]
        )
        return lax.dot_general(
            d39.reshape(H, 1521), e39_oh_f32, (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    @partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10))
    def _op(
        srcs: tuple[jax.Array, ...],  # M x [n_sb, 128, W] bf16
        q_ar: jax.Array,              # [W] bf16
        gamma_pre_attn: jax.Array,    # [W] bf16
        w_qgkv: jax.Array,            # [4W, W] bf16
        gamma_q: jax.Array,           # [W] bf16
        gamma_k: jax.Array,           # [W] bf16
        b_graph: jax.Array,           # [H, 16] bf16
        w_o: jax.Array,               # [W, W] bf16
        H: int,
        eps: float,
        add_skip: bool,
    ) -> jax.Array:
        n_sb, sb_len, W = srcs[0].shape
        assert sb_len == 128
        sb_per_tile = 8 if (n_sb % 8 == 0) else (4 if (n_sb % 4 == 0) else (2 if (n_sb % 2 == 0) else 1))
        srcs_2d = tuple(s.reshape(n_sb * 128, W).astype(jnp.bfloat16) for s in srcs)
        q_ar_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        gpa_8w = jnp.broadcast_to(gamma_pre_attn.astype(jnp.bfloat16)[None, :], (8, W))
        gq_8w = jnp.broadcast_to(gamma_q.astype(jnp.bfloat16)[None, :], (8, W))
        gk_8w = jnp.broadcast_to(gamma_k.astype(jnp.bfloat16)[None, :], (8, W))
        b_2h = _expand_b_2h(b_graph, H)
        y_2d, _ = _attn3_fused_ar_fwd_pallas(
            srcs_2d, q_ar_8w, gpa_8w, w_qgkv.astype(jnp.bfloat16), gq_8w, gk_8w, b_2h,
            w_o.astype(jnp.bfloat16), H=H, eps=eps, sb_per_tile=sb_per_tile,
            add_skip=add_skip, interpret=interpret,
        )
        return y_2d.reshape(n_sb, 128, W)

    def _fwd(srcs, q_ar, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps, add_skip):
        n_sb, sb_len, W = srcs[0].shape
        assert sb_len == 128
        sb_per_tile = 8 if (n_sb % 8 == 0) else (4 if (n_sb % 4 == 0) else (2 if (n_sb % 2 == 0) else 1))
        srcs_2d = tuple(s.reshape(n_sb * 128, W).astype(jnp.bfloat16) for s in srcs)
        q_ar_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        gpa_8w = jnp.broadcast_to(gamma_pre_attn.astype(jnp.bfloat16)[None, :], (8, W))
        gq_8w = jnp.broadcast_to(gamma_q.astype(jnp.bfloat16)[None, :], (8, W))
        gk_8w = jnp.broadcast_to(gamma_k.astype(jnp.bfloat16)[None, :], (8, W))
        wq_bf = w_qgkv.astype(jnp.bfloat16)
        wo_bf = w_o.astype(jnp.bfloat16)
        b_2h = _expand_b_2h(b_graph, H)
        y_2d, lse = _attn3_fused_ar_fwd_pallas(
            srcs_2d, q_ar_8w, gpa_8w, wq_bf, gq_8w, gk_8w, b_2h, wo_bf,
            H=H, eps=eps, sb_per_tile=sb_per_tile, add_skip=add_skip, interpret=interpret,
        )
        # 0-byte dtype carriers keep exact primal dtypes without non-JAX leaves in res
        dt_carriers = (
            tuple(jnp.empty((0,), dtype=s.dtype) for s in srcs),
            jnp.empty((0,), dtype=q_ar.dtype),
            jnp.empty((0,), dtype=gamma_pre_attn.dtype),
            jnp.empty((0,), dtype=w_qgkv.dtype),
            jnp.empty((0,), dtype=gamma_q.dtype),
            jnp.empty((0,), dtype=gamma_k.dtype),
            jnp.empty((0,), dtype=b_graph.dtype),
            jnp.empty((0,), dtype=w_o.dtype),
        )
        return y_2d.reshape(n_sb, 128, W), (
            srcs_2d, lse, q_ar_8w, gpa_8w, wq_bf, gq_8w, gk_8w, b_2h, wo_bf, dt_carriers
        )

    def _bwd(H, eps, add_skip, res, dy):
        srcs_2d, lse, q_ar_8w, gpa_8w, wq_bf, gq_8w, gk_8w, b_2h, wo_bf, dt_carriers = res
        dt_srcs, dt_qar, dt_gpa, dt_wq, dt_gq, dt_gk, dt_bg, dt_wo = dt_carriers
        n_sb, sb_len, W = dy.shape
        assert sb_len == 128
        sb_per_tile = 8 if (n_sb % 8 == 0) else (4 if (n_sb % 4 == 0) else (2 if (n_sb % 2 == 0) else 1))
        # Zero out the 11 padding tokens per 128-token superblock in dy so dW/d_b_graph stay exact!
        dy_3d = dy.reshape(n_sb, 128, W).astype(jnp.bfloat16)
        tok_ok = (jnp.arange(128, dtype=jnp.int32) < 117)[None, :, None]
        dy_2d = jnp.where(tok_ok, dy_3d, jnp.bfloat16(0.0)).reshape(n_sb * 128, W)

        dsrcs_2d, dqar_8w, dgpa_8w, dwqgkv_t, dgq_8w, dgk_8w, dssum_2h, dwo = _attn3_fused_ar_bwd_pallas(
            srcs_2d, dy_2d, lse, q_ar_8w, gpa_8w, wq_bf, gq_8w, gk_8w, b_2h, wo_bf,
            H=H, eps=eps, sb_per_tile=sb_per_tile, add_skip=add_skip, interpret=interpret,
        )
        dsrcs = tuple(d.reshape(n_sb, 128, W).astype(dt.dtype) for d, dt in zip(dsrcs_2d, dt_srcs))
        dq_ar = jnp.sum(dqar_8w, axis=0).astype(dt_qar.dtype)
        dgpa = jnp.sum(dgpa_8w, axis=0).astype(dt_gpa.dtype)
        dwqgkv = jnp.swapaxes(dwqgkv_t, 0, 1).astype(dt_wq.dtype)
        dgq = jnp.sum(dgq_8w, axis=0).astype(dt_gq.dtype)
        dgk = jnp.sum(dgk_8w, axis=0).astype(dt_gk.dtype)
        db_graph = _fold_db_graph(dssum_2h, H).astype(dt_bg.dtype)
        return dsrcs, dq_ar, dgpa, dwqgkv, dgq, dgk, db_graph, dwo.astype(dt_wo.dtype)

    _op.defvjp(_fwd, _bwd)
    return _op


def make_attn_s39_prepacked_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Standalone pre-packed [n_sb, 128, W] attention wrapper (M=1, add_skip=False)."""
    fused = make_attn3_fused_ar_op(edge_type_39, interpret=interpret)

    def _op(x_sb, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps):
        q_dummy = jnp.zeros((x_sb.shape[-1],), dtype=jnp.bfloat16)
        return fused((x_sb,), q_dummy, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps, False)

    return _op


def make_attn_s39_packed_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Standalone [B, 39, W] attention wrapper (packs/unpacks 3-game [128, 128])."""
    pre_op = make_attn_s39_prepacked_op(edge_type_39, interpret=interpret)

    def _op(attn_in, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps):
        B = attn_in.shape[0]
        align_sb = 8 if B >= 24 else (4 if B >= 12 else (2 if B >= 6 else 1))
        x_sb, n_sb, _ = pack_games_3_3d(attn_in, align_sb=align_sb)
        y_sb = pre_op(x_sb, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps)
        return unpack_games_3_3d(y_sb, n_sb, B)

    return _op
