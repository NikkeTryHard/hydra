"""Kernel 1: 6-Game Packed S=39 Graph-Bias G1 Attention + Fused w_qgkv/w_o Selective Remat.

TPU v6e design:
- Packs 6 games (6 * 39 = 234 tokens + 22 pad = 256) into ONE native 256x256 MXU superblock.
- Zero games straddle a 256-token tile boundary -> 1-pass exp2 softmax (no online tiling!).
- Pairs adjacent 64-dim heads into native (256, 128) VREG tiles to avoid 64-wide minor-axis
  VPU layout shuffles while taking the exact same MXU cycles on v6e's 256x256 MXUs.
- Backward uses Selective VMEM Remat (saves ONLY ln_attn + tiny lse_log2; ZERO HBM writes
  for qgkv[4W], Q_n, K_n, P, or O_raw!) and atomic-free VMEM accumulation for dW_qgkv,
  dW_o, d_gamma_q/k, and dS_sum[H, 256, 256] -> exact d_b_graph[H, 16].
"""

from __future__ import annotations

from functools import partial
import math

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np

from . import pl, pltpu

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def _build_packed_256_tables(
    edge_type_39: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build static [256, 256] edge index/mask + MXU one-hot tables (zero gather/scatter!)."""
    edge_256 = np.full((256, 256), 16, dtype=np.int32)
    mask_256 = np.full((256, 256), -1.0e9, dtype=np.float32)
    for g in range(6):
        o = g * 39
        edge_256[o : o + 39, o : o + 39] = edge_type_39
        mask_256[o : o + 39, o : o + 39] = 0.0
    # Prevent all -1e9 rows on the 22 padding queries (V=0 there anyway)
    for r in range(234, 256):
        mask_256[r, r] = 0.0
    # [16, 65536] exact 0/1 indicator (BF16 exact!) for zero-gather MXU b_graph expansion
    e256_oh = np.zeros((16, 256 * 256), dtype=np.float32)
    flat_e256 = edge_256.reshape(-1)
    for e in range(16):
        e256_oh[e, flat_e256 == e] = 1.0
    # [1521, 16] exact FP32 indicator for 6-block diagonal fold -> zero-scatter d_b_graph
    e39_oh = np.zeros((39 * 39, 16), dtype=np.float32)
    flat_e39 = edge_type_39.reshape(-1)
    for e in range(16):
        e39_oh[flat_e39 == e, e] = 1.0
    return edge_256, mask_256, e256_oh, e39_oh


def pack_games_6_3d(x_b39w: jax.Array, align_sb: int = 4) -> tuple[jax.Array, int, int]:
    """Pack [B, 39, W] -> [n_sb, 256, W] with n_sb aligned (e.g. 4 => M_raw % 1024 == 0)."""
    B, S, W = x_b39w.shape
    assert S == 39
    n_sb_raw = (B + 5) // 6
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 6
    if b_pad > B:
        x_b39w = jnp.pad(x_b39w, ((0, b_pad - B), (0, 0), (0, 0)))
    x_sb = x_b39w.reshape(n_sb, 234, W)
    x_sb = jnp.pad(x_sb, ((0, 0), (0, 22), (0, 0)))  # [n_sb, 256, W]
    return x_sb, n_sb, B


def unpack_games_6_3d(x_sb: jax.Array, n_sb: int, B: int) -> jax.Array:
    W = x_sb.shape[-1]
    return x_sb.reshape(n_sb, 256, W)[:, :234, :].reshape(n_sb * 6, 39, W)[:B]


def _pack_games_6(x_b39w: jax.Array, sb_per_tile: int) -> tuple[jax.Array, int, int]:
    """Pack [B, 39, W] -> [n_sb * 256, W] where n_sb is a multiple of sb_per_tile."""
    x_sb, n_sb, B = pack_games_6_3d(x_b39w, align_sb=sb_per_tile)
    return x_sb.reshape(n_sb * 256, x_b39w.shape[2]), n_sb, B


def _unpack_games_6(x_packed: jax.Array, n_sb: int, B: int) -> jax.Array:
    return unpack_games_6_3d(x_packed, n_sb, B)


def _attn_fwd_pallas(
    x_pad: jax.Array,         # [n_sb * 256, W] bf16 (pre-norm attn_in!)
    gpa_8w: jax.Array,        # [8, W] bf16 (gamma_pre_attn)
    w_qgkv: jax.Array,        # [4W, W] bf16
    gq_8w: jax.Array,         # [8, W] bf16
    gk_8w: jax.Array,         # [8, W] bf16
    b_full_log2: jax.Array,   # [H, 256, 256] f32 (graph_bias * LOG2E + block mask)
    w_o: jax.Array,           # [W, W] bf16
    *,
    H: int,
    eps: float,
    sb_per_tile: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    M_pad, W = x_pad.shape
    n_sb = M_pad // 256
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 256
    H_pad = ((H + 7) // 8) * 8  # 8 for H=6/8 -> (8, 256) native alignment
    n_pairs = H // 2

    def _kernel(x_ref, gpa_ref, wqgkv_ref, gq_ref, gk_ref, bfull_ref, wo_ref, y_ref, lse_ref):
        gpa = gpa_ref[...].astype(jnp.float32)  # [8, W]
        wqgkv = wqgkv_ref[...]
        gq = gq_ref[...].astype(jnp.float32)    # [8, W]
        gk = gk_ref[...].astype(jnp.float32)
        wo = wo_ref[...]
        col_idx = jnp.arange(128, dtype=jnp.int32)[None, :]
        m0 = col_idx < 64
        m1 = col_idx >= 64
        scale_log2 = jnp.float32(0.125 * _LOG2E)

        # Fused Pre-Attn RMSNorm in VREGs (eliminates 6x [B, 39, W] ln_attn HBM traffic!)
        x_f = x_ref[...].astype(jnp.float32)  # [m_tile, W]
        rstd_pa = lax.rsqrt(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + eps)
        ln_all = ((x_f * rstd_pa).reshape(m_tile // 8, 8, W) * gpa[None, :, :]).reshape(m_tile, W).astype(jnp.bfloat16)

        qgkv_all = lax.dot_general(
            ln_all, wqgkv, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)  # [m_tile, 4W]

        gated_sbs = []
        for sb in range(sb_per_tile):
            qgkv = qgkv_all[sb * 256 : (sb + 1) * 256, :]  # [256, 4W]

            out_pairs = []
            lse_rows = []
            for p in range(n_pairs):
                c0 = p * 128
                q_p = qgkv[:, c0 : c0 + 128].astype(jnp.float32)
                g_p = qgkv[:, W + c0 : W + c0 + 128].astype(jnp.float32)
                k_p = qgkv[:, 2 * W + c0 : 2 * W + c0 + 128].astype(jnp.float32)
                v_p = qgkv[:, 3 * W + c0 : 3 * W + c0 + 128]  # bf16

                # Native (256, 128) paired-head QK-RMSNorm (zero 64-wide layout shuffles!)
                gq_p = gq[:, c0 : c0 + 128]  # [8, 128]
                gk_p = gk[:, c0 : c0 + 128]

                q_sq = q_p * q_p
                qs0 = jnp.sum(jnp.where(m0, q_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                qs1 = jnp.sum(jnp.where(m1, q_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                rq = lax.rsqrt(jnp.where(m0, qs0, qs1) + eps)
                qn = ((q_p * rq).reshape(32, 8, 128) * gq_p[None, :, :]).reshape(256, 128).astype(jnp.bfloat16)

                k_sq = k_p * k_p
                ks0 = jnp.sum(jnp.where(m0, k_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                ks1 = jnp.sum(jnp.where(m1, k_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                rk = lax.rsqrt(jnp.where(m0, ks0, ks1) + eps)
                kn = ((k_p * rk).reshape(32, 8, 128) * gk_p[None, :, :]).reshape(256, 128).astype(jnp.bfloat16)

                # Head 2*p
                h0 = 2 * p
                q0 = jnp.where(m0, qn, jnp.bfloat16(0.0))
                k0 = jnp.where(m0, kn, jnp.bfloat16(0.0))
                s0 = lax.dot_general(q0, k0, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                s0 = s0 * scale_log2 + bfull_ref[h0, :, :]
                mx0 = jnp.max(s0, axis=-1, keepdims=True)
                e0 = jnp.exp2(s0 - mx0)
                sm0 = jnp.sum(e0, axis=-1, keepdims=True)
                lse0 = (mx0 + jnp.log2(sm0))[:, 0]  # [256]
                p0 = (e0 * lax.reciprocal(sm0)).astype(jnp.bfloat16)
                o0 = lax.dot_general(p0, v_p, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                # Head 2*p + 1
                h1 = 2 * p + 1
                q1 = jnp.where(m1, qn, jnp.bfloat16(0.0))
                k1 = jnp.where(m1, kn, jnp.bfloat16(0.0))
                s1 = lax.dot_general(q1, k1, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                s1 = s1 * scale_log2 + bfull_ref[h1, :, :]
                mx1 = jnp.max(s1, axis=-1, keepdims=True)
                e1 = jnp.exp2(s1 - mx1)
                sm1 = jnp.sum(e1, axis=-1, keepdims=True)
                lse1 = (mx1 + jnp.log2(sm1))[:, 0]  # [256]
                p1 = (e1 * lax.reciprocal(sm1)).astype(jnp.bfloat16)
                o1 = lax.dot_general(p1, v_p, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                o_raw = jnp.where(m0, o0, o1)
                o_gated = (o_raw * jax.nn.sigmoid(g_p)).astype(jnp.bfloat16)
                out_pairs.append(o_gated)
                lse_rows.extend([lse0, lse1])

            while len(lse_rows) < H_pad:
                lse_rows.append(jnp.zeros((256,), dtype=jnp.float32))
            lse_ref[sb, :, :] = jnp.stack(lse_rows, axis=0)  # [H_pad, 256]
            gated_sbs.append(jnp.concatenate(out_pairs, axis=-1))

        attn_gated_all = jnp.concatenate(gated_sbs, axis=0) if sb_per_tile > 1 else gated_sbs[0]
        y_ref[...] = lax.dot_general(
            attn_gated_all, wo, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_sb, H_pad, 256), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((4 * W, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((H, 256, 256), lambda i: (0, 0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_per_tile, H_pad, 256), lambda i: (i, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret_arg,
    )(x_pad, gpa_8w, w_qgkv, gq_8w, gk_8w, b_full_log2, w_o)


def _attn_bwd_pallas(
    x_pad: jax.Array,         # [n_sb * 256, W] bf16 (pre-norm attn_in!)
    dy_pad: jax.Array,        # [n_sb * 256, W] bf16 (zero on padded rows!)
    lse_log2: jax.Array,      # [n_sb, H_pad, 256] f32
    gpa_8w: jax.Array,        # [8, W] bf16
    w_qgkv: jax.Array,        # [4W, W] bf16
    gq_8w: jax.Array,         # [8, W] bf16
    gk_8w: jax.Array,         # [8, W] bf16
    b_full_log2: jax.Array,   # [H, 256, 256] f32
    w_o: jax.Array,           # [W, W] bf16
    *,
    H: int,
    eps: float,
    sb_per_tile: int,
    interpret: bool = False,
):
    M_pad, W = x_pad.shape
    n_sb = M_pad // 256
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 256
    H_pad = lse_log2.shape[1]
    n_pairs = H // 2

    def _bwd_kernel(
        x_ref, dy_ref, lse_ref, gpa_ref, wqgkv_ref, gq_ref, gk_ref, bfull_ref, wo_ref,
        dx_ref, dgpa_out, dwqgkv_out, dgq_out, dgk_out, dssum_out, dwo_out,
        dgpa_acc, dwqgkv_acc, dgq_acc, dgk_acc, dssum_acc, dwo_acc,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dgpa_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dwqgkv_acc[...] = jnp.zeros((4 * W, W), dtype=jnp.float32)
            dgq_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dgk_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((H, 256, 256), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((W, W), dtype=jnp.float32)

        gpa = gpa_ref[...].astype(jnp.float32)
        wqgkv = wqgkv_ref[...]
        gq = gq_ref[...].astype(jnp.float32)
        gk = gk_ref[...].astype(jnp.float32)
        wo = wo_ref[...]
        col_idx = jnp.arange(128, dtype=jnp.int32)[None, :]
        m0 = col_idx < 64
        m1 = col_idx >= 64
        scale_log2 = jnp.float32(0.125 * _LOG2E)

        # Selective VMEM recompute of Pre-Attn RMSNorm
        x_f = x_ref[...].astype(jnp.float32)
        rstd_pa = lax.rsqrt(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + eps)
        x_unit = x_f * rstd_pa
        ln_all = (x_unit.reshape(m_tile // 8, 8, W) * gpa[None, :, :]).reshape(m_tile, W).astype(jnp.bfloat16)

        dy_all = dy_ref[...]  # [m_tile, W] bf16
        # Dual-MXU projections over full [m_tile, W]
        do_gated_full = lax.dot_general(
            dy_all, wo, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        qgkv_all = lax.dot_general(
            ln_all, wqgkv, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        gated_sbs = []
        dqgkv_sbs = []
        for sb in range(sb_per_tile):
            qgkv = qgkv_all[sb * 256 : (sb + 1) * 256, :]
            do_gated_all = do_gated_full[sb * 256 : (sb + 1) * 256, :]

            out_pairs = []
            dq_list, dg_list, dk_list, dv_list = [], [], [], []
            dgq_cols, dgk_cols = [], []

            for p in range(n_pairs):
                c0 = p * 128
                q_p = qgkv[:, c0 : c0 + 128].astype(jnp.float32)
                g_p = qgkv[:, W + c0 : W + c0 + 128].astype(jnp.float32)
                k_p = qgkv[:, 2 * W + c0 : 2 * W + c0 + 128].astype(jnp.float32)
                v_p = qgkv[:, 3 * W + c0 : 3 * W + c0 + 128]  # bf16
                gq_p = gq[:, c0 : c0 + 128]
                gk_p = gk[:, c0 : c0 + 128]

                # Recompute QK-RMSNorm
                q_sq = q_p * q_p
                qs0 = jnp.sum(jnp.where(m0, q_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                qs1 = jnp.sum(jnp.where(m1, q_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                rq = lax.rsqrt(jnp.where(m0, qs0, qs1) + eps)
                q_unit = q_p * rq
                qn = (q_unit.reshape(32, 8, 128) * gq_p[None, :, :]).reshape(256, 128).astype(jnp.bfloat16)

                k_sq = k_p * k_p
                ks0 = jnp.sum(jnp.where(m0, k_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                ks1 = jnp.sum(jnp.where(m1, k_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                rk = lax.rsqrt(jnp.where(m0, ks0, ks1) + eps)
                k_unit = k_p * rk
                kn = (k_unit.reshape(32, 8, 128) * gk_p[None, :, :]).reshape(256, 128).astype(jnp.bfloat16)

                # Recompute P0, O0 and P1, O1 from saved lse_log2!
                h0, h1 = 2 * p, 2 * p + 1
                q0, k0 = jnp.where(m0, qn, jnp.bfloat16(0.0)), jnp.where(m0, kn, jnp.bfloat16(0.0))
                s0 = lax.dot_general(q0, k0, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                s0 = s0 * scale_log2 + bfull_ref[h0, :, :]
                p0_f = jnp.exp2(s0 - lse_ref[sb, h0, :][:, None])
                p0 = p0_f.astype(jnp.bfloat16)
                o0 = lax.dot_general(p0, v_p, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                q1, k1 = jnp.where(m1, qn, jnp.bfloat16(0.0)), jnp.where(m1, kn, jnp.bfloat16(0.0))
                s1 = lax.dot_general(q1, k1, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                s1 = s1 * scale_log2 + bfull_ref[h1, :, :]
                p1_f = jnp.exp2(s1 - lse_ref[sb, h1, :][:, None])
                p1 = p1_f.astype(jnp.bfloat16)
                o1 = lax.dot_general(p1, v_p, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                o_raw = jnp.where(m0, o0, o1)
                sig_g = jax.nn.sigmoid(g_p)
                o_gated = (o_raw * sig_g).astype(jnp.bfloat16)
                out_pairs.append(o_gated)

                # Differentiate G1 sigmoid gate
                do_g = do_gated_all[:, c0 : c0 + 128]
                do_raw = do_g * sig_g
                dg_p = (do_g * o_raw * sig_g * (1.0 - sig_g)).astype(jnp.bfloat16)
                dg_list.append(dg_p)

                # Head 2*p attention backward
                do0 = jnp.where(m0, do_raw, 0.0)
                v0 = jnp.where(m0, v_p, jnp.bfloat16(0.0))
                dv0 = lax.dot_general(p0, do0.astype(jnp.bfloat16), (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                dp0 = lax.dot_general(do0.astype(jnp.bfloat16), v0, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                D0 = jnp.sum(do0 * jnp.where(m0, o0, 0.0), axis=-1, keepdims=True)
                ds0 = p0_f * (dp0 - D0)
                dssum_acc[h0, :, :] = dssum_acc[h0, :, :] + ds0
                ds0_sc = (ds0 * 0.125).astype(jnp.bfloat16)
                dqn0 = lax.dot_general(ds0_sc, k0, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                dkn0 = lax.dot_general(ds0_sc, q0, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                # Head 2*p + 1 attention backward
                do1 = jnp.where(m1, do_raw, 0.0)
                v1 = jnp.where(m1, v_p, jnp.bfloat16(0.0))
                dv1 = lax.dot_general(p1, do1.astype(jnp.bfloat16), (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                dp1 = lax.dot_general(do1.astype(jnp.bfloat16), v1, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                D1 = jnp.sum(do1 * jnp.where(m1, o1, 0.0), axis=-1, keepdims=True)
                ds1 = p1_f * (dp1 - D1)
                dssum_acc[h1, :, :] = dssum_acc[h1, :, :] + ds1
                ds1_sc = (ds1 * 0.125).astype(jnp.bfloat16)
                dqn1 = lax.dot_general(ds1_sc, k1, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                dkn1 = lax.dot_general(ds1_sc, q1, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                dv_list.append(jnp.where(m0, dv0, dv1).astype(jnp.bfloat16))
                dqn = jnp.where(m0, dqn0, dqn1)
                dkn = jnp.where(m0, dkn0, dkn1)

                # Paired-head QK-RMSNorm backward
                dgq_cols.append(jnp.sum((dqn * q_unit).reshape(32, 8, 128), axis=0))
                dgk_cols.append(jnp.sum((dkn * k_unit).reshape(32, 8, 128), axis=0))

                dq_u = (dqn.reshape(32, 8, 128) * gq_p[None, :, :]).reshape(256, 128)
                dq_dot0 = jnp.sum(jnp.where(m0, dq_u * q_unit, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                dq_dot1 = jnp.sum(jnp.where(m1, dq_u * q_unit, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                dq_p = ((dq_u - q_unit * jnp.where(m0, dq_dot0, dq_dot1)) * rq).astype(jnp.bfloat16)
                dq_list.append(dq_p)

                dk_u = (dkn.reshape(32, 8, 128) * gk_p[None, :, :]).reshape(256, 128)
                dk_dot0 = jnp.sum(jnp.where(m0, dk_u * k_unit, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                dk_dot1 = jnp.sum(jnp.where(m1, dk_u * k_unit, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                dk_p = ((dk_u - k_unit * jnp.where(m0, dk_dot0, dk_dot1)) * rk).astype(jnp.bfloat16)
                dk_list.append(dk_p)

            gated_sbs.append(jnp.concatenate(out_pairs, axis=-1))
            dgq_acc[...] = dgq_acc[...] + jnp.concatenate(dgq_cols, axis=-1)
            dgk_acc[...] = dgk_acc[...] + jnp.concatenate(dgk_cols, axis=-1)
            dqgkv_sbs.append(jnp.concatenate(dq_list + dg_list + dk_list + dv_list, axis=-1))

        attn_gated_all = jnp.concatenate(gated_sbs, axis=0) if sb_per_tile > 1 else gated_sbs[0]
        dqgkv_all = jnp.concatenate(dqgkv_sbs, axis=0) if sb_per_tile > 1 else dqgkv_sbs[0]
        dwo_acc[...] = dwo_acc[...] + lax.dot_general(
            dy_all, attn_gated_all, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        dwqgkv_acc[...] = dwqgkv_acc[...] + lax.dot_general(
            dqgkv_all, ln_all, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        d_ln = lax.dot_general(
            dqgkv_all, wqgkv, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        # Fused Pre-Attn RMSNorm backward with (8, W) sublane-aligned d_gamma_pre_attn
        dgpa_acc[...] = dgpa_acc[...] + jnp.sum(
            (d_ln * x_unit).reshape(m_tile // 8, 8, W), axis=0
        )
        d_xu = (d_ln.reshape(m_tile // 8, 8, W) * gpa[None, :, :]).reshape(m_tile, W)
        dot_pa = jnp.mean(d_xu * x_unit, axis=-1, keepdims=True)
        dx_ref[...] = ((d_xu - x_unit * dot_pa) * rstd_pa).astype(jnp.bfloat16)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            dgpa_out[...] = dgpa_acc[...]
            dwqgkv_out[...] = dwqgkv_acc[...]
            dgq_out[...] = dgq_acc[...]
            dgk_out[...] = dgk_acc[...]
            dssum_out[...] = dssum_acc[...]
            dwo_out[...] = dwo_acc[...]

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((4 * W, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((H, 256, 256), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_per_tile, H_pad, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((4 * W, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((H, 256, 256), lambda i: (0, 0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((4 * W, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((H, 256, 256), lambda i: (0, 0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((4 * W, W), jnp.float32),
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((H, 256, 256), jnp.float32),
            pltpu.VMEM((W, W), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret_arg,
    )(x_pad, dy_pad, lse_log2, gpa_8w, w_qgkv, gq_8w, gk_8w, b_full_log2, w_o)


def _make_b_graph_helpers(edge_type_39: np.ndarray):
    _, mask_256_np, e256_oh_np, e39_oh_np = _build_packed_256_tables(edge_type_39)
    mask_256_j = jnp.asarray(mask_256_np, dtype=jnp.float32)
    e256_oh_bf16 = jnp.asarray(e256_oh_np, dtype=jnp.bfloat16)  # [16, 65536] exact 0/1
    e39_oh_f32 = jnp.asarray(e39_oh_np, dtype=jnp.float32)      # [1521, 16] exact 0/1

    def _expand_b_graph(b_graph: jax.Array) -> jax.Array:
        # Zero-gather MXU expansion: [H, 16] @ [16, 65536] -> [H, 256, 256] f32
        H = b_graph.shape[0]
        b_256 = lax.dot_general(
            b_graph.astype(jnp.bfloat16),
            e256_oh_bf16,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(H, 256, 256)
        return b_256 * jnp.float32(_LOG2E) + mask_256_j[None, :, :]

    def _reduce_ds_to_dbgraph(ds_sum: jax.Array) -> jax.Array:
        # Fold 6 identical [39, 39] diagonal blocks -> [H, 1521] @ [1521, 16] (ZERO scatter-add!)
        H = ds_sum.shape[0]
        ds_39 = ds_sum[:, 0:39, 0:39]
        for g in range(1, 6):
            o = g * 39
            ds_39 = ds_39 + ds_sum[:, o : o + 39, o : o + 39]
        return lax.dot_general(
            ds_39.reshape(H, 39 * 39),
            e39_oh_f32,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    return _expand_b_graph, _reduce_ds_to_dbgraph


def make_attn_s39_prepacked_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Zero-copy custom-VJP Kernel 1 operating directly on pre-packed [n_sb, 256, W] tensors."""
    _expand_b_graph, _reduce_ds_to_dbgraph = _make_b_graph_helpers(edge_type_39)

    @partial(jax.custom_vjp, nondiff_argnums=(7, 8))
    def _attn_prepacked_op(
        attn_sb: jax.Array,      # [n_sb, 256, W] bf16 (pre-norm, ALREADY packed!)
        gamma_pa: jax.Array,     # [W] bf16
        w_qgkv: jax.Array,       # [4W, W] bf16
        gamma_q: jax.Array,      # [W] bf16
        gamma_k: jax.Array,      # [W] bf16
        b_graph: jax.Array,      # [H, 16] bf16
        w_o: jax.Array,          # [W, W] bf16
        H: int,
        eps: float,
    ) -> jax.Array:
        n_sb, S256, W = attn_sb.shape
        assert S256 == 256
        sb_per_tile = 2 if (n_sb % 2 == 0 and n_sb >= 2) else 1
        x_pad = attn_sb.reshape(n_sb * 256, W).astype(jnp.bfloat16)
        gpa_8w = jnp.broadcast_to(gamma_pa.astype(jnp.bfloat16)[None, :], (8, W))
        gq_8w = jnp.broadcast_to(gamma_q.astype(jnp.bfloat16)[None, :], (8, W))
        gk_8w = jnp.broadcast_to(gamma_k.astype(jnp.bfloat16)[None, :], (8, W))
        b_full = _expand_b_graph(b_graph)
        y_pad, _ = _attn_fwd_pallas(
            x_pad, gpa_8w, w_qgkv.astype(jnp.bfloat16), gq_8w, gk_8w, b_full, w_o.astype(jnp.bfloat16),
            H=H, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )
        return y_pad.reshape(n_sb, 256, W)

    def _fwd(attn_sb, gamma_pa, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps):
        n_sb, S256, W = attn_sb.shape
        assert S256 == 256
        sb_per_tile = 2 if (n_sb % 2 == 0 and n_sb >= 2) else 1
        x_pad = attn_sb.reshape(n_sb * 256, W).astype(jnp.bfloat16)
        gpa_8w = jnp.broadcast_to(gamma_pa.astype(jnp.bfloat16)[None, :], (8, W))
        gq_8w = jnp.broadcast_to(gamma_q.astype(jnp.bfloat16)[None, :], (8, W))
        gk_8w = jnp.broadcast_to(gamma_k.astype(jnp.bfloat16)[None, :], (8, W))
        wq_bf = w_qgkv.astype(jnp.bfloat16)
        wo_bf = w_o.astype(jnp.bfloat16)
        b_full = _expand_b_graph(b_graph)
        y_pad, lse_log2 = _attn_fwd_pallas(
            x_pad, gpa_8w, wq_bf, gq_8w, gk_8w, b_full, wo_bf,
            H=H, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )
        return y_pad.reshape(n_sb, 256, W), (
            x_pad, lse_log2, gpa_8w, wq_bf, gq_8w, gk_8w, b_full, wo_bf, n_sb, sb_per_tile
        )

    def _bwd(H, eps, res, dy_sb):
        x_pad, lse_log2, gpa_8w, wq_bf, gq_8w, gk_8w, b_full, wo_bf, n_sb, sb_per_tile = res
        W = x_pad.shape[1]
        dy_pad = dy_sb.reshape(n_sb * 256, W).astype(jnp.bfloat16)
        dx_pad, dgpa_8w, dwqgkv, dgq_8w, dgk_8w, dssum, dwo = _attn_bwd_pallas(
            x_pad, dy_pad, lse_log2, gpa_8w, wq_bf, gq_8w, gk_8w, b_full, wo_bf,
            H=H, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )
        dgpa = jnp.sum(dgpa_8w, axis=0).astype(gpa_8w.dtype)
        dgq = jnp.sum(dgq_8w, axis=0).astype(gq_8w.dtype)
        dgk = jnp.sum(dgk_8w, axis=0).astype(gk_8w.dtype)
        db_graph = _reduce_ds_to_dbgraph(dssum).astype(wq_bf.dtype)
        return dx_pad.reshape(n_sb, 256, W), dgpa, dwqgkv.astype(wq_bf.dtype), dgq, dgk, db_graph, dwo.astype(wo_bf.dtype)

    _attn_prepacked_op.defvjp(_fwd, _bwd)
    return _attn_prepacked_op


def make_attn_s39_packed_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Build custom-VJP 6-game packed S=39 Graph-Bias G1 Attention matching backbone_forward."""
    _expand_b_graph, _reduce_ds_to_dbgraph = _make_b_graph_helpers(edge_type_39)

    @partial(jax.custom_vjp, nondiff_argnums=(7, 8))
    def _attn_op(
        attn_in: jax.Array,      # [B, 39, W] bf16 (pre-norm!)
        gamma_pa: jax.Array,     # [W] bf16
        w_qgkv: jax.Array,       # [4W, W] bf16
        gamma_q: jax.Array,      # [W] bf16
        gamma_k: jax.Array,      # [W] bf16
        b_graph: jax.Array,      # [H, 16] bf16
        w_o: jax.Array,          # [W, W] bf16
        H: int,
        eps: float,
    ) -> jax.Array:
        B, _, W = attn_in.shape
        sb_per_tile = 2 if B >= 12 else 1
        x_pad, n_sb, _ = _pack_games_6(attn_in.astype(jnp.bfloat16), sb_per_tile)
        gpa_8w = jnp.broadcast_to(gamma_pa.astype(jnp.bfloat16)[None, :], (8, W))
        gq_8w = jnp.broadcast_to(gamma_q.astype(jnp.bfloat16)[None, :], (8, W))
        gk_8w = jnp.broadcast_to(gamma_k.astype(jnp.bfloat16)[None, :], (8, W))
        b_full = _expand_b_graph(b_graph)
        y_pad, _ = _attn_fwd_pallas(
            x_pad, gpa_8w, w_qgkv.astype(jnp.bfloat16), gq_8w, gk_8w, b_full, w_o.astype(jnp.bfloat16),
            H=H, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )
        return _unpack_games_6(y_pad, n_sb, B)

    def _attn_fwd(attn_in, gamma_pa, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps):
        B, _, W = attn_in.shape
        sb_per_tile = 2 if B >= 12 else 1
        x_pad, n_sb, _ = _pack_games_6(attn_in.astype(jnp.bfloat16), sb_per_tile)
        gpa_8w = jnp.broadcast_to(gamma_pa.astype(jnp.bfloat16)[None, :], (8, W))
        gq_8w = jnp.broadcast_to(gamma_q.astype(jnp.bfloat16)[None, :], (8, W))
        gk_8w = jnp.broadcast_to(gamma_k.astype(jnp.bfloat16)[None, :], (8, W))
        wq_bf = w_qgkv.astype(jnp.bfloat16)
        wo_bf = w_o.astype(jnp.bfloat16)
        b_full = _expand_b_graph(b_graph)
        y_pad, lse_log2 = _attn_fwd_pallas(
            x_pad, gpa_8w, wq_bf, gq_8w, gk_8w, b_full, wo_bf,
            H=H, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )
        # Save ONLY x_pad + tiny lse_log2 (ZERO ln_attn/qgkv/Q/K/P/O_raw in HBM!)
        return _unpack_games_6(y_pad, n_sb, B), (
            x_pad, lse_log2, gpa_8w, wq_bf, gq_8w, gk_8w, b_full, wo_bf, B, n_sb, sb_per_tile
        )

    def _attn_bwd(H, eps, res, dy):
        x_pad, lse_log2, gpa_8w, wq_bf, gq_8w, gk_8w, b_full, wo_bf, B, n_sb, sb_per_tile = res
        dy_pad, _, _ = _pack_games_6(dy.astype(jnp.bfloat16), sb_per_tile)
        dx_pad, dgpa_8w, dwqgkv, dgq_8w, dgk_8w, dssum, dwo = _attn_bwd_pallas(
            x_pad, dy_pad, lse_log2, gpa_8w, wq_bf, gq_8w, gk_8w, b_full, wo_bf,
            H=H, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )
        dx = _unpack_games_6(dx_pad, n_sb, B)
        dgpa = jnp.sum(dgpa_8w, axis=0).astype(gpa_8w.dtype)
        dgq = jnp.sum(dgq_8w, axis=0).astype(gq_8w.dtype)
        dgk = jnp.sum(dgk_8w, axis=0).astype(gk_8w.dtype)
        db_graph = _reduce_ds_to_dbgraph(dssum).astype(wq_bf.dtype)
        return dx, dgpa, dwqgkv.astype(wq_bf.dtype), dgq, dgk, db_graph, dwo.astype(wo_bf.dtype)

    _attn_op.defvjp(_attn_fwd, _attn_bwd)
    return _attn_op
