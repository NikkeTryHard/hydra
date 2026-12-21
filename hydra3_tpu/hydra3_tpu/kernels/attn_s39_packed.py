"""Kernel 1 (Wave-7 SOL): Zero-XLU Transposed 2-SB Dual-Head [256,256] MXU Attention + Fused Block-AttnRes + ResAdd.

Wave-7 TPU v6e hardware upgrades over Wave-5/6:
- ZERO XLU Cross-Lane Reductions inside Attention Fwd & Bwd (`54/L -> 0/L`!):
  * Transposes `[128_tok, 128_2h]` -> `[128_2h, 128_tok]` in BF16 (4-cycle v6e XLU!) and computes
    `q_sq`, `k_sq`, `D`, `qdot`, `kdot` along `axis=0` (sublanes) via pure intra-lane VPU `vadd`
    — ZERO `m0`/`m1` masked cross-lane reductions!
  * Computes transposed scores `S_T = k_mat^T @ q_mat` (`[256_key, 256_query]`) so even Softmax
    `max` and `sum` reduce along `axis=0` (sublanes, SplashAttention pattern) — ZERO XLU in Fwd
    AND ZERO XLU in Bwd!
  * Accumulates `dgq_t` / `dgk_t` into tiny `[W, 128]` FP32 VMEM scratch (192 KiB each) for ZERO
    XLU reductions during QK-RMSNorm backward!
- M=256 2-SB Dual-Head `[256, 256] @ [256, 256]` MXU Pairing (eliminates the `M=128` 1-MXU
  weight-load bubble AND K=128 underfill across ALL 8 F+B attention dots -> 2.0-4.0x Attn MXU!):
  * Pairs 2 disjoint 3-game `[128, 128]` superblocks `(sb_a, sb_b)` x 2 heads `(h0, h1)` into
    exact `(M=256, K=256, N=256)` 100%-filled systolic tiles with ZERO wasted output elements in
    `QK^T` and `dP^T`, and independent dual-MXU pairs `(dV || dP^T)` and `(dQ_n || dK_n)`.
  * Never holds a `[128, 256]` (32-VREG) FP32 tensor live: processes `[128, 128]` (`16`-VREG)
    quadrant softmax and `[64, 128]` (`8`-VREG) half-quadrant `dS` -> peak <= 24 VREGs, ZERO spills!
- Zero-Spill `m_sub=256` (`v_ar=32`) AttnRes/RMSNorm with on-demand `s_refs[k]` reload and
  pre-summed `3x128` W=384 chunks (3.0x fewer XLU ops in AttnRes/RMSNorm!).
- Folds the 11-token `117/128` `dy` pad-mask directly INSIDE `_attn3_fused_ar_bwd_pallas`
  (removing the standalone XLA `dy` HBM copy = 810 MB/step saved!).
- Python-unrolled `pair_sb`, `p`, and `W`-chunk loops (no `lax.fori_loop` barriers!) so Mosaic
  TPU LLO software-pipelines VPU + dual-MXU + DMA.
- Zero-duplicate-VMEM `dW` flush (`memory_space=pltpu.HBM` + `pltpu.make_async_copy`).
"""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import BELIEF_RANK, RED5_FACES, SEQ_LEN
from . import make_tpu_compiler_params, pl, pltpu

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def _build_packed_128_tables(
    edge_type_39: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build static [128, 128] 3-game edge/mask + MXU one-hot tables (zero gather/scatter!)."""
    et = np.asarray(edge_type_39, dtype=np.int32)
    n_edges = int(np.max(et)) + 1
    edge_128 = np.full((128, 128), n_edges, dtype=np.int32)
    mask_128 = np.full((128, 128), -1.0e9, dtype=np.float32)
    for g in range(3):
        o = g * 39
        edge_128[o : o + 39, o : o + 39] = et
        mask_128[o : o + 39, o : o + 39] = 0.0
    for r in range(117, 128):
        mask_128[r, r] = 0.0
    # [E, 16384] exact 0/1 indicator for zero-gather MXU b_graph expansion
    e128_oh = np.zeros((n_edges, 128 * 128), dtype=np.float32)
    flat_e128 = edge_128.reshape(-1)
    for e in range(n_edges):
        e128_oh[e, flat_e128 == e] = 1.0
    # [1521, E] exact FP32 indicator for 3-block diagonal fold -> zero-scatter d_b_graph
    e39_oh = np.zeros((39 * 39, n_edges), dtype=np.float32)
    flat_e39 = et.reshape(-1)
    for e in range(n_edges):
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


def _init_2sb_zero_blocks(q_mat, k_mat, v_mat, do_mat=None):
    """Pre-zero static off-diagonal zero blocks of [256, 256] BF16 pairing matrices ONCE."""
    z128 = jnp.zeros((128, 128), dtype=jnp.bfloat16)
    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    q_mat[0:128, 128:256] = z128
    q_mat[128:256, 0:128] = z128
    k_mat[0:64, 128:256] = z64
    k_mat[64:128, 0:128] = z64
    k_mat[128:192, 128:256] = z64
    k_mat[192:256, 0:128] = z64
    v_mat[0:64, 128:256] = z64
    v_mat[64:128, 0:128] = z64
    v_mat[128:192, 128:256] = z64
    v_mat[192:256, 0:128] = z64
    if do_mat is not None:
        do_mat[0:128, 128:256] = z128
        do_mat[128:256, 0:128] = z128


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


def _attn3_fused_ar_bwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [n_sb * 128, W] bf16 (n_sb EVEN!)
    dy_pad: jax.Array,  # [n_sb * 128, W] bf16 (117/128 masked INSIDE kernel!)
    lse_log2: jax.Array,  # [n_sb, H_pad, 128] f32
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
):
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    n_sb = M_pad // 128
    assert n_sb % 2 == 0 and sb_per_tile % 2 == 0 and W % 128 == 0
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = lse_log2.shape[1]
    n_pairs = H // 2
    inv_w = 1.0 / float(W)
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E
    v_ar = 32
    n_meta = 1 if M == 1 else (1 + 3 * M)

    def _bwd_kernel(*refs):
        s_refs = refs[:M]
        dy_ref, lse_ref, qar_ref, gpa_ref, wqgkv_ref, gqt_ref, gkt_ref, bh_ref, wo_ref = refs[
            M : M + 9
        ]
        ds_refs = refs[M + 9 : 2 * M + 9]
        dqar_out, dgpa_out, dwqgkv_t_out, dgqt_out, dgkt_out, dssum_out, dwo_out = refs[
            2 * M + 9 : 2 * M + 16
        ]
        (
            dqar_acc,
            dgpa_acc,
            dwqgkv_t_acc,
            dgqt_acc,
            dgkt_acc,
            dssum_acc,
            dwo_acc,
            xin_sub,
            ln_sub,
            dy_sub,
            qgkv_sub,
            ag_sub,
            dog_sub,
            dqgkv_sub,
            dln_sub,
            dxin_sub,
            q_mat,
            k_mat,
            v_mat,
            do_mat,
            s_buf,
            dv_buf,
            pTf_buf,
            pT_buf,
            qu_buf,
            ku_buf,
            r_buf,
            D_buf,
            meta_buf,
            dma_sem,
        ) = refs[2 * M + 16 : 2 * M + 46]

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dqar_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dgpa_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dwqgkv_t_acc[...] = jnp.zeros((W, 4 * W), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((H, 128, 128), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((W, W), dtype=jnp.float32)
            _init_2sb_zero_blocks(q_mat, k_mat, v_mat, do_mat)

        gpa = gpa_ref[...].astype(jnp.float32)
        qar = qar_ref[...].astype(jnp.float32)
        wqgkv = wqgkv_ref[...]
        wo = wo_ref[...]
        tok_ok_96 = jnp.broadcast_to(jnp.arange(v_ar, dtype=jnp.int32)[:, None], (v_ar, 128)) < 21

        # Python-unrolled loop over 2-SB (M=256) pairs
        for pair_sb in range(n_pairs_sb):
            s0 = pair_sb * 256
            sb_a = 2 * pair_sb
            sb_b = sb_a + 1

            # 1. Zero-Spill AttnRes + Pre-Attn RMSNorm (3x128 pre-sum!) + Fused 117/128 dy pad-mask!
            for r_off in range(0, 256, v_ar):
                r_abs = s0 + r_off
                need_pad_mask = (r_off % 128) == 96
                for c in range(0, W, 128):
                    dy_c = dy_ref[r_abs : r_abs + v_ar, c : c + 128]
                    if need_pad_mask:
                        dy_c = jnp.where(tok_ok_96, dy_c.astype(jnp.float32), 0.0).astype(
                            jnp.bfloat16
                        )
                    dy_sub[r_off : r_off + v_ar, c : c + 128] = dy_c

                if M == 1:
                    sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for c in range(0, W, 128):
                        xc = s_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                        xin_sub[r_off : r_off + v_ar, c : c + 128] = xc
                        sq_pa = sq_pa + xc * xc
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)
                    meta_buf[0, r_off : r_off + v_ar, :] = jnp.broadcast_to(rstd_pa, (v_ar, 128))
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
                        lk = dk * rk
                        meta_buf[1 + k, r_off : r_off + v_ar, :] = jnp.broadcast_to(rk, (v_ar, 128))
                        meta_buf[1 + M + k, r_off : r_off + v_ar, :] = jnp.broadcast_to(
                            lk, (v_ar, 128)
                        )
                        logits.append(lk)
                    mx = logits[0]
                    for k in range(1, M):
                        mx = jnp.maximum(mx, logits[k])
                    exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
                    inv_s = lax.reciprocal(sum(exps))
                    alphas = []
                    for k in range(M):
                        ak = exps[k] * inv_s
                        meta_buf[1 + 2 * M + k, r_off : r_off + v_ar, :] = jnp.broadcast_to(
                            ak, (v_ar, 128)
                        )
                        alphas.append(ak)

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
                    meta_buf[0, r_off : r_off + v_ar, :] = jnp.broadcast_to(rstd_pa, (v_ar, 128))

                for c in range(0, W, 128):
                    xc = xin_sub[r_off : r_off + v_ar, c : c + 128]
                    gc = gpa[:, c : c + 128][None, :, :]
                    ln_sub[r_off : r_off + v_ar, c : c + 128] = (
                        ((xc * rstd_pa).reshape(v_ar // 8, 8, 128) * gc)
                        .reshape(v_ar, 128)
                        .astype(jnp.bfloat16)
                    )

            # 2. Selective VMEM Remat of w_qgkv + do_gated at M=256
            ln_s = ln_sub[...]
            dy_s = dy_sub[...]
            qgkv_sub[...] = lax.dot_general(
                ln_s, wqgkv, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            dog_sub[...] = lax.dot_general(
                dy_s, wo, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)

            lse_a = lse_ref[sb_a, :, :]  # [H_pad, 128]
            lse_b = lse_ref[sb_b, :, :]  # [H_pad, 128]

            # 3. Zero-XLU Transposed 2-SB Dual-Head [256, 256] Attention Backward (ZERO XLU!)
            for p in range(n_pairs):
                h0 = 2 * p
                h1 = h0 + 1
                c0 = p * 128
                gq0 = gqt_ref[c0 : c0 + 64, :].astype(jnp.float32)
                gq1 = gqt_ref[c0 + 64 : c0 + 128, :].astype(jnp.float32)
                gk0 = gkt_ref[c0 : c0 + 64, :].astype(jnp.float32)
                gk1 = gkt_ref[c0 + 64 : c0 + 128, :].astype(jnp.float32)

                # Zero-XLU Q & K RMSNorm (save q_u/k_u/rq/rk to tiny VMEM scratch -> ZERO spills!)
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    q_t = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, c0 : c0 + 128], 0, 1)
                    q0 = q_t[0:64, :].astype(jnp.float32)
                    rq0 = lax.rsqrt(jnp.sum(q0 * q0, axis=0, keepdims=True) * inv64 + eps)
                    qu0 = q0 * rq0
                    qu_buf[sb_off : sb_off + 64, :] = qu0
                    r_buf[(sb_i * 2) * 8 : (sb_i * 2 + 1) * 8, :] = jnp.broadcast_to(rq0, (8, 128))
                    q_mat[sb_off : sb_off + 64, sb_off : sb_off + 128] = (qu0 * gq0).astype(
                        jnp.bfloat16
                    )

                    q1 = q_t[64:128, :].astype(jnp.float32)
                    rq1 = lax.rsqrt(jnp.sum(q1 * q1, axis=0, keepdims=True) * inv64 + eps)
                    qu1 = q1 * rq1
                    qu_buf[sb_off + 64 : sb_off + 128, :] = qu1
                    r_buf[(sb_i * 2 + 1) * 8 : (sb_i * 2 + 2) * 8, :] = jnp.broadcast_to(
                        rq1, (8, 128)
                    )
                    q_mat[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (qu1 * gq1).astype(
                        jnp.bfloat16
                    )

                for sb_i, sb_off in ((0, 0), (1, 128)):
                    k_t = jnp.swapaxes(
                        qgkv_sub[sb_off : sb_off + 128, 2 * W + c0 : 2 * W + c0 + 128], 0, 1
                    )
                    k0 = k_t[0:64, :].astype(jnp.float32)
                    rk0 = lax.rsqrt(jnp.sum(k0 * k0, axis=0, keepdims=True) * inv64 + eps)
                    ku0 = k0 * rk0
                    ku_buf[sb_off : sb_off + 64, :] = ku0
                    r_buf[(4 + sb_i * 2) * 8 : (5 + sb_i * 2) * 8, :] = jnp.broadcast_to(
                        rk0, (8, 128)
                    )
                    k_mat[sb_off : sb_off + 64, 0:128] = (ku0 * gk0).astype(jnp.bfloat16)

                    k1 = k_t[64:128, :].astype(jnp.float32)
                    rk1 = lax.rsqrt(jnp.sum(k1 * k1, axis=0, keepdims=True) * inv64 + eps)
                    ku1 = k1 * rk1
                    ku_buf[sb_off + 64 : sb_off + 128, :] = ku1
                    r_buf[(5 + sb_i * 2) * 8 : (6 + sb_i * 2) * 8, :] = jnp.broadcast_to(
                        rk1, (8, 128)
                    )
                    k_mat[sb_off + 64 : sb_off + 128, 128:256] = (ku1 * gk1).astype(jnp.bfloat16)

                # MXU 1: Recompute S_T = k_mat^T @ q_mat -> exact (256, 256, 256)
                s_buf[...] = lax.dot_general(
                    k_mat[...],
                    q_mat[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

                # Zero-Spill 16-VREG Quadrant P_T = exp2(S_T - lse) (ZERO XLU!)
                for sb_off, h_off, h_idx, lse_sb in (
                    (0, 0, h0, lse_a),
                    (0, 128, h1, lse_a),
                    (128, 0, h0, lse_b),
                    (128, 128, h1, lse_b),
                ):
                    st = (
                        s_buf[h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                        + bh_ref[h_idx, :, :]
                    )
                    pTf = jnp.exp2(st - lse_sb[h_idx, :][None, :])
                    pTf_buf[h_off : h_off + 128, sb_off : sb_off + 128] = pTf
                    pT_buf[h_off : h_off + 128, sb_off : sb_off + 128] = pTf.astype(jnp.bfloat16)

                # Populate v_mat & MXU 2: O_mat = v_mat @ pT_buf -> exact (256, 256, 256)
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

                # G1 Sigmoid Gate Backward + Zero-XLU D = sum(do_raw * o_raw, axis=0) (peak <= 22 VREGs!)
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    g_t_bf = jnp.swapaxes(
                        qgkv_sub[sb_off : sb_off + 128, W + c0 : W + c0 + 128], 0, 1
                    )
                    dog_t_bf = jnp.swapaxes(dog_sub[sb_off : sb_off + 128, c0 : c0 + 128], 0, 1)
                    og_halves = []
                    dg_halves = []
                    for hi in (0, 1):
                        r0 = hi * 64
                        r1 = r0 + 64
                        o_h = s_buf[sb_off + r0 : sb_off + r1, sb_off : sb_off + 128]
                        g_h = g_t_bf[r0:r1, :].astype(jnp.float32)
                        sig_h = jax.nn.sigmoid(g_h)
                        og_halves.append((o_h * sig_h).astype(jnp.bfloat16))
                        dog_h = dog_t_bf[r0:r1, :].astype(jnp.float32)
                        do_raw_h = dog_h * sig_h
                        dg_halves.append((do_raw_h * o_h * (1.0 - sig_h)).astype(jnp.bfloat16))
                        D_h = jnp.sum(do_raw_h * o_h, axis=0, keepdims=True)
                        d_slot = (sb_i * 2 + hi) * 8
                        D_buf[d_slot : d_slot + 8, :] = jnp.broadcast_to(D_h, (8, 128))
                        do_mat[sb_off + r0 : sb_off + r1, sb_off : sb_off + 128] = do_raw_h.astype(
                            jnp.bfloat16
                        )

                    ag_sub[sb_off : sb_off + 128, c0 : c0 + 128] = jnp.swapaxes(
                        jnp.concatenate(og_halves, axis=0), 0, 1
                    )
                    dqgkv_sub[sb_off : sb_off + 128, W + c0 : W + c0 + 128] = jnp.swapaxes(
                        jnp.concatenate(dg_halves, axis=0), 0, 1
                    )

                # MXU 3 & 4 (CONCURRENT DUAL-MXU!): dV = do_mat @ pT_buf^T || dP^T = v_mat^T @ do_mat
                do_m = do_mat[...]
                dv_buf[...] = lax.dot_general(
                    do_m, pT_buf[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                s_buf[...] = lax.dot_general(
                    v_mat[...], do_m, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )

                # Extract dV_a & dV_b -> dqgkv_sub
                for sb_off in (0, 128):
                    dv0 = dv_buf[sb_off : sb_off + 64, 0:128].astype(jnp.bfloat16)
                    dv1 = dv_buf[sb_off + 64 : sb_off + 128, 128:256].astype(jnp.bfloat16)
                    dqgkv_sub[sb_off : sb_off + 128, 3 * W + c0 : 3 * W + c0 + 128] = jnp.swapaxes(
                        jnp.concatenate([dv0, dv1], axis=0), 0, 1
                    )

                # Zero-Spill Half-Quadrant dS_T = P_T * (dP_T - D) ([64, 128] -> peak <= 24 VREGs!)
                for sb_off, h_off, h_idx, d_slot in (
                    (0, 0, h0, 0),
                    (0, 128, h1, 8),
                    (128, 0, h0, 16),
                    (128, 128, h1, 24),
                ):
                    D_8 = D_buf[d_slot : d_slot + 8, :]  # [8, 128]
                    for half in (0, 64):
                        p_h = pTf_buf[h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                        dp_h = s_buf[h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                        ds_h = p_h * (dp_h.reshape(8, 8, 128) - D_8[None, :, :]).reshape(64, 128)
                        dssum_acc[h_idx, half : half + 64, :] = (
                            dssum_acc[h_idx, half : half + 64, :] + ds_h
                        )
                        pT_buf[h_off + half : h_off + half + 64, sb_off : sb_off + 128] = (
                            ds_h * 0.125
                        ).astype(jnp.bfloat16)

                # MXU 5 & 6 (CONCURRENT DUAL-MXU!): dQ_n = k_mat @ dsT_buf || dK_n = q_mat @ dsT_buf^T
                dsT_m = pT_buf[...]
                s_buf[...] = lax.dot_general(
                    k_mat[...], dsT_m, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
                dv_buf[...] = lax.dot_general(
                    q_mat[...], dsT_m, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )

                # Zero-XLU QK-RMSNorm Backward (axis=0 intra-lane VPU vadd, dgq_t/dgk_t in VMEM!)
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    # Q backward (head 0 + head 1)
                    dqn0 = s_buf[sb_off : sb_off + 64, sb_off : sb_off + 128]
                    qu0 = qu_buf[sb_off : sb_off + 64, :]
                    dgqt_acc[c0 : c0 + 64, :] = dgqt_acc[c0 : c0 + 64, :] + dqn0 * qu0
                    dqx0 = dqn0 * gq0
                    qdot0 = jnp.sum(dqx0 * qu0, axis=0, keepdims=True) * inv64
                    rq0_8 = r_buf[(sb_i * 2) * 8 : (sb_i * 2 + 1) * 8, :]
                    dq0 = (
                        ((dqx0 - qu0 * qdot0).reshape(8, 8, 128) * rq0_8[None, :, :])
                        .reshape(64, 128)
                        .astype(jnp.bfloat16)
                    )

                    dqn1 = s_buf[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                    qu1 = qu_buf[sb_off + 64 : sb_off + 128, :]
                    dgqt_acc[c0 + 64 : c0 + 128, :] = dgqt_acc[c0 + 64 : c0 + 128, :] + dqn1 * qu1
                    dqx1 = dqn1 * gq1
                    qdot1 = jnp.sum(dqx1 * qu1, axis=0, keepdims=True) * inv64
                    rq1_8 = r_buf[(sb_i * 2 + 1) * 8 : (sb_i * 2 + 2) * 8, :]
                    dq1 = (
                        ((dqx1 - qu1 * qdot1).reshape(8, 8, 128) * rq1_8[None, :, :])
                        .reshape(64, 128)
                        .astype(jnp.bfloat16)
                    )

                    dqgkv_sub[sb_off : sb_off + 128, c0 : c0 + 128] = jnp.swapaxes(
                        jnp.concatenate([dq0, dq1], axis=0), 0, 1
                    )

                    # K backward (head 0 + head 1)
                    dkn0 = dv_buf[sb_off : sb_off + 64, 0:128]
                    ku0 = ku_buf[sb_off : sb_off + 64, :]
                    dgkt_acc[c0 : c0 + 64, :] = dgkt_acc[c0 : c0 + 64, :] + dkn0 * ku0
                    dkx0 = dkn0 * gk0
                    kdot0 = jnp.sum(dkx0 * ku0, axis=0, keepdims=True) * inv64
                    rk0_8 = r_buf[(4 + sb_i * 2) * 8 : (5 + sb_i * 2) * 8, :]
                    dk0 = (
                        ((dkx0 - ku0 * kdot0).reshape(8, 8, 128) * rk0_8[None, :, :])
                        .reshape(64, 128)
                        .astype(jnp.bfloat16)
                    )

                    dkn1 = dv_buf[sb_off + 64 : sb_off + 128, 128:256]
                    ku1 = ku_buf[sb_off + 64 : sb_off + 128, :]
                    dgkt_acc[c0 + 64 : c0 + 128, :] = dgkt_acc[c0 + 64 : c0 + 128, :] + dkn1 * ku1
                    dkx1 = dkn1 * gk1
                    kdot1 = jnp.sum(dkx1 * ku1, axis=0, keepdims=True) * inv64
                    rk1_8 = r_buf[(5 + sb_i * 2) * 8 : (6 + sb_i * 2) * 8, :]
                    dk1 = (
                        ((dkx1 - ku1 * kdot1).reshape(8, 8, 128) * rk1_8[None, :, :])
                        .reshape(64, 128)
                        .astype(jnp.bfloat16)
                    )

                    dqgkv_sub[sb_off : sb_off + 128, 2 * W + c0 : 2 * W + c0 + 128] = jnp.swapaxes(
                        jnp.concatenate([dk0, dk1], axis=0), 0, 1
                    )

            # 4. MXU w_o & w_qgkv backward at M=256 (100% MXU fill on 4W=1536!)
            dwo_acc[...] = dwo_acc[...] + lax.dot_general(
                dy_s, ag_sub[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            dqgkv_s = dqgkv_sub[...]
            dwqgkv_t_acc[...] = dwqgkv_t_acc[...] + lax.dot_general(
                ln_s, dqgkv_s, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            dln_sub[...] = lax.dot_general(
                dqgkv_s, wqgkv, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

            # 5. Zero-Spill Pre-Attn RMSNorm Bwd + Block-AttnRes Bwd + ResAdd pass-through!
            for r_off in range(0, 256, v_ar):
                r_abs = s0 + r_off
                rstd_pa = meta_buf[0, r_off : r_off + v_ar, :]
                dot_pa_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                for c in range(0, W, 128):
                    xu_c = xin_sub[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                    dln_c = dln_sub[r_off : r_off + v_ar, c : c + 128]
                    gc = gpa[:, c : c + 128][None, :, :]
                    dgpa_acc[:, c : c + 128] = dgpa_acc[:, c : c + 128] + jnp.sum(
                        (dln_c * xu_c).reshape(v_ar // 8, 8, 128), axis=0
                    )
                    dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                    dot_pa_128 = dot_pa_128 + dxu_c * xu_c
                dot_pa = jnp.sum(dot_pa_128, axis=-1, keepdims=True) * inv_w

                if M == 1:
                    for c in range(0, W, 128):
                        xu_c = xin_sub[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                        dln_c = dln_sub[r_off : r_off + v_ar, c : c + 128]
                        gc = gpa[:, c : c + 128][None, :, :]
                        dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                        dx_c = (dxu_c - xu_c * dot_pa) * rstd_pa
                        if add_skip:
                            dx_c = dx_c + dy_sub[r_off : r_off + v_ar, c : c + 128].astype(
                                jnp.float32
                            )
                        ds_refs[0][r_abs : r_abs + v_ar, c : c + 128] = dx_c.astype(jnp.bfloat16)
                else:
                    for c in range(0, W, 128):
                        xu_c = xin_sub[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                        dln_c = dln_sub[r_off : r_off + v_ar, c : c + 128]
                        gc = gpa[:, c : c + 128][None, :, :]
                        dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                        dxin_sub[r_off : r_off + v_ar, c : c + 128] = (
                            dxu_c - xu_c * dot_pa
                        ) * rstd_pa

                    d_alphas = []
                    for k in range(M):
                        da_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        for c in range(0, W, 128):
                            dx_c = dxin_sub[r_off : r_off + v_ar, c : c + 128]
                            xk_c = s_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                            da_128 = da_128 + dx_c * xk_c
                        d_alphas.append(jnp.sum(da_128, axis=-1, keepdims=True))

                    s_da = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for k in range(M):
                        ak = meta_buf[1 + 2 * M + k, r_off : r_off + v_ar, :]
                        s_da = s_da + ak * d_alphas[k]

                    for k in range(M):
                        ak = meta_buf[1 + 2 * M + k, r_off : r_off + v_ar, :]
                        rk = meta_buf[1 + k, r_off : r_off + v_ar, :]
                        lk = meta_buf[1 + M + k, r_off : r_off + v_ar, :]
                        dl_k = ak * (d_alphas[k] - s_da)
                        dl_rk = dl_k * rk
                        c_k = dl_k * lk * (rk * rk) * inv_w
                        for c in range(0, W, 128):
                            xk_c = s_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                            dx_c = dxin_sub[r_off : r_off + v_ar, c : c + 128]
                            qc = jnp.broadcast_to(
                                qar[:, c : c + 128][None, :, :], (v_ar // 8, 8, 128)
                            ).reshape(v_ar, 128)
                            dqar_acc[:, c : c + 128] = dqar_acc[:, c : c + 128] + jnp.sum(
                                (dl_rk * xk_c).reshape(v_ar // 8, 8, 128), axis=0
                            )
                            d_sk = ak * dx_c + dl_rk * qc - c_k * xk_c
                            if add_skip and k == M - 1:
                                d_sk = d_sk + dy_sub[r_off : r_off + v_ar, c : c + 128].astype(
                                    jnp.float32
                                )
                            ds_refs[k][r_abs : r_abs + v_ar, c : c + 128] = d_sk.astype(
                                jnp.bfloat16
                            )

        @pl.when(pid == n_tiles - 1)
        def _flush():
            for src_r, dst_r in (
                (dqar_acc, dqar_out),
                (dgpa_acc, dgpa_out),
                (dwqgkv_t_acc, dwqgkv_t_out),
                (dgqt_acc, dgqt_out),
                (dgkt_acc, dgkt_out),
                (dssum_acc, dssum_out),
                (dwo_acc, dwo_out),
            ):
                cp = pltpu.make_async_copy(src_r, dst_r, dma_sem)
                cp.start()
                cp.wait()

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.extend(
        [
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_per_tile, H_pad, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((4 * W, W), lambda i: (0, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((H, 128, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((W, W), lambda i: (0, 0)),
        ]
    )
    out_shapes = tuple(jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16) for _ in range(M)) + (
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((W, 4 * W), jnp.float32),
        jax.ShapeDtypeStruct((W, 128), jnp.float32),
        jax.ShapeDtypeStruct((W, 128), jnp.float32),
        jax.ShapeDtypeStruct((H, 128, 128), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
    )
    out_specs = tuple(pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)) + (
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    )
    scratch = (
        pltpu.VMEM((8, W), jnp.float32),  # dqar_acc
        pltpu.VMEM((8, W), jnp.float32),  # dgpa_acc
        pltpu.VMEM((W, 4 * W), jnp.float32),  # dwqgkv_t_acc
        pltpu.VMEM((W, 128), jnp.float32),  # dgqt_acc
        pltpu.VMEM((W, 128), jnp.float32),  # dgkt_acc
        pltpu.VMEM((H, 128, 128), jnp.float32),  # dssum_acc
        pltpu.VMEM((W, W), jnp.float32),  # dwo_acc
        pltpu.VMEM((256, W), jnp.float32),  # xin_sub
        pltpu.VMEM((256, W), jnp.bfloat16),  # ln_sub
        pltpu.VMEM((256, W), jnp.bfloat16),  # dy_sub
        pltpu.VMEM((256, 4 * W), jnp.bfloat16),  # qgkv_sub
        pltpu.VMEM((256, W), jnp.bfloat16),  # ag_sub
        pltpu.VMEM((256, W), jnp.bfloat16),  # dog_sub
        pltpu.VMEM((256, 4 * W), jnp.bfloat16),  # dqgkv_sub
        pltpu.VMEM((256, W), jnp.float32),  # dln_sub
        pltpu.VMEM((256, W), jnp.float32),  # dxin_sub
        pltpu.VMEM((256, 256), jnp.bfloat16),  # q_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # k_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # v_mat
        pltpu.VMEM((256, 256), jnp.bfloat16),  # do_mat
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf
        pltpu.VMEM((256, 256), jnp.float32),  # dv_buf
        pltpu.VMEM((256, 256), jnp.float32),  # pTf_buf
        pltpu.VMEM((256, 256), jnp.bfloat16),  # pT_buf
        pltpu.VMEM((256, 128), jnp.float32),  # qu_buf
        pltpu.VMEM((256, 128), jnp.float32),  # ku_buf
        pltpu.VMEM((64, 128), jnp.float32),  # r_buf
        pltpu.VMEM((32, 128), jnp.float32),  # D_buf
        pltpu.VMEM((n_meta, 256, 128), jnp.float32),  # meta_buf
        pltpu.SemaphoreType.DMA,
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
    )(*srcs_pad, dy_pad, lse_log2, q_ar_8w, gpa_8w, w_qgkv, gq_t_128, gk_t_128, b_h_T_log2, w_o)
    return (
        outs[:M],
        outs[M],
        outs[M + 1],
        outs[M + 2],
        outs[M + 3],
        outs[M + 4],
        outs[M + 5],
        outs[M + 6],
    )


def make_attn3_fused_ar_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Build Wave-7 Zero-XLU fused (Block-AttnRes + Pre-Attn RMSNorm + 2-SB Dual-Head Attn + ResAdd)."""
    _, mask_128_np, e128_oh_np, e39_oh_np = _build_packed_128_tables(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_bf16 = jnp.asarray(e128_oh_np, dtype=jnp.bfloat16)  # [16, 16384]
    e39_oh_f32 = jnp.asarray(e39_oh_np, dtype=jnp.float32)  # [1521, 16]

    def _expand_b_h_T(b_graph: jax.Array, H: int) -> jax.Array:
        b_128 = (
            lax.dot_general(
                b_graph.astype(jnp.bfloat16),
                e128_oh_bf16,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).reshape(H, 128, 128)
            * jnp.float32(_LOG2E)
            + mask_128_f32[None, :, :]
        )
        return jnp.swapaxes(b_128, 1, 2)  # [H, 128_key, 128_query] f32

    def _fold_db_graph_T(dssum_h_T: jax.Array, H: int) -> jax.Array:
        ds_h = jnp.swapaxes(dssum_h_T, 1, 2)  # [H, 128_query, 128_key] f32
        d39 = ds_h[:, 0:39, 0:39] + ds_h[:, 39:78, 39:78] + ds_h[:, 78:117, 78:117]
        return lax.dot_general(
            d39.reshape(H, 1521),
            e39_oh_f32,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _choose_sb_tile(n_sb_even: int) -> int:
        return 8 if (n_sb_even % 8 == 0) else (4 if (n_sb_even % 4 == 0) else 2)

    @partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10))
    def _op(
        srcs: tuple[jax.Array, ...],  # M x [n_sb, 128, W] bf16
        q_ar: jax.Array,  # [W] bf16
        gamma_pre_attn: jax.Array,  # [W] bf16
        w_qgkv: jax.Array,  # [4W, W] bf16
        gamma_q: jax.Array,  # [W] bf16
        gamma_k: jax.Array,  # [W] bf16
        b_graph: jax.Array,  # [H, 16] bf16
        w_o: jax.Array,  # [W, W] bf16
        H: int,
        eps: float,
        add_skip: bool,
    ) -> jax.Array:
        n_sb, sb_len, W = srcs[0].shape
        assert sb_len == 128
        pad_sb = n_sb % 2
        n_sb_even = n_sb + pad_sb
        sb_per_tile = _choose_sb_tile(n_sb_even)
        srcs_2d = tuple(
            jnp.pad(s.reshape(n_sb * 128, W).astype(jnp.bfloat16), ((0, pad_sb * 128), (0, 0)))
            if pad_sb
            else s.reshape(n_sb * 128, W).astype(jnp.bfloat16)
            for s in srcs
        )
        q_ar_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        gpa_8w = jnp.broadcast_to(gamma_pre_attn.astype(jnp.bfloat16)[None, :], (8, W))
        gq_t_128 = jnp.broadcast_to(gamma_q.astype(jnp.bfloat16)[:, None], (W, 128))
        gk_t_128 = jnp.broadcast_to(gamma_k.astype(jnp.bfloat16)[:, None], (W, 128))
        b_h_T = _expand_b_h_T(b_graph, H)
        y_2d, _ = _attn3_fused_ar_fwd_pallas(
            srcs_2d,
            q_ar_8w,
            gpa_8w,
            w_qgkv.astype(jnp.bfloat16),
            gq_t_128,
            gk_t_128,
            b_h_T,
            w_o.astype(jnp.bfloat16),
            H=H,
            eps=eps,
            sb_per_tile=sb_per_tile,
            add_skip=add_skip,
            interpret=interpret,
        )
        return y_2d[: n_sb * 128, :].reshape(n_sb, 128, W)

    def _fwd(srcs, q_ar, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps, add_skip):
        n_sb, sb_len, W = srcs[0].shape
        assert sb_len == 128
        pad_sb = n_sb % 2
        n_sb_even = n_sb + pad_sb
        sb_per_tile = _choose_sb_tile(n_sb_even)
        srcs_2d = tuple(
            jnp.pad(s.reshape(n_sb * 128, W).astype(jnp.bfloat16), ((0, pad_sb * 128), (0, 0)))
            if pad_sb
            else s.reshape(n_sb * 128, W).astype(jnp.bfloat16)
            for s in srcs
        )
        q_ar_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        gpa_8w = jnp.broadcast_to(gamma_pre_attn.astype(jnp.bfloat16)[None, :], (8, W))
        gq_t_128 = jnp.broadcast_to(gamma_q.astype(jnp.bfloat16)[:, None], (W, 128))
        gk_t_128 = jnp.broadcast_to(gamma_k.astype(jnp.bfloat16)[:, None], (W, 128))
        wq_bf = w_qgkv.astype(jnp.bfloat16)
        wo_bf = w_o.astype(jnp.bfloat16)
        b_h_T = _expand_b_h_T(b_graph, H)
        y_2d, lse = _attn3_fused_ar_fwd_pallas(
            srcs_2d,
            q_ar_8w,
            gpa_8w,
            wq_bf,
            gq_t_128,
            gk_t_128,
            b_h_T,
            wo_bf,
            H=H,
            eps=eps,
            sb_per_tile=sb_per_tile,
            add_skip=add_skip,
            interpret=interpret,
        )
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
        return y_2d[: n_sb * 128, :].reshape(n_sb, 128, W), (
            srcs_2d,
            lse,
            q_ar_8w,
            gpa_8w,
            wq_bf,
            gq_t_128,
            gk_t_128,
            b_h_T,
            wo_bf,
            dt_carriers,
        )

    def _bwd(H, eps, add_skip, res, dy):
        srcs_2d, lse, q_ar_8w, gpa_8w, wq_bf, gq_t_128, gk_t_128, b_h_T, wo_bf, dt_carriers = res
        dt_srcs, dt_qar, dt_gpa, dt_wq, dt_gq, dt_gk, dt_bg, dt_wo = dt_carriers
        n_sb, sb_len, W = dy.shape
        assert sb_len == 128
        pad_sb = n_sb % 2
        n_sb_even = n_sb + pad_sb
        sb_per_tile = _choose_sb_tile(n_sb_even)
        # 117/128 superblock pad-mask is folded directly INSIDE _attn3_fused_ar_bwd_pallas
        # (ZERO standalone XLA HBM copy on dy!)
        dy_2d = dy.reshape(n_sb * 128, W).astype(jnp.bfloat16)
        if pad_sb:
            dy_2d = jnp.pad(dy_2d, ((0, pad_sb * 128), (0, 0)))

        dsrcs_2d, dqar_8w, dgpa_8w, dwqgkv_t, dgqt, dgkt, dssum_h_T, dwo = (
            _attn3_fused_ar_bwd_pallas(
                srcs_2d,
                dy_2d,
                lse,
                q_ar_8w,
                gpa_8w,
                wq_bf,
                gq_t_128,
                gk_t_128,
                b_h_T,
                wo_bf,
                H=H,
                eps=eps,
                sb_per_tile=sb_per_tile,
                add_skip=add_skip,
                interpret=interpret,
            )
        )
        dsrcs = tuple(
            d[: n_sb * 128, :].reshape(n_sb, 128, W).astype(dt.dtype)
            for d, dt in zip(dsrcs_2d, dt_srcs)
        )
        dq_ar = jnp.sum(dqar_8w, axis=0).astype(dt_qar.dtype)
        dgpa = jnp.sum(dgpa_8w, axis=0).astype(dt_gpa.dtype)
        dwqgkv = jnp.swapaxes(dwqgkv_t, 0, 1).astype(dt_wq.dtype)
        dgq = jnp.sum(dgqt, axis=1).astype(dt_gq.dtype)
        dgk = jnp.sum(dgkt, axis=1).astype(dt_gk.dtype)
        db_graph = _fold_db_graph_T(dssum_h_T, H).astype(dt_bg.dtype)
        return dsrcs, dq_ar, dgpa, dwqgkv, dgq, dgk, db_graph, dwo.astype(dt_wo.dtype)

    _op.defvjp(_fwd, _bwd)
    return _op


def make_attn_s39_prepacked_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Standalone pre-packed [n_sb, 128, W] attention wrapper (M=1, add_skip=False)."""
    fused = make_attn3_fused_ar_op(edge_type_39, interpret=interpret)

    def _op(x_sb, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps):
        q_dummy = jnp.zeros((x_sb.shape[-1],), dtype=jnp.bfloat16)
        return fused(
            (x_sb,), q_dummy, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps, False
        )

    return _op


def make_attn_s39_packed_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Standalone [B, 39, W] attention wrapper (packs/unpacks 3-game [128, 128])."""
    pre_op = make_attn_s39_prepacked_op(edge_type_39, interpret=interpret)

    def _op(attn_in, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps):
        B = attn_in.shape[0]
        align_sb = 8 if B >= 24 else (4 if B >= 12 else 2)
        x_sb, n_sb, _ = pack_games_3_3d(attn_in, align_sb=align_sb)
        y_sb = pre_op(x_sb, gamma_pre_attn, w_qgkv, gamma_q, gamma_k, b_graph, w_o, H, eps)
        return unpack_games_3_3d(y_sb, n_sb, B)

    return _op


def _choose_head_sb_tile(n_sb: int) -> int:
    """Pick largest superblock tile in (8, 6, 4, 2, 1) cleanly dividing `n_sb` (zero HBM pad)."""
    for cand in (8, 6, 4, 2, 1):
        if n_sb % cand == 0:
            return cand
    return 1


def _build_pma4_valid_16x128() -> np.ndarray:
    """Static [16, 128] FP32 mask: 3 games x 4 PMA seeds on [0:39, 39:78, 78:117], 4 zero rows."""
    valid = np.zeros((16, 128), dtype=np.float32)
    for g in range(3):
        o = g * SEQ_LEN
        valid[g * 4 : (g + 1) * 4, o : o + SEQ_LEN] = 1.0
    return valid


_PMA4_VALID_16X128_NP = _build_pma4_valid_16x128()


def _pma4_sb_fwd_pallas(
    enc_2d: jax.Array,  # [n_sb * 128, W] bf16
    seeds_16w: jax.Array,  # [16, W] bf16 (3x tiled [4, W] + 4 zero rows)
    valid_16x128: jax.Array,  # [16, 128] f32
    *,
    n_sb: int,
    sb_tile: int,
    inv_sqrt_w: float,
    interpret: bool = False,
) -> jax.Array:
    """Single-pass HBM-read PMA-4 forward directly on 3-game packed `enc_sb [n_sb, 128, W]`."""
    W = enc_2d.shape[1]
    n_tiles = n_sb // sb_tile
    m_tile = sb_tile * 128

    def _fwd_kernel(enc_ref, seeds_ref, valid_ref, out_ref):
        seeds_16 = seeds_ref[...]
        valid_16 = valid_ref[...]
        is_val = valid_16 > 0.0
        neg_inf = jnp.full((16, 128), -1.0e9, dtype=jnp.float32)
        if sb_tile % 2 == 0:
            for p in range(sb_tile // 2):
                s0 = 2 * p
                r0 = s0 * 128
                enc_2 = enc_ref[r0 : r0 + 256, :]
                z_2 = (
                    lax.dot_general(
                        seeds_16,
                        enc_2,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    * inv_sqrt_w
                )
                for sub_i in range(2):
                    enc_s = enc_2[sub_i * 128 : (sub_i + 1) * 128, :]
                    z_s = z_2[:, sub_i * 128 : (sub_i + 1) * 128]
                    z_m = jnp.where(is_val, z_s, neg_inf)
                    mx = jnp.max(z_m, axis=1, keepdims=True)
                    e = jnp.exp(z_m - mx) * valid_16
                    inv_s = lax.reciprocal(jnp.maximum(jnp.sum(e, axis=1, keepdims=True), 1.0e-30))
                    alpha_bf = (e * inv_s).astype(jnp.bfloat16)
                    out_ref[s0 + sub_i, :, :] = lax.dot_general(
                        alpha_bf,
                        enc_s,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    ).astype(jnp.bfloat16)
        else:
            for s in range(sb_tile):
                r0 = s * 128
                enc_s = enc_ref[r0 : r0 + 128, :]
                z_s = (
                    lax.dot_general(
                        seeds_16,
                        enc_s,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    * inv_sqrt_w
                )
                z_m = jnp.where(is_val, z_s, neg_inf)
                mx = jnp.max(z_m, axis=1, keepdims=True)
                e = jnp.exp(z_m - mx) * valid_16
                inv_s = lax.reciprocal(jnp.maximum(jnp.sum(e, axis=1, keepdims=True), 1.0e-30))
                alpha_bf = (e * inv_s).astype(jnp.bfloat16)
                out_ref[s, :, :] = lax.dot_general(
                    alpha_bf, enc_s, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        name="hydra_pma4_sb_fwd",
        out_shape=jax.ShapeDtypeStruct((n_sb, 16, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((16, W), lambda i: (0, 0)),
            pl.BlockSpec((16, 128), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((sb_tile, 16, W), lambda i: (i, 0, 0)),
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(enc_2d, seeds_16w, valid_16x128)


def _pma4_sb_bwd_pallas(
    enc_2d: jax.Array,  # [n_sb * 128, W] bf16
    b16_in: jax.Array,  # [n_sb, 16, W] bf16 (rows 0..11 = d_pooled_sb, 12..15 = seeds)
    seeds_16w: jax.Array,  # [16, W] bf16
    valid_16x128: jax.Array,  # [16, 128] f32
    *,
    n_sb: int,
    sb_tile: int,
    inv_sqrt_w: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single-pass HBM-read PMA-4 backward producing `(alpha_16, dz_8, d_seeds_16)` with zero `[n_sb,128,W]` write."""
    W = enc_2d.shape[1]
    n_tiles = n_sb // sb_tile
    m_tile = sb_tile * 128

    def _bwd_kernel(
        enc_ref,
        dp_ref,
        seeds_ref,
        valid_ref,
        alpha_out_ref,
        dz8_out_ref,
        dseeds_out_ref,
        dseeds_acc,
        dma_sem,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dseeds_acc[...] = jnp.zeros((16, W), dtype=jnp.float32)

        seeds_16 = seeds_ref[...]
        valid_16 = valid_ref[...]
        is_val = valid_16 > 0.0
        neg_inf = jnp.full((16, 128), -1.0e9, dtype=jnp.float32)

        if sb_tile % 2 == 0:
            for p in range(sb_tile // 2):
                s0 = 2 * p
                r0 = s0 * 128
                enc_2 = enc_ref[r0 : r0 + 256, :]
                z_2 = (
                    lax.dot_general(
                        seeds_16,
                        enc_2,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    * inv_sqrt_w
                )
                dz_pair = []
                for sub_i in range(2):
                    s = s0 + sub_i
                    enc_s = enc_2[sub_i * 128 : (sub_i + 1) * 128, :]
                    z_s = z_2[:, sub_i * 128 : (sub_i + 1) * 128]
                    z_m = jnp.where(is_val, z_s, neg_inf)
                    mx = jnp.max(z_m, axis=1, keepdims=True)
                    e = jnp.exp(z_m - mx) * valid_16
                    inv_s = lax.reciprocal(jnp.maximum(jnp.sum(e, axis=1, keepdims=True), 1.0e-30))
                    alpha_f = e * inv_s
                    alpha_out_ref[s, :, :] = alpha_f.astype(jnp.bfloat16)

                    dp_s = dp_ref[s, :, :]
                    d_alpha = lax.dot_general(
                        dp_s, enc_s, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                    )
                    dot_sm = jnp.sum(alpha_f * d_alpha, axis=1, keepdims=True)
                    dz_16 = alpha_f * (d_alpha - dot_sm) * inv_sqrt_w
                    dz8_out_ref[s, :, :] = (dz_16[0:8, :] + dz_16[8:16, :]).astype(jnp.bfloat16)
                    dz_pair.append(dz_16.astype(jnp.bfloat16))

                dz_2 = jnp.concatenate(dz_pair, axis=1)
                dseeds_acc[...] = dseeds_acc[...] + lax.dot_general(
                    dz_2, enc_2, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
        else:
            for s in range(sb_tile):
                r0 = s * 128
                enc_s = enc_ref[r0 : r0 + 128, :]
                z_s = (
                    lax.dot_general(
                        seeds_16,
                        enc_s,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    * inv_sqrt_w
                )
                z_m = jnp.where(is_val, z_s, neg_inf)
                mx = jnp.max(z_m, axis=1, keepdims=True)
                e = jnp.exp(z_m - mx) * valid_16
                inv_s = lax.reciprocal(jnp.maximum(jnp.sum(e, axis=1, keepdims=True), 1.0e-30))
                alpha_f = e * inv_s
                alpha_out_ref[s, :, :] = alpha_f.astype(jnp.bfloat16)

                dp_s = dp_ref[s, :, :]
                d_alpha = lax.dot_general(
                    dp_s, enc_s, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                dot_sm = jnp.sum(alpha_f * d_alpha, axis=1, keepdims=True)
                dz_16 = alpha_f * (d_alpha - dot_sm) * inv_sqrt_w
                dz8_out_ref[s, :, :] = (dz_16[0:8, :] + dz_16[8:16, :]).astype(jnp.bfloat16)
                dseeds_acc[...] = dseeds_acc[...] + lax.dot_general(
                    dz_16.astype(jnp.bfloat16),
                    enc_s,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

        @pl.when(pid == n_tiles - 1)
        def _flush():
            cp = pltpu.make_async_copy(dseeds_acc, dseeds_out_ref, dma_sem)
            cp.start()
            cp.wait()

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_pma4_sb_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_sb, 16, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_sb, 8, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((16, W), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_tile, 16, W), lambda i: (i, 0, 0)),
            pl.BlockSpec((16, W), lambda i: (0, 0)),
            pl.BlockSpec((16, 128), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((sb_tile, 16, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((sb_tile, 8, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        scratch_shapes=(
            pltpu.VMEM((16, W), jnp.float32),
            pltpu.SemaphoreType.DMA,
        ),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(enc_2d, b16_in, seeds_16w, valid_16x128)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def _pma4_sb_pool_pallas_impl(
    enc_sb: jax.Array,
    seeds: jax.Array,
    orig_B: int,
    interpret: bool,
) -> jax.Array:
    n_sb, s_sb, W = enc_sb.shape
    assert s_sb == 128 and W % 128 == 0
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_w = 1.0 / math.sqrt(float(W))
    enc_2d = enc_sb.astype(jnp.bfloat16).reshape(n_sb * 128, W)
    seeds_bf = seeds.astype(jnp.bfloat16)
    seeds_16w = jnp.concatenate(
        [seeds_bf, seeds_bf, seeds_bf, jnp.zeros((4, W), dtype=jnp.bfloat16)], axis=0
    )
    valid_16 = jnp.asarray(_PMA4_VALID_16X128_NP, dtype=jnp.float32)
    pooled_16 = _pma4_sb_fwd_pallas(
        enc_2d,
        seeds_16w,
        valid_16,
        n_sb=n_sb,
        sb_tile=sb_tile,
        inv_sqrt_w=inv_sqrt_w,
        interpret=interpret,
    )
    return pooled_16[:, :12, :].reshape(n_sb * 3, 4 * W)[:orig_B, :]


def _pma4_sb_pool_pallas_fwd(enc_sb: jax.Array, seeds: jax.Array, orig_B: int, interpret: bool):
    n_sb, s_sb, W = enc_sb.shape
    assert s_sb == 128 and W % 128 == 0
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_w = 1.0 / math.sqrt(float(W))
    enc_2d = enc_sb.astype(jnp.bfloat16).reshape(n_sb * 128, W)
    seeds_bf = seeds.astype(jnp.bfloat16)
    seeds_16w = jnp.concatenate(
        [seeds_bf, seeds_bf, seeds_bf, jnp.zeros((4, W), dtype=jnp.bfloat16)], axis=0
    )
    valid_16 = jnp.asarray(_PMA4_VALID_16X128_NP, dtype=jnp.float32)
    pooled_16 = _pma4_sb_fwd_pallas(
        enc_2d,
        seeds_16w,
        valid_16,
        n_sb=n_sb,
        sb_tile=sb_tile,
        inv_sqrt_w=inv_sqrt_w,
        interpret=interpret,
    )
    out = pooled_16[:, :12, :].reshape(n_sb * 3, 4 * W)[:orig_B, :]
    res = (
        enc_2d,
        seeds_bf,
        seeds_16w,
        jnp.empty((0,), dtype=enc_sb.dtype),
        jnp.empty((0,), dtype=seeds.dtype),
    )
    return out, res


def _pma4_sb_pool_pallas_bwd(orig_B: int, interpret: bool, res, g_pooled: jax.Array):
    enc_2d, seeds_bf, seeds_16w, enc_dt, seeds_dt = res
    W = enc_2d.shape[1]
    n_sb = enc_2d.shape[0] // 128
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_w = 1.0 / math.sqrt(float(W))

    pad_b = n_sb * 3 - orig_B
    gp_3 = jnp.pad(g_pooled, ((0, pad_b), (0, 0))) if pad_b > 0 else g_pooled
    dp_12 = gp_3.reshape(n_sb, 12, W).astype(jnp.bfloat16)
    # Pack [dp_12; seeds_bf] ONCE into B_16 [n_sb, 16, W] bf16 and reuse across both
    # `_pma4_sb_bwd_pallas` (rows 12..15 masked to 0 by valid_16) and the single K=16 d_enc dot!
    b_16 = jnp.concatenate([dp_12, jnp.broadcast_to(seeds_bf[None, :, :], (n_sb, 4, W))], axis=1)
    valid_16 = jnp.asarray(_PMA4_VALID_16X128_NP, dtype=jnp.float32)
    alpha_16, dz_8, d_seeds_16 = _pma4_sb_bwd_pallas(
        enc_2d,
        b_16,
        seeds_16w,
        valid_16,
        n_sb=n_sb,
        sb_tile=sb_tile,
        inv_sqrt_w=inv_sqrt_w,
        interpret=interpret,
    )
    d_seeds = (d_seeds_16[0:4, :] + d_seeds_16[4:8, :] + d_seeds_16[8:12, :]).astype(seeds_dt.dtype)
    # Single batched K=16 dot combines alpha^T @ dp_12 + dz^T @ seeds so XLA fuses it directly
    # into `add(d_enc_edit, d_enc_pma)` with ZERO standalone d_enc_z HBM write/read!
    dz_4 = dz_8[:, 0:4, :] + dz_8[:, 4:8, :]
    a_16 = jnp.concatenate([alpha_16[:, 0:12, :], dz_4], axis=1)
    d_enc_sb = lax.dot_general(
        a_16, b_16, (((1,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
    ).astype(enc_dt.dtype)
    return d_enc_sb, d_seeds


_pma4_sb_pool_pallas_impl.defvjp(_pma4_sb_pool_pallas_fwd, _pma4_sb_pool_pallas_bwd)


def pma4_sb_pool_pallas(
    enc_sb: jax.Array,
    seeds: jax.Array,
    orig_B: int,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Single-HBM-read PMA-4 pooling `[n_sb, 128, W] -> [orig_B, 4*W]` BF16 with fused K=16 VJP."""
    return _pma4_sb_pool_pallas_impl(enc_sb, seeds, int(orig_B), bool(interpret))


def _build_belief_sb_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build static 8x128-aligned binary selection tables for packed 3-game BeliefHeads."""
    g_zr = np.zeros((40, 128), dtype=np.float32)
    s_r5_t = np.zeros((24, 128), dtype=np.float32)
    tile_mask = np.zeros((128, 128), dtype=np.float32)
    for g in range(3):
        o = g * SEQ_LEN
        tile_mask[o : o + 34, :] = 1.0
        for z in range(4):
            g_zr[g * 4 + z, o + 35 + z] = 1.0
        for r_idx, face in enumerate(RED5_FACES):
            g_zr[16 + r_idx * 8 + g, o + face] = 1.0
            s_r5_t[r_idx * 8 + g, o + 34 + r_idx] = 1.0
    return g_zr, s_r5_t, tile_mask


_BELIEF_G_ZR_NP, _BELIEF_S_R5_T_NP, _BELIEF_TILE_MASK_NP = _build_belief_sb_tables()


def _belief_sb_fwd_pallas(
    enc_2d: jax.Array,  # [n_sb * 128, W] bf16
    w_b1_tile: jax.Array,  # [128, W] bf16
    w_b2_8w: jax.Array,  # [8, W] bf16
    w_b1_seat: jax.Array,  # [128, W] bf16
    w_r5_0: jax.Array,  # [128, W] bf16
    w_r5_1: jax.Array,  # [128, W] bf16
    w_r5_2: jax.Array,  # [128, W] bf16
    g_zr: jax.Array,  # [40, 128] bf16
    s_r5_t: jax.Array,  # [24, 128] bf16
    tile_mask: jax.Array,  # [128, 128] f32
    *,
    n_sb: int,
    sb_tile: int,
    inv_sqrt_r: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-HBM-read fused BeliefHeads forward directly on packed `enc_sb [n_sb, 128, W]`."""
    W = enc_2d.shape[1]
    n_tiles = n_sb // sb_tile
    m_tile = sb_tile * 128

    def _fwd_kernel(
        enc_ref,
        wt_ref,
        wb2_ref,
        ws_ref,
        wr0_ref,
        wr1_ref,
        wr2_ref,
        gzr_ref,
        sr5t_ref,
        tmask_ref,
        b1_out_ref,
        b2_out_ref,
        b1_t_buf,
        zones_buf,
        r5_0_buf,
        r5_1_buf,
        r5_2_buf,
        b1_seat_buf,
        b1_r5_0_buf,
        b1_r5_1_buf,
        b1_r5_2_buf,
    ):
        wt = wt_ref[...]
        wb2 = wb2_ref[...]
        ws = ws_ref[...]
        wr0 = wr0_ref[...]
        wr1 = wr1_ref[...]
        wr2 = wr2_ref[...]
        gzr = gzr_ref[...]
        sr5t = sr5t_ref[...]
        tmask_b = tmask_ref[...] > 0.0

        # 1. Tile B1 + B2 projections in full 256-row MXU tiles (reads enc_ref ONCE from VMEM!)
        if sb_tile % 2 == 0:
            for p in range(sb_tile // 2):
                r0 = p * 256
                enc_2 = enc_ref[r0 : r0 + 256, :]
                b1_t_buf[r0 : r0 + 256, :] = lax.dot_general(
                    enc_2, wt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                b2_2 = lax.dot_general(
                    wb2, enc_2, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                b2_out_ref[2 * p, :, :] = b2_2[:, 0:128]
                b2_out_ref[2 * p + 1, :, :] = b2_2[:, 128:256]
        else:
            for s in range(sb_tile):
                r0 = s * 128
                enc_s = enc_ref[r0 : r0 + 128, :]
                b1_t_buf[r0 : r0 + 128, :] = lax.dot_general(
                    enc_s, wt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                b2_out_ref[s, :, :] = lax.dot_general(
                    wb2, enc_s, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )

        # 2. Extract 12 zone + 9 red5 tokens per superblock via static binary G_zr [40, 128]
        for s in range(sb_tile):
            r0 = s * 128
            zr_40 = lax.dot_general(
                gzr,
                enc_ref[r0 : r0 + 128, :],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            zones_buf[s * 16 : (s + 1) * 16, :] = zr_40[0:16, :]
            r5_0_buf[s * 8 : (s + 1) * 8, :] = zr_40[16:24, :]
            r5_1_buf[s * 8 : (s + 1) * 8, :] = zr_40[24:32, :]
            r5_2_buf[s * 8 : (s + 1) * 8, :] = zr_40[32:40, :]

        # 3. Batched zone + red5 rank-128 projections across entire tile
        b1_seat_buf[...] = lax.dot_general(
            zones_buf[...], ws, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        b1_r5_0_buf[...] = lax.dot_general(
            r5_0_buf[...], wr0, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        b1_r5_1_buf[...] = lax.dot_general(
            r5_1_buf[...], wr1, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        b1_r5_2_buf[...] = lax.dot_general(
            r5_2_buf[...], wr2, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        # 4. Place red5 into contiguous slots (34..36, 73..75, 112..114) and run bilinear B1 dot
        for s in range(sb_tile):
            r0 = s * 128
            r5_24 = jnp.concatenate(
                [
                    b1_r5_0_buf[s * 8 : (s + 1) * 8, :],
                    b1_r5_1_buf[s * 8 : (s + 1) * 8, :],
                    b1_r5_2_buf[s * 8 : (s + 1) * 8, :],
                ],
                axis=0,
            )
            r5_placed = lax.dot_general(
                sr5t, r5_24, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            b1_tile_128 = jnp.where(tmask_b, b1_t_buf[r0 : r0 + 128, :], r5_placed)
            b1_seat_s = b1_seat_buf[s * 16 : (s + 1) * 16, :]
            b1_out_ref[s, :, :] = (
                lax.dot_general(
                    b1_seat_s,
                    b1_tile_128,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                * inv_sqrt_r
            )

    scratch = (
        pltpu.VMEM((m_tile, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        name="hydra_belief_sb_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_sb, 16, 128), jnp.float32),
            jax.ShapeDtypeStruct((n_sb, 8, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((40, 128), lambda i: (0, 0)),
            pl.BlockSpec((24, 128), lambda i: (0, 0)),
            pl.BlockSpec((128, 128), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((sb_tile, 16, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((sb_tile, 8, 128), lambda i: (i, 0, 0)),
        ),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(enc_2d, w_b1_tile, w_b2_8w, w_b1_seat, w_r5_0, w_r5_1, w_r5_2, g_zr, s_r5_t, tile_mask)


def _belief_sb_bwd_pallas(
    enc_2d: jax.Array,  # [n_sb * 128, W] bf16
    db1_16x128: jax.Array,  # [n_sb, 16, 128] bf16 (pre-scaled by 1/sqrt(128))
    db2_8x128: jax.Array,  # [n_sb, 8, 128] bf16
    w_b1_tile: jax.Array,  # [128, W] bf16
    w_b2_8w: jax.Array,  # [8, W] bf16
    w_b1_seat: jax.Array,  # [128, W] bf16
    w_r5_0: jax.Array,  # [128, W] bf16
    w_r5_1: jax.Array,  # [128, W] bf16
    w_r5_2: jax.Array,  # [128, W] bf16
    g_zr: jax.Array,  # [40, 128] bf16
    s_r5_t: jax.Array,  # [24, 128] bf16
    tile_mask: jax.Array,  # [128, 128] f32
    *,
    n_sb: int,
    sb_tile: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-HBM-read/write fused BeliefHeads backward directly on packed `enc_sb [n_sb, 128, W]`."""
    W = enc_2d.shape[1]
    n_tiles = n_sb // sb_tile
    m_tile = sb_tile * 128

    def _bwd_kernel(
        enc_ref,
        db1_ref,
        db2_ref,
        wt_ref,
        wb2_ref,
        ws_ref,
        wr0_ref,
        wr1_ref,
        wr2_ref,
        gzr_ref,
        sr5t_ref,
        tmask_ref,
        denc_out_ref,
        dwt_out,
        dwb2_out,
        dws_out,
        dwr0_out,
        dwr1_out,
        dwr2_out,
        dwt_acc,
        dwb2_acc,
        dws_acc,
        dwr0_acc,
        dwr1_acc,
        dwr2_acc,
        b1_t_buf,
        zones_buf,
        r5_0_buf,
        r5_1_buf,
        r5_2_buf,
        b1_seat_buf,
        b1_r5_0_buf,
        b1_r5_1_buf,
        b1_r5_2_buf,
        db1_t34_buf,
        db1_seat_buf,
        dr5_0_buf,
        dr5_1_buf,
        dr5_2_buf,
        d_zones_buf,
        d_r5_0_buf,
        d_r5_1_buf,
        d_r5_2_buf,
        d_chunk_buf,
        tmp_buf,
        dma_sem,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dwt_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwb2_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dws_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwr0_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwr1_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwr2_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)

        wt = wt_ref[...]
        wb2 = wb2_ref[...]
        ws = ws_ref[...]
        wr0 = wr0_ref[...]
        wr1 = wr1_ref[...]
        wr2 = wr2_ref[...]
        gzr = gzr_ref[...]
        sr5t = sr5t_ref[...]
        tmask_b = tmask_ref[...] > 0.0

        # 1. Recompute tile/zone/red5 rank-128 activations in VMEM (zero saved HBM activations!)
        if sb_tile % 2 == 0:
            for p in range(sb_tile // 2):
                r0 = p * 256
                enc_2 = enc_ref[r0 : r0 + 256, :]
                b1_t_buf[r0 : r0 + 256, :] = lax.dot_general(
                    enc_2, wt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
        else:
            for s in range(sb_tile):
                r0 = s * 128
                b1_t_buf[r0 : r0 + 128, :] = lax.dot_general(
                    enc_ref[r0 : r0 + 128, :],
                    wt,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)

        for s in range(sb_tile):
            r0 = s * 128
            enc_s = enc_ref[r0 : r0 + 128, :]
            zr_40 = lax.dot_general(
                gzr, enc_s, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            zones_buf[s * 16 : (s + 1) * 16, :] = zr_40[0:16, :]
            r5_0_buf[s * 8 : (s + 1) * 8, :] = zr_40[16:24, :]
            r5_1_buf[s * 8 : (s + 1) * 8, :] = zr_40[24:32, :]
            r5_2_buf[s * 8 : (s + 1) * 8, :] = zr_40[32:40, :]

            # Accumulate dw_b2_8w while enc_s is live (peak 6 VREGs)
            dwb2_acc[...] = dwb2_acc[...] + lax.dot_general(
                db2_ref[s, :, :],
                enc_s,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        b1_seat_buf[...] = lax.dot_general(
            zones_buf[...], ws, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        b1_r5_0_buf[...] = lax.dot_general(
            r5_0_buf[...], wr0, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        b1_r5_1_buf[...] = lax.dot_general(
            r5_1_buf[...], wr1, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        b1_r5_2_buf[...] = lax.dot_general(
            r5_2_buf[...], wr2, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        # 2. Bilinear B1 backward per superblock -> split into d_b1_t34, d_b1_seat, d_r5_0/1/2
        z128_bf = jnp.zeros((128, 128), dtype=jnp.bfloat16)
        for s in range(sb_tile):
            r0 = s * 128
            r5_24 = jnp.concatenate(
                [
                    b1_r5_0_buf[s * 8 : (s + 1) * 8, :],
                    b1_r5_1_buf[s * 8 : (s + 1) * 8, :],
                    b1_r5_2_buf[s * 8 : (s + 1) * 8, :],
                ],
                axis=0,
            )
            r5_placed = lax.dot_general(
                sr5t, r5_24, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            b1_tile_128 = jnp.where(tmask_b, b1_t_buf[r0 : r0 + 128, :], r5_placed)
            b1_seat_s = b1_seat_buf[s * 16 : (s + 1) * 16, :]
            db1_s = db1_ref[s, :, :]

            db1_seat_buf[s * 16 : (s + 1) * 16, :] = lax.dot_general(
                db1_s, b1_tile_128, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            db1_tile_bf = lax.dot_general(
                db1_s, b1_seat_s, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            dr5_24 = lax.dot_general(
                sr5t, db1_tile_bf, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            dr5_0_buf[s * 8 : (s + 1) * 8, :] = dr5_24[0:8, :]
            dr5_1_buf[s * 8 : (s + 1) * 8, :] = dr5_24[8:16, :]
            dr5_2_buf[s * 8 : (s + 1) * 8, :] = dr5_24[16:24, :]
            db1_t34_buf[r0 : r0 + 128, :] = jnp.where(tmask_b, db1_tile_bf, z128_bf)

        # 3. Zero-spill 128-col chunked weight gradient accumulations (peak <= 16 VREGs!)
        for c in range(0, W, 128):
            tmp_buf[...] = lax.dot_general(
                db1_t34_buf[...],
                enc_ref[:, c : c + 128],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dwt_acc[0:64, c : c + 128] = dwt_acc[0:64, c : c + 128] + tmp_buf[0:64, :]
            dwt_acc[64:128, c : c + 128] = dwt_acc[64:128, c : c + 128] + tmp_buf[64:128, :]

            tmp_buf[...] = lax.dot_general(
                db1_seat_buf[...],
                zones_buf[:, c : c + 128],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dws_acc[0:64, c : c + 128] = dws_acc[0:64, c : c + 128] + tmp_buf[0:64, :]
            dws_acc[64:128, c : c + 128] = dws_acc[64:128, c : c + 128] + tmp_buf[64:128, :]

            tmp_buf[...] = lax.dot_general(
                dr5_0_buf[...],
                r5_0_buf[:, c : c + 128],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dwr0_acc[0:64, c : c + 128] = dwr0_acc[0:64, c : c + 128] + tmp_buf[0:64, :]
            dwr0_acc[64:128, c : c + 128] = dwr0_acc[64:128, c : c + 128] + tmp_buf[64:128, :]

            tmp_buf[...] = lax.dot_general(
                dr5_1_buf[...],
                r5_1_buf[:, c : c + 128],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dwr1_acc[0:64, c : c + 128] = dwr1_acc[0:64, c : c + 128] + tmp_buf[0:64, :]
            dwr1_acc[64:128, c : c + 128] = dwr1_acc[64:128, c : c + 128] + tmp_buf[64:128, :]

            tmp_buf[...] = lax.dot_general(
                dr5_2_buf[...],
                r5_2_buf[:, c : c + 128],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dwr2_acc[0:64, c : c + 128] = dwr2_acc[0:64, c : c + 128] + tmp_buf[0:64, :]
            dwr2_acc[64:128, c : c + 128] = dwr2_acc[64:128, c : c + 128] + tmp_buf[64:128, :]

        # 4. Batched zone + red5 backprop -> [sb_tile * 16/8, W] bf16
        d_zones_buf[...] = lax.dot_general(
            db1_seat_buf[...], ws, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        d_r5_0_buf[...] = lax.dot_general(
            dr5_0_buf[...], wr0, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        d_r5_1_buf[...] = lax.dot_general(
            dr5_1_buf[...], wr1, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        d_r5_2_buf[...] = lax.dot_general(
            dr5_2_buf[...], wr2, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        # 5. Assemble d_enc_sb [m_tile, W] bf16 in 128-col zero-spill chunks (SINGLE HBM write!)
        for s in range(sb_tile):
            r0 = s * 128
            db1_t34_s = db1_t34_buf[r0 : r0 + 128, :]
            db2_s = db2_ref[s, :, :]
            d_zr_40 = jnp.concatenate(
                [
                    d_zones_buf[s * 16 : (s + 1) * 16, :],
                    d_r5_0_buf[s * 8 : (s + 1) * 8, :],
                    d_r5_1_buf[s * 8 : (s + 1) * 8, :],
                    d_r5_2_buf[s * 8 : (s + 1) * 8, :],
                ],
                axis=0,
            )
            for c in range(0, W, 128):
                d_chunk_buf[...] = lax.dot_general(
                    db1_t34_s,
                    wt[:, c : c + 128],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                tmp_buf[...] = lax.dot_general(
                    db2_s,
                    wb2[:, c : c + 128],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                d_chunk_buf[0:64, :] = d_chunk_buf[0:64, :] + tmp_buf[0:64, :]
                d_chunk_buf[64:128, :] = d_chunk_buf[64:128, :] + tmp_buf[64:128, :]
                tmp_buf[...] = lax.dot_general(
                    gzr,
                    d_zr_40[:, c : c + 128],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                denc_out_ref[r0 : r0 + 64, c : c + 128] = (
                    d_chunk_buf[0:64, :] + tmp_buf[0:64, :]
                ).astype(jnp.bfloat16)
                denc_out_ref[r0 + 64 : r0 + 128, c : c + 128] = (
                    d_chunk_buf[64:128, :] + tmp_buf[64:128, :]
                ).astype(jnp.bfloat16)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            pairs = (
                (dwt_acc, dwt_out),
                (dwb2_acc, dwb2_out),
                (dws_acc, dws_out),
                (dwr0_acc, dwr0_out),
                (dwr1_acc, dwr1_out),
                (dwr2_acc, dwr2_out),
            )
            cps = [
                pltpu.make_async_copy(src_r, dst_r, dma_sem.at[idx])
                for idx, (src_r, dst_r) in enumerate(pairs)
            ]
            for cp in cps:
                cp.start()
            for cp in cps:
                cp.wait()

    scratch = (
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((m_tile, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((m_tile, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((128, 128), jnp.float32),
        pltpu.VMEM((128, 128), jnp.float32),
        pltpu.SemaphoreType.DMA((6,)),
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_belief_sb_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_sb * 128, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_tile, 16, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((sb_tile, 8, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((40, 128), lambda i: (0, 0)),
            pl.BlockSpec((24, 128), lambda i: (0, 0)),
            pl.BlockSpec((128, 128), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(
        enc_2d,
        db1_16x128,
        db2_8x128,
        w_b1_tile,
        w_b2_8w,
        w_b1_seat,
        w_r5_0,
        w_r5_1,
        w_r5_2,
        g_zr,
        s_r5_t,
        tile_mask,
    )


def _unpack_belief_sb_outputs(
    b1_16x128: jax.Array, b2_8x128: jax.Array, n_sb: int, orig_B: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    b1_g0 = b1_16x128[:, 0:4, 0:37]
    b1_g1 = b1_16x128[:, 4:8, 39:76]
    b1_g2 = b1_16x128[:, 8:12, 78:115]
    b1_raw = jnp.stack([b1_g0, b1_g1, b1_g2], axis=1).reshape(n_sb * 3, 4, 37)[:orig_B]

    b2_6 = jnp.swapaxes(
        b2_8x128[:, 0:6, : 3 * SEQ_LEN].reshape(n_sb, 6, 3, SEQ_LEN)[:, :, :, :34], 1, 2
    ).reshape(n_sb * 3, 6, 34)[:orig_B]
    return b1_raw, b2_6[:, 0:3, :], b2_6[:, 3:6, :]


@partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8))
def _belief_sb_proj_pallas_impl(
    enc_sb: jax.Array,
    w_b1_tile: jax.Array,
    w_b2_wait: jax.Array,
    w_b2_danger: jax.Array,
    w_b1_seat: jax.Array,
    w_b1_red5: jax.Array,
    orig_B: int,
    interpret: bool,
    wr5_is_3d: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    del wr5_is_3d
    n_sb, s_sb, W = enc_sb.shape
    assert s_sb == 128 and W % 128 == 0 and BELIEF_RANK == 128
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_r = 1.0 / math.sqrt(float(BELIEF_RANK))

    enc_2d = enc_sb.astype(jnp.bfloat16).reshape(n_sb * 128, W)
    wt = w_b1_tile.astype(jnp.bfloat16)
    wb2 = jnp.concatenate(
        [
            w_b2_wait.astype(jnp.bfloat16),
            w_b2_danger.astype(jnp.bfloat16),
            jnp.zeros((2, W), dtype=jnp.bfloat16),
        ],
        axis=0,
    )
    ws = w_b1_seat.astype(jnp.bfloat16)
    wr5 = w_b1_red5.astype(jnp.bfloat16).reshape(3, BELIEF_RANK, W)
    g_zr = jnp.asarray(_BELIEF_G_ZR_NP, dtype=jnp.bfloat16)
    s_r5_t = jnp.asarray(_BELIEF_S_R5_T_NP, dtype=jnp.bfloat16)
    tile_mask = jnp.asarray(_BELIEF_TILE_MASK_NP, dtype=jnp.float32)

    b1_16, b2_8 = _belief_sb_fwd_pallas(
        enc_2d,
        wt,
        wb2,
        ws,
        wr5[0],
        wr5[1],
        wr5[2],
        g_zr,
        s_r5_t,
        tile_mask,
        n_sb=n_sb,
        sb_tile=sb_tile,
        inv_sqrt_r=inv_sqrt_r,
        interpret=interpret,
    )
    return _unpack_belief_sb_outputs(b1_16, b2_8, n_sb, orig_B)


def _belief_sb_proj_pallas_fwd(
    enc_sb: jax.Array,
    w_b1_tile: jax.Array,
    w_b2_wait: jax.Array,
    w_b2_danger: jax.Array,
    w_b1_seat: jax.Array,
    w_b1_red5: jax.Array,
    orig_B: int,
    interpret: bool,
    wr5_is_3d: bool,
):
    del wr5_is_3d
    n_sb, s_sb, W = enc_sb.shape
    assert s_sb == 128 and W % 128 == 0 and BELIEF_RANK == 128
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_r = 1.0 / math.sqrt(float(BELIEF_RANK))

    enc_2d = enc_sb.astype(jnp.bfloat16).reshape(n_sb * 128, W)
    wt = w_b1_tile.astype(jnp.bfloat16)
    wb2 = jnp.concatenate(
        [
            w_b2_wait.astype(jnp.bfloat16),
            w_b2_danger.astype(jnp.bfloat16),
            jnp.zeros((2, W), dtype=jnp.bfloat16),
        ],
        axis=0,
    )
    ws = w_b1_seat.astype(jnp.bfloat16)
    wr5 = w_b1_red5.astype(jnp.bfloat16).reshape(3, BELIEF_RANK, W)
    g_zr = jnp.asarray(_BELIEF_G_ZR_NP, dtype=jnp.bfloat16)
    s_r5_t = jnp.asarray(_BELIEF_S_R5_T_NP, dtype=jnp.bfloat16)
    tile_mask = jnp.asarray(_BELIEF_TILE_MASK_NP, dtype=jnp.float32)

    b1_16, b2_8 = _belief_sb_fwd_pallas(
        enc_2d,
        wt,
        wb2,
        ws,
        wr5[0],
        wr5[1],
        wr5[2],
        g_zr,
        s_r5_t,
        tile_mask,
        n_sb=n_sb,
        sb_tile=sb_tile,
        inv_sqrt_r=inv_sqrt_r,
        interpret=interpret,
    )
    outs = _unpack_belief_sb_outputs(b1_16, b2_8, n_sb, orig_B)
    dt_carriers = (
        jnp.empty((0,), dtype=enc_sb.dtype),
        jnp.empty((0,), dtype=w_b1_tile.dtype),
        jnp.empty((0,), dtype=w_b2_wait.dtype),
        jnp.empty((0,), dtype=w_b2_danger.dtype),
        jnp.empty((0,), dtype=w_b1_seat.dtype),
        jnp.empty((0,), dtype=w_b1_red5.dtype),
    )
    return outs, (enc_2d, wt, wb2, ws, wr5, dt_carriers)


def _belief_sb_proj_pallas_bwd(orig_B: int, interpret: bool, wr5_is_3d: bool, res, g_outs):
    enc_2d, wt, wb2, ws, wr5, dt_carriers = res
    dt_enc, dt_wt, dt_w2w, dt_w2d, dt_ws, dt_wr5 = dt_carriers
    g_b1, g_b2w, g_b2d = g_outs
    W = enc_2d.shape[1]
    n_sb = enc_2d.shape[0] // 128
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_r = 1.0 / math.sqrt(float(BELIEF_RANK))

    pad_b = n_sb * 3 - orig_B
    gb1_s = g_b1.astype(jnp.float32) * inv_sqrt_r
    gb1_3 = (jnp.pad(gb1_s, ((0, pad_b), (0, 0), (0, 0))) if pad_b > 0 else gb1_s).reshape(
        n_sb, 3, 4, 37
    )
    db1_16 = jnp.concatenate(
        [
            jnp.pad(gb1_3[:, 0, :, :], ((0, 0), (0, 0), (0, 91))),
            jnp.pad(gb1_3[:, 1, :, :], ((0, 0), (0, 0), (39, 52))),
            jnp.pad(gb1_3[:, 2, :, :], ((0, 0), (0, 0), (78, 13))),
            jnp.zeros((n_sb, 4, 128), dtype=jnp.float32),
        ],
        axis=1,
    ).astype(jnp.bfloat16)

    gb2w_3 = (jnp.pad(g_b2w, ((0, pad_b), (0, 0), (0, 0))) if pad_b > 0 else g_b2w).reshape(
        n_sb, 3, 3, 34
    )
    gb2d_3 = (jnp.pad(g_b2d, ((0, pad_b), (0, 0), (0, 0))) if pad_b > 0 else g_b2d).reshape(
        n_sb, 3, 3, 34
    )
    gb2_6 = jnp.swapaxes(jnp.concatenate([gb2w_3, gb2d_3], axis=2), 1, 2)
    gb2_117 = jnp.pad(gb2_6, ((0, 0), (0, 0), (0, 0), (0, 5))).reshape(n_sb, 6, 3 * SEQ_LEN)
    db2_8 = jnp.pad(gb2_117, ((0, 0), (0, 2), (0, 11))).astype(jnp.bfloat16)

    g_zr = jnp.asarray(_BELIEF_G_ZR_NP, dtype=jnp.bfloat16)
    s_r5_t = jnp.asarray(_BELIEF_S_R5_T_NP, dtype=jnp.bfloat16)
    tile_mask = jnp.asarray(_BELIEF_TILE_MASK_NP, dtype=jnp.float32)

    denc_2d, dwt, dwb2, dws, dwr0, dwr1, dwr2 = _belief_sb_bwd_pallas(
        enc_2d,
        db1_16,
        db2_8,
        wt,
        wb2,
        ws,
        wr5[0],
        wr5[1],
        wr5[2],
        g_zr,
        s_r5_t,
        tile_mask,
        n_sb=n_sb,
        sb_tile=sb_tile,
        interpret=interpret,
    )
    d_enc_sb = denc_2d.reshape(n_sb, 128, W).astype(dt_enc.dtype)
    d_wr5_3d = jnp.stack([dwr0, dwr1, dwr2], axis=0)
    d_wr5 = (d_wr5_3d if wr5_is_3d else d_wr5_3d.reshape(3 * BELIEF_RANK, W)).astype(dt_wr5.dtype)
    return (
        d_enc_sb,
        dwt.astype(dt_wt.dtype),
        dwb2[0:3, :].astype(dt_w2w.dtype),
        dwb2[3:6, :].astype(dt_w2d.dtype),
        dws.astype(dt_ws.dtype),
        d_wr5,
    )


_belief_sb_proj_pallas_impl.defvjp(_belief_sb_proj_pallas_fwd, _belief_sb_proj_pallas_bwd)


def belief_heads_sb_proj_pallas(
    enc_sb: jax.Array,
    w_b1_tile: jax.Array,
    w_b2_wait: jax.Array,
    w_b2_danger: jax.Array,
    w_b1_seat: jax.Array,
    w_b1_red5: jax.Array,
    orig_B: int,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single-HBM-read fused BeliefHeads projections `[n_sb, 128, W] -> (b1_raw, b2w_raw, b2d_raw)`."""
    return _belief_sb_proj_pallas_impl(
        enc_sb,
        w_b1_tile,
        w_b2_wait,
        w_b2_danger,
        w_b1_seat,
        w_b1_red5,
        int(orig_B),
        bool(interpret),
        bool(w_b1_red5.ndim == 3),
    )
