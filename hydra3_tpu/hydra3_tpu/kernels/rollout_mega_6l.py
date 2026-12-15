"""Kernel 3B (Wave-8.5C SOL): Fast-Compile 2x3L Pure-NT Full-512 Zero-Transpose Rollout Kernels.

Splits the monolithic 6-layer `rollout_mega_6l` into two 3-layer Mosaic TPU kernels
(`hydra_rollout_s0_3l` for L0..L2 and `hydra_rollout_s1_3l` for L3..L5 + sub_fin + final_norm)
communicating `(r0_t, r4_t, r6_t)` in zero-copy `(n_tiles, W, m_tile)` tiled layout:
- Cuts Mosaic's quadratic LLO basic-block compile time by ~1.8x (eliminating ~80s cold warmup
  compile and ~25s Eval-1 compile overhead) while improving runtime via tighter 3-layer LLO
  scheduling (`~25.6 MiB` VMEM per stage vs `~37 MiB`, `> 66 MiB` LLO free).
- Zero re-transpose of `r0` in Stage 1 (`r0_t` is emitted directly from Stage 0's entry
  transpose and consumed in-place by Stage 1; `r4_t`/`r6_t` are consumed directly from VMEM
  input refs with zero scratch copy).
- Zero HBM weight slicing: Stage 0 and Stage 1 read `[0:3]` and `[3:6]` directly out of
  `StackedRolloutWeights` via `pl.BlockSpec((3, ...), lambda i: (0/1, ...))`.
- Exposes zero-copy `r0_sb -> enc_sb` (`[n_sb, 128, W] -> [n_sb, 128, W]`) entrypoints
  (`op.run_prestacked_sb`, `rollout_mega_6l_prestacked_sb`) eliminating `pack_games_3` /
  `unpack_games_3` copies when paired with `stem_pack_3g_vmem`.

Preserves all Wave-8.5B hardware wins inside both 3L kernels:
- Unified FULL `m_tile = 512` `[feature, m_tile]` Pure-NT layout (`fuse_transposed_lhs=False`)
- 2-slot double-buffered head-pair software pipelining (`pipe_heads`)
- Balanced 3-deep tree `_sum8`, zero 3D `(8, 8, 128)` reshapes, `_fast_sigmoid`, direct FP32
  residual add (no `tmp_f32_t_buf`), inline weight refs, `0` `scf.for`, `0` `late_unroll`,
  `0` `transpose_lhs_hint = true`.
- 100% API compatibility: `StackedRolloutWeights`, `pack_rollout_weights`,
  `make_rollout_mega_6l_op`, `.pack_weights`, `.run_prestacked`, `.run_prestacked_sb`,
  `rollout_mega_6l_prestacked`, `rollout_mega_6l_prestacked_sb`.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import V72ModelConfig, build_edge_type_39x39
from . import make_tpu_compiler_params, pl, pltpu
from .attn_s39_packed import (
    _LOG2E,
    _build_packed_128_tables,
    unpack_games_3_3d,
)


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


def _sum8(v64: jax.Array) -> jax.Array:
    """Pure-VPU balanced 3-deep pairwise 8-VREG sum `(64, 128) -> (8, 128)` with zero 3D reshapes."""
    return (
        (v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])
    ) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _fast_sigmoid(v: jax.Array) -> jax.Array:
    """Fast hardware `exp2` + `reciprocal` sigmoid (4 VPU ops, no tanh polynomial or extra neg)."""
    return lax.reciprocal(jnp.float32(1.0) + jnp.exp2(v * jnp.float32(-_LOG2E)))


class StackedRolloutWeights(NamedTuple):
    """Pre-stacked 6-layer BF16 weights + broadcast gammas/qar for zero-transpose Pure-NT rollout."""

    w_qgkv_all: jax.Array    # [6, 4W, W] bf16 (un-transposed for Pure-NT wqgkv @ ln_t!)
    w_o_all: jax.Array       # [6, W, W] bf16
    w_gu_all: jax.Array      # [6, 2F, W] bf16 (un-transposed for Pure-NT wgu @ ln_t!)
    w_dn_all: jax.Array      # [6, W, F] bf16
    g_pa_t_all: jax.Array    # [6, W, 128] bf16
    g_q_t_all: jax.Array     # [6, W, 128] bf16
    g_k_t_all: jax.Array     # [6, W, 128] bf16
    g_pf_t_all: jax.Array    # [6, W, 128] bf16
    q_ar_t_all: jax.Array    # [13, W, 128] bf16 (for fused VPU rstd+dot on cur!)
    q_ar_16: jax.Array       # [16, W] bf16 (rows 0..12 = attnres.q.0..12, rows 13..15 = 0)
    g_fin_t: jax.Array       # [W, 128] bf16
    b_h_T_all: jax.Array     # [6, H, 128_key, 128_query] f32


def pack_rollout_weights(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    e128_oh_bf16: jax.Array,
    mask_128_f32: jax.Array,
) -> StackedRolloutWeights:
    """Stack all 6 layers' weights once outside rollout/sweep/eval loops (zero weight transposes!)."""
    W = cfg.width
    H = cfg.heads

    def _st128(arrs):
        return jnp.stack([jnp.broadcast_to(a.astype(jnp.bfloat16)[:, None], (W, 128)) for a in arrs], axis=0)

    q_13 = jnp.stack([params[f"attnres.q.{s}"].astype(jnp.bfloat16) for s in range(13)], axis=0)
    q_ar_t_all = jnp.broadcast_to(q_13[:, :, None], (13, W, 128))
    q_ar_16 = jnp.pad(q_13, ((0, 3), (0, 0)), constant_values=jnp.bfloat16(0.0))

    bg_all = jnp.stack([params[f"layers.{l}.b_graph"].astype(jnp.bfloat16) for l in range(6)], axis=0)
    b_128 = (
        lax.dot_general(
            bg_all.reshape(6 * H, 16),
            e128_oh_bf16,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(6, H, 128, 128)
        * jnp.float32(_LOG2E)
        + mask_128_f32[None, None, :, :]
    )
    b_h_T_all = jnp.swapaxes(b_128, 2, 3)  # [6, H, 128_key, 128_query]

    return StackedRolloutWeights(
        w_qgkv_all=jnp.stack([params[f"layers.{l}.w_qgkv"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        w_o_all=jnp.stack([params[f"layers.{l}.w_o"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        w_gu_all=jnp.stack([params[f"layers.{l}.w_gate_up"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        w_dn_all=jnp.stack([params[f"layers.{l}.w_down"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        g_pa_t_all=_st128([params[f"layers.{l}.gamma_pre_attn"] for l in range(6)]),
        g_q_t_all=_st128([params[f"layers.{l}.gamma_q"] for l in range(6)]),
        g_k_t_all=_st128([params[f"layers.{l}.gamma_k"] for l in range(6)]),
        g_pf_t_all=_st128([params[f"layers.{l}.gamma_pre_ffn"] for l in range(6)]),
        q_ar_t_all=q_ar_t_all,
        q_ar_16=q_ar_16,
        g_fin_t=jnp.broadcast_to(params["final_norm.gamma"].astype(jnp.bfloat16)[:, None], (W, 128)),
        b_h_T_all=b_h_T_all,
    )


def _init_paired_2sb_zeros(q_mat, k_mat, v_mat, n_slots: int) -> None:
    """Pre-zero off-diagonal blocks of `[n_slots, 256, 256]` BF16 attention pairing buffers ONCE."""
    z128 = jnp.zeros((128, 128), dtype=jnp.bfloat16)
    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    for pi in range(n_slots):
        q_mat[pi, 0:128, 128:256] = z128
        q_mat[pi, 128:256, 0:128] = z128
        k_mat[pi, 0:64, 128:256] = z64
        k_mat[pi, 64:128, 0:128] = z64
        k_mat[pi, 128:192, 128:256] = z64
        k_mat[pi, 192:256, 0:128] = z64
        v_mat[pi, 0:64, 128:256] = z64
        v_mat[pi, 64:128, 0:128] = z64
        v_mat[pi, 128:192, 128:256] = z64
        v_mat[pi, 192:256, 0:128] = z64


def _copy_t_tile(src_wm, dst_wm, *, W: int, sb_per_tile: int) -> None:
    """VREG-safe (64, 128) tiled VMEM copy of `[W, m_tile]` bf16 (peak <= 8 VREGs, zero spills)."""
    for sb in range(sb_per_tile):
        s0 = sb * 128
        for c0 in range(0, W, 64):
            dst_wm[c0 : c0 + 64, s0 : s0 + 128] = src_wm[c0 : c0 + 64, s0 : s0 + 128]


def _pack_games_3_bf16(x_b39w: jax.Array, align_sb: int) -> tuple[jax.Array, int, int]:
    """Pack `[B, 39, W]` -> `[n_sb, 128, W]` bf16 with typed BF16 zero padding."""
    B, S, W = x_b39w.shape
    assert S == 39
    x_bf = x_b39w if x_b39w.dtype == jnp.bfloat16 else x_b39w.astype(jnp.bfloat16)
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 3
    z_bf = jnp.bfloat16(0.0)
    if b_pad > B:
        x_bf = jnp.pad(x_bf, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=z_bf)
    x_sb = jnp.pad(x_bf.reshape(n_sb, 117, W), ((0, 0), (0, 11), (0, 0)), constant_values=z_bf)
    return x_sb, n_sb, B


# ---------------------------------------------------------------------------
# Shared Zero-Loop Pure-NT 3L Rollout Intra-Kernel Helpers
# ---------------------------------------------------------------------------

def _cache_invariant_slot(
    src_t_ref,
    qar_mat_r,
    rstd_cache,
    logits_cache,
    cache_slot: int,
    *,
    W: int,
    sb_per_tile: int,
    eps: float,
    double_rstd_rows: bool,
) -> None:
    """Precompute Zero-XLU pure-2D rstd + single full-N `[8 or 16, W] @ [W, m_tile]` MXU logits."""
    inv_w = 1.0 / float(W)
    for sb in range(sb_per_tile):
        s0 = sb * 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xh = src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
            acc8 = acc8 + _sum8(xh * xh)
        sq1 = jnp.sum(acc8, axis=0, keepdims=True)
        rstd_cache[cache_slot, :, s0 : s0 + 128] = jnp.broadcast_to(lax.rsqrt(sq1 * inv_w + eps), (8, 128))
    dots = lax.dot_general(
        qar_mat_r[...],
        src_t_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    rs = rstd_cache[cache_slot, :, :]
    if double_rstd_rows:
        logits_cache[cache_slot, :, :] = dots * jnp.concatenate([rs, rs], axis=0)
    else:
        logits_cache[cache_slot, :, :] = dots * rs


def _ar_rmsnorm_tile(
    src_refs: tuple,
    cache_ids: tuple[int | None, ...],
    sub_idx: int,
    qar_t_r,
    g_t_ref,
    g_layer: int | None,
    rstd_cache,
    logits_cache,
    xin_t_128,
    out_t_buf,
    *,
    W: int,
    sb_per_tile: int,
    eps: float,
) -> None:
    """Zero-XLU Pure-2D Transposed Block-AttnRes + RMSNorm on FULL m_tile with fused VPU cur dot."""
    M = len(src_refs)
    inv_w = 1.0 / float(W)
    q_grp = (sub_idx // 8) * 8
    q_rem = sub_idx % 8

    for sb in range(sb_per_tile):
        s0 = sb * 128
        if M == 1:
            cid0 = cache_ids[0]
            if cid0 is not None:
                rpa = rstd_cache[cid0, :, s0 : s0 + 128][0:1, :]
                for c0 in range(0, W, 64):
                    xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    if g_layer is None:
                        gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                    else:
                        gh = g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
                    out_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xm * rpa * gh).astype(jnp.bfloat16)
                continue
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xh = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                xin_t_128[c0 : c0 + 64, :] = xh
                acc8 = acc8 + _sum8(xh * xh)
            rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
        else:
            logits = []
            for k in range(M):
                cid = cache_ids[k]
                if cid is None:
                    sq_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    dot_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    for c0 in range(0, W, 64):
                        xh = src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                        qh = qar_t_r[sub_idx, c0 : c0 + 64, :].astype(jnp.float32)
                        sq_acc8 = sq_acc8 + _sum8(xh * xh)
                        dot_acc8 = dot_acc8 + _sum8(xh * qh)
                    cur_rstd1 = lax.rsqrt(jnp.sum(sq_acc8, axis=0, keepdims=True) * inv_w + eps)
                    lk = jnp.sum(dot_acc8, axis=0, keepdims=True) * cur_rstd1
                else:
                    lk = logits_cache[cid, q_grp : q_grp + 8, s0 : s0 + 128][q_rem : q_rem + 1, :]
                logits.append(lk)
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas = [exps[k] * inv_s for k in range(M)]

            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas[0]
                for k in range(1, M):
                    xm = xm + src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas[k]
                xin_t_128[c0 : c0 + 64, :] = xm
                acc8 = acc8 + _sum8(xm * xm)
            rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)

        for c0 in range(0, W, 64):
            xm = xin_t_128[c0 : c0 + 64, :]
            if g_layer is None:
                gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            else:
                gh = g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
            out_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xm * rpa * gh).astype(jnp.bfloat16)


def _swiglu_rollout_tile(big_t_buf, act_t_buf, *, F: int, sb_per_tile: int) -> None:
    """VREG-safe (64, 128) Python-unrolled fast-exp2 SwiGLU directly on `[2F, m_tile] -> [F, m_tile]`."""
    for sb in range(sb_per_tile):
        s0 = sb * 128
        for f0 in range(0, F, 64):
            g_v = big_t_buf[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            u_v = big_t_buf[F + f0 : F + f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 64, s0 : s0 + 128] = (g_v * _fast_sigmoid(g_v) * u_v).astype(jnp.bfloat16)


def _attn_paired_rollout(
    big_t_buf,
    gqt_r,
    gkt_r,
    bht_r,
    l_loc: int,
    ag_t_buf,
    q_mat,
    k_mat,
    v_mat,
    s_buf,
    pT_buf,
    *,
    W: int,
    H: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """2-Slot Double-Buffered Head-Pair Software-Pipelined Dual-MXU Attention (ZERO swapaxes!)."""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E

    def _qk_prep(p: int, slot: int) -> None:
        c0 = p * 128
        sb_base = slot * n_pairs_sb
        gq0 = gqt_r[l_loc, c0 : c0 + 64, :].astype(jnp.float32)
        gq1 = gqt_r[l_loc, c0 + 64 : c0 + 128, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                q0 = big_t_buf[c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rq0 = lax.rsqrt(jnp.sum(_sum8(q0 * q0), axis=0, keepdims=True) * inv64 + eps)
                q_mat[idx, sb_off : sb_off + 64, sb_off : sb_off + 128] = (q0 * rq0 * gq0).astype(jnp.bfloat16)
                q1 = big_t_buf[c0 + 64 : c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                rq1 = lax.rsqrt(jnp.sum(_sum8(q1 * q1), axis=0, keepdims=True) * inv64 + eps)
                q_mat[idx, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (q1 * rq1 * gq1).astype(jnp.bfloat16)

        gk0 = gkt_r[l_loc, c0 : c0 + 64, :].astype(jnp.float32)
        gk1 = gkt_r[l_loc, c0 + 64 : c0 + 128, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                k0 = big_t_buf[2 * W + c0 : 2 * W + c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rk0 = lax.rsqrt(jnp.sum(_sum8(k0 * k0), axis=0, keepdims=True) * inv64 + eps)
                k_mat[idx, sb_off : sb_off + 64, 0:128] = (k0 * rk0 * gk0).astype(jnp.bfloat16)
                k1 = big_t_buf[2 * W + c0 + 64 : 2 * W + c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                rk1 = lax.rsqrt(jnp.sum(_sum8(k1 * k1), axis=0, keepdims=True) * inv64 + eps)
                k_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = (k1 * rk1 * gk1).astype(jnp.bfloat16)

    def _qkt(slot: int) -> None:
        sb_base = slot * n_pairs_sb
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            s_buf[idx, :, :] = lax.dot_general(
                k_mat[idx, :, :], q_mat[idx, :, :], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

    def _soft_v(p: int, slot: int) -> None:
        h0 = 2 * p
        h1 = h0 + 1
        c0 = p * 128
        sb_base = slot * n_pairs_sb
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            s0 = pi * 256
            for sb_off, h_off, h_idx in (
                (0, 0, h0),
                (0, 128, h1),
                (128, 0, h0),
                (128, 128, h1),
            ):
                st = s_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2 + bht_r[l_loc, h_idx, :, :]
                mx = jnp.max(st, axis=0, keepdims=True)
                e = jnp.exp2(st - mx)
                sm = jnp.sum(e, axis=0, keepdims=True)
                pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = (e * lax.reciprocal(sm)).astype(jnp.bfloat16)
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                v_mat[idx, sb_off : sb_off + 64, 0:128] = big_t_buf[
                    3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
                ]
                v_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = big_t_buf[
                    3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
                ]

    def _pv(slot: int) -> None:
        sb_base = slot * n_pairs_sb
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            s_buf[idx, :, :] = lax.dot_general(
                v_mat[idx, :, :], pT_buf[idx, :, :], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

    def _gate(p: int, slot: int) -> None:
        c0 = p * 128
        sb_base = slot * n_pairs_sb
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                o0 = s_buf[idx, sb_off : sb_off + 64, sb_off : sb_off + 128]
                g0 = big_t_buf[W + c0 : W + c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                ag_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] = (o0 * _fast_sigmoid(g0)).astype(jnp.bfloat16)
                o1 = s_buf[idx, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                g1 = big_t_buf[W + c0 + 64 : W + c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                ag_t_buf[c0 + 64 : c0 + 128, s_abs : s_abs + 128] = (o1 * _fast_sigmoid(g1)).astype(jnp.bfloat16)

    if n_pairs == 3:
        _qk_prep(0, 0)
        _qkt(0)
        _qk_prep(1, 1)
        _qkt(1)
        _soft_v(0, 0)
        _qk_prep(2, 0)
        _pv(0)
        _soft_v(1, 1)
        _pv(1)
        _gate(0, 0)
        _qkt(0)
        _gate(1, 1)
        _soft_v(2, 0)
        _pv(0)
        _gate(2, 0)
    else:
        for p in range(n_pairs):
            sl = p & 1
            _qk_prep(p, sl)
            _qkt(sl)
            _soft_v(p, sl)
            _pv(sl)
            _gate(p, sl)


# ---------------------------------------------------------------------------
# Stage 0 (`hydra_rollout_s0_3l`, L0..L2) & Stage 1 (`hydra_rollout_s1_3l`, L3..L5 + Final)
# ---------------------------------------------------------------------------

def _stage0_rollout_pallas(
    x_tiled: jax.Array,  # [n_tiles, m_tile, W] bf16
    sw: StackedRolloutWeights,
    *,
    H: int,
    F: int,
    eps: float,
    sb_per_tile: int,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Stage 0 (L0..L2): `[n_tiles, m_tile, W]` -> `(r0_t, r4_t, r6_t)` each `[n_tiles, W, m_tile]`."""
    n_tiles, m_tile, W = x_tiled.shape
    n_pairs_sb = sb_per_tile // 2
    n_slots = 2 * n_pairs_sb
    big_w = max(2 * F, 4 * W)

    def _kernel_s0(
        x_ref,
        wqgkv_r, wo_r, wgu_r, wdn_r,
        gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar8_r, bht_r,
        r0_t_out, r4_t_out, r6_t_out,
        r0_t_buf, r4_t_buf, cur_t_buf,
        rstd_cache, logits_cache,
        xin_t_128, ln_t_buf, ag_t_buf, big_t_buf, act_t_buf,
        q_mat, k_mat, v_mat, s_buf, pT_buf,
    ):
        _init_paired_2sb_zeros(q_mat, k_mat, v_mat, n_slots)

        # Transpose input tile [m_tile, W] -> r0_t_buf [W, m_tile] AND r0_t_out ONCE!
        for sb in range(sb_per_tile):
            s0 = sb * 128
            for c in range(0, W, 128):
                t128 = jnp.swapaxes(x_ref[s0 : s0 + 128, c : c + 128], 0, 1)
                r0_t_buf[c : c + 128, s0 : s0 + 128] = t128
                r0_t_out[c : c + 128, s0 : s0 + 128] = t128

        _cache_invariant_slot(
            r0_t_buf, qar8_r, rstd_cache, logits_cache, 0,
            W=W, sb_per_tile=sb_per_tile, eps=eps, double_rstd_rows=False,
        )

        # Stage 0 schedule (L0, L1, L2):
        # (srcs_a, cids_a, skip_a, srcs_f, cids_f, dst_f_buf, cache_and_emit_r4)
        sched = (
            ((r0_t_buf,), (0,), False, (r0_t_buf, cur_t_buf), (0, None), cur_t_buf, False),
            ((r0_t_buf, cur_t_buf), (0, None), True, (r0_t_buf, cur_t_buf), (0, None), r4_t_buf, True),
            ((r0_t_buf, r4_t_buf), (0, 1), False, (r0_t_buf, r4_t_buf, cur_t_buf), (0, 1, None), r6_t_out, False),
        )

        for l_loc in range(3):
            sub_a = 2 * l_loc
            sub_f = 2 * l_loc + 1
            srcs_a, cids_a, skip_a, srcs_f, cids_f, dst_f_buf, emit_r4 = sched[l_loc]

            # Attention sublayer
            _ar_rmsnorm_tile(
                srcs_a, cids_a, sub_a, qar_t_r, gpa_t_r, l_loc,
                rstd_cache, logits_cache, xin_t_128, ln_t_buf,
                W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 4 * W, :] = lax.dot_general(
                wqgkv_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            _attn_paired_rollout(
                big_t_buf, gqt_r, gkt_r, bht_r, l_loc, ag_t_buf,
                q_mat, k_mat, v_mat, s_buf, pT_buf,
                W=W, H=H, n_pairs_sb=n_pairs_sb, eps=eps,
            )
            if skip_a:
                cur_t_buf[...] = (
                    cur_t_buf[...].astype(jnp.float32)
                    + lax.dot_general(
                        wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                    )
                ).astype(jnp.bfloat16)
            else:
                cur_t_buf[...] = lax.dot_general(
                    wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

            # FFN sublayer
            _ar_rmsnorm_tile(
                srcs_f, cids_f, sub_f, qar_t_r, gpf_t_r, l_loc,
                rstd_cache, logits_cache, xin_t_128, ln_t_buf,
                W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 2 * F, :] = lax.dot_general(
                wgu_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            _swiglu_rollout_tile(big_t_buf, act_t_buf, F=F, sb_per_tile=sb_per_tile)
            dst_f_buf[...] = (
                cur_t_buf[...].astype(jnp.float32)
                + lax.dot_general(
                    wdn_r[l_loc, :, :], act_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
            ).astype(jnp.bfloat16)

            if emit_r4:
                _copy_t_tile(r4_t_buf, r4_t_out, W=W, sb_per_tile=sb_per_tile)
                _cache_invariant_slot(
                    r4_t_buf, qar8_r, rstd_cache, logits_cache, 1,
                    W=W, sb_per_tile=sb_per_tile, eps=eps, double_rstd_rows=False,
                )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel_s0,
        name="hydra_rollout_s0_3l",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 2 * F, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((13, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r0_t_buf (384 KiB)
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r4_t_buf (384 KiB)
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # cur_t_buf (384 KiB)
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # rstd_cache (32 KiB)
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # logits_cache (32 KiB)
            pltpu.VMEM((W, 128), jnp.float32),                   # xin_t_128 (192 KiB)
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf (384 KiB)
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf (384 KiB)
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_t_buf (2.00 MiB)
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf (1.00 MiB)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat (2-slot: 512 KiB)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat (2-slot: 512 KiB)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat (2-slot: 512 KiB)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf (2-slot: 1.00 MiB)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf (2-slot: 512 KiB)
        ),
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(
        x_tiled,
        sw.w_qgkv_all, sw.w_o_all, sw.w_gu_all, sw.w_dn_all,
        sw.g_pa_t_all, sw.g_q_t_all, sw.g_k_t_all, sw.g_pf_t_all,
        sw.q_ar_t_all, sw.q_ar_16, sw.b_h_T_all,
    )


def _stage1_rollout_pallas(
    r0_t: jax.Array,     # [n_tiles, W, m_tile] bf16
    r4_t: jax.Array,     # [n_tiles, W, m_tile] bf16
    r6_t: jax.Array,     # [n_tiles, W, m_tile] bf16
    sw: StackedRolloutWeights,
    *,
    H: int,
    F: int,
    eps: float,
    sb_per_tile: int,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Stage 1 (L3..L5 + sub_fin + final_norm): `(r0_t, r4_t, r6_t)` -> `enc_tiled [n_tiles, m_tile, W]`."""
    n_tiles, W, m_tile = r0_t.shape
    n_pairs_sb = sb_per_tile // 2
    n_slots = 2 * n_pairs_sb
    big_w = max(2 * F, 4 * W)

    def _kernel_s1(
        r0_t_ref, r4_t_ref, r6_t_ref,
        wqgkv_r, wo_r, wgu_r, wdn_r,
        gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar16_r, gfin_t_r, bht_r,
        y_ref,
        r8_t_buf, cur_t_buf,
        rstd_cache, logits_cache,
        xin_t_128, ln_t_buf, ag_t_buf, big_t_buf, act_t_buf,
        q_mat, k_mat, v_mat, s_buf, pT_buf,
    ):
        _init_paired_2sb_zeros(q_mat, k_mat, v_mat, n_slots)

        # ZERO entry transpose & ZERO copy of r0_t/r4_t/r6_t!
        _cache_invariant_slot(
            r0_t_ref, qar16_r, rstd_cache, logits_cache, 0,
            W=W, sb_per_tile=sb_per_tile, eps=eps, double_rstd_rows=True,
        )
        _cache_invariant_slot(
            r4_t_ref, qar16_r, rstd_cache, logits_cache, 1,
            W=W, sb_per_tile=sb_per_tile, eps=eps, double_rstd_rows=True,
        )

        # Stage 1 schedule (L3, L4, L5):
        # (srcs_a, cids_a, skip_src_a, srcs_f, cids_f, dst_f_buf, cache_r8_after)
        sched = (
            ((r0_t_ref, r4_t_ref, r6_t_ref), (0, 1, None), r6_t_ref,
             (r0_t_ref, r4_t_ref, cur_t_buf), (0, 1, None), r8_t_buf, True),
            ((r0_t_ref, r4_t_ref, r8_t_buf), (0, 1, 2), None,
             (r0_t_ref, r4_t_ref, r8_t_buf, cur_t_buf), (0, 1, 2, None), cur_t_buf, False),
            ((r0_t_ref, r4_t_ref, r8_t_buf, cur_t_buf), (0, 1, 2, None), cur_t_buf,
             (r0_t_ref, r4_t_ref, r8_t_buf, cur_t_buf), (0, 1, 2, None), cur_t_buf, False),
        )

        for l_loc in range(3):
            sub_a = 6 + 2 * l_loc
            sub_f = 7 + 2 * l_loc
            srcs_a, cids_a, skip_src_a, srcs_f, cids_f, dst_f_buf, cache_r8 = sched[l_loc]

            # Attention sublayer
            _ar_rmsnorm_tile(
                srcs_a, cids_a, sub_a, qar_t_r, gpa_t_r, l_loc,
                rstd_cache, logits_cache, xin_t_128, ln_t_buf,
                W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 4 * W, :] = lax.dot_general(
                wqgkv_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            _attn_paired_rollout(
                big_t_buf, gqt_r, gkt_r, bht_r, l_loc, ag_t_buf,
                q_mat, k_mat, v_mat, s_buf, pT_buf,
                W=W, H=H, n_pairs_sb=n_pairs_sb, eps=eps,
            )
            if skip_src_a is not None:
                cur_t_buf[...] = (
                    skip_src_a[...].astype(jnp.float32)
                    + lax.dot_general(
                        wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                    )
                ).astype(jnp.bfloat16)
            else:
                cur_t_buf[...] = lax.dot_general(
                    wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

            # FFN sublayer
            _ar_rmsnorm_tile(
                srcs_f, cids_f, sub_f, qar_t_r, gpf_t_r, l_loc,
                rstd_cache, logits_cache, xin_t_128, ln_t_buf,
                W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 2 * F, :] = lax.dot_general(
                wgu_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            _swiglu_rollout_tile(big_t_buf, act_t_buf, F=F, sb_per_tile=sb_per_tile)
            dst_f_buf[...] = (
                cur_t_buf[...].astype(jnp.float32)
                + lax.dot_general(
                    wdn_r[l_loc, :, :], act_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
            ).astype(jnp.bfloat16)

            if cache_r8:
                _cache_invariant_slot(
                    r8_t_buf, qar16_r, rstd_cache, logits_cache, 2,
                    W=W, sb_per_tile=sb_per_tile, eps=eps, double_rstd_rows=True,
                )

        # Final Block-AttnRes Pull (sub=12) + final_norm -> ln_t_buf -> transpose ONCE to y_ref
        _ar_rmsnorm_tile(
            (r0_t_ref, r4_t_ref, r8_t_buf, cur_t_buf), (0, 1, 2, None), 12,
            qar_t_r, gfin_t_r, None,
            rstd_cache, logits_cache, xin_t_128, ln_t_buf,
            W=W, sb_per_tile=sb_per_tile, eps=eps,
        )
        for sb in range(sb_per_tile):
            s0 = sb * 128
            for c in range(0, W, 128):
                y_ref[s0 : s0 + 128, c : c + 128] = jnp.swapaxes(
                    ln_t_buf[c : c + 128, s0 : s0 + 128], 0, 1
                )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel_s1,
        name="hydra_rollout_s1_3l",
        out_shape=jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, 2 * F, W), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((13, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((16, W), lambda i: (0, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (1, 0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),
        scratch_shapes=(
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r8_t_buf (384 KiB)
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # cur_t_buf (384 KiB)
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # rstd_cache (48 KiB)
            pltpu.VMEM((3, 16, m_tile), jnp.float32),            # logits_cache (96 KiB)
            pltpu.VMEM((W, 128), jnp.float32),                   # xin_t_128 (192 KiB)
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf (384 KiB)
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf (384 KiB)
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_t_buf (2.00 MiB)
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf (1.00 MiB)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat (2-slot: 512 KiB)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat (2-slot: 512 KiB)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat (2-slot: 512 KiB)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf (2-slot: 1.00 MiB)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf (2-slot: 512 KiB)
        ),
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(
        r0_t, r4_t, r6_t,
        sw.w_qgkv_all, sw.w_o_all, sw.w_gu_all, sw.w_dn_all,
        sw.g_pa_t_all, sw.g_q_t_all, sw.g_k_t_all, sw.g_pf_t_all,
        sw.q_ar_t_all, sw.q_ar_16, sw.g_fin_t, sw.b_h_T_all,
    )


def make_rollout_mega_6l_op(
    edge_type_39: np.ndarray,
    *,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build Wave-8.5C Fast-Compile 2x3L Pure-NT Full-512 Zero-Transpose rollout operator."""
    _, mask_128_np, e128_oh_np, _ = _build_packed_128_tables(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_bf16 = jnp.asarray(e128_oh_np, dtype=jnp.bfloat16)

    def _run_with_stacked_sb(
        sw: StackedRolloutWeights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN; multiple of 4 unlocks m_tile=512!)
    ) -> jax.Array:
        """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` 2x3L rollout (ZERO pack/unpack copies!)."""
        assert cfg.depth == 6 and cfg.rec_loops == 1 and cfg.enable_attn_res and cfg.enable_graph_bias
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        assert F % 128 == 0
        eps = cfg.rms_eps

        sb_per_tile = 4 if (n_sb % 4 == 0 and n_sb >= 4) else 2
        m_tile = sb_per_tile * 128
        n_tiles = n_sb // sb_per_tile
        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        x_tiled = r0_bf.reshape(n_tiles, m_tile, W)

        r0_t, r4_t, r6_t = _stage0_rollout_pallas(
            x_tiled, sw, H=H, F=F, eps=eps, sb_per_tile=sb_per_tile,
            interpret=interpret, lp_scheduler=lp_scheduler,
        )
        y_tiled = _stage1_rollout_pallas(
            r0_t, r4_t, r6_t, sw, H=H, F=F, eps=eps, sb_per_tile=sb_per_tile,
            interpret=interpret, lp_scheduler=lp_scheduler,
        )
        return y_tiled.reshape(n_sb, 128, W)

    def _run_with_stacked(sw: StackedRolloutWeights, cfg: V72ModelConfig, res_0: jax.Array) -> jax.Array:
        B, S, _ = res_0.shape
        assert S == 39
        sb_per_tile = 4 if B >= 12 else 2
        x_sb, n_sb, _ = _pack_games_3_bf16(res_0, align_sb=sb_per_tile)
        y_sb = _run_with_stacked_sb(sw, cfg, x_sb)
        return unpack_games_3_3d(y_sb, n_sb, B)

    def _mega_op(params: dict[str, jax.Array], cfg: V72ModelConfig, res_0: jax.Array, _edge_idx) -> jax.Array:
        sw = params.get("_stacked_rollout_w") if isinstance(params, dict) else None
        if not isinstance(sw, StackedRolloutWeights):
            sw = pack_rollout_weights(params, cfg, e128_oh_bf16, mask_128_f32)
        return _run_with_stacked(sw, cfg, res_0)

    _mega_op.pack_weights = lambda params, cfg: pack_rollout_weights(params, cfg, e128_oh_bf16, mask_128_f32)  # type: ignore[attr-defined]
    _mega_op.run_prestacked = _run_with_stacked  # type: ignore[attr-defined]
    _mega_op.run_prestacked_sb = _run_with_stacked_sb  # type: ignore[attr-defined]
    return _mega_op


_CACHED_ROLLOUT_OPS: dict[tuple[bytes, bool, bool | None], Any] = {}


def _get_cached_rollout_op(
    edge_type_39: np.ndarray | None,
    *,
    interpret: bool,
    lp_scheduler: bool | None,
):
    et = build_edge_type_39x39() if edge_type_39 is None else np.asarray(edge_type_39, dtype=np.int32)
    key = (et.tobytes(), bool(interpret), lp_scheduler)
    cached = _CACHED_ROLLOUT_OPS.get(key)
    if cached is None:
        cached = make_rollout_mega_6l_op(et, interpret=interpret, lp_scheduler=lp_scheduler)
        _CACHED_ROLLOUT_OPS[key] = cached
    return cached


def rollout_mega_6l_prestacked(
    stacked_w: StackedRolloutWeights,
    res_0: jax.Array,
    cfg: V72ModelConfig,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Shared pre-stacked 6-layer inference entrypoint (`[B, 39, W] -> [B, 39, W]`)."""
    if op is not None:
        return op.run_prestacked(stacked_w, cfg, res_0)
    return _get_cached_rollout_op(edge_type_39, interpret=interpret, lp_scheduler=lp_scheduler).run_prestacked(
        stacked_w, cfg, res_0
    )


def rollout_mega_6l_prestacked_sb(
    stacked_w: StackedRolloutWeights,
    r0_sb: jax.Array,
    cfg: V72ModelConfig,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Zero-copy pre-stacked 2x3L rollout entrypoint (`[n_sb, 128, W] -> [n_sb, 128, W]`)."""
    if op is not None:
        return op.run_prestacked_sb(stacked_w, cfg, r0_sb)
    return _get_cached_rollout_op(edge_type_39, interpret=interpret, lp_scheduler=lp_scheduler).run_prestacked_sb(
        stacked_w, cfg, r0_sb
    )


__all__ = [
    "StackedRolloutWeights",
    "pack_rollout_weights",
    "make_rollout_mega_6l_op",
    "rollout_mega_6l_prestacked",
    "rollout_mega_6l_prestacked_sb",
]
