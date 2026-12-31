"""Shared cohort/VPU helpers, ValueHead weight packing, and fused ValueHead epilogue."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import HL_GAUSS_BINS, V72ModelConfig
from hydra3_tpu.kernels.attn_s39_packed import _LOG2E


def estimate_mini_rollout_vmem_mib(
    *,
    W: int = 256,
    F: int = 512,
    H: int = 4,
    stage_depth: int = 6,
    is_last: bool = True,
    is_s0: bool = True,
    sb_c: int = 8,
    dual: bool = True,
    with_vh: bool = False,
) -> dict[str, float]:
    """Exact byte-accurate explicit VMEM budget (MiB) for `rollout_mini_noar` kernels.

    Verified `5m_clean` (`W=256, F=512, H=4, D=6, 1x6L`, 1-pair attention scratch) budgets:
    - Dual-1024 (`sb_c=8, m_c=1024, m_tile=2048`): `30.44 MiB` (`w=11.31, scr=15.12, io2x=4.00`)
    - Dual-1024 + PMA-4 (`with_vh=True`): `28.70 MiB` (`w=11.33, scr=15.12, io2x=2.25`)
    - Dual-512  (`sb_c=4, m_c=512,  m_tile=1024`): `20.88 MiB` (`w=11.31, scr=7.56,  io2x=2.00`)
    Verified `fast12m` (`W=384, F=1024, H=6, D=6, 1x6L`, all-3-pair `n_slots=6` lockstep) budgets:
    - Dual-512 (`sb_c=4, with_vh=False`): `46.84 MiB` (`w=26.53, scr=17.31, io2x=3.00`, `<< 92 MiB`)
    - Dual-512 + PMA-4 (`with_vh=True`):  `45.55 MiB` (`w=26.55, scr=17.31, io2x=1.69`, `<< 92 MiB`)
    """
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_coh = 2 if dual else 1
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_attn_slots = (n_pairs * n_pairs_sb) if (dual and n_pairs == 3) else n_pairs_sb
    big_w = max(2 * F, 4 * W)
    mib = float(1024 * 1024)
    use_vh = bool(is_last and with_vh)

    w_per_l = (4 * W * W + W * W + 2 * F * W + W * F + 4 * W * 128) * 2 + H * 128 * 128 * 4
    w_bytes = (
        stage_depth * w_per_l + (W * 128 * 2 if is_last else 0) + (32 * W * 2 if use_vh else 0)
    )
    # Per-cohort scratch: h_t, ln_t, ag_t, big_t, act_t (bf16), rpa_buf (2,8,m_c f32),
    # attention scratch (n_attn_slots of q/k/v/pT bf16 + s_buf f32)
    scr_per_coh = (
        (3 * W * m_c + big_w * m_c + F * m_c) * 2
        + 2 * 8 * m_c * 4
        + n_attn_slots * 256 * 256 * (4 * 2 + 4)
    )
    scr_bytes = n_coh * scr_per_coh
    io_in = (m_tile * W * 2) if is_s0 else (n_coh * W * m_c * 2)
    if use_vh:
        io_out = n_coh * n_pairs_sb * 32 * W * 2
    elif is_last:
        io_out = m_tile * W * 2
    else:
        io_out = n_coh * W * m_c * 2
    io_2x_bytes = 2 * (io_in + io_out)
    total = w_bytes + scr_bytes + io_2x_bytes
    return {
        "weights_mib": w_bytes / mib,
        "scratch_mib": scr_bytes / mib,
        "io_2x_mib": io_2x_bytes / mib,
        "total_mib": total / mib,
    }


def _sum8(v64: jax.Array) -> jax.Array:
    """Pure-VPU balanced 3-deep pairwise 8-VREG sum `(64, 128) -> (8, 128)` with zero 3D reshapes."""
    return ((v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _max8(v64: jax.Array) -> jax.Array:
    """Pure-VPU balanced 3-deep pairwise 8-VREG max `(64, 128) -> (8, 128)` with zero 3D reshapes."""
    return jnp.maximum(
        jnp.maximum(jnp.maximum(v64[0:8], v64[8:16]), jnp.maximum(v64[16:24], v64[24:32])),
        jnp.maximum(jnp.maximum(v64[32:40], v64[40:48]), jnp.maximum(v64[48:56], v64[56:64])),
    )


class StackedMiniValueHeadWeights(NamedTuple):
    """Pre-packed ValueHead weights: `seeds_32` in VMEM (`24 KiB` at `W=384`) + XLA SimBaV2 tail."""

    seeds_32: jax.Array  # [32, W] bf16 (4 blocks of 8 identical rows, block k = pma_seeds[k])
    w_in_4: jax.Array  # [4, W, W] bf16 (seed-sliced critic.w_in [W, 4*W])
    b_in_8: jax.Array  # [8, W] f32 (bf16-rounded broadcast critic.b_in)
    w_sb1: jax.Array  # [W, W] bf16 (critic.w_sb1)
    w_sb2: jax.Array  # [W, W] bf16 (critic.w_sb2)
    w_head_128: jax.Array  # [128, W] bf16 ([w_rank4(16); w_hlgauss(21); zeros(91)])
    b_head_8: jax.Array  # [8, 128] f32 ([b_rank4(16); b_hlgauss(21); zeros(91)])
    alpha_8: jax.Array  # [8, 128] f32 (broadcast critic.alpha_sb1[0])


def pack_mini_value_head_weights(
    params: dict[str, jax.Array], cfg: V72ModelConfig
) -> StackedMiniValueHeadWeights:
    """Pack `critic.*` ValueHead parameters into VMEM `seeds_32` + full-batch XLA SimBaV2 leaves."""
    W = int(cfg.width)
    seeds_4 = params["critic.pma_seeds"].astype(jnp.bfloat16)  # [4, W]
    seeds_32 = jnp.repeat(seeds_4, 8, axis=0)  # [32, W]
    w_in = params["critic.w_in"].astype(jnp.bfloat16)  # [W, 4*W]
    w_in_4 = jnp.swapaxes(w_in.reshape(W, 4, W), 0, 1)  # [4, W, W]
    b_in_8 = jnp.broadcast_to(
        params["critic.b_in"].astype(jnp.bfloat16).astype(jnp.float32)[None, :], (8, W)
    )
    w_sb1 = params["critic.w_sb1"].astype(jnp.bfloat16)
    w_sb2 = params["critic.w_sb2"].astype(jnp.bfloat16)
    w_rk4 = params["critic.w_rank4"].astype(jnp.bfloat16)  # [16, W]
    w_hlg = params["critic.w_hlgauss"].astype(jnp.bfloat16)  # [21, W]
    n_hlg = int(w_hlg.shape[0])
    assert w_rk4.shape == (16, W), (
        f"Unexpected critic.w_rank4 shape {w_rk4.shape}, expected (16, {W})"
    )
    assert n_hlg == HL_GAUSS_BINS == 21, (
        f"Unexpected hlgauss bins {n_hlg}; fused ValueHead expects HL_GAUSS_BINS == 21"
    )
    pad_h = 128 - 16 - n_hlg
    w_head_128 = jnp.concatenate([w_rk4, w_hlg, jnp.zeros((pad_h, W), dtype=jnp.bfloat16)], axis=0)
    b_rk4 = params["critic.b_rank4"].astype(jnp.float32)
    b_hlg = params["critic.b_hlgauss"].astype(jnp.float32)
    assert b_rk4.shape == (16,), f"Unexpected critic.b_rank4 shape {b_rk4.shape}, expected (16,)"
    assert b_hlg.shape == (HL_GAUSS_BINS,), (
        f"Unexpected critic.b_hlgauss shape {b_hlg.shape}, expected ({HL_GAUSS_BINS},)"
    )
    b_head_1 = jnp.concatenate([b_rk4, b_hlg, jnp.zeros((pad_h,), dtype=jnp.float32)], axis=0)
    b_head_8 = jnp.broadcast_to(b_head_1[None, :], (8, 128))
    alpha_8 = jnp.broadcast_to(params["critic.alpha_sb1"].astype(jnp.float32)[0:1, None], (8, 128))
    return StackedMiniValueHeadWeights(
        seeds_32=seeds_32,
        w_in_4=w_in_4,
        b_in_8=b_in_8,
        w_sb1=w_sb1,
        w_sb2=w_sb2,
        w_head_128=w_head_128,
        b_head_8=b_head_8,
        alpha_8=alpha_8,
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


class _NoArRolloutCohort(NamedTuple):
    """Compile-time handle grouping one cohort's base-pointer-disjoint VMEM buffers."""

    h_in_t: Any  # h_t on S0 (after entry transpose); stage input ref on S > 0
    h_t: Any  # VMEM [W, m_c] bf16 active residual stream
    h_out_t: Any  # Stage output [W, m_c] bf16 when not is_last, else None
    ln_t: Any  # VMEM [W, m_c] bf16
    ag_t: Any  # VMEM [W, m_c] bf16
    big_t: Any  # VMEM [big_w, m_c] bf16
    act_t: Any  # VMEM [F, m_c] bf16
    rpa_buf: Any  # VMEM [2, 8, m_c] f32 (shared: fused rpa[0] / online-softmax (m0, l0))
    q_mat: Any  # VMEM [n_attn_slots, 256, 256] bf16
    k_mat: Any  # VMEM [n_attn_slots, 256, 256] bf16
    v_mat: Any  # VMEM [n_attn_slots, 256, 256] bf16
    s_buf: Any  # VMEM [n_attn_slots, 256, 256] f32
    pT_buf: Any  # VMEM [n_attn_slots, 256, 256] bf16
    row_off: int  # 0 for Cohort A, m_c for Cohort B


def _transpose_entry_cohort(x_ref, dst_h_t, *, W: int, sb_c: int, row_off: int) -> None:
    """Transpose `[m_c, W]` slice of `x_ref` directly into `dst_h_t [W, m_c]`."""
    for sb in range(sb_c):
        s0 = sb * 128
        r_src = row_off + s0
        for c0 in range(0, W, 128):
            dst_h_t[c0 : c0 + 128, s0 : s0 + 128] = jnp.swapaxes(
                x_ref[r_src : r_src + 128, c0 : c0 + 128], 0, 1
            )


def _res_add_and_rpa_cohort(
    skip_ref,
    proj_f32: jax.Array,
    dst_ref,
    rpa_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
    compute_rpa: bool,
) -> None:
    """Fused `(64, 128)` BF16 residual-add + next-RMSNorm Pass-1 (`0-ULP` bit-exact)."""
    inv_w = 1.0 / float(W)
    for sb in range(sb_c):
        s0 = sb * 128
        if compute_rpa:
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                h_bf = (
                    skip_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    + proj_f32[c0 : c0 + 64, s0 : s0 + 128]
                ).astype(jnp.bfloat16)
                dst_ref[c0 : c0 + 64, s0 : s0 + 128] = h_bf
                hf = h_bf.astype(jnp.float32)
                acc8 = acc8 + _sum8(hf * hf)
            rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            rpa_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa, (8, 128))
        else:
            for c0 in range(0, W, 64):
                dst_ref[c0 : c0 + 64, s0 : s0 + 128] = (
                    skip_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    + proj_f32[c0 : c0 + 64, s0 : s0 + 128]
                ).astype(jnp.bfloat16)


def _rmsnorm_fwd_cohort(
    src_t_ref,
    g_t_ref,
    g_layer: Any,
    out_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
    transpose_out: bool = False,
    row_off: int = 0,
    rpa_buf=None,
    use_precomputed_rpa: bool = False,
) -> None:
    """Zero-XLU plain RMSNorm with hoisted `gh` and optional fused-Pass-1 `rpa_buf`."""
    inv_w = 1.0 / float(W)
    if not use_precomputed_rpa:
        assert rpa_buf is not None
        for sb in range(sb_c):
            s0 = sb * 128
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xh = src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                acc8 = acc8 + _sum8(xh * xh)
            rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            rpa_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa, (8, 128))

    assert rpa_buf is not None
    if transpose_out:
        for c0 in range(0, W, 128):
            gh0_bf = (
                g_t_ref[c0 : c0 + 64, :] if g_layer is None else g_t_ref[g_layer, c0 : c0 + 64, :]
            )
            gh1_bf = (
                g_t_ref[c0 + 64 : c0 + 128, :]
                if g_layer is None
                else g_t_ref[g_layer, c0 + 64 : c0 + 128, :]
            )
            for sb in range(sb_c):
                s0 = sb * 128
                rpa = rpa_buf[0, 0:1, s0 : s0 + 128]
                h0 = (
                    src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    * rpa
                    * gh0_bf.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                h1 = (
                    src_t_ref[c0 + 64 : c0 + 128, s0 : s0 + 128].astype(jnp.float32)
                    * rpa
                    * gh1_bf.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                out_buf[row_off + s0 : row_off + s0 + 128, c0 : c0 + 128] = jnp.swapaxes(
                    jnp.concatenate([h0, h1], axis=0), 0, 1
                )
    else:
        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_layer is None
                else g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
            )
            for sb in range(sb_c):
                s0 = sb * 128
                rpa = rpa_buf[0, 0:1, s0 : s0 + 128]
                xh = src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                out_buf[c0 : c0 + 64, s0 : s0 + 128] = (xh * rpa * gh).astype(jnp.bfloat16)


def _swiglu_cohort(big_t_buf, act_t_buf, *, F: int, sb_c: int) -> None:
    """VREG-safe `(32, 128)` Python-unrolled exact SwiGLU (peak `<= 12/32` VREGs)."""
    for sb in range(sb_c):
        s0 = sb * 128
        for f0 in range(0, F, 32):
            g_v = big_t_buf[f0 : f0 + 32, s0 : s0 + 128].astype(jnp.float32)
            u_v = big_t_buf[F + f0 : F + f0 + 32, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 32, s0 : s0 + 128] = (jax.nn.silu(g_v) * u_v).astype(jnp.bfloat16)


def _attn_qkv_prep_p(
    c: _NoArRolloutCohort,
    gqt_r,
    gkt_r,
    l_loc: Any,
    p: int,
    *,
    W: int,
    n_pairs_sb: int,
    eps: float,
    slot_base: int = 0,
) -> None:
    """VPU: 1-pair QK-RMSNorm + V-pack for head-pair `p` into `[n_slots, 256, 256]` buffers."""
    inv64 = 1.0 / 64.0
    c0 = p * 128
    for hi in (0, 1):
        r0 = hi * 64
        gq = gqt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            idx = slot_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                qh = c.big_t[c0 + r0 : c0 + r0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rq = lax.rsqrt(jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * inv64 + eps)
                c.q_mat[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                    qh * rq * gq
                ).astype(jnp.bfloat16)
    for hi, k_col in ((0, 0), (1, 128)):
        r0 = hi * 64
        gk = gkt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            idx = slot_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                kh = c.big_t[2 * W + c0 + r0 : 2 * W + c0 + r0 + 64, s_abs : s_abs + 128].astype(
                    jnp.float32
                )
                rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                c.k_mat[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (
                    kh * rk * gk
                ).astype(jnp.bfloat16)
    for pi in range(n_pairs_sb):
        idx = slot_base + pi
        s0 = pi * 256
        for sb_off in (0, 128):
            s_abs = s0 + sb_off
            c.v_mat[idx, sb_off : sb_off + 64, 0:128] = c.big_t[
                3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
            ]
            c.v_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = c.big_t[
                3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
            ]


def _attn_qkt_p(c: _NoArRolloutCohort, *, n_pairs_sb: int, slot_base: int = 0) -> None:
    """MXU: 1-pair `[256, 256] @ [256, 256]` QK^T GEMMs (`n_pairs_sb` tiles)."""
    for pi in range(n_pairs_sb):
        idx = slot_base + pi
        c.s_buf[idx, :, :] = lax.dot_general(
            c.k_mat[idx, :, :],
            c.q_mat[idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _attn_soft_p(
    c: _NoArRolloutCohort, bht_r, l_loc: Any, p: int, *, n_pairs_sb: int, slot_base: int = 0
) -> None:
    """VPU: 2-half `(64, 128)` online softmax with hoisted `b0`/`b1` (`<= 20/32` VREGs, 0 spills)."""
    scale_log2 = 0.125 * _LOG2E
    h0 = 2 * p
    h1 = h0 + 1
    for h_off, h_idx in ((0, h0), (128, h1)):
        # Pass 1: hoist b0 [0:64, :] ONCE per head across all sb_c superblocks
        b0 = bht_r[l_loc, h_idx, 0:64, :]
        for pi in range(n_pairs_sb):
            idx = slot_base + pi
            s0_base = pi * 256
            for sb_off in (0, 128):
                s_abs = s0_base + sb_off
                s0 = c.s_buf[idx, h_off : h_off + 64, sb_off : sb_off + 128] * scale_log2 + b0
                m0 = jnp.max(_max8(s0), axis=0, keepdims=True)
                s0_shift = jnp.where(m0 > -1.0e20, s0 - m0, jnp.float32(-1.0e9))
                e0 = jnp.exp2(s0_shift)
                l0 = jnp.sum(_sum8(e0), axis=0, keepdims=True)
                c.s_buf[idx, h_off : h_off + 64, sb_off : sb_off + 128] = e0
                c.rpa_buf[0, :, s_abs : s_abs + 128] = jnp.broadcast_to(m0, (8, 128))
                c.rpa_buf[1, :, s_abs : s_abs + 128] = jnp.broadcast_to(l0, (8, 128))

        # Pass 2: hoist b1 [64:128, :] ONCE per head; finish online rescale & write p1 then p0
        b1 = bht_r[l_loc, h_idx, 64:128, :]
        for pi in range(n_pairs_sb):
            idx = slot_base + pi
            s0_base = pi * 256
            for sb_off in (0, 128):
                s_abs = s0_base + sb_off
                s1 = c.s_buf[idx, h_off + 64 : h_off + 128, sb_off : sb_off + 128] * scale_log2 + b1
                m1 = jnp.max(_max8(s1), axis=0, keepdims=True)
                m0 = c.rpa_buf[0, 0:1, s_abs : s_abs + 128]
                l0 = c.rpa_buf[1, 0:1, s_abs : s_abs + 128]
                m = jnp.maximum(m0, m1)
                alpha = jnp.exp2(jnp.where(m0 > -1.0e20, m0 - m, jnp.float32(-1.0e9)))
                s1_shift = jnp.where(m > -1.0e20, s1 - m, jnp.float32(-1.0e9))
                e1 = jnp.exp2(s1_shift)
                l = alpha * l0 + jnp.sum(_sum8(e1), axis=0, keepdims=True)
                l_safe = jnp.where(l > 0.0, l, jnp.float32(1.0))
                inv_l = jnp.where(l > 0.0, lax.reciprocal(l_safe), jnp.float32(0.0))
                c.pT_buf[idx, h_off + 64 : h_off + 128, sb_off : sb_off + 128] = (
                    e1 * inv_l
                ).astype(jnp.bfloat16)
                e0 = c.s_buf[idx, h_off : h_off + 64, sb_off : sb_off + 128]
                c.pT_buf[idx, h_off : h_off + 64, sb_off : sb_off + 128] = (
                    e0 * (alpha * inv_l)
                ).astype(jnp.bfloat16)


def _attn_pv_p(c: _NoArRolloutCohort, *, n_pairs_sb: int, slot_base: int = 0) -> None:
    """MXU: 1-pair `[256, 256] @ [256, 256]` PV GEMMs (`n_pairs_sb` tiles)."""
    for pi in range(n_pairs_sb):
        idx = slot_base + pi
        c.s_buf[idx, :, :] = lax.dot_general(
            c.v_mat[idx, :, :],
            c.pT_buf[idx, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _attn_gate_p(
    c: _NoArRolloutCohort, p: int, *, W: int, n_pairs_sb: int, slot_base: int = 0
) -> None:
    """VPU: `(32, 128)` sub-tiled output sigmoid gate for head-pair `p` (`<= 12/32` VREGs)."""
    c0 = p * 128
    for pi in range(n_pairs_sb):
        idx = slot_base + pi
        s0 = pi * 256
        for sb_off in (0, 128):
            s_abs = s0 + sb_off
            for r0 in (0, 32, 64, 96):
                o_v = c.s_buf[idx, sb_off + r0 : sb_off + r0 + 32, sb_off : sb_off + 128]
                g_v = c.big_t[W + c0 + r0 : W + c0 + r0 + 32, s_abs : s_abs + 128].astype(
                    jnp.float32
                )
                c.ag_t[c0 + r0 : c0 + r0 + 32, s_abs : s_abs + 128] = (
                    o_v * jax.nn.sigmoid(g_v)
                ).astype(jnp.bfloat16)


def _eval_pma_cohort(
    c: _NoArRolloutCohort,
    out_row_off: int,
    *,
    y_ref,
    gfin_t_r,
    vh_seeds_r,
    W: int,
    sb_c: int,
    eps: float,
    n_pairs_sb: int,
    inv_sqrt_w_log2_py: float,
    hoist_z: bool = False,
) -> None:
    """Fused Final-RMSNorm (zero transpose) + batched 4-seed `exp2` PMA-4 pooling in VMEM."""
    _rmsnorm_fwd_cohort(
        c.h_t,
        gfin_t_r,
        None,
        c.ln_t,
        W=W,
        sb_c=sb_c,
        eps=eps,
        transpose_out=False,
        rpa_buf=c.rpa_buf,
        use_precomputed_rpa=True,
    )
    r32 = lax.broadcasted_iota(jnp.int32, (32, 128), 0) & jnp.int32(7)
    c128 = lax.broadcasted_iota(jnp.int32, (32, 128), 1)
    m_sb0 = (
        ((r32 == 0) & (c128 < 39))
        | ((r32 == 1) & (c128 >= 39) & (c128 < 78))
        | ((r32 == 2) & (c128 >= 78) & (c128 < 117))
    )
    m_sb1 = (
        ((r32 == 3) & (c128 < 39))
        | ((r32 == 4) & (c128 >= 39) & (c128 < 78))
        | ((r32 == 5) & (c128 >= 78) & (c128 < 117))
    )
    neg_inf = jnp.float32(-1.0e9)
    zero_f = jnp.float32(0.0)
    eps_s = jnp.float32(1.0e-30)
    scale_f = jnp.float32(inv_sqrt_w_log2_py)
    z_all = (
        lax.dot_general(
            vh_seeds_r[...],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        * scale_f
        if hoist_z
        else None
    )
    for p in range(n_pairs_sb):
        enc_2sb = c.ln_t[:, p * 256 : (p + 1) * 256]
        if z_all is not None:
            z0 = z_all[:, p * 256 : p * 256 + 128]
            z1 = z_all[:, p * 256 + 128 : (p + 1) * 256]
        else:
            z_2sb = (
                lax.dot_general(
                    vh_seeds_r[...],
                    enc_2sb,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                * scale_f
            )
            z0 = z_2sb[:, 0:128]
            z1 = z_2sb[:, 128:256]
        zm0 = jnp.where(m_sb0, z0, neg_inf)
        ex0 = jnp.where(m_sb0, jnp.exp2(zm0 - jnp.max(zm0, axis=1, keepdims=True)), zero_f)
        al0 = (
            ex0 * lax.reciprocal(jnp.maximum(jnp.sum(ex0, axis=1, keepdims=True), eps_s))
        ).astype(jnp.bfloat16)
        zm1 = jnp.where(m_sb1, z1, neg_inf)
        ex1 = jnp.where(m_sb1, jnp.exp2(zm1 - jnp.max(zm1, axis=1, keepdims=True)), zero_f)
        al1 = (
            ex1 * lax.reciprocal(jnp.maximum(jnp.sum(ex1, axis=1, keepdims=True), eps_s))
        ).astype(jnp.bfloat16)
        al_2sb = jnp.concatenate([al0, al1], axis=1)
        y_ref[out_row_off + p * 32 : out_row_off + (p + 1) * 32, :] = lax.dot_general(
            al_2sb,
            enc_2sb,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)


def _simbav2_mlp_from_pma_xla(
    pma_tiled: jax.Array,
    vh_w: StackedMiniValueHeadWeights,
    *,
    n_sb_pad: int,
    orig_B: int,
    W: int,
    eps: float,
) -> tuple[jax.Array, jax.Array]:
    """Full-batch XLA SimBaV2 ValueHead tail from Pallas PMA-4 output (`100%` MXU util)."""
    n_pairs_tot = n_sb_pad // 2
    pma_6 = pma_tiled.reshape(n_pairs_tot, 4, 8, W)[:, :, 0:6, :]
    pooled = jnp.swapaxes(pma_6, 1, 2).reshape(n_pairs_tot * 6, 4 * W)[:orig_B, :]
    w_in = jnp.swapaxes(vh_w.w_in_4, 0, 1).reshape(W, 4 * W)
    h0_mm = lax.dot_general(
        pooled, w_in, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    b_in = vh_w.b_in_8[0, :].astype(jnp.float32)
    h0 = jax.nn.silu(h0_mm.astype(jnp.float32) + b_in[None, :]).astype(jnp.bfloat16)
    z1 = lax.dot_general(
        h0, vh_w.w_sb1, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    a1 = jax.nn.relu(z1.astype(jnp.float32)).astype(jnp.bfloat16)
    r = lax.dot_general(
        a1, vh_w.w_sb2, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    x_f = h0.astype(jnp.float32)
    r_f = r.astype(jnp.float32)
    eps_f = jnp.float32(eps)
    x_hat = x_f * lax.rsqrt(jnp.sum(x_f * x_f, axis=-1, keepdims=True) + eps_f)
    r_hat = r_f * lax.rsqrt(jnp.sum(r_f * r_f, axis=-1, keepdims=True) + eps_f)
    a = vh_w.alpha_8[0, 0].astype(jnp.float32)
    y = (jnp.float32(1.0) - a) * x_hat + a * r_hat
    h_fin = (y * lax.rsqrt(jnp.sum(y * y, axis=-1, keepdims=True) + eps_f)).astype(jnp.bfloat16)
    out_37 = (
        lax.dot_general(
            h_fin,
            vh_w.w_head_128[:37, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        + vh_w.b_head_8[0:1, :37]
    )
    rank4 = out_37[:, 0:16].reshape(orig_B, 4, 4)
    hlgauss = out_37[:, 16:37]
    return rank4, hlgauss
