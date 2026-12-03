"""Fused Triton kernels for eager BF16 Policy scoring (Descriptor + EditScorer + Linear-GELU).

Eliminates ~65 eager PyTorch elementwise/gather/cast kernels per actor turn
(`action_view`, `DescriptorEncoder.forward_projected`, `EditScorer.private_edit`,
and intermediate `ff[0] + GELU` materialization) while matching eager BF16
arithmetic with exact FP32 accumulation and exact `erf` GELU.
"""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

from .model_schema import (
    ACTION_CLAIM_INTENT,
    ACTION_DECLARE_RIICHI,
    ACTION_DRAWN_DISCARD,
    ACTION_KIND,
    ACTION_KIND_COUNT,
    ACTION_PRIMARY_FACE,
    ACTION_PRIMARY_RED,
    ACTION_REMOVAL_FIRST,
    ACTION_REMOVAL_RED_FIRST,
    ACTION_SOURCE,
    ACTION_WIDTH,
    MAX_OWN_COUNT,
    SEAT_TOKENS,
    TILE_FACES,
)

_C_KIND = tl.constexpr(ACTION_KIND)
_C_KIND_MAX = tl.constexpr(ACTION_KIND_COUNT - 1)
_C_SOURCE = tl.constexpr(ACTION_SOURCE)
_C_SEAT_TOKENS = tl.constexpr(SEAT_TOKENS)
_C_PRIMARY_FACE = tl.constexpr(ACTION_PRIMARY_FACE)
_C_TILE_FACES = tl.constexpr(TILE_FACES)
_C_PRIMARY_RED = tl.constexpr(ACTION_PRIMARY_RED)
_C_DRAWN_DISCARD = tl.constexpr(ACTION_DRAWN_DISCARD)
_C_DECLARE_RIICHI = tl.constexpr(ACTION_DECLARE_RIICHI)
_C_CLAIM_INTENT = tl.constexpr(ACTION_CLAIM_INTENT)
_C_REMOVAL_FIRST = tl.constexpr(ACTION_REMOVAL_FIRST)
_C_REMOVAL_RED_FIRST = tl.constexpr(ACTION_REMOVAL_RED_FIRST)
_C_MAX_OWN_F = tl.constexpr(float(MAX_OWN_COUNT))


@triton.jit
def _gelu_exact(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865475))


@triton.jit
def _gelu_grad(x):
    cdf = 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865475))
    pdf = 0.3989422804014327 * tl.exp(-0.5 * x * x)
    return cdf + x * pdf


@triton.jit
def _fused_desc_edit_fwd_kernel(
    cand_ptr,
    own_counts_ptr,
    own_reds_ptr,
    kind_table_ptr,
    seat_proj_ptr,
    null_seat_ptr,
    tile_all_ptr,
    null_prim_ptr,
    global_term_ptr,
    w_scal_t_ptr,
    w_count_ptr,
    w_red_ptr,
    b_edit_ptr,
    desc_hidden_ptr,
    delta_hidden_ptr,
    desc_pre_ptr,
    stride_cand_bk,
    stride_own_b,
    stride_seat_b,
    stride_tile_b,
    stride_tile_f,
    stride_global_b,
    num_candidates,
    width: tl.constexpr,
    block_d: tl.constexpr,
    save_pre: tl.constexpr,
):
    b = tl.program_id(0)
    offs_d = tl.arange(0, block_d)
    mask_d = offs_d < width

    # Load batch-invariant and global vectors ONCE per state instead of K times.
    glob = tl.load(global_term_ptr + b * stride_global_b + offs_d, mask=mask_d, other=0.0).to(
        tl.float32
    )
    null_s = tl.load(null_seat_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    null_p = tl.load(null_prim_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    be = tl.load(b_edit_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    wc = tl.load(w_count_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    wr = tl.load(w_red_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    seat_b_ptr = seat_proj_ptr + b * stride_seat_b
    tile_b_ptr = tile_all_ptr + b * stride_tile_b
    oc_b_ptr = own_counts_ptr + b * stride_own_b
    or_b_ptr = own_reds_ptr + b * stride_own_b

    for k in range(0, num_candidates):
        pid = b * num_candidates + k
        c_base = cand_ptr + pid * stride_cand_bk

        kind_raw = tl.load(c_base + _C_KIND)
        kind = tl.minimum(tl.maximum(kind_raw, 0), _C_KIND_MAX)

        src_raw = tl.load(c_base + _C_SOURCE)
        src_ok = (src_raw >= 0) & (src_raw < _C_SEAT_TOKENS)

        prim_raw = tl.load(c_base + _C_PRIMARY_FACE)
        prim_ok = (prim_raw >= 0) & (prim_raw < _C_TILE_FACES)

        prim_red_raw = tl.load(c_base + _C_PRIMARY_RED)
        prim_red = tl.where(prim_ok, tl.minimum(tl.maximum(prim_red_raw, 0), 1), 0)
        drawn = tl.minimum(tl.maximum(tl.load(c_base + _C_DRAWN_DISCARD), 0), 1)
        riichi = tl.minimum(tl.maximum(tl.load(c_base + _C_DECLARE_RIICHI), 0), 1)
        claim = tl.minimum(tl.maximum(tl.load(c_base + _C_CLAIM_INTENT), 0), 1)

        r0_raw = tl.load(c_base + _C_REMOVAL_FIRST + 0)
        r1_raw = tl.load(c_base + _C_REMOVAL_FIRST + 1)
        r2_raw = tl.load(c_base + _C_REMOVAL_FIRST + 2)
        r3_raw = tl.load(c_base + _C_REMOVAL_FIRST + 3)

        r0_ok = (r0_raw >= 0) & (r0_raw < _C_TILE_FACES)
        r1_ok = (r1_raw >= 0) & (r1_raw < _C_TILE_FACES)
        r2_ok = (r2_raw >= 0) & (r2_raw < _C_TILE_FACES)
        r3_ok = (r3_raw >= 0) & (r3_raw < _C_TILE_FACES)

        r0_face = tl.where(r0_ok, r0_raw, 0)
        r1_face = tl.where(r1_ok, r1_raw, 0)
        r2_face = tl.where(r2_ok, r2_raw, 0)
        r3_face = tl.where(r3_ok, r3_raw, 0)

        r0_red = tl.where(
            r0_ok, tl.minimum(tl.maximum(tl.load(c_base + _C_REMOVAL_RED_FIRST + 0), 0), 1), 0
        )
        r1_red = tl.where(
            r1_ok, tl.minimum(tl.maximum(tl.load(c_base + _C_REMOVAL_RED_FIRST + 1), 0), 1), 0
        )
        r2_red = tl.where(
            r2_ok, tl.minimum(tl.maximum(tl.load(c_base + _C_REMOVAL_RED_FIRST + 2), 0), 1), 0
        )
        r3_red = tl.where(
            r3_ok, tl.minimum(tl.maximum(tl.load(c_base + _C_REMOVAL_RED_FIRST + 3), 0), 1), 0
        )

        acc = glob + tl.load(kind_table_ptr + kind * width + offs_d, mask=mask_d, other=0.0).to(
            tl.float32
        )
        if src_ok:
            acc += tl.load(seat_b_ptr + src_raw * width + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
        else:
            acc += null_s

        if prim_ok:
            acc += tl.load(
                tile_b_ptr + prim_raw * stride_tile_f + offs_d, mask=mask_d, other=0.0
            ).to(tl.float32)
        else:
            acc += null_p

        rem_ptr = tile_b_ptr + width
        if r0_ok:
            acc += tl.load(rem_ptr + r0_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
        if r1_ok:
            acc += tl.load(rem_ptr + r1_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
        if r2_ok:
            acc += tl.load(rem_ptr + r2_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
        if r3_ok:
            acc += tl.load(rem_ptr + r3_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )

        if prim_red != 0:
            acc += tl.load(w_scal_t_ptr + 0 * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if drawn != 0:
            acc += tl.load(w_scal_t_ptr + 1 * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if riichi != 0:
            acc += tl.load(w_scal_t_ptr + 2 * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if claim != 0:
            acc += tl.load(w_scal_t_ptr + 3 * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if src_ok:
            acc += tl.load(w_scal_t_ptr + 4 * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if prim_ok:
            acc += tl.load(w_scal_t_ptr + 5 * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if r0_ok:
            acc += tl.load(w_scal_t_ptr + 6 * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if r1_ok:
            acc += tl.load(w_scal_t_ptr + 7 * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if r2_ok:
            acc += tl.load(w_scal_t_ptr + 8 * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if r3_ok:
            acc += tl.load(w_scal_t_ptr + 9 * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if r0_red != 0:
            acc += tl.load(w_scal_t_ptr + 10 * width + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
        if r1_red != 0:
            acc += tl.load(w_scal_t_ptr + 11 * width + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
        if r2_red != 0:
            acc += tl.load(w_scal_t_ptr + 12 * width + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
        if r3_red != 0:
            acc += tl.load(w_scal_t_ptr + 13 * width + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )

        if save_pre:
            tl.store(desc_pre_ptr + pid * width + offs_d, acc.to(tl.bfloat16), mask=mask_d)
        tl.store(
            desc_hidden_ptr + pid * width + offs_d, _gelu_exact(acc).to(tl.bfloat16), mask=mask_d
        )

        # Private hand edit (exact deduplicated face aggregation before GELU diff).
        delta = tl.zeros((block_d,), dtype=tl.float32)
        edit_ptr = tile_b_ptr + 2 * width
        if r0_ok:
            m01 = r1_ok & (r1_face == r0_face)
            m02 = r2_ok & (r2_face == r0_face)
            m03 = r3_ok & (r3_face == r0_face)
            rc = 1.0 + m01.to(tl.float32) + m02.to(tl.float32) + m03.to(tl.float32)
            rr = (
                r0_red.to(tl.float32)
                + tl.where(m01, r1_red.to(tl.float32), 0.0)
                + tl.where(m02, r2_red.to(tl.float32), 0.0)
                + tl.where(m03, r3_red.to(tl.float32), 0.0)
            )
            bc = tl.load(oc_b_ptr + r0_face).to(tl.float32)
            br = tl.load(or_b_ptr + r0_face).to(tl.float32)
            ac = tl.minimum(tl.maximum(bc - rc, 0.0), _C_MAX_OWN_F)
            ar = tl.minimum(tl.maximum(br - rr, 0.0), 1.0)
            tvec = tl.load(edit_ptr + r0_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            base = tvec + be
            delta += _gelu_exact(base + ac * wc + ar * wr) - _gelu_exact(base + bc * wc + br * wr)

        u1 = r1_ok & ~(r0_ok & (r0_face == r1_face))
        if u1:
            m12 = r2_ok & (r2_face == r1_face)
            m13 = r3_ok & (r3_face == r1_face)
            rc = 1.0 + m12.to(tl.float32) + m13.to(tl.float32)
            rr = (
                r1_red.to(tl.float32)
                + tl.where(m12, r2_red.to(tl.float32), 0.0)
                + tl.where(m13, r3_red.to(tl.float32), 0.0)
            )
            bc = tl.load(oc_b_ptr + r1_face).to(tl.float32)
            br = tl.load(or_b_ptr + r1_face).to(tl.float32)
            ac = tl.minimum(tl.maximum(bc - rc, 0.0), _C_MAX_OWN_F)
            ar = tl.minimum(tl.maximum(br - rr, 0.0), 1.0)
            tvec = tl.load(edit_ptr + r1_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            base = tvec + be
            delta += _gelu_exact(base + ac * wc + ar * wr) - _gelu_exact(base + bc * wc + br * wr)

        u2 = r2_ok & ~(r0_ok & (r0_face == r2_face)) & ~(r1_ok & (r1_face == r2_face))
        if u2:
            m23 = r3_ok & (r3_face == r2_face)
            rc = 1.0 + m23.to(tl.float32)
            rr = r2_red.to(tl.float32) + tl.where(m23, r3_red.to(tl.float32), 0.0)
            bc = tl.load(oc_b_ptr + r2_face).to(tl.float32)
            br = tl.load(or_b_ptr + r2_face).to(tl.float32)
            ac = tl.minimum(tl.maximum(bc - rc, 0.0), _C_MAX_OWN_F)
            ar = tl.minimum(tl.maximum(br - rr, 0.0), 1.0)
            tvec = tl.load(edit_ptr + r2_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            base = tvec + be
            delta += _gelu_exact(base + ac * wc + ar * wr) - _gelu_exact(base + bc * wc + br * wr)

        u3 = (
            r3_ok
            & ~(r0_ok & (r0_face == r3_face))
            & ~(r1_ok & (r1_face == r3_face))
            & ~(r2_ok & (r2_face == r3_face))
        )
        if u3:
            bc = tl.load(oc_b_ptr + r3_face).to(tl.float32)
            br = tl.load(or_b_ptr + r3_face).to(tl.float32)
            ac = tl.minimum(tl.maximum(bc - 1.0, 0.0), _C_MAX_OWN_F)
            ar = tl.minimum(tl.maximum(br - r3_red.to(tl.float32), 0.0), 1.0)
            tvec = tl.load(edit_ptr + r3_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            base = tvec + be
            delta += _gelu_exact(base + ac * wc + ar * wr) - _gelu_exact(base + bc * wc + br * wr)

        tl.store(delta_hidden_ptr + pid * width + offs_d, delta.to(tl.bfloat16), mask=mask_d)


@triton.jit
def _fused_desc_edit_bwd_kernel(
    cand_ptr,
    own_counts_ptr,
    own_reds_ptr,
    tile_all_ptr,
    w_count_ptr,
    w_red_ptr,
    b_edit_ptr,
    desc_pre_ptr,
    d_desc_ptr,
    d_delta_ptr,
    d_tile_all_ptr,
    d_global_ptr,
    d_seat_ptr,
    accum_buf_ptr,
    stride_cand_bk,
    stride_own_b,
    stride_tile_b,
    stride_tile_f,
    num_candidates,
    width: tl.constexpr,
    block_d: tl.constexpr,
    num_buckets: tl.constexpr,
):
    # One block owns all tile gradients for its state, including on packed readouts.
    # Unified accum_buf [num_buckets, 32, width]:
    #   row 0: null_seat | row 1: null_prim | rows 2..14: kind[0..12]
    #   rows 15..28: w_scal[0..13] | rows 29..31: edit_params[wc, wr, be]
    b = tl.program_id(0)
    bucket = b % num_buckets
    offs_d = tl.arange(0, block_d)
    mask_d = offs_d < width

    # Zero-initialize block-owned d_tile_all[b] in L1 cache before accumulating into it.
    zero_bf16 = tl.zeros((block_d,), dtype=tl.bfloat16)
    dtile_b = d_tile_all_ptr + b * stride_tile_b
    for f in range(stride_tile_b // stride_tile_f):
        row_p = dtile_b + f * stride_tile_f + offs_d
        tl.store(row_p + 0 * width, zero_bf16, mask=mask_d)
        tl.store(row_p + 1 * width, zero_bf16, mask=mask_d)
        tl.store(row_p + 2 * width, zero_bf16, mask=mask_d)

    be = tl.load(b_edit_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    wc = tl.load(w_count_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    wr = tl.load(w_red_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    tile_edit_b = tile_all_ptr + b * stride_tile_b + 2 * width
    oc_b_ptr = own_counts_ptr + b * stride_own_b
    or_b_ptr = own_reds_ptr + b * stride_own_b

    d_glob = tl.zeros((block_d,), dtype=tl.float32)
    ds0 = tl.zeros((block_d,), dtype=tl.float32)
    ds1 = tl.zeros((block_d,), dtype=tl.float32)
    ds2 = tl.zeros((block_d,), dtype=tl.float32)
    ds3 = tl.zeros((block_d,), dtype=tl.float32)
    d_ns = tl.zeros((block_d,), dtype=tl.float32)
    d_np = tl.zeros((block_d,), dtype=tl.float32)
    acc_be = tl.zeros((block_d,), dtype=tl.float32)
    acc_wc = tl.zeros((block_d,), dtype=tl.float32)
    acc_wr = tl.zeros((block_d,), dtype=tl.float32)

    bkt_base = accum_buf_ptr + bucket * (32 * width) + offs_d
    kind_bkt = bkt_base + 2 * width
    scal_bkt = bkt_base + 15 * width

    for k in range(0, num_candidates):
        pid = b * num_candidates + k
        c_base = cand_ptr + pid * stride_cand_bk

        pre = tl.load(desc_pre_ptr + pid * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dy = tl.load(d_desc_ptr + pid * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        g = dy * _gelu_grad(pre)
        d_glob += g

        kind_raw = tl.load(c_base + _C_KIND)
        kind = tl.minimum(tl.maximum(kind_raw, 0), _C_KIND_MAX)
        tl.atomic_add(kind_bkt + kind * width, g, mask=mask_d)

        src_raw = tl.load(c_base + _C_SOURCE)
        src_ok = (src_raw >= 0) & (src_raw < _C_SEAT_TOKENS)
        if src_ok:
            if src_raw == 0:
                ds0 += g
            elif src_raw == 1:
                ds1 += g
            elif src_raw == 2:
                ds2 += g
            else:
                ds3 += g
        else:
            d_ns += g

        prim_raw = tl.load(c_base + _C_PRIMARY_FACE)
        prim_ok = (prim_raw >= 0) & (prim_raw < _C_TILE_FACES)
        if prim_ok:
            p_ptr = dtile_b + prim_raw * stride_tile_f + offs_d
            old_p = tl.load(p_ptr, mask=mask_d, other=0.0).to(tl.float32)
            tl.store(p_ptr, (old_p + g).to(tl.bfloat16), mask=mask_d)
        else:
            d_np += g

        prim_red_raw = tl.load(c_base + _C_PRIMARY_RED)
        prim_red = tl.where(prim_ok, tl.minimum(tl.maximum(prim_red_raw, 0), 1), 0)
        drawn = tl.minimum(tl.maximum(tl.load(c_base + _C_DRAWN_DISCARD), 0), 1)
        riichi = tl.minimum(tl.maximum(tl.load(c_base + _C_DECLARE_RIICHI), 0), 1)
        claim = tl.minimum(tl.maximum(tl.load(c_base + _C_CLAIM_INTENT), 0), 1)

        r0_raw = tl.load(c_base + _C_REMOVAL_FIRST + 0)
        r1_raw = tl.load(c_base + _C_REMOVAL_FIRST + 1)
        r2_raw = tl.load(c_base + _C_REMOVAL_FIRST + 2)
        r3_raw = tl.load(c_base + _C_REMOVAL_FIRST + 3)
        r0_ok = (r0_raw >= 0) & (r0_raw < _C_TILE_FACES)
        r1_ok = (r1_raw >= 0) & (r1_raw < _C_TILE_FACES)
        r2_ok = (r2_raw >= 0) & (r2_raw < _C_TILE_FACES)
        r3_ok = (r3_raw >= 0) & (r3_raw < _C_TILE_FACES)

        r0_face = tl.where(r0_ok, r0_raw, 0)
        r1_face = tl.where(r1_ok, r1_raw, 0)
        r2_face = tl.where(r2_ok, r2_raw, 0)
        r3_face = tl.where(r3_ok, r3_raw, 0)

        r0_red = tl.where(
            r0_ok, tl.minimum(tl.maximum(tl.load(c_base + _C_REMOVAL_RED_FIRST + 0), 0), 1), 0
        )
        r1_red = tl.where(
            r1_ok, tl.minimum(tl.maximum(tl.load(c_base + _C_REMOVAL_RED_FIRST + 1), 0), 1), 0
        )
        r2_red = tl.where(
            r2_ok, tl.minimum(tl.maximum(tl.load(c_base + _C_REMOVAL_RED_FIRST + 2), 0), 1), 0
        )
        r3_red = tl.where(
            r3_ok, tl.minimum(tl.maximum(tl.load(c_base + _C_REMOVAL_RED_FIRST + 3), 0), 1), 0
        )

        # Non-deduplicated tile_rem accumulation (L1-resident, block-exclusive)
        dtile_rem_b = dtile_b + width
        if r0_ok:
            rp = dtile_rem_b + r0_face * stride_tile_f + offs_d
            tl.store(rp, (tl.load(rp, mask=mask_d, other=0.0).to(tl.float32) + g).to(tl.bfloat16), mask=mask_d)
        if r1_ok:
            rp = dtile_rem_b + r1_face * stride_tile_f + offs_d
            tl.store(rp, (tl.load(rp, mask=mask_d, other=0.0).to(tl.float32) + g).to(tl.bfloat16), mask=mask_d)
        if r2_ok:
            rp = dtile_rem_b + r2_face * stride_tile_f + offs_d
            tl.store(rp, (tl.load(rp, mask=mask_d, other=0.0).to(tl.float32) + g).to(tl.bfloat16), mask=mask_d)
        if r3_ok:
            rp = dtile_rem_b + r3_face * stride_tile_f + offs_d
            tl.store(rp, (tl.load(rp, mask=mask_d, other=0.0).to(tl.float32) + g).to(tl.bfloat16), mask=mask_d)

        if prim_red != 0:
            tl.atomic_add(scal_bkt + 0 * width, g, mask=mask_d)
        if drawn != 0:
            tl.atomic_add(scal_bkt + 1 * width, g, mask=mask_d)
        if riichi != 0:
            tl.atomic_add(scal_bkt + 2 * width, g, mask=mask_d)
        if claim != 0:
            tl.atomic_add(scal_bkt + 3 * width, g, mask=mask_d)
        if src_ok:
            tl.atomic_add(scal_bkt + 4 * width, g, mask=mask_d)
        if prim_ok:
            tl.atomic_add(scal_bkt + 5 * width, g, mask=mask_d)
        if r0_ok:
            tl.atomic_add(scal_bkt + 6 * width, g, mask=mask_d)
        if r1_ok:
            tl.atomic_add(scal_bkt + 7 * width, g, mask=mask_d)
        if r2_ok:
            tl.atomic_add(scal_bkt + 8 * width, g, mask=mask_d)
        if r3_ok:
            tl.atomic_add(scal_bkt + 9 * width, g, mask=mask_d)
        if r0_red != 0:
            tl.atomic_add(scal_bkt + 10 * width, g, mask=mask_d)
        if r1_red != 0:
            tl.atomic_add(scal_bkt + 11 * width, g, mask=mask_d)
        if r2_red != 0:
            tl.atomic_add(scal_bkt + 12 * width, g, mask=mask_d)
        if r3_red != 0:
            tl.atomic_add(scal_bkt + 13 * width, g, mask=mask_d)

        # Deduplicated private hand-edit backward (L1-resident, block-exclusive)
        any_rem = r0_ok | r1_ok | r2_ok | r3_ok
        if any_rem:
            dd = tl.load(d_delta_ptr + pid * width + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dtile_edit_b = dtile_b + 2 * width
            if r0_ok:
                m01 = r1_ok & (r1_face == r0_face)
                m02 = r2_ok & (r2_face == r0_face)
                m03 = r3_ok & (r3_face == r0_face)
                rc = 1.0 + m01.to(tl.float32) + m02.to(tl.float32) + m03.to(tl.float32)
                rr = (
                    r0_red.to(tl.float32)
                    + tl.where(m01, r1_red.to(tl.float32), 0.0)
                    + tl.where(m02, r2_red.to(tl.float32), 0.0)
                    + tl.where(m03, r3_red.to(tl.float32), 0.0)
                )
                bc = tl.load(oc_b_ptr + r0_face).to(tl.float32)
                br = tl.load(or_b_ptr + r0_face).to(tl.float32)
                ac = tl.minimum(tl.maximum(bc - rc, 0.0), _C_MAX_OWN_F)
                ar = tl.minimum(tl.maximum(br - rr, 0.0), 1.0)
                tvec = tl.load(tile_edit_b + r0_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                base = tvec + be
                h_a = dd * _gelu_grad(base + ac * wc + ar * wr)
                h_b = dd * _gelu_grad(base + bc * wc + br * wr)
                dh = h_a - h_b
                ep = dtile_edit_b + r0_face * stride_tile_f + offs_d
                tl.store(ep, (tl.load(ep, mask=mask_d, other=0.0).to(tl.float32) + dh).to(tl.bfloat16), mask=mask_d)
                acc_be += dh
                acc_wc += ac * h_a - bc * h_b
                acc_wr += ar * h_a - br * h_b

            u1 = r1_ok & ~(r0_ok & (r0_face == r1_face))
            if u1:
                m12 = r2_ok & (r2_face == r1_face)
                m13 = r3_ok & (r3_face == r1_face)
                rc = 1.0 + m12.to(tl.float32) + m13.to(tl.float32)
                rr = (
                    r1_red.to(tl.float32)
                    + tl.where(m12, r2_red.to(tl.float32), 0.0)
                    + tl.where(m13, r3_red.to(tl.float32), 0.0)
                )
                bc = tl.load(oc_b_ptr + r1_face).to(tl.float32)
                br = tl.load(or_b_ptr + r1_face).to(tl.float32)
                ac = tl.minimum(tl.maximum(bc - rc, 0.0), _C_MAX_OWN_F)
                ar = tl.minimum(tl.maximum(br - rr, 0.0), 1.0)
                tvec = tl.load(tile_edit_b + r1_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                base = tvec + be
                h_a = dd * _gelu_grad(base + ac * wc + ar * wr)
                h_b = dd * _gelu_grad(base + bc * wc + br * wr)
                dh = h_a - h_b
                ep = dtile_edit_b + r1_face * stride_tile_f + offs_d
                tl.store(ep, (tl.load(ep, mask=mask_d, other=0.0).to(tl.float32) + dh).to(tl.bfloat16), mask=mask_d)
                acc_be += dh
                acc_wc += ac * h_a - bc * h_b
                acc_wr += ar * h_a - br * h_b

            u2 = r2_ok & ~(r0_ok & (r0_face == r2_face)) & ~(r1_ok & (r1_face == r2_face))
            if u2:
                m23 = r3_ok & (r3_face == r2_face)
                rc = 1.0 + m23.to(tl.float32)
                rr = r2_red.to(tl.float32) + tl.where(m23, r3_red.to(tl.float32), 0.0)
                bc = tl.load(oc_b_ptr + r2_face).to(tl.float32)
                br = tl.load(or_b_ptr + r2_face).to(tl.float32)
                ac = tl.minimum(tl.maximum(bc - rc, 0.0), _C_MAX_OWN_F)
                ar = tl.minimum(tl.maximum(br - rr, 0.0), 1.0)
                tvec = tl.load(tile_edit_b + r2_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                base = tvec + be
                h_a = dd * _gelu_grad(base + ac * wc + ar * wr)
                h_b = dd * _gelu_grad(base + bc * wc + br * wr)
                dh = h_a - h_b
                ep = dtile_edit_b + r2_face * stride_tile_f + offs_d
                tl.store(ep, (tl.load(ep, mask=mask_d, other=0.0).to(tl.float32) + dh).to(tl.bfloat16), mask=mask_d)
                acc_be += dh
                acc_wc += ac * h_a - bc * h_b
                acc_wr += ar * h_a - br * h_b

            u3 = (
                r3_ok
                & ~(r0_ok & (r0_face == r3_face))
                & ~(r1_ok & (r1_face == r3_face))
                & ~(r2_ok & (r2_face == r3_face))
            )
            if u3:
                bc = tl.load(oc_b_ptr + r3_face).to(tl.float32)
                br = tl.load(or_b_ptr + r3_face).to(tl.float32)
                ac = tl.minimum(tl.maximum(bc - 1.0, 0.0), _C_MAX_OWN_F)
                ar = tl.minimum(tl.maximum(br - r3_red.to(tl.float32), 0.0), 1.0)
                tvec = tl.load(tile_edit_b + r3_face * stride_tile_f + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                base = tvec + be
                h_a = dd * _gelu_grad(base + ac * wc + ar * wr)
                h_b = dd * _gelu_grad(base + bc * wc + br * wr)
                dh = h_a - h_b
                ep = dtile_edit_b + r3_face * stride_tile_f + offs_d
                tl.store(ep, (tl.load(ep, mask=mask_d, other=0.0).to(tl.float32) + dh).to(tl.bfloat16), mask=mask_d)
                acc_be += dh
                acc_wc += ac * h_a - bc * h_b
                acc_wr += ar * h_a - br * h_b

    tl.store(d_global_ptr + b * width + offs_d, d_glob.to(tl.bfloat16), mask=mask_d)
    sb = d_seat_ptr + b * (4 * width) + offs_d
    tl.store(sb + 0 * width, ds0.to(tl.bfloat16), mask=mask_d)
    tl.store(sb + 1 * width, ds1.to(tl.bfloat16), mask=mask_d)
    tl.store(sb + 2 * width, ds2.to(tl.bfloat16), mask=mask_d)
    tl.store(sb + 3 * width, ds3.to(tl.bfloat16), mask=mask_d)
    tl.atomic_add(bkt_base + 0 * width, d_ns, mask=mask_d)
    tl.atomic_add(bkt_base + 1 * width, d_np, mask=mask_d)
    tl.atomic_add(bkt_base + 29 * width, acc_wc, mask=mask_d)
    tl.atomic_add(bkt_base + 30 * width, acc_wr, mask=mask_d)
    tl.atomic_add(bkt_base + 31 * width, acc_be, mask=mask_d)


_FUSED_DESC_EDIT_FWD: Any = _fused_desc_edit_fwd_kernel
_FUSED_DESC_EDIT_BWD: Any = _fused_desc_edit_bwd_kernel


@triton.jit
def _bf16_linear_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    m_rows,
    n_cols: tl.constexpr,
    k_dim: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
    has_bias: tl.constexpr,
    apply_gelu: tl.constexpr,
    even_k: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(m_rows, block_m)
    num_pid_n = tl.cdiv(n_cols, block_n)
    num_pid_in_group = group_m * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_m
    group_size_m = tl.minimum(num_pid_m - first_pid_m, group_m)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    offs_k = tl.arange(0, block_k)
    mask_m = offs_m < m_rows
    mask_n = offs_n < n_cols

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    x_ptrs = x_ptr + offs_m[:, None] * k_dim + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * k_dim + offs_k[None, :]

    for k in range(0, k_dim, block_k):
        if even_k:
            a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        else:
            k_mask = (k + offs_k) < k_dim
            a = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(w_ptrs, mask=mask_n[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += block_k
        w_ptrs += block_k

    if has_bias:
        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]
    if apply_gelu:
        acc = _gelu_exact(acc)
    tl.store(
        y_ptr + offs_m[:, None] * n_cols + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


_BF16_LINEAR: Any = _bf16_linear_kernel


def _linear_tile_config(m_rows: int, k_dim: int, n_cols: int) -> tuple[int, int, int, int, int]:
    """Return (block_m, block_n, block_k, num_warps, num_stages) tuned on sm_120."""
    if m_rows < 2048:
        return (32, 64, 32 if k_dim >= 32 else 16, 4, 2)
    if k_dim == 128 and n_cols == 384:
        return (64, 64, 32, 4, 2)
    if k_dim == 384 and n_cols == 128:
        return (64, 128, 32, 4, 3)
    if k_dim == 128 and n_cols == 128:
        return (128, 64, 32, 4, 3) if m_rows >= 20000 else (64, 64, 64, 8, 3)
    if k_dim == 256 and n_cols == 128:
        return (128, 64, 32, 4, 3)
    if k_dim == 48 and n_cols == 128:
        return (128, 128, 64, 8, 5)
    return (64, 64, 32 if k_dim >= 32 else 16, 4, 3)


def _can_use_triton_gemm(x: Tensor, weight: Tensor, *, min_rows: int = 1) -> bool:
    k_dim = weight.shape[1]
    n_cols = weight.shape[0]
    m_rows = x.numel() // k_dim if k_dim > 0 else 0
    return (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and k_dim % 16 == 0
        and n_cols % 16 == 0
        and m_rows >= min_rows
    )


def can_use_triton_linear(x: Tensor, weight: Tensor) -> bool:
    return _can_use_triton_gemm(x, weight, min_rows=1024)


def can_use_triton_linear_gelu(x: Tensor, linear: torch.nn.Linear) -> bool:
    return linear.bias is not None and _can_use_triton_gemm(x, linear.weight, min_rows=1)


def triton_bf16_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Fused BF16 Linear (+ optional Bias) using sm_120-tuned Triton Tensor Core tiles."""
    n_cols, k_dim = weight.shape
    x_2d = x.contiguous().view(-1, k_dim)
    m_rows = x_2d.shape[0]
    y = torch.empty((m_rows, n_cols), device=x.device, dtype=torch.bfloat16)
    bm, bn, bk, nw, ns = _linear_tile_config(m_rows, k_dim, n_cols)
    grid = (triton.cdiv(m_rows, bm) * triton.cdiv(n_cols, bn),)
    bias_arg = bias.contiguous() if bias is not None else y
    _BF16_LINEAR[grid](
        x_2d,
        weight.contiguous(),
        bias_arg,
        y,
        m_rows,
        n_cols=n_cols,
        k_dim=k_dim,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        group_m=8,
        has_bias=bias is not None,
        apply_gelu=False,
        even_k=(k_dim % bk == 0),
        num_warps=nw,
        num_stages=ns,
    )
    return y.view(*x.shape[:-1], n_cols)


def triton_bf16_linear_gelu(x: Tensor, linear: torch.nn.Linear) -> Tensor:
    """Fused BF16 Linear + Bias + exact erf GELU without materializing pre-GELU activations."""
    assert linear.bias is not None
    n_cols, k_dim = linear.weight.shape
    x_2d = x.contiguous().view(-1, k_dim)
    m_rows = x_2d.shape[0]
    y = torch.empty((m_rows, n_cols), device=x.device, dtype=torch.bfloat16)
    bm, bn, bk, nw, ns = _linear_tile_config(m_rows, k_dim, n_cols)
    grid = (triton.cdiv(m_rows, bm) * triton.cdiv(n_cols, bn),)
    _BF16_LINEAR[grid](
        x_2d,
        linear.weight.contiguous(),
        linear.bias.contiguous(),
        y,
        m_rows,
        n_cols=n_cols,
        k_dim=k_dim,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        group_m=8,
        has_bias=True,
        apply_gelu=True,
        even_k=(k_dim % bk == 0),
        num_warps=nw,
        num_stages=ns,
    )
    return y.view(*x.shape[:-1], n_cols)


def can_use_fused_desc_edit(
    encoded: Tensor, candidates: Tensor, own_counts: Tensor, own_reds: Tensor
) -> bool:
    return (
        encoded.is_cuda
        and encoded.dtype == torch.bfloat16
        and candidates.is_cuda
        and candidates.dtype in (torch.int32, torch.int64)
        and candidates.shape[-1] == ACTION_WIDTH
        and encoded.shape[-1] <= 512
        and candidates.numel() > 0
        and not own_counts.requires_grad
        and not own_reds.requires_grad
    )


@triton_op("hydra3::fused_desc_edit_fwd_v3", mutates_args={})
def _fused_desc_edit_fwd_op(
    candidates: Tensor,
    own_counts: Tensor,
    own_reds: Tensor,
    kind_table: Tensor,
    seat_proj: Tensor,
    null_seat_proj: Tensor,
    tile_all: Tensor,
    null_prim: Tensor,
    global_term: Tensor,
    w_scal_t: Tensor,
    w_count: Tensor,
    w_red: Tensor,
    b_edit: Tensor,
    save_pre: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    batch, num_candidates, _ = candidates.shape
    width = global_term.shape[-1]
    cand_i32 = candidates.to(torch.int32).contiguous()
    own_c = own_counts.contiguous()
    own_r = own_reds.contiguous()
    kind_t = kind_table.contiguous()
    seat_p = seat_proj.contiguous()
    null_s = null_seat_proj.contiguous()
    tile_a = tile_all.contiguous()
    null_p = null_prim.contiguous()
    glob_t = global_term.contiguous()
    ws_t = w_scal_t.contiguous()
    wc_t = w_count.contiguous()
    wr_t = w_red.contiguous()
    be_t = b_edit.contiguous()

    desc_hidden = torch.empty(
        (batch, num_candidates, width), device=global_term.device, dtype=torch.bfloat16
    )
    delta_hidden = torch.empty(
        (batch, num_candidates, width), device=global_term.device, dtype=torch.bfloat16
    )
    desc_pre = (
        torch.empty((batch, num_candidates, width), device=global_term.device, dtype=torch.bfloat16)
        if save_pre
        else torch.empty((1,), device=global_term.device, dtype=torch.bfloat16)
    )

    block_d = max(16, 1 << (width - 1).bit_length())
    nw = 1 if block_d <= 128 else 4
    wrap_triton(_FUSED_DESC_EDIT_FWD)[(batch,)](
        cand_i32,
        own_c,
        own_r,
        kind_t,
        seat_p,
        null_s,
        tile_a,
        null_p,
        glob_t,
        ws_t,
        wc_t,
        wr_t,
        be_t,
        desc_hidden,
        delta_hidden,
        desc_pre,
        cand_i32.stride(1),
        own_c.stride(0),
        seat_p.stride(0),
        tile_a.stride(0),
        tile_a.stride(1),
        glob_t.stride(0),
        num_candidates,
        width=width,
        block_d=block_d,
        save_pre=save_pre,
        num_warps=nw,
    )
    return desc_hidden, delta_hidden, desc_pre


@triton_op("hydra3::fused_desc_edit_bwd_v3", mutates_args={})
def _fused_desc_edit_bwd_op(
    grad_desc: Tensor,
    grad_delta: Tensor,
    candidates: Tensor,
    own_counts: Tensor,
    own_reds: Tensor,
    tile_all: Tensor,
    desc_pre: Tensor,
    w_count: Tensor,
    w_red: Tensor,
    b_edit: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch, num_candidates, width = grad_desc.shape
    device = grad_desc.device
    cand_i32 = candidates.to(torch.int32).contiguous()
    own_c = own_counts.contiguous()
    own_r = own_reds.contiguous()
    tile_a = tile_all.contiguous()
    pre_c = desc_pre.contiguous()
    d_desc = grad_desc.contiguous()
    d_delta = grad_delta.contiguous()
    wc_t = w_count.contiguous()
    wr_t = w_red.contiguous()
    be_t = b_edit.contiguous()

    d_global = torch.empty((batch, width), device=device, dtype=torch.bfloat16)
    d_seat = torch.empty((batch, SEAT_TOKENS, width), device=device, dtype=torch.bfloat16)
    d_tile_all = torch.empty_like(tile_a)

    # Single unified [num_buckets, 32, width] reduction buffer (1 memset + 1 sum instead of 5+5).
    num_buckets = 32
    accum_buf = torch.zeros((num_buckets, 32, width), device=device, dtype=torch.float32)

    block_d = max(16, 1 << (width - 1).bit_length())
    nw = 1 if block_d <= 128 else 4
    wrap_triton(_FUSED_DESC_EDIT_BWD)[(batch,)](
        cand_i32,
        own_c,
        own_r,
        tile_a,
        wc_t,
        wr_t,
        be_t,
        pre_c,
        d_desc,
        d_delta,
        d_tile_all,
        d_global,
        d_seat,
        accum_buf,
        cand_i32.stride(1),
        own_c.stride(0),
        tile_a.stride(0),
        tile_a.stride(1),
        num_candidates,
        width=width,
        block_d=block_d,
        num_buckets=num_buckets,
        num_warps=nw,
    )

    reduced = accum_buf.sum(dim=0)
    return d_seat, d_tile_all, d_global, reduced


def _desc_edit_setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]
) -> None:
    (
        candidates,
        own_counts,
        own_reds,
        kind_table,
        seat_proj,
        null_seat_proj,
        tile_all,
        null_prim,
        global_term,
        w_scal_t,
        w_count,
        w_red,
        b_edit,
        _save_pre,
    ) = inputs
    _desc_hidden, _delta_hidden, desc_pre = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        candidates, own_counts, own_reds, tile_all, desc_pre, w_count, w_red, b_edit
    )
    ctx.dtypes = (
        kind_table.dtype,
        seat_proj.dtype,
        null_seat_proj.dtype,
        tile_all.dtype,
        null_prim.dtype,
        global_term.dtype,
        w_scal_t.dtype,
        w_count.dtype,
        w_red.dtype,
        b_edit.dtype,
    )


def _desc_edit_backward(
    ctx: Any, grad_desc: Tensor | None, grad_delta: Tensor | None, _grad_pre: Tensor | None
) -> tuple[Any, ...]:
    candidates, own_counts, own_reds, tile_all, desc_pre, w_count, w_red, b_edit = ctx.saved_tensors
    if grad_desc is None and grad_delta is None:
        return (None,) * 14
    if grad_desc is None:
        assert grad_delta is not None
        grad_desc = torch.zeros_like(grad_delta)
    if grad_delta is None:
        grad_delta = torch.zeros_like(grad_desc)
    d_seat, d_tile_all, d_global, reduced = _fused_desc_edit_bwd_op(
        grad_desc,
        grad_delta,
        candidates,
        own_counts,
        own_reds,
        tile_all,
        desc_pre,
        w_count,
        w_red,
        b_edit,
    )
    # Cast reduced once if all param dtypes match, then unpack slices cleanly.
    param_dt = ctx.dtypes[0]
    if all(dt == param_dt for dt in (ctx.dtypes[2], ctx.dtypes[4], ctx.dtypes[6], ctx.dtypes[7], ctx.dtypes[8], ctx.dtypes[9])):
        red = reduced.to(param_dt)
        grads = (
            red[2 : 2 + ACTION_KIND_COUNT],
            d_seat.to(ctx.dtypes[1]),
            red[0],
            d_tile_all.to(ctx.dtypes[3]),
            red[1],
            d_global.to(ctx.dtypes[5]),
            red[15:29],
            red[29],
            red[30],
            red[31],
        )
        return (None, None, None, *grads, None)
    raw_grads = (
        reduced[2 : 2 + ACTION_KIND_COUNT],
        d_seat,
        reduced[0],
        d_tile_all,
        reduced[1],
        d_global,
        reduced[15:29],
        reduced[29],
        reduced[30],
        reduced[31],
    )
    casted = tuple(g.to(dt) for g, dt in zip(raw_grads, ctx.dtypes, strict=True))
    return (None, None, None, *casted, None)


_fused_desc_edit_fwd_op.register_autograd(_desc_edit_backward, setup_context=_desc_edit_setup_context)


def fused_descriptor_and_edit_fwd(
    candidates: Tensor,
    own_counts: Tensor,
    own_reds: Tensor,
    kind_table: Tensor,
    seat_proj: Tensor,
    null_seat_proj: Tensor,
    tile_all: Tensor,
    null_prim: Tensor,
    global_term: Tensor,
    w_scal: Tensor,
    w_count: Tensor,
    w_red: Tensor,
    b_edit: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute (desc_hidden, delta_hidden) [B, K, D] BF16 via fused Triton fwd + atomic-free bwd."""
    w_scal_t = w_scal.transpose(0, 1)
    save_pre = torch.is_grad_enabled() and any(
        t.requires_grad
        for t in (
            kind_table,
            seat_proj,
            null_seat_proj,
            tile_all,
            null_prim,
            global_term,
            w_scal_t,
            w_count,
            w_red,
            b_edit,
        )
    )
    desc_hidden, delta_hidden, _ = _fused_desc_edit_fwd_op(
        candidates,
        own_counts,
        own_reds,
        kind_table,
        seat_proj,
        null_seat_proj,
        tile_all,
        null_prim,
        global_term,
        w_scal_t,
        w_count,
        w_red,
        b_edit,
        save_pre,
    )
    return desc_hidden, delta_hidden
