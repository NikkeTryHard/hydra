"""Single-tile Triton FlashAttention for short-sequence self-attention (T <= 64).

FlashAttention-2 uses 128x128 tiles, padding >90% of each tile with zeros on
Hydra3's 39-token board and launching two extra DRAM passes in backward
(`dot_do_o` and `convert_dq`). For T <= 64, one thread block per (batch, head)
holds Q, K, V, and softmax state in SRAM/registers in a single pass with zero
outer loop and a single fused backward kernel directly emitting dQKV.
"""

from __future__ import annotations

import math
import os
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

_CUSTOM_ATTENTION_ENABLED: ContextVar[bool] = ContextVar("hydra3_custom_attention", default=True)
_SUPPORTED_HEAD_DIMS = frozenset((16, 32, 64, 128))
_MAX_SHORT_SEQ = 64
# One-warp specialization for reading out only the candidate tokens of a board
# whose keys and values all remain in context.
_SELECTED_SEQ_LEN = 39
_SELECTED_QUERIES = 16
_SELECTED_HEADS = 4
_SELECTED_HEAD_DIM = 32
_SELECTED_QKV_WIDTH = 3 * _SELECTED_HEADS * _SELECTED_HEAD_DIM


@contextmanager
def custom_attention(enabled: bool) -> Generator[None]:
    """Enable or disable the short-sequence Triton attention fast path."""
    token = _CUSTOM_ATTENTION_ENABLED.set(enabled)
    try:
        yield
    finally:
        _CUSTOM_ATTENTION_ENABLED.reset(token)


def can_use_short_attention(qkv: Tensor, heads: int) -> bool:
    """Return whether qkv ([B, T, 3*H*D]) is eligible for single-tile Triton attention."""
    if not _CUSTOM_ATTENTION_ENABLED.get():
        return False
    if not qkv.is_cuda or qkv.dtype != torch.bfloat16 or qkv.ndim != 3:
        return False
    tokens = qkv.shape[1]
    width = qkv.shape[2]
    if tokens <= 0 or tokens > _MAX_SHORT_SEQ or width % (3 * heads) != 0:
        return False
    head_dim = width // (3 * heads)
    return head_dim in _SUPPORTED_HEAD_DIMS


def can_use_short_attention_input(x: Tensor, heads: int) -> bool:
    """Zero-allocation eligibility check on pre-QKV input ([B, T, H*D])."""
    if not _CUSTOM_ATTENTION_ENABLED.get():
        return False
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 3:
        return False
    tokens = x.shape[1]
    width = x.shape[2]
    if tokens <= 0 or tokens > _MAX_SHORT_SEQ or width % heads != 0:
        return False
    head_dim = width // heads
    return head_dim in _SUPPORTED_HEAD_DIMS


def can_use_selected_attention(qkv: Tensor, heads: int, selected: Tensor, inverse: Tensor) -> bool:
    """Return whether packed QKV and readout maps match the measured selected-query shape."""
    if not _CUSTOM_ATTENTION_ENABLED.get():
        return False
    if not qkv.is_cuda or qkv.dtype != torch.bfloat16 or qkv.ndim != 3:
        return False
    batch, seq_len, width = qkv.shape
    if seq_len != _SELECTED_SEQ_LEN or heads != _SELECTED_HEADS:
        return False
    if width != _SELECTED_QKV_WIDTH:
        return False
    if selected.ndim != 2 or inverse.ndim != 2:
        return False
    if selected.dtype != torch.int32 or inverse.dtype != torch.int32:
        return False
    if selected.shape != (batch, _SELECTED_QUERIES) or inverse.shape != (batch, seq_len):
        return False
    return selected.device == qkv.device and inverse.device == qkv.device


@triton.jit
def _load_projected_rows(
    base_ptr,
    bias_base_ptr,
    rows,
    cols,
    row_stride,
    row_mask,
    has_bias: tl.constexpr,
):
    """Load one Q, K or V section for arbitrary rows, adding its bias in FP32 if present."""
    value = tl.load(
        base_ptr + rows[:, None] * row_stride + cols[None, :],
        mask=row_mask[:, None],
        other=0.0,
    )
    if has_bias:
        bias = tl.load(bias_base_ptr + cols).to(tl.float32)
        value = tl.where(
            row_mask[:, None], (value.to(tl.float32) + bias[None, :]).to(tl.bfloat16), 0.0
        )
    return value


@triton.jit
def _attention_fwd_tile(q, k, v, key_mask, sm_scale):
    """Single-tile softmax attention over every valid key and value."""
    scores = tl.dot(q, tl.trans(k)) * sm_scale
    scores = tl.where(key_mask[None, :], scores, float("-inf"))
    max_scores = tl.max(scores, axis=1)
    weights = tl.exp(scores - tl.expand_dims(max_scores, 1))
    weights = tl.where(key_mask[None, :], weights, 0.0)
    norm = tl.sum(weights, axis=1)
    probs = (weights / tl.expand_dims(norm, 1)).to(tl.bfloat16)
    return tl.dot(probs, v).to(tl.bfloat16), max_scores + tl.log(norm)


@triton.jit
def _short_attn_fwd_kernel(
    qkv_ptr,
    bias_ptr,
    o_ptr,
    lse_ptr,
    stride_qkv_b,
    stride_qkv_t,
    stride_qkv_3,
    stride_qkv_h,
    stride_o_b,
    stride_o_t,
    stride_o_h,
    stride_lse_b,
    stride_lse_h,
    seq_len: tl.constexpr,
    heads: tl.constexpr,
    block_t: tl.constexpr,
    block_d: tl.constexpr,
    sm_scale: tl.constexpr,
    save_lse: tl.constexpr,
    has_bias: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // heads
    h = pid % heads

    offs_t = tl.arange(0, block_t)
    offs_d = tl.arange(0, block_d)
    mask_t = offs_t < seq_len

    base_qkv = qkv_ptr + b * stride_qkv_b + h * stride_qkv_h
    base_bias = bias_ptr + h * block_d
    q = _load_projected_rows(base_qkv, base_bias, offs_t, offs_d, stride_qkv_t, mask_t, has_bias)
    k = _load_projected_rows(
        base_qkv + stride_qkv_3,
        base_bias + heads * block_d,
        offs_t,
        offs_d,
        stride_qkv_t,
        mask_t,
        has_bias,
    )
    v = _load_projected_rows(
        base_qkv + 2 * stride_qkv_3,
        base_bias + 2 * heads * block_d,
        offs_t,
        offs_d,
        stride_qkv_t,
        mask_t,
        has_bias,
    )

    out, lse = _attention_fwd_tile(q, k, v, mask_t, sm_scale)
    ptrs_o = (
        o_ptr + b * stride_o_b + h * stride_o_h + offs_t[:, None] * stride_o_t + offs_d[None, :]
    )
    tl.store(ptrs_o, out, mask=mask_t[:, None])

    if save_lse:
        ptrs_lse = lse_ptr + b * stride_lse_b + h * stride_lse_h + offs_t
        tl.store(ptrs_lse, lse, mask=mask_t)


@triton.jit
def _short_attn_bwd_kernel(
    qkv_ptr,
    bias_ptr,
    do_ptr,
    lse_ptr,
    dqkv_ptr,
    partial_dbias_ptr,
    stride_qkv_b,
    stride_qkv_t,
    stride_qkv_3,
    stride_qkv_h,
    stride_o_b,
    stride_o_t,
    stride_o_h,
    stride_lse_b,
    stride_lse_h,
    seq_len: tl.constexpr,
    heads: tl.constexpr,
    block_t: tl.constexpr,
    block_d: tl.constexpr,
    sm_scale: tl.constexpr,
    has_bias: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // heads
    h = pid % heads

    offs_t = tl.arange(0, block_t)
    offs_d = tl.arange(0, block_d)
    mask_t = offs_t < seq_len

    base_qkv = qkv_ptr + b * stride_qkv_b + h * stride_qkv_h
    base_bias = bias_ptr + h * block_d
    q = _load_projected_rows(base_qkv, base_bias, offs_t, offs_d, stride_qkv_t, mask_t, has_bias)
    k = _load_projected_rows(
        base_qkv + stride_qkv_3,
        base_bias + heads * block_d,
        offs_t,
        offs_d,
        stride_qkv_t,
        mask_t,
        has_bias,
    )
    v = _load_projected_rows(
        base_qkv + 2 * stride_qkv_3,
        base_bias + 2 * heads * block_d,
        offs_t,
        offs_d,
        stride_qkv_t,
        mask_t,
        has_bias,
    )

    base_o = b * stride_o_b + h * stride_o_h + offs_t[:, None] * stride_o_t + offs_d[None, :]
    do = tl.load(do_ptr + base_o, mask=mask_t[:, None], other=0.0)
    lse = tl.load(lse_ptr + b * stride_lse_b + h * stride_lse_h + offs_t, mask=mask_t, other=0.0)

    # Derive delta = sum_j P_ij * dP_ij directly in FP32 without reloading O from DRAM (-41 MB/step).
    qk = tl.dot(q, tl.trans(k)) * sm_scale
    valid = mask_t[:, None] & mask_t[None, :]
    p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)

    base_dqkv = dqkv_ptr + b * stride_qkv_b + h * stride_qkv_h
    pdb_base = partial_dbias_ptr + b * (3 * heads * block_d) + h * block_d + offs_d

    # Store each gradient immediately so dv/dq/dk never stay simultaneously live in registers.
    dv_f = tl.dot(tl.trans(p.to(tl.bfloat16)), do)
    tl.store(
        base_dqkv + 2 * stride_qkv_3 + offs_t[:, None] * stride_qkv_t + offs_d[None, :],
        dv_f.to(tl.bfloat16),
        mask=mask_t[:, None],
    )
    if has_bias:
        tl.store(
            pdb_base + 2 * (heads * block_d), tl.sum(tl.where(mask_t[:, None], dv_f, 0.0), axis=0)
        )

    dp = tl.dot(do, tl.trans(v))
    delta = tl.sum(p * dp, axis=1)
    ds = (p * (dp - tl.expand_dims(delta, 1)) * sm_scale).to(tl.bfloat16)

    dq_f = tl.dot(ds, k)
    tl.store(
        base_dqkv + 0 * stride_qkv_3 + offs_t[:, None] * stride_qkv_t + offs_d[None, :],
        dq_f.to(tl.bfloat16),
        mask=mask_t[:, None],
    )
    if has_bias:
        tl.store(
            pdb_base + 0 * (heads * block_d), tl.sum(tl.where(mask_t[:, None], dq_f, 0.0), axis=0)
        )

    dk_f = tl.dot(tl.trans(ds), q)
    tl.store(
        base_dqkv + 1 * stride_qkv_3 + offs_t[:, None] * stride_qkv_t + offs_d[None, :],
        dk_f.to(tl.bfloat16),
        mask=mask_t[:, None],
    )
    if has_bias:
        tl.store(
            pdb_base + 1 * (heads * block_d), tl.sum(tl.where(mask_t[:, None], dk_f, 0.0), axis=0)
        )


_FWD_KERNEL: Any = _short_attn_fwd_kernel
_BWD_KERNEL: Any = _short_attn_bwd_kernel


def _block_t(seq_len: int) -> int:
    return max(16, 1 << (seq_len - 1).bit_length())


@triton.jit
def _short_attn_selected_fwd_kernel(
    qkv_ptr,
    bias_ptr,
    selected_ptr,
    o_ptr,
    lse_ptr,
    stride_qkv_b,
    stride_qkv_t,
    stride_qkv_3,
    stride_qkv_h,
    stride_selected_b,
    stride_selected_p,
    stride_o_b,
    stride_o_p,
    stride_o_h,
    stride_lse_b,
    stride_lse_h,
    seq_len: tl.constexpr,
    selected_len: tl.constexpr,
    block_p: tl.constexpr,
    heads: tl.constexpr,
    block_t: tl.constexpr,
    block_d: tl.constexpr,
    sm_scale: tl.constexpr,
    save_lse: tl.constexpr,
    has_bias: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // heads
    h = pid % heads

    offs_p = tl.arange(0, block_p)
    offs_t = tl.arange(0, block_t)
    offs_d = tl.arange(0, block_d)
    mask_p = offs_p < selected_len
    mask_t = offs_t < seq_len
    rows = tl.load(
        selected_ptr + b * stride_selected_b + offs_p * stride_selected_p,
        mask=mask_p,
        other=-1,
    )
    query_rows = tl.maximum(rows, 0)
    mask_q = mask_p & (rows >= 0)

    base_qkv = qkv_ptr + b * stride_qkv_b + h * stride_qkv_h
    base_bias = bias_ptr + h * block_d
    q = _load_projected_rows(
        base_qkv, base_bias, query_rows, offs_d, stride_qkv_t, mask_q, has_bias
    )
    k = _load_projected_rows(
        base_qkv + stride_qkv_3,
        base_bias + heads * block_d,
        offs_t,
        offs_d,
        stride_qkv_t,
        mask_t,
        has_bias,
    )
    v = _load_projected_rows(
        base_qkv + 2 * stride_qkv_3,
        base_bias + 2 * heads * block_d,
        offs_t,
        offs_d,
        stride_qkv_t,
        mask_t,
        has_bias,
    )

    out, lse = _attention_fwd_tile(q, k, v, mask_t, sm_scale)
    tl.store(
        o_ptr + b * stride_o_b + h * stride_o_h + offs_p[:, None] * stride_o_p + offs_d[None, :],
        out,
        mask=mask_p[:, None],
    )
    if save_lse:
        tl.store(
            lse_ptr + b * stride_lse_b + h * stride_lse_h + offs_p,
            lse,
            mask=mask_p,
        )


@triton.jit
def _short_attn_selected_bwd_kernel(
    qkv_ptr,
    bias_ptr,
    do_ptr,
    lse_ptr,
    selected_ptr,
    inverse_ptr,
    dqkv_ptr,
    partial_dbias_ptr,
    stride_qkv_b,
    stride_qkv_t,
    stride_qkv_3,
    stride_qkv_h,
    stride_do_b,
    stride_do_p,
    stride_do_h,
    stride_selected_b,
    stride_selected_p,
    stride_inverse_b,
    stride_inverse_t,
    stride_lse_b,
    stride_lse_h,
    seq_len: tl.constexpr,
    selected_len: tl.constexpr,
    block_p: tl.constexpr,
    heads: tl.constexpr,
    block_t: tl.constexpr,
    block_d: tl.constexpr,
    sm_scale: tl.constexpr,
    has_bias: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // heads
    h = pid % heads

    offs_p = tl.arange(0, block_p)
    offs_t = tl.arange(0, block_t)
    offs_d = tl.arange(0, block_d)
    mask_p = offs_p < selected_len
    mask_t = offs_t < seq_len
    rows = tl.load(
        selected_ptr + b * stride_selected_b + offs_p * stride_selected_p,
        mask=mask_p,
        other=-1,
    )
    query_rows = tl.maximum(rows, 0)
    mask_q = mask_p & (rows >= 0)

    base_qkv = qkv_ptr + b * stride_qkv_b + h * stride_qkv_h
    base_bias = bias_ptr + h * block_d
    q = _load_projected_rows(
        base_qkv, base_bias, query_rows, offs_d, stride_qkv_t, mask_q, has_bias
    )
    k = _load_projected_rows(
        base_qkv + stride_qkv_3,
        base_bias + heads * block_d,
        offs_t,
        offs_d,
        stride_qkv_t,
        mask_t,
        has_bias,
    )
    v = _load_projected_rows(
        base_qkv + 2 * stride_qkv_3,
        base_bias + 2 * heads * block_d,
        offs_t,
        offs_d,
        stride_qkv_t,
        mask_t,
        has_bias,
    )
    lse = tl.load(lse_ptr + b * stride_lse_b + h * stride_lse_h + offs_p, mask=mask_q, other=0.0)
    grad_out = tl.load(
        do_ptr
        + b * stride_do_b
        + h * stride_do_h
        + offs_p[:, None] * stride_do_p
        + offs_d[None, :],
        mask=mask_q[:, None],
        other=0.0,
    )

    scores = tl.dot(q, tl.trans(k)) * sm_scale
    scores = tl.where(mask_t[None, :], scores, float("-inf"))
    p = tl.exp(scores - lse[:, None])
    p = tl.where(mask_q[:, None], p, 0.0)

    base_dqkv = dqkv_ptr + b * stride_qkv_b + h * stride_qkv_h
    base_dbias = partial_dbias_ptr + b * (3 * heads * block_d) + h * block_d + offs_d

    # Store each gradient immediately so dv/dq/dk never stay simultaneously live in registers.
    dv_f = tl.dot(tl.trans(p.to(tl.bfloat16)), grad_out)
    tl.store(
        base_dqkv + 2 * stride_qkv_3 + offs_t[:, None] * stride_qkv_t + offs_d[None, :],
        dv_f.to(tl.bfloat16),
        mask=mask_t[:, None],
    )
    if has_bias:
        tl.store(
            base_dbias + 2 * heads * block_d,
            tl.sum(tl.where(mask_t[:, None], dv_f, 0.0), axis=0),
        )

    dp = tl.dot(grad_out, tl.trans(v))
    delta = tl.sum(p * dp, axis=1)
    ds = (p * (dp - tl.expand_dims(delta, 1)) * sm_scale).to(tl.bfloat16)
    dq_f = tl.dot(ds, k)

    # Map selected-row gradients back through the gather's inverse map. A row may
    # store dQ only when the inverse names it, so duplicated or negative filler
    # rows can never race two stores onto the same token row. Tokens with no row
    # are zeroed because the dense path would have seen a zero output gradient.
    inverse = tl.load(
        inverse_ptr + b * stride_inverse_b + offs_t * stride_inverse_t,
        mask=mask_t,
        other=-1,
    )
    query_inverse = tl.load(
        inverse_ptr + b * stride_inverse_b + query_rows * stride_inverse_t,
        mask=mask_q,
        other=-1,
    )
    keep = mask_q & (query_inverse == offs_p)
    dq_f = tl.where(keep[:, None], dq_f, 0.0)

    tl.store(
        base_dqkv + offs_t[:, None] * stride_qkv_t + offs_d[None, :],
        0.0,
        mask=(mask_t & (inverse < 0))[:, None],
    )
    tl.store(
        base_dqkv + query_rows[:, None] * stride_qkv_t + offs_d[None, :],
        dq_f.to(tl.bfloat16),
        mask=keep[:, None],
    )
    if has_bias:
        tl.store(base_dbias, tl.sum(dq_f, axis=0))

    dk_f = tl.dot(tl.trans(ds), q)
    tl.store(
        base_dqkv + stride_qkv_3 + offs_t[:, None] * stride_qkv_t + offs_d[None, :],
        dk_f.to(tl.bfloat16),
        mask=mask_t[:, None],
    )
    if has_bias:
        tl.store(
            base_dbias + heads * block_d,
            tl.sum(tl.where(mask_t[:, None], dk_f, 0.0), axis=0),
        )


@triton_op("hydra3::short_qkv_attention_fwd", mutates_args={})
def _short_qkv_attention_fwd(
    qkv: Tensor, bias: Tensor | None, heads: int, save_lse: bool
) -> tuple[Tensor, Tensor]:
    qkv = qkv.contiguous()
    batch, seq_len, total_width = qkv.shape
    head_dim = total_width // (3 * heads)
    qkv5 = qkv.view(batch, seq_len, 3, heads, head_dim)
    out = torch.empty((batch, seq_len, heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    lse = (
        torch.empty((batch, heads, seq_len), device=qkv.device, dtype=torch.float32)
        if save_lse
        else torch.empty((1,), device=qkv.device, dtype=torch.float32)
    )
    has_bias = bias is not None
    bias_arg = bias.contiguous() if bias is not None else lse
    scale = 1.0 / math.sqrt(head_dim)
    block_t = _block_t(seq_len)
    wrap_triton(_FWD_KERNEL)[(batch * heads,)](
        qkv5,
        bias_arg,
        out,
        lse,
        qkv5.stride(0),
        qkv5.stride(1),
        qkv5.stride(2),
        qkv5.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0) if save_lse else 0,
        lse.stride(1) if save_lse else 0,
        seq_len=seq_len,
        heads=heads,
        block_t=block_t,
        block_d=head_dim,
        sm_scale=scale,
        save_lse=save_lse,
        has_bias=has_bias,
        num_warps=2 if block_t <= 64 and head_dim <= 32 else 4,
        num_stages=1,
    )
    return out.view(batch, seq_len, heads * head_dim), lse


@triton_op("hydra3::short_qkv_attention_bwd", mutates_args={})
def _short_qkv_attention_bwd(
    qkv: Tensor, bias: Tensor | None, lse: Tensor, grad_out: Tensor, heads: int
) -> tuple[Tensor, Tensor]:
    qkv = qkv.contiguous()
    grad_out = grad_out.contiguous()
    batch, seq_len, total_width = qkv.shape
    head_dim = total_width // (3 * heads)
    qkv5 = qkv.view(batch, seq_len, 3, heads, head_dim)
    do4 = grad_out.view(batch, seq_len, heads, head_dim)
    dqkv = torch.empty_like(qkv)
    dqkv5 = dqkv.view(batch, seq_len, 3, heads, head_dim)
    has_bias = bias is not None
    bias_arg = bias.contiguous() if bias is not None else lse
    partial_dbias = (
        torch.empty((batch, total_width), device=qkv.device, dtype=torch.float32)
        if has_bias
        else torch.empty((1,), device=qkv.device, dtype=torch.float32)
    )
    scale = 1.0 / math.sqrt(head_dim)
    block_t = _block_t(seq_len)
    wrap_triton(_BWD_KERNEL)[(batch * heads,)](
        qkv5,
        bias_arg,
        do4,
        lse,
        dqkv5,
        partial_dbias,
        qkv5.stride(0),
        qkv5.stride(1),
        qkv5.stride(2),
        qkv5.stride(3),
        do4.stride(0),
        do4.stride(1),
        do4.stride(2),
        lse.stride(0),
        lse.stride(1),
        seq_len=seq_len,
        heads=heads,
        block_t=block_t,
        block_d=head_dim,
        sm_scale=scale,
        has_bias=has_bias,
        num_warps=4,
        num_stages=1,
    )
    dbias = partial_dbias.sum(dim=0).to(bias.dtype) if bias is not None else partial_dbias
    return dqkv, dbias


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
    qkv, bias, heads, _save_lse = inputs
    _out, lse = output
    ctx.set_materialize_grads(False)
    if bias is not None:
        ctx.save_for_backward(qkv, bias, lse)
        ctx.has_bias = True
    else:
        ctx.save_for_backward(qkv, lse)
        ctx.has_bias = False
    ctx.heads = int(heads)


def _backward(
    ctx: Any, grad_out: Tensor | None, _grad_lse: Tensor | None
) -> tuple[Tensor | None, Tensor | None, None, None]:
    if grad_out is None:
        return None, None, None, None
    if ctx.has_bias:
        qkv, bias, lse = cast(tuple[Tensor, Tensor, Tensor], ctx.saved_tensors)
        dqkv, dbias = _short_qkv_attention_bwd(qkv, bias, lse, grad_out, int(ctx.heads))
        return dqkv, dbias, None, None
    qkv, lse = cast(tuple[Tensor, Tensor], ctx.saved_tensors)
    dqkv, _ = _short_qkv_attention_bwd(qkv, None, lse, grad_out, int(ctx.heads))
    return dqkv, None, None, None


_short_qkv_attention_fwd.register_autograd(_backward, setup_context=_setup_context)


def short_qkv_attention(qkv: Tensor, heads: int, bias: Tensor | None = None) -> Tensor:
    """Compute fused self-attention over packed [B, T, 3*H*D] BF16 projections (+ optional QKV bias)."""
    need_lse = torch.is_grad_enabled() and (
        qkv.requires_grad or (bias is not None and bias.requires_grad)
    )
    out, _ = _short_qkv_attention_fwd(qkv, bias, heads, need_lse)
    return out


@triton_op("hydra3::short_qkv_attention_selected_fwd", mutates_args={})
def _short_qkv_attention_selected_fwd(
    qkv: Tensor,
    bias: Tensor | None,
    selected: Tensor,
    inverse: Tensor,
    heads: int,
    save_lse: bool,
) -> tuple[Tensor, Tensor]:
    qkv = qkv.contiguous()
    batch, seq_len, total_width = qkv.shape
    head_dim = total_width // (3 * heads)
    capacity = selected.shape[1]
    qkv5 = qkv.view(batch, seq_len, 3, heads, head_dim)
    out = torch.empty((batch, capacity, heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    lse = (
        torch.empty((batch, heads, capacity), device=qkv.device, dtype=torch.float32)
        if save_lse
        else torch.empty((1,), device=qkv.device, dtype=torch.float32)
    )
    has_bias = bias is not None
    bias_arg = bias.contiguous() if bias is not None else lse
    scale = 1.0 / math.sqrt(head_dim)
    wrap_triton(_short_attn_selected_fwd_kernel)[(batch * heads,)](
        qkv5,
        bias_arg,
        selected,
        out,
        lse,
        qkv5.stride(0),
        qkv5.stride(1),
        qkv5.stride(2),
        qkv5.stride(3),
        selected.stride(0),
        selected.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0) if save_lse else 0,
        lse.stride(1) if save_lse else 0,
        seq_len=seq_len,
        selected_len=capacity,
        block_p=max(1, triton.next_power_of_2(capacity)),
        heads=heads,
        block_t=_block_t(seq_len),
        block_d=head_dim,
        sm_scale=scale,
        save_lse=save_lse,
        has_bias=has_bias,
        num_warps=1,
        num_stages=1,
    )
    return out.view(batch, capacity, heads * head_dim), lse


@triton_op("hydra3::short_qkv_attention_selected_bwd", mutates_args={})
def _short_qkv_attention_selected_bwd(
    qkv: Tensor,
    bias: Tensor | None,
    lse: Tensor,
    grad_out: Tensor,
    selected: Tensor,
    inverse: Tensor,
    heads: int,
) -> tuple[Tensor, Tensor]:
    qkv = qkv.contiguous()
    grad_out = grad_out.contiguous()
    batch, seq_len, total_width = qkv.shape
    head_dim = total_width // (3 * heads)
    capacity = selected.shape[1]
    qkv5 = qkv.view(batch, seq_len, 3, heads, head_dim)
    do3 = grad_out.view(batch, capacity, heads, head_dim)
    dqkv = torch.empty_like(qkv)
    dqkv5 = dqkv.view(batch, seq_len, 3, heads, head_dim)
    has_bias = bias is not None
    bias_arg = bias.contiguous() if bias is not None else lse
    partial_dbias = (
        torch.empty((batch, total_width), device=qkv.device, dtype=torch.float32)
        if has_bias
        else torch.empty((1,), device=qkv.device, dtype=torch.float32)
    )
    scale = 1.0 / math.sqrt(head_dim)
    wrap_triton(_short_attn_selected_bwd_kernel)[(batch * heads,)](
        qkv5,
        bias_arg,
        do3,
        lse,
        selected,
        inverse,
        dqkv5,
        partial_dbias,
        qkv5.stride(0),
        qkv5.stride(1),
        qkv5.stride(2),
        qkv5.stride(3),
        do3.stride(0),
        do3.stride(1),
        do3.stride(2),
        selected.stride(0),
        selected.stride(1),
        inverse.stride(0),
        inverse.stride(1),
        lse.stride(0),
        lse.stride(1),
        seq_len=seq_len,
        selected_len=capacity,
        block_p=max(1, triton.next_power_of_2(capacity)),
        heads=heads,
        block_t=_block_t(seq_len),
        block_d=head_dim,
        sm_scale=scale,
        has_bias=has_bias,
        num_warps=1,
        num_stages=1,
    )
    dbias = partial_dbias.sum(dim=0).to(bias.dtype) if bias is not None else partial_dbias
    return dqkv, dbias


def _selected_setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]
) -> None:
    qkv, bias, selected, inverse, _heads, _save_lse = inputs
    _out, lse = output
    ctx.set_materialize_grads(False)
    if bias is not None:
        ctx.save_for_backward(qkv, bias, lse, selected, inverse)
        ctx.has_bias = True
    else:
        ctx.save_for_backward(qkv, lse, selected, inverse)
        ctx.has_bias = False
    ctx.heads = int(_heads)


def _selected_backward(
    ctx: Any, grad_out: Tensor | None, _grad_lse: Tensor | None
) -> tuple[Tensor | None, Tensor | None, None, None, None, None]:
    if grad_out is None:
        return None, None, None, None, None, None
    if ctx.has_bias:
        qkv, bias, lse, selected, inverse = cast(
            tuple[Tensor, Tensor, Tensor, Tensor, Tensor], ctx.saved_tensors
        )
        dqkv, dbias = _short_qkv_attention_selected_bwd(
            qkv, bias, lse, grad_out, selected, inverse, int(ctx.heads)
        )
        return dqkv, dbias, None, None, None, None
    qkv, lse, selected, inverse = cast(tuple[Tensor, Tensor, Tensor, Tensor], ctx.saved_tensors)
    dqkv, _ = _short_qkv_attention_selected_bwd(
        qkv, None, lse, grad_out, selected, inverse, int(ctx.heads)
    )
    return dqkv, None, None, None, None, None


_short_qkv_attention_selected_fwd.register_autograd(
    _selected_backward, setup_context=_selected_setup_context
)


def selected_qkv_attention(
    qkv: Tensor,
    heads: int,
    selected: Tensor,
    inverse: Tensor,
    bias: Tensor | None = None,
) -> Tensor:
    """Attend only the rows named by ``selected`` with every key and value in context.

    ``selected`` is the gather map and ``inverse`` its matching token-to-row map.
    Output rows are returned in gather order, so callers restore full rows with
    ``select_token_rows(out, inverse, selected)``.
    """
    need_lse = torch.is_grad_enabled() and (
        qkv.requires_grad or (bias is not None and bias.requires_grad)
    )
    out, _ = _short_qkv_attention_selected_fwd(qkv, bias, selected, inverse, heads, need_lse)
    return out
