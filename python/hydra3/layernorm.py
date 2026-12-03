"""Fused BF16 LayerNorm, Residual-Add+LayerNorm, and Cat2+LayerNorm (fwd + single-pass bwd) in Triton.

Inductor's native LayerNorm backward reads full `[39936, 128]` activations and gradients TWICE
(once for `dX`, a second full DRAM pass for `dW/dB`, plus tiny combine kernels) — costing
~0.97 ms warm-L2 / 1.38 ms NCU (869 MB DRAM). Single-pass register-resident Triton backward
computes `dX` (fused with skip-connection `dx_sum` for residual blocks) and accumulates FP32
`dW/dB` in one DRAM read pass (~2.1x faster, cutting >400 MB DRAM traffic per minibatch).
All ops use ``torch.library.triton_op`` + ``wrap_triton`` so ``torch.compile(fullgraph=True)``
and CUDA graphs trace cleanly in both inference and training.
"""

from __future__ import annotations

import os
from typing import Any, cast

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

_SUPPORTED_WIDTHS = frozenset((64, 128, 256, 512))


def can_use_triton_layernorm(x: Tensor, weight: Tensor | None, bias: Tensor | None) -> bool:
    """Return whether x is eligible for the fused BF16 Triton LayerNorm path."""
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight is not None
        and bias is not None
        and x.shape[-1] in _SUPPORTED_WIDTHS
        and x.numel() > 0
    )


def can_use_triton_cat2_layernorm(
    a: Tensor, b: Tensor, weight: Tensor | None, bias: Tensor | None
) -> bool:
    """Return whether cat(a, b, dim=-1) is eligible for fused BF16 Triton Cat2-LayerNorm."""
    return (
        a.is_cuda
        and b.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.shape == b.shape
        and weight is not None
        and bias is not None
        and (2 * a.shape[-1]) in _SUPPORTED_WIDTHS
        and a.numel() > 0
    )


def can_use_triton_linear_add_layernorm(
    h: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    x_res: Tensor,
    ln_weight: Tensor | None,
    ln_bias: Tensor | None,
) -> bool:
    """Return whether Linear(h) + x_res + LayerNorm is eligible for fused BF16 epilogue."""
    n_cols, k_dim = weight.shape
    return (
        h.is_cuda
        and x_res.is_cuda
        and h.dtype == torch.bfloat16
        and x_res.dtype == torch.bfloat16
        and bias is not None
        and ln_weight is not None
        and ln_bias is not None
        and n_cols in _SUPPORTED_WIDTHS
        and n_cols <= 256
        and k_dim >= 32
        and k_dim % 32 == 0
        and h.shape[-1] == k_dim
        and x_res.shape[-1] == n_cols
        and h.numel() > 0
    )


@triton.jit
def _gelu_exact(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865475))


@triton.jit
def _gelu_grad(x):
    cdf = 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865475))
    pdf = 0.3989422804014327 * tl.exp(-0.5 * x * x)
    return cdf + x * pdf


@triton.jit
def _bf16_gelu_fwd_kernel(x_ptr, y_ptr, n_elements, block_n: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * block_n + tl.arange(0, block_n)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, _gelu_exact(x).to(tl.bfloat16), mask=mask)


@triton.jit
def _linear_add_ln_fwd_kernel(
    h_ptr,
    w_ptr,
    b_ptr,
    x_res_ptr,
    ln_w_ptr,
    ln_b_ptr,
    x_out_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    m_rows,
    k_dim: tl.constexpr,
    width: tl.constexpr,
    eps: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    save_stats: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * block_m + tl.arange(0, block_m)
    offs_n = tl.arange(0, width)
    offs_k = tl.arange(0, block_k)
    mask_m = offs_m < m_rows

    acc = tl.zeros((block_m, width), dtype=tl.float32)
    h_ptrs = h_ptr + offs_m[:, None] * k_dim + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * k_dim + offs_k[None, :]
    for _ in range(0, k_dim, block_k):
        a = tl.load(h_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        h_ptrs += block_k
        w_ptrs += block_k

    bias = tl.load(b_ptr + offs_n).to(tl.float32)
    delta_bf16 = (acc + bias[None, :]).to(tl.bfloat16)
    out_offs = offs_m[:, None] * width + offs_n[None, :]
    x_res = tl.load(x_res_ptr + out_offs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    summed_bf16 = (x_res + delta_bf16.to(tl.float32)).to(tl.bfloat16)
    tl.store(x_out_ptr + out_offs, summed_bf16, mask=mask_m[:, None])

    s = summed_bf16.to(tl.float32)
    mean = tl.sum(s, axis=1) / width
    diff = s - tl.expand_dims(mean, 1)
    var = tl.sum(diff * diff, axis=1) / width
    rstd = tl.rsqrt(var + eps)
    x_hat = diff * tl.expand_dims(rstd, 1)

    ln_w = tl.load(ln_w_ptr + offs_n).to(tl.float32)
    ln_b = tl.load(ln_b_ptr + offs_n).to(tl.float32)
    y = (x_hat * ln_w[None, :] + ln_b[None, :]).to(tl.bfloat16)
    tl.store(y_ptr + out_offs, y, mask=mask_m[:, None])
    if save_stats:
        tl.store(mean_ptr + offs_m, mean, mask=mask_m)
        tl.store(rstd_ptr + offs_m, rstd, mask=mask_m)


@triton.jit
def _mm_gelu_bwd_kernel(
    dy_ptr,
    w2_ptr,
    z_ptr,
    dz_ptr,
    m_rows,
    d_dim: tl.constexpr,
    ff_dim: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(m_rows, block_m)
    num_pid_n = tl.cdiv(ff_dim, block_n)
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
    mask_n = offs_n < ff_dim

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    dy_ptrs = dy_ptr + offs_m[:, None] * d_dim + offs_k[None, :]
    w2_ptrs = w2_ptr + offs_k[:, None] * ff_dim + offs_n[None, :]
    for _ in range(0, d_dim, block_k):
        a = tl.load(dy_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w2_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        dy_ptrs += block_k
        w2_ptrs += block_k * ff_dim

    z_offs = offs_m[:, None] * ff_dim + offs_n[None, :]
    z = tl.load(z_ptr + z_offs, mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    dz = (acc * _gelu_grad(z)).to(tl.bfloat16)
    tl.store(dz_ptr + z_offs, dz, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _ln_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    n_rows,
    eps: tl.constexpr,
    width: tl.constexpr,
    rows_per_block: tl.constexpr,
    save_stats: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * rows_per_block + tl.arange(0, rows_per_block)
    col_offs = tl.arange(0, width)
    row_mask = row_offs < n_rows

    ptrs = x_ptr + row_offs[:, None] * width + col_offs[None, :]
    x = tl.load(ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=1) / width
    diff = x - tl.expand_dims(mean, 1)
    var = tl.sum(diff * diff, axis=1) / width
    rstd = tl.rsqrt(var + eps)
    x_hat = diff * tl.expand_dims(rstd, 1)

    w = tl.load(w_ptr + col_offs).to(tl.float32)
    b = tl.load(b_ptr + col_offs).to(tl.float32)
    y = (x_hat * w[None, :] + b[None, :]).to(tl.bfloat16)

    tl.store(y_ptr + row_offs[:, None] * width + col_offs[None, :], y, mask=row_mask[:, None])
    if save_stats:
        tl.store(mean_ptr + row_offs, mean, mask=row_mask)
        tl.store(rstd_ptr + row_offs, rstd, mask=row_mask)


@triton.jit
def _ln_bwd_fused_kernel(
    dy_ptr,
    dx_skip_ptr,
    x_ptr,
    w_ptr,
    mean_ptr,
    rstd_ptr,
    dx_ptr,
    dw_db_ptr,
    n_rows,
    width: tl.constexpr,
    rows_per_block: tl.constexpr,
    has_skip: tl.constexpr,
    compute_db_lin: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * rows_per_block + tl.arange(0, rows_per_block)
    col_offs = tl.arange(0, width)
    row_mask = row_offs < n_rows

    offs = row_offs[:, None] * width + col_offs[None, :]
    x = tl.load(x_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    w = tl.load(w_ptr + col_offs).to(tl.float32)
    mean = tl.load(mean_ptr + row_offs, mask=row_mask, other=0.0)
    rstd = tl.load(rstd_ptr + row_offs, mask=row_mask, other=0.0)

    x_hat = (x - tl.expand_dims(mean, 1)) * tl.expand_dims(rstd, 1)
    wdy = dy * w[None, :]
    c1 = tl.sum(x_hat * wdy, axis=1) / width
    c2 = tl.sum(wdy, axis=1) / width
    dx = (wdy - x_hat * tl.expand_dims(c1, 1) - tl.expand_dims(c2, 1)) * tl.expand_dims(rstd, 1)
    if has_skip:
        dx_skip = tl.load(dx_skip_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        dx = dx + dx_skip
    tl.store(dx_ptr + offs, dx.to(tl.bfloat16), mask=row_mask[:, None])

    masked_dy = tl.where(row_mask[:, None], dy, 0.0)
    tl.atomic_add(dw_db_ptr + col_offs, tl.sum(masked_dy * x_hat, axis=0))
    tl.atomic_add(dw_db_ptr + width + col_offs, tl.sum(masked_dy, axis=0))
    if compute_db_lin:
        masked_dx = tl.where(row_mask[:, None], dx, 0.0)
        tl.atomic_add(dw_db_ptr + 2 * width + col_offs, tl.sum(masked_dx, axis=0))


@triton.jit
def _add_ln_fwd_kernel(
    x_ptr,
    delta_ptr,
    w_ptr,
    b_ptr,
    x_out_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    n_rows,
    eps: tl.constexpr,
    width: tl.constexpr,
    rows_per_block: tl.constexpr,
    save_stats: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * rows_per_block + tl.arange(0, rows_per_block)
    col_offs = tl.arange(0, width)
    row_mask = row_offs < n_rows
    offs = row_offs[:, None] * width + col_offs[None, :]

    x = tl.load(x_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    d = tl.load(delta_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    summed_bf16 = (x + d).to(tl.bfloat16)
    tl.store(x_out_ptr + offs, summed_bf16, mask=row_mask[:, None])

    s = summed_bf16.to(tl.float32)
    mean = tl.sum(s, axis=1) / width
    diff = s - tl.expand_dims(mean, 1)
    var = tl.sum(diff * diff, axis=1) / width
    rstd = tl.rsqrt(var + eps)
    x_hat = diff * tl.expand_dims(rstd, 1)

    w = tl.load(w_ptr + col_offs).to(tl.float32)
    b = tl.load(b_ptr + col_offs).to(tl.float32)
    y = (x_hat * w[None, :] + b[None, :]).to(tl.bfloat16)
    tl.store(y_ptr + offs, y, mask=row_mask[:, None])
    if save_stats:
        tl.store(mean_ptr + row_offs, mean, mask=row_mask)
        tl.store(rstd_ptr + row_offs, rstd, mask=row_mask)


@triton.jit
def _cat2_ln_fwd_kernel(
    a_ptr,
    b_ptr,
    w_ptr,
    bias_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    n_rows,
    eps: tl.constexpr,
    half_width: tl.constexpr,
    rows_per_block: tl.constexpr,
    save_stats: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * rows_per_block + tl.arange(0, rows_per_block)
    col_offs = tl.arange(0, half_width)
    row_mask = row_offs < n_rows
    full_width: tl.constexpr = 2 * half_width

    half_offs = row_offs[:, None] * half_width + col_offs[None, :]
    a = tl.load(a_ptr + half_offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    b = tl.load(b_ptr + half_offs, mask=row_mask[:, None], other=0.0).to(tl.float32)

    mean = (tl.sum(a, axis=1) + tl.sum(b, axis=1)) / full_width
    da = a - tl.expand_dims(mean, 1)
    db = b - tl.expand_dims(mean, 1)
    var = (tl.sum(da * da, axis=1) + tl.sum(db * db, axis=1)) / full_width
    rstd = tl.rsqrt(var + eps)
    rstd_col = tl.expand_dims(rstd, 1)

    wa = tl.load(w_ptr + col_offs).to(tl.float32)
    ba = tl.load(bias_ptr + col_offs).to(tl.float32)
    wb = tl.load(w_ptr + half_width + col_offs).to(tl.float32)
    bb = tl.load(bias_ptr + half_width + col_offs).to(tl.float32)

    ya = (da * rstd_col * wa[None, :] + ba[None, :]).to(tl.bfloat16)
    yb = (db * rstd_col * wb[None, :] + bb[None, :]).to(tl.bfloat16)

    out_base = y_ptr + row_offs[:, None] * full_width
    tl.store(out_base + col_offs[None, :], ya, mask=row_mask[:, None])
    tl.store(out_base + half_width + col_offs[None, :], yb, mask=row_mask[:, None])
    if save_stats:
        tl.store(mean_ptr + row_offs, mean, mask=row_mask)
        tl.store(rstd_ptr + row_offs, rstd, mask=row_mask)


@triton.jit
def _cat2_ln_bwd_kernel(
    dy_ptr,
    a_ptr,
    b_ptr,
    w_ptr,
    mean_ptr,
    rstd_ptr,
    da_ptr,
    db_out_ptr,
    dw_db_ptr,
    n_rows,
    half_width: tl.constexpr,
    rows_per_block: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * rows_per_block + tl.arange(0, rows_per_block)
    col_offs = tl.arange(0, half_width)
    row_mask = row_offs < n_rows
    full_width: tl.constexpr = 2 * half_width

    half_offs = row_offs[:, None] * half_width + col_offs[None, :]
    full_base = dy_ptr + row_offs[:, None] * full_width
    a = tl.load(a_ptr + half_offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    b = tl.load(b_ptr + half_offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    dya = tl.load(full_base + col_offs[None, :], mask=row_mask[:, None], other=0.0).to(tl.float32)
    dyb = tl.load(full_base + half_width + col_offs[None, :], mask=row_mask[:, None], other=0.0).to(
        tl.float32
    )
    wa = tl.load(w_ptr + col_offs).to(tl.float32)
    wb = tl.load(w_ptr + half_width + col_offs).to(tl.float32)
    mean = tl.load(mean_ptr + row_offs, mask=row_mask, other=0.0)
    rstd = tl.load(rstd_ptr + row_offs, mask=row_mask, other=0.0)
    mean_col = tl.expand_dims(mean, 1)
    rstd_col = tl.expand_dims(rstd, 1)

    xa_hat = (a - mean_col) * rstd_col
    xb_hat = (b - mean_col) * rstd_col
    wdya = dya * wa[None, :]
    wdyb = dyb * wb[None, :]
    c1 = (tl.sum(xa_hat * wdya, axis=1) + tl.sum(xb_hat * wdyb, axis=1)) / full_width
    c2 = (tl.sum(wdya, axis=1) + tl.sum(wdyb, axis=1)) / full_width
    c1_col = tl.expand_dims(c1, 1)
    c2_col = tl.expand_dims(c2, 1)

    da = ((wdya - xa_hat * c1_col - c2_col) * rstd_col).to(tl.bfloat16)
    db_v = ((wdyb - xb_hat * c1_col - c2_col) * rstd_col).to(tl.bfloat16)
    tl.store(da_ptr + half_offs, da, mask=row_mask[:, None])
    tl.store(db_out_ptr + half_offs, db_v, mask=row_mask[:, None])

    mdya = tl.where(row_mask[:, None], dya, 0.0)
    mdyb = tl.where(row_mask[:, None], dyb, 0.0)
    tl.atomic_add(dw_db_ptr + col_offs, tl.sum(mdya * xa_hat, axis=0))
    tl.atomic_add(dw_db_ptr + half_width + col_offs, tl.sum(mdyb * xb_hat, axis=0))
    tl.atomic_add(dw_db_ptr + full_width + col_offs, tl.sum(mdya, axis=0))
    tl.atomic_add(dw_db_ptr + full_width + half_width + col_offs, tl.sum(mdyb, axis=0))


_GELU_FWD: Any = _bf16_gelu_fwd_kernel
_LINEAR_ADD_LN_FWD: Any = _linear_add_ln_fwd_kernel
_MM_GELU_BWD: Any = _mm_gelu_bwd_kernel
_LN_FWD: Any = _ln_fwd_kernel
_LN_BWD_FUSED: Any = _ln_bwd_fused_kernel
_ADD_LN_FWD: Any = _add_ln_fwd_kernel
_CAT2_LN_FWD: Any = _cat2_ln_fwd_kernel
_CAT2_LN_BWD: Any = _cat2_ln_bwd_kernel


def _fwd_rpb_warps(width: int) -> tuple[int, int]:
    if width <= 128:
        return (32, 4)
    return (4, 4)


def _bwd_rpb_warps(width: int) -> tuple[int, int]:
    # sm_120 register-spill boundary: rpb=32, nw=4 cuts ln_bwd from 35.2 us to 26.7 us.
    if width <= 128:
        return (32, 4)
    return (16, 4)


@triton_op("hydra3::bf16_layer_norm_fwd_v2", mutates_args={})
def _bf16_layer_norm_fwd(
    x: Tensor, weight: Tensor, bias: Tensor, eps: float, save_stats: bool
) -> tuple[Tensor, Tensor, Tensor]:
    x_2d = x.contiguous().view(-1, x.shape[-1])
    n_rows, width = x_2d.shape
    y = torch.empty_like(x_2d)
    mean = (
        torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if save_stats
        else torch.empty((1,), device=x.device, dtype=torch.float32)
    )
    rstd = (
        torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if save_stats
        else torch.empty((1,), device=x.device, dtype=torch.float32)
    )
    rpb, nw = _fwd_rpb_warps(width)
    wrap_triton(_LN_FWD)[(triton.cdiv(n_rows, rpb),)](
        x_2d,
        weight.contiguous(),
        bias.contiguous(),
        y,
        mean,
        rstd,
        n_rows,
        eps=eps,
        width=width,
        rows_per_block=rpb,
        save_stats=save_stats,
        num_warps=nw,
    )
    return y.view(x.shape), mean, rstd


@triton_op("hydra3::bf16_layer_norm_bwd_v2", mutates_args={})
def _bf16_layer_norm_bwd(
    grad_y: Tensor,
    grad_skip: Tensor | None,
    x: Tensor,
    weight: Tensor,
    mean: Tensor,
    rstd: Tensor,
    compute_db_lin: bool,
) -> tuple[Tensor, Tensor]:
    dy_2d = grad_y.contiguous().view(-1, grad_y.shape[-1])
    x_2d = x.contiguous().view(-1, x.shape[-1])
    n_rows, width = x_2d.shape
    has_skip = grad_skip is not None
    skip_2d = grad_skip.contiguous().view(-1, width) if grad_skip is not None else dy_2d
    dx = torch.empty_like(x_2d)
    rows_acc = 3 if compute_db_lin else 2
    dw_db = torch.zeros((rows_acc, width), device=x.device, dtype=torch.float32)
    rpb, nw = _bwd_rpb_warps(width)
    wrap_triton(_LN_BWD_FUSED)[(triton.cdiv(n_rows, rpb),)](
        dy_2d,
        skip_2d,
        x_2d,
        weight.contiguous(),
        mean,
        rstd,
        dx,
        dw_db,
        n_rows,
        width=width,
        rows_per_block=rpb,
        has_skip=has_skip,
        compute_db_lin=compute_db_lin,
        num_warps=nw,
    )
    return dx.view(x.shape), dw_db.to(weight.dtype)


def _ln_setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]
) -> None:
    x, weight, _bias, _eps, _save_stats = inputs
    _y, mean, rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, weight, mean, rstd)


def _ln_backward(
    ctx: Any, grad_y: Tensor | None, _grad_mean: Tensor | None, _grad_rstd: Tensor | None
) -> tuple[Tensor | None, Tensor | None, Tensor | None, None, None]:
    if grad_y is None:
        return None, None, None, None, None
    x, weight, mean, rstd = cast(tuple[Tensor, Tensor, Tensor, Tensor], ctx.saved_tensors)
    dx, dw_db = _bf16_layer_norm_bwd(grad_y, None, x, weight, mean, rstd, False)
    return dx, dw_db[0], dw_db[1], None, None


_bf16_layer_norm_fwd.register_autograd(_ln_backward, setup_context=_ln_setup_context)


@triton_op("hydra3::bf16_add_layer_norm_fwd_v2", mutates_args={})
def _bf16_add_layer_norm_fwd(
    x: Tensor, delta: Tensor, weight: Tensor, bias: Tensor, eps: float, save_stats: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    x_2d = x.contiguous().view(-1, x.shape[-1])
    d_2d = delta.contiguous().view(-1, delta.shape[-1])
    n_rows, width = x_2d.shape
    x_out = torch.empty_like(x_2d)
    y = torch.empty_like(x_2d)
    mean = (
        torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if save_stats
        else torch.empty((1,), device=x.device, dtype=torch.float32)
    )
    rstd = (
        torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if save_stats
        else torch.empty((1,), device=x.device, dtype=torch.float32)
    )
    rpb, nw = _fwd_rpb_warps(width)
    wrap_triton(_ADD_LN_FWD)[(triton.cdiv(n_rows, rpb),)](
        x_2d,
        d_2d,
        weight.contiguous(),
        bias.contiguous(),
        x_out,
        y,
        mean,
        rstd,
        n_rows,
        eps=eps,
        width=width,
        rows_per_block=rpb,
        save_stats=save_stats,
        num_warps=nw,
    )
    return x_out.view(x.shape), y.view(x.shape), mean, rstd


def _add_ln_setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor, Tensor]
) -> None:
    _x, _delta, weight, _bias, _eps, _save_stats = inputs
    x_out, _y, mean, rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x_out, weight, mean, rstd)


def _add_ln_backward(
    ctx: Any,
    grad_x_out: Tensor | None,
    grad_y: Tensor | None,
    _grad_mean: Tensor | None,
    _grad_rstd: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, None, None]:
    x_out, weight, mean, rstd = cast(tuple[Tensor, Tensor, Tensor, Tensor], ctx.saved_tensors)
    if grad_y is None:
        assert grad_x_out is not None
        return grad_x_out, grad_x_out, None, None, None, None
    dx, dw_db = _bf16_layer_norm_bwd(grad_y, grad_x_out, x_out, weight, mean, rstd, False)
    return dx, dx, dw_db[0], dw_db[1], None, None


_bf16_add_layer_norm_fwd.register_autograd(_add_ln_backward, setup_context=_add_ln_setup_context)


@triton_op("hydra3::bf16_linear_add_layer_norm_fwd_v1", mutates_args={})
def _bf16_linear_add_layer_norm_fwd(
    h: Tensor,
    weight: Tensor,
    bias: Tensor,
    x_res: Tensor,
    ln_weight: Tensor,
    ln_bias: Tensor,
    eps: float,
    save_stats: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    h_2d = h.contiguous().view(-1, h.shape[-1])
    x_2d = x_res.contiguous().view(-1, x_res.shape[-1])
    m_rows, k_dim = h_2d.shape
    width = x_2d.shape[-1]
    w_bf16 = weight.to(torch.bfloat16).contiguous()
    x_out = torch.empty_like(x_2d)
    y = torch.empty_like(x_2d)
    mean = (
        torch.empty((m_rows,), device=h.device, dtype=torch.float32)
        if save_stats
        else torch.empty((1,), device=h.device, dtype=torch.float32)
    )
    rstd = (
        torch.empty((m_rows,), device=h.device, dtype=torch.float32)
        if save_stats
        else torch.empty((1,), device=h.device, dtype=torch.float32)
    )
    bm = 64
    bk = 32 if k_dim <= 128 else 64
    ns = 3 if k_dim <= 128 else 2
    wrap_triton(_LINEAR_ADD_LN_FWD)[(triton.cdiv(m_rows, bm),)](
        h_2d,
        w_bf16,
        bias.contiguous(),
        x_2d,
        ln_weight.contiguous(),
        ln_bias.contiguous(),
        x_out,
        y,
        mean,
        rstd,
        m_rows,
        k_dim=k_dim,
        width=width,
        eps=eps,
        block_m=bm,
        block_k=bk,
        save_stats=save_stats,
        num_warps=4,
        num_stages=ns,
    )
    return x_out.view(x_res.shape), y.view(x_res.shape), mean, rstd


def _linear_add_ln_setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor, Tensor]
) -> None:
    h, weight, bias, _x_res, ln_weight, _ln_bias, _eps, _save_stats = inputs
    x_out, _y, mean, rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(h, weight, x_out, ln_weight, mean, rstd)
    ctx.w_dtype = weight.dtype
    ctx.b_dtype = bias.dtype


def _linear_add_ln_backward(
    ctx: Any,
    grad_x_out: Tensor | None,
    grad_y: Tensor | None,
    _grad_mean: Tensor | None,
    _grad_rstd: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor | None, None, None]:
    h, weight, x_out, ln_weight, mean, rstd = cast(
        tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], ctx.saved_tensors
    )
    if grad_y is None:
        assert grad_x_out is not None
        dx_sum = grad_x_out
        d_ln_w = None
        d_ln_b = None
        d_lin_b = dx_sum.reshape(-1, dx_sum.shape[-1]).float().sum(dim=0).to(ctx.b_dtype)
    else:
        dx_sum, dw_db_dblin = _bf16_layer_norm_bwd(
            grad_y, grad_x_out, x_out, ln_weight, mean, rstd, True
        )
        d_ln_w = dw_db_dblin[0]
        d_ln_b = dw_db_dblin[1]
        d_lin_b = dw_db_dblin[2].to(ctx.b_dtype)
    dx_2d = dx_sum.reshape(-1, dx_sum.shape[-1])
    h_2d = h.reshape(-1, h.shape[-1])
    w_bf16 = weight.to(torch.bfloat16)
    dh = torch.mm(dx_2d, w_bf16).view(h.shape)
    dw = torch.mm(dx_2d.t(), h_2d).to(ctx.w_dtype)
    return dh, dw, d_lin_b, dx_sum, d_ln_w, d_ln_b, None, None


_bf16_linear_add_layer_norm_fwd.register_autograd(
    _linear_add_ln_backward, setup_context=_linear_add_ln_setup_context
)


@triton_op("hydra3::bf16_mm_gelu_bwd_v1", mutates_args={})
def _bf16_mm_gelu_bwd(dx_sum: Tensor, w2: Tensor, z: Tensor) -> Tensor:
    dx_2d = dx_sum.contiguous().view(-1, dx_sum.shape[-1])
    z_2d = z.contiguous().view(-1, z.shape[-1])
    w2_bf16 = w2.to(torch.bfloat16).contiguous()
    m_rows, d_dim = dx_2d.shape
    ff_dim = z_2d.shape[-1]
    dz = torch.empty_like(z_2d)
    bm = 64
    bn = 128 if ff_dim % 128 == 0 else 64
    bk = 32
    nw = 8 if bn == 128 else 4
    grid = (triton.cdiv(m_rows, bm) * triton.cdiv(ff_dim, bn),)
    wrap_triton(_MM_GELU_BWD)[grid](
        dx_2d,
        w2_bf16,
        z_2d,
        dz,
        m_rows,
        d_dim=d_dim,
        ff_dim=ff_dim,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        group_m=8,
        num_warps=nw,
        num_stages=3,
    )
    return dz.view(z.shape)


@triton_op("hydra3::bf16_gelu_linear_add_layer_norm_fwd_v1", mutates_args={})
def _bf16_gelu_linear_add_layer_norm_fwd(
    z: Tensor,
    w2: Tensor,
    b2: Tensor,
    x_res: Tensor,
    ln_weight: Tensor,
    ln_bias: Tensor,
    eps: float,
    save_stats: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    z_2d = z.contiguous().view(-1, z.shape[-1])
    x_2d = x_res.contiguous().view(-1, x_res.shape[-1])
    m_rows, k_dim = z_2d.shape
    width = x_2d.shape[-1]
    h_2d = torch.empty_like(z_2d)
    n_elems = z_2d.numel()
    wrap_triton(_GELU_FWD)[(triton.cdiv(n_elems, 1024),)](
        z_2d, h_2d, n_elems, block_n=1024, num_warps=4
    )
    w_bf16 = w2.to(torch.bfloat16).contiguous()
    x_out = torch.empty_like(x_2d)
    y = torch.empty_like(x_2d)
    mean = (
        torch.empty((m_rows,), device=z.device, dtype=torch.float32)
        if save_stats
        else torch.empty((1,), device=z.device, dtype=torch.float32)
    )
    rstd = (
        torch.empty((m_rows,), device=z.device, dtype=torch.float32)
        if save_stats
        else torch.empty((1,), device=z.device, dtype=torch.float32)
    )
    bm = 64
    bk = 32 if k_dim <= 128 else 64
    ns = 3 if k_dim <= 128 else 2
    wrap_triton(_LINEAR_ADD_LN_FWD)[(triton.cdiv(m_rows, bm),)](
        h_2d,
        w_bf16,
        b2.contiguous(),
        x_2d,
        ln_weight.contiguous(),
        ln_bias.contiguous(),
        x_out,
        y,
        mean,
        rstd,
        m_rows,
        k_dim=k_dim,
        width=width,
        eps=eps,
        block_m=bm,
        block_k=bk,
        save_stats=save_stats,
        num_warps=4,
        num_stages=ns,
    )
    return x_out.view(x_res.shape), y.view(x_res.shape), mean, rstd, h_2d


def _gelu_linear_add_ln_setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
) -> None:
    z, w2, b2, _x_res, ln_weight, _ln_bias, _eps, _save_stats = inputs
    x_out, _y, mean, rstd, h_2d = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(z, h_2d, w2, x_out, ln_weight, mean, rstd)
    ctx.w_dtype = w2.dtype
    ctx.b_dtype = b2.dtype


def _gelu_linear_add_ln_backward(
    ctx: Any,
    grad_x_out: Tensor | None,
    grad_y: Tensor | None,
    _grad_mean: Tensor | None,
    _grad_rstd: Tensor | None,
    _grad_h: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor | None, None, None]:
    z, h_2d, w2, x_out, ln_weight, mean, rstd = cast(
        tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], ctx.saved_tensors
    )
    if grad_y is None:
        assert grad_x_out is not None
        dx_sum = grad_x_out
        d_ln_w = None
        d_ln_b = None
        d_b2 = dx_sum.reshape(-1, dx_sum.shape[-1]).float().sum(dim=0).to(ctx.b_dtype)
    else:
        dx_sum, dw_db_dblin = _bf16_layer_norm_bwd(
            grad_y, grad_x_out, x_out, ln_weight, mean, rstd, True
        )
        d_ln_w = dw_db_dblin[0]
        d_ln_b = dw_db_dblin[1]
        d_b2 = dw_db_dblin[2].to(ctx.b_dtype)
    dz = _bf16_mm_gelu_bwd(dx_sum, w2, z)
    dx_2d = dx_sum.reshape(-1, dx_sum.shape[-1])
    dw2 = torch.mm(dx_2d.t(), h_2d).to(ctx.w_dtype)
    return dz, dw2, d_b2, dx_sum, d_ln_w, d_ln_b, None, None


_bf16_gelu_linear_add_layer_norm_fwd.register_autograd(
    _gelu_linear_add_ln_backward, setup_context=_gelu_linear_add_ln_setup_context
)


@triton_op("hydra3::bf16_cat2_layer_norm_fwd_v2", mutates_args={})
def _bf16_cat2_layer_norm_fwd(
    a: Tensor, b: Tensor, weight: Tensor, bias: Tensor, eps: float, save_stats: bool
) -> tuple[Tensor, Tensor, Tensor]:
    a_2d = a.contiguous().view(-1, a.shape[-1])
    b_2d = b.contiguous().view(-1, b.shape[-1])
    n_rows, half_width = a_2d.shape
    full_width = 2 * half_width
    y = torch.empty((n_rows, full_width), device=a.device, dtype=a.dtype)
    mean = (
        torch.empty((n_rows,), device=a.device, dtype=torch.float32)
        if save_stats
        else torch.empty((1,), device=a.device, dtype=torch.float32)
    )
    rstd = (
        torch.empty((n_rows,), device=a.device, dtype=torch.float32)
        if save_stats
        else torch.empty((1,), device=a.device, dtype=torch.float32)
    )
    rpb, nw = _fwd_rpb_warps(full_width)
    wrap_triton(_CAT2_LN_FWD)[(triton.cdiv(n_rows, rpb),)](
        a_2d,
        b_2d,
        weight.contiguous(),
        bias.contiguous(),
        y,
        mean,
        rstd,
        n_rows,
        eps=eps,
        half_width=half_width,
        rows_per_block=rpb,
        save_stats=save_stats,
        num_warps=nw,
    )
    return y.view(*a.shape[:-1], full_width), mean, rstd


@triton_op("hydra3::bf16_cat2_layer_norm_bwd_v2", mutates_args={})
def _bf16_cat2_layer_norm_bwd(
    grad_y: Tensor, a: Tensor, b: Tensor, weight: Tensor, mean: Tensor, rstd: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    a_2d = a.contiguous().view(-1, a.shape[-1])
    b_2d = b.contiguous().view(-1, b.shape[-1])
    n_rows, half_width = a_2d.shape
    full_width = 2 * half_width
    dy_2d = grad_y.contiguous().view(-1, full_width)
    da = torch.empty_like(a_2d)
    db_out = torch.empty_like(b_2d)
    dw_db = torch.zeros((2, full_width), device=a.device, dtype=torch.float32)
    rpb, nw = _bwd_rpb_warps(full_width)
    wrap_triton(_CAT2_LN_BWD)[(triton.cdiv(n_rows, rpb),)](
        dy_2d,
        a_2d,
        b_2d,
        weight.contiguous(),
        mean,
        rstd,
        da,
        db_out,
        dw_db,
        n_rows,
        half_width=half_width,
        rows_per_block=rpb,
        num_warps=nw,
    )
    return da.view(a.shape), db_out.view(b.shape), dw_db.to(weight.dtype)


def _cat2_ln_setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]
) -> None:
    a, b, weight, _bias, _eps, _save_stats = inputs
    _y, mean, rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(a, b, weight, mean, rstd)


def _cat2_ln_backward(
    ctx: Any, grad_y: Tensor | None, _grad_mean: Tensor | None, _grad_rstd: Tensor | None
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, None, None]:
    if grad_y is None:
        return None, None, None, None, None, None
    a, b, weight, mean, rstd = cast(tuple[Tensor, Tensor, Tensor, Tensor, Tensor], ctx.saved_tensors)
    da, db_out, dw_db = _bf16_cat2_layer_norm_bwd(grad_y, a, b, weight, mean, rstd)
    return da, db_out, dw_db[0], dw_db[1], None, None


_bf16_cat2_layer_norm_fwd.register_autograd(_cat2_ln_backward, setup_context=_cat2_ln_setup_context)


def triton_bf16_layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float) -> Tensor:
    """Compute BF16-I/O LayerNorm with FP32 statistics via Triton (fwd + single-pass bwd)."""
    save_stats = torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad or bias.requires_grad
    )
    y, _, _ = _bf16_layer_norm_fwd(x, weight, bias, eps, save_stats)
    return y


def triton_bf16_add_layer_norm(
    x: Tensor, delta: Tensor, weight: Tensor, bias: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    """Fused residual add + BF16 LayerNorm (fwd + single-pass bwd): returns (x + delta, LN(x + delta))."""
    save_stats = torch.is_grad_enabled() and (
        x.requires_grad or delta.requires_grad or weight.requires_grad or bias.requires_grad
    )
    x_out, y, _, _ = _bf16_add_layer_norm_fwd(x, delta, weight, bias, eps, save_stats)
    return x_out, y


def triton_bf16_linear_add_layer_norm(
    h: Tensor,
    weight: Tensor,
    bias: Tensor,
    x_res: Tensor,
    ln_weight: Tensor,
    ln_bias: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Fused Linear + residual add + LayerNorm fwd, with free bias-grad in single-pass LN bwd."""
    save_stats = torch.is_grad_enabled() and (
        h.requires_grad
        or weight.requires_grad
        or bias.requires_grad
        or x_res.requires_grad
        or ln_weight.requires_grad
        or ln_bias.requires_grad
    )
    x_out, y, _, _ = _bf16_linear_add_layer_norm_fwd(
        h, weight, bias, x_res, ln_weight, ln_bias, eps, save_stats
    )
    return x_out, y


def triton_bf16_gelu_linear_add_layer_norm(
    z: Tensor,
    w2: Tensor,
    b2: Tensor,
    x_res: Tensor,
    ln_weight: Tensor,
    ln_bias: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Fused GELU + Linear + residual add + LayerNorm fwd, with fused (dx@W2)*gelu'(z) bwd."""
    save_stats = torch.is_grad_enabled() and (
        z.requires_grad
        or w2.requires_grad
        or b2.requires_grad
        or x_res.requires_grad
        or ln_weight.requires_grad
        or ln_bias.requires_grad
    )
    x_out, y, _, _, _ = _bf16_gelu_linear_add_layer_norm_fwd(
        z, w2, b2, x_res, ln_weight, ln_bias, eps, save_stats
    )
    return x_out, y


def triton_bf16_cat2_layer_norm(
    a: Tensor, b: Tensor, weight: Tensor, bias: Tensor, eps: float
) -> Tensor:
    """Fused last-dim concat(a, b) + BF16 LayerNorm (fwd + single-pass bwd) without materializing cat."""
    save_stats = torch.is_grad_enabled() and (
        a.requires_grad or b.requires_grad or weight.requires_grad or bias.requires_grad
    )
    y, _, _ = _bf16_cat2_layer_norm_fwd(a, b, weight, bias, eps, save_stats)
    return y
