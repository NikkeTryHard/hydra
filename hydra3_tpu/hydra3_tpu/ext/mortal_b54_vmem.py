"""Vertically fused VMEM-resident Pallas Mosaic TPU v6e-1 kernel for Mortal v4 (`b54c256`).

Keeps the entire FP32 residual stream `[B_tile, 34, 256]` resident in VMEM across all 54
pre-activation residual blocks (zero HBM activation round-trips across 54 blocks), using:
- Full-cohort fused 3-tap Conv1d GEMM (`[M, 256] @ [256, 768]`) using native hardware 6-pass
  FP32 (`HIGHEST`), 3-pass TF32 (`HIGH`), or BF16 (`DEFAULT`) with 1x weight HBM DMA
  (`1.50 MiB`/block), 1x VMEM weight load per conv, and zero inner `scf.for` barriers inside
  the block body so Mosaic's LLO scheduler overlaps `MXU(A) || VPU(B)` <-> `MXU(B) || VPU(A)`
  continuously across base-pointer-disjoint cohorts (`bt_c=64/32/16/8`).
- Single-block `lax.fori_loop(0, num_blocks, ...)` with dynamic `slot = blk & 1` weight ring
  (2x smaller IMEM than duplicated pair loops) plus compact looped Prologue A and Epilogue B.
- VREG-safe `v = min(16, bt_c)` VPU chunks (`<= 21` peak live VREGs, zero VPU spills) and
  register-fused ChannelAttention (`conv1` shift-add + avg/max reduce -> 16-ch MLP with fused
  `sa || sm` Mish -> `vtanh` sigmoid gate with zero `ca_in` VMEM scratch).
- Optional fused `stem_3tap=True` prologue ingesting `[n_tiles, 2, 34*bt_c, 768]` directly from
  `mortal_v4_stem_packed` into `y3` scratch, eliminating all XLA stem tap-shift HBM round-trips.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..kernels import make_tpu_compiler_params, pl, pltpu

MORTAL_SEQ_LEN = 34
MORTAL_CONV_CH = 256
MORTAL_NUM_BLOCKS = 54
MORTAL_CA_HIDDEN = 16
MORTAL_CA_PAD = 128
MORTAL_IN_CH = 1012
MORTAL_PACKED_BIN_CH = 931
MORTAL_PACKED_BIN_WORDS = (MORTAL_PACKED_BIN_CH + 31) // 32  # 30
MORTAL_PACKED_BIN_BITS = MORTAL_PACKED_BIN_WORDS * 32  # 960
MORTAL_PACKED_CONT_CH = MORTAL_IN_CH - MORTAL_PACKED_BIN_CH  # 81
_LOG2E = 1.4426950408889634
_INV_SEQ_LEN = 1.0 / float(MORTAL_SEQ_LEN)

# Exact disjoint partition of channels [0..1011] matching ext_mortal_tpu.hpp::kPackedChanMap.
# Tuple format: (is_cont, dst_start, dst_end, src_start, src_end).
MORTAL_PACKED_SEGMENTS: tuple[tuple[bool, int, int, int, int], ...] = (
    (False, 0, 7, 0, 7),
    (True, 7, 15, 0, 8),
    (False, 15, 23, 7, 15),
    (True, 23, 25, 8, 10),
    (False, 25, 27, 15, 17),
    (True, 27, 28, 10, 11),
    (False, 28, 131, 17, 120),
    (True, 131, 132, 11, 12),
    (False, 132, 324, 120, 312),
    (True, 324, 327, 12, 15),
    (False, 327, 519, 312, 504),
    (True, 519, 522, 15, 18),
    (False, 522, 714, 504, 696),
    (True, 714, 723, 18, 27),
    (False, 723, 835, 696, 808),
    (True, 835, 836, 27, 28),
    (False, 836, 889, 808, 861),
    (True, 889, 891, 28, 30),
    (False, 891, 961, 861, 931),
    (True, 961, 1012, 30, 81),
)


def _build_packed_channel_indices() -> tuple[np.ndarray, np.ndarray]:
    """Return canonical channel indices `(bin_idx[931], cont_idx[81])` in packed order."""
    bin_idx = np.empty((MORTAL_PACKED_BIN_CH,), dtype=np.int32)
    cont_idx = np.empty((MORTAL_PACKED_CONT_CH,), dtype=np.int32)
    for is_cont, dst_lo, dst_hi, src_lo, src_hi in MORTAL_PACKED_SEGMENTS:
        vals = np.arange(dst_lo, dst_hi, dtype=np.int32)
        if is_cont:
            cont_idx[src_lo:src_hi] = vals
        else:
            bin_idx[src_lo:src_hi] = vals
    return bin_idx, cont_idx


_PACKED_BIN_IDX_NP, _PACKED_CONT_IDX_NP = _build_packed_channel_indices()


def _dot_kwargs_for_precision(precision: str) -> dict[str, Any]:
    if precision == "fp32":
        return {"precision": lax.Precision.HIGHEST, "preferred_element_type": jnp.float32}
    if precision == "tf32":
        return {"precision": lax.Precision.HIGH, "preferred_element_type": jnp.float32}
    if precision == "bf16":
        return {"precision": lax.Precision.DEFAULT, "preferred_element_type": jnp.float32}
    raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'tf32', or 'bf16'")


def _split_f32_bf16x3(arr: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact 24-bit 0-ULP split of FP32 tensor into `(hi, mid, lo)` BF16 planes."""
    x = arr.astype(jnp.float32)
    hi = x.astype(jnp.bfloat16)
    r1 = x - hi.astype(jnp.float32)
    mid = r1.astype(jnp.bfloat16)
    lo = (r1 - mid.astype(jnp.float32)).astype(jnp.bfloat16)
    return hi, mid, lo


def pack_mortal_stem_split_weights(stem_w: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Permute `stem_w [3, 1012, 256]` into exact zero-concat `(stem_w_bin_3, stem_w_cont)`.

    Because binary observation channels are exact `{0.0, 1.0}`, splitting `w_bin` into 3 BF16
    planes `[w_lo, w_mid, w_hi]` (24-bit mantissa = 0 ULP weight error) and contracting against
    `obs_bin.astype(bf16)` executes in 3 BF16 passes (2x faster than 6-pass FP32 `HIGHEST`) with
    bit-exact FP32 accuracy. Rows `931..959` are zero-padded to align with `30 * 32 = 960` bits.
    """
    w_fused = jnp.transpose(stem_w.astype(jnp.float32), (1, 0, 2)).reshape(
        MORTAL_IN_CH, 3 * MORTAL_CONV_CH
    )
    w_bin = w_fused[jnp.asarray(_PACKED_BIN_IDX_NP), :]
    pad_rows = MORTAL_PACKED_BIN_BITS - MORTAL_PACKED_BIN_CH
    w_bin_pad = jnp.pad(w_bin, ((0, pad_rows), (0, 0)))
    w_hi, w_mid, w_lo = _split_f32_bf16x3(w_bin_pad)
    stem_w_bin_3 = jnp.stack([w_lo, w_mid, w_hi], axis=0)  # [3, 960, 768] bf16
    stem_w_cont = w_fused[jnp.asarray(_PACKED_CONT_IDX_NP), :]  # [81, 768] f32
    return stem_w_bin_3, stem_w_cont


class MortalB54VmemWeights(NamedTuple):
    """Pre-packed TPU-aligned HBM/VMEM weights (pure JAX pytree) for Mortal v4 Pallas + stem."""

    conv_w: jax.Array  # [54, 2, 256, 768] mat_dtype (0 = conv0 [W0|W1|W2], 1 = conv1 [W0|W1|W2])
    ca_fc0_w: jax.Array  # [54, 16, 256] f32 (transposed fc0.weight^T, zero 16->128 padding)
    ca_fc1_w: jax.Array  # [54, 16, 256] f32 (fc1.weight^T, zero 16->128 padding)
    ca_fc0_b: jax.Array  # [54, 16, 128] f32 (broadcast across 128 lanes for aligned VMEM loads)
    vecs: jax.Array  # [54, 8, 256] f32 (rows 0..4 = bn0_s, bn0_b, bn1_s, bn1_b, 2 * ca_fc1_b)
    stem_w_bin_3: jax.Array  # [3, 960, 768] bf16 ([w_lo, w_mid, w_hi] pre-permuted packed order)
    stem_w_cont: jax.Array  # [81, 768] f32 (pre-permuted continuous stem taps)


def pack_mortal_b54_vmem_weights(
    params: Any,
    *,
    precision: str = "fp32",
) -> MortalB54VmemWeights:
    """Pack `MortalV4Params` into `(8, 128)`-aligned fused 3-tap HBM/VMEM tensors."""
    _dot_kwargs_for_precision(precision)
    mat_dtype = jnp.bfloat16 if precision == "bf16" else jnp.float32
    c0 = jnp.transpose(params.conv0_w.astype(mat_dtype), (0, 2, 1, 3)).reshape(
        MORTAL_NUM_BLOCKS, MORTAL_CONV_CH, 3 * MORTAL_CONV_CH
    )
    c1 = jnp.transpose(params.conv1_w.astype(mat_dtype), (0, 2, 1, 3)).reshape(
        MORTAL_NUM_BLOCKS, MORTAL_CONV_CH, 3 * MORTAL_CONV_CH
    )
    conv_w = jnp.stack([c0, c1], axis=1)  # [54, 2, 256, 768] mat_dtype
    ca_fc0_w = jnp.swapaxes(params.ca_fc0_w.astype(jnp.float32), 1, 2)  # [54, 16, 256]
    ca_fc1_w = params.ca_fc1_w.astype(jnp.float32)  # [54, 16, 256]
    ca_fc0_b = jnp.broadcast_to(
        params.ca_fc0_b.astype(jnp.float32)[:, :, None],
        (MORTAL_NUM_BLOCKS, MORTAL_CA_HIDDEN, MORTAL_CA_PAD),
    )
    zeros_256 = jnp.zeros((MORTAL_NUM_BLOCKS, MORTAL_CONV_CH), dtype=jnp.float32)
    vecs = jnp.stack(
        [
            params.bn0_scale.astype(jnp.float32),
            params.bn0_shift.astype(jnp.float32),
            params.bn1_scale.astype(jnp.float32),
            params.bn1_shift.astype(jnp.float32),
            params.ca_fc1_b.astype(jnp.float32) * jnp.float32(2.0),
            zeros_256,
            zeros_256,
            zeros_256,
        ],
        axis=1,
    )
    stem_w_bin_3, stem_w_cont = pack_mortal_stem_split_weights(params.stem_w)
    return MortalB54VmemWeights(
        conv_w=conv_w,
        ca_fc0_w=ca_fc0_w,
        ca_fc1_w=ca_fc1_w,
        ca_fc0_b=ca_fc0_b,
        vecs=vecs,
        stem_w_bin_3=stem_w_bin_3,
        stem_w_cont=stem_w_cont,
    )


def _mish_vpu(x: jax.Array) -> jax.Array:
    """Numerically stable 2-SFU FP32 Mish matching PyTorch/CUDA to <= 1.9e-6."""
    xc = jnp.minimum(x, jnp.float32(12.0))
    e = jnp.exp2(xc * jnp.float32(_LOG2E))
    t = e * (e + jnp.float32(2.0))
    return x * (t * lax.reciprocal(t + jnp.float32(2.0)))


def _fast_sigmoid_tanh(x: jax.Array) -> jax.Array:
    """Single-EUP-op TPU v6e hardware `vtanh` sigmoid (`<= 1e-7` err, eliminates `exp + div`)."""
    return jnp.float32(0.5) * jnp.tanh(jnp.float32(0.5) * x) + jnp.float32(0.5)


def choose_mortal_bt_c(B: int, bt_c_override: int | None = None) -> int:
    """Select per-cohort batch size `bt_c` (`B_tile = 2 * bt_c`) aligned to TPU sublanes.

    Defaults to `bt_c = 64` (`B_tile = 128`, `M = 2176`, `27.0 MiB` VMEM) for all `B % 128 == 0`
    (covering `B = 128 / 256 / 512 / 640 / 768 / 1024`), `bt_c = 32` for `B % 64 == 0`,
    `bt_c = 16` for `B % 32 == 0` (`B = 32` Pass-2 single tile), and `bt_c = 8` for `B % 16 == 0`.
    """
    if bt_c_override is not None:
        bt_c = int(bt_c_override)
        if bt_c <= 0 or bt_c % 8 != 0:
            raise ValueError(f"bt_c must be a positive multiple of 8, got {bt_c}")
        if B % (2 * bt_c) != 0:
            raise ValueError(f"Batch B={B} must be divisible by B_tile=2*bt_c={2 * bt_c}")
        return bt_c
    if B % 128 == 0:
        return 64
    if B % 64 == 0:
        return 32
    if B % 32 == 0:
        return 16
    if B % 16 == 0:
        return 8
    raise ValueError(f"mortal_b54_pallas requires B divisible by 16, got B={B}")


def estimate_mortal_vmem_mib(bt_c: int, *, precision: str = "fp32") -> dict[str, float]:
    """Return explicit VMEM breakdown in MiB for a given `bt_c` and `precision`."""
    _dot_kwargs_for_precision(precision)
    mat_b = 2 if precision == "bf16" else 4
    m_c = MORTAL_SEQ_LEN * bt_c
    mib = float(1024 * 1024)
    cohort_bytes = (
        m_c * MORTAL_CONV_CH * 4  # x
        + m_c * MORTAL_CONV_CH * mat_b  # u
        + m_c * (3 * MORTAL_CONV_CH) * 4  # y3 (also holds h1 in-place in cols 256:512)
    )
    conv_ring_bytes = 2 * 2 * MORTAL_CONV_CH * (3 * MORTAL_CONV_CH) * mat_b
    pinned_bytes = (
        MORTAL_NUM_BLOCKS * MORTAL_CA_HIDDEN * MORTAL_CONV_CH * 4  # ca_fc0_w
        + MORTAL_NUM_BLOCKS * MORTAL_CA_HIDDEN * MORTAL_CONV_CH * 4  # ca_fc1_w
        + MORTAL_NUM_BLOCKS * MORTAL_CA_HIDDEN * MORTAL_CA_PAD * 4  # ca_fc0_b
        + MORTAL_NUM_BLOCKS * 8 * MORTAL_CONV_CH * 4  # vecs
    )
    explicit_mib = (2 * cohort_bytes + conv_ring_bytes + pinned_bytes) / mib
    with_db_mib = explicit_mib + pinned_bytes / mib
    return {
        "cohorts_mib": (2 * cohort_bytes) / mib,
        "conv_ring_mib": conv_ring_bytes / mib,
        "pinned_weights_mib": pinned_bytes / mib,
        "explicit_total_mib": explicit_mib,
        "worst_case_with_db_mib": with_db_mib,
    }


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


class _CohortBufs(NamedTuple):
    """Base-pointer-disjoint VMEM scratch refs for one cohort (`bt_c` games)."""

    x: Any  # [34 * bt_c, 256] f32 residual stream
    u: Any  # [34 * bt_c, 256] mat_dtype post-(BN+Mish) input
    y3: Any  # [34 * bt_c, 768] f32 fused 3-tap conv output; cols 256:512 hold h1 in-place


def _run_mortal_b54_pallas_kernel(
    x_tiled: jax.Array,  # [n_tiles, 2, 34 * bt_c, 256] or [..., 768] when stem_3tap=True
    w: MortalB54VmemWeights,
    *,
    precision: str,
    bt_c: int,
    num_blocks: int = MORTAL_NUM_BLOCKS,
    stem_3tap: bool = False,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    if num_blocks <= 0 or num_blocks > MORTAL_NUM_BLOCKS:
        raise ValueError(
            f"num_blocks must be an integer in [1, {MORTAL_NUM_BLOCKS}], got {num_blocks}"
        )
    bt_c = int(bt_c)
    if bt_c <= 0 or bt_c % 8 != 0:
        raise ValueError(f"bt_c must be a positive multiple of 8, got {bt_c}")
    n_tiles = int(x_tiled.shape[0])
    m_c = MORTAL_SEQ_LEN * bt_c
    mat_dtype = jnp.bfloat16 if precision == "bf16" else jnp.float32
    dot_kw = _dot_kwargs_for_precision(precision)
    v = 16 if (bt_c % 16 == 0) else 8
    n_sub = bt_c // v
    interior_rows = (MORTAL_SEQ_LEN - 2) * bt_c  # 32 * bt_c
    # Keep single dot_general <= 6.38 MiB output ([2176, 768]): 1 call for bt_c<=64, 2 for bt_c>64.
    mxu_ranges: tuple[tuple[int, int], ...] = (
        ((0, m_c),) if bt_c <= 64 else ((0, 17 * bt_c), (17 * bt_c, m_c))
    )

    def _mxu_conv(c: _CohortBufs, w_ref: Any) -> None:
        """Full-cohort native Conv1d GEMM (`1x` weight load, zero inner `scf.for` barriers)."""
        w_val = w_ref[...]
        for r0, r1 in mxu_ranges:
            c.y3[r0:r1, :] = lax.dot_general(
                c.u[r0:r1, :],
                w_val,
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )

    def _vpu_prologue_loop(c: _CohortBufs, bn_s: jax.Array, bn_b: jax.Array) -> None:
        """Compact looped prologue (`bn0_mish` or fused `stem3 + bn0_mish`) for minimal IMEM."""
        if stem_3tap:
            r_last = (MORTAL_SEQ_LEN - 1) * bt_c

            def _edge_body(si: Any, _: None) -> None:
                off = si * v
                hv0 = c.y3[pl.ds(off, v), 256:512] + c.y3[pl.ds(bt_c + off, v), 512:768]
                c.x[pl.ds(off, v), :] = hv0
                c.u[pl.ds(off, v), :] = _mish_vpu(hv0 * bn_s + bn_b).astype(mat_dtype)
                r = r_last + off
                hv33 = c.y3[pl.ds(r - bt_c, v), 0:256] + c.y3[pl.ds(r, v), 256:512]
                c.x[pl.ds(r, v), :] = hv33
                c.u[pl.ds(r, v), :] = _mish_vpu(hv33 * bn_s + bn_b).astype(mat_dtype)

            lax.fori_loop(0, n_sub, _edge_body, None)

            def _stem_body(i: Any, _: None) -> None:
                r = bt_c + i * v
                hv = (c.y3[pl.ds(r - bt_c, v), 0:256] + c.y3[pl.ds(r, v), 256:512]) + c.y3[
                    pl.ds(r + bt_c, v), 512:768
                ]
                c.x[pl.ds(r, v), :] = hv
                c.u[pl.ds(r, v), :] = _mish_vpu(hv * bn_s + bn_b).astype(mat_dtype)

            lax.fori_loop(0, interior_rows // v, _stem_body, None)
        else:

            def _bn_body(i: Any, _: None) -> None:
                r = i * v
                xv = c.x[pl.ds(r, v), :]
                c.u[pl.ds(r, v), :] = _mish_vpu(xv * bn_s + bn_b).astype(mat_dtype)

            lax.fori_loop(0, m_c // v, _bn_body, None)

    def _vpu_conv0_bn1_mish(c: _CohortBufs, bn1_s: jax.Array, bn1_b: jax.Array) -> None:
        """Flat-unrolled `v`-row conv0 shift-add + BN1 + Mish (`<= 16` VREGs, zero `scf.for`)."""
        for r in range(0, bt_c, v):
            hv0 = c.y3[r : r + v, 256:512] + c.y3[r + bt_c : r + bt_c + v, 512:768]
            c.u[r : r + v, :] = _mish_vpu(hv0 * bn1_s + bn1_b).astype(mat_dtype)
        for r in range(bt_c, (MORTAL_SEQ_LEN - 1) * bt_c, v):
            hv = (c.y3[r - bt_c : r - bt_c + v, 0:256] + c.y3[r : r + v, 256:512]) + c.y3[
                r + bt_c : r + bt_c + v, 512:768
            ]
            c.u[r : r + v, :] = _mish_vpu(hv * bn1_s + bn1_b).astype(mat_dtype)
        r_last = (MORTAL_SEQ_LEN - 1) * bt_c
        for off in range(0, bt_c, v):
            r = r_last + off
            hv33 = c.y3[r - bt_c : r - bt_c + v, 0:256] + c.y3[r : r + v, 256:512]
            c.u[r : r + v, :] = _mish_vpu(hv33 * bn1_s + bn1_b).astype(mat_dtype)

    def _vpu_reduce_and_ca_sub(
        c: _CohortBufs,
        sub: Any,
        blk: Any,
        ca_fc0_w_vmem: Any,
        ca_fc1_w_vmem: Any,
        ca_fc0_b_vmem: Any,
        fc1_b_2x: jax.Array,
        *,
        loop_p: bool = False,
    ) -> jax.Array:
        """Fused `conv1` shift-add + in-place `h1` + avg/max reduce + CA MLP -> gate `(v, 256)`."""
        inv_l = jnp.float32(_INV_SEQ_LEN)
        hv0 = c.y3[pl.ds(sub, v), 256:512] + c.y3[pl.ds(bt_c + sub, v), 512:768]
        c.y3[pl.ds(sub, v), 256:512] = hv0
        if loop_p:

            def _p_red_body(
                p: Any, carry: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array]:
                s_c, m_c_acc = carry
                row = p * bt_c + sub
                hv = (c.y3[pl.ds(row - bt_c, v), 0:256] + c.y3[pl.ds(row, v), 256:512]) + c.y3[
                    pl.ds(row + bt_c, v), 512:768
                ]
                c.y3[pl.ds(row, v), 256:512] = hv
                return s_c + hv, jnp.maximum(m_c_acc, hv)

            s_acc, m_acc = lax.fori_loop(1, MORTAL_SEQ_LEN - 1, _p_red_body, (hv0, hv0))
        else:
            s_acc = hv0
            m_acc = hv0
            for p in range(1, MORTAL_SEQ_LEN - 1):
                row = p * bt_c + sub
                hv = (c.y3[pl.ds(row - bt_c, v), 0:256] + c.y3[pl.ds(row, v), 256:512]) + c.y3[
                    pl.ds(row + bt_c, v), 512:768
                ]
                c.y3[pl.ds(row, v), 256:512] = hv
                s_acc = s_acc + hv
                m_acc = jnp.maximum(m_acc, hv)
        r33 = (MORTAL_SEQ_LEN - 1) * bt_c + sub
        hv33 = c.y3[pl.ds(r33 - bt_c, v), 0:256] + c.y3[pl.ds(r33, v), 256:512]
        c.y3[pl.ds(r33, v), 256:512] = hv33
        avg = (s_acc + hv33) * inv_l
        mx = jnp.maximum(m_acc, hv33)

        # Keep avg & max live in 8 VREGs -> run 16-ch CA MLP directly with zero `ca_in` VMEM.
        a0 = avg[:, 0:128]
        a1 = avg[:, 128:256]
        m0 = mx[:, 0:128]
        m1 = mx[:, 128:256]
        acc0 = jnp.broadcast_to(fc1_b_2x[:, 0:128], (v, 128))
        acc1 = jnp.broadcast_to(fc1_b_2x[:, 128:256], (v, 128))
        for h_base in (0, 8):
            w0_8 = ca_fc0_w_vmem[blk, h_base : h_base + 8, :]
            w1_8 = ca_fc1_w_vmem[blk, h_base : h_base + 8, :]
            b0_8 = ca_fc0_b_vmem[blk, h_base : h_base + 8, :]
            for hi in range(8):
                w0_0 = w0_8[hi : hi + 1, 0:128]
                w0_1 = w0_8[hi : hi + 1, 128:256]
                b0_h = b0_8[hi : hi + 1, :]
                sa = jnp.sum(a0 * w0_0 + a1 * w0_1, axis=1, keepdims=True) + b0_h
                sm = jnp.sum(m0 * w0_0 + m1 * w0_1, axis=1, keepdims=True) + b0_h
                m_am = _mish_vpu(jnp.concatenate([sa, sm], axis=1))
                s_h = m_am[:, 0:128] + m_am[:, 128:256]
                acc0 = acc0 + s_h * w1_8[hi : hi + 1, 0:128]
                acc1 = acc1 + s_h * w1_8[hi : hi + 1, 128:256]
        return jnp.concatenate([_fast_sigmoid_tanh(acc0), _fast_sigmoid_tanh(acc1)], axis=1)

    def _vpu_tail_flat(
        c: _CohortBufs,
        blk: Any,
        ca_fc0_w_vmem: Any,
        ca_fc1_w_vmem: Any,
        ca_fc0_b_vmem: Any,
        fc1_b_2x: jax.Array,
        nxt_bn0_s: jax.Array,
        nxt_bn0_b: jax.Array,
    ) -> None:
        """Flat-unrolled `conv1 reduce + CA MLP + resadd + next bn0` (`<= 21` VREGs, zero `scf.for`)."""
        for sub in range(0, bt_c, v):
            g = _vpu_reduce_and_ca_sub(
                c, sub, blk, ca_fc0_w_vmem, ca_fc1_w_vmem, ca_fc0_b_vmem, fc1_b_2x, loop_p=False
            )
            for p in range(MORTAL_SEQ_LEN):
                row = p * bt_c + sub
                nx = c.x[row : row + v, :] + c.y3[row : row + v, 256:512] * g
                c.x[row : row + v, :] = nx
                c.u[row : row + v, :] = _mish_vpu(nx * nxt_bn0_s + nxt_bn0_b).astype(mat_dtype)

    def _kernel(
        x_in_hbm: Any,
        conv_w_hbm: Any,
        ca_fc0_w_vmem: Any,
        ca_fc1_w_vmem: Any,
        ca_fc0_b_vmem: Any,
        vecs_vmem: Any,
        x_out_hbm: Any,
        # Cohort A scratch
        x_a: Any,
        u_a: Any,
        y3_a: Any,
        # Cohort B scratch
        x_b: Any,
        u_b: Any,
        y3_b: Any,
        # Double-buffered fused conv weight ring + DMA semaphores
        conv_ring: Any,
        w_sems: Any,
        io_sems: Any,
    ) -> None:
        ti = pl.program_id(0)
        ca = _CohortBufs(x_a, u_a, y3_a)
        cb = _CohortBufs(x_b, u_b, y3_b)

        def _make_w_copy(slot: Any, blk_idx: Any) -> Any:
            return pltpu.make_async_copy(
                conv_w_hbm.at[blk_idx], conv_ring.at[slot], w_sems.at[slot]
            )

        # Prologue: overlap input DMA (into y3 for stem_3tap or x for standard) + blk=0 weights.
        in_dst_a = ca.y3 if stem_3tap else ca.x
        in_dst_b = cb.y3 if stem_3tap else cb.x
        in_a_cp = pltpu.make_async_copy(x_in_hbm.at[ti, 0], in_dst_a, io_sems.at[0])
        in_b_cp = pltpu.make_async_copy(x_in_hbm.at[ti, 1], in_dst_b, io_sems.at[1])
        w0_cp = _make_w_copy(0, 0)
        in_a_cp.start()
        in_b_cp.start()
        w0_cp.start()

        v0 = vecs_vmem[0, :, :]
        bn0_s0 = v0[0:1, :]
        bn0_b0 = v0[1:2, :]
        in_a_cp.wait()
        _vpu_prologue_loop(ca, bn0_s0, bn0_b0)
        in_b_cp.wait()
        w0_cp.wait()

        # Start blk=1 weight prefetch while running conv0(A, blk=0) + compact prologue(B, blk=0).
        if num_blocks > 1:
            _make_w_copy(1, 1).start()
        _mxu_conv(ca, conv_ring.at[0, 0])
        _vpu_prologue_loop(cb, bn0_s0, bn0_b0)

        def _block_body(blk: Any, _: None) -> None:
            slot = blk & 1
            next_slot = 1 - slot
            next_blk = jnp.minimum(blk + 1, num_blocks - 1)
            v_cur = vecs_vmem[blk, :, :]
            bn1_s = v_cur[2:3, :]
            bn1_b = v_cur[3:4, :]
            fc1_b_2x = v_cur[4:5, :]

            v_nxt = vecs_vmem[next_blk, :, :]
            nxt_bn0_s = v_nxt[0:1, :]
            nxt_bn0_b = v_nxt[1:2, :]

            w0 = conv_ring.at[slot, 0]
            w1 = conv_ring.at[slot, 1]

            # Stage A: MXU(B, conv0) || VPU(A, conv0 shift-add + bn1 + mish)
            _mxu_conv(cb, w0)
            _vpu_conv0_bn1_mish(ca, bn1_s, bn1_b)

            # Stage B: MXU(A, conv1) || VPU(B, conv0 shift-add + bn1 + mish)
            _mxu_conv(ca, w1)
            _vpu_conv0_bn1_mish(cb, bn1_s, bn1_b)

            # Stage C: MXU(B, conv1) || VPU(A, conv1 reduce + CA MLP + resadd + next bn0)
            _mxu_conv(cb, w1)
            _vpu_tail_flat(
                ca,
                blk,
                ca_fc0_w_vmem,
                ca_fc1_w_vmem,
                ca_fc0_b_vmem,
                fc1_b_2x,
                nxt_bn0_s,
                nxt_bn0_b,
            )

            # Stage D: bridge to blk+1 via MXU(A, next conv0) || VPU(B, conv1 tail + CA + resadd)
            @pl.when(blk < num_blocks - 1)
            def _bridge_next() -> None:
                _make_w_copy(next_slot, next_blk).wait()

                @pl.when(blk < num_blocks - 2)
                def _start_pref_plus2() -> None:
                    _make_w_copy(slot, jnp.minimum(blk + 2, num_blocks - 1)).start()

                _mxu_conv(ca, conv_ring.at[next_slot, 0])
                _vpu_tail_flat(
                    cb,
                    blk,
                    ca_fc0_w_vmem,
                    ca_fc1_w_vmem,
                    ca_fc0_b_vmem,
                    fc1_b_2x,
                    nxt_bn0_s,
                    nxt_bn0_b,
                )

        lax.fori_loop(0, num_blocks, _block_body, None)

        # Epilogue: flush Cohort A immediately while finishing Cohort B's final block VPU+CA tail.
        out_a_cp = pltpu.make_async_copy(ca.x, x_out_hbm.at[ti, 0], io_sems.at[0])
        out_a_cp.start()

        last_blk = num_blocks - 1
        fc1_b_2x_last = vecs_vmem[last_blk, :, :][4:5, :]

        def _epi_sub(si: Any, _: None) -> None:
            sub = si * v
            g = _vpu_reduce_and_ca_sub(
                cb,
                sub,
                last_blk,
                ca_fc0_w_vmem,
                ca_fc1_w_vmem,
                ca_fc0_b_vmem,
                fc1_b_2x_last,
                loop_p=True,
            )

            def _epi_res_p(p: Any, _: None) -> None:
                sl = pl.ds(p * bt_c + sub, v)
                cb.x[sl, :] = cb.x[sl, :] + cb.y3[sl, 256:512] * g

            lax.fori_loop(0, MORTAL_SEQ_LEN, _epi_res_p, None)

        lax.fori_loop(0, n_sub, _epi_sub, None)

        out_b_cp = pltpu.make_async_copy(cb.x, x_out_hbm.at[ti, 1], io_sems.at[1])
        out_b_cp.start()
        out_a_cp.wait()
        out_b_cp.wait()

    def _cohort_scratch() -> list[Any]:
        return [
            pltpu.VMEM((m_c, MORTAL_CONV_CH), jnp.float32),  # x
            pltpu.VMEM((m_c, MORTAL_CONV_CH), mat_dtype),  # u
            pltpu.VMEM((m_c, 3 * MORTAL_CONV_CH), jnp.float32),  # y3 (+ in-place h1)
        ]

    scratch_shapes = tuple(
        _cohort_scratch()
        + _cohort_scratch()
        + [
            pltpu.VMEM((2, 2, MORTAL_CONV_CH, 3 * MORTAL_CONV_CH), mat_dtype),  # conv_ring
            pltpu.SemaphoreType.DMA((2,)),  # w_sems (slot 0, slot 1)
            pltpu.SemaphoreType.DMA((2,)),  # io_sems (cohort A: 0, cohort B: 1)
        ]
    )

    stem_tag = "_stem3" if stem_3tap else ""
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=f"mortal_b54_vmem_{precision}_bt{2 * bt_c}{stem_tag}",
        out_shape=jax.ShapeDtypeStruct((n_tiles, 2, m_c, MORTAL_CONV_CH), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),  # x_in_hbm
            pl.BlockSpec(memory_space=pltpu.HBM),  # conv_w_hbm
            pl.BlockSpec(
                (MORTAL_NUM_BLOCKS, MORTAL_CA_HIDDEN, MORTAL_CONV_CH), lambda i: (0, 0, 0)
            ),
            pl.BlockSpec(
                (MORTAL_NUM_BLOCKS, MORTAL_CA_HIDDEN, MORTAL_CONV_CH), lambda i: (0, 0, 0)
            ),
            pl.BlockSpec((MORTAL_NUM_BLOCKS, MORTAL_CA_HIDDEN, MORTAL_CA_PAD), lambda i: (0, 0, 0)),
            pl.BlockSpec((MORTAL_NUM_BLOCKS, 8, MORTAL_CONV_CH), lambda i: (0, 0, 0)),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(x_tiled, w.conv_w, w.ca_fc0_w, w.ca_fc1_w, w.ca_fc0_b, w.vecs)


def mortal_b54_pallas_tiled(
    x_tiled: jax.Array,  # [n_tiles, 2, 34 * bt_c, 256] (or 768 when stem_3tap=True) f32
    weights: MortalB54VmemWeights | Any,
    *,
    bt_c: int,
    precision: str = "fp32",
    num_blocks: int = MORTAL_NUM_BLOCKS,
    stem_3tap: bool = False,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Run all 54 Mortal v4 residual blocks directly on pre-tiled `[n_tiles, 2, 34*bt_c, C]`."""
    packed = (
        weights
        if isinstance(weights, MortalB54VmemWeights)
        else pack_mortal_b54_vmem_weights(weights, precision=precision)
    )
    _dot_kwargs_for_precision(precision)
    expected_dtype = jnp.bfloat16 if precision == "bf16" else jnp.float32
    if isinstance(weights, MortalB54VmemWeights) and (
        weights.conv_w.dtype != expected_dtype or int(weights.conv_w.shape[2]) != MORTAL_CONV_CH
    ):
        raise ValueError(
            f"Pre-packed vmem weights conv_w shape/dtype {(weights.conv_w.shape, weights.conv_w.dtype)} "
            f"!= expected K={MORTAL_CONV_CH} {expected_dtype} for precision={precision!r}"
        )
    bt_c = int(bt_c)
    if bt_c <= 0 or bt_c % 8 != 0:
        raise ValueError(f"bt_c must be a positive multiple of 8, got {bt_c}")
    expected_in_ch = 3 * MORTAL_CONV_CH if stem_3tap else MORTAL_CONV_CH
    expected_m_c = MORTAL_SEQ_LEN * bt_c
    if (
        x_tiled.ndim != 4
        or int(x_tiled.shape[0]) <= 0
        or int(x_tiled.shape[1]) != 2
        or int(x_tiled.shape[2]) != expected_m_c
        or int(x_tiled.shape[3]) != expected_in_ch
    ):
        raise ValueError(
            f"Expected x_tiled shape [n_tiles>0, 2, {expected_m_c}, {expected_in_ch}] "
            f"(bt_c={bt_c}, stem_3tap={stem_3tap}), got {x_tiled.shape}"
        )
    return _run_mortal_b54_pallas_kernel(
        x_tiled.astype(jnp.float32),
        packed,
        precision=precision,
        bt_c=bt_c,
        num_blocks=num_blocks,
        stem_3tap=stem_3tap,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )


def mortal_b54_pallas(
    x_nlc: jax.Array,  # [B, 34, 256] f32
    weights: MortalB54VmemWeights | Any,
    *,
    precision: str = "fp32",
    bt_c: int | None = None,
    num_blocks: int = MORTAL_NUM_BLOCKS,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Run all 54 Mortal v4 (`b54c256`) residual blocks vertically fused in TPU VMEM.

    Args:
      x_nlc: Post-stem FP32 activations of shape `[B, 34, 256]`.
      weights: Pre-packed `MortalB54VmemWeights` (recommended in hot loops) or `MortalV4Params`.
      precision: `"fp32"` (`HIGHEST`), `"tf32"` (`HIGH`), or `"bf16"` (`DEFAULT` + FP32 stream).
      bt_c: Optional per-cohort batch size override (multiple of 8; `B_tile = 2 * bt_c`).
      interpret: Run Pallas TPU CPU interpreter with race detection (for tiny unit tests only).
      lp_scheduler: Optional Mosaic LP LLO scheduler flag override.

    Returns:
      FP32 post-trunk activations of shape `[B, 34, 256]`.
    """
    if x_nlc.ndim != 3 or x_nlc.shape[1] != MORTAL_SEQ_LEN or x_nlc.shape[2] != MORTAL_CONV_CH:
        raise ValueError(
            f"Expected x_nlc shape [B, {MORTAL_SEQ_LEN}, {MORTAL_CONV_CH}], got {x_nlc.shape}"
        )
    B = int(x_nlc.shape[0])
    eff_bt_c = choose_mortal_bt_c(B, bt_c)
    b_tile = 2 * eff_bt_c
    n_tiles = B // b_tile
    m_c = MORTAL_SEQ_LEN * eff_bt_c

    x_f32 = x_nlc.astype(jnp.float32)
    x_tiled = (
        x_f32.reshape(n_tiles, 2, eff_bt_c, MORTAL_SEQ_LEN, MORTAL_CONV_CH)
        .swapaxes(2, 3)
        .reshape(n_tiles, 2, m_c, MORTAL_CONV_CH)
    )
    y_tiled = mortal_b54_pallas_tiled(
        x_tiled,
        weights,
        bt_c=eff_bt_c,
        precision=precision,
        num_blocks=num_blocks,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    return (
        y_tiled.reshape(n_tiles, 2, MORTAL_SEQ_LEN, eff_bt_c, MORTAL_CONV_CH)
        .swapaxes(2, 3)
        .reshape(B, MORTAL_SEQ_LEN, MORTAL_CONV_CH)
    )


__all__ = [
    "MORTAL_CA_HIDDEN",
    "MORTAL_CA_PAD",
    "MORTAL_CONV_CH",
    "MORTAL_IN_CH",
    "MORTAL_NUM_BLOCKS",
    "MORTAL_PACKED_BIN_BITS",
    "MORTAL_PACKED_BIN_CH",
    "MORTAL_PACKED_BIN_WORDS",
    "MORTAL_PACKED_CONT_CH",
    "MORTAL_PACKED_SEGMENTS",
    "MORTAL_SEQ_LEN",
    "MortalB54VmemWeights",
    "choose_mortal_bt_c",
    "estimate_mortal_vmem_mib",
    "mortal_b54_pallas",
    "mortal_b54_pallas_tiled",
    "pack_mortal_b54_vmem_weights",
    "pack_mortal_stem_split_weights",
]
