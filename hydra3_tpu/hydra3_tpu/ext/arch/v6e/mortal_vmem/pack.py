"""Packed Mortal v4 weights and packed tensor layout constants."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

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
