"""Mortal v4 Pallas VMEM dispatch and configuration helpers."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.ext.arch.v6e.mortal_vmem.kernel import _run_mortal_b54_pallas_kernel
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    MORTAL_CA_HIDDEN,
    MORTAL_CA_PAD,
    MORTAL_CONV_CH,
    MORTAL_NUM_BLOCKS,
    MORTAL_SEQ_LEN,
    MortalB54VmemWeights,
    _dot_kwargs_for_precision,
    pack_mortal_b54_vmem_weights,
)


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
