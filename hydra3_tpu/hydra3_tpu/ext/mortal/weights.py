"""Mortal v4 parameter inventory, loading, and synthetic initialization."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file as st_load_numpy

from hydra3_tpu.ext.mortal_b54_vmem import (
    MORTAL_CA_HIDDEN,
    MORTAL_CONV_CH,
    MORTAL_IN_CH,
    MORTAL_NUM_BLOCKS,
    MORTAL_SEQ_LEN,
)

MORTAL_HEAD_CH = 32
MORTAL_FLAT_DIM = MORTAL_SEQ_LEN * MORTAL_HEAD_CH  # 1088
MORTAL_FC_DIM = 1024
MORTAL_DQN_OUT = 47
MORTAL_ACT_SPACE = 46
MORTAL_ILLEGAL_Q = -1.0e30
MORTAL_FALLBACK_ACT = 45
MORTAL_EXPECTED_TENSORS = 549
_LOG2E = 1.4426950408889634


class MortalV4Params(NamedTuple):
    """Pre-stacked, 3-tap pre-split FP32 parameters for Mortal v4 (`0308`, `b54c256`)."""

    stem_w: jax.Array  # [3, 1012, 256] f32
    bn0_scale: jax.Array  # [54, 256] f32
    bn0_shift: jax.Array  # [54, 256] f32
    conv0_w: jax.Array  # [54, 3, 256, 256] f32
    bn1_scale: jax.Array  # [54, 256] f32
    bn1_shift: jax.Array  # [54, 256] f32
    conv1_w: jax.Array  # [54, 3, 256, 256] f32
    ca_fc0_w: jax.Array  # [54, 256, 16] f32
    ca_fc0_b: jax.Array  # [54, 16] f32
    ca_fc1_w: jax.Array  # [54, 16, 256] f32
    ca_fc1_b: jax.Array  # [54, 256] f32
    head_bn_scale: jax.Array  # [256] f32
    head_bn_shift: jax.Array  # [256] f32
    head_conv_w: jax.Array  # [3, 256, 32] f32
    head_conv_b: jax.Array  # [32] f32
    head_fc_w: jax.Array  # [1088, 1024] f32 (NLC [34, 32] flattened order)
    head_fc_b: jax.Array  # [1024] f32
    dqn_w: jax.Array  # [1024, 47] f32
    dqn_b: jax.Array  # [47] f32


def expected_mortal_v4_specs() -> dict[str, tuple[int, ...]]:
    """Return exact `{safetensors_key: shape}` inventory for all 549 Mortal v4 tensors."""
    specs: dict[str, tuple[int, ...]] = {
        "stem.weight": (MORTAL_CONV_CH, 3 * MORTAL_IN_CH),
    }
    for b in range(MORTAL_NUM_BLOCKS):
        p = f"b{b}."
        specs[p + "bn0.scale"] = (MORTAL_CONV_CH,)
        specs[p + "bn0.shift"] = (MORTAL_CONV_CH,)
        specs[p + "conv0.weight"] = (MORTAL_CONV_CH, 3 * MORTAL_CONV_CH)
        specs[p + "bn1.scale"] = (MORTAL_CONV_CH,)
        specs[p + "bn1.shift"] = (MORTAL_CONV_CH,)
        specs[p + "conv1.weight"] = (MORTAL_CONV_CH, 3 * MORTAL_CONV_CH)
        specs[p + "ca.fc0.weight"] = (MORTAL_CA_HIDDEN, MORTAL_CONV_CH)
        specs[p + "ca.fc0.bias"] = (MORTAL_CA_HIDDEN,)
        specs[p + "ca.fc1.weight"] = (MORTAL_CONV_CH, MORTAL_CA_HIDDEN)
        specs[p + "ca.fc1.bias"] = (MORTAL_CONV_CH,)
    specs["head.bn.scale"] = (MORTAL_CONV_CH,)
    specs["head.bn.shift"] = (MORTAL_CONV_CH,)
    specs["head.conv.weight"] = (MORTAL_HEAD_CH, 3 * MORTAL_CONV_CH)
    specs["head.conv.bias"] = (MORTAL_HEAD_CH,)
    specs["head.fc.weight"] = (MORTAL_FC_DIM, MORTAL_FLAT_DIM)
    specs["head.fc.bias"] = (MORTAL_FC_DIM,)
    specs["dqn.weight"] = (MORTAL_DQN_OUT, MORTAL_FC_DIM)
    specs["dqn.bias"] = (MORTAL_DQN_OUT,)
    return specs


def _split_conv_k3_to_taps(w_2d: np.ndarray, cout: int, cin: int) -> np.ndarray:
    """Split NLC im2col weight `(Cout, 3 * Cin)` -> contiguous 3-tap matmul `[3, Cin, Cout]`."""
    return np.ascontiguousarray(
        np.transpose(w_2d.reshape(cout, 3, cin), (1, 2, 0)),
        dtype=np.float32,
    )


def load_mortal_v4_params(
    path: str | Path,
    *,
    device: jax.Device | None = None,
) -> MortalV4Params:
    """Load `mortal_0308.safetensors` into validated, pre-stacked FP32 `MortalV4Params`."""
    raw = st_load_numpy(str(path))
    specs = expected_mortal_v4_specs()
    missing = [k for k in specs if k not in raw]
    extra = [k for k in raw if k not in specs]
    if missing or extra:
        raise KeyError(
            f"Mortal v4 safetensors key mismatch for {path}: "
            f"missing={missing[:8]} ({len(missing)}), extra={extra[:8]} ({len(extra)})"
        )

    checked: dict[str, np.ndarray] = {}
    for key, expected_shape in specs.items():
        arr = raw[key]
        if arr.dtype != np.float32:
            raise ValueError(f"Dtype mismatch for {key!r}: got {arr.dtype}, expected float32")
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f"Shape mismatch for {key!r}: got {arr.shape}, expected {expected_shape}"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite values detected in {path} tensor {key!r}")
        checked[key] = np.ascontiguousarray(arr, dtype=np.float32)

    stem_w = _split_conv_k3_to_taps(checked["stem.weight"], MORTAL_CONV_CH, MORTAL_IN_CH)
    bn0_s = np.stack([checked[f"b{b}.bn0.scale"] for b in range(MORTAL_NUM_BLOCKS)], axis=0)
    bn0_b = np.stack([checked[f"b{b}.bn0.shift"] for b in range(MORTAL_NUM_BLOCKS)], axis=0)
    conv0_w = np.stack(
        [
            _split_conv_k3_to_taps(checked[f"b{b}.conv0.weight"], MORTAL_CONV_CH, MORTAL_CONV_CH)
            for b in range(MORTAL_NUM_BLOCKS)
        ],
        axis=0,
    )
    bn1_s = np.stack([checked[f"b{b}.bn1.scale"] for b in range(MORTAL_NUM_BLOCKS)], axis=0)
    bn1_b = np.stack([checked[f"b{b}.bn1.shift"] for b in range(MORTAL_NUM_BLOCKS)], axis=0)
    conv1_w = np.stack(
        [
            _split_conv_k3_to_taps(checked[f"b{b}.conv1.weight"], MORTAL_CONV_CH, MORTAL_CONV_CH)
            for b in range(MORTAL_NUM_BLOCKS)
        ],
        axis=0,
    )
    ca_fc0_w = np.ascontiguousarray(
        np.stack([checked[f"b{b}.ca.fc0.weight"].T for b in range(MORTAL_NUM_BLOCKS)], axis=0),
        dtype=np.float32,
    )
    ca_fc0_b = np.stack([checked[f"b{b}.ca.fc0.bias"] for b in range(MORTAL_NUM_BLOCKS)], axis=0)
    ca_fc1_w = np.ascontiguousarray(
        np.stack([checked[f"b{b}.ca.fc1.weight"].T for b in range(MORTAL_NUM_BLOCKS)], axis=0),
        dtype=np.float32,
    )
    ca_fc1_b = np.stack([checked[f"b{b}.ca.fc1.bias"] for b in range(MORTAL_NUM_BLOCKS)], axis=0)

    head_conv_w = _split_conv_k3_to_taps(
        checked["head.conv.weight"], MORTAL_HEAD_CH, MORTAL_CONV_CH
    )
    head_fc_w = np.ascontiguousarray(checked["head.fc.weight"].T, dtype=np.float32)
    dqn_w = np.ascontiguousarray(checked["dqn.weight"].T, dtype=np.float32)

    params = MortalV4Params(
        stem_w=jnp.asarray(stem_w, dtype=jnp.float32),
        bn0_scale=jnp.asarray(bn0_s, dtype=jnp.float32),
        bn0_shift=jnp.asarray(bn0_b, dtype=jnp.float32),
        conv0_w=jnp.asarray(conv0_w, dtype=jnp.float32),
        bn1_scale=jnp.asarray(bn1_s, dtype=jnp.float32),
        bn1_shift=jnp.asarray(bn1_b, dtype=jnp.float32),
        conv1_w=jnp.asarray(conv1_w, dtype=jnp.float32),
        ca_fc0_w=jnp.asarray(ca_fc0_w, dtype=jnp.float32),
        ca_fc0_b=jnp.asarray(ca_fc0_b, dtype=jnp.float32),
        ca_fc1_w=jnp.asarray(ca_fc1_w, dtype=jnp.float32),
        ca_fc1_b=jnp.asarray(ca_fc1_b, dtype=jnp.float32),
        head_bn_scale=jnp.asarray(checked["head.bn.scale"], dtype=jnp.float32),
        head_bn_shift=jnp.asarray(checked["head.bn.shift"], dtype=jnp.float32),
        head_conv_w=jnp.asarray(head_conv_w, dtype=jnp.float32),
        head_conv_b=jnp.asarray(checked["head.conv.bias"], dtype=jnp.float32),
        head_fc_w=jnp.asarray(head_fc_w, dtype=jnp.float32),
        head_fc_b=jnp.asarray(checked["head.fc.bias"], dtype=jnp.float32),
        dqn_w=jnp.asarray(dqn_w, dtype=jnp.float32),
        dqn_b=jnp.asarray(checked["dqn.bias"], dtype=jnp.float32),
    )
    return jax.device_put(params, device) if device is not None else params


def make_synthetic_mortal_v4_params(seed: int = 0) -> MortalV4Params:
    """Create finite small-scale synthetic `MortalV4Params` for fast unit/equivalence checks."""
    rng = np.random.default_rng(seed)
    scale = 0.02

    def _rn(*shape: int, s: float = scale) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, s, size=shape).astype(np.float32), dtype=jnp.float32)

    return MortalV4Params(
        stem_w=_rn(3, MORTAL_IN_CH, MORTAL_CONV_CH, s=0.01),
        bn0_scale=jnp.ones((MORTAL_NUM_BLOCKS, MORTAL_CONV_CH), dtype=jnp.float32),
        bn0_shift=_rn(MORTAL_NUM_BLOCKS, MORTAL_CONV_CH, s=0.05),
        conv0_w=_rn(MORTAL_NUM_BLOCKS, 3, MORTAL_CONV_CH, MORTAL_CONV_CH),
        bn1_scale=jnp.ones((MORTAL_NUM_BLOCKS, MORTAL_CONV_CH), dtype=jnp.float32),
        bn1_shift=_rn(MORTAL_NUM_BLOCKS, MORTAL_CONV_CH, s=0.05),
        conv1_w=_rn(MORTAL_NUM_BLOCKS, 3, MORTAL_CONV_CH, MORTAL_CONV_CH),
        ca_fc0_w=_rn(MORTAL_NUM_BLOCKS, MORTAL_CONV_CH, MORTAL_CA_HIDDEN, s=0.05),
        ca_fc0_b=_rn(MORTAL_NUM_BLOCKS, MORTAL_CA_HIDDEN, s=0.05),
        ca_fc1_w=_rn(MORTAL_NUM_BLOCKS, MORTAL_CA_HIDDEN, MORTAL_CONV_CH, s=0.05),
        ca_fc1_b=_rn(MORTAL_NUM_BLOCKS, MORTAL_CONV_CH, s=0.05),
        head_bn_scale=jnp.ones((MORTAL_CONV_CH,), dtype=jnp.float32),
        head_bn_shift=_rn(MORTAL_CONV_CH, s=0.05),
        head_conv_w=_rn(3, MORTAL_CONV_CH, MORTAL_HEAD_CH),
        head_conv_b=_rn(MORTAL_HEAD_CH, s=0.05),
        head_fc_w=_rn(MORTAL_FLAT_DIM, MORTAL_FC_DIM),
        head_fc_b=_rn(MORTAL_FC_DIM, s=0.05),
        dqn_w=_rn(MORTAL_FC_DIM, MORTAL_DQN_OUT),
        dqn_b=_rn(MORTAL_DQN_OUT, s=0.05),
    )
