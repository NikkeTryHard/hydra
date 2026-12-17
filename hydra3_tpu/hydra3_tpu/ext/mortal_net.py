"""Mortal v4 (`0308`, `b54c256`) FP32/TF32/BF16 JAX neural backbone + Dueling DQN.

Bit-exact JAX counterpart to `hydra3_cpp/cuda/ext/mortal_v4_net.cu` and
`scripts/export_ext_weights.py`:
- Loads all 549 FP32 tensors from `mortal_0308.safetensors` with strict key, shape, dtype,
  and finiteness verification.
- Pre-stacks all 54 residual blocks along axis 0 and pre-splits every `Conv1d(k=3, pad=1)`
  weight `(Cout, 3 * Cin)` into contiguous 3-tap matmul matrices `[3, Cin, Cout]`, turning
  every convolution into 3 MXU-friendly GEMMs with zero `im2col` HBM copies.
- `mortal_v4_forward_xla` runs the exact 54-block trunk via `jax.lax.scan` (< 3s compile).
- `mortal_v4_forward` dispatches the 54-block trunk to the vertically fused VMEM-resident
  Pallas Mosaic TPU kernel (`mortal_b54_pallas`) on TPU whenever `use_pallas=True` and
  `B % 16 == 0`, with seamless fallback to `mortal_v4_forward_xla`.
- `mortal_v4_forward_packed` runs a zero-concat permuted 3-pass BF16 binary + FP32 continuous
  split-stem directly in tiled trunk layout (zero `concatenate.1`, zero `copy.20/21/22`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from safetensors.numpy import load_file as st_load_numpy

from .mortal_b54_vmem import (
    MORTAL_CA_HIDDEN,
    MORTAL_CONV_CH,
    MORTAL_IN_CH,
    MORTAL_NUM_BLOCKS,
    MORTAL_PACKED_BIN_BITS,
    MORTAL_PACKED_BIN_CH,
    MORTAL_PACKED_BIN_WORDS,
    MORTAL_PACKED_CONT_CH,
    MORTAL_PACKED_SEGMENTS,
    MORTAL_SEQ_LEN,
    MortalB54VmemWeights,
    choose_mortal_bt_c,
    mortal_b54_pallas_tiled,
    pack_mortal_stem_split_weights,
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


def mish_f32(x: jax.Array) -> jax.Array:
    """Numerically stable FP32 Mish matching PyTorch/CUDA to <= 1.9e-6 (`t / (t + 2)`)."""
    x_f32 = x.astype(jnp.float32)
    xc = jnp.minimum(x_f32, jnp.float32(12.0))
    e = jnp.exp2(xc * jnp.float32(_LOG2E))
    t = e * (e + jnp.float32(2.0))
    return x_f32 * (t * lax.reciprocal(t + jnp.float32(2.0)))


def _precision_spec(precision: str) -> tuple[Any, lax.Precision]:
    if precision == "fp32":
        return jnp.float32, lax.Precision.HIGHEST
    if precision == "tf32":
        return jnp.float32, lax.Precision.HIGH
    if precision == "bf16":
        return jnp.bfloat16, lax.Precision.DEFAULT
    raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'tf32', or 'bf16'")


def _linear_f32(x: jax.Array, w: jax.Array, *, precision: str) -> jax.Array:
    mat_dtype, prec = _precision_spec(precision)
    return lax.dot_general(
        x.astype(mat_dtype),
        w.astype(mat_dtype),
        (((x.ndim - 1,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )


def _conv1d_k3_pad1_nlc(
    x_nlc: jax.Array,  # [B, 34, Cin]
    w_taps: jax.Array,  # [3, Cin, Cout]
    *,
    precision: str,
) -> jax.Array:
    """Exact Conv1d(k=3, pad=1, bias=False) via 3 shifted contiguous matmuls (zero im2col)."""
    mat_dtype, prec = _precision_spec(precision)
    xm = x_nlc.astype(mat_dtype)
    wm = w_taps.astype(mat_dtype)
    p0 = lax.dot_general(
        xm[:, :-1, :],
        wm[0],
        (((2,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    p1 = lax.dot_general(
        xm,
        wm[1],
        (((2,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    p2 = lax.dot_general(
        xm[:, 1:, :],
        wm[2],
        (((2,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    p0_pad = jnp.pad(p0, ((0, 0), (1, 0), (0, 0)))
    p2_pad = jnp.pad(p2, ((0, 0), (0, 1), (0, 0)))
    return (p0_pad + p1) + p2_pad


def mortal_v4_stem(
    params: MortalV4Params,
    obs: jax.Array,
    *,
    nlc: bool = True,
    precision: str = "fp32",
) -> jax.Array:
    """Run Mortal v4 stem `Conv1d(1012 -> 256, k=3, pad=1)` with 1 HBM read of `obs`."""
    obs_nlc = obs if nlc else jnp.swapaxes(obs, 1, 2)
    if obs_nlc.ndim != 3 or obs_nlc.shape[1] != MORTAL_SEQ_LEN or obs_nlc.shape[2] != MORTAL_IN_CH:
        expected = (
            f"[B, {MORTAL_SEQ_LEN}, {MORTAL_IN_CH}]"
            if nlc
            else f"[B, {MORTAL_IN_CH}, {MORTAL_SEQ_LEN}]"
        )
        raise ValueError(f"Expected obs shape {expected} (nlc={nlc}), got {obs.shape}")

    B = obs_nlc.shape[0]
    mat_dtype, prec = _precision_spec(precision)
    obs_2d = obs_nlc.astype(mat_dtype).reshape(B * MORTAL_SEQ_LEN, MORTAL_IN_CH)
    w_fused = jnp.transpose(params.stem_w.astype(mat_dtype), (1, 0, 2)).reshape(
        MORTAL_IN_CH, 3 * MORTAL_CONV_CH
    )
    y3 = lax.dot_general(
        obs_2d,
        w_fused,
        (((1,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    ).reshape(B, MORTAL_SEQ_LEN, 3 * MORTAL_CONV_CH)
    p0 = jnp.pad(y3[:, :-1, 0:MORTAL_CONV_CH], ((0, 0), (1, 0), (0, 0)))
    p1 = y3[:, :, MORTAL_CONV_CH : 2 * MORTAL_CONV_CH]
    p2 = jnp.pad(y3[:, 1:, 2 * MORTAL_CONV_CH : 3 * MORTAL_CONV_CH], ((0, 0), (0, 1), (0, 0)))
    return (p0 + p1) + p2


def mortal_v4_trunk_xla(
    params: MortalV4Params,
    x_nlc: jax.Array,  # [B, 34, 256] f32
    *,
    precision: str = "fp32",
    num_blocks: int = MORTAL_NUM_BLOCKS,
) -> jax.Array:
    """Run pre-activation CBAM residual blocks via `jax.lax.scan` (< 3s compile)."""
    if num_blocks <= 0 or num_blocks > MORTAL_NUM_BLOCKS:
        raise ValueError(f"num_blocks must be in [1, {MORTAL_NUM_BLOCKS}], got {num_blocks}")

    def _block_step(x: jax.Array, blk_w: tuple[jax.Array, ...]) -> tuple[jax.Array, None]:
        (
            bn0_s,
            bn0_b,
            conv0_w,
            bn1_s,
            bn1_b,
            conv1_w,
            ca_fc0_w,
            ca_fc0_b,
            ca_fc1_w,
            ca_fc1_b,
        ) = blk_w
        u0 = mish_f32(x * bn0_s + bn0_b)
        h0 = _conv1d_k3_pad1_nlc(u0, conv0_w, precision=precision)
        u1 = mish_f32(h0 * bn1_s + bn1_b)
        h1 = _conv1d_k3_pad1_nlc(u1, conv1_w, precision=precision)

        # CBAM ChannelAttention (always FP32): sigmoid(mlp(mean(h1)) + mlp(max(h1)))
        avg_h = jnp.mean(h1, axis=1)
        max_h = jnp.max(h1, axis=1)
        a1 = mish_f32(
            lax.dot_general(
                avg_h,
                ca_fc0_w,
                (((1,), (0,)), ((), ())),
                precision=lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )
            + ca_fc0_b
        )
        m1 = mish_f32(
            lax.dot_general(
                max_h,
                ca_fc0_w,
                (((1,), (0,)), ((), ())),
                precision=lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )
            + ca_fc0_b
        )
        za = (
            lax.dot_general(
                a1,
                ca_fc1_w,
                (((1,), (0,)), ((), ())),
                precision=lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )
            + ca_fc1_b
        )
        zm = (
            lax.dot_general(
                m1,
                ca_fc1_w,
                (((1,), (0,)), ((), ())),
                precision=lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )
            + ca_fc1_b
        )
        gate = jax.nn.sigmoid(za + zm)
        return x + h1 * gate[:, None, :], None

    xs = (
        params.bn0_scale[:num_blocks],
        params.bn0_shift[:num_blocks],
        params.conv0_w[:num_blocks],
        params.bn1_scale[:num_blocks],
        params.bn1_shift[:num_blocks],
        params.conv1_w[:num_blocks],
        params.ca_fc0_w[:num_blocks],
        params.ca_fc0_b[:num_blocks],
        params.ca_fc1_w[:num_blocks],
        params.ca_fc1_b[:num_blocks],
    )
    x_out, _ = lax.scan(_block_step, x_nlc.astype(jnp.float32), xs)
    return x_out


def _mortal_dqn_from_hc_flat(
    params: MortalV4Params,
    hc_flat: jax.Array,  # [B, 1088] f32
    mask46: jax.Array,  # [B, 46]
    *,
    precision: str,
) -> tuple[jax.Array, jax.Array]:
    phi = mish_f32(_linear_f32(hc_flat, params.head_fc_w, precision=precision) + params.head_fc_b)
    # Dueling DQN head is always FP32 in fp32 and bf16 modes (matching mortal_v4_net.cu:2612)
    dqn_prec = "tf32" if precision == "tf32" else "fp32"
    raw47 = _linear_f32(phi, params.dqn_w, precision=dqn_prec) + params.dqn_b

    v = raw47[:, 0:1]
    adv = raw47[:, 1 : 1 + MORTAL_ACT_SPACE]
    leg = mask46.astype(jnp.bool_)
    adv_leg = jnp.where(leg, adv, jnp.float32(0.0))
    cnt = jnp.sum(leg.astype(jnp.float32), axis=-1, keepdims=True)
    mean_adv = jnp.where(
        cnt > jnp.float32(0.0),
        jnp.sum(adv_leg, axis=-1, keepdims=True) / jnp.maximum(cnt, jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    q46 = jnp.where(leg, v + adv_leg - mean_adv, jnp.float32(MORTAL_ILLEGAL_Q))
    adv_for_argmax = jnp.where(leg, adv, jnp.float32(-jnp.inf))
    act46 = jnp.where(
        cnt[:, 0] > jnp.float32(0.0),
        jnp.argmax(adv_for_argmax, axis=-1).astype(jnp.int32),
        jnp.int32(MORTAL_FALLBACK_ACT),
    )
    return q46, act46


def mortal_v4_head_dqn(
    params: MortalV4Params,
    x_nlc: jax.Array,  # [B, 34, 256] f32
    mask46: jax.Array,  # [B, 46] bool / u8 / i32
    *,
    precision: str = "fp32",
) -> tuple[jax.Array, jax.Array]:
    """Run Mortal v4 ResNet head + FP32 Dueling DQN (`V = out[:, 0:1]`, `A = out[:, 1:47]`)."""
    B = x_nlc.shape[0]
    if mask46.ndim != 2 or mask46.shape[0] != B or mask46.shape[1] != MORTAL_ACT_SPACE:
        raise ValueError(f"Expected mask46 shape [{B}, {MORTAL_ACT_SPACE}], got {mask46.shape}")

    u_head = mish_f32(x_nlc * params.head_bn_scale + params.head_bn_shift)
    hc = _conv1d_k3_pad1_nlc(u_head, params.head_conv_w, precision=precision)
    hc = mish_f32(hc + params.head_conv_b)
    return _mortal_dqn_from_hc_flat(
        params, hc.reshape(B, MORTAL_FLAT_DIM), mask46, precision=precision
    )


def _mortal_v4_head_dqn_tiled(
    params: MortalV4Params,
    y_tiled: jax.Array,  # [n_tiles, 2, 34 * bt_c, 256] f32
    mask46: jax.Array,  # [B, 46]
    *,
    bt_c: int,
    precision: str = "fp32",
) -> tuple[jax.Array, jax.Array]:
    """Run head_bn + fused 3-tap head_conv directly on tiled trunk output (kills exit copy)."""
    n_tiles = int(y_tiled.shape[0])
    B = n_tiles * 2 * bt_c
    if mask46.ndim != 2 or mask46.shape[0] != B or mask46.shape[1] != MORTAL_ACT_SPACE:
        raise ValueError(f"Expected mask46 shape [{B}, {MORTAL_ACT_SPACE}], got {mask46.shape}")

    mat_dtype, prec = _precision_spec(precision)
    u_head = mish_f32(y_tiled * params.head_bn_scale + params.head_bn_shift).astype(mat_dtype)
    w_fused = jnp.transpose(params.head_conv_w.astype(mat_dtype), (1, 0, 2)).reshape(
        MORTAL_CONV_CH, 3 * MORTAL_HEAD_CH
    )
    hc3 = lax.dot_general(
        u_head.reshape(B * MORTAL_SEQ_LEN, MORTAL_CONV_CH),
        w_fused,
        (((1,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    ).reshape(n_tiles, 2, MORTAL_SEQ_LEN, bt_c, 3 * MORTAL_HEAD_CH)
    p0 = jnp.pad(
        hc3[:, :, :-1, :, 0:MORTAL_HEAD_CH],
        ((0, 0), (0, 0), (1, 0), (0, 0), (0, 0)),
    )
    p1 = hc3[:, :, :, :, MORTAL_HEAD_CH : 2 * MORTAL_HEAD_CH]
    p2 = jnp.pad(
        hc3[:, :, 1:, :, 2 * MORTAL_HEAD_CH : 3 * MORTAL_HEAD_CH],
        ((0, 0), (0, 0), (0, 1), (0, 0), (0, 0)),
    )
    # Transpose (34, bt_c) -> (bt_c, 34) only on the 8x smaller 32-ch tensor, fused with Mish.
    hc = mish_f32(((p0 + p1) + p2) + params.head_conv_b)
    hc_flat = jnp.swapaxes(hc, 2, 3).reshape(B, MORTAL_FLAT_DIM)
    return _mortal_dqn_from_hc_flat(params, hc_flat, mask46, precision=precision)


def mortal_v4_forward_xla(
    params: MortalV4Params,
    obs: jax.Array,
    mask46: jax.Array,
    *,
    nlc: bool = True,
    precision: str = "fp32",
) -> tuple[jax.Array, jax.Array]:
    """Exact reference Mortal v4 forward pass using `jax.lax.scan` over all 54 residual blocks."""
    x = mortal_v4_stem(params, obs, nlc=nlc, precision=precision)
    x = mortal_v4_trunk_xla(params, x, precision=precision)
    return mortal_v4_head_dqn(params, x, mask46, precision=precision)


def _is_tpu_target(arr: jax.Array) -> bool:
    """Return True if `arr` resides on (or is tracing for) a TPU backend."""
    if not isinstance(arr, jax.core.Tracer):
        try:
            devs = arr.devices()
            if devs:
                return next(iter(devs)).platform == "tpu"
        except (AttributeError, RuntimeError):
            pass
    return jax.default_backend() == "tpu"


def _mortal_v4_stem_tiled(
    params: MortalV4Params,
    obs: jax.Array,
    *,
    nlc: bool,
    bt_c: int,
    precision: str,
) -> jax.Array:
    """Run unpacked stem directly into Pallas tiled `[n_tiles, 2, 34 * bt_c, 256]` layout."""
    obs_nlc = obs if nlc else jnp.swapaxes(obs, 1, 2)
    if obs_nlc.ndim != 3 or obs_nlc.shape[1] != MORTAL_SEQ_LEN or obs_nlc.shape[2] != MORTAL_IN_CH:
        expected = (
            f"[B, {MORTAL_SEQ_LEN}, {MORTAL_IN_CH}]"
            if nlc
            else f"[B, {MORTAL_IN_CH}, {MORTAL_SEQ_LEN}]"
        )
        raise ValueError(f"Expected obs shape {expected} (nlc={nlc}), got {obs.shape}")
    B = int(obs_nlc.shape[0])
    n_tiles = B // (2 * bt_c)
    mat_dtype, prec = _precision_spec(precision)
    obs_2d = obs_nlc.astype(mat_dtype).reshape(B * MORTAL_SEQ_LEN, MORTAL_IN_CH)
    w_fused = jnp.transpose(params.stem_w.astype(mat_dtype), (1, 0, 2)).reshape(
        MORTAL_IN_CH, 3 * MORTAL_CONV_CH
    )
    y3 = lax.dot_general(
        obs_2d,
        w_fused,
        (((1,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    ).reshape(B, MORTAL_SEQ_LEN, 3 * MORTAL_CONV_CH)
    p0 = jnp.pad(y3[:, :-1, 0:MORTAL_CONV_CH], ((0, 0), (1, 0), (0, 0)))
    p1 = y3[:, :, MORTAL_CONV_CH : 2 * MORTAL_CONV_CH]
    p2 = jnp.pad(y3[:, 1:, 2 * MORTAL_CONV_CH : 3 * MORTAL_CONV_CH], ((0, 0), (0, 1), (0, 0)))
    return (
        ((p0 + p1) + p2)
        .reshape(n_tiles, 2, bt_c, MORTAL_SEQ_LEN, MORTAL_CONV_CH)
        .swapaxes(2, 3)
        .reshape(n_tiles, 2, MORTAL_SEQ_LEN * bt_c, MORTAL_CONV_CH)
    )


def mortal_v4_forward(
    params: MortalV4Params,
    obs: jax.Array,
    mask46: jax.Array,
    *,
    nlc: bool = True,
    precision: str = "fp32",
    use_pallas: bool = True,
    vmem_weights: MortalB54VmemWeights | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Mortal v4 forward pass dispatching the 54-block trunk to VMEM Pallas on TPU.

    Dispatches to `mortal_b54_pallas` when `use_pallas=True`, `B % 16 == 0`, and either
    running/tracing on TPU or `interpret=True`. Otherwise executes `mortal_v4_forward_xla`.
    """
    B = int(obs.shape[0])
    run_pallas = use_pallas and ((_is_tpu_target(obs) or interpret) and B % 16 == 0)
    if run_pallas:
        bt_c = choose_mortal_bt_c(B)
        x_tiled = _mortal_v4_stem_tiled(params, obs, nlc=nlc, bt_c=bt_c, precision=precision)
        w_arg = vmem_weights if vmem_weights is not None else params
        y_tiled = mortal_b54_pallas_tiled(
            x_tiled,
            w_arg,
            bt_c=bt_c,
            precision=precision,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        return _mortal_v4_head_dqn_tiled(params, y_tiled, mask46, bt_c=bt_c, precision=precision)
    x = mortal_v4_stem(params, obs, nlc=nlc, precision=precision)
    x = mortal_v4_trunk_xla(params, x, precision=precision)
    return mortal_v4_head_dqn(params, x, mask46, precision=precision)


def _parse_packed_obs_3d(
    obs_bin: jax.Array,
    obs_cont: jax.Array,
) -> tuple[jax.Array, jax.Array, int]:
    """Validate and reshape 1D or 3D `(obs_bin, obs_cont)` into `([B, 34, 30], [B, 34, 81], B)`."""
    bin_stride = MORTAL_SEQ_LEN * MORTAL_PACKED_BIN_WORDS
    cont_stride = MORTAL_SEQ_LEN * MORTAL_PACKED_CONT_CH

    if obs_bin.ndim == 1:
        if obs_bin.shape[0] % bin_stride != 0:
            raise ValueError(
                f"Expected 1D obs_bin length multiple of {bin_stride}, got {obs_bin.shape}"
            )
        b_bin = obs_bin.shape[0] // bin_stride
        obs_bin_3d = obs_bin.reshape(b_bin, MORTAL_SEQ_LEN, MORTAL_PACKED_BIN_WORDS)
    elif obs_bin.ndim == 3:
        if obs_bin.shape[1] != MORTAL_SEQ_LEN or obs_bin.shape[2] != MORTAL_PACKED_BIN_WORDS:
            raise ValueError(
                f"Expected obs_bin shape [B, {MORTAL_SEQ_LEN}, {MORTAL_PACKED_BIN_WORDS}], "
                f"got {obs_bin.shape}"
            )
        obs_bin_3d = obs_bin
    else:
        raise ValueError(f"Expected 1D or 3D obs_bin, got shape {obs_bin.shape}")

    if obs_cont.ndim == 1:
        if obs_cont.shape[0] % cont_stride != 0:
            raise ValueError(
                f"Expected 1D obs_cont length multiple of {cont_stride}, got {obs_cont.shape}"
            )
        b_cont = obs_cont.shape[0] // cont_stride
        obs_cont_3d = obs_cont.reshape(b_cont, MORTAL_SEQ_LEN, MORTAL_PACKED_CONT_CH)
    elif obs_cont.ndim == 3:
        if obs_cont.shape[1] != MORTAL_SEQ_LEN or obs_cont.shape[2] != MORTAL_PACKED_CONT_CH:
            raise ValueError(
                f"Expected obs_cont shape [B, {MORTAL_SEQ_LEN}, {MORTAL_PACKED_CONT_CH}], "
                f"got {obs_cont.shape}"
            )
        obs_cont_3d = obs_cont
    else:
        raise ValueError(f"Expected 1D or 3D obs_cont, got shape {obs_cont.shape}")

    batch = int(obs_bin_3d.shape[0])
    if int(obs_cont_3d.shape[0]) != batch:
        raise ValueError(
            f"Batch size mismatch between obs_bin ({batch}) and obs_cont ({obs_cont_3d.shape[0]})"
        )
    return obs_bin_3d, obs_cont_3d, batch


def unpack_mortal_obs_packed(
    obs_bin: jax.Array,
    obs_cont: jax.Array,
) -> jax.Array:
    """Losslessly unpack bit-packed Mortal observations into canonical NLC `[B, 34, 1012]` FP32.

    Accepts either 3D tensors (`uint32[B, 34, 30]`, `float32[B, 34, 81]`) or 1D zero-transpose
    DMA views (`uint32[B * 34 * 30]`, `float32[B * 34 * 81]`). Reconstructs all 1,012 channels
    with exact `0.000000e+00` diff via pure TPU VPU bit-shifts and 20 contiguous slice concats.
    """
    obs_bin_3d, obs_cont_3d, batch = _parse_packed_obs_3d(obs_bin, obs_cont)
    shifts = jnp.arange(32, dtype=jnp.uint32)
    bits_u32 = (obs_bin_3d.astype(jnp.uint32)[:, :, :, None] >> shifts) & jnp.uint32(1)
    bin_f32 = bits_u32.astype(jnp.float32).reshape(
        batch, MORTAL_SEQ_LEN, MORTAL_PACKED_BIN_WORDS * 32
    )[:, :, :MORTAL_PACKED_BIN_CH]
    cont_f32 = obs_cont_3d.astype(jnp.float32)

    parts = [
        cont_f32[:, :, src_lo:src_hi] if is_cont else bin_f32[:, :, src_lo:src_hi]
        for is_cont, _dst_lo, _dst_hi, src_lo, src_hi in MORTAL_PACKED_SEGMENTS
    ]
    return jnp.concatenate(parts, axis=-1)


def _mortal_v4_stem_packed(
    params: MortalV4Params,
    obs_bin_3d: jax.Array,  # [B, 34, 30] u32
    obs_cont_3d: jax.Array,  # [B, 34, 81] f32
    *,
    precision: str,
    vmem_weights: MortalB54VmemWeights | None = None,
    tiled_bt_c: int | None = None,
    return_3tap_tiled: bool = False,
) -> jax.Array:
    """Zero-concat permuted split-stem directly from packed `(obs_bin, obs_cont)`.

    Unpacks `obs_bin` with minor dim `M = B * 34` (`[30, 32, M] -> [960, M]` bf16: 128-lane
    aligned, zero `32->128` 4x padding bloat, zero 20-way slice, zero `concatenate.1`), runs
    3-pass BF16 binary contraction (`[3, 960, M] @ [3, 960, 768]`, bit-exact 24-bit FP32) +
    81-ch FP32 continuous contraction, and emits either zero-copy `[n_tiles, 2, 34*bt_c, 768]`
    for fused Pallas prologue shift-add (`return_3tap_tiled=True`), `[n_tiles, 2, 34*bt_c, 256]`,
    or canonical `[B, 34, 256]` for XLA scan.
    """
    batch = int(obs_bin_3d.shape[0])
    m_tot = batch * MORTAL_SEQ_LEN
    if vmem_weights is not None:
        w_bin_3 = vmem_weights.stem_w_bin_3
        w_cont = vmem_weights.stem_w_cont
    else:
        w_bin_3, w_cont = pack_mortal_stem_split_weights(params.stem_w)

    if tiled_bt_c is not None:
        n_tiles = batch // (2 * tiled_bt_c)
        # Reorder tiny packed inputs (4.2 MB + 11.3 MB @ B=1024) so stem emits tiled layout directly
        bin_t = (
            obs_bin_3d.astype(jnp.uint32)
            .reshape(n_tiles, 2, tiled_bt_c, MORTAL_SEQ_LEN, MORTAL_PACKED_BIN_WORDS)
            .transpose(4, 0, 1, 3, 2)
            .reshape(MORTAL_PACKED_BIN_WORDS, m_tot)
        )
        cont_2d = (
            obs_cont_3d.reshape(n_tiles, 2, tiled_bt_c, MORTAL_SEQ_LEN, MORTAL_PACKED_CONT_CH)
            .swapaxes(2, 3)
            .reshape(m_tot, MORTAL_PACKED_CONT_CH)
        )
    else:
        n_tiles = 0
        bin_t = jnp.swapaxes(
            obs_bin_3d.astype(jnp.uint32).reshape(m_tot, MORTAL_PACKED_BIN_WORDS), 0, 1
        )
        cont_2d = obs_cont_3d.reshape(m_tot, MORTAL_PACKED_CONT_CH)

    shifts = jnp.arange(32, dtype=jnp.uint32)
    x_bin_t = (
        ((bin_t[:, None, :] >> shifts[None, :, None]) & jnp.uint32(1))
        .reshape(MORTAL_PACKED_BIN_BITS, m_tot)
        .astype(jnp.bfloat16)
    )

    if precision == "fp32":
        # Single fused 3-pass BF16 contraction over K=(3, 960): zero intermediate HBM writes,
        # exact 24-bit FP32 weights ([lo, mid, hi]) x exact {0, 1} bf16 inputs.
        x_bin_3 = jnp.broadcast_to(x_bin_t[None, :, :], (3, MORTAL_PACKED_BIN_BITS, m_tot))
        y_bin = lax.dot_general(
            x_bin_3,
            w_bin_3,
            (((0, 1), (0, 1)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
    elif precision == "tf32":
        x_bin_2 = jnp.broadcast_to(x_bin_t[None, :, :], (2, MORTAL_PACKED_BIN_BITS, m_tot))
        y_bin = lax.dot_general(
            x_bin_2,
            w_bin_3[1:3],
            (((0, 1), (0, 1)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
    elif precision == "bf16":
        y_bin = lax.dot_general(
            x_bin_t,
            w_bin_3[2],
            (((0,), (0,)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
    else:
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'tf32', or 'bf16'")

    mat_dtype, prec = _precision_spec(precision)
    y_cont = lax.dot_general(
        cont_2d.astype(mat_dtype),
        w_cont.astype(mat_dtype),
        (((1,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    y3_flat = y_bin + y_cont
    if tiled_bt_c is not None:
        m_c = MORTAL_SEQ_LEN * tiled_bt_c
        if return_3tap_tiled:
            # Exact (8, 128)-aligned bitcast: m_c % 8 == 0 and 768 % 128 == 0 (zero HBM copies).
            return y3_flat.reshape(n_tiles, 2, m_c, 3 * MORTAL_CONV_CH)
        y3 = y3_flat.reshape(n_tiles, 2, MORTAL_SEQ_LEN, tiled_bt_c, 3 * MORTAL_CONV_CH)
        p0 = jnp.pad(y3[:, :, :-1, :, 0:MORTAL_CONV_CH], ((0, 0), (0, 0), (1, 0), (0, 0), (0, 0)))
        p1 = y3[:, :, :, :, MORTAL_CONV_CH : 2 * MORTAL_CONV_CH]
        p2 = jnp.pad(
            y3[:, :, 1:, :, 2 * MORTAL_CONV_CH : 3 * MORTAL_CONV_CH],
            ((0, 0), (0, 0), (0, 1), (0, 0), (0, 0)),
        )
        return ((p0 + p1) + p2).reshape(n_tiles, 2, m_c, MORTAL_CONV_CH)
    y3 = y3_flat.reshape(batch, MORTAL_SEQ_LEN, 3 * MORTAL_CONV_CH)
    p0 = jnp.pad(y3[:, :-1, 0:MORTAL_CONV_CH], ((0, 0), (1, 0), (0, 0)))
    p1 = y3[:, :, MORTAL_CONV_CH : 2 * MORTAL_CONV_CH]
    p2 = jnp.pad(y3[:, 1:, 2 * MORTAL_CONV_CH : 3 * MORTAL_CONV_CH], ((0, 0), (0, 1), (0, 0)))
    return (p0 + p1) + p2


def pack_mortal_obs_np(obs_nlc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack canonical NLC `float32[B, 34, 1012]` into lossless `(u32[B, 34, 30], f32[B, 34, 81])`."""
    arr = np.asarray(obs_nlc, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != MORTAL_SEQ_LEN or arr.shape[2] != MORTAL_IN_CH:
        raise ValueError(
            f"Expected obs_nlc shape [B, {MORTAL_SEQ_LEN}, {MORTAL_IN_CH}], got {arr.shape}"
        )
    batch = arr.shape[0]
    bin_parts: list[np.ndarray] = []
    cont_parts: list[np.ndarray] = []
    for is_cont, dst_lo, dst_hi, _src_lo, _src_hi in MORTAL_PACKED_SEGMENTS:
        sl = arr[:, :, dst_lo:dst_hi]
        if is_cont:
            cont_parts.append(sl)
        else:
            bin_parts.append(sl)
    bin_all = np.concatenate(bin_parts, axis=-1)
    cont_all = np.ascontiguousarray(np.concatenate(cont_parts, axis=-1), dtype=np.float32)
    pad_bits = MORTAL_PACKED_BIN_WORDS * 32 - MORTAL_PACKED_BIN_CH
    if pad_bits > 0:
        bin_padded = np.pad(bin_all, ((0, 0), (0, 0), (0, pad_bits)), constant_values=0.0)
    else:
        bin_padded = bin_all
    bits = (bin_padded != 0.0).astype(np.uint32).reshape(batch, MORTAL_SEQ_LEN, -1, 32)
    weights = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, None, None, :]
    obs_bin = np.ascontiguousarray(np.bitwise_or.reduce(bits * weights, axis=-1), dtype=np.uint32)
    return obs_bin, cont_all


def mortal_v4_forward_packed(
    params: MortalV4Params,
    obs_bin: jax.Array,
    obs_cont: jax.Array,
    mask46: jax.Array,
    *,
    precision: str = "fp32",
    use_pallas: bool = True,
    vmem_weights: MortalB54VmemWeights | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Mortal v4 forward pass directly from lossless bit-packed `(obs_bin, obs_cont)`."""
    obs_bin_3d, obs_cont_3d, B = _parse_packed_obs_3d(obs_bin, obs_cont)
    run_pallas = use_pallas and ((_is_tpu_target(obs_bin) or interpret) and B % 16 == 0)
    if run_pallas:
        bt_c = choose_mortal_bt_c(B)
        y3_tiled = _mortal_v4_stem_packed(
            params,
            obs_bin_3d,
            obs_cont_3d,
            precision=precision,
            vmem_weights=vmem_weights,
            tiled_bt_c=bt_c,
            return_3tap_tiled=True,
        )
        w_arg = vmem_weights if vmem_weights is not None else params
        y_tiled = mortal_b54_pallas_tiled(
            y3_tiled,
            w_arg,
            bt_c=bt_c,
            precision=precision,
            stem_3tap=True,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        return _mortal_v4_head_dqn_tiled(params, y_tiled, mask46, bt_c=bt_c, precision=precision)
    x = _mortal_v4_stem_packed(
        params,
        obs_bin_3d,
        obs_cont_3d,
        precision=precision,
        vmem_weights=vmem_weights,
        tiled_bt_c=None,
    )
    x = mortal_v4_trunk_xla(params, x, precision=precision)
    return mortal_v4_head_dqn(params, x, mask46, precision=precision)


__all__ = [
    "MORTAL_ACT_SPACE",
    "MORTAL_CA_HIDDEN",
    "MORTAL_CONV_CH",
    "MORTAL_DQN_OUT",
    "MORTAL_EXPECTED_TENSORS",
    "MORTAL_FALLBACK_ACT",
    "MORTAL_FC_DIM",
    "MORTAL_FLAT_DIM",
    "MORTAL_HEAD_CH",
    "MORTAL_ILLEGAL_Q",
    "MORTAL_IN_CH",
    "MORTAL_NUM_BLOCKS",
    "MORTAL_PACKED_BIN_CH",
    "MORTAL_PACKED_BIN_WORDS",
    "MORTAL_PACKED_CONT_CH",
    "MORTAL_PACKED_SEGMENTS",
    "MORTAL_SEQ_LEN",
    "MortalV4Params",
    "expected_mortal_v4_specs",
    "load_mortal_v4_params",
    "make_synthetic_mortal_v4_params",
    "mish_f32",
    "mortal_v4_forward",
    "mortal_v4_forward_packed",
    "mortal_v4_forward_xla",
    "mortal_v4_head_dqn",
    "mortal_v4_stem",
    "mortal_v4_trunk_xla",
    "pack_mortal_obs_np",
    "unpack_mortal_obs_packed",
]
