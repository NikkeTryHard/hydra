"""Mortal v4 stem, 54-block trunk, and Dueling DQN head primitives."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.mortal.weights import (
    _LOG2E,
    MORTAL_ACT_SPACE,
    MORTAL_CONV_CH,
    MORTAL_FALLBACK_ACT,
    MORTAL_FLAT_DIM,
    MORTAL_HEAD_CH,
    MORTAL_ILLEGAL_Q,
    MORTAL_IN_CH,
    MORTAL_NUM_BLOCKS,
    MORTAL_SEQ_LEN,
    MortalV4Params,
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
