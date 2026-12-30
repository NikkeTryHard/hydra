"""Hydra 7.1.1 XLA primitive ops and zero-dynamic-slice encoder fallback."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.hydra711.weights import Hydra711Params


def _linear(x: jax.Array, w: jax.Array, bias: jax.Array | None, prec: str) -> jax.Array:
    """Row-major linear `x @ w^T + bias` returning FP32 in exact CUDA BF16 / TF32 / FP32 mode."""
    if prec == "bf16":
        y = lax.dot_general(
            x.astype(jnp.bfloat16),
            w.astype(jnp.bfloat16),
            dimension_numbers=(((x.ndim - 1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    elif prec == "tf32":
        y = lax.dot_general(
            x.astype(jnp.float32),
            w.astype(jnp.float32),
            dimension_numbers=(((x.ndim - 1,), (1,)), ((), ())),
            precision=lax.Precision.HIGH,
            preferred_element_type=jnp.float32,
        )
    else:
        y = lax.dot_general(
            x.astype(jnp.float32),
            w.astype(jnp.float32),
            dimension_numbers=(((x.ndim - 1,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y


def _bmm_nn(a: jax.Array, b: jax.Array, prec: str) -> jax.Array:
    """Batched `[B, M, K] @ [B, K, N] -> [B, M, N]` FP32 matching active precision."""
    if prec == "bf16":
        return lax.dot_general(
            a.astype(jnp.bfloat16),
            b.astype(jnp.bfloat16),
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
    lax_p = lax.Precision.HIGH if prec == "tf32" else lax.Precision.HIGHEST
    return lax.dot_general(
        a.astype(jnp.float32),
        b.astype(jnp.float32),
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        precision=lax_p,
        preferred_element_type=jnp.float32,
    )


def _rmsnorm(x: jax.Array, gamma: jax.Array | None, eps: float) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    rstd = lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + jnp.float32(eps))
    y = x_f32 * rstd
    if gamma is not None:
        y = y * gamma.astype(jnp.float32)
    return y


def _source_rstd(v: jax.Array, rms_eps: float) -> jax.Array:
    """Compute per-token RMS reciprocal std `[B, T]` for one AttnRes source stream."""
    v_f32 = v.astype(jnp.float32)
    return lax.rsqrt(jnp.mean(v_f32 * v_f32, axis=-1) + jnp.float32(rms_eps))


def _attnres_rmsnorm_list(
    sources: list[jax.Array],
    rstds: list[jax.Array],
    query: jax.Array,
    norm_gamma: jax.Array,
    rms_eps: float,
    inv_sqrt_w: float,
) -> jax.Array:
    """Full sublayer AttnRes over a Python list of `[B, T, W]` sources (zero dynamic-slice)."""
    if len(sources) == 1:
        return _rmsnorm(sources[0], norm_gamma, rms_eps)
    v_stack = jnp.stack(sources, axis=0).astype(jnp.float32)  # [S_cur, B, T, W]
    rstd_stack = jnp.stack(rstds, axis=0)  # [S_cur, B, T]
    qdot = jnp.einsum(
        "w,sbtw->sbt",
        query.astype(jnp.float32),
        v_stack,
        precision=lax.Precision.HIGHEST,
    )
    scores = (qdot * rstd_stack) * jnp.float32(inv_sqrt_w)
    alpha = jax.nn.softmax(scores, axis=0)
    h_mix = jnp.einsum("sbt,sbtw->btw", alpha, v_stack, precision=lax.Precision.HIGHEST)
    return _rmsnorm(h_mix, norm_gamma, rms_eps)


def _attnres_rmsnorm(
    v_bank: jax.Array,
    query: jax.Array,
    norm_gamma: jax.Array,
    s_idx: jax.Array | int,
    rms_eps: float,
    inv_sqrt_w: float,
) -> jax.Array:
    """Full sublayer AttnRes with `1 / sqrt(W)` scaling followed by pre-sublayer RMSNorm."""
    s_max = v_bank.shape[0]
    v_f32 = v_bank.astype(jnp.float32)
    rstd = lax.rsqrt(jnp.mean(v_f32 * v_f32, axis=-1) + jnp.float32(rms_eps))  # [S_max, B, T]
    qdot = jnp.einsum(
        "w,sbtw->sbt",
        query.astype(jnp.float32),
        v_f32,
        precision=lax.Precision.HIGHEST,
    )  # [S_max, B, T]
    scores = (qdot * rstd) * jnp.float32(inv_sqrt_w)
    valid = jnp.arange(s_max, dtype=jnp.int32) <= jnp.asarray(s_idx, dtype=jnp.int32)
    scores = jnp.where(valid[:, None, None], scores, jnp.float32(-1.0e30))
    alpha = jax.nn.softmax(scores, axis=0)
    h_mix = jnp.einsum("sbt,sbtw->btw", alpha, v_f32, precision=lax.Precision.HIGHEST)
    return _rmsnorm(h_mix, norm_gamma, rms_eps)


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


def _hydra711_encoder_xla(
    params: Hydra711Params,
    v0: jax.Array,
    *,
    prec: str,
    rms_eps: float,
) -> jax.Array:
    """Python-unrolled 8-layer Full-AttnRes encoder (zero `lax.scan` / `dynamic_update_slice`)."""
    B, T, W = v0.shape
    D = int(params.blk_qgkv_w.shape[0])
    H = int(params.blk_q_norm.shape[1])
    HD = int(params.blk_q_norm.shape[2])
    inv_sqrt_w = 1.0 / math.sqrt(float(W))
    inv_sqrt_hd = jnp.float32(1.0 / math.sqrt(float(HD)))
    bank_dt = jnp.bfloat16 if prec == "bf16" else jnp.float32

    sources: list[jax.Array] = [v0]
    rstds: list[jax.Array] = [_source_rstd(v0, rms_eps)]

    for l in range(D):
        s_attn = 2 * l
        s_ff = s_attn + 1

        x_attn = _attnres_rmsnorm_list(
            sources, rstds, params.attnres_q[s_attn], params.blk_norm_attn[l], rms_eps, inv_sqrt_w
        )
        qgkv = _linear(x_attn, params.blk_qgkv_w[l], None, prec).reshape(B, T, 4, H, HD)
        q = _rmsnorm(qgkv[:, :, 0], params.blk_q_norm[l][None, None, :, :], rms_eps)
        g = qgkv[:, :, 1]
        k = _rmsnorm(qgkv[:, :, 2], params.blk_k_norm[l][None, None, :, :], rms_eps)
        v = qgkv[:, :, 3]

        if prec == "bf16":
            attn_scores = (
                lax.dot_general(
                    q.astype(jnp.bfloat16),
                    k.astype(jnp.bfloat16),
                    dimension_numbers=(((3,), (3,)), ((0, 2), (0, 2))),
                    preferred_element_type=jnp.float32,
                )
                * inv_sqrt_hd
            )  # [B, H, T, T]
            attn_probs = jax.nn.softmax(attn_scores, axis=-1)
            attn_raw = lax.dot_general(
                attn_probs.astype(jnp.bfloat16),
                v.astype(jnp.bfloat16),
                dimension_numbers=(((3,), (1,)), ((0, 1), (0, 2))),
                preferred_element_type=jnp.float32,
            ).transpose(0, 2, 1, 3)  # [B, T, H, HD]
        else:
            lax_p = lax.Precision.HIGH if prec == "tf32" else lax.Precision.HIGHEST
            attn_scores = (
                lax.dot_general(
                    q,
                    k,
                    dimension_numbers=(((3,), (3,)), ((0, 2), (0, 2))),
                    precision=lax_p,
                    preferred_element_type=jnp.float32,
                )
                * inv_sqrt_hd
            )
            attn_probs = jax.nn.softmax(attn_scores, axis=-1)
            attn_raw = lax.dot_general(
                attn_probs,
                v,
                dimension_numbers=(((3,), (1,)), ((0, 1), (0, 2))),
                precision=lax_p,
                preferred_element_type=jnp.float32,
            ).transpose(0, 2, 1, 3)

        attn_gated = (attn_raw * jax.nn.sigmoid(g)).reshape(B, T, W)
        attn_out = _linear(attn_gated, params.blk_attn_out_w[l], None, prec)
        v_attn = _rmsnorm(attn_out, params.blk_post_attn_norm[l], rms_eps).astype(bank_dt)
        sources.append(v_attn)
        rstds.append(_source_rstd(v_attn, rms_eps))

        x_ff = _attnres_rmsnorm_list(
            sources, rstds, params.attnres_q[s_ff], params.blk_norm_ff[l], rms_eps, inv_sqrt_w
        )
        ff_h = jax.nn.gelu(
            _linear(x_ff, params.blk_ff0_w[l], params.blk_ff0_b[l], prec), approximate=False
        )
        ff_out = _linear(ff_h, params.blk_ff2_w[l], None, prec)
        v_ff = _rmsnorm(ff_out, params.blk_post_ff_norm[l], rms_eps).astype(bank_dt)
        sources.append(v_ff)
        rstds.append(_source_rstd(v_ff, rms_eps))

    return _attnres_rmsnorm_list(
        sources, rstds, params.attnres_q[2 * D], params.final_norm, rms_eps, inv_sqrt_w
    )
