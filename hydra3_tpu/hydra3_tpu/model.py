"""100%-bit-faithful JAX implementation of Hydra3 v7.2 Actor & PrivQCritic.

Matches the verified CUDA reference equations across:
- Event-GRU front-end (kind==3 kPubEvChi chi_geom, causal DWConv1d x2, 72-step GRU,
  branchless MXU scatter-mean + scatter-last into 39 tokens)
- Spatial + temporal Stem + Block-AttnRes (kSubsPerBlk=4, unscaled key dot)
- Per-head QK-RMSNorm + 16-edge 39x39 Graph-Bias G1 Attention + SwiGLU FFN
- EditScorer (16-byte desc_i8 decoder, pre-activation residual INSIDE SiLU,
  Actor logit softcap 18.0, PrivQ dist_q_rank4 + linear regret head)
- ValueHead (PMA-4 + SimBaV2 Hyper-MLP unit-sphere L2 + rank4 + 21-bin HL-Gauss)
- BeliefHeads (B1_CD1 rank-128 + 20-iter log-Sinkhorn + exact 4x4 Schur VJP + B2a/b)

Supports pluggable Pallas Mosaic TPU kernel backends (`xla`, `tier15`, `tier2`).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import os
from collections.abc import Mapping
from functools import partial
from typing import Any, Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .config import (
    BELIEF_RANK,
    HEAD_DIM,
    MAX_ATTNRES_SOURCES,
    READOUT_GLOB_SLOTS,
    RED5_FACES,
    SEQ_LEN,
    V72ModelConfig,
    attnres_source_slots,
    build_edge_type_39x39,
    build_edge_type_39x39_directed,
    supports_vertical_vmem_backbone,
)
from .kernels.event_gru_vmem import compute_next_info
from .kernels.stem_pack_3g_packed_vmem import unpack_tok_pub_packed_jax
from .s3_symmetry import sanitize_tok_pub_s3, sanitize_tok_pub_s3_packed
from .vgrp_h3grp2 import perms24_to_marginals4x4

ParamsDict = dict[str, jax.Array]

_EDGE_TYPE_39X39 = build_edge_type_39x39()
_EDGE_TYPE_39X39_DIRECTED = build_edge_type_39x39_directed()

# Exact lexicographic S_4 seat->rank permutations (`sigma(seat) = rank`) and 6-term marginal indices.
_S4_PERMS_SEAT_TO_RANK: tuple[tuple[int, int, int, int], ...] = tuple(
    (int(p[0]), int(p[1]), int(p[2]), int(p[3])) for p in itertools.permutations(range(4))
)
_S4_PERMS_NP: np.ndarray = np.asarray(_S4_PERMS_SEAT_TO_RANK, dtype=np.int32)
_S4_R0_NP: np.ndarray = _S4_PERMS_NP[:, 0].copy()
_S4_R1_NP: np.ndarray = _S4_PERMS_NP[:, 1].copy()
_S4_R2_NP: np.ndarray = _S4_PERMS_NP[:, 2].copy()
_S4_R3_NP: np.ndarray = _S4_PERMS_NP[:, 3].copy()
_S4_MARG_IDX_6X4X4: np.ndarray = np.asarray(
    [
        [
            [k for k, perm in enumerate(_S4_PERMS_SEAT_TO_RANK) if perm[seat] == rank][term_i]
            for rank in range(4)
        ]
        for term_i in range(6)
        for seat in range(4)
    ],
    dtype=np.int32,
).reshape(6, 4, 4)
_S4_MARG_K0_NP, _S4_MARG_K1_NP, _S4_MARG_K2_NP, _S4_MARG_K3_NP, _S4_MARG_K4_NP, _S4_MARG_K5_NP = (
    _S4_MARG_IDX_6X4X4[i].copy() for i in range(6)
)
for _arr in (
    _S4_R0_NP,
    _S4_R1_NP,
    _S4_R2_NP,
    _S4_R3_NP,
    _S4_MARG_K0_NP,
    _S4_MARG_K1_NP,
    _S4_MARG_K2_NP,
    _S4_MARG_K3_NP,
    _S4_MARG_K4_NP,
    _S4_MARG_K5_NP,
):
    _arr.setflags(write=False)


def assignment4x4_perm24_and_marginals(
    A: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-VPU FP32 4x4 assignment-family 24-perm scores, log-probs, and marginals (Lean Thm 90).

    Double-centers `A [..., 4, 4]` onto the exact 9-DoF row/column gauge subspace, evaluates all
    24 `S_4` permutation scores (`sigma: seat -> rank`) and 16 exact 6-term marginal sums using
    pure FP32 VPU elementwise ops (zero MXU matmul / zero Precision.HIGHEST emulation).

    Returns `(A_c [..., 4, 4], s_24 [..., 24], log_q24 [..., 24], M [..., 4, 4])`.
    """
    a_f = A.astype(jnp.float32)
    a_c = (
        a_f
        - jnp.mean(a_f, axis=-1, keepdims=True)
        - jnp.mean(a_f, axis=-2, keepdims=True)
        + jnp.mean(a_f, axis=(-2, -1), keepdims=True)
    )
    s_012 = (a_c[..., 0, _S4_R0_NP] + a_c[..., 1, _S4_R1_NP]) + a_c[..., 2, _S4_R2_NP]
    s_24 = s_012 + a_c[..., 3, _S4_R3_NP]
    max_s = lax.stop_gradient(jnp.max(s_24, axis=-1, keepdims=True))
    shifted = s_24 - max_s
    exp_s = jnp.exp(shifted)
    sum_exp = jnp.sum(exp_s, axis=-1, keepdims=True)
    log_q24 = shifted - jnp.log(sum_exp)
    q_24 = exp_s / sum_exp
    marginals = (
        (q_24[..., _S4_MARG_K0_NP] + q_24[..., _S4_MARG_K1_NP])
        + (q_24[..., _S4_MARG_K2_NP] + q_24[..., _S4_MARG_K3_NP])
    ) + (q_24[..., _S4_MARG_K4_NP] + q_24[..., _S4_MARG_K5_NP])
    return a_c, s_24, log_q24, marginals


class ModelOutputs(NamedTuple):
    """Unified forward outputs for Actor or PrivQCritic."""

    encoded: jax.Array  # [B, 39, W] bf16
    action_logits: jax.Array | None  # [TC] or [B, 32] f32 (Actor softcapped logits or PrivQ Q_u)
    q_rank4_logits: jax.Array | None  # [TC, 4] or [B, 32, 4] f32 (PrivQ dist_q_rank4 only)
    regret_logits: jax.Array | None  # [TC] or [B, 32] f32 (PrivQ regret head only)
    rank4_logits: jax.Array | None  # [B, 4, 4] f32
    hlgauss_logits: jax.Array | None  # [B, 21] f32
    b1_logits: jax.Array | None  # [B, 4, 37] f32 (Actor only)
    b1_probs: jax.Array | None  # [B, 4, 37] f32 (Actor only, if row/col sums passed)
    b2_wait_logits: jax.Array | None  # [B, 3, 34] f32 (Actor only)
    b2_danger_logits: jax.Array | None  # [B, 3, 34] f32 (Actor only)
    q_opp_rank4_logits: jax.Array | None = (
        None  # [TC, 3, 4] or [B, 32, 3, 4] f32 (PrivQ qboost_4seat only)
    )
    actor_q_pub_rank4_logits: jax.Array | None = (
        None  # [TC, 4] or [B, 32, 4] f32 (Actor ABC-1b Q_pub_rank4 only)
    )
    loop_tap: jax.Array | None = (
        None  # Optional final-normed with_rec_loops(K-1) enc_tap readout (ready directly for EditScorer)
    )
    perm24_logits: jax.Array | None = (
        None  # [B, 24] f32 (PrivQ critic_perm24 Birkhoff 24-perm head only)
    )
    assign4x4_logits: jax.Array | None = (
        None  # [B, 4, 4] f32 double-centered 9-DoF logits (PrivQ critic_assign4x4 only)
    )


def _bf16(x: jax.Array) -> jax.Array:
    return x.astype(jnp.bfloat16)


def _f32(x: jax.Array) -> jax.Array:
    return x.astype(jnp.float32)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _softmax_rank4_st_impl(q_rk4: jax.Array, eta: float) -> jax.Array:
    return jax.nn.softmax(_f32(q_rk4), axis=-1)


def _softmax_rank4_st_fwd(q_rk4: jax.Array, eta: float):
    p = jax.nn.softmax(_f32(q_rk4), axis=-1)
    return p, (p, jnp.empty((0,), dtype=q_rk4.dtype))


def _softmax_rank4_st_bwd(eta: float, res, g_p: jax.Array):
    p, q_dt = res
    g_f = _f32(g_p)
    dot = jnp.sum(g_f * p, axis=-1, keepdims=True)
    g_mean = jnp.mean(g_f, axis=-1, keepdims=True)
    # 2C safe_clamped_st: gate eta=0 when pushing past an already-saturated simplex vertex
    push_past_vertex = jnp.any((p >= 1.0 - 1.0e-4) & (g_f < g_mean), axis=-1, keepdims=True)
    eff_eta = jnp.where(push_past_vertex, jnp.float32(0.0), jnp.float32(eta))
    g_ex = p * (g_f - dot)
    g_unif = 0.25 * (g_f - g_mean)
    dq = (1.0 - eff_eta) * g_ex + eff_eta * g_unif
    return (dq.astype(q_dt.dtype),)


_softmax_rank4_st_impl.defvjp(_softmax_rank4_st_fwd, _softmax_rank4_st_bwd)


def softmax_rank4_st(q_rk4: jax.Array, eta: float = 0.25) -> jax.Array:
    """VR-1D non-vanishing straight-through 4-rank softmax (zero-sum, uniform scale-matched).

    Forward is exact `softmax(q_rk4, axis=-1)` in FP32. Backward mixes `(1 - eta)` of the exact
    softmax VJP with `eta` of the uniform linear VJP `0.25 * (g_p - mean(g_p))`, guaranteeing
    strictly zero-sum logit gradients, positive inner product with the true Jacobian everywhere,
    and a non-vanishing gradient floor when `p` sharpens on endgame/fork states.
    """
    return _softmax_rank4_st_impl(q_rk4, float(eta))


def _align_u4_to_q_rank4(u4: jax.Array, q_rk4_shape: tuple[int, ...]) -> jax.Array:
    """Broadcast-align `u4` (`[4]`, `[B, 4]`, or `[..., 4]`) to `q_rk4_shape` (`[..., 4]`)."""
    if u4.ndim == 1 or u4.ndim == len(q_rk4_shape):
        return u4
    if 1 < u4.ndim < len(q_rk4_shape) and u4.shape[:-1] == q_rk4_shape[: u4.ndim - 1]:
        n_ins = len(q_rk4_shape) - u4.ndim
        return u4.reshape(u4.shape[:-1] + (1,) * n_ins + (4,))
    return u4


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _reprice_q_rank4_st_impl(q_rk4: jax.Array, u4: jax.Array, eta: float) -> jax.Array:
    p = jax.nn.softmax(_f32(q_rk4), axis=-1)
    return jnp.sum(p * _f32(u4), axis=-1)


def _reprice_q_rank4_st_fwd(q_rk4: jax.Array, u4: jax.Array, eta: float):
    p = jax.nn.softmax(_f32(q_rk4), axis=-1)
    u4_f = _f32(u4)
    q_u = jnp.sum(p * u4_f, axis=-1)
    return q_u, (p, u4_f, q_u, jnp.empty((0,), dtype=q_rk4.dtype), jnp.empty((0,), dtype=u4.dtype))


def _reprice_q_rank4_st_bwd(eta: float, res, dq_u: jax.Array):
    p, u4_f, q_u, q_dt, u_dt = res
    dq_f = _f32(dq_u)
    u_max = jnp.max(u4_f, axis=-1)
    u_min = jnp.min(u4_f, axis=-1)
    # 2C safe_clamped_st: gate eta=0 when dq_u pushes past a saturated extreme utility vertex!
    push_past_hi = (dq_f < 0.0) & (q_u >= u_max - 1.0e-4)
    push_past_lo = (dq_f > 0.0) & (q_u <= u_min + 1.0e-4)
    eff_eta = jnp.where(push_past_hi | push_past_lo, jnp.float32(0.0), jnp.float32(eta))[..., None]
    g_ex = p * (u4_f - q_u[..., None])
    g_unif = 0.25 * (u4_f - jnp.mean(u4_f, axis=-1, keepdims=True))
    dq_rk4 = dq_f[..., None] * ((1.0 - eff_eta) * g_ex + eff_eta * g_unif)
    return dq_rk4.astype(q_dt.dtype), jnp.zeros(u4_f.shape, dtype=u_dt.dtype)


_reprice_q_rank4_st_impl.defvjp(_reprice_q_rank4_st_fwd, _reprice_q_rank4_st_bwd)


def reprice_q_rank4_st(q_rk4: jax.Array, u4: jax.Array, eta: float = 0.25) -> jax.Array:
    """VR-1D non-vanishing straight-through repricing `q_rk4 -> sum(softmax(q_rk4) * u4)`.

    Accepts either shared 1D `u4 [4]` (bit-identical to `v72_model_bwd.cu:439-456`) or
    per-sample `u4 [B, 4]` / `[..., 4]`, aligning leading batch dims when scoring `[B, K, 4]`.
    """
    u4_aligned = _align_u4_to_q_rank4(u4, q_rk4.shape)
    return _reprice_q_rank4_st_impl(q_rk4, u4_aligned, float(eta))


def _reprice_q_rank4_from_logits(
    q_rk4: jax.Array,
    u4: jax.Array,
    *,
    fix_qmse_jacobian: bool = False,
    cand_game_id: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    batch_size: int | None = None,
) -> jax.Array:
    """Reprice `q_rk4` (`[B, 4]`, `[B, 32, 4]`, or `[TC, 4]`) with per-sample `u4`."""
    u4_f = _f32(u4)
    if (
        cand_game_id is not None
        and q_rk4.ndim == 2
        and u4_f.ndim == 2
        and q_rk4.shape[0] != u4_f.shape[0]
    ):
        b_lim = int(batch_size) if batch_size is not None else int(u4_f.shape[0])
        g_safe = jnp.clip(cand_game_id.astype(jnp.int32), 0, max(b_lim - 1, 0))
        u4_f = u4_f[g_safe]
    u4_aligned = _align_u4_to_q_rank4(u4_f, q_rk4.shape)
    if fix_qmse_jacobian:
        out = reprice_q_rank4_st(q_rk4, u4_aligned, eta=0.25)
    else:
        out = jnp.sum(jax.nn.softmax(_f32(q_rk4), axis=-1) * u4_aligned, axis=-1)
    if q_rk4.ndim == 3 and legal_counts is not None:
        slot_k = jnp.arange(q_rk4.shape[1], dtype=jnp.int32)[None, :]
        vf = (slot_k < legal_counts.astype(jnp.int32)[:, None]).astype(jnp.float32)
        out = out * vf
    elif cand_game_id is not None and q_rk4.ndim == 2 and batch_size is not None:
        out = out * (cand_game_id.astype(jnp.int32) < int(batch_size)).astype(jnp.float32)
    return out


def reprice_q4_rel_from_rank4(
    q_rank4_logits: jax.Array,
    q_opp_rank4_logits: jax.Array,
    rank4_weights: jax.Array,
    *,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
    """Reprice acting-seat and 3-opponent rank-4 logits into 4-seat relative utilities `[..., 4]` f32.

    Matches CUDA `v72_dist_q_rank4_reprice_all4_kernel` (`v72_model_fwd.cu:285-315`) bit-for-bit:
    - `q4_rel[..., 0] = sum(softmax(q_rank4_logits) * w[..., 0, :])` (acting seat, relative 0)
    - `q4_rel[..., 1 + o] = sum(softmax(q_opp_rank4_logits[..., o, :]) * w[..., 1 + o, :])` for
      `o in (0, 1, 2)` (relative opponent seats +1 shimocha, +2 toimen, +3 kamicha).

    Accepts `q_opp_rank4_logits` in either canonical `[..., 3, 4]` or flat `[..., 12]` layout,
    and `rank4_weights` in shared `[4]`, per-sample `[..., 4]`, or per-relative-seat
    `[..., 4_rel, 4_rank]` (including `[B, 4_rel, 4_rank]` broadcast over `[B, K, 4]`).
    When `valid_mask` (`[...]` bool/float) is supplied, illegal slots are masked to `0.0`.
    """
    q_act = _f32(q_rank4_logits)
    if q_act.shape[-1] != 4:
        raise ValueError(f"q_rank4_logits last dim must be 4, got shape {q_rank4_logits.shape}")
    lead_shape = q_act.shape[:-1]
    q_opp = _f32(q_opp_rank4_logits)
    if q_opp.shape == lead_shape + (12,):
        q_opp = q_opp.reshape(lead_shape + (3, 4))
    elif q_opp.shape != lead_shape + (3, 4):
        raise ValueError(
            f"q_opp_rank4_logits shape {q_opp_rank4_logits.shape} incompatible with "
            f"q_rank4_logits shape {q_rank4_logits.shape}; expected "
            f"{lead_shape + (3, 4)} or {lead_shape + (12,)}"
        )
    w = _f32(rank4_weights)
    if w.shape[-1] != 4:
        raise ValueError(f"rank4_weights last dim must be 4, got shape {rank4_weights.shape}")
    q_all = jnp.concatenate([q_act[..., None, :], q_opp], axis=-2)  # [..., 4_rel_seat, 4_rank]
    probs = jax.nn.softmax(q_all, axis=-1)
    if w.ndim == 1 or w.shape == lead_shape + (4, 4):
        w_b = w
    elif w.shape == lead_shape + (4,):
        w_b = w[..., None, :]
    elif (
        w.ndim >= 2
        and w.shape[-2:] == (4, 4)
        and (w.ndim - 2) < len(lead_shape)
        and w.shape[:-2] == lead_shape[: w.ndim - 2]
    ):
        n_ins = len(lead_shape) - (w.ndim - 2)
        w_b = w.reshape(w.shape[:-2] + (1,) * n_ins + (4, 4))
    elif w.ndim < q_act.ndim and w.shape[:-1] == lead_shape[: w.ndim - 1]:
        n_ins = (q_act.ndim - w.ndim) + 1
        w_b = w.reshape(w.shape[:-1] + (1,) * n_ins + (4,))
    else:
        w_b = w
    q4_rel = jnp.sum(probs * w_b, axis=-1)  # [..., 4] f32
    if valid_mask is not None:
        q4_rel = q4_rel * _f32(valid_mask)[..., None]
    return q4_rel


def _has_qboost_4seat_head(params: ParamsDict, cfg: V72ModelConfig) -> bool:
    """Return True iff PrivQ 4-seat opponent rank-4 head is enabled and present in `params`."""
    return bool(
        cfg.is_priv_qcritic
        and cfg.enable_dist_q_rank4
        and cfg.enable_qboost_4seat
        and ("scorer.w_q_rank4_opp" in params)
        and ("scorer.b_q_rank4_opp" in params)
    )


@jax.custom_vjp
def _gemm_bf16_to_f32(x: jax.Array, w: jax.Array) -> jax.Array:
    """Exact replica of detail::gemm_fwd_bf16_to_f32: FP32 output with pure BF16 MXU VJP.

    Without custom_vjp, JAX differentiates both `_gemm_bf16_to_f32` and `bf16(dot_general(...))`
    with an FP32 cotangent against BF16 weights/activations, causing XLA TPU to emit 6-pass
    emulated mixed `F32 x BF16` matmuls across Stem, PMA-4, ValueHead, and BeliefHeads.
    """
    return lax.dot_general(
        _bf16(x),
        _bf16(w),
        dimension_numbers=(((x.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def _gemm_bf16_to_f32_fwd(x: jax.Array, w: jax.Array):
    x_bf = _bf16(x)
    w_bf = _bf16(w)
    y = lax.dot_general(
        x_bf,
        w_bf,
        dimension_numbers=(((x_bf.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return y, (x_bf, w_bf, jnp.empty((0,), dtype=x.dtype), jnp.empty((0,), dtype=w.dtype))


def _gemm_bf16_to_f32_bwd(res, g_out: jax.Array):
    x_bf, w_bf, x_dt, w_dt = res
    g_bf = _bf16(g_out)
    dx = lax.dot_general(
        g_bf,
        w_bf,
        dimension_numbers=(((g_bf.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    lead_axes = tuple(range(g_bf.ndim - 1))
    dw = lax.dot_general(
        g_bf,
        x_bf,
        dimension_numbers=((lead_axes, lead_axes), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return dx.astype(x_dt.dtype), dw.astype(w_dt.dtype)


_gemm_bf16_to_f32.defvjp(_gemm_bf16_to_f32_fwd, _gemm_bf16_to_f32_bwd)


def _gemm_bf16(x: jax.Array, w: jax.Array) -> jax.Array:
    """Exact replica of detail::gemm_fwd_bf16: bf16(x_bf16 @ w_bf16^T) with pure BF16 MXU VJP."""
    return _bf16(_gemm_bf16_to_f32(x, w))


@jax.custom_vjp
def _bmm_nn_bf16(a: jax.Array, b: jax.Array) -> jax.Array:
    """Batched `[B, M, K] @ [B, K, N] -> [B, M, N]` BF16 with pure BF16 MXU VJP (zero F32xBF16!)."""
    return _bf16(
        lax.dot_general(
            _bf16(a),
            _bf16(b),
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
    )


def _bmm_nn_bf16_fwd(a: jax.Array, b: jax.Array):
    a_bf = _bf16(a)
    b_bf = _bf16(b)
    y = _bf16(
        lax.dot_general(
            a_bf,
            b_bf,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
    )
    return y, (a_bf, b_bf, jnp.empty((0,), dtype=a.dtype), jnp.empty((0,), dtype=b.dtype))


def _bmm_nn_bf16_bwd(res, g_out: jax.Array):
    a_bf, b_bf, a_dt, b_dt = res
    g_bf = _bf16(g_out)
    da = lax.dot_general(
        g_bf,
        b_bf,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    db = lax.dot_general(
        a_bf,
        g_bf,
        dimension_numbers=(((1,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    return da.astype(a_dt.dtype), db.astype(b_dt.dtype)


_bmm_nn_bf16.defvjp(_bmm_nn_bf16_fwd, _bmm_nn_bf16_bwd)


@jax.custom_vjp
def _bmm_nt_bf16_to_f32(a: jax.Array, b: jax.Array) -> jax.Array:
    """Batched `[B, M, K] @ [B, N, K]^T -> [B, M, N]` FP32 with pure BF16 MXU VJP (zero F32xBF16!)."""
    return lax.dot_general(
        _bf16(a),
        _bf16(b),
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )


def _bmm_nt_bf16_to_f32_fwd(a: jax.Array, b: jax.Array):
    a_bf = _bf16(a)
    b_bf = _bf16(b)
    y = lax.dot_general(
        a_bf,
        b_bf,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    return y, (a_bf, b_bf, jnp.empty((0,), dtype=a.dtype), jnp.empty((0,), dtype=b.dtype))


def _bmm_nt_bf16_to_f32_bwd(res, g_out: jax.Array):
    a_bf, b_bf, a_dt, b_dt = res
    g_bf = _bf16(g_out)
    da = lax.dot_general(
        g_bf,
        b_bf,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    db = lax.dot_general(
        g_bf,
        a_bf,
        dimension_numbers=(((1,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    return da.astype(a_dt.dtype), db.astype(b_dt.dtype)


_bmm_nt_bf16_to_f32.defvjp(_bmm_nt_bf16_to_f32_fwd, _bmm_nt_bf16_to_f32_bwd)


@jax.custom_vjp
def _red5_proj_bf16(red5_toks: jax.Array, w_red5: jax.Array) -> jax.Array:
    """Per-red5 `[B, 3, W] x [3, R, W] -> [B, 3, R]` BF16 with pure BF16 MXU VJP."""
    r_bf = _bf16(jnp.swapaxes(red5_toks, 0, 1))
    w_bf = _bf16(w_red5)
    y = lax.dot_general(
        r_bf,
        w_bf,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    return _bf16(jnp.swapaxes(y, 0, 1))


def _red5_proj_bf16_fwd(red5_toks: jax.Array, w_red5: jax.Array):
    r_bf = _bf16(jnp.swapaxes(red5_toks, 0, 1))  # [3, B, W]
    w_bf = _bf16(w_red5)  # [3, R, W]
    y = lax.dot_general(
        r_bf,
        w_bf,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    return _bf16(jnp.swapaxes(y, 0, 1)), (
        r_bf,
        w_bf,
        jnp.empty((0,), dtype=red5_toks.dtype),
        jnp.empty((0,), dtype=w_red5.dtype),
    )


def _red5_proj_bf16_bwd(res, g_out: jax.Array):
    r_bf, w_bf, r_dt, w_dt = res
    g_bf = _bf16(jnp.swapaxes(g_out, 0, 1))  # [3, B, R]
    dr = lax.dot_general(
        g_bf,
        w_bf,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )  # [3, B, W]
    dw = lax.dot_general(
        g_bf,
        r_bf,
        dimension_numbers=(((1,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )  # [3, R, W]
    return jnp.swapaxes(dr, 0, 1).astype(r_dt.dtype), dw.astype(w_dt.dtype)


_red5_proj_bf16.defvjp(_red5_proj_bf16_fwd, _red5_proj_bf16_bwd)


def _rmsnorm_bf16(x: jax.Array, gamma: jax.Array, eps: float) -> jax.Array:
    xf = _f32(x)
    rstd = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return _bf16(xf * rstd * _f32(_bf16(gamma)))


def _block_attnres(sources: list[jax.Array], q_param: jax.Array, eps: float) -> jax.Array:
    """Exact replica of v72_attnres_qk.cu:225-345 (unweighted key norm, UNSCALED dot)."""
    if len(sources) == 1:
        return _bf16(sources[0])
    xs = jnp.stack([_f32(_bf16(s)) for s in sources], axis=0)  # [M, B, 39, W]
    qf = _f32(_bf16(q_param))  # [W]
    rstd = lax.rsqrt(jnp.mean(xs * xs, axis=-1) + eps)  # [M, B, 39]
    logits = jnp.sum(xs * qf, axis=-1) * rstd  # [M, B, 39], NO 1/sqrt(W)
    alpha = jax.nn.softmax(logits, axis=0)  # [M, B, 39]
    out = jnp.sum(alpha[..., None] * xs, axis=0)  # [B, 39, W]
    return _bf16(out)


def _tile37_to_face(tile37: jax.Array) -> jax.Array:
    face = jnp.where(tile37 < 34, tile37, -1)
    face = jnp.where(tile37 == 34, 4, face)
    face = jnp.where(tile37 == 35, 13, face)
    face = jnp.where(tile37 == 36, 22, face)
    return face


def _select_event_gru_fused_40_op(
    ops: Mapping[str, Any],
    *,
    want_retro: bool,
    want_retro_residual: bool = False,
) -> Any:
    """Select a padded-40 fused Event-GRU op matching `(want_retro, want_retro_residual)` strictly."""
    want_res = bool(want_retro_residual)
    want_rep = bool(want_retro) and (not want_res)

    def _matches(op_obj: Any) -> bool:
        return (bool(getattr(op_obj, "retro_residual", False)) == want_res) and (
            want_res or (bool(getattr(op_obj, "retro_event_pool", False)) == want_rep)
        )

    eg_op_40: Any = None
    if "event_gru_fused_40" in ops:
        cand_40 = ops["event_gru_fused_40"]
        if _matches(cand_40):
            eg_op_40 = cand_40
        elif want_res and hasattr(cand_40, "retro_res"):
            cand_rr = cand_40.retro_res
            if _matches(cand_rr):
                eg_op_40 = cand_rr
        elif want_rep and hasattr(cand_40, "retro"):
            cand_r = cand_40.retro
            if _matches(cand_r):
                eg_op_40 = cand_r
    if eg_op_40 is None and ops.get("event_gru_fused") is not None:
        cand_f = ops["event_gru_fused"]
        if (
            want_res
            and (not bool(getattr(cand_f, "retro_residual", False)))
            and hasattr(cand_f, "retro_res")
        ):
            eg_op = cand_f.retro_res
        elif (
            want_rep
            and (not bool(getattr(cand_f, "retro_event_pool", False)))
            and hasattr(cand_f, "retro")
        ):
            eg_op = cand_f.retro
        else:
            eg_op = cand_f
        if _matches(eg_op):
            cand_p40 = getattr(eg_op, "padded_40", None)
            if cand_p40 is not None and (
                bool(getattr(cand_p40, "retro_residual", want_res)) == want_res
                and (
                    want_res or (bool(getattr(cand_p40, "retro_event_pool", want_rep)) == want_rep)
                )
            ):
                eg_op_40 = cand_p40
    return eg_op_40


def event_gru_forward(
    params: ParamsDict,
    events_u32: jax.Array,
    event_lens: jax.Array,
    *,
    gru_fp32_matmul: bool = False,
    custom_gru_fn: Any = None,
    custom_gru_tb_fn: Any = None,
    custom_gru_fused_fn: Any = None,
    retro_event_pool: bool = False,
    retro_event_residual: bool = False,
) -> jax.Array:
    """Exact bit-faithful Hydra3 v7.2 Event-GRU front-end -> [B, 39, W] BF16."""
    want_res = bool(retro_event_residual)
    want_retro = bool(retro_event_pool) and (not want_res)
    if custom_gru_fused_fn is not None and (not gru_fp32_matmul):
        fused_fn: Any = None
        if want_res:
            if bool(getattr(custom_gru_fused_fn, "retro_residual", False)):
                fused_fn = custom_gru_fused_fn
            elif hasattr(custom_gru_fused_fn, "retro_res"):
                cand_rr = custom_gru_fused_fn.retro_res
                if bool(getattr(cand_rr, "retro_residual", False)):
                    fused_fn = cand_rr
        else:
            if (not bool(getattr(custom_gru_fused_fn, "retro_residual", False))) and (
                bool(getattr(custom_gru_fused_fn, "retro_event_pool", False)) == want_retro
            ):
                fused_fn = custom_gru_fused_fn
            elif want_retro and hasattr(custom_gru_fused_fn, "retro"):
                cand_r = custom_gru_fused_fn.retro
                if (not bool(getattr(cand_r, "retro_residual", False))) and (
                    bool(getattr(cand_r, "retro_event_pool", False)) == want_retro
                ):
                    fused_fn = cand_r
        if fused_fn is not None:
            base_args = (
                events_u32,
                event_lens,
                params["event_gru.emb_table"],
                params["event_gru.dw1_w"],
                params["event_gru.dw1_b"],
                params["event_gru.dw2_w"],
                params["event_gru.dw2_b"],
                params["event_gru.gru_wx"],
                params["event_gru.gru_wh"],
                params["event_gru.gru_bx"],
                params["event_gru.gru_bh"],
                params["event_gru.w_out_proj"],
            )
            if want_res:
                return fused_fn(
                    *base_args,
                    params["event_gru.retro_alpha"],
                    params["event_gru.w_censor"],
                )
            return fused_fn(*base_args)
    B, T = events_u32.shape
    lens = jnp.clip(event_lens.astype(jnp.int32), 0, T)
    emb = _f32(params["event_gru.emb_table"])
    dw1_w = _f32(params["event_gru.dw1_w"])  # [5, 128], tap 0=t-4 .. tap 4=t
    dw1_b = _f32(params["event_gru.dw1_b"])  # [128]
    dw2_w = _f32(params["event_gru.dw2_w"])  # [5, 128]
    dw2_b = _f32(params["event_gru.dw2_b"])  # [128]
    wx = _f32(params["event_gru.gru_wx"])
    wh = _f32(params["event_gru.gru_wh"])
    bx = _f32(params["event_gru.gru_bx"])
    bh = _f32(params["event_gru.gru_bh"])

    # Native time-major [T, B, ...] Wave-5/6 SOL fast path (T=72 or 96): transposes ONLY events_u32
    # and eliminates ALL 4x [B, T, 384/128] swapaxes!
    if custom_gru_tb_fn is not None and (not gru_fp32_matmul):
        packed_tb = jnp.swapaxes(events_u32.astype(jnp.uint32), 0, 1)  # [T, B] u32
        rel_seat = (packed_tb & jnp.uint32(3)).astype(jnp.int32)
        raw_kind = ((packed_tb >> jnp.uint32(2)) & jnp.uint32(15)).astype(jnp.int32)
        kind = jnp.where(raw_kind > 9, 0, raw_kind)
        tile37 = jnp.minimum(((packed_tb >> jnp.uint32(6)) & jnp.uint32(63)).astype(jnp.int32), 37)
        post_rii = ((packed_tb >> jnp.uint32(12)) & jnp.uint32(1)).astype(jnp.int32)
        turn_b = ((packed_tb >> jnp.uint32(13)) & jnp.uint32(7)).astype(jnp.int32)
        meld_lo = ((packed_tb >> jnp.uint32(16)) & jnp.uint32(63)).astype(jnp.int32)

        face = _tile37_to_face(tile37)
        diff = face - meld_lo
        chi_ok = (
            (kind == 3) & (face >= 0) & (face < 27) & (meld_lo < 27) & (diff >= 0) & (diff <= 2)
        )
        chi_geom = jnp.where(chi_ok, diff + 1, 0)

        ev_valid = (kind != 0).astype(jnp.bfloat16)  # [T, B]
        oh66_tb = (
            jnp.concatenate(
                [
                    jax.nn.one_hot(rel_seat, 4, dtype=jnp.bfloat16),
                    jax.nn.one_hot(kind, 10, dtype=jnp.bfloat16),
                    jax.nn.one_hot(tile37, 38, dtype=jnp.bfloat16),
                    jax.nn.one_hot(turn_b, 8, dtype=jnp.bfloat16),
                    jax.nn.one_hot(post_rii, 2, dtype=jnp.bfloat16),
                    jax.nn.one_hot(chi_geom, 4, dtype=jnp.bfloat16),
                ],
                axis=-1,
            )
            * ev_valid[..., None]
        )  # [T, B, 66] bf16
        x0_tb = lax.dot_general(
            oh66_tb, _bf16(emb), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )  # [T, B, 128] f32

        x0_pad = jnp.pad(x0_tb, ((4, 0), (0, 0), (0, 0)))
        p1 = dw1_b[None, None, :]
        for k in range(5):
            p1 = p1 + x0_pad[k : k + T, :, :] * dw1_w[k][None, None, :]
        c1 = jax.nn.silu(p1)

        c1_pad = jnp.pad(c1, ((4, 0), (0, 0), (0, 0)))
        p2 = dw2_b[None, None, :]
        for k in range(5):
            p2 = p2 + c1_pad[k : k + T, :, :] * dw2_w[k][None, None, :]
        t_idx = jnp.arange(T, dtype=jnp.int32)[:, None]  # [T, 1]
        t_active = t_idx < lens[None, :]  # [T, B]
        c2_tb = jnp.where(t_active[..., None], jax.nn.silu(p2), 0.0)

        xg_tb = _bf16(
            lax.dot_general(
                _bf16(c2_tb),
                _bf16(wx),
                (((2,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        )  # [T, B, 384] bf16
        H_tb = custom_gru_tb_fn(xg_tb, wh, bx, bh, lens)  # [T, B, 128] bf16

        sc_valid = t_active & (kind != 0)  # [T, B]
        k_tiles = jnp.arange(34, dtype=jnp.int32)[None, None, :]
        k_seats = jnp.arange(4, dtype=jnp.int32)[None, None, :]
        a_tiles = sc_valid[:, :, None] & (face[:, :, None] == k_tiles)  # [T, B, 34]
        a_seats = (sc_valid & (kind <= 8))[:, :, None] & (
            rel_seat[:, :, None] == k_seats
        )  # [T, B, 4]
        a_glob = sc_valid[:, :, None]  # [T, B, 1]
        A_tb = jnp.concatenate([a_tiles, a_seats, a_glob], axis=-1)  # [T, B, 39]

        A_f = A_tb.astype(jnp.float32)
        cnt = jnp.sum(A_f, axis=0, keepdims=True)
        M_mean_tb = A_f / jnp.maximum(cnt, 1.0)
        t_pos = jnp.arange(T, dtype=jnp.int32)[:, None, None]
        t_last = jnp.max(jnp.where(A_tb, t_pos, -1), axis=0, keepdims=True)
        M_last_tb = (A_tb & (t_pos == t_last)).astype(jnp.float32)
        if want_res:
            next_info, has_next = compute_next_info(events_u32, lens, return_has_next=True)
            has_next_tb = jnp.swapaxes(has_next, 0, 1)  # [T, B] bool
            a_obs_tb = a_tiles & has_next_tb[:, :, None]  # [T, B, 34]
            cnt_obs_tb = jnp.sum(a_obs_tb.astype(jnp.float32), axis=0, keepdims=True)  # [1, B, 34]
            m_obs_tb = a_obs_tb.astype(jnp.float32) / jnp.maximum(cnt_obs_tb, 1.0)  # [T, B, 34]
            cnt_tiles = cnt[0, :, :34]  # [B, 34]
            c_rate = (cnt_tiles - cnt_obs_tb[0]) / jnp.maximum(cnt_tiles, 1.0)  # [B, 34]
            c_bt = has_next.astype(jnp.float32)  # [B, T]
            u_idx = jnp.arange(T, dtype=jnp.int32)[None, None, :]
            t_idx_bt = jnp.arange(T, dtype=jnp.int32)[None, :, None]
            s_diff_obs = (
                (u_idx == next_info[:, :, None]).astype(jnp.float32)
                - (u_idx == t_idx_bt).astype(jnp.float32)
            ) * c_bt[:, :, None]  # [B, T, T] f32
            w_retro_obs_tb = jnp.einsum(
                "btu,tbf->ubf",
                _bf16(s_diff_obs),
                _bf16(m_obs_tb),
                preferred_element_type=jnp.float32,
            )  # [T, B, 34]
            M_both_tb = _bf16(jnp.concatenate([M_mean_tb, M_last_tb], axis=-1))  # [T, B, 78]
            tok_both = lax.dot_general(
                M_both_tb,
                _bf16(H_tb),
                (((0,), (0,)), ((1,), (1,))),
                preferred_element_type=jnp.float32,
            )
            tok_retro = lax.dot_general(
                _bf16(w_retro_obs_tb),
                _bf16(H_tb),
                (((0,), (0,)), ((1,), (1,))),
                preferred_element_type=jnp.float32,
            )  # [B, 34, 128] f32
            retro_alpha = _f32(params["event_gru.retro_alpha"])  # [128]
            w_censor = _f32(params["event_gru.w_censor"])  # [W]
            tok_slot0 = (
                tok_both[:, :39, :].at[:, :34, :].add(tok_retro * retro_alpha[None, None, :])
            )
            eg_tokens_2d = _bf16(jnp.concatenate([tok_slot0, tok_both[:, 39:, :]], axis=-1))
            proj_f32 = _gemm_bf16_to_f32(eg_tokens_2d, params["event_gru.w_out_proj"])
            proj_f32 = proj_f32.at[:, :34, :].add(c_rate[:, :, None] * w_censor[None, None, :])
            return _bf16(proj_f32)
        if want_retro:
            next_info = compute_next_info(events_u32, lens)  # [B, T] i32
            t_v = (jnp.arange(T, dtype=jnp.int32)[None, :] < lens[:, None]).astype(jnp.float32)
            u_idx = jnp.arange(T, dtype=jnp.int32)[None, None, :]
            t_idx_bt = jnp.arange(T, dtype=jnp.int32)[None, :, None]
            s_diff = (
                (u_idx == next_info[:, :, None]).astype(jnp.float32)
                - (u_idx == t_idx_bt).astype(jnp.float32)
            ) * t_v[:, :, None]  # [B, T, T] f32
            w_retro_tiles_tb = jnp.einsum(
                "btu,tbf->ubf",
                _bf16(s_diff),
                _bf16(M_mean_tb[:, :, :34]),
                preferred_element_type=jnp.float32,
            )
            M_slot0_tb = jnp.concatenate([w_retro_tiles_tb, M_mean_tb[:, :, 34:]], axis=-1)
        else:
            M_slot0_tb = M_mean_tb

        M_both_tb = _bf16(jnp.concatenate([M_slot0_tb, M_last_tb], axis=-1))  # [T, B, 78] bf16
        # Direct batched contraction over T (axis 0) with batch B (axis 1) -> [B, 78, 128] f32!
        tok_both = lax.dot_general(
            M_both_tb, _bf16(H_tb), (((0,), (0,)), ((1,), (1,))), preferred_element_type=jnp.float32
        )
        eg_tokens_2d = _bf16(jnp.concatenate([tok_both[:, :39, :], tok_both[:, 39:, :]], axis=-1))
        return _gemm_bf16(eg_tokens_2d, params["event_gru.w_out_proj"])

    packed = events_u32.astype(jnp.uint32)

    # 1. Unpack PublicEventV72 bit-fields (event_gru_detail.cuh:67-86)
    rel_seat = (packed & jnp.uint32(3)).astype(jnp.int32)
    raw_kind = ((packed >> jnp.uint32(2)) & jnp.uint32(15)).astype(jnp.int32)
    kind = jnp.where(raw_kind > 9, 0, raw_kind)
    tile37 = jnp.minimum(((packed >> jnp.uint32(6)) & jnp.uint32(63)).astype(jnp.int32), 37)
    post_rii = ((packed >> jnp.uint32(12)) & jnp.uint32(1)).astype(jnp.int32)
    turn_b = ((packed >> jnp.uint32(13)) & jnp.uint32(7)).astype(jnp.int32)
    meld_lo = ((packed >> jnp.uint32(16)) & jnp.uint32(63)).astype(jnp.int32)

    face = _tile37_to_face(tile37)
    diff = face - meld_lo
    # kPubEvChi == 3 (mahcu/include/mahcu/token_wire_v72.hpp:48)
    chi_ok = (kind == 3) & (face >= 0) & (face < 27) & (meld_lo < 27) & (diff >= 0) & (diff <= 2)
    chi_geom = jnp.where(chi_ok, diff + 1, 0)

    # 2. Additive factored embedding lookup via 1 dense MXU matmul (eliminates 6x colliding
    # HBM scatter-adds into emb_table [66, 128] during backward!).
    ev_valid = (kind != 0).astype(jnp.float32)  # [B, T]
    oh_seat = jax.nn.one_hot(rel_seat, 4, dtype=jnp.float32)
    oh_kind = jax.nn.one_hot(kind, 10, dtype=jnp.float32)
    oh_tile = jax.nn.one_hot(tile37, 38, dtype=jnp.float32)
    oh_turn = jax.nn.one_hot(turn_b, 8, dtype=jnp.float32)
    oh_prii = jax.nn.one_hot(post_rii, 2, dtype=jnp.float32)
    oh_chig = jax.nn.one_hot(chi_geom, 4, dtype=jnp.float32)
    # Concat matches exact emb_table row offsets: 0, 4, 14, 52, 60, 62 (total 66 rows)
    oh66 = (
        jnp.concatenate([oh_seat, oh_kind, oh_tile, oh_turn, oh_prii, oh_chig], axis=-1)
        * ev_valid[..., None]
    )
    if gru_fp32_matmul:
        x0 = lax.dot_general(oh66, emb, (((2,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
    else:
        # Exact binary {0,1} inputs in BF16 -> single-pass BF16xBF16->FP32 MXU matmul!
        x0 = lax.dot_general(
            _bf16(oh66), _bf16(emb), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    # 3. Two-layer causal DWConv1d(k=5, pad_left=4) + SiLU in FP32
    x0_pad = jnp.pad(x0, ((0, 0), (4, 0), (0, 0)))
    p1 = dw1_b[None, None, :]
    for k in range(5):
        p1 = p1 + x0_pad[:, k : k + T, :] * dw1_w[k][None, None, :]
    c1 = jax.nn.silu(p1)

    c1_pad = jnp.pad(c1, ((0, 0), (4, 0), (0, 0)))
    p2 = dw2_b[None, None, :]
    for k in range(5):
        p2 = p2 + c1_pad[:, k : k + T, :] * dw2_w[k][None, None, :]
    t_idx = jnp.arange(T, dtype=jnp.int32)[None, :]  # [1, T]
    t_active = t_idx < lens[:, None]  # [B, T]
    c2 = jnp.where(t_active[..., None], jax.nn.silu(p2), 0.0)

    # 4. T-step GRU recurrence (T=72 v7.2 or T=96 v7.3; gru_wx/gru_wh are [128, 384] NO TRANSPOSE!)
    if gru_fp32_matmul:
        x_gates = lax.dot_general(
            c2, wx, (((2,), (0,)), ((), ())), precision=lax.Precision.HIGHEST
        )  # [B, T, 384]
    else:
        x_gates = lax.dot_general(
            _bf16(c2), _bf16(wx), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    if custom_gru_fn is not None:
        H = custom_gru_fn(x_gates, wh, bx, bh, t_active)  # [B, T, 128] f32
    else:
        wh_mat = wh if gru_fp32_matmul else _bf16(wh)
        bx_r, bx_z, bx_n = bx[0:128], bx[128:256], bx[256:384]
        bh_r, bh_z, bh_n = bh[0:128], bh[128:256], bh[256:384]

        def _gru_step(
            h_prev: jax.Array, xs: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, jax.Array]:
            xg_t, act_t = xs  # [B, 384], [B]
            if gru_fp32_matmul:
                u_t = lax.dot_general(
                    h_prev, wh_mat, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST
                )
            else:
                u_t = lax.dot_general(
                    _bf16(h_prev),
                    wh_mat,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            r = jax.nn.sigmoid(bx_r + bh_r + xg_t[:, 0:128] + u_t[:, 0:128])
            z = jax.nn.sigmoid(bx_z + bh_z + xg_t[:, 128:256] + u_t[:, 128:256])
            n = jnp.tanh(bx_n + xg_t[:, 256:384] + r * (bh_n + u_t[:, 256:384]))
            h_new = (1.0 - z) * n + z * h_prev
            h_new = jnp.where(act_t[:, None], h_new, 0.0)
            return h_new, h_new

        h0 = jnp.zeros((B, 128), dtype=jnp.float32)
        _, H_tb = lax.scan(
            _gru_step,
            h0,
            (jnp.swapaxes(x_gates, 0, 1), jnp.swapaxes(t_active, 0, 1)),
        )  # [T, B, 128]
        H = jnp.swapaxes(H_tb, 0, 1)  # [B, T, 128]

    # 5. Exact branchless MXU Scatter-Mean + Scatter-Last into 39 tokens [B, 39, 256]
    # Active for scatter iff (t < len[b]) & (kind != 0)
    sc_valid = t_active & (kind != 0)  # [B, T]
    k_tiles = jnp.arange(34, dtype=jnp.int32)[None, :, None]  # [1, 34, 1]
    k_seats = jnp.arange(4, dtype=jnp.int32)[None, :, None]  # [1, 4, 1]

    a_tiles = sc_valid[:, None, :] & (face[:, None, :] == k_tiles)  # [B, 34, T]
    # DoraReveal (kind == 9) skips seat tokens 34..37!
    a_seats = (sc_valid & (kind <= 8))[:, None, :] & (rel_seat[:, None, :] == k_seats)  # [B, 4, T]
    a_glob = sc_valid[:, None, :]  # [B, 1, T]
    A = jnp.concatenate([a_tiles, a_seats, a_glob], axis=1)  # [B, 39, T] bool

    A_f = A.astype(jnp.float32)
    cnt = jnp.sum(A_f, axis=-1, keepdims=True)
    M_mean = A_f / jnp.maximum(cnt, 1.0)  # [B, 39, T]

    t_pos = jnp.arange(T, dtype=jnp.int32)[None, None, :]
    t_masked = jnp.where(A, t_pos, -1)
    t_last = jnp.max(t_masked, axis=-1, keepdims=True)
    M_last = (A & (t_pos == t_last)).astype(jnp.float32)  # [B, 39, T]

    if want_res:
        next_info, has_next = compute_next_info(packed, lens, return_has_next=True)  # [B, T]
        a_obs = a_tiles & has_next[:, None, :]  # [B, 34, T]
        cnt_obs = jnp.sum(a_obs.astype(jnp.float32), axis=-1, keepdims=True)  # [B, 34, 1]
        m_obs = a_obs.astype(jnp.float32) / jnp.maximum(cnt_obs, 1.0)  # [B, 34, T]
        cnt_tiles = cnt[:, :34, 0]  # [B, 34]
        c_rate = (cnt_tiles - cnt_obs[:, :, 0]) / jnp.maximum(cnt_tiles, 1.0)  # [B, 34]
        c_bt = has_next.astype(jnp.float32)  # [B, T]
        u_idx = jnp.arange(T, dtype=jnp.int32)[None, None, :]
        t_idx_bt = jnp.arange(T, dtype=jnp.int32)[None, :, None]
        s_diff_obs = (
            (u_idx == next_info[:, :, None]).astype(jnp.float32)
            - (u_idx == t_idx_bt).astype(jnp.float32)
        ) * c_bt[:, :, None]  # [B, T, T] f32
        retro_alpha = _f32(params["event_gru.retro_alpha"])  # [128]
        w_censor = _f32(params["event_gru.w_censor"])  # [W]
        if gru_fp32_matmul:
            w_retro_obs = jnp.einsum(
                "bft,btu->bfu", m_obs, s_diff_obs, precision=lax.Precision.HIGHEST
            )
            tok_mean = jnp.einsum("bkt,btd->bkd", M_mean, H, precision=lax.Precision.HIGHEST)
            tok_last = jnp.einsum("bkt,btd->bkd", M_last, H, precision=lax.Precision.HIGHEST)
            tok_retro = jnp.einsum("bft,btd->bfd", w_retro_obs, H, precision=lax.Precision.HIGHEST)
        else:
            w_retro_obs = jnp.einsum(
                "bft,btu->bfu",
                _bf16(m_obs),
                _bf16(s_diff_obs),
                preferred_element_type=jnp.float32,
            )
            M_both = _bf16(jnp.concatenate([M_mean, M_last], axis=1))  # [B, 78, T] bf16
            tok_both = jnp.einsum(
                "bkt,btd->bkd", M_both, _bf16(H), preferred_element_type=jnp.float32
            )
            tok_mean = tok_both[:, :39, :]
            tok_last = tok_both[:, 39:, :]
            tok_retro = jnp.einsum(
                "bft,btd->bfd", _bf16(w_retro_obs), _bf16(H), preferred_element_type=jnp.float32
            )
        tok_slot0 = tok_mean.at[:, :34, :].add(tok_retro * retro_alpha[None, None, :])
        eg_tokens_2d = _bf16(jnp.concatenate([tok_slot0, tok_last], axis=-1))
        proj_f32 = _gemm_bf16_to_f32(eg_tokens_2d, params["event_gru.w_out_proj"])
        proj_f32 = proj_f32.at[:, :34, :].add(c_rate[:, :, None] * w_censor[None, None, :])
        return _bf16(proj_f32)

    if want_retro:
        next_info = compute_next_info(packed, lens)  # [B, T] i32
        t_v = t_active.astype(jnp.float32)  # [B, T]
        u_idx = jnp.arange(T, dtype=jnp.int32)[None, None, :]
        t_idx_bt = jnp.arange(T, dtype=jnp.int32)[None, :, None]
        s_diff = (
            (u_idx == next_info[:, :, None]).astype(jnp.float32)
            - (u_idx == t_idx_bt).astype(jnp.float32)
        ) * t_v[:, :, None]  # [B, T, T] f32
        if gru_fp32_matmul:
            w_retro_tiles = jnp.einsum(
                "bft,btu->bfu", M_mean[:, :34, :], s_diff, precision=lax.Precision.HIGHEST
            )
        else:
            w_retro_tiles = jnp.einsum(
                "bft,btu->bfu",
                _bf16(M_mean[:, :34, :]),
                _bf16(s_diff),
                preferred_element_type=jnp.float32,
            )
        M_slot0 = jnp.concatenate([w_retro_tiles, M_mean[:, 34:, :]], axis=1)  # [B, 39, T]
    else:
        M_slot0 = M_mean

    if gru_fp32_matmul:
        tok_mean = jnp.einsum("bkt,btd->bkd", M_slot0, H, precision=lax.Precision.HIGHEST)
        tok_last = jnp.einsum("bkt,btd->bkd", M_last, H, precision=lax.Precision.HIGHEST)
        eg_tokens_2d = _bf16(jnp.concatenate([tok_mean, tok_last], axis=-1))
    else:
        # Pack M_slot0 + M_last into ONE native BF16->FP32 MXU contraction (avoids 6-pass FP32 emulation!)
        M_both = _bf16(jnp.concatenate([M_slot0, M_last], axis=1))  # [B, 78, T] bf16
        tok_both = jnp.einsum("bkt,btd->bkd", M_both, _bf16(H), preferred_element_type=jnp.float32)
        eg_tokens_2d = _bf16(jnp.concatenate([tok_both[:, :39, :], tok_both[:, 39:, :]], axis=-1))
    return _gemm_bf16(eg_tokens_2d, params["event_gru.w_out_proj"])  # [B, 39, W] bf16


def boardmix_stem_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
) -> jax.Array:
    """Suit-equivariant BoardMix(C=64) stem residual -> [B, 39, W] FP32 (zero-init at step 0)."""
    if tokens_bf16.dtype == jnp.uint16:
        tokens_bf16 = lax.bitcast_convert_type(tokens_bf16, jnp.bfloat16)
    if tokens_priv_extra_bf16 is not None and tokens_priv_extra_bf16.dtype == jnp.uint16:
        tokens_priv_extra_bf16 = lax.bitcast_convert_type(tokens_priv_extra_bf16, jnp.bfloat16)
    if tokens_ext_bf16 is not None and tokens_ext_bf16.dtype == jnp.uint16:
        tokens_ext_bf16 = lax.bitcast_convert_type(tokens_ext_bf16, jnp.bfloat16)

    B, S, _ = tokens_bf16.shape
    assert S == SEQ_LEN
    bm_in = params["stem.bm_in"]
    C = int(bm_in.shape[0])
    if tokens_priv_extra_bf16 is not None:
        k_priv = tokens_priv_extra_bf16.shape[-1]
        k_pub = bm_in.shape[1] - k_priv
        tok_pub = tokens_bf16[:, :, :k_pub] if tokens_bf16.shape[-1] > k_pub else tokens_bf16
        h = _gemm_bf16_to_f32(tok_pub, bm_in[:, :k_pub]) + _gemm_bf16_to_f32(
            tokens_priv_extra_bf16, bm_in[:, k_pub:]
        )
    else:
        k_in = bm_in.shape[1]
        tok_in = tokens_bf16[:, :, :k_in] if tokens_bf16.shape[-1] > k_in else tokens_bf16
        h = _gemm_bf16_to_f32(tok_in, bm_in)
    if tokens_ext_bf16 is not None and ("stem.bm_ext" in params):
        h = h + _gemm_bf16_to_f32(tokens_ext_bf16, params["stem.bm_ext"])

    eps = cfg.rms_eps
    for stage in range(4):
        hn = _f32(_rmsnorm_bf16(_bf16(h), params[f"stem.bm_g{stage}"], eps))
        dw = _f32(params[f"stem.bm_dw{stage}"])
        hs = hn[:, 0:27, :].reshape(B * 3, 9, C)
        hs_pad = jnp.pad(hs, ((0, 0), (1, 1), (0, 0)))
        ds = (
            hs_pad[:, 0:9, :] * dw[0] + hs_pad[:, 1:10, :] * dw[1] + hs_pad[:, 2:11, :] * dw[2]
        ).reshape(B, 27, C)
        do = hn[:, 27:39, :] * dw[1]
        d_all = jnp.concatenate([ds, do], axis=1)
        h = h + _gemm_bf16_to_f32(_bf16(jax.nn.silu(d_all)), params[f"stem.bm_pw{stage}"])

    g_cat = jnp.concatenate([jnp.mean(h, axis=1), jnp.max(h, axis=1)], axis=-1)
    g_proj = jax.nn.silu(_gemm_bf16_to_f32(_bf16(g_cat), params["stem.bm_gpool"]))
    h = h + g_proj[:, None, :]
    return _gemm_bf16_to_f32(_bf16(h), params["stem.bm_out"])


def _compute_stem_r0(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array,
    eg_proj: jax.Array | None,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
) -> jax.Array:
    """Shared spatial + pos_emb + Event-GRU + optional BoardMix stem -> RMSNormed res_0 [B, 39, W] bf16."""
    stem_w = params["stem.w"]
    has_ext = (tokens_ext_bf16 is not None) and ("stem.w_ext" in params)
    if tokens_priv_extra_bf16 is not None:
        k_priv = tokens_priv_extra_bf16.shape[-1]
        k_pub = stem_w.shape[1] - k_priv
        tok_pub = tokens_bf16[:, :, :k_pub] if tokens_bf16.shape[-1] > k_pub else tokens_bf16
        stem_f32 = _gemm_bf16_to_f32(tok_pub, stem_w[:, :k_pub]) + _gemm_bf16_to_f32(
            tokens_priv_extra_bf16, stem_w[:, k_pub:]
        )
        if has_ext:
            assert tokens_ext_bf16 is not None
            stem_f32 = stem_f32 + _gemm_bf16_to_f32(tokens_ext_bf16, params["stem.w_ext"])
        stem_spatial = _bf16(stem_f32)
    elif has_ext:
        assert tokens_ext_bf16 is not None
        k_in = stem_w.shape[1]
        tok_in = tokens_bf16[:, :, :k_in] if tokens_bf16.shape[-1] > k_in else tokens_bf16
        stem_spatial = _bf16(
            _gemm_bf16_to_f32(tok_in, stem_w)
            + _gemm_bf16_to_f32(tokens_ext_bf16, params["stem.w_ext"])
        )
    else:
        k_in = stem_w.shape[1]
        tok_in = tokens_bf16[:, :, :k_in] if tokens_bf16.shape[-1] > k_in else tokens_bf16
        stem_spatial = _gemm_bf16(tok_in, stem_w)  # [B, 39, W] bf16
    stem_sum = _f32(stem_spatial) + _f32(_bf16(params["stem.pos_emb"]))[None, :, :]
    if eg_proj is not None:
        stem_sum = stem_sum + _f32(eg_proj)
    if cfg.enable_boardmix and ("stem.bm_in" in params):
        stem_sum = stem_sum + boardmix_stem_forward(
            params,
            cfg,
            tokens_bf16,
            tokens_priv_extra_bf16=tokens_priv_extra_bf16,
            tokens_ext_bf16=tokens_ext_bf16,
        )
    return _rmsnorm_bf16(_bf16(stem_sum), params["stem.gamma"], cfg.rms_eps)


@overload
def backbone_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array | None = None,
    events_u32: jax.Array | None = None,
    event_lens: jax.Array | None = None,
    *,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
    gru_fp32_matmul: bool = False,
    kernel_ops: dict[str, Any] | None = None,
    tap_stage: None = None,
    stop_grad_tap_tail: bool = True,
) -> jax.Array: ...


@overload
def backbone_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array | None = None,
    events_u32: jax.Array | None = None,
    event_lens: jax.Array | None = None,
    *,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
    gru_fp32_matmul: bool = False,
    kernel_ops: dict[str, Any] | None = None,
    tap_stage: int,
    stop_grad_tap_tail: bool = True,
) -> tuple[jax.Array, jax.Array]: ...


def backbone_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array | None = None,
    events_u32: jax.Array | None = None,
    event_lens: jax.Array | None = None,
    *,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
    gru_fp32_matmul: bool = False,
    kernel_ops: dict[str, Any] | None = None,
    tap_stage: int | None = None,
    stop_grad_tap_tail: bool = True,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Exact Hydra3 v7.2/v7.3 Spatial+Temporal Stem + Block-AttnRes Transformer -> encoded [B, 39, W] BF16."""
    ops = kernel_ops or {}
    if tokens_packed is not None:
        tok_tile_u32, tok_meta_bf16 = tokens_packed
        tok_meta_in = (
            sanitize_tok_pub_s3_packed(tok_meta_bf16) if cfg.enable_s3_equiv else tok_meta_bf16
        )
        tokens_bf16 = unpack_tok_pub_packed_jax(
            tok_tile_u32,
            tok_meta_in,
            s3_zero_suited_green=bool(cfg.enable_s3_equiv),
        )
    else:
        assert tokens_bf16 is not None, "Either tokens_bf16 or tokens_packed must be provided"
        if tokens_bf16.dtype == jnp.uint16:
            tokens_bf16 = lax.bitcast_convert_type(tokens_bf16, jnp.bfloat16)
        if cfg.enable_s3_equiv:
            tokens_bf16 = sanitize_tok_pub_s3(tokens_bf16)
    if tokens_priv_extra_bf16 is not None and tokens_priv_extra_bf16.dtype == jnp.uint16:
        tokens_priv_extra_bf16 = lax.bitcast_convert_type(tokens_priv_extra_bf16, jnp.bfloat16)
    if tokens_ext_bf16 is not None and tokens_ext_bf16.dtype == jnp.uint16:
        tokens_ext_bf16 = lax.bitcast_convert_type(tokens_ext_bf16, jnp.bfloat16)
    B, S, _ = tokens_bf16.shape
    assert S == SEQ_LEN
    W = cfg.width
    H = cfg.heads
    F = cfg.ff_dim
    eps = cfg.rms_eps
    edge_idx = jnp.asarray(
        _EDGE_TYPE_39X39_DIRECTED if cfg.directed_graph_bias else _EDGE_TYPE_39X39,
        dtype=jnp.int32,
    )

    # 1. Event-GRU (if enabled and events passed)
    eg_proj = None
    if cfg.enable_event_gru and events_u32 is not None and event_lens is not None:
        eg_proj = event_gru_forward(
            params,
            events_u32,
            event_lens,
            gru_fp32_matmul=gru_fp32_matmul,
            custom_gru_fn=ops.get("event_gru_recurrence"),
            custom_gru_tb_fn=ops.get("event_gru_tb"),
            custom_gru_fused_fn=ops.get("event_gru_fused"),
            retro_event_pool=cfg.retro_event_pool,
            retro_event_residual=cfg.retro_event_residual,
        )

    # 2. Stem: spatial proj + pos_emb + optional Event-GRU + optional BoardMix + stem.gamma
    res_0 = _compute_stem_r0(
        params,
        cfg,
        tokens_bf16,
        eg_proj,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        tokens_ext_bf16=tokens_ext_bf16,
    )

    # Optional Tier-2 4L/6L/8L+ vertical rollout mega-kernel hook (inference-only fast path)
    rollout_mega = ops.get("rollout_mega_6l")
    if rollout_mega is not None and supports_vertical_vmem_backbone(cfg) and cfg.enable_graph_bias:
        if tap_stage is None:
            return rollout_mega(params, cfg, res_0, edge_idx)
        if _fn_accepts_kwarg(rollout_mega, "tap_stages"):
            enc_r, taps_r = rollout_mega(params, cfg, res_0, edge_idx, tap_stages=(int(tap_stage),))
            return enc_r, taps_r[0]

    # 3. Transformer layers with Block-AttnRes & optional recurrent loop core
    eff_d = cfg.eff_depth
    attnres_kernel = ops.get("attnres") or _block_attnres

    # Vertical 2x2L / 3x2L / 4x2L Training Backbone (5.94x HBM cut, 0 XLU in Attn, FP32 VMEM d_res accum)
    backbone_vert = ops.get("backbone_vert_train") or ops.get("backbone_vert_fn")
    if backbone_vert is not None and supports_vertical_vmem_backbone(cfg) and cfg.enable_graph_bias:
        if tap_stage is None:
            return backbone_vert(params, cfg, res_0)
        if _fn_accepts_kwarg(backbone_vert, "tap_stage"):
            bvt_kw: dict[str, Any] = {"tap_stage": int(tap_stage)}
            if _fn_accepts_kwarg(backbone_vert, "stop_grad_tap_tail"):
                bvt_kw["stop_grad_tap_tail"] = bool(stop_grad_tap_tail)
            return backbone_vert(params, cfg, res_0, **bvt_kw)

    # Wave-5/6 SOL Fused Backbone (3-game [128,128] Dual-Head Attn + Fused AttnRes/RMSNorm/ResAdd)
    use_fused_w56 = (
        cfg.enable_attn_res
        and cfg.enable_graph_bias
        and cfg.rec_loops == 1
        and (not cfg.untie_loop_norms)
        and cfg.attnres_max_sources == MAX_ATTNRES_SOURCES
        and (not cfg.pin_prelude_attnres)
        and (tap_stage is None)
        and eff_d <= 12
        and ("attn3_fused_ar" in ops)
        and ("ffn_fused_ar" in ops)
        and ("pack_games_3" in ops)
        and ("unpack_games_3" in ops)
    )
    if use_fused_w56:
        align_sb = 8 if B >= 24 else (4 if B >= 12 else (2 if B >= 6 else 1))
        res_0_work, n_sb, _ = ops["pack_games_3"](res_0, align_sb)
        res_hist_w56: list[jax.Array] = [res_0_work]
        attn3_ar = ops["attn3_fused_ar"]
        ffn_ar = ops["ffn_fused_ar"]

        for exec_l in range(eff_d):
            pl = cfg.phys_layer_for_exec(exec_l)
            sub_a = 2 * exec_l
            sub_f = 2 * exec_l + 1

            src_slots_a = attnres_source_slots(sub_a, eff_d)
            srcs_a = tuple(res_hist_w56[s] for s in src_slots_a)
            add_skip_a = (sub_a % 4) != 0
            if add_skip_a:
                assert src_slots_a[-1] == sub_a
            res_next_a = attn3_ar(
                srcs_a,
                params[f"attnres.q.{sub_a}"],
                params[f"layers.{pl}.gamma_pre_attn"],
                params[f"layers.{pl}.w_qgkv"],
                params[f"layers.{pl}.gamma_q"],
                params[f"layers.{pl}.gamma_k"],
                params[f"layers.{pl}.b_graph"],
                params[f"layers.{pl}.w_o"],
                H,
                eps,
                add_skip_a,
            )
            res_hist_w56.append(res_next_a)

            src_slots_f = attnres_source_slots(sub_f, eff_d)
            assert src_slots_f[-1] == sub_f
            srcs_f = tuple(res_hist_w56[s] for s in src_slots_f)
            res_next_f = ffn_ar(
                srcs_f,
                params[f"attnres.q.{sub_f}"],
                params[f"layers.{pl}.gamma_pre_ffn"],
                params[f"layers.{pl}.w_gate_up"],
                params[f"layers.{pl}.w_down"],
                eps,
                True,
            )
            res_hist_w56.append(res_next_f)

        sub_fin = 2 * eff_d
        src_slots_fin = attnres_source_slots(sub_fin, eff_d)
        fin_in = attnres_kernel(
            [res_hist_w56[s] for s in src_slots_fin], params[f"attnres.q.{sub_fin}"], eps
        )
        fin_in = ops["unpack_games_3"](fin_in, n_sb, B)
        return _rmsnorm_bf16(fin_in, params["final_norm.gamma"], eps)

    attn_prepacked = ops.get("attn_s39_prepacked")
    use_prepacked = (
        attn_prepacked is not None
        and cfg.enable_graph_bias
        and ("pack_games_6" in ops)
        and ("unpack_games_6" in ops)
    )
    n_sb = 0
    if use_prepacked:
        align_sb = 4 if B >= 24 else (2 if B >= 12 else 1)
        res_0_work, n_sb, _ = ops["pack_games_6"](res_0, align_sb)
    else:
        res_0_work = res_0
    res_hist: list[jax.Array] = [res_0_work]

    # TPU-P0-04: never route enable_graph_bias=False into attn_s39 Pallas kernel (expects non-None b_graph)
    attn_kernel = (
        attn_prepacked
        if use_prepacked
        else (ops.get("attn_s39") if cfg.enable_graph_bias else None)
    )
    ffn_kernel = ops.get("ffn_swiglu")
    max_ar_src = cfg.attnres_max_sources
    pin_ar_pre = cfg.pin_prelude_attnres

    for exec_l in range(eff_d):
        pl = cfg.phys_layer_for_exec(exec_l)
        sub_a = 2 * exec_l
        sub_f = 2 * exec_l + 1

        # Attention Sublayer
        if cfg.enable_attn_res:
            src_slots = attnres_source_slots(
                sub_a, eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
            )
            q_key_a = cfg.attnres_q_key_for_exec(sub_a, params)
            attn_in = attnres_kernel([res_hist[s] for s in src_slots], params[q_key_a], eps)
        else:
            attn_in = res_hist[sub_a]

        loop_key = cfg.loop_emb_key_for_exec(exec_l, params)
        if loop_key is not None:
            attn_in = _bf16(_f32(attn_in) + _f32(_bf16(params[loop_key])[None, None, :]))

        b_graph_param = params[f"layers.{pl}.b_graph"] if cfg.enable_graph_bias else None
        k_gpa = cfg.norm_key_for_exec(exec_l, "gamma_pre_attn")
        k_gq = cfg.norm_key_for_exec(exec_l, "gamma_q")
        k_gk = cfg.norm_key_for_exec(exec_l, "gamma_k")
        k_gpf = cfg.norm_key_for_exec(exec_l, "gamma_pre_ffn")

        if attn_kernel is not None:
            delta_attn = attn_kernel(
                attn_in,
                _bf16(params[k_gpa]),
                _bf16(params[f"layers.{pl}.w_qgkv"]),
                _bf16(params[k_gq]),
                _bf16(params[k_gk]),
                _bf16(b_graph_param) if b_graph_param is not None else None,
                _bf16(params[f"layers.{pl}.w_o"]),
                H,
                eps,
            )
        else:
            ln_attn = _rmsnorm_bf16(attn_in, params[k_gpa], eps)
            qgkv = _gemm_bf16(ln_attn, params[f"layers.{pl}.w_qgkv"])  # [B, 39, 4W] bf16
            # Contiguous 4-way split [Q, G, K, V]
            q_raw = qgkv[:, :, 0:W].reshape(B, SEQ_LEN, H, HEAD_DIM)
            g_gate = qgkv[:, :, W : 2 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)
            k_raw = qgkv[:, :, 2 * W : 3 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)
            v_val = qgkv[:, :, 3 * W : 4 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)

            gq = params[k_gq].reshape(H, HEAD_DIM)
            gk = params[k_gk].reshape(H, HEAD_DIM)
            q_n = _rmsnorm_bf16(q_raw, gq, eps)
            k_n = _rmsnorm_bf16(k_raw, gk, eps)

            scores = 0.125 * jnp.einsum(
                "brhd,bchd->bhrc", q_n, k_n, preferred_element_type=jnp.float32
            )
            if b_graph_param is not None:
                b_full = _f32(_bf16(b_graph_param))[:, edge_idx]  # [H, 39, 39]
                scores = scores + b_full[None, :, :, :]

            probs = _bf16(jax.nn.softmax(scores, axis=-1))
            o_raw = jnp.einsum("bhrc,bchd->brhd", probs, v_val, preferred_element_type=jnp.float32)
            attn_gated = _bf16(o_raw * jax.nn.sigmoid(_f32(g_gate))).reshape(B, SEQ_LEN, W)
            delta_attn = _gemm_bf16(attn_gated, params[f"layers.{pl}.w_o"])

        if cfg.enable_attn_res and (sub_a % 4 == 0):
            res_next_a = delta_attn  # Fresh block start — NO residual add!
        else:
            res_next_a = _bf16(_f32(res_hist[sub_a]) + _f32(delta_attn))
        res_hist.append(res_next_a)

        # FFN Sublayer
        if cfg.enable_attn_res:
            src_slots_f = attnres_source_slots(
                sub_f, eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
            )
            q_key_f = cfg.attnres_q_key_for_exec(sub_f, params)
            ffn_in = attnres_kernel([res_hist[s] for s in src_slots_f], params[q_key_f], eps)
        else:
            ffn_in = res_hist[sub_f]

        if ffn_kernel is not None:
            delta_ffn = ffn_kernel(
                ffn_in,
                _bf16(params[k_gpf]),
                _bf16(params[f"layers.{pl}.w_gate_up"]),
                _bf16(params[f"layers.{pl}.w_down"]),
                eps,
            )
        else:
            ln_ffn = _rmsnorm_bf16(ffn_in, params[k_gpf], eps)
            ffn_gu = _gemm_bf16(ln_ffn, params[f"layers.{pl}.w_gate_up"])  # [B, 39, 2F] bf16
            g_ffn = _f32(ffn_gu[:, :, 0:F])
            u_ffn = _f32(ffn_gu[:, :, F : 2 * F])
            ffn_act = _bf16(jax.nn.silu(g_ffn) * u_ffn)
            delta_ffn = _gemm_bf16(ffn_act, params[f"layers.{pl}.w_down"])

        res_next_f = _bf16(_f32(res_hist[sub_f]) + _f32(delta_ffn))
        res_hist.append(res_next_f)

    # 4. Final Block-AttnRes Pull + final_norm
    sub_fin = 2 * eff_d
    if cfg.enable_attn_res:
        src_slots_fin = attnres_source_slots(
            sub_fin, eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
        )
        q_key_fin = cfg.attnres_q_key_for_exec(sub_fin, params)
        fin_in = attnres_kernel([res_hist[s] for s in src_slots_fin], params[q_key_fin], eps)
    else:
        fin_in = res_hist[sub_fin]

    if use_prepacked:
        fin_in = ops["unpack_games_6"](fin_in, n_sb, B)

    enc = _rmsnorm_bf16(fin_in, params["final_norm.gamma"], eps)
    if tap_stage is not None:
        tap_stage_i = int(tap_stage)
        tap_slot = 4 * (tap_stage_i + 1)
        if tap_stage_i < 0 or tap_slot >= len(res_hist):
            raise ValueError(
                f"tap_stage={tap_stage} out of range for eff_depth={eff_d} "
                f"(tap_slot={tap_slot}, len(res_hist)={len(res_hist)})"
            )
        if tap_slot == 2 * eff_d:
            return enc, enc

        coda_start_exec = (
            cfg.rec_core_start + cfg.rec_loops * cfg.rec_core_len
            if (cfg.rec_core_len > 0 and cfg.rec_loops > 1)
            else eff_d
        )
        tap_exec_end = 2 * (tap_stage_i + 1)
        if coda_start_exec < eff_d and tap_exec_end > coda_start_exec:
            raise ValueError(
                f"tap_stage={tap_stage} (tap_exec_end={tap_exec_end}) exceeds "
                f"coda_start_exec={coda_start_exec}"
            )
        tap_eff_d = tap_exec_end + (eff_d - coda_start_exec)

        def _sg_tail(arr: jax.Array) -> jax.Array:
            return lax.stop_gradient(arr) if stop_grad_tap_tail else arr

        tap_hist: list[jax.Array] = list(res_hist[: tap_slot + 1])
        for j, exec_l in enumerate(range(coda_start_exec, eff_d)):
            pl = cfg.phys_layer_for_exec(exec_l)
            v_l = tap_exec_end + j
            v_sub_a = 2 * v_l
            v_sub_f = 2 * v_l + 1

            if cfg.enable_attn_res:
                src_slots_ta = attnres_source_slots(
                    v_sub_a, tap_eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
                )
                q_key_ta = cfg.attnres_q_key_for_exec(2 * exec_l, params)
                attn_in_t = attnres_kernel(
                    [tap_hist[s] for s in src_slots_ta], _sg_tail(params[q_key_ta]), eps
                )
            else:
                attn_in_t = tap_hist[v_sub_a]

            b_graph_t = _sg_tail(params[f"layers.{pl}.b_graph"]) if cfg.enable_graph_bias else None
            gpa_t = _sg_tail(params[cfg.norm_key_for_exec(exec_l, "gamma_pre_attn")])
            wqgkv_t = _sg_tail(params[f"layers.{pl}.w_qgkv"])
            gq_t = _sg_tail(params[cfg.norm_key_for_exec(exec_l, "gamma_q")])
            gk_t = _sg_tail(params[cfg.norm_key_for_exec(exec_l, "gamma_k")])
            wo_t = _sg_tail(params[f"layers.{pl}.w_o"])

            if attn_kernel is not None:
                delta_attn_t = attn_kernel(
                    attn_in_t,
                    _bf16(gpa_t),
                    _bf16(wqgkv_t),
                    _bf16(gq_t),
                    _bf16(gk_t),
                    _bf16(b_graph_t) if b_graph_t is not None else None,
                    _bf16(wo_t),
                    H,
                    eps,
                )
            else:
                ln_attn_t = _rmsnorm_bf16(attn_in_t, gpa_t, eps)
                qgkv_t = _gemm_bf16(ln_attn_t, wqgkv_t)
                q_raw_t = qgkv_t[:, :, 0:W].reshape(B, SEQ_LEN, H, HEAD_DIM)
                g_gate_t = qgkv_t[:, :, W : 2 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)
                k_raw_t = qgkv_t[:, :, 2 * W : 3 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)
                v_val_t = qgkv_t[:, :, 3 * W : 4 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)

                q_n_t = _rmsnorm_bf16(q_raw_t, gq_t.reshape(H, HEAD_DIM), eps)
                k_n_t = _rmsnorm_bf16(k_raw_t, gk_t.reshape(H, HEAD_DIM), eps)

                scores_t = 0.125 * jnp.einsum(
                    "brhd,bchd->bhrc", q_n_t, k_n_t, preferred_element_type=jnp.float32
                )
                if b_graph_t is not None:
                    b_full_t = _f32(_bf16(b_graph_t))[:, edge_idx]
                    scores_t = scores_t + b_full_t[None, :, :, :]

                probs_t = _bf16(jax.nn.softmax(scores_t, axis=-1))
                o_raw_t = jnp.einsum(
                    "bhrc,bchd->brhd", probs_t, v_val_t, preferred_element_type=jnp.float32
                )
                attn_gated_t = _bf16(o_raw_t * jax.nn.sigmoid(_f32(g_gate_t))).reshape(
                    B, SEQ_LEN, W
                )
                delta_attn_t = _gemm_bf16(attn_gated_t, wo_t)

            if cfg.enable_attn_res and (v_sub_a % 4 == 0):
                res_next_ta = delta_attn_t
            else:
                res_next_ta = _bf16(_f32(tap_hist[v_sub_a]) + _f32(delta_attn_t))
            tap_hist.append(res_next_ta)

            if cfg.enable_attn_res:
                src_slots_tf = attnres_source_slots(
                    v_sub_f, tap_eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
                )
                q_key_tf = cfg.attnres_q_key_for_exec(2 * exec_l + 1, params)
                ffn_in_t = attnres_kernel(
                    [tap_hist[s] for s in src_slots_tf], _sg_tail(params[q_key_tf]), eps
                )
            else:
                ffn_in_t = tap_hist[v_sub_f]

            gpf_t = _sg_tail(params[cfg.norm_key_for_exec(exec_l, "gamma_pre_ffn")])
            wgu_t = _sg_tail(params[f"layers.{pl}.w_gate_up"])
            wdn_t = _sg_tail(params[f"layers.{pl}.w_down"])

            if ffn_kernel is not None:
                delta_ffn_t = ffn_kernel(
                    ffn_in_t,
                    _bf16(gpf_t),
                    _bf16(wgu_t),
                    _bf16(wdn_t),
                    eps,
                )
            else:
                ln_ffn_t = _rmsnorm_bf16(ffn_in_t, gpf_t, eps)
                ffn_gu_t = _gemm_bf16(ln_ffn_t, wgu_t)
                g_ffn_t = _f32(ffn_gu_t[:, :, 0:F])
                u_ffn_t = _f32(ffn_gu_t[:, :, F : 2 * F])
                ffn_act_t = _bf16(jax.nn.silu(g_ffn_t) * u_ffn_t)
                delta_ffn_t = _gemm_bf16(ffn_act_t, wdn_t)

            res_next_tf = _bf16(_f32(tap_hist[v_sub_f]) + _f32(delta_ffn_t))
            tap_hist.append(res_next_tf)

        v_sub_fin = 2 * tap_eff_d
        if cfg.enable_attn_res:
            src_slots_tfin = attnres_source_slots(
                v_sub_fin, tap_eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
            )
            q_key_tfin = cfg.attnres_q_key_for_exec(2 * eff_d, params)
            fin_in_t = attnres_kernel(
                [tap_hist[s] for s in src_slots_tfin], _sg_tail(params[q_key_tfin]), eps
            )
        else:
            fin_in_t = tap_hist[v_sub_fin]

        if use_prepacked:
            fin_in_t = ops["unpack_games_6"](fin_in_t, n_sb, B)

        tap_out = _rmsnorm_bf16(fin_in_t, _sg_tail(params["final_norm.gamma"]), eps)
        return enc, tap_out
    return enc


def privq_tql_attn_entropy_probe(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array | None = None,  # [B_sub, 39, 128] bf16 or u16
    tokens_priv_extra_bf16: jax.Array | None = None,  # [B_sub, 39, 16] bf16 or u16
    events_u32: jax.Array | None = None,  # [B_sub, T] u32 (T=72 or 96)
    event_lens: jax.Array | None = None,  # [B_sub] i32
    *,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
    tokens_ext_bf16: jax.Array | None = None,  # [B_sub, 39, 16] bf16 or u16
) -> tuple[jax.Array, jax.Array]:
    """Differentiable normalized attention entropy H_l / ln(39) per layer [D] and min-head [D].

    Pure-JAX TQL probe (arXiv:2602.01439v1) evaluated on a small subsample batch (`B_sub = 64`)
    without touching Pallas VMEM kernels, preserving full differentiability to `L0..L{D-1}`
    attention parameters (`w_qgkv`, `gamma_q`, `gamma_k`, `b_graph`).
    """
    if tokens_packed is not None:
        tok_tile_u32, tok_meta_bf16 = tokens_packed
        tok_meta_in = (
            sanitize_tok_pub_s3_packed(tok_meta_bf16) if cfg.enable_s3_equiv else tok_meta_bf16
        )
        tokens_bf16 = unpack_tok_pub_packed_jax(
            tok_tile_u32,
            tok_meta_in,
            s3_zero_suited_green=bool(cfg.enable_s3_equiv),
        )
    else:
        assert tokens_bf16 is not None, "Either tokens_bf16 or tokens_packed must be provided"
        if tokens_bf16.dtype == jnp.uint16:
            tokens_bf16 = lax.bitcast_convert_type(tokens_bf16, jnp.bfloat16)
        if cfg.enable_s3_equiv:
            tokens_bf16 = sanitize_tok_pub_s3(tokens_bf16)
    if tokens_priv_extra_bf16 is not None and tokens_priv_extra_bf16.dtype == jnp.uint16:
        tokens_priv_extra_bf16 = lax.bitcast_convert_type(tokens_priv_extra_bf16, jnp.bfloat16)
    if tokens_ext_bf16 is not None and tokens_ext_bf16.dtype == jnp.uint16:
        tokens_ext_bf16 = lax.bitcast_convert_type(tokens_ext_bf16, jnp.bfloat16)
    B, S, _ = tokens_bf16.shape
    assert S == SEQ_LEN
    W = cfg.width
    H = cfg.heads
    F = cfg.ff_dim
    eps = cfg.rms_eps
    edge_idx = jnp.asarray(
        _EDGE_TYPE_39X39_DIRECTED if cfg.directed_graph_bias else _EDGE_TYPE_39X39,
        dtype=jnp.int32,
    )
    inv_sqrt_dh = 1.0 / math.sqrt(float(cfg.head_dim))
    inv_ln_seq = jnp.float32(1.0 / math.log(float(SEQ_LEN)))

    eg_proj = None
    if cfg.enable_event_gru and events_u32 is not None and event_lens is not None:
        eg_proj = event_gru_forward(
            params,
            events_u32,
            event_lens,
            retro_event_pool=cfg.retro_event_pool,
            retro_event_residual=cfg.retro_event_residual,
        )

    res_0 = _compute_stem_r0(
        params,
        cfg,
        tokens_bf16,
        eg_proj,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        tokens_ext_bf16=tokens_ext_bf16,
    )

    eff_d = cfg.eff_depth
    res_hist: list[jax.Array] = [res_0]
    mean_ents: list[jax.Array] = []
    min_head_ents: list[jax.Array] = []
    max_ar_src = cfg.attnres_max_sources
    pin_ar_pre = cfg.pin_prelude_attnres

    for exec_l in range(eff_d):
        pl = cfg.phys_layer_for_exec(exec_l)
        sub_a = 2 * exec_l
        sub_f = 2 * exec_l + 1

        if cfg.enable_attn_res:
            src_slots = attnres_source_slots(
                sub_a, eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
            )
            q_key_a = cfg.attnres_q_key_for_exec(sub_a, params)
            attn_in = _block_attnres([res_hist[s] for s in src_slots], params[q_key_a], eps)
        else:
            attn_in = res_hist[sub_a]

        loop_key = cfg.loop_emb_key_for_exec(exec_l, params)
        if loop_key is not None:
            attn_in = _bf16(_f32(attn_in) + _f32(_bf16(params[loop_key])[None, None, :]))

        k_gpa = cfg.norm_key_for_exec(exec_l, "gamma_pre_attn")
        k_gq = cfg.norm_key_for_exec(exec_l, "gamma_q")
        k_gk = cfg.norm_key_for_exec(exec_l, "gamma_k")
        k_gpf = cfg.norm_key_for_exec(exec_l, "gamma_pre_ffn")

        ln_attn = _rmsnorm_bf16(attn_in, params[k_gpa], eps)
        qgkv = _gemm_bf16(ln_attn, params[f"layers.{pl}.w_qgkv"])  # [B, 39, 4W] bf16
        q_raw = qgkv[:, :, 0:W].reshape(B, SEQ_LEN, H, HEAD_DIM)
        k_raw = qgkv[:, :, 2 * W : 3 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)

        gq = params[k_gq].reshape(H, HEAD_DIM)
        gk = params[k_gk].reshape(H, HEAD_DIM)
        q_n = _rmsnorm_bf16(q_raw, gq, eps)
        k_n = _rmsnorm_bf16(k_raw, gk, eps)

        scores = inv_sqrt_dh * jnp.einsum(
            "brhd,bchd->bhrc", q_n, k_n, preferred_element_type=jnp.float32
        )
        if cfg.enable_graph_bias:
            b_full = _f32(_bf16(params[f"layers.{pl}.b_graph"]))[:, edge_idx]
            scores = scores + b_full[None, :, :, :]

        log_p = jax.nn.log_softmax(scores, axis=-1)  # [B, H, 39, 39] f32
        probs_f32 = jnp.exp(log_p)  # [B, H, 39, 39] f32
        ent_bhq = -jnp.sum(probs_f32 * log_p, axis=-1)  # [B, H, 39] f32
        h_bh = jnp.mean(ent_bhq, axis=-1) * inv_ln_seq  # [B, H] f32
        mean_ents.append(jnp.mean(h_bh))
        min_head_ents.append(jnp.min(jnp.mean(h_bh, axis=0)))

        if exec_l == eff_d - 1:
            break

        g_gate = qgkv[:, :, W : 2 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)
        v_val = qgkv[:, :, 3 * W : 4 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)
        o_raw = jnp.einsum(
            "bhrc,bchd->brhd", _bf16(probs_f32), v_val, preferred_element_type=jnp.float32
        )
        attn_gated = _bf16(o_raw * jax.nn.sigmoid(_f32(g_gate))).reshape(B, SEQ_LEN, W)
        delta_attn = _gemm_bf16(attn_gated, params[f"layers.{pl}.w_o"])

        if cfg.enable_attn_res and (sub_a % 4 == 0):
            res_next_a = delta_attn
        else:
            res_next_a = _bf16(_f32(res_hist[sub_a]) + _f32(delta_attn))
        res_hist.append(res_next_a)

        if cfg.enable_attn_res:
            src_slots_f = attnres_source_slots(
                sub_f, eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
            )
            q_key_f = cfg.attnres_q_key_for_exec(sub_f, params)
            ffn_in = _block_attnres([res_hist[s] for s in src_slots_f], params[q_key_f], eps)
        else:
            ffn_in = res_hist[sub_f]

        ln_ffn = _rmsnorm_bf16(ffn_in, params[k_gpf], eps)
        ffn_gu = _gemm_bf16(ln_ffn, params[f"layers.{pl}.w_gate_up"])
        ffn_act = _bf16(jax.nn.silu(_f32(ffn_gu[:, :, 0:F])) * _f32(ffn_gu[:, :, F : 2 * F]))
        delta_ffn = _gemm_bf16(ffn_act, params[f"layers.{pl}.w_down"])

        res_next_f = _bf16(_f32(res_hist[sub_f]) + _f32(delta_ffn))
        res_hist.append(res_next_f)

    return jnp.stack(mean_ents, axis=0), jnp.stack(min_head_ents, axis=0)


def _extract_kind_from_desc_u32(desc_u32: jax.Array) -> jax.Array:
    """Extract signed action kind (byte 1) as `int32` from `[..., 4]` little-endian `uint32` descriptors."""
    d0 = desc_u32[..., 0]
    d0_u = d0 if d0.dtype == jnp.uint32 else d0.astype(jnp.uint32)
    kind_u = ((d0_u >> jnp.uint32(8)) & jnp.uint32(0xFF)).astype(jnp.int32)
    return (kind_u ^ jnp.int32(128)) - jnp.int32(128)


def _unpack_desc_u32_to_bk(desc_u32: jax.Array) -> jax.Array:
    """Unpack `[B, K, 4]` little-endian `uint32` descriptors to `[B, K, 16]` `int8` for pure-JAX fallback."""
    d_u = desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32)
    return lax.bitcast_convert_type(d_u, jnp.int8).reshape(d_u.shape[0], d_u.shape[1], 16)


def desc_bk_to_readout_idx(desc_bk: jax.Array, readout_tile_slots: int = 20) -> jax.Array:
    """Map MahCu v7.1+ 16-byte action descriptors `[..., 16]` i8 (or `[..., 4]` u32) -> flat per-tile readout index `[...]` i32.

    Supports both `readout_tile_slots == 20` (684 flat slots: 34 * 20 tile + 4 global) and
    `readout_tile_slots == 16` (548 flat slots: 34 * 16 tile + 4 global) with 0 collisions
    across all 123 legal MahCu v7.1+ actions (`0..124`, excluding unused `72` / `86`).
    """
    k_tile = int(readout_tile_slots)
    if k_tile not in (16, 20):
        raise ValueError(
            f"Unsupported readout_tile_slots={readout_tile_slots!r}; expected 16 or 20"
        )
    use_k20 = k_tile >= 20
    glob_base = 34 * k_tile

    if desc_bk.dtype == jnp.uint32 and desc_bk.shape[-1] == 4:
        u32 = jnp.uint32
        d0 = desc_bk[..., 0]
        d1 = desc_bk[..., 1]
        aid = (d0 & u32(0xFF)).astype(jnp.int32)
        kind = _extract_kind_from_desc_u32(desc_bk)
        pface_u = (d0 >> u32(24)).astype(jnp.int32)
        pface = jnp.clip((pface_u ^ jnp.int32(128)) - jnp.int32(128), 0, 33)
        pred_u = (d1 & u32(0xFF)).astype(jnp.int32)
        pred = ((pred_u ^ jnp.int32(128)) - jnp.int32(128)) > 0
    else:
        aid = desc_bk[..., 0].astype(jnp.int32) & jnp.int32(0xFF)
        kind = desc_bk[..., 1].astype(jnp.int32)
        pface = jnp.clip(desc_bk[..., 3].astype(jnp.int32), 0, 33)
        pred = desc_bk[..., 4].astype(jnp.int32) > 0

    red_disc_face = jnp.int32(4) + jnp.int32(9) * jnp.clip(aid - jnp.int32(34), 0, 2)
    red_rii_face = jnp.int32(4) + jnp.int32(9) * jnp.clip(aid - jnp.int32(121), 0, 2)

    is_disc_blk = aid <= 33
    is_disc_red = (aid >= 34) & (aid <= 36)
    is_self_kan = (aid >= 37) & (aid <= 70)
    is_tsumogiri = aid == 71
    is_tsumo = aid == 73
    is_ron = aid == 74
    is_pon_blk = aid == 75
    is_pon_red = aid == 76
    is_daiminkan = aid == 77
    is_chi = (aid >= 78) & (aid <= 83)
    is_pass = aid == 84
    is_kyuushu = aid == 85
    is_rii_blk = (aid >= 87) & (aid <= 120)
    is_rii_red = (aid >= 121) & (aid <= 123)
    is_rii_tsumo = aid == 124

    # Ankan (kind==7) leaves desc[..., 3] (primary_face) == -1, so self-kan ALWAYS uses aid - 37.
    face = pface
    face = jnp.where(is_disc_blk, aid, face)
    face = jnp.where(is_disc_red, red_disc_face, face)
    face = jnp.where(is_self_kan, aid - jnp.int32(37), face)
    face = jnp.where(is_rii_blk, aid - jnp.int32(87), face)
    face = jnp.where(is_rii_red, red_rii_face, face)
    face = jnp.clip(face, 0, 33)

    if use_k20:
        kan_slot = jnp.where(kind == 8, jnp.int32(7), jnp.int32(6))
        tsumo_slot = jnp.where(pred, jnp.int32(17), jnp.int32(2))
        rii_tsumo_slot = jnp.where(pred, jnp.int32(18), jnp.int32(5))
        daiminkan_slot = jnp.int32(8)
        pon_blk_slot = jnp.int32(9)
        pon_red_slot = jnp.int32(10)
        chi_base = jnp.int32(11)
    else:
        kan_slot = jnp.int32(6)
        tsumo_slot = jnp.int32(2)
        rii_tsumo_slot = jnp.int32(5)
        daiminkan_slot = jnp.int32(7)
        pon_blk_slot = jnp.int32(8)
        pon_red_slot = jnp.int32(9)
        chi_base = jnp.int32(10)

    slot = jnp.int32(0)
    slot = jnp.where(is_disc_red, jnp.int32(1), slot)
    slot = jnp.where(is_tsumogiri, tsumo_slot, slot)
    slot = jnp.where(is_rii_blk, jnp.int32(3), slot)
    slot = jnp.where(is_rii_red, jnp.int32(4), slot)
    slot = jnp.where(is_rii_tsumo, rii_tsumo_slot, slot)
    slot = jnp.where(is_self_kan, kan_slot, slot)
    slot = jnp.where(is_daiminkan, daiminkan_slot, slot)
    slot = jnp.where(is_pon_blk, pon_blk_slot, slot)
    slot = jnp.where(is_pon_red, pon_red_slot, slot)
    slot = jnp.where(is_chi, chi_base + jnp.clip(aid - jnp.int32(78), 0, 5), slot)

    is_tile_action = (
        is_disc_blk
        | is_disc_red
        | is_self_kan
        | is_tsumogiri
        | is_pon_blk
        | is_pon_red
        | is_daiminkan
        | is_chi
        | is_rii_blk
        | is_rii_red
        | is_rii_tsumo
    )
    tile_idx = face * jnp.int32(k_tile) + slot

    glob_idx = jnp.int32(glob_base + 2)
    glob_idx = jnp.where(is_tsumo, jnp.int32(glob_base + 0), glob_idx)
    glob_idx = jnp.where(is_ron, jnp.int32(glob_base + 1), glob_idx)
    glob_idx = jnp.where(is_pass, jnp.int32(glob_base + 2), glob_idx)
    glob_idx = jnp.where(is_kyuushu, jnp.int32(glob_base + 3), glob_idx)

    return jnp.where(is_tile_action, tile_idx, glob_idx)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _unpack_per_tile_sb(
    proj_sb: jax.Array,  # [n_sb, 128, K_tile + 4] f32
    orig_b: int,
    k_tile: int,
) -> tuple[jax.Array, jax.Array]:
    """Unpack 3-game `[n_sb, 128, K_tile + 4]` per-tile readout projection with 1-concat VJP."""
    n_sb = proj_sb.shape[0]
    proj_39 = proj_sb[:, : 3 * SEQ_LEN, :].reshape(n_sb * 3, SEQ_LEN, k_tile + READOUT_GLOB_SLOTS)[
        :orig_b
    ]
    return proj_39[:, 0:34, :k_tile], proj_39[:, 38, k_tile:]


def _unpack_per_tile_sb_fwd(proj_sb: jax.Array, orig_b: int, k_tile: int):
    outs = _unpack_per_tile_sb(proj_sb, orig_b, k_tile)
    return outs, (proj_sb.shape[0], jnp.empty((0,), dtype=proj_sb.dtype))


def _unpack_per_tile_sb_bwd(
    orig_b: int,
    k_tile: int,
    res: tuple[int, jax.Array],
    g_outs: tuple[jax.Array, jax.Array],
):
    n_sb, dt_carrier = res
    k_all = k_tile + READOUT_GLOB_SLOTS
    d_tile_f = _f32(g_outs[0])
    d_glob_f = _f32(g_outs[1])
    pad_b = n_sb * 3 - orig_b
    if pad_b > 0:
        d_tile_f = jnp.concatenate(
            [d_tile_f, jnp.zeros((pad_b, 34, k_tile), dtype=jnp.float32)], axis=0
        )
        d_glob_f = jnp.concatenate(
            [d_glob_f, jnp.zeros((pad_b, READOUT_GLOB_SLOTS), dtype=jnp.float32)], axis=0
        )
    d_tile_3g = d_tile_f.reshape(n_sb, 3, 34, k_tile)
    d_glob_3g = d_glob_f.reshape(n_sb, 3, 1, READOUT_GLOB_SLOTS)

    z_34_g = jnp.zeros((n_sb, 34, READOUT_GLOB_SLOTS), dtype=jnp.float32)
    z_4_all = jnp.zeros((n_sb, 4, k_all), dtype=jnp.float32)
    z_1_t = jnp.zeros((n_sb, 1, k_tile), dtype=jnp.float32)
    z_11_all = jnp.zeros((n_sb, 11, k_all), dtype=jnp.float32)

    parts: list[jax.Array] = []
    for g in range(3):
        t_blk = jnp.concatenate([d_tile_3g[:, g, :, :], z_34_g], axis=-1)
        g_blk = jnp.concatenate([z_1_t, d_glob_3g[:, g, :, :]], axis=-1)
        parts.extend([t_blk, z_4_all, g_blk])
    parts.append(z_11_all)
    d_proj_sb = jnp.concatenate(parts, axis=1)
    return (d_proj_sb.astype(dt_carrier.dtype),)


_unpack_per_tile_sb.defvjp(_unpack_per_tile_sb_fwd, _unpack_per_tile_sb_bwd)


def _per_tile_flat_logits(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_b39_or_sb: jax.Array,
    *,
    is_sb: bool = False,
    orig_b: int = 0,
) -> jax.Array:
    """Compute flat FP32 readout logits `[B, 34 * K_tile + 4]` from `y_39` or zero-copy `enc_sb`."""
    k_tile = int(cfg.readout_tile_slots)
    w_tile = params["readout.w_tile"]
    b_tile = _f32(params["readout.b_tile"])
    w_glob = params["readout.w_glob"]
    b_glob = _f32(params["readout.b_glob"])

    if is_sb:
        n_sb = int(enc_b39_or_sb.shape[0])
        B = int(orig_b) if int(orig_b) > 0 else (n_sb * 3)
        w_all = jnp.concatenate([w_tile, w_glob], axis=0)  # [K_tile + 4, W]
        proj_sb = _gemm_bf16_to_f32(enc_b39_or_sb, w_all)  # [n_sb, 128, K_tile + 4] f32
        tile_raw, glob_raw = _unpack_per_tile_sb(proj_sb, B, k_tile)
    else:
        B = int(enc_b39_or_sb.shape[0])
        tile_raw = _gemm_bf16_to_f32(enc_b39_or_sb[:, 0:34, :], w_tile)  # [B, 34, K_tile] f32
        glob_raw = _gemm_bf16_to_f32(enc_b39_or_sb[:, 38, :], w_glob)  # [B, 4] f32

    tile_logits = tile_raw + b_tile[None, None, :]  # [B, 34, K_tile] f32
    glob_logits = glob_raw + b_glob[None, :]  # [B, 4] f32
    return jnp.concatenate([tile_logits.reshape(B, 34 * k_tile), glob_logits], axis=-1)


def per_tile_readout_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_b39_or_sb: jax.Array,
    desc_bk: jax.Array | None,
    legal_counts: jax.Array | None = None,
    *,
    is_sb: bool = False,
    orig_b: int = 0,
    cand_readout_idx: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
) -> jax.Array:
    """Mikiri Shared Per-Tile Action Readout -> `[B, K]` or `[B]` FP32 action logits.

    Projects `y[:, 0:34, :]` through shared `[K_tile, W]` and `y[:, 38, :]` through `[4, W]`
    (single fused GEMM directly on `enc_sb` when `is_sb=True` -> zero `[B, 39, W]` unpack copy),
    gathers candidate logits via `take_along_axis`, applies optional `cfg.logit_softcap`, and
    masks slots `>= legal_counts` to `0.0` identically to `EditScorer`.
    """
    k_tile = int(cfg.readout_tile_slots)
    desc_src: jax.Array | None = (
        (desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32))
        if desc_u32 is not None
        else desc_bk
    )
    eff_b = int(orig_b)
    if is_sb and eff_b <= 0:
        if desc_src is not None:
            eff_b = int(desc_src.shape[0])
        elif cand_readout_idx is not None:
            eff_b = int(cand_readout_idx.shape[0])

    flat_logits = _per_tile_flat_logits(
        params, cfg, enc_b39_or_sb, is_sb=is_sb, orig_b=eff_b
    )  # [B, 34 * K_tile + 4] f32

    if cand_readout_idx is not None:
        idx = cand_readout_idx.astype(jnp.int32)
    elif desc_src is not None:
        idx = desc_bk_to_readout_idx(desc_src, k_tile)
    else:
        raise ValueError(
            "per_tile_readout_forward requires one of desc_bk, desc_u32, or cand_readout_idx"
        )

    is_single = idx.ndim == 1
    if is_single:
        logits_raw = jnp.take_along_axis(flat_logits, idx[:, None], axis=-1)[:, 0]
    else:
        logits_raw = jnp.take_along_axis(flat_logits, idx, axis=-1)

    cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
    logits = cap * jnp.tanh(logits_raw / cap) if cap > 0.0 else logits_raw

    if (not is_single) and (legal_counts is not None):
        slot_k = jnp.arange(idx.shape[-1], dtype=jnp.int32)[None, :]
        vf_f32 = (slot_k < legal_counts.astype(jnp.int32)[:, None]).astype(jnp.float32)
        logits = logits * vf_f32
    return logits


def _per_tile_readout_dispatch(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_b39_or_sb: jax.Array,
    *,
    is_sb: bool,
    orig_b: int,
    chosen_desc_i8: jax.Array | None = None,
    desc_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_dense_bk: bool = False,
    cand_readout_idx: jax.Array | None = None,
) -> jax.Array | None:
    """Unified `forward_model` dispatch for `per_tile` readout across chosen, dense `[B, 32]`, and compact `[TC]` modes."""
    desc_u32_use = (
        (desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32))
        if desc_u32 is not None
        else None
    )
    desc_dense = desc_u32_use if desc_u32_use is not None else desc_bk
    if chosen_desc_i8 is not None:
        return per_tile_readout_forward(
            params,
            cfg,
            enc_b39_or_sb,
            chosen_desc_i8,
            None,
            is_sb=is_sb,
            orig_b=orig_b,
            cand_readout_idx=cand_readout_idx,
        )
    if cand_readout_idx is not None and desc_dense is None and desc_i8 is None:
        return per_tile_readout_forward(
            params,
            cfg,
            enc_b39_or_sb,
            None,
            legal_counts,
            is_sb=is_sb,
            orig_b=orig_b,
            cand_readout_idx=cand_readout_idx,
        )
    if desc_dense is None and (desc_i8 is None or cand_game_id is None):
        return None

    if (desc_dense is not None or (cand_offsets is not None and legal_counts is not None)) and (
        cand_readout_idx is None or cand_readout_idx.ndim == 2
    ):
        B = int(orig_b) if is_sb else int(enc_b39_or_sb.shape[0])
        K_MAX = int(desc_dense.shape[1]) if desc_dense is not None else 32
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
        valid_bk = (
            slot_k < legal_counts.astype(jnp.int32)[:, None]
            if legal_counts is not None
            else jnp.ones((B, K_MAX), dtype=jnp.bool_)
        )
        if desc_u32_use is not None:
            logits_bk = per_tile_readout_forward(
                params,
                cfg,
                enc_b39_or_sb,
                None,
                legal_counts,
                is_sb=is_sb,
                orig_b=orig_b,
                cand_readout_idx=cand_readout_idx,
                desc_u32=desc_u32_use,
            )
        else:
            if desc_bk is not None:
                r_bk = desc_bk
            else:
                assert desc_i8 is not None and cand_offsets is not None
                TC = desc_i8.shape[0]
                offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
                flat_src = jnp.where(valid_bk, jnp.minimum(offs_i32 + slot_k, max(TC - 1, 0)), 0)
                r_bk = desc_i8[flat_src]
            logits_bk = per_tile_readout_forward(
                params,
                cfg,
                enc_b39_or_sb,
                r_bk,
                legal_counts,
                is_sb=is_sb,
                orig_b=orig_b,
                cand_readout_idx=cand_readout_idx,
            )
        if return_dense_bk or desc_i8 is None or cand_offsets is None:
            return logits_bk
        TC = desc_i8.shape[0]
        offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
        flat_dst = jnp.where(valid_bk, offs_i32 + slot_k, TC)
        return jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(logits_bk)[:TC]

    assert desc_i8 is not None and cand_game_id is not None
    flat_logits = _per_tile_flat_logits(params, cfg, enc_b39_or_sb, is_sb=is_sb, orig_b=orig_b)
    B = int(flat_logits.shape[0])
    g = jnp.clip(cand_game_id.astype(jnp.int32), 0, max(B - 1, 0))
    valid_g = cand_game_id.astype(jnp.int32) < B
    idx_tc = (
        cand_readout_idx.astype(jnp.int32)
        if cand_readout_idx is not None
        else desc_bk_to_readout_idx(desc_i8, int(cfg.readout_tile_slots))
    )
    logits_raw = flat_logits[g, idx_tc]
    cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
    logits = cap * jnp.tanh(logits_raw / cap) if cap > 0.0 else logits_raw
    return logits * valid_g.astype(jnp.float32)


def _decode_edit_desc(
    r: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Decode compact int8/int32 action descriptors [..., 16] into flags and indices."""
    kind = jnp.clip(r[..., 1], 0, 12)
    src = r[..., 2]
    src_ok = (src >= 0) & (src < 4)
    pri = r[..., 3]
    pri_ok = (pri >= 0) & (pri < 34)

    rem_f = r[..., 7:11]  # [..., 4]
    rem_ok = (rem_f >= 0) & (rem_f < 34)  # [..., 4]
    rem_r = rem_ok & (r[..., 11:15] > 0)  # [..., 4]

    # 14 scalar flags (v72_heads.cu:99-119)
    scal_bits = jnp.stack(
        [
            pri_ok & (r[..., 4] > 0),
            r[..., 5] > 0,
            r[..., 6] > 0,
            r[..., 15] > 0,
            src_ok,
            pri_ok,
            rem_ok[..., 0],
            rem_ok[..., 1],
            rem_ok[..., 2],
            rem_ok[..., 3],
            rem_r[..., 0],
            rem_r[..., 1],
            rem_r[..., 2],
            rem_r[..., 3],
        ],
        axis=-1,
    ).astype(jnp.float32)  # [..., 14]

    # Deduplicated edit tuples across 4 removal slots (v72_heads.cu:103-160)
    eq = rem_ok[..., :, None] & rem_ok[..., None, :] & (rem_f[..., :, None] == rem_f[..., None, :])
    prior_mask = jnp.tril(jnp.ones((4, 4), dtype=bool), k=-1)
    is_first = rem_ok & (~jnp.any(eq & prior_mask, axis=-1))  # [..., 4]
    cnt_idx = jnp.clip(jnp.sum(eq.astype(jnp.int32), axis=-1), 1, 4) - 1  # [..., 4] in 0..3
    has_red = jnp.any(eq & rem_r[..., None, :], axis=-1)  # [..., 4]

    oh_kind = jax.nn.one_hot(kind, 13, dtype=jnp.float32)  # [..., 13]
    oh_cnt = jnp.sum(
        jax.nn.one_hot(cnt_idx, 4, dtype=jnp.float32) * is_first[..., None].astype(jnp.float32),
        axis=-2,
    )  # [..., 4]
    red_sum = jnp.sum((is_first & has_red).astype(jnp.float32), axis=-1, keepdims=True)  # [..., 1]
    ones_c = jnp.ones(r.shape[:-1] + (1,), dtype=jnp.float32)
    w_shared = jnp.concatenate(
        [
            ones_c,  # 0: scorer.b
            (~pri_ok)[..., None].astype(jnp.float32),  # 1: null_prim
            (~src_ok)[..., None].astype(jnp.float32),  # 2: null_seat
            oh_kind,  # 3..15: kind_emb (13)
            scal_bits,  # 16..29: scal_emb (14)
            oh_cnt,  # 30..33: edit_cnt_emb (4)
            red_sum,  # 34: edit_red_emb (1)
        ],
        axis=-1,
    )  # [..., 35]

    pri_safe = jnp.clip(pri, 0, 33)
    src_safe = jnp.clip(src, 0, 3)
    rem_f_safe = jnp.clip(rem_f, 0, 33)
    return w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, rem_ok


def _decode_chi_geom_onehot(r: jax.Array) -> jax.Array:
    """Decode pure-descriptor Chi-L/M/R one-hot [..., 3] from (kind==4, pri, rf0, rf1)."""
    kind = jnp.clip(r[..., 1], 0, 12)
    pri = r[..., 3]
    pri_ok = (pri >= 0) & (pri < 34)
    rf0 = r[..., 7]
    rf1 = r[..., 8]
    ro0 = (rf0 >= 0) & (rf0 < 34)
    ro1 = (rf1 >= 0) & (rf1 < 34)
    is_chi = (kind == 4) & pri_ok & ro0 & ro1
    lo_r = jnp.minimum(rf0, rf1)
    hi_r = jnp.maximum(rf0, rf1)
    chi_l = is_chi & (lo_r == pri + 1) & (hi_r == pri + 2)
    chi_m = is_chi & (lo_r == pri - 1) & (hi_r == pri + 1)
    chi_r = is_chi & (lo_r == pri - 2) & (hi_r == pri - 1)
    return jnp.stack([chi_l, chi_m, chi_r], axis=-1).astype(jnp.float32)


def _pack_shared_scorer_table(params: ParamsDict) -> jax.Array:
    """Pack all 35 shared scorer embeddings into one [35, W] BF16 table for single-GEMM lookup."""
    return jnp.concatenate(
        [
            _bf16(params["scorer.b"])[None, :],
            _bf16(params["scorer.null_prim"])[None, :],
            _bf16(params["scorer.null_seat"])[None, :],
            _bf16(params["scorer.kind_emb"]),
            _bf16(params["scorer.scal_emb"]),
            _bf16(params["scorer.edit_cnt_emb"]),
            _bf16(params["scorer.edit_red_emb"])[None, :],
        ],
        axis=0,
    )  # [35, W] bf16


def _cand_direct_delta(
    params: ParamsDict,
    kind_i32: jax.Array,
    cand_feat_bf16: jax.Array,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
    """FP32 per-kind direct candidate bypass delta `sum(w_cand_direct[kind] * cand_feat)`.

    Uses a dense `[..., 16] @ [16, 13]` projection (`lax.Precision.HIGH`, matching BF16
    `cand_feat_bf16` input with 2x fewer MXU passes than `HIGHEST` and `<= 1e-5` FP32 err)
    plus one-hot selection so TPU XLA avoids slow VPU `gather_fusion` / `scatter_custom_fusion`.
    """
    w_cd = _f32(params["scorer.w_cand_direct"])  # [13, 16]
    cf_f32 = _f32(
        lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)
        if cand_feat_bf16.dtype == jnp.uint16
        else cand_feat_bf16
    )
    if valid_mask is not None:
        cf_f32 = jnp.where(valid_mask.astype(jnp.bool_)[..., None], cf_f32, jnp.float32(0.0))
    k_idx = jnp.clip(kind_i32.astype(jnp.int32), 0, 12)
    all_deltas = lax.dot_general(
        cf_f32,
        w_cd,
        (((cf_f32.ndim - 1,), (1,)), ((), ())),
        precision=lax.Precision.HIGH,
        preferred_element_type=jnp.float32,
    )
    oh = jax.nn.one_hot(k_idx, 13, dtype=jnp.float32)
    return jnp.sum(all_deltas * oh, axis=-1)


def _fast_silu_bf16(x: jax.Array) -> jax.Array:
    """Single-op vtanh SiLU matching `edit_scorer_vmem.py`'s `_fast_sigmoid_tanh`."""
    x_f32 = _f32(x)
    sig = jnp.float32(0.5) * jnp.tanh(jnp.float32(0.5) * x_f32) + jnp.float32(0.5)
    return _bf16(x_f32 * sig)


def _edit_scorer_mid_act(
    params: ParamsDict,
    a_c: jax.Array,
    *,
    use_fast_sigmoid_tanh: bool = False,
) -> jax.Array:
    """Shared EditScorer Layer-1 SiLU -> Layer-2 pre-activation residual inside SiLU -> [..., W] bf16."""
    silu_bf16 = _fast_silu_bf16 if use_fast_sigmoid_tanh else (lambda x: _bf16(jax.nn.silu(x)))
    sc_hact = silu_bf16(a_c)  # [..., W] bf16
    # Layer 2: CRITICAL pre-activation residual INSIDE SiLU (v72_model_fwd.cu:840-850)!
    mid_mm = _gemm_bf16(sc_hact, params["scorer.w_mid"])
    v_c = _f32(mid_mm) + _f32(_bf16(params["scorer.b_mid"])) + _f32(sc_hact)
    return silu_bf16(v_c)  # [..., W] bf16


@overload
def _edit_scorer_head_from_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    sc_mid_act: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[False] = False,
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def _edit_scorer_head_from_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    sc_mid_act: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[True],
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]: ...


def _edit_scorer_head_from_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    sc_mid_act: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: bool = False,
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Shared EditScorer output head from `sc_mid_act [..., W]` bf16."""
    # Output Branch B: Distributional PrivQCritic + optional Regret / 4-seat Opp-Rank4 heads
    if cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params):
        q_rk4 = _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_rank4"]) + _f32(
            params["scorer.b_q_rank4"]
        )
        if u4 is None:
            u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)
        else:
            u4_vec = _align_u4_to_q_rank4(_f32(u4), q_rk4.shape)
        if fix_qmse_jacobian:
            action_logits = reprice_q_rank4_st(q_rk4, u4_vec, eta=0.25)
        else:
            q_probs = jax.nn.softmax(q_rk4, axis=-1)
            action_logits = jnp.sum(q_probs * u4_vec, axis=-1)
        regret_logits = None
        if emit_regret_head:
            w_out = _bf16(params["scorer.w_out"])[None, :]  # [1, W]
            regret_logits = (
                _gemm_bf16_to_f32(sc_mid_act, w_out)[..., 0] + _f32(params["scorer.b_out"])[0]
            )
        if not return_q_opp_rank4:
            return action_logits, q_rk4, regret_logits
        q_opp_rk4: jax.Array | None = None
        if _has_qboost_4seat_head(params, cfg):
            q_opp_flat = _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_rank4_opp"]) + _f32(
                params["scorer.b_q_rank4_opp"]
            )
            q_opp_rk4 = q_opp_flat.reshape(sc_mid_act.shape[:-1] + (3, 4))
        return action_logits, q_rk4, regret_logits, q_opp_rk4

    # Output Branch A: Actor policy logits (softcap=18.0) or linear scalar PrivQ
    w_out = _bf16(params["scorer.w_out"])[None, :]  # [1, W]
    logits_raw = _gemm_bf16_to_f32(sc_mid_act, w_out)[..., 0] + _f32(params["scorer.b_out"])[0]
    if direct_delta is not None:
        logits_raw = logits_raw + _f32(direct_delta)
    cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
    if cap > 0.0:
        action_logits = cap * jnp.tanh(logits_raw / cap)
    else:
        action_logits = logits_raw
    q_pub_rk4: jax.Array | None = None
    if (not cfg.is_priv_qcritic) and ("scorer.w_q_pub_rank4" in params) and (not skip_q_pub_head):
        b_q_pub = (
            _f32(params["scorer.b_q_pub_rank4"])
            if "scorer.b_q_pub_rank4" in params
            else jnp.zeros((4,), dtype=jnp.float32)
        )
        q_pub_rk4 = _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_pub_rank4"]) + b_q_pub
    if return_q_opp_rank4:
        return action_logits, q_pub_rk4, None, None
    return action_logits, q_pub_rk4, None


@overload
def _edit_scorer_mlp_tail(
    params: ParamsDict,
    cfg: V72ModelConfig,
    a_c: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[False] = False,
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def _edit_scorer_mlp_tail(
    params: ParamsDict,
    cfg: V72ModelConfig,
    a_c: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[True],
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]: ...


def _edit_scorer_mlp_tail(
    params: ParamsDict,
    cfg: V72ModelConfig,
    a_c: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: bool = False,
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Shared EditScorer Layer-1 SiLU -> Layer-2 pre-act residual SiLU -> output head."""
    sc_mid_act = _edit_scorer_mid_act(params, a_c)
    if return_q_opp_rank4:
        return _edit_scorer_head_from_mid_act(
            params,
            cfg,
            sc_mid_act,
            u4=u4,
            emit_regret_head=emit_regret_head,
            fix_qmse_jacobian=fix_qmse_jacobian,
            return_q_opp_rank4=True,
            direct_delta=direct_delta,
            skip_q_pub_head=skip_q_pub_head,
        )
    return _edit_scorer_head_from_mid_act(
        params,
        cfg,
        sc_mid_act,
        u4=u4,
        emit_regret_head=emit_regret_head,
        fix_qmse_jacobian=fix_qmse_jacobian,
        direct_delta=direct_delta,
        skip_q_pub_head=skip_q_pub_head,
    )


def _apply_chi_geom_emb(chi_oh: jax.Array, chi_geom_emb: jax.Array) -> jax.Array:
    """Apply `[..., 3]` Chi-L/M/R one-hot against `[3, W]` embedding without swapaxes/DotThunk."""
    emb_f32 = _f32(chi_geom_emb)
    oh_f32 = chi_oh.astype(jnp.float32)
    return (
        oh_f32[..., 0:1] * emb_f32[0]
        + oh_f32[..., 1:2] * emb_f32[1]
        + oh_f32[..., 2:3] * emb_f32[2]
    )


def _edit_scorer_chosen_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,  # [B, 39, W] bf16
    chosen_desc_i8: jax.Array,  # [B, 16] i8
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,  # [B, 16] bf16/u16 (v7.3)
) -> jax.Array:
    """Compute chosen-action EditScorer hidden representation `sc_mid_act [B, W]` BF16."""
    del cfg
    tiles = encoded[:, 0:34, :]  # [B, 34, W] bf16
    seats = encoded[:, 34:38, :]  # [B, 4, W] bf16
    glob = encoded[:, 38, :]  # [B, W] bf16

    r = chosen_desc_i8.astype(jnp.int32)  # [B, 16]
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(r)
    shared_tbl = _pack_shared_scorer_table(params)

    # Extract exact single-row tile/seat vectors via dense [B, N] @ [B, N, W] MXU contractions
    oh_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.bfloat16) * pri_ok[:, None].astype(jnp.bfloat16)
    t_pri = _bf16(jnp.einsum("bt,btw->bw", oh_pri, tiles, preferred_element_type=jnp.float32))
    p_pri = _f32(_gemm_bf16(t_pri, params["scorer.w_tile_prim"])) * pri_ok[:, None].astype(
        jnp.float32
    )

    # Handle up to 2 distinct removed tile faces bit-faithfully (Chi=2; Pon/Kan/Disc=1; else=0).
    # Pack slots 0 and 1 into [B, 2, W] for a single GEMM with w_tile_edit.
    oh_ed0 = jax.nn.one_hot(rem_f_safe[:, 0], 34, dtype=jnp.bfloat16) * is_first[:, 0:1].astype(
        jnp.bfloat16
    )
    oh_ed1 = jax.nn.one_hot(rem_f_safe[:, 1], 34, dtype=jnp.bfloat16) * is_first[:, 1:2].astype(
        jnp.bfloat16
    )
    oh_ed01 = jnp.stack([oh_ed0, oh_ed1], axis=1)  # [B, 2, 34]
    t_ed01 = _bf16(jnp.einsum("bkt,btw->bkw", oh_ed01, tiles, preferred_element_type=jnp.float32))
    p_ed01 = _f32(_gemm_bf16(t_ed01, params["scorer.w_tile_edit"]))  # [B, 2, W]
    p_ed = p_ed01[:, 0, :] * is_first[:, 0:1].astype(jnp.float32) + p_ed01[:, 1, :] * is_first[
        :, 1:2
    ].astype(jnp.float32)

    oh_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.bfloat16) * src_ok[:, None].astype(jnp.bfloat16)
    s_src = _bf16(jnp.einsum("bs,bsw->bw", oh_src, seats, preferred_element_type=jnp.float32))
    p_src = _f32(_gemm_bf16(s_src, params["scorer.w_seat"])) * src_ok[:, None].astype(jnp.float32)

    p_glob = _f32(_gemm_bf16(glob, params["scorer.w_glob"]))
    p_shared = lax.dot_general(
        _bf16(w_shared), shared_tbl, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )

    a_c = p_glob + p_pri + p_ed + p_src + p_shared  # [B, W] f32
    if "scorer.w_hero_seat" in params:
        a_c = a_c + _f32(_gemm_bf16(encoded[:, 34, :], params["scorer.w_hero_seat"]))
    if "scorer.chi_geom_emb" in params:
        chi_oh = _decode_chi_geom_onehot(r)
        a_c = a_c + _apply_chi_geom_emb(chi_oh, params["scorer.chi_geom_emb"])
    if chosen_cand_feat_bf16 is not None and ("scorer.w_cand_feat" in params):
        ch_cf = (
            lax.bitcast_convert_type(chosen_cand_feat_bf16, jnp.bfloat16)
            if chosen_cand_feat_bf16.dtype == jnp.uint16
            else _bf16(chosen_cand_feat_bf16)
        )
        a_c = a_c + _gemm_bf16_to_f32(ch_cf, params["scorer.w_cand_feat"])
    return _edit_scorer_mid_act(params, a_c)


def _ensure_enc_b39(enc_bf16: jax.Array, orig_b: int) -> jax.Array:
    """Accept either unpacked `[B, 39, W]` or 3-game packed `[n_sb, 128, W]` backbone output."""
    if enc_bf16.ndim != 3:
        raise ValueError(f"Expected 3D encoded tensor, got shape {enc_bf16.shape}")
    if enc_bf16.shape[1] == SEQ_LEN:
        return _bf16(enc_bf16)
    if enc_bf16.shape[1] == 128:
        n_sb = int(enc_bf16.shape[0])
        w_dim = int(enc_bf16.shape[2])
        return _bf16(enc_bf16[:, : 3 * SEQ_LEN, :].reshape(n_sb * 3, SEQ_LEN, w_dim)[:orig_b])
    raise ValueError(
        f"Expected encoded shape [B, {SEQ_LEN}, W] or [n_sb, 128, W], got {enc_bf16.shape}"
    )


def extract_chosen_sc_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_bf16: jax.Array,
    chosen_desc_i8: jax.Array,
    chosen_cand_feat_bf16: jax.Array | None = None,
) -> jax.Array:
    """Extract chosen-action EditScorer hidden representation `[B, W]` BF16 via lightweight K=1 XLA.

    Accepts either unpacked `[B, 39, W]` or 3-game packed `[n_sb, 128, W]` encoded tensors, and
    either `[B, 16]` or `[B, 1, 16]` chosen action descriptors/features, requiring zero Pallas
    VMEM kernel changes.
    """
    if chosen_desc_i8.ndim == 3:
        if chosen_desc_i8.shape[1] != 1:
            raise ValueError(
                f"Expected chosen_desc_i8 [B, 16] or [B, 1, 16], got {chosen_desc_i8.shape}"
            )
        desc_2d = chosen_desc_i8[:, 0, :]
    else:
        desc_2d = chosen_desc_i8
    B = int(desc_2d.shape[0])
    enc_39 = _ensure_enc_b39(enc_bf16, B)
    cf_2d = chosen_cand_feat_bf16
    if cf_2d is not None and cf_2d.ndim == 3:
        if cf_2d.shape[1] != 1:
            raise ValueError(
                f"Expected chosen_cand_feat_bf16 [B, 16] or [B, 1, 16], got {cf_2d.shape}"
            )
        cf_2d = cf_2d[:, 0, :]
    return _edit_scorer_chosen_mid_act(
        params,
        cfg,
        enc_39,
        desc_2d,
        chosen_cand_feat_bf16=cf_2d,
    )


def extract_all_k_sc_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_bf16: jax.Array,
    desc_bk: jax.Array,
    legal_counts: jax.Array | None = None,
    *,
    cand_feat_bf16: jax.Array | None = None,
    use_fast_sigmoid_tanh: bool = True,
) -> jax.Array:
    """Extract all-candidate EditScorer hidden representation `[B, K, W]` BF16.

    Accepts either unpacked `[B, 39, W]` or 3-game packed `enc_sb [n_sb, 128, W]` backbone
    outputs, and either `[B, K, 16]` `int8` or `[B, K, 4]` `uint32` action descriptors.
    When `use_fast_sigmoid_tanh=True` (default), uses `_fast_silu_bf16` so extracted features
    match the deployed Tier-2 VMEM kernel bit-for-bit; when `False`, uses exact `jax.nn.silu`
    matching `edit_scorer_forward`. Padded slots `k >= legal_counts` are zeroed cleanly.
    """
    del cfg
    if desc_bk.dtype == jnp.uint32 and desc_bk.ndim == 3 and desc_bk.shape[-1] == 4:
        r_bk = _unpack_desc_u32_to_bk(desc_bk).astype(jnp.int32)
    else:
        r_bk = desc_bk.astype(jnp.int32)
    B, K = int(r_bk.shape[0]), int(r_bk.shape[1])
    encoded = _ensure_enc_b39(enc_bf16, B)
    W_dim = int(encoded.shape[-1])
    tiles = encoded[:, 0:34, :]
    seats = encoded[:, 34:38, :]
    glob = encoded[:, 38, :]

    w_tile_pe = jnp.concatenate(
        [params["scorer.w_tile_prim"], params["scorer.w_tile_edit"]], axis=0
    )
    tile_pe = _gemm_bf16(tiles, w_tile_pe)
    tile_prim = tile_pe[:, :, :W_dim]
    tile_edit = tile_pe[:, :, W_dim:]
    seat_proj = _gemm_bf16(seats, params["scorer.w_seat"])
    glob_proj = _gemm_bf16(glob, params["scorer.w_glob"])
    hero_proj = (
        _gemm_bf16(encoded[:, 34, :], params["scorer.w_hero_seat"])
        if "scorer.w_hero_seat" in params
        else None
    )

    slot_k = jnp.arange(K, dtype=jnp.int32)[None, :]
    if legal_counts is not None:
        valid_bk = slot_k < jnp.clip(legal_counts.astype(jnp.int32), 0, K)[:, None]
    else:
        valid_bk = jnp.ones((B, K), dtype=jnp.bool_)

    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(r_bk)
    shared_tbl = _pack_shared_scorer_table(params)

    vf_bf = valid_bk[..., None].astype(jnp.bfloat16)
    vf_f32 = valid_bk.astype(jnp.float32)
    m_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.bfloat16) * (valid_bk & pri_ok)[
        ..., None
    ].astype(jnp.bfloat16)
    m_ed = jnp.sum(
        jax.nn.one_hot(rem_f_safe[:, :, :2], 34, dtype=jnp.bfloat16)
        * (valid_bk[:, :, None] & is_first[:, :, :2])[..., None].astype(jnp.bfloat16),
        axis=2,
    )
    m_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.bfloat16) * (valid_bk & src_ok)[..., None].astype(
        jnp.bfloat16
    )

    state_73 = jnp.concatenate([tile_prim, tile_edit, seat_proj, glob_proj[:, None, :]], axis=1)
    M_all = jnp.concatenate([m_pri, m_ed, m_src, vf_bf], axis=-1)
    s_state = lax.dot_general(
        M_all, state_73, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
    )
    s_shared = lax.dot_general(
        _bf16(w_shared) * vf_bf,
        shared_tbl,
        (((2,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    a_bk = s_state + s_shared
    if hero_proj is not None:
        a_bk = a_bk + _f32(hero_proj)[:, None, :] * vf_f32[..., None]
    if "scorer.chi_geom_emb" in params:
        chi_oh_bk = _decode_chi_geom_onehot(r_bk) * vf_f32[..., None]
        a_bk = a_bk + _apply_chi_geom_emb(chi_oh_bk, params["scorer.chi_geom_emb"])
    if cand_feat_bf16 is not None and ("scorer.w_cand_feat" in params):
        cf_bk = (
            lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)
            if cand_feat_bf16.dtype == jnp.uint16
            else _bf16(cand_feat_bf16)
        )
        a_bk = a_bk + _gemm_bf16_to_f32(cf_bk * vf_bf, params["scorer.w_cand_feat"])

    sc_mid_act = _edit_scorer_mid_act(params, a_bk, use_fast_sigmoid_tanh=use_fast_sigmoid_tanh)
    return jnp.where(valid_bk[..., None], sc_mid_act, jnp.bfloat16(0.0))


def draw_cv37_forward(
    params: ParamsDict,
    enc_priv_bf16: jax.Array,
    chosen_sc_mid_act_bf16: jax.Array,
) -> jax.Array:
    """Detached 1-pass S3-C equivariant 37-tile next-draw CV head -> `[B, 37, 4]` FP32.

    Strictly applies `lax.stop_gradient` to BOTH `enc_priv_bf16` and `chosen_sc_mid_act_bf16`
    so DrawCV-37 loss never perturbs the PrivQ backbone or EditScorer representations.
    """
    sc_mid_sg = lax.stop_gradient(_bf16(chosen_sc_mid_act_bf16))  # [B, W] bf16
    B = int(sc_mid_sg.shape[0])
    enc_sg = lax.stop_gradient(_ensure_enc_b39(enc_priv_bf16, B))  # [B, 39, W] bf16

    glob_sg = enc_sg[:, 38, :]  # [B, W] bf16 (suit-invariant match token)
    ctx_in = jnp.concatenate([glob_sg, sc_mid_sg], axis=-1)  # [B, 2*W] bf16
    ctx = jax.nn.silu(
        _gemm_bf16_to_f32(ctx_in, params["draw_cv37.w_ctx"]) + _f32(params["draw_cv37.b_ctx"])
    )  # [B, 128] f32

    tiles_34 = enc_sg[:, 0:34, :]  # [B, 34, W] bf16
    t34 = _gemm_bf16_to_f32(tiles_34, params["draw_cv37.w_tile"])  # [B, 34, 128] f32

    # Shared red-5 adapter on black-5 faces (4=5m, 13=5p, 22=5s) -> slots 34..36 (0m, 0p, 0s).
    t_fives = jnp.stack([t34[:, 4, :], t34[:, 13, :], t34[:, 22, :]], axis=1)  # [B, 3, 128] f32
    r3 = _gemm_bf16_to_f32(_bf16(t_fives), params["draw_cv37.w_red5"])  # [B, 3, 128] f32

    t37 = jnp.concatenate([t34, r3], axis=1)  # [B, 37, 128] f32
    h_raw = t37 + ctx[:, None, :]  # [B, 37, 128] f32
    h_rms = h_raw * lax.rsqrt(jnp.mean(h_raw * h_raw, axis=-1, keepdims=True) + jnp.float32(1.0e-6))
    h = _bf16(jax.nn.silu(h_rms))  # [B, 37, 128] bf16
    return _gemm_bf16_to_f32(h, params["draw_cv37.w_out"]) + _f32(
        params["draw_cv37.b_out"]
    )  # [B, 37, 4] f32


def cand_target_head_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    chosen_desc_i8: jax.Array,
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,
    stop_grad_scorer: bool = False,
) -> jax.Array:
    """Train-only Actor CandidateTarget head -> [B, 4] FP32 (gain, bigwin, loss, dpts)."""
    if cfg.uses_per_tile_readout:
        raise ValueError(
            "cand_target_head_forward requires EditScorer (readout_mode='edit_scorer'); "
            "not supported with readout_mode='per_tile'."
        )
    sc_mid_act = _edit_scorer_chosen_mid_act(
        params,
        cfg,
        encoded,
        chosen_desc_i8,
        chosen_cand_feat_bf16=chosen_cand_feat_bf16,
    )
    if stop_grad_scorer:
        sc_mid_act = lax.stop_gradient(sc_mid_act)
    return _gemm_bf16_to_f32(sc_mid_act, params["cand_target.w"]) + _f32(params["cand_target.b"])


@overload
def edit_scorer_chosen_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    chosen_desc_i8: jax.Array,
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[False] = False,
    skip_q_pub_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def edit_scorer_chosen_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    chosen_desc_i8: jax.Array,
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[True],
    skip_q_pub_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]: ...


def edit_scorer_chosen_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,  # [B, 39, W] bf16
    chosen_desc_i8: jax.Array,  # [B, 16] i8 (one chosen action per game!)
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,  # [B, 16] bf16/u16 (v7.3)
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: bool = False,
    skip_q_pub_head: bool = False,
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Zero-scatter exact chosen-action EditScorer for PrivQCritic training (~25x less work).

    Instead of projecting all 34 tiles and scoring all TC candidates only to discard
    94% of rows via [chosen_flat], extracts the exact 1..4 referenced tokens per game
    via batched MXU dot products and projects only [B, W] rows. Bit-faithful to CUDA.
    """
    sc_mid_act = _edit_scorer_chosen_mid_act(
        params,
        cfg,
        encoded,
        chosen_desc_i8,
        chosen_cand_feat_bf16=chosen_cand_feat_bf16,
    )
    direct_delta = (
        _cand_direct_delta(params, chosen_desc_i8[:, 1].astype(jnp.int32), chosen_cand_feat_bf16)
        if (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_cand_direct" in params)
            and (chosen_cand_feat_bf16 is not None)
        )
        else None
    )
    if return_q_opp_rank4:
        return _edit_scorer_head_from_mid_act(
            params,
            cfg,
            sc_mid_act,
            u4=u4,
            emit_regret_head=emit_regret_head,
            fix_qmse_jacobian=fix_qmse_jacobian,
            return_q_opp_rank4=True,
            direct_delta=direct_delta,
            skip_q_pub_head=skip_q_pub_head,
        )
    return _edit_scorer_head_from_mid_act(
        params,
        cfg,
        sc_mid_act,
        u4=u4,
        emit_regret_head=emit_regret_head,
        fix_qmse_jacobian=fix_qmse_jacobian,
        direct_delta=direct_delta,
        skip_q_pub_head=skip_q_pub_head,
    )


@overload
def edit_scorer_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[False] = False,
    skip_q_pub_head: bool = False,
    custom_gather_fn: Any = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def edit_scorer_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[True],
    skip_q_pub_head: bool = False,
    custom_gather_fn: Any = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]: ...


def edit_scorer_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,  # [B, 32, 16] or [TC, 16] bf16/u16 (v7.3)
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: bool = False,
    skip_q_pub_head: bool = False,
    custom_gather_fn: Any = None,
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Exact Hydra3 v7.2/v7.3 EditScorer (desc_i8/desc_bk decode + pre-act residual inside SiLU).

    When `desc_bk` (or `cand_offsets` and `legal_counts`) are provided, executes the zero-scatter
    dense MXU [B, 32] path (guaranteed >= 30 mathematical max legal actions in Riichi
    Mahjong), eliminating 163k-row VPU scatter-add bottlenecks in backward (~10x faster
    on TPU v6e while remaining 100% bit-faithful to CUDA).

    When `return_q_opp_rank4=True`, returns a 4-tuple appending `q_opp_rank4_logits`
    (`[B, 32, 3, 4]` dense or `[TC, 3, 4]` compact f32, masked to `0.0` on illegal slots) when
    `cfg.enable_qboost_4seat` is enabled and `scorer.w_q_rank4_opp` is present, else `None`.
    """
    B = encoded.shape[0]
    W_dim = encoded.shape[-1]
    tiles = encoded[:, 0:34, :]  # [B, 34, W]
    seats = encoded[:, 34:38, :]  # [B, 4, W]
    glob = encoded[:, 38, :]  # [B, W]
    if cand_feat_bf16 is not None and cand_feat_bf16.dtype == jnp.uint16:
        cand_feat_bf16 = lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)

    # Fuse w_tile_prim + w_tile_edit into ONE [2W, W] GEMM on tiles [B, 34, W]
    w_tile_pe = jnp.concatenate(
        [params["scorer.w_tile_prim"], params["scorer.w_tile_edit"]], axis=0
    )
    tile_pe = _gemm_bf16(tiles, w_tile_pe)  # [B, 34, 2W] bf16
    tile_prim = tile_pe[:, :, :W_dim]  # [B, 34, W] bf16
    tile_edit = tile_pe[:, :, W_dim:]  # [B, 34, W] bf16
    seat_proj = _gemm_bf16(seats, params["scorer.w_seat"])  # [B, 4, W] bf16
    glob_proj = _gemm_bf16(glob, params["scorer.w_glob"])  # [B, W] bf16
    hero_proj = (
        _gemm_bf16(encoded[:, 34, :], params["scorer.w_hero_seat"])
        if "scorer.w_hero_seat" in params
        else None
    )

    if custom_gather_fn is None and (
        desc_bk is not None or (cand_offsets is not None and legal_counts is not None)
    ):
        # Dense MXU [B, 32] path: hard max legal actions in 4p Riichi Mahjong is 30 <= 32.
        K_MAX = 32
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]  # [1, 32]
        if legal_counts is not None:
            lc_i32 = legal_counts.astype(jnp.int32)[:, None]  # [B, 1]
            valid_bk = slot_k < lc_i32  # [B, 32]
        else:
            valid_bk = jnp.ones((B, K_MAX), dtype=jnp.bool_)

        if desc_bk is not None:
            r_bk = desc_bk.astype(jnp.int32)  # [B, 32, 16]
        else:
            assert desc_i8 is not None and cand_offsets is not None
            TC = desc_i8.shape[0]
            offs_i32 = cand_offsets.astype(jnp.int32)[:, None]  # [B, 1]
            flat_src = jnp.where(valid_bk, jnp.minimum(offs_i32 + slot_k, TC - 1), 0)  # [B, 32]
            # Gather ONLY 16-byte integer descriptors (no backward scatter!)
            r_bk = desc_i8[flat_src].astype(jnp.int32)  # [B, 32, 16]
        w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(
            r_bk
        )
        shared_tbl = _pack_shared_scorer_table(params)

        vf_bf = valid_bk[..., None].astype(jnp.bfloat16)
        vf_f32 = valid_bk.astype(jnp.float32)
        m_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.bfloat16) * (valid_bk & pri_ok)[
            ..., None
        ].astype(jnp.bfloat16)
        # At most 2 distinct removed tile faces in Riichi Mahjong (Chi=2; Pon/Kan/Disc<=1);
        # _decode_edit_desc still evaluates all 4 slots so cnt_idx & red_sum remain bit-exact!
        m_ed = jnp.sum(
            jax.nn.one_hot(rem_f_safe[:, :, :2], 34, dtype=jnp.bfloat16)
            * (valid_bk[:, :, None] & is_first[:, :, :2])[..., None].astype(jnp.bfloat16),
            axis=2,
        )  # [B, 32, 34] bf16
        m_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.bfloat16) * (valid_bk & src_ok)[
            ..., None
        ].astype(jnp.bfloat16)

        # Single batched MXU contraction for tile_prim + tile_edit + seat_proj + glob_proj!
        state_73 = jnp.concatenate(
            [tile_prim, tile_edit, seat_proj, glob_proj[:, None, :]], axis=1
        )  # [B, 73, W] bf16
        M_all = jnp.concatenate([m_pri, m_ed, m_src, vf_bf], axis=-1)  # [B, 32, 73] bf16
        s_state = lax.dot_general(
            M_all, state_73, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
        )
        s_shared = lax.dot_general(
            _bf16(w_shared) * vf_bf,
            shared_tbl,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        a_bk = s_state + s_shared
        if hero_proj is not None:
            a_bk = a_bk + _f32(hero_proj)[:, None, :] * vf_f32[..., None]
        if "scorer.chi_geom_emb" in params:
            chi_oh_bk = _decode_chi_geom_onehot(r_bk) * vf_f32[..., None]
            a_bk = a_bk + _apply_chi_geom_emb(chi_oh_bk, params["scorer.chi_geom_emb"])
        cf_bk: jax.Array | None = None
        if cand_feat_bf16 is not None:
            if cand_feat_bf16.ndim == 3:
                cf_bk = cand_feat_bf16
            else:
                assert cand_offsets is not None
                cf_bk = cand_feat_bf16[
                    jnp.where(
                        valid_bk,
                        jnp.minimum(
                            cand_offsets.astype(jnp.int32)[:, None] + slot_k,
                            cand_feat_bf16.shape[0] - 1,
                        ),
                        0,
                    )
                ]
        if cf_bk is not None and ("scorer.w_cand_feat" in params):
            a_bk = a_bk + _gemm_bf16_to_f32(_bf16(cf_bk) * vf_bf, params["scorer.w_cand_feat"])
        direct_delta_bk = (
            _cand_direct_delta(params, r_bk[..., 1], cf_bk, valid_bk)
            if (
                (not cfg.is_priv_qcritic)
                and ("scorer.w_cand_direct" in params)
                and (cf_bk is not None)
            )
            else None
        )

        q_opp_rk4_bk: jax.Array | None = None
        if return_q_opp_rank4:
            logits_bk, q_rk4_bk, regret_bk, q_opp_rk4_bk = _edit_scorer_mlp_tail(
                params,
                cfg,
                a_bk,
                u4=u4,
                emit_regret_head=emit_regret_head,
                fix_qmse_jacobian=fix_qmse_jacobian,
                return_q_opp_rank4=True,
                direct_delta=direct_delta_bk,
                skip_q_pub_head=skip_q_pub_head,
            )
        else:
            logits_bk, q_rk4_bk, regret_bk = _edit_scorer_mlp_tail(
                params,
                cfg,
                a_bk,
                u4=u4,
                emit_regret_head=emit_regret_head,
                fix_qmse_jacobian=fix_qmse_jacobian,
                direct_delta=direct_delta_bk,
                skip_q_pub_head=skip_q_pub_head,
            )
        if return_dense_bk or desc_i8 is None or cand_offsets is None:
            out_logits = logits_bk * vf_f32
            out_q4 = (q_rk4_bk * vf_f32[..., None]) if q_rk4_bk is not None else None
            out_reg = (regret_bk * vf_f32) if regret_bk is not None else None
            if return_q_opp_rank4:
                out_q_opp = (
                    (q_opp_rk4_bk * vf_f32[..., None, None]) if q_opp_rk4_bk is not None else None
                )
                return out_logits, out_q4, out_reg, out_q_opp
            return out_logits, out_q4, out_reg
        TC = desc_i8.shape[0]
        offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
        flat_dst = jnp.where(valid_bk, offs_i32 + slot_k, TC)  # [B, 32] -> dummy TC slot
        # Injective scalar scatter [B, 32] -> [TC] (256 KB; VJP is pure gather!)
        action_logits = (
            jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(logits_bk * vf_f32)[:TC]
        )
        q_rk4 = None
        if q_rk4_bk is not None:
            q_rk4 = (
                jnp.zeros((TC + 1, 4), dtype=jnp.float32)
                .at[flat_dst]
                .add(q_rk4_bk * vf_f32[..., None])[:TC]
            )
        regret_logits = None
        if regret_bk is not None:
            regret_logits = (
                jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(regret_bk * vf_f32)[:TC]
            )
        if return_q_opp_rank4:
            q_opp_rk4: jax.Array | None = None
            if q_opp_rk4_bk is not None:
                q_opp_rk4 = (
                    jnp.zeros((TC + 1, 3, 4), dtype=jnp.float32)
                    .at[flat_dst]
                    .add(q_opp_rk4_bk * vf_f32[..., None, None])[:TC]
                )
            return action_logits, q_rk4, regret_logits, q_opp_rk4
        return action_logits, q_rk4, regret_logits

    assert desc_i8 is not None and cand_game_id is not None
    TC = desc_i8.shape[0]
    valid_g = cand_game_id.astype(jnp.int32) < B

    if custom_gather_fn is not None:
        sc_hact = custom_gather_fn(
            tile_prim, tile_edit, seat_proj, glob_proj, params, desc_i8, cand_game_id
        )
        mid_mm = _gemm_bf16(sc_hact, params["scorer.w_mid"])
        v_c = _f32(mid_mm) + _f32(_bf16(params["scorer.b_mid"]))[None, :] + _f32(sc_hact)
        sc_mid_act = _bf16(jax.nn.silu(v_c))
        if cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params):
            q_rk4 = (
                _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_rank4"])
                + _f32(params["scorer.b_q_rank4"])[None, :]
            )
            u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
            if u4_vec.ndim == 2 and u4_vec.shape[0] != TC:
                u4_vec = u4_vec[jnp.clip(cand_game_id.astype(jnp.int32), 0, max(B - 1, 0))]
            if fix_qmse_jacobian:
                action_logits = reprice_q_rank4_st(q_rk4, u4_vec, eta=0.25)
            else:
                q_probs = jax.nn.softmax(q_rk4, axis=-1)
                action_logits = jnp.sum(
                    q_probs * (u4_vec[None, :] if u4_vec.ndim == 1 else u4_vec), axis=-1
                )
            regret_logits = None
            if emit_regret_head:
                w_out = _bf16(params["scorer.w_out"])[None, :]
                regret_logits = (
                    _gemm_bf16_to_f32(sc_mid_act, w_out)[:, 0] + _f32(params["scorer.b_out"])[0]
                )
            if not return_q_opp_rank4:
                return action_logits, q_rk4, regret_logits
            q_opp_cg: jax.Array | None = None
            if _has_qboost_4seat_head(params, cfg):
                q_opp_cg = (
                    _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_rank4_opp"])
                    + _f32(params["scorer.b_q_rank4_opp"])[None, :]
                ).reshape(TC, 3, 4) * valid_g[:, None, None].astype(jnp.float32)
            return action_logits, q_rk4, regret_logits, q_opp_cg
        w_out = _bf16(params["scorer.w_out"])[None, :]
        logits_raw = _gemm_bf16_to_f32(sc_mid_act, w_out)[:, 0] + _f32(params["scorer.b_out"])[0]
        if (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_cand_direct" in params)
            and (cand_feat_bf16 is not None)
        ):
            logits_raw = logits_raw + _cand_direct_delta(
                params, desc_i8[:, 1].astype(jnp.int32), cand_feat_bf16, valid_g
            )
        cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
        out_l = cap * jnp.tanh(logits_raw / cap) if cap > 0.0 else logits_raw
        q_pub_cg: jax.Array | None = None
        if (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_q_pub_rank4" in params)
            and (not skip_q_pub_head)
        ):
            b_q_pub = (
                _f32(params["scorer.b_q_pub_rank4"])[None, :]
                if "scorer.b_q_pub_rank4" in params
                else jnp.zeros((1, 4), dtype=jnp.float32)
            )
            q_pub_cg = (
                _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_pub_rank4"]) + b_q_pub
            ) * valid_g[:, None].astype(jnp.float32)
        if return_q_opp_rank4:
            return out_l, q_pub_cg, None, None
        return out_l, q_pub_cg, None

    # Fallback ragged gather path (when cand_offsets/legal_counts are omitted)
    r = desc_i8.astype(jnp.int32)  # [TC, 16]
    g = jnp.clip(cand_game_id.astype(jnp.int32), 0, B - 1)
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(r)
    shared_tbl = _pack_shared_scorer_table(params)

    W_dim = tile_prim.shape[-1]
    state_74 = jnp.concatenate(
        [
            _f32(tile_prim),
            _f32(tile_edit),
            _f32(seat_proj),
            _f32(glob_proj)[:, None, :],
            jnp.zeros((B, 1, W_dim), dtype=jnp.float32),
        ],
        axis=1,
    )
    state_flat = state_74.reshape(B * 74, W_dim)

    tc_idx = jnp.arange(TC, dtype=jnp.int32)
    sent_g = jnp.where(valid_g, g, tc_idx % jnp.int32(B))
    sentinel = sent_g * jnp.int32(74) + jnp.int32(73)
    base = g * jnp.int32(74)

    idx_glob = jnp.where(valid_g, base + jnp.int32(72), sentinel)
    idx_pri = jnp.where(valid_g & pri_ok, base + pri_safe, sentinel)
    idx_src = jnp.where(valid_g & src_ok, base + jnp.int32(68) + src_safe, sentinel)
    idx_ed0 = jnp.where(valid_g & is_first[:, 0], base + jnp.int32(34) + rem_f_safe[:, 0], sentinel)
    idx_ed1 = jnp.where(valid_g & is_first[:, 1], base + jnp.int32(34) + rem_f_safe[:, 1], sentinel)

    idx5 = jnp.stack([idx_glob, idx_pri, idx_src, idx_ed0, idx_ed1], axis=-1)
    gathered_5 = state_flat[idx5.reshape(-1)].reshape(TC, 5, W_dim)
    state_sum = jnp.sum(_f32(gathered_5), axis=1)

    a_c = state_sum + lax.dot_general(
        _bf16(w_shared), shared_tbl, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    if hero_proj is not None:
        a_c = a_c + _f32(hero_proj)[g] * valid_g[:, None].astype(jnp.float32)
    if "scorer.chi_geom_emb" in params:
        chi_oh_c = _decode_chi_geom_onehot(r) * valid_g[:, None].astype(jnp.float32)
        a_c = a_c + _apply_chi_geom_emb(chi_oh_c, params["scorer.chi_geom_emb"])
    if cand_feat_bf16 is not None and ("scorer.w_cand_feat" in params):
        cf_c = _bf16(cand_feat_bf16) * valid_g[:, None].astype(jnp.bfloat16)
        a_c = a_c + _gemm_bf16_to_f32(cf_c, params["scorer.w_cand_feat"])
    direct_delta_c = (
        _cand_direct_delta(params, r[:, 1], cand_feat_bf16, valid_g)
        if (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_cand_direct" in params)
            and (cand_feat_bf16 is not None)
        )
        else None
    )
    if return_q_opp_rank4:
        out_l, out_q4, out_reg, out_q_opp = _edit_scorer_mlp_tail(
            params,
            cfg,
            a_c,
            u4=u4,
            emit_regret_head=emit_regret_head,
            fix_qmse_jacobian=fix_qmse_jacobian,
            return_q_opp_rank4=True,
            direct_delta=direct_delta_c,
            skip_q_pub_head=skip_q_pub_head,
        )
        if out_q4 is not None and (not cfg.is_priv_qcritic):
            out_q4 = out_q4 * valid_g[:, None].astype(jnp.float32)
        if out_q_opp is not None:
            out_q_opp = out_q_opp * valid_g[:, None, None].astype(jnp.float32)
        return out_l, out_q4, out_reg, out_q_opp
    out_l, out_q4, out_reg = _edit_scorer_mlp_tail(
        params,
        cfg,
        a_c,
        u4=u4,
        emit_regret_head=emit_regret_head,
        fix_qmse_jacobian=fix_qmse_jacobian,
        direct_delta=direct_delta_c,
        skip_q_pub_head=skip_q_pub_head,
    )
    if out_q4 is not None and (not cfg.is_priv_qcritic):
        out_q4 = out_q4 * valid_g[:, None].astype(jnp.float32)
    return out_l, out_q4, out_reg


def _value_head_mlp_tail(
    params: ParamsDict,
    cfg: V72ModelConfig,
    pooled: jax.Array,  # [B, 4*W] bf16
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Shared ValueHead tail: input proj + SiLU + SimBaV2 Hyper-MLP + rank4/perm24/assign4x4 + HL-Gauss."""
    B = pooled.shape[0]
    eps = jnp.float32(cfg.rms_eps)

    # 2. Critic input projection + SiLU
    h0_mm = _gemm_bf16(pooled, params["critic.w_in"])
    h0 = _bf16(jax.nn.silu(_f32(h0_mm) + _f32(_bf16(params["critic.b_in"]))[None, :]))

    # 3. SimBaV2 Hyper-MLP block (arXiv:2502.15280), 1:1 with CUDA v72_model_fwd + v8_simbav2_block_fwd:
    #    z1 = w_sb1 @ h0, a1 = ReLU(z1), r = w_sb2 @ a1,
    #    h = L2Norm((1 - alpha_sb1) * L2Norm(h0) + alpha_sb1 * L2Norm(r))
    z1 = _gemm_bf16(h0, params["critic.w_sb1"])
    a1 = _bf16(jax.nn.relu(_f32(z1)))
    r = _gemm_bf16(a1, params["critic.w_sb2"])
    x_f = _f32(h0)
    r_f = _f32(r)
    x_hat = x_f * lax.rsqrt(jnp.sum(x_f * x_f, axis=-1, keepdims=True) + eps)
    r_hat = r_f * lax.rsqrt(jnp.sum(r_f * r_f, axis=-1, keepdims=True) + eps)
    a = _f32(params["critic.alpha_sb1"])[0]
    y = (1.0 - a) * x_hat + a * r_hat
    rstd = lax.rsqrt(jnp.sum(y * y, axis=-1, keepdims=True) + eps)
    h = _bf16(y * rstd)

    # 4. Output heads (FP32 output + FP32 biases, native BF16 MXU VJP)
    perm24_logits: jax.Array | None = None
    assign4x4_logits: jax.Array | None = None
    if cfg.uses_critic_perm24:
        perm24_logits = (
            _gemm_bf16_to_f32(h, params["critic.w_perm24"])
            + _f32(params["critic.b_perm24"])[None, :]
        )
        q_24 = jax.nn.softmax(perm24_logits, axis=-1)
        p_4x4 = perms24_to_marginals4x4(q_24)
        rank4 = jnp.log(jnp.clip(p_4x4, 1.0e-7, 1.0))
    elif cfg.uses_critic_assign4x4:
        raw_a = (
            _gemm_bf16_to_f32(h, params["critic.w_rank4"]) + _f32(params["critic.b_rank4"])[None, :]
        ).reshape(B, 4, 4)
        assign4x4_logits, _, _, p_4x4 = assignment4x4_perm24_and_marginals(raw_a)
        rank4 = jnp.log(jnp.clip(p_4x4, 1.0e-7, 1.0))
    else:
        rank4 = (
            _gemm_bf16_to_f32(h, params["critic.w_rank4"]) + _f32(params["critic.b_rank4"])[None, :]
        ).reshape(B, 4, 4)
    hlgauss = (
        _gemm_bf16_to_f32(h, params["critic.w_hlgauss"]) + _f32(params["critic.b_hlgauss"])[None, :]
    )
    return rank4, hlgauss, perm24_logits, assign4x4_logits


@overload
def value_head_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    *,
    return_perm24: Literal[False] = False,
    return_assign4x4: Literal[False] = False,
) -> tuple[jax.Array, jax.Array]: ...


@overload
def value_head_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    *,
    return_perm24: Literal[True],
    return_assign4x4: Literal[False] = False,
) -> tuple[jax.Array, jax.Array, jax.Array | None]: ...


@overload
def value_head_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    *,
    return_perm24: Literal[False] = False,
    return_assign4x4: Literal[True],
) -> tuple[jax.Array, jax.Array, jax.Array | None]: ...


@overload
def value_head_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    *,
    return_perm24: Literal[True],
    return_assign4x4: Literal[True],
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]: ...


def value_head_forward(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    *,
    return_perm24: bool = False,
    return_assign4x4: bool = False,
) -> (
    tuple[jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array | None]
    | tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]
):
    """Exact Hydra3 v7.2 ValueHead: PMA-4 + SimBaV2 Hyper-MLP unit-sphere L2 + rank4/perm24/assign4x4 + HL-Gauss."""
    B, _, W = encoded.shape

    # 1. PMA-4 pooling (NO Q/K/V projections; native BF16->FP32 MXU dot + pure BF16 MXU VJP!)
    seeds_bf = _bf16(params["critic.pma_seeds"])  # [4, W] bf16
    enc_bf = _bf16(encoded)  # [B, 39, W] bf16
    z = jnp.swapaxes(_gemm_bf16_to_f32(enc_bf, seeds_bf), 1, 2) / math.sqrt(
        float(W)
    )  # [B, 4, 39] f32
    alpha = jax.nn.softmax(z, axis=-1)  # [B, 4, 39]
    pooled = _bmm_nn_bf16(alpha, enc_bf).reshape(B, 4 * W)
    rank4, hlgauss, perm24_logits, assign4x4_logits = _value_head_mlp_tail(params, cfg, pooled)
    if return_perm24 and return_assign4x4:
        return rank4, hlgauss, perm24_logits, assign4x4_logits
    if return_perm24:
        return rank4, hlgauss, perm24_logits
    if return_assign4x4:
        return rank4, hlgauss, assign4x4_logits
    return rank4, hlgauss


def _is_tpu_lowering_target() -> bool:
    """Return True on TPU hardware or inside a TPU abstract-mesh export."""
    if jax.default_backend() == "tpu":
        return True
    get_mesh = getattr(jax.sharding, "get_abstract_mesh", None)
    if get_mesh is None:
        return False
    mesh = get_mesh()
    dev = getattr(mesh, "abstract_device", None)
    return getattr(dev, "platform", None) == "tpu"


def _build_pma4_mask_12x128_list() -> list[list[float]]:
    rows: list[list[float]] = []
    for g in range(3):
        o = g * SEQ_LEN
        row = [1.0 if (o <= t < o + SEQ_LEN) else 0.0 for t in range(128)]
        for _ in range(4):
            rows.append(row)
    return rows


_PMA4_VALID_12X128_LIST = _build_pma4_mask_12x128_list()


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _pma4_pool_sb_xla(enc_sb: jax.Array, seeds: jax.Array, orig_B: int) -> jax.Array:
    """Pure-JAX 3-game packed PMA-4 pooling with single-dot K=16 VJP (zero standalone d_enc_z write)."""
    n_sb, s_sb, W = enc_sb.shape
    assert s_sb == 128, f"Expected enc_sb [n_sb, 128, W], got {enc_sb.shape}"
    inv_sqrt_w = 1.0 / math.sqrt(float(W))
    enc_bf = _bf16(enc_sb)
    seeds_bf = _bf16(seeds)
    z_sb = (
        lax.dot_general(
            enc_bf, seeds_bf, (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        * inv_sqrt_w
    )  # [n_sb, 128, 4]
    valid_12 = jnp.asarray(_PMA4_VALID_12X128_LIST, dtype=jnp.float32)  # [12, 128]
    z_4 = jnp.swapaxes(z_sb, 1, 2)  # [n_sb, 4, 128]
    z_12 = jnp.concatenate([z_4, z_4, z_4], axis=1)  # [n_sb, 12, 128]
    z_m = jnp.where(valid_12[None, :, :] > 0.0, z_12, jnp.float32(-1.0e9))
    alpha_f = jax.nn.softmax(z_m, axis=-1) * valid_12[None, :, :]
    pooled_sb = _bf16(
        lax.dot_general(
            _bf16(alpha_f), enc_bf, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
        )
    )
    return pooled_sb.reshape(n_sb * 3, 4 * W)[:orig_B, :]


def _pma4_pool_sb_xla_fwd(enc_sb: jax.Array, seeds: jax.Array, orig_B: int):
    n_sb, s_sb, W = enc_sb.shape
    assert s_sb == 128, f"Expected enc_sb [n_sb, 128, W], got {enc_sb.shape}"
    inv_sqrt_w = 1.0 / math.sqrt(float(W))
    enc_bf = _bf16(enc_sb)
    seeds_bf = _bf16(seeds)
    z_sb = (
        lax.dot_general(
            enc_bf, seeds_bf, (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        * inv_sqrt_w
    )
    valid_12 = jnp.asarray(_PMA4_VALID_12X128_LIST, dtype=jnp.float32)
    z_4 = jnp.swapaxes(z_sb, 1, 2)
    z_12 = jnp.concatenate([z_4, z_4, z_4], axis=1)
    z_m = jnp.where(valid_12[None, :, :] > 0.0, z_12, jnp.float32(-1.0e9))
    alpha_f = jax.nn.softmax(z_m, axis=-1) * valid_12[None, :, :]
    pooled_sb = _bf16(
        lax.dot_general(
            _bf16(alpha_f), enc_bf, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
        )
    )
    out = pooled_sb.reshape(n_sb * 3, 4 * W)[:orig_B, :]
    res = (
        enc_bf,
        seeds_bf,
        alpha_f,
        jnp.empty((0,), dtype=enc_sb.dtype),
        jnp.empty((0,), dtype=seeds.dtype),
    )
    return out, res


def _pma4_pool_sb_xla_bwd(orig_B: int, res, g_pooled: jax.Array):
    enc_bf, seeds_bf, alpha_f, enc_dt, seeds_dt = res
    n_sb, _, W = enc_bf.shape
    inv_sqrt_w = 1.0 / math.sqrt(float(W))

    pad_b = n_sb * 3 - orig_B
    gp_3 = (
        jnp.concatenate(
            [g_pooled, jnp.zeros((pad_b, g_pooled.shape[1]), dtype=g_pooled.dtype)], axis=0
        )
        if pad_b > 0
        else g_pooled
    )
    dp_12 = _bf16(gp_3.reshape(n_sb, 12, W))

    d_alpha = lax.dot_general(
        dp_12, enc_bf, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32
    )  # [n_sb, 12, 128]
    dot_sm = jnp.sum(alpha_f * d_alpha, axis=-1, keepdims=True)
    dz_12 = alpha_f * (d_alpha - dot_sm) * inv_sqrt_w
    dz_4 = _bf16(dz_12[:, 0:4, :] + dz_12[:, 4:8, :] + dz_12[:, 8:12, :])  # [n_sb, 4, 128]

    d_seeds = lax.dot_general(
        dz_4, enc_bf, (((0, 2), (0, 1)), ((), ())), preferred_element_type=jnp.float32
    ).astype(seeds_dt.dtype)

    a_16 = jnp.concatenate([_bf16(alpha_f), dz_4], axis=1)  # [n_sb, 16, 128]
    b_16 = jnp.concatenate(
        [dp_12, jnp.broadcast_to(seeds_bf[None, :, :], (n_sb, 4, W))], axis=1
    )  # [n_sb, 16, W]
    d_enc_sb = lax.dot_general(
        a_16, b_16, (((1,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
    ).astype(enc_dt.dtype)
    return d_enc_sb, d_seeds


_pma4_pool_sb_xla.defvjp(_pma4_pool_sb_xla_fwd, _pma4_pool_sb_xla_bwd)


@overload
def value_head_forward_sb(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_sb: jax.Array,
    orig_B: int,
    *,
    use_pallas: bool | None = None,
    interpret: bool = False,
    return_perm24: Literal[False] = False,
    return_assign4x4: Literal[False] = False,
) -> tuple[jax.Array, jax.Array]: ...


@overload
def value_head_forward_sb(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_sb: jax.Array,
    orig_B: int,
    *,
    use_pallas: bool | None = None,
    interpret: bool = False,
    return_perm24: Literal[True],
    return_assign4x4: Literal[False] = False,
) -> tuple[jax.Array, jax.Array, jax.Array | None]: ...


@overload
def value_head_forward_sb(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_sb: jax.Array,
    orig_B: int,
    *,
    use_pallas: bool | None = None,
    interpret: bool = False,
    return_perm24: Literal[False] = False,
    return_assign4x4: Literal[True],
) -> tuple[jax.Array, jax.Array, jax.Array | None]: ...


@overload
def value_head_forward_sb(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_sb: jax.Array,
    orig_B: int,
    *,
    use_pallas: bool | None = None,
    interpret: bool = False,
    return_perm24: Literal[True],
    return_assign4x4: Literal[True],
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]: ...


def value_head_forward_sb(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_sb: jax.Array,  # [n_sb, 128, W] bf16 (3-game packed backbone output!)
    orig_B: int,
    *,
    use_pallas: bool | None = None,
    interpret: bool = False,
    return_perm24: bool = False,
    return_assign4x4: bool = False,
) -> (
    tuple[jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array | None]
    | tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]
):
    """Zero-copy 3-game `enc_sb [n_sb, 128, W]` ValueHead with single-read PMA-4 + fused K=16 VJP."""
    _, s_sb, W = enc_sb.shape
    assert s_sb == 128, f"Expected enc_sb [n_sb, 128, W], got {enc_sb.shape}"
    want_pallas = (
        bool(use_pallas)
        if use_pallas is not None
        else (_is_tpu_lowering_target() or bool(interpret))
    )
    if want_pallas and (W % 128 == 0):
        from .kernels.attn_s39_packed import pma4_sb_pool_pallas

        pooled = pma4_sb_pool_pallas(
            enc_sb, params["critic.pma_seeds"], orig_B, interpret=interpret
        )
    else:
        pooled = _pma4_pool_sb_xla(enc_sb, params["critic.pma_seeds"], orig_B)
    rank4, hlgauss, perm24_logits, assign4x4_logits = _value_head_mlp_tail(params, cfg, pooled)
    if return_perm24 and return_assign4x4:
        return rank4, hlgauss, perm24_logits, assign4x4_logits
    if return_perm24:
        return rank4, hlgauss, perm24_logits
    if return_assign4x4:
        return rank4, hlgauss, assign4x4_logits
    return rank4, hlgauss


def _schur_4x4_backward(
    P: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    h: jax.Array,
    damp: float = 1.0e-3,
) -> jax.Array:
    """Exact 4x4 weighted-Laplacian Schur-complement VJP on B-minor [4, 37, B] VPU vectors.

    Replaces the 0.22%-fill 6-pass FP32 MXU einsum with an explicit 6-entry symmetric FP32 VPU
    Gram + unrolled 4x4 Cholesky directly over B-minor lanes (100% VPU fill for B >= 128).
    """
    r_4b = jnp.swapaxes(_f32(row_sums), 0, 1)  # [4, B]
    c_37b = jnp.swapaxes(_f32(col_sums), 0, 1)  # [37, B]
    P_437b = jnp.moveaxis(_f32(P), 0, -1)  # [4, 37, B]
    h_437b = jnp.moveaxis(_f32(h), 0, -1)  # [4, 37, B]

    free = (r_4b[:, None, :] > 0.0) & (c_37b[None, :, :] > 0.0)
    w = jnp.where(free, jnp.maximum(P_437b, 0.0), 0.0)  # [4, 37, B]
    u_free = jnp.sum(w, axis=0)  # [37, B]
    inv_u = jnp.where(u_free > 0.0, 1.0 / jnp.maximum(u_free, 1.0e-30), 0.0)

    h_masked = jnp.where(free & (u_free[None, :, :] > 0.0), h_437b, 0.0)
    c = jnp.sum(h_masked, axis=0)  # [37, B]
    w_inv = w * inv_u[None, :, :]  # [4, 37, B]

    # Explicit 6-entry symmetric FP32 VPU Gram: S_ik = -sum_j w_ij w_kj inv_u_j
    w1, w2, w3 = w[1], w[2], w[3]
    wi0, wi1, wi2 = w_inv[0], w_inv[1], w_inv[2]
    s01 = -jnp.sum(wi0 * w1, axis=0)
    s02 = -jnp.sum(wi0 * w2, axis=0)
    s03 = -jnp.sum(wi0 * w3, axis=0)
    s12 = -jnp.sum(wi1 * w2, axis=0)
    s13 = -jnp.sum(wi1 * w3, axis=0)
    s23 = -jnp.sum(wi2 * w3, axis=0)

    d_eps = jnp.float32(max(damp, 1.0e-12))
    s00 = -(s01 + s02 + s03) + d_eps
    s11 = -(s01 + s12 + s13) + d_eps
    s22 = -(s02 + s12 + s23) + d_eps
    s33 = -(s03 + s13 + s23) + d_eps

    # Unrolled 4x4 Cholesky with sqrt(max(x, 1e-30)) pivot clamp (100% VPU B-minor)
    l00 = jnp.sqrt(jnp.maximum(s00, 1.0e-30))
    l10 = s01 / l00
    l20 = s02 / l00
    l30 = s03 / l00

    l11 = jnp.sqrt(jnp.maximum(s11 - l10 * l10, 1.0e-30))
    l21 = (s12 - l20 * l10) / l11
    l31 = (s13 - l30 * l10) / l11

    l22 = jnp.sqrt(jnp.maximum(s22 - l20 * l20 - l21 * l21, 1.0e-30))
    l32 = (s23 - l30 * l20 - l31 * l21) / l22

    l33 = jnp.sqrt(jnp.maximum(s33 - l30 * l30 - l31 * l31 - l32 * l32, 1.0e-30))

    rhs = jnp.sum(-h_masked + w_inv * c[None, :, :], axis=1)  # [4, B]
    y0 = rhs[0] / l00
    y1 = (rhs[1] - l10 * y0) / l11
    y2 = (rhs[2] - l20 * y0 - l21 * y1) / l22
    y3 = (rhs[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33

    mu3 = y3 / l33
    mu2 = (y2 - l32 * mu3) / l22
    mu1 = (y1 - l21 * mu2 - l31 * mu3) / l11
    mu0 = (y0 - l10 * mu1 - l20 * mu2 - l30 * mu3) / l00

    mu_4b = jnp.stack([mu0, mu1, mu2, mu3], axis=0)  # [4, B]
    nu = -(c + jnp.sum(w * mu_4b[:, None, :], axis=0)) * inv_u  # [37, B]
    out_437b = h_masked + w * (mu_4b[:, None, :] + nu[None, :, :])
    return jnp.moveaxis(out_437b, -1, 0)


def _b1_sinkhorn_fwd_impl(
    logits: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    max_iters: int = 20,
    eps: float = 1.0e-12,
) -> jax.Array:
    """Exact 20-iter log2-space Sinkhorn-Knopp on B-minor [4, 37, B] (100% VPU fill!)."""
    log2e = jnp.float32(1.4426950408889634)
    r_4b = jnp.swapaxes(_f32(row_sums), 0, 1)  # [4, B]
    c_37b = jnp.swapaxes(_f32(col_sums), 0, 1)  # [37, B]
    act = (r_4b[:, None, :] > 0.0) & (c_37b[None, :, :] > 0.0)  # [4, 37, B]
    log2_r = jnp.log2(jnp.maximum(r_4b, eps))  # [4, B]
    log2_u = jnp.log2(jnp.maximum(c_37b, eps))  # [37, B]
    z = jnp.where(act, jnp.moveaxis(_f32(logits), 0, -1) * log2e, 0.0)

    def _step(_, z_cur: jax.Array) -> jax.Array:
        # Row projection (reduce across 37 tiles; B stays minor!)
        z_rm = jnp.where(act, z_cur, -1.0e30)
        m_r = jnp.max(z_rm, axis=1, keepdims=True)
        s_r = jnp.sum(jnp.where(act, jnp.exp2(z_rm - m_r), 0.0), axis=1, keepdims=True)
        delta_r = log2_r[:, None, :] - (m_r + jnp.log2(jnp.maximum(s_r, eps)))
        z_cur = jnp.where(act, z_cur + delta_r, 0.0)

        # Column projection (reduce across 4 zones; B stays minor!)
        z_cm = jnp.where(act, z_cur, -1.0e30)
        m_c = jnp.max(z_cm, axis=0, keepdims=True)
        s_c = jnp.sum(jnp.where(act, jnp.exp2(z_cm - m_c), 0.0), axis=0, keepdims=True)
        delta_c = log2_u[None, :, :] - (m_c + jnp.log2(jnp.maximum(s_c, eps)))
        z_cur = jnp.where(act, z_cur + delta_c, 0.0)
        return z_cur

    z_final = lax.fori_loop(0, max_iters, _step, z)
    return jnp.moveaxis(jnp.where(act, jnp.exp2(z_final), 0.0), -1, 0)


@jax.custom_vjp
def b1_sinkhorn(logits: jax.Array, row_sums: jax.Array, col_sums: jax.Array) -> jax.Array:
    """Log-Sinkhorn projection with exact 4x4 Schur-complement implicit VJP."""
    return _b1_sinkhorn_fwd_impl(logits, row_sums, col_sums)


def _b1_sinkhorn_fwd(logits: jax.Array, row_sums: jax.Array, col_sums: jax.Array):
    P = _b1_sinkhorn_fwd_impl(logits, row_sums, col_sums)
    return P, (P, row_sums, col_sums)


def _b1_sinkhorn_bwd(res, g_P: jax.Array):
    P, row_sums, col_sums = res
    row_act = row_sums > 0.0
    col_act = col_sums > 0.0
    free = row_act[:, :, None] & col_act[:, None, :]
    w = jnp.where(free, jnp.maximum(P, 0.0), 0.0)
    h = w * _f32(g_P)
    d_logits = _schur_4x4_backward(P, row_sums, col_sums, h, damp=1.0e-3)
    return (d_logits, None, None)


b1_sinkhorn.defvjp(_b1_sinkhorn_fwd, _b1_sinkhorn_bwd)


@jax.custom_vjp
def _b1_cd1_fused_kl_loss_impl(
    logits: jax.Array,
    target_counts: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    active_mask: jax.Array,
) -> jax.Array:
    P = _b1_sinkhorn_fwd_impl(logits, row_sums, col_sums)
    T = _f32(target_counts)
    n_unseen = jnp.maximum(jnp.sum(_f32(row_sums), axis=-1), 1.0)  # [B]
    m = _f32(active_mask)  # [B] in {0, 1}
    pos_t = T > 0.0
    t_safe = jnp.where(pos_t, T, 1.0)
    p_safe = jnp.maximum(P, 1.0e-30)
    kl = jnp.where(pos_t, t_safe * (jnp.log(t_safe) - jnp.log(p_safe)), 0.0) - T + P
    kl_b = jnp.sum(kl, axis=(-2, -1)) / n_unseen
    return jnp.sum(m * kl_b) / jnp.maximum(jnp.sum(m), 1.0)


def _b1_fused_kl_fwd(
    logits: jax.Array,
    target_counts: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    active_mask: jax.Array,
):
    P = _b1_sinkhorn_fwd_impl(logits, row_sums, col_sums)
    T = _f32(target_counts)
    n_unseen = jnp.maximum(jnp.sum(_f32(row_sums), axis=-1), 1.0)  # [B]
    m = _f32(active_mask)  # [B] in {0, 1}
    pos_t = T > 0.0
    t_safe = jnp.where(pos_t, T, 1.0)
    p_safe = jnp.maximum(P, 1.0e-30)
    kl = jnp.where(pos_t, t_safe * (jnp.log(t_safe) - jnp.log(p_safe)), 0.0) - T + P
    kl_b = jnp.sum(kl, axis=(-2, -1)) / n_unseen
    return jnp.sum(m * kl_b) / jnp.maximum(jnp.sum(m), 1.0), (P, T, row_sums, col_sums, m)


def _b1_fused_kl_bwd(res, g_loss: jax.Array):
    P, T, row_sums, col_sums, m = res
    n_unseen = jnp.maximum(jnp.sum(_f32(row_sums), axis=-1), 1.0)  # [B]
    denom = jnp.maximum(jnp.sum(m), 1.0)
    scale_b = (_f32(g_loss) * m / (denom * n_unseen))[:, None, None]
    h = -scale_b * T
    d_logits = _schur_4x4_backward(P, row_sums, col_sums, h, damp=1.0e-3)
    return (d_logits, None, None, None, None)


_b1_cd1_fused_kl_loss_impl.defvjp(_b1_fused_kl_fwd, _b1_fused_kl_bwd)


def b1_cd1_fused_kl_loss(
    logits: jax.Array,
    target_counts: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
    """Pole-free fused B1_CD1 KL loss + exact Schur-4x4 backward normalized by active heroes and max(N_unseen, 1).

    Returns per-unseen-tile generalized KL averaged over active rows (`sum(row_sums_b) > 0`,
    and `valid_mask_b > 0` when provided):
      (1 / max(sum_b m_b, 1)) sum_b m_b * [ sum_{i,j} (T_{b,i,j} log(T_{b,i,j} / P_{b,i,j}) - T_{b,i,j} + P_{b,i,j}) / max(N_unseen_b, 1) ]
    matching CUDA `v72_model_bwd.cu:164-205,2208-2260` bit-for-bit across self-play and League!
    """
    m = (jnp.sum(_f32(row_sums), axis=-1) > 0.0).astype(jnp.float32)
    if valid_mask is not None:
        m = m * (_f32(valid_mask) > 0.0).astype(jnp.float32)
    return _b1_cd1_fused_kl_loss_impl(logits, target_counts, row_sums, col_sums, m)


@jax.custom_vjp
def _split_belief_tokens(encoded: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Split `encoded [B, 39, W]` -> `(tiles [B, 34, W], zones [B, 4, W], red5_toks [B, 3, W])`.

    Custom VJP folds `d_red5` into `d_tiles` at `RED5_FACES` and assembles `d_encoded [B, 39, W]`
    in ONE `jnp.concatenate` — eliminating all 5 separate 61.3 MB `pad -> (B, 39, W)` ops (`306.5 MB`)!
    """
    tiles = encoded[:, 0:34, :]
    zones = encoded[:, 35:39, :]
    red5_toks = jnp.concatenate([tiles[:, i : i + 1, :] for i in RED5_FACES], axis=1)
    return tiles, zones, red5_toks


def _split_belief_tokens_fwd(encoded: jax.Array):
    return _split_belief_tokens(encoded), jnp.empty((0,), dtype=encoded.dtype)


def _split_belief_tokens_bwd(dt_carrier: jax.Array, g_outs: tuple[jax.Array, jax.Array, jax.Array]):
    d_tiles, d_zones, d_red5 = g_outs
    out_dt = dt_carrier.dtype
    B, _, W = d_tiles.shape
    f0, f1, f2 = RED5_FACES  # (4, 13, 22), strictly sorted inside 0..33
    dt_m = d_tiles.astype(out_dt)
    dz_m = d_zones.astype(out_dt)
    r0 = (_f32(d_tiles[:, f0 : f0 + 1, :]) + _f32(d_red5[:, 0:1, :])).astype(out_dt)
    r1 = (_f32(d_tiles[:, f1 : f1 + 1, :]) + _f32(d_red5[:, 1:2, :])).astype(out_dt)
    r2 = (_f32(d_tiles[:, f2 : f2 + 1, :]) + _f32(d_red5[:, 2:3, :])).astype(out_dt)
    z_hero = jnp.zeros((B, 1, W), dtype=out_dt)
    d_enc = jnp.concatenate(
        [
            dt_m[:, 0:f0, :],
            r0,
            dt_m[:, f0 + 1 : f1, :],
            r1,
            dt_m[:, f1 + 1 : f2, :],
            r2,
            dt_m[:, f2 + 1 : 34, :],
            z_hero,
            dz_m,
        ],
        axis=1,
    )
    return (d_enc,)


_split_belief_tokens.defvjp(_split_belief_tokens_fwd, _split_belief_tokens_bwd)


def belief_heads_forward(
    params: ParamsDict,
    encoded: jax.Array,
    *,
    cd1_row_sums: jax.Array | None = None,
    cd1_col_sums: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array]:
    """Exact Hydra3 v7.2 BeliefHeads (B1_CD1 rank-128 + B2a wait + B2b danger).

    Fuses `[w_b1_tile, w_b2_wait, w_b2_danger]` into ONE GEMM on `tiles [B, 34, W]`, uses pure
    BF16 MXU VJPs throughout (zero 6-pass `F32 x BF16` matmuls), and emits ZERO `[B, 39, W]` pads
    in backward via `_split_belief_tokens`.
    """
    W = encoded.shape[2]
    tiles, zones, red5_toks = _split_belief_tokens(encoded)

    # Fused tile-side projection: [B, 34, W] @ [134, W]^T -> [B, 34, 134] f32 (reads tiles ONCE!)
    w_tiles_all = jnp.concatenate(
        [
            _bf16(params["belief.w_b1_tile"]),
            _bf16(params["belief.w_b2_wait"]),
            _bf16(params["belief.w_b2_danger"]),
        ],
        axis=0,
    )  # [134, W] bf16
    tiles_out = _gemm_bf16_to_f32(tiles, w_tiles_all)  # [B, 34, 134] f32

    # B1_CD1 rank-128 bilinear logits (pure BF16 MXU Fwd & Bwd!)
    b1_seat_bf = _gemm_bf16(zones, params["belief.w_b1_seat"])  # [B, 4, 128] bf16
    b1_t34_bf = _bf16(tiles_out[:, :, :BELIEF_RANK])  # [B, 34, 128] bf16
    w_red5 = _bf16(params["belief.w_b1_red5"]).reshape(3, BELIEF_RANK, W)
    b1_t3_bf = _red5_proj_bf16(red5_toks, w_red5)  # [B, 3, 128] bf16
    b1_tile_bf = jnp.concatenate([b1_t34_bf, b1_t3_bf], axis=1)  # [B, 37, 128] bf16

    b1_logits = (
        _bmm_nt_bf16_to_f32(b1_seat_bf, b1_tile_bf) / math.sqrt(float(BELIEF_RANK))
        + _f32(params["belief.b1_bias"])[None, :, :]
    )  # [B, 4, 37] f32

    b1_probs = None
    if cd1_row_sums is not None and cd1_col_sums is not None:
        b1_probs = b1_sinkhorn(b1_logits, _f32(cd1_row_sums), _f32(cd1_col_sums))

    # B2a (wait) & B2b (danger) from fused tiles_out
    b2_wait = (
        jnp.swapaxes(tiles_out[:, :, BELIEF_RANK : BELIEF_RANK + 3], 1, 2)
        + _f32(params["belief.b_b2_wait"])[None, :, None]
    )  # [B, 3, 34] f32
    b2_danger = (
        jnp.swapaxes(tiles_out[:, :, BELIEF_RANK + 3 : BELIEF_RANK + 6], 1, 2)
        + _f32(params["belief.b_b2_danger"])[None, :, None]
    )  # [B, 3, 34] f32
    return b1_logits, b1_probs, b2_wait, b2_danger


def _build_belief_g_zr_21_list() -> list[list[float]]:
    """Static [21, 128] binary selector for 12 zone (35..38) + 9 red5 (4,13,22) tokens per 3-game SB."""
    rows: list[list[float]] = []
    for g in range(3):
        o = g * SEQ_LEN
        for z in range(4):
            row = [0.0] * 128
            row[o + 35 + z] = 1.0
            rows.append(row)
    for face in RED5_FACES:
        for g in range(3):
            row = [0.0] * 128
            row[g * SEQ_LEN + face] = 1.0
            rows.append(row)
    return rows


_BELIEF_G_ZR_21_LIST = _build_belief_g_zr_21_list()


@jax.custom_vjp
def _extract_belief_zr_sb(enc_sb: jax.Array) -> jax.Array:
    """Extract `[n_sb, 21, W]` BF16 (12 zones + 9 red5) from `enc_sb [n_sb, 128, W]` with BF16 MXU VJP."""
    g_21 = jnp.asarray(_BELIEF_G_ZR_21_LIST, dtype=jnp.bfloat16)
    y = lax.dot_general(
        g_21,
        _bf16(enc_sb),
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return _bf16(jnp.swapaxes(y, 0, 1))


def _extract_belief_zr_sb_fwd(enc_sb: jax.Array):
    return _extract_belief_zr_sb(enc_sb), jnp.empty((0,), dtype=enc_sb.dtype)


def _extract_belief_zr_sb_bwd(dt_carrier: jax.Array, g_zr: jax.Array):
    g_21 = jnp.asarray(_BELIEF_G_ZR_21_LIST, dtype=jnp.bfloat16)
    d_enc = lax.dot_general(
        _bf16(g_zr),
        g_21,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return (jnp.swapaxes(d_enc, 1, 2).astype(dt_carrier.dtype),)


_extract_belief_zr_sb.defvjp(_extract_belief_zr_sb_fwd, _extract_belief_zr_sb_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _unpack_belief_tiles_sb(
    tiles_sb: jax.Array, orig_B: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unpack `[n_sb, 128, 134]` projected belief tiles -> `(b1_t34_bf, b2_wait_raw, b2_danger_raw)` with 1-concat VJP."""
    n_sb = tiles_sb.shape[0]
    tiles_out = jnp.stack(
        [tiles_sb[:, 0:34, :], tiles_sb[:, 39:73, :], tiles_sb[:, 78:112, :]], axis=1
    ).reshape(n_sb * 3, 34, BELIEF_RANK + 6)[:orig_B]
    b1_t34_bf = _bf16(tiles_out[:, :, :BELIEF_RANK])
    b2_wait_raw = jnp.swapaxes(tiles_out[:, :, BELIEF_RANK : BELIEF_RANK + 3], 1, 2)
    b2_danger_raw = jnp.swapaxes(tiles_out[:, :, BELIEF_RANK + 3 : BELIEF_RANK + 6], 1, 2)
    return b1_t34_bf, b2_wait_raw, b2_danger_raw


def _unpack_belief_tiles_sb_fwd(tiles_sb: jax.Array, orig_B: int):
    outs = _unpack_belief_tiles_sb(tiles_sb, orig_B)
    return outs, (tiles_sb.shape[0], jnp.empty((0,), dtype=tiles_sb.dtype))


def _unpack_belief_tiles_sb_bwd(
    orig_B: int, res: tuple[int, jax.Array], g_outs: tuple[jax.Array, jax.Array, jax.Array]
):
    n_sb, dt_carrier = res
    d_b1_t34, d_b2w, d_b2d = g_outs
    d_tiles = jnp.concatenate(
        [_f32(d_b1_t34), jnp.swapaxes(_f32(d_b2w), 1, 2), jnp.swapaxes(_f32(d_b2d), 1, 2)],
        axis=-1,
    )
    pad_b = n_sb * 3 - orig_B
    if pad_b > 0:
        d_tiles = jnp.concatenate(
            [d_tiles, jnp.zeros((pad_b, 34, BELIEF_RANK + 6), dtype=d_tiles.dtype)], axis=0
        )
    d_3g = d_tiles.reshape(n_sb, 3, 34, BELIEF_RANK + 6)
    z5 = jnp.zeros((n_sb, 5, BELIEF_RANK + 6), dtype=jnp.float32)
    z16 = jnp.zeros((n_sb, 16, BELIEF_RANK + 6), dtype=jnp.float32)
    d_tiles_sb = jnp.concatenate(
        [d_3g[:, 0, :, :], z5, d_3g[:, 1, :, :], z5, d_3g[:, 2, :, :], z16],
        axis=1,
    )
    return (d_tiles_sb.astype(dt_carrier.dtype),)


_unpack_belief_tiles_sb.defvjp(_unpack_belief_tiles_sb_fwd, _unpack_belief_tiles_sb_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _split_belief_zr_sb(zr_21: jax.Array, orig_B: int) -> tuple[jax.Array, jax.Array]:
    """Split `[n_sb, 21, W]` zone+red5 tokens -> `(zones [orig_B, 4, W], red5 [orig_B, 3, W])` with 1-concat VJP."""
    n_sb, _, W = zr_21.shape
    zones = zr_21[:, 0:12, :].reshape(n_sb * 3, 4, W)[:orig_B]
    red5_toks = jnp.swapaxes(zr_21[:, 12:21, :].reshape(n_sb, 3, 3, W), 1, 2).reshape(
        n_sb * 3, 3, W
    )[:orig_B]
    return zones, red5_toks


def _split_belief_zr_sb_fwd(zr_21: jax.Array, orig_B: int):
    outs = _split_belief_zr_sb(zr_21, orig_B)
    return outs, (zr_21.shape[0], zr_21.shape[2], jnp.empty((0,), dtype=zr_21.dtype))


def _split_belief_zr_sb_bwd(
    orig_B: int, res: tuple[int, int, jax.Array], g_outs: tuple[jax.Array, jax.Array]
):
    n_sb, W, dt_carrier = res
    d_zones, d_red5 = g_outs
    pad_b = n_sb * 3 - orig_B
    dz_p = (
        jnp.concatenate([d_zones, jnp.zeros((pad_b, 4, W), dtype=d_zones.dtype)], axis=0)
        if pad_b > 0
        else d_zones
    )
    dr_p = (
        jnp.concatenate([d_red5, jnp.zeros((pad_b, 3, W), dtype=d_red5.dtype)], axis=0)
        if pad_b > 0
        else d_red5
    )
    dz_12 = dz_p.reshape(n_sb, 12, W)
    dr_9 = jnp.swapaxes(dr_p.reshape(n_sb, 3, 3, W), 1, 2).reshape(n_sb, 9, W)
    return (jnp.concatenate([dz_12, dr_9], axis=1).astype(dt_carrier.dtype),)


_split_belief_zr_sb.defvjp(_split_belief_zr_sb_fwd, _split_belief_zr_sb_bwd)


def _belief_heads_proj_sb_xla(
    params: ParamsDict,
    enc_sb: jax.Array,
    orig_B: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Zero-unpack pure-JAX BeliefHeads projection directly on `enc_sb [n_sb, 128, W]`."""
    _, s_sb, W = enc_sb.shape
    assert s_sb == 128, f"Expected enc_sb [n_sb, 128, W], got {enc_sb.shape}"

    # Project all 128 tokens down from W -> 134 first, then unpack with 1-concat VJP (zero pad+add!)
    w_tiles_all = jnp.concatenate(
        [
            params["belief.w_b1_tile"],
            params["belief.w_b2_wait"],
            params["belief.w_b2_danger"],
        ],
        axis=0,
    )  # [134, W] (keeps FP32 weight gradients via _gemm_bf16_to_f32)
    tiles_sb = _gemm_bf16_to_f32(enc_sb, w_tiles_all)  # [n_sb, 128, 134] f32
    b1_t34_bf, b2_wait_raw, b2_danger_raw = _unpack_belief_tiles_sb(tiles_sb, orig_B)

    # Extract only the 12 zone + 9 red5 tokens per SB (ZERO [orig_B, 39, W] tensor!)
    zr_21 = _extract_belief_zr_sb(enc_sb)  # [n_sb, 21, W] bf16 (preserves enc_sb.dtype in BWD)
    zones, red5_toks = _split_belief_zr_sb(zr_21, orig_B)

    b1_seat_bf = _gemm_bf16(zones, params["belief.w_b1_seat"])
    w_red5 = params["belief.w_b1_red5"].reshape(3, BELIEF_RANK, W)
    b1_t3_bf = _red5_proj_bf16(red5_toks, w_red5)
    b1_tile_bf = jnp.concatenate([b1_t34_bf, b1_t3_bf], axis=1)

    b1_raw = _bmm_nt_bf16_to_f32(b1_seat_bf, b1_tile_bf) / math.sqrt(float(BELIEF_RANK))
    return b1_raw, b2_wait_raw, b2_danger_raw


def belief_heads_forward_sb(
    params: ParamsDict,
    enc_sb: jax.Array,
    orig_B: int,
    cfg: V72ModelConfig | None = None,
    *,
    cd1_row_sums: jax.Array | None = None,
    cd1_col_sums: jax.Array | None = None,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array]:
    """Zero-unpack 3-game `enc_sb [n_sb, 128, W]` BeliefHeads (B1_CD1 rank-128 + B2a wait + B2b danger).

    Eliminates all `[orig_B, 39, W]` unpack/repack copies (`slice`/`reshape`/`pad`/`copy`) in Actor
    training. On TPU v6e (`use_pallas=True` or auto-detected TPU target), fuses all belief projections
    and bilinear B1 logits into single-HBM-read Pallas VMEM kernels (`hydra_belief_sb_fwd`/`bwd`).
    """
    del cfg
    _, s_sb, W = enc_sb.shape
    assert s_sb == 128, f"Expected enc_sb [n_sb, 128, W], got {enc_sb.shape}"
    want_pallas = (
        bool(use_pallas)
        if use_pallas is not None
        else (_is_tpu_lowering_target() or bool(interpret))
    )
    if want_pallas and (W % 128 == 0) and (BELIEF_RANK == 128):
        from .kernels.attn_s39_packed import belief_heads_sb_proj_pallas

        b1_raw, b2_wait_raw, b2_danger_raw = belief_heads_sb_proj_pallas(
            enc_sb,
            params["belief.w_b1_tile"],
            params["belief.w_b2_wait"],
            params["belief.w_b2_danger"],
            params["belief.w_b1_seat"],
            params["belief.w_b1_red5"],
            orig_B,
            interpret=interpret,
        )
    else:
        b1_raw, b2_wait_raw, b2_danger_raw = _belief_heads_proj_sb_xla(params, enc_sb, orig_B)

    b1_logits = b1_raw + _f32(params["belief.b1_bias"])[None, :, :]
    b1_probs = None
    if cd1_row_sums is not None and cd1_col_sums is not None:
        b1_probs = b1_sinkhorn(b1_logits, _f32(cd1_row_sums), _f32(cd1_col_sums))

    b2_wait = b2_wait_raw + _f32(params["belief.b_b2_wait"])[None, :, None]
    b2_danger = b2_danger_raw + _f32(params["belief.b_b2_danger"])[None, :, None]
    return b1_logits, b1_probs, b2_wait, b2_danger


def reading_target_heads_forward(
    params: ParamsDict,
    encoded: jax.Array,  # [B, 39, W] bf16/f32
) -> tuple[jax.Array, jax.Array]:
    """Actor zero-init ReadingTarget aux heads -> (opp_seat_out [B, 3, 8], tile_dpts_out [B, 34, 3]) f32.

    Reads opponent seat tokens 35..37 and tile tokens 0..33 with pure BF16 MXU VJP and zero
    inference cost (invoked only during training when `reading_target_weight > 0`).
    """
    opp_seats = encoded[:, 35:38, :]  # [B, 3, W]
    tiles = encoded[:, 0:34, :]  # [B, 34, W]
    opp_seat_out = (
        _gemm_bf16_to_f32(opp_seats, params["reading.w_opp_seat"])
        + _f32(params["reading.b_opp_seat"])[None, None, :]
    )
    tile_dpts_out = (
        _gemm_bf16_to_f32(tiles, params["reading.w_tile_dpts"])
        + _f32(params["reading.b_tile_dpts"])[None, None, :]
    )
    return opp_seat_out, tile_dpts_out


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _unpack_reading_sb(
    proj_sb: jax.Array,  # [n_sb, 128, 11] f32
    orig_B: int,
) -> tuple[jax.Array, jax.Array]:
    """Unpack 3-game `[n_sb, 128, 11]` projected ReadingTarget outputs with single-concat VJP."""
    n_sb = proj_sb.shape[0]
    opp_raw = jnp.stack(
        [proj_sb[:, 35:38, :8], proj_sb[:, 74:77, :8], proj_sb[:, 113:116, :8]], axis=1
    ).reshape(n_sb * 3, 3, 8)[:orig_B]
    tile_raw = jnp.stack(
        [proj_sb[:, 0:34, 8:11], proj_sb[:, 39:73, 8:11], proj_sb[:, 78:112, 8:11]], axis=1
    ).reshape(n_sb * 3, 34, 3)[:orig_B]
    return opp_raw, tile_raw


def _unpack_reading_sb_fwd(proj_sb: jax.Array, orig_B: int):
    outs = _unpack_reading_sb(proj_sb, orig_B)
    return outs, (proj_sb.shape[0], jnp.empty((0,), dtype=proj_sb.dtype))


def _unpack_reading_sb_bwd(
    orig_B: int, res: tuple[int, jax.Array], g_outs: tuple[jax.Array, jax.Array]
):
    n_sb, dt_carrier = res
    d_opp_f = _f32(g_outs[0])
    d_tile_f = _f32(g_outs[1])
    pad_b = n_sb * 3 - orig_B
    if pad_b > 0:
        d_opp_f = jnp.concatenate([d_opp_f, jnp.zeros((pad_b, 3, 8), dtype=jnp.float32)], axis=0)
        d_tile_f = jnp.concatenate([d_tile_f, jnp.zeros((pad_b, 34, 3), dtype=jnp.float32)], axis=0)
    d_opp_3g = d_opp_f.reshape(n_sb, 3, 3, 8)
    d_tile_3g = d_tile_f.reshape(n_sb, 3, 34, 3)

    z_34_8 = jnp.zeros((n_sb, 34, 8), dtype=jnp.float32)
    z_3_3 = jnp.zeros((n_sb, 3, 3), dtype=jnp.float32)
    z_1_11 = jnp.zeros((n_sb, 1, 11), dtype=jnp.float32)
    z_11_11 = jnp.zeros((n_sb, 11, 11), dtype=jnp.float32)

    parts: list[jax.Array] = []
    for g in range(3):
        t_blk = jnp.concatenate([z_34_8, d_tile_3g[:, g, :, :]], axis=-1)
        o_blk = jnp.concatenate([d_opp_3g[:, g, :, :], z_3_3], axis=-1)
        parts.extend([t_blk, z_1_11, o_blk, z_1_11])
    parts.append(z_11_11)
    d_proj_sb = jnp.concatenate(parts, axis=1)
    return (d_proj_sb.astype(dt_carrier.dtype),)


_unpack_reading_sb.defvjp(_unpack_reading_sb_fwd, _unpack_reading_sb_bwd)


def reading_target_heads_forward_sb(
    params: ParamsDict,
    enc_sb: jax.Array,  # [n_sb, 128, W] bf16/f32 (3-game packed!)
    orig_B: int,
) -> tuple[jax.Array, jax.Array]:
    """Zero-unpack 3-game `enc_sb [n_sb, 128, W]` ReadingTarget aux heads (bit-exact to unpacked)."""
    assert enc_sb.ndim == 3 and enc_sb.shape[1] == 128, (
        f"Expected enc_sb [n_sb, 128, W], got {enc_sb.shape}"
    )
    w_read = jnp.concatenate([params["reading.w_opp_seat"], params["reading.w_tile_dpts"]], axis=0)
    proj_sb = _gemm_bf16_to_f32(enc_sb, w_read)  # [n_sb, 128, 11] f32
    opp_raw, tile_raw = _unpack_reading_sb(proj_sb, orig_B)
    opp_seat_out = opp_raw + _f32(params["reading.b_opp_seat"])[None, None, :]
    tile_dpts_out = tile_raw + _f32(params["reading.b_tile_dpts"])[None, None, :]
    return opp_seat_out, tile_dpts_out


def _fn_accepts_kwarg(fn: Any, name: str) -> bool:
    fn_target = getattr(fn, "func", fn)
    code_obj = getattr(fn_target, "__code__", None)
    if code_obj is None:
        return False
    return (name in code_obj.co_varnames) or bool(code_obj.co_flags & 0x08)


def _apply_cand_direct_post_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    action_logits: jax.Array,
    *,
    desc_bk: jax.Array | None,
    desc_i8: jax.Array | None,
    cand_game_id: jax.Array | None,
    cand_offsets: jax.Array | None,
    legal_counts: jax.Array | None,
    cand_feat_bf16: jax.Array,
    batch_size: int,
    desc_u32: jax.Array | None = None,
) -> jax.Array:
    """Add FP32 direct candidate bypass and apply Actor logit softcap after un-capped VMEM scorer."""
    if action_logits.ndim == 2:
        B, K_MAX = action_logits.shape
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
        if legal_counts is not None:
            valid_bk = slot_k < legal_counts.astype(jnp.int32)[:, None]
        else:
            valid_bk = jnp.ones((B, K_MAX), dtype=jnp.bool_)
        if desc_u32 is not None:
            kind_bk = _extract_kind_from_desc_u32(desc_u32)
        elif desc_bk is not None:
            kind_bk = desc_bk[:, :, 1].astype(jnp.int32)
        else:
            assert desc_i8 is not None and cand_offsets is not None
            TC = desc_i8.shape[0]
            flat_src = jnp.where(
                valid_bk,
                jnp.minimum(cand_offsets.astype(jnp.int32)[:, None] + slot_k, max(TC - 1, 0)),
                0,
            )
            kind_bk = desc_i8[flat_src, 1].astype(jnp.int32)
        if cand_feat_bf16.ndim == 3:
            cf_bk = cand_feat_bf16
        else:
            assert cand_offsets is not None
            flat_cf = jnp.where(
                valid_bk,
                jnp.minimum(
                    cand_offsets.astype(jnp.int32)[:, None] + slot_k,
                    max(cand_feat_bf16.shape[0] - 1, 0),
                ),
                0,
            )
            cf_bk = cand_feat_bf16[flat_cf]
        delta_bk = _cand_direct_delta(params, kind_bk, cf_bk, valid_bk)
        logits_bk = action_logits + delta_bk
        if cfg.logit_softcap > 0.0:
            cap = float(cfg.logit_softcap)
            logits_bk = cap * jnp.tanh(logits_bk / cap)
        return jnp.where(valid_bk, logits_bk, jnp.float32(0.0))

    assert desc_i8 is not None
    TC = action_logits.shape[0]
    if cand_game_id is not None:
        valid_c = cand_game_id.astype(jnp.int32) < int(batch_size)
    else:
        valid_c = jnp.ones((TC,), dtype=jnp.bool_)
    if cand_feat_bf16.ndim == 2:
        cf_c = cand_feat_bf16
    else:
        assert cand_offsets is not None and legal_counts is not None
        K_MAX = cand_feat_bf16.shape[1]
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
        valid_bk = slot_k < legal_counts.astype(jnp.int32)[:, None]
        flat_dst = jnp.where(
            valid_bk,
            jnp.minimum(cand_offsets.astype(jnp.int32)[:, None] + slot_k, jnp.int32(TC)),
            jnp.int32(TC),
        )
        cf_bf = (
            lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)
            if cand_feat_bf16.dtype == jnp.uint16
            else cand_feat_bf16
        )
        cf_c = (
            jnp.zeros((TC + 1, cf_bf.shape[-1]), dtype=jnp.float32)
            .at[flat_dst]
            .add(jnp.where(valid_bk[..., None], _f32(cf_bf), jnp.float32(0.0)))[:TC]
        )
    delta_c = _cand_direct_delta(params, desc_i8[:, 1].astype(jnp.int32), cf_c, valid_c)
    logits_c = action_logits + delta_c
    if cfg.logit_softcap > 0.0:
        cap = float(cfg.logit_softcap)
        logits_c = cap * jnp.tanh(logits_c / cap)
    return jnp.where(valid_c, logits_c, jnp.float32(0.0))


def forward_model(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array | None = None,
    *,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
    events_u32: jax.Array | None = None,
    event_lens: jax.Array | None = None,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    desc_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_dense_bk: bool = False,
    chosen_desc_i8: jax.Array | None = None,
    chosen_cand_feat_bf16: jax.Array | None = None,
    cd1_row_sums: jax.Array | None = None,
    cd1_col_sums: jax.Array | None = None,
    u4: jax.Array | None = None,
    skip_value_head: bool = False,
    skip_belief_heads: bool = False,
    skip_q_pub_head: bool = False,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    gru_fp32_matmul: bool = False,
    kernel_ops: dict[str, Any] | None = None,
    tap_stage: int | None = None,
    return_loop_tap: bool = False,
    stop_grad_tap_tail: bool = True,
    cand_readout_idx: jax.Array | None = None,
    skip_encoded_output: bool = False,
) -> ModelOutputs:
    """Full Hydra3 v7.2/v7.3 forward pass (Actor or PrivQCritic)."""
    ops = kernel_ops or {}
    rollout_mega = ops.get("rollout_mega_6l")
    backbone_vert = ops.get("backbone_vert_train") or ops.get("backbone_vert_fn")
    stem_pack_3g = ops.get("stem_pack_3g")
    stem_pack_3g_packed = ops.get("stem_pack_3g_packed")
    event_gru_stem_packed = ops.get("event_gru_stem_packed")
    eff_tap_stage: int | None = (
        int(tap_stage)
        if tap_stage is not None
        else (cfg.loop_boundary_stage(0) if return_loop_tap else None)
    )
    needs_v73_stem = (tokens_ext_bf16 is not None) and ("stem.w_ext" in params)
    has_v73_scorer = (
        ("scorer.w_hero_seat" in params)
        or ("scorer.chi_geom_emb" in params)
        or ("scorer.w_cand_feat" in params)
    )
    use_boardmix = bool(cfg.enable_boardmix and ("stem.bm_in" in params))
    use_stem_pack_3g_packed = (
        (tokens_packed is not None)
        and (not use_boardmix)
        and (stem_pack_3g_packed is not None)
        and ((not needs_v73_stem) or _fn_accepts_kwarg(stem_pack_3g_packed, "tokens_ext_bf16"))
    )
    use_stem_pack_3g = (
        (not use_boardmix)
        and (stem_pack_3g is not None)
        and ((not needs_v73_stem) or _fn_accepts_kwarg(stem_pack_3g, "tokens_ext_bf16"))
    )
    use_rollout_sb = rollout_mega is not None and hasattr(rollout_mega, "run_prestacked_sb")
    use_vert_sb = (
        (not use_rollout_sb)
        and backbone_vert is not None
        and hasattr(backbone_vert, "prestacked_sb")
    )
    tiled_tap_ok = (eff_tap_stage is None) or (
        (use_rollout_sb and _fn_accepts_kwarg(rollout_mega.run_prestacked_sb, "tap_stages"))
        or (use_vert_sb and _fn_accepts_kwarg(backbone_vert.prestacked_sb, "tap_stage"))
    )
    can_tiled_sb = (
        bool(ops.get("use_tiled_enc_sb"))
        and (use_stem_pack_3g_packed or use_stem_pack_3g or use_boardmix)
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
        and (use_rollout_sb or use_vert_sb)
        and tiled_tap_ok
    )

    if can_tiled_sb:
        tok_pub: jax.Array | None = None
        tok_tile_packed: jax.Array | None = None
        tok_meta_packed: jax.Array | None = None
        if use_stem_pack_3g_packed:
            assert tokens_packed is not None
            tok_tile_packed, tok_meta_raw = tokens_packed
            tok_meta_packed = (
                sanitize_tok_pub_s3_packed(tok_meta_raw) if cfg.enable_s3_equiv else tok_meta_raw
            )
        elif tokens_packed is not None:
            tok_tile_u32, tok_meta_raw = tokens_packed
            tok_meta_in = (
                sanitize_tok_pub_s3_packed(tok_meta_raw) if cfg.enable_s3_equiv else tok_meta_raw
            )
            tok_pub = unpack_tok_pub_packed_jax(
                tok_tile_u32,
                tok_meta_in,
                s3_zero_suited_green=bool(cfg.enable_s3_equiv),
            )
        else:
            assert tokens_bf16 is not None, "Either tokens_bf16 or tokens_packed must be provided"
            tok_pub = (
                lax.bitcast_convert_type(tokens_bf16, jnp.bfloat16)
                if tokens_bf16.dtype == jnp.uint16
                else tokens_bf16
            )
            if cfg.enable_s3_equiv:
                tok_pub = sanitize_tok_pub_s3(tok_pub)
        tok_priv = (
            lax.bitcast_convert_type(tokens_priv_extra_bf16, jnp.bfloat16)
            if (tokens_priv_extra_bf16 is not None and tokens_priv_extra_bf16.dtype == jnp.uint16)
            else tokens_priv_extra_bf16
        )
        tok_ext = (
            lax.bitcast_convert_type(tokens_ext_bf16, jnp.bfloat16)
            if (tokens_ext_bf16 is not None and tokens_ext_bf16.dtype == jnp.uint16)
            else tokens_ext_bf16
        )
        cf_bf = (
            lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)
            if (cand_feat_bf16 is not None and cand_feat_bf16.dtype == jnp.uint16)
            else cand_feat_bf16
        )
        ch_cf_bf = (
            lax.bitcast_convert_type(chosen_cand_feat_bf16, jnp.bfloat16)
            if (chosen_cand_feat_bf16 is not None and chosen_cand_feat_bf16.dtype == jnp.uint16)
            else chosen_cand_feat_bf16
        )

        # 1+2. Optional Wave-148D Option 2C single-kernel Event-GRU + Bit-Packed Stem fusion
        #      (0 GB eg_40 HBM round-trip; auto-enabled at B==512 where sort_lens is a no-op,
        #       or at all B%512==0 when HYDRA3_FUSE_GRU_STEM=1).
        use_interpret = bool(ops.get("_interpret", False))
        fuse_eg_env = os.environ.get("HYDRA3_FUSE_GRU_STEM", "auto").strip().lower()
        use_fused_eg_stem = False
        if (
            use_stem_pack_3g_packed
            and (event_gru_stem_packed is not None)
            and cfg.enable_event_gru
            and (events_u32 is not None)
            and (event_lens is not None)
            and (tok_tile_packed is not None)
            and (tok_meta_packed is not None)
            and (fuse_eg_env not in ("0", "false", "no", "off"))
        ):
            b_pk = int(tok_tile_packed.shape[0])
            want_fuse_b = (fuse_eg_env in ("1", "true", "yes", "on")) or (
                fuse_eg_env == "auto" and b_pk == 512
            )
            if want_fuse_b:
                from .kernels.event_gru_stem_packed_vmem import supports_event_gru_stem_packed

                k_priv_in = int(tok_priv.shape[-1]) if tok_priv is not None else 0
                has_ext_in = (tok_ext is not None) and ("stem.w_ext" in params)
                use_fused_eg_stem = supports_event_gru_stem_packed(
                    B=b_pk,
                    W=int(cfg.width),
                    t_total=int(events_u32.shape[1]),
                    k_pub=int(params["stem.w"].shape[1]) - k_priv_in,
                    has_priv=(tok_priv is not None),
                    k_priv=k_priv_in,
                    has_ext=has_ext_in,
                    k_ext=int(tok_ext.shape[-1]) if has_ext_in and tok_ext is not None else 0,
                    retro_residual=bool(cfg.retro_event_residual),
                    fp32_matmul=bool(gru_fp32_matmul),
                )

        if use_fused_eg_stem:
            assert (
                event_gru_stem_packed is not None
                and events_u32 is not None
                and event_lens is not None
                and tok_tile_packed is not None
                and tok_meta_packed is not None
            )
            want_res = bool(cfg.retro_event_residual)
            want_retro = bool(cfg.retro_event_pool) and (not want_res)
            eg_stem_kw: dict[str, Any] = {
                "tokens_priv_extra_bf16": tok_priv,
                "tokens_ext_bf16": tok_ext,
                "s3_zero_suited_green": bool(cfg.enable_s3_equiv),
                "fp32_matmul": bool(gru_fp32_matmul),
                "retro_event_pool": want_retro,
                "retro_residual": want_res,
            }
            if _fn_accepts_kwarg(event_gru_stem_packed, "interpret") and (
                "interpret" not in getattr(event_gru_stem_packed, "keywords", {})
            ):
                eg_stem_kw["interpret"] = use_interpret
            r0_sb, n_sb, orig_B = event_gru_stem_packed(
                params,
                cfg,
                events_u32,
                event_lens,
                tok_tile_packed,
                tok_meta_packed,
                **eg_stem_kw,
            )
        else:
            # 1. Event-GRU directly in [B_pad, 40, W] (ZERO 40->39 slice in Fwd, ZERO 39->40 pad in Bwd!)
            eg_40 = None
            if cfg.enable_event_gru and events_u32 is not None and event_lens is not None:
                want_res = bool(cfg.retro_event_residual)
                want_retro = bool(cfg.retro_event_pool) and (not want_res)
                eg_args: tuple[Any, ...] = (
                    events_u32,
                    event_lens,
                    params["event_gru.emb_table"],
                    params["event_gru.dw1_w"],
                    params["event_gru.dw1_b"],
                    params["event_gru.dw2_w"],
                    params["event_gru.dw2_b"],
                    params["event_gru.gru_wx"],
                    params["event_gru.gru_wh"],
                    params["event_gru.gru_bx"],
                    params["event_gru.gru_bh"],
                    params["event_gru.w_out_proj"],
                )
                if want_res:
                    eg_args = (
                        *eg_args,
                        params["event_gru.retro_alpha"],
                        params["event_gru.w_censor"],
                    )
                eg_op_40 = (
                    None
                    if gru_fp32_matmul
                    else _select_event_gru_fused_40_op(
                        ops, want_retro=want_retro, want_retro_residual=want_res
                    )
                )
                if eg_op_40 is not None:
                    eg_40 = eg_op_40(*eg_args)
                else:
                    from .kernels.event_gru_vmem import event_gru_fused_vmem

                    eg_40 = event_gru_fused_vmem(
                        params,
                        events_u32,
                        event_lens,
                        fp32_matmul=gru_fp32_matmul,
                        interpret=bool(ops.get("_interpret", False)),
                        return_padded_40=True,
                        retro_event_pool=want_retro,
                        retro_residual=want_res,
                    )

            # 2. Fused Stem + 3-Game Pack -> r0_sb [n_sb, 128, W]
            #    When BoardMix is enabled, bypass stem_pack_3g and use XLA stem + pack_games_3.
            if use_stem_pack_3g_packed:
                assert (
                    stem_pack_3g_packed is not None
                    and tok_tile_packed is not None
                    and tok_meta_packed is not None
                )
                stem_kw: dict[str, Any] = {
                    "tokens_priv_extra_bf16": tok_priv,
                    "s3_zero_suited_green": bool(cfg.enable_s3_equiv),
                }
                if tok_ext is not None and _fn_accepts_kwarg(
                    stem_pack_3g_packed, "tokens_ext_bf16"
                ):
                    stem_kw["tokens_ext_bf16"] = tok_ext
                if _fn_accepts_kwarg(stem_pack_3g_packed, "interpret") and (
                    "interpret" not in getattr(stem_pack_3g_packed, "keywords", {})
                ):
                    stem_kw["interpret"] = use_interpret
                r0_sb, n_sb, orig_B = stem_pack_3g_packed(
                    params,
                    cfg,
                    tok_tile_packed,
                    tok_meta_packed,
                    eg_40,
                    **stem_kw,
                )
            elif use_stem_pack_3g:
                assert stem_pack_3g is not None and tok_pub is not None
                stem_kw = {"tokens_priv_extra_bf16": tok_priv}
                if tok_ext is not None and _fn_accepts_kwarg(stem_pack_3g, "tokens_ext_bf16"):
                    stem_kw["tokens_ext_bf16"] = tok_ext
                if _fn_accepts_kwarg(stem_pack_3g, "interpret") and (
                    "interpret" not in getattr(stem_pack_3g, "keywords", {})
                ):
                    stem_kw["interpret"] = use_interpret
                r0_sb, n_sb, orig_B = stem_pack_3g(
                    params,
                    cfg,
                    tok_pub,
                    eg_40,
                    **stem_kw,
                )
            else:
                assert tok_pub is not None
                orig_B = tok_pub.shape[0]
                eg_39 = eg_40[:orig_B, :SEQ_LEN, :] if eg_40 is not None else None
                res_0 = _compute_stem_r0(
                    params,
                    cfg,
                    tok_pub,
                    eg_39,
                    tokens_priv_extra_bf16=tok_priv,
                    tokens_ext_bf16=tok_ext,
                )
                align_sb = 8 if orig_B >= 24 else (4 if orig_B >= 12 else 2)
                pack_fn = ops.get("pack_games_3")
                if pack_fn is None:
                    from .kernels.attn_s39_packed import pack_games_3_3d

                    pack_fn = pack_games_3_3d
                r0_sb, n_sb, orig_B = pack_fn(res_0, align_sb)

        # 3. Backbone staying natively in [n_sb, 128, W] (ZERO pack/unpack!)
        use_fused_rollout_vh = (
            os.environ.get("HYDRA3_FUSE_ROLLOUT_VH", "1") != "0"
            and bool(skip_encoded_output)
            and (not cfg.enable_attn_res)
            and cfg.depth in (4, 6)
            and cfg.rec_loops == 1
            and rollout_mega is not None
            and hasattr(rollout_mega, "run_prestacked_sb_with_value_head")
            and (not skip_value_head)
            and skip_belief_heads
            and (not cfg.uses_critic_perm24)
            and (not cfg.uses_critic_assign4x4)
            and (desc_bk is None)
            and (desc_u32 is None)
            and (desc_i8 is None)
            and (chosen_desc_i8 is None)
            and (eff_tap_stage is None)
            and ("critic.pma_seeds" in params)
            and ("critic.w_rank4" in params)
            and ("critic.w_hlgauss" in params)
        )
        if use_fused_rollout_vh:
            assert rollout_mega is not None
            sw_r = params.get("_stacked_rollout_w") if isinstance(params, dict) else None
            if sw_r is None:
                sw_r = rollout_mega.pack_weights(params, cfg)
            vh_w = params.get("_stacked_vh_w") if isinstance(params, dict) else None
            if vh_w is None:
                vh_w = rollout_mega.pack_value_head_weights(params, cfg)
            rank4_vh, hlgauss_vh = rollout_mega.run_prestacked_sb_with_value_head(
                sw_r, vh_w, cfg, r0_sb, orig_B
            )
            return ModelOutputs(
                encoded=jnp.empty((0,), dtype=jnp.bfloat16),
                action_logits=None,
                q_rank4_logits=None,
                regret_logits=None,
                rank4_logits=rank4_vh,
                hlgauss_logits=hlgauss_vh,
                b1_logits=None,
                b1_probs=None,
                b2_wait_logits=None,
                b2_danger_logits=None,
                q_opp_rank4_logits=None,
                actor_q_pub_rank4_logits=None,
                loop_tap=None,
                perm24_logits=None,
                assign4x4_logits=None,
            )

        tap_sb: jax.Array | None = None
        if rollout_mega is not None and hasattr(rollout_mega, "run_prestacked_sb"):
            sw_r = params.get("_stacked_rollout_w") if isinstance(params, dict) else None
            if sw_r is None:
                sw_r = rollout_mega.pack_weights(params, cfg)
            if eff_tap_stage is not None:
                enc_sb, tap_tuple = rollout_mega.run_prestacked_sb(
                    sw_r, cfg, r0_sb, tap_stages=(eff_tap_stage,)
                )
                tap_sb = tap_tuple[0]
            else:
                enc_sb = rollout_mega.run_prestacked_sb(sw_r, cfg, r0_sb)
        else:
            assert backbone_vert is not None and hasattr(backbone_vert, "prestacked_sb")
            sw_b = params.get("_stacked_backbone_w") if isinstance(params, dict) else None
            if sw_b is None:
                if _fn_accepts_kwarg(backbone_vert.stack_weights, "cfg"):
                    sw_b = backbone_vert.stack_weights(params, cfg=cfg)
                else:
                    sw_b = backbone_vert.stack_weights(params)
            if eff_tap_stage is not None:
                bvt_sb_kw: dict[str, Any] = {"tap_stage": eff_tap_stage}
                if _fn_accepts_kwarg(backbone_vert.prestacked_sb, "stop_grad_tap_tail"):
                    bvt_sb_kw["stop_grad_tap_tail"] = bool(stop_grad_tap_tail)
                enc_sb, tap_sb = backbone_vert.prestacked_sb(sw_b, cfg, r0_sb, **bvt_sb_kw)
            else:
                enc_sb = backbone_vert.prestacked_sb(sw_b, cfg, r0_sb)

        enc_b39_cache: jax.Array | None = None

        def _get_enc_b39() -> jax.Array:
            nonlocal enc_b39_cache
            if enc_b39_cache is None:
                unpack_fn = ops.get("unpack_games_3")
                if unpack_fn is not None:
                    enc_b39_cache = unpack_fn(enc_sb, n_sb, orig_B)
                else:
                    enc_b39_cache = enc_sb[:, : 3 * SEQ_LEN, :].reshape(
                        n_sb * 3, SEQ_LEN, enc_sb.shape[-1]
                    )[:orig_B]
            return enc_b39_cache

        # 4. Zero-copy enc_sb EditScorer (ZERO [B, 39, W] materialization!)
        want_q_opp = _has_qboost_4seat_head(params, cfg)
        want_actor_q_pub = bool(
            (not cfg.is_priv_qcritic)
            and ("scorer.w_q_pub_rank4" in params)
            and (not skip_q_pub_head)
        )
        u4_per_sample = (u4 is not None) and (u4.ndim > 1)
        u4_kern = None if u4_per_sample else u4
        action_logits = None
        q_rank4_logits = None
        actor_q_pub_rank4_logits: jax.Array | None = None
        regret_logits = None
        q_opp_rank4_logits: jax.Array | None = None
        if cfg.uses_per_tile_readout:
            action_logits = _per_tile_readout_dispatch(
                params,
                cfg,
                enc_sb,
                is_sb=True,
                orig_b=orig_B,
                chosen_desc_i8=chosen_desc_i8,
                desc_bk=desc_bk,
                desc_u32=desc_u32,
                desc_i8=desc_i8,
                cand_game_id=cand_game_id,
                cand_offsets=cand_offsets,
                legal_counts=legal_counts,
                return_dense_bk=return_dense_bk,
                cand_readout_idx=cand_readout_idx,
            )
        elif chosen_desc_i8 is not None:
            chosen_fn = ops.get("edit_scorer_chosen")
            chosen_supports_v73 = (chosen_fn is not None) and _fn_accepts_kwarg(
                chosen_fn, "chosen_cand_feat_bf16"
            )
            chosen_supports_q_pub = (chosen_fn is not None) and _fn_accepts_kwarg(
                chosen_fn, "skip_q_pub_head"
            )
            use_chosen_kernel = (
                (chosen_fn is not None)
                and ((not (has_v73_scorer or ch_cf_bf is not None)) or chosen_supports_v73)
                and ((not want_actor_q_pub) or chosen_supports_q_pub)
            )
            use_cand_direct_ch = (
                (not cfg.is_priv_qcritic)
                and ("scorer.w_cand_direct" in params)
                and (ch_cf_bf is not None)
            )
            cfg_ch = dataclasses.replace(cfg, logit_softcap=0.0) if use_cand_direct_ch else cfg
            if (
                use_chosen_kernel
                and chosen_fn is not None
                and _fn_accepts_kwarg(chosen_fn, "enc_sb")
            ):
                kw_f: dict[str, Any] = (
                    {"fix_qmse_jacobian": fix_qmse_jacobian}
                    if _fn_accepts_kwarg(chosen_fn, "fix_qmse_jacobian")
                    else {}
                )
                if chosen_supports_v73 and ch_cf_bf is not None:
                    kw_f["chosen_cand_feat_bf16"] = ch_cf_bf
                if chosen_supports_q_pub:
                    kw_f["skip_q_pub_head"] = skip_q_pub_head
                action_logits, q4_ch_out, regret_logits = chosen_fn(
                    params,
                    cfg_ch,
                    None,
                    chosen_desc_i8,
                    u4=u4_kern,
                    emit_regret_head=emit_regret_head,
                    enc_sb=enc_sb,
                    orig_B=orig_B,
                    **kw_f,
                )
            elif use_chosen_kernel and chosen_fn is not None:
                kw_f = (
                    {"fix_qmse_jacobian": fix_qmse_jacobian}
                    if _fn_accepts_kwarg(chosen_fn, "fix_qmse_jacobian")
                    else {}
                )
                if chosen_supports_v73 and ch_cf_bf is not None:
                    kw_f["chosen_cand_feat_bf16"] = ch_cf_bf
                if chosen_supports_q_pub:
                    kw_f["skip_q_pub_head"] = skip_q_pub_head
                action_logits, q4_ch_out, regret_logits = chosen_fn(
                    params,
                    cfg_ch,
                    _get_enc_b39(),
                    chosen_desc_i8,
                    u4=u4_kern,
                    emit_regret_head=emit_regret_head,
                    **kw_f,
                )
            else:
                use_cand_direct_ch = False
                action_logits, q4_ch_out, regret_logits = edit_scorer_chosen_forward(
                    params,
                    cfg,
                    _get_enc_b39(),
                    chosen_desc_i8,
                    chosen_cand_feat_bf16=ch_cf_bf,
                    u4=u4,
                    emit_regret_head=emit_regret_head,
                    fix_qmse_jacobian=fix_qmse_jacobian,
                    skip_q_pub_head=skip_q_pub_head,
                )
            if cfg.is_priv_qcritic:
                q_rank4_logits = q4_ch_out
            else:
                actor_q_pub_rank4_logits = q4_ch_out
            if (
                cfg.is_priv_qcritic
                and u4_per_sample
                and (u4 is not None)
                and (q_rank4_logits is not None)
            ):
                action_logits = _reprice_q_rank4_from_logits(
                    q_rank4_logits, u4, fix_qmse_jacobian=fix_qmse_jacobian
                )
            if use_cand_direct_ch and action_logits is not None and ch_cf_bf is not None:
                raw_ch = action_logits + _cand_direct_delta(
                    params, chosen_desc_i8[:, 1].astype(jnp.int32), ch_cf_bf
                )
                cap_ch = float(cfg.logit_softcap)
                action_logits = cap_ch * jnp.tanh(raw_ch / cap_ch) if cap_ch > 0.0 else raw_ch
        elif (
            desc_u32 is not None
            or desc_bk is not None
            or (desc_i8 is not None and cand_game_id is not None)
        ):
            all_k_fn = ops.get("edit_scorer_all_k")
            all_k_supports_v73 = (all_k_fn is not None) and _fn_accepts_kwarg(
                all_k_fn, "cand_feat_bf16"
            )
            all_k_supports_qb4 = (all_k_fn is not None) and _fn_accepts_kwarg(
                all_k_fn, "return_q_opp_rank4"
            )
            all_k_supports_q_pub = (all_k_fn is not None) and _fn_accepts_kwarg(
                all_k_fn, "skip_q_pub_head"
            )
            all_k_supports_u32 = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "desc_u32")
            use_all_k_kernel = (
                (all_k_fn is not None)
                and ((not (has_v73_scorer or cf_bf is not None)) or all_k_supports_v73)
                and ((not want_q_opp) or all_k_supports_qb4)
                and ((not want_actor_q_pub) or all_k_supports_q_pub)
            )
            use_cand_direct_vmem = (
                (not cfg.is_priv_qcritic)
                and ("scorer.w_cand_direct" in params)
                and (cf_bf is not None)
            )
            cfg_all_k = dataclasses.replace(cfg, logit_softcap=0.0) if use_cand_direct_vmem else cfg
            used_all_k_vmem = False
            q4_ak_out: jax.Array | None = None
            if use_all_k_kernel and all_k_fn is not None and _fn_accepts_kwarg(all_k_fn, "enc_sb"):
                used_all_k_vmem = True
                kw_f = (
                    {"fix_qmse_jacobian": fix_qmse_jacobian}
                    if _fn_accepts_kwarg(all_k_fn, "fix_qmse_jacobian")
                    else {}
                )
                if all_k_supports_v73 and cf_bf is not None:
                    kw_f["cand_feat_bf16"] = cf_bf
                if all_k_supports_q_pub:
                    kw_f["skip_q_pub_head"] = skip_q_pub_head
                if desc_u32 is not None and all_k_supports_u32:
                    kw_f["desc_u32"] = desc_u32
                    desc_bk_arg = desc_bk
                else:
                    desc_bk_arg = (
                        _unpack_desc_u32_to_bk(desc_u32) if desc_u32 is not None else desc_bk
                    )
                if want_q_opp:
                    action_logits, q4_ak_out, regret_logits, q_opp_rank4_logits = all_k_fn(
                        params,
                        cfg_all_k,
                        None,
                        desc_i8,
                        cand_game_id,
                        desc_bk=desc_bk_arg,
                        cand_offsets=cand_offsets,
                        legal_counts=legal_counts,
                        return_dense_bk=return_dense_bk,
                        u4=u4_kern,
                        emit_regret_head=emit_regret_head,
                        return_q_opp_rank4=True,
                        enc_sb=enc_sb,
                        orig_B=orig_B,
                        **kw_f,
                    )
                else:
                    action_logits, q4_ak_out, regret_logits = all_k_fn(
                        params,
                        cfg_all_k,
                        None,
                        desc_i8,
                        cand_game_id,
                        desc_bk=desc_bk_arg,
                        cand_offsets=cand_offsets,
                        legal_counts=legal_counts,
                        return_dense_bk=return_dense_bk,
                        u4=u4_kern,
                        emit_regret_head=emit_regret_head,
                        enc_sb=enc_sb,
                        orig_B=orig_B,
                        **kw_f,
                    )
            elif (
                use_all_k_kernel
                and all_k_fn is not None
                and (
                    _fn_accepts_kwarg(all_k_fn, "desc_bk")
                    or (all_k_supports_u32 and desc_u32 is not None)
                )
            ):
                used_all_k_vmem = True
                kw_f = (
                    {"fix_qmse_jacobian": fix_qmse_jacobian}
                    if _fn_accepts_kwarg(all_k_fn, "fix_qmse_jacobian")
                    else {}
                )
                if all_k_supports_v73 and cf_bf is not None:
                    kw_f["cand_feat_bf16"] = cf_bf
                if all_k_supports_q_pub:
                    kw_f["skip_q_pub_head"] = skip_q_pub_head
                if desc_u32 is not None and all_k_supports_u32:
                    kw_f["desc_u32"] = desc_u32
                    desc_bk_arg = desc_bk
                else:
                    desc_bk_arg = (
                        _unpack_desc_u32_to_bk(desc_u32) if desc_u32 is not None else desc_bk
                    )
                if _fn_accepts_kwarg(all_k_fn, "desc_bk"):
                    kw_f["desc_bk"] = desc_bk_arg
                if want_q_opp:
                    action_logits, q4_ak_out, regret_logits, q_opp_rank4_logits = all_k_fn(
                        params,
                        cfg_all_k,
                        _get_enc_b39(),
                        desc_i8,
                        cand_game_id,
                        cand_offsets=cand_offsets,
                        legal_counts=legal_counts,
                        return_dense_bk=return_dense_bk,
                        u4=u4_kern,
                        emit_regret_head=emit_regret_head,
                        return_q_opp_rank4=True,
                        **kw_f,
                    )
                else:
                    action_logits, q4_ak_out, regret_logits = all_k_fn(
                        params,
                        cfg_all_k,
                        _get_enc_b39(),
                        desc_i8,
                        cand_game_id,
                        cand_offsets=cand_offsets,
                        legal_counts=legal_counts,
                        return_dense_bk=return_dense_bk,
                        u4=u4_kern,
                        emit_regret_head=emit_regret_head,
                        **kw_f,
                    )
            else:
                desc_bk_fb = _unpack_desc_u32_to_bk(desc_u32) if desc_u32 is not None else desc_bk
                if want_q_opp:
                    action_logits, q4_ak_out, regret_logits, q_opp_rank4_logits = (
                        edit_scorer_forward(
                            params,
                            cfg,
                            _get_enc_b39(),
                            desc_i8,
                            cand_game_id,
                            desc_bk=desc_bk_fb,
                            cand_feat_bf16=cf_bf,
                            cand_offsets=cand_offsets,
                            legal_counts=legal_counts,
                            return_dense_bk=return_dense_bk,
                            u4=u4,
                            emit_regret_head=emit_regret_head,
                            fix_qmse_jacobian=fix_qmse_jacobian,
                            return_q_opp_rank4=True,
                            skip_q_pub_head=skip_q_pub_head,
                            custom_gather_fn=ops.get("edit_scorer_gather"),
                        )
                    )
                else:
                    action_logits, q4_ak_out, regret_logits = edit_scorer_forward(
                        params,
                        cfg,
                        _get_enc_b39(),
                        desc_i8,
                        cand_game_id,
                        desc_bk=desc_bk_fb,
                        cand_feat_bf16=cf_bf,
                        cand_offsets=cand_offsets,
                        legal_counts=legal_counts,
                        return_dense_bk=return_dense_bk,
                        u4=u4,
                        emit_regret_head=emit_regret_head,
                        fix_qmse_jacobian=fix_qmse_jacobian,
                        skip_q_pub_head=skip_q_pub_head,
                        custom_gather_fn=ops.get("edit_scorer_gather"),
                    )
            if cfg.is_priv_qcritic:
                q_rank4_logits = q4_ak_out
            else:
                actor_q_pub_rank4_logits = q4_ak_out
            if (
                cfg.is_priv_qcritic
                and used_all_k_vmem
                and u4_per_sample
                and (u4 is not None)
                and (q_rank4_logits is not None)
            ):
                action_logits = _reprice_q_rank4_from_logits(
                    q_rank4_logits,
                    u4,
                    fix_qmse_jacobian=fix_qmse_jacobian,
                    cand_game_id=cand_game_id,
                    legal_counts=legal_counts,
                    batch_size=orig_B,
                )
            if used_all_k_vmem and use_cand_direct_vmem and (action_logits is not None):
                assert cf_bf is not None
                action_logits = _apply_cand_direct_post_vmem(
                    params,
                    cfg,
                    action_logits,
                    desc_bk=desc_bk,
                    desc_u32=desc_u32,
                    desc_i8=desc_i8,
                    cand_game_id=cand_game_id,
                    cand_offsets=cand_offsets,
                    legal_counts=legal_counts,
                    cand_feat_bf16=cf_bf,
                    batch_size=orig_B,
                )

        # 5. Zero-copy enc_sb ValueHead (XLA batched PMA-4 + single-dot K=16 VJP; beats Pallas on v6e!)
        rank4_logits = None
        hlgauss_logits = None
        perm24_logits = None
        assign4x4_logits = None
        if not skip_value_head:
            rank4_logits, hlgauss_logits, perm24_logits, assign4x4_logits = value_head_forward_sb(
                params,
                cfg,
                enc_sb,
                orig_B,
                use_pallas=False,
                return_perm24=True,
                return_assign4x4=True,
            )

        # 6. Zero-copy enc_sb BeliefHeads (single-HBM-read Pallas VMEM kernel; avoids +25.8 ms/gen XLA layout thrash!)
        b1_logits = None
        b1_probs = None
        b2_wait_logits = None
        b2_danger_logits = None
        run_belief_heads = (not cfg.is_priv_qcritic) and (not skip_belief_heads)
        if run_belief_heads:
            b1_logits, b1_probs, b2_wait_logits, b2_danger_logits = belief_heads_forward_sb(
                params,
                enc_sb,
                orig_B,
                cfg,
                cd1_row_sums=cd1_row_sums,
                cd1_col_sums=cd1_col_sums,
                use_pallas=True,
                interpret=use_interpret,
            )

        loop_tap_out: jax.Array | None = tap_sb
        if tap_sb is not None and enc_b39_cache is not None:
            unpack_fn = ops.get("unpack_games_3")
            if unpack_fn is not None:
                loop_tap_out = unpack_fn(tap_sb, n_sb, orig_B)
            else:
                loop_tap_out = tap_sb[:, : 3 * SEQ_LEN, :].reshape(
                    n_sb * 3, SEQ_LEN, tap_sb.shape[-1]
                )[:orig_B]

        return ModelOutputs(
            encoded=enc_b39_cache if enc_b39_cache is not None else enc_sb,
            action_logits=action_logits,
            q_rank4_logits=q_rank4_logits,
            regret_logits=regret_logits,
            rank4_logits=rank4_logits,
            hlgauss_logits=hlgauss_logits,
            b1_logits=b1_logits,
            b1_probs=b1_probs,
            b2_wait_logits=b2_wait_logits,
            b2_danger_logits=b2_danger_logits,
            q_opp_rank4_logits=q_opp_rank4_logits,
            actor_q_pub_rank4_logits=actor_q_pub_rank4_logits,
            loop_tap=loop_tap_out,
            perm24_logits=perm24_logits,
            assign4x4_logits=assign4x4_logits,
        )

    loop_tap_ref: jax.Array | None = None
    if eff_tap_stage is not None:
        encoded, loop_tap_ref = backbone_forward(
            params,
            cfg,
            tokens_bf16,
            events_u32=events_u32,
            event_lens=event_lens,
            tokens_packed=tokens_packed,
            tokens_priv_extra_bf16=tokens_priv_extra_bf16,
            tokens_ext_bf16=tokens_ext_bf16,
            gru_fp32_matmul=gru_fp32_matmul,
            kernel_ops=kernel_ops,
            tap_stage=eff_tap_stage,
            stop_grad_tap_tail=stop_grad_tap_tail,
        )
    else:
        encoded = backbone_forward(
            params,
            cfg,
            tokens_bf16,
            events_u32=events_u32,
            event_lens=event_lens,
            tokens_packed=tokens_packed,
            tokens_priv_extra_bf16=tokens_priv_extra_bf16,
            tokens_ext_bf16=tokens_ext_bf16,
            gru_fp32_matmul=gru_fp32_matmul,
            kernel_ops=kernel_ops,
        )

    ops = kernel_ops or {}
    want_q_opp = _has_qboost_4seat_head(params, cfg)
    want_actor_q_pub2 = bool(
        (not cfg.is_priv_qcritic) and ("scorer.w_q_pub_rank4" in params) and (not skip_q_pub_head)
    )
    u4_per_sample2 = (u4 is not None) and (u4.ndim > 1)
    u4_kern2 = None if u4_per_sample2 else u4
    action_logits = None
    q_rank4_logits = None
    actor_q_pub_rank4_logits = None
    regret_logits = None
    q_opp_rank4_logits = None
    if cfg.uses_per_tile_readout:
        action_logits = _per_tile_readout_dispatch(
            params,
            cfg,
            encoded,
            is_sb=False,
            orig_b=int(encoded.shape[0]),
            chosen_desc_i8=chosen_desc_i8,
            desc_bk=desc_bk,
            desc_u32=desc_u32,
            desc_i8=desc_i8,
            cand_game_id=cand_game_id,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            return_dense_bk=return_dense_bk,
            cand_readout_idx=cand_readout_idx,
        )
    elif chosen_desc_i8 is not None:
        chosen_fn = ops.get("edit_scorer_chosen")
        chosen_supports_v73 = (chosen_fn is not None) and _fn_accepts_kwarg(
            chosen_fn, "chosen_cand_feat_bf16"
        )
        chosen_supports_q_pub2 = (chosen_fn is not None) and _fn_accepts_kwarg(
            chosen_fn, "skip_q_pub_head"
        )
        use_chosen_kernel = (
            (chosen_fn is not None)
            and ((not (has_v73_scorer or chosen_cand_feat_bf16 is not None)) or chosen_supports_v73)
            and ((not want_actor_q_pub2) or chosen_supports_q_pub2)
        )
        use_cand_direct_ch2 = (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_cand_direct" in params)
            and (chosen_cand_feat_bf16 is not None)
        )
        cfg_ch2 = dataclasses.replace(cfg, logit_softcap=0.0) if use_cand_direct_ch2 else cfg
        if use_chosen_kernel and chosen_fn is not None:
            kw_f = (
                {"fix_qmse_jacobian": fix_qmse_jacobian}
                if _fn_accepts_kwarg(chosen_fn, "fix_qmse_jacobian")
                else {}
            )
            if chosen_supports_v73 and chosen_cand_feat_bf16 is not None:
                kw_f["chosen_cand_feat_bf16"] = chosen_cand_feat_bf16
            if chosen_supports_q_pub2:
                kw_f["skip_q_pub_head"] = skip_q_pub_head
            action_logits, q4_ch2_out, regret_logits = chosen_fn(
                params,
                cfg_ch2,
                encoded,
                chosen_desc_i8,
                u4=u4_kern2,
                emit_regret_head=emit_regret_head,
                **kw_f,
            )
            if cfg.is_priv_qcritic:
                q_rank4_logits = q4_ch2_out
            else:
                actor_q_pub_rank4_logits = q4_ch2_out
            if (
                cfg.is_priv_qcritic
                and u4_per_sample2
                and (u4 is not None)
                and (q_rank4_logits is not None)
            ):
                action_logits = _reprice_q_rank4_from_logits(
                    q_rank4_logits, u4, fix_qmse_jacobian=fix_qmse_jacobian
                )
            if (
                use_cand_direct_ch2
                and action_logits is not None
                and chosen_cand_feat_bf16 is not None
            ):
                raw_ch2 = action_logits + _cand_direct_delta(
                    params, chosen_desc_i8[:, 1].astype(jnp.int32), chosen_cand_feat_bf16
                )
                cap_ch2 = float(cfg.logit_softcap)
                action_logits = cap_ch2 * jnp.tanh(raw_ch2 / cap_ch2) if cap_ch2 > 0.0 else raw_ch2
        else:
            action_logits, q4_ch2_out, regret_logits = edit_scorer_chosen_forward(
                params,
                cfg,
                encoded,
                chosen_desc_i8,
                chosen_cand_feat_bf16=chosen_cand_feat_bf16,
                u4=u4,
                emit_regret_head=emit_regret_head,
                fix_qmse_jacobian=fix_qmse_jacobian,
                skip_q_pub_head=skip_q_pub_head,
            )
            if cfg.is_priv_qcritic:
                q_rank4_logits = q4_ch2_out
            else:
                actor_q_pub_rank4_logits = q4_ch2_out
    elif (
        desc_u32 is not None
        or desc_bk is not None
        or (desc_i8 is not None and cand_game_id is not None)
    ):
        all_k_fn = ops.get("edit_scorer_all_k")
        all_k_supports_v73 = (all_k_fn is not None) and _fn_accepts_kwarg(
            all_k_fn, "cand_feat_bf16"
        )
        all_k_supports_qb4 = (all_k_fn is not None) and _fn_accepts_kwarg(
            all_k_fn, "return_q_opp_rank4"
        )
        all_k_supports_q_pub2 = (all_k_fn is not None) and _fn_accepts_kwarg(
            all_k_fn, "skip_q_pub_head"
        )
        all_k_supports_u32 = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "desc_u32")
        use_all_k_kernel = (
            (all_k_fn is not None)
            and ((not (has_v73_scorer or cand_feat_bf16 is not None)) or all_k_supports_v73)
            and ((not want_q_opp) or all_k_supports_qb4)
            and ((not want_actor_q_pub2) or all_k_supports_q_pub2)
        )
        use_cand_direct_vmem = (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_cand_direct" in params)
            and (cand_feat_bf16 is not None)
        )
        cfg_all_k = dataclasses.replace(cfg, logit_softcap=0.0) if use_cand_direct_vmem else cfg
        used_all_k_vmem = False
        q4_ak2_out: jax.Array | None = None
        if use_all_k_kernel and all_k_fn is not None:
            accepts_desc_bk = _fn_accepts_kwarg(all_k_fn, "desc_bk")
            kw_f = (
                {"fix_qmse_jacobian": fix_qmse_jacobian}
                if _fn_accepts_kwarg(all_k_fn, "fix_qmse_jacobian")
                else {}
            )
            if all_k_supports_v73 and cand_feat_bf16 is not None:
                kw_f["cand_feat_bf16"] = cand_feat_bf16
            if all_k_supports_q_pub2:
                kw_f["skip_q_pub_head"] = skip_q_pub_head
            if accepts_desc_bk or (all_k_supports_u32 and desc_u32 is not None):
                used_all_k_vmem = True
                if desc_u32 is not None and all_k_supports_u32:
                    kw_f["desc_u32"] = desc_u32
                    desc_bk_arg = desc_bk
                else:
                    desc_bk_arg = (
                        _unpack_desc_u32_to_bk(desc_u32) if desc_u32 is not None else desc_bk
                    )
                if accepts_desc_bk:
                    kw_f["desc_bk"] = desc_bk_arg
                if want_q_opp:
                    action_logits, q4_ak2_out, regret_logits, q_opp_rank4_logits = all_k_fn(
                        params,
                        cfg_all_k,
                        encoded,
                        desc_i8,
                        cand_game_id,
                        cand_offsets=cand_offsets,
                        legal_counts=legal_counts,
                        return_dense_bk=return_dense_bk,
                        u4=u4_kern2,
                        emit_regret_head=emit_regret_head,
                        return_q_opp_rank4=True,
                        **kw_f,
                    )
                else:
                    action_logits, q4_ak2_out, regret_logits = all_k_fn(
                        params,
                        cfg_all_k,
                        encoded,
                        desc_i8,
                        cand_game_id,
                        cand_offsets=cand_offsets,
                        legal_counts=legal_counts,
                        return_dense_bk=return_dense_bk,
                        u4=u4_kern2,
                        emit_regret_head=emit_regret_head,
                        **kw_f,
                    )
            elif desc_i8 is not None and cand_game_id is not None:
                used_all_k_vmem = True
                if want_q_opp:
                    action_logits, q4_ak2_out, regret_logits, q_opp_rank4_logits = all_k_fn(
                        params,
                        cfg_all_k,
                        encoded,
                        desc_i8,
                        cand_game_id,
                        cand_offsets=cand_offsets,
                        legal_counts=legal_counts,
                        return_dense_bk=return_dense_bk,
                        u4=u4_kern2,
                        emit_regret_head=emit_regret_head,
                        return_q_opp_rank4=True,
                        **kw_f,
                    )
                else:
                    action_logits, q4_ak2_out, regret_logits = all_k_fn(
                        params,
                        cfg_all_k,
                        encoded,
                        desc_i8,
                        cand_game_id,
                        cand_offsets=cand_offsets,
                        legal_counts=legal_counts,
                        return_dense_bk=return_dense_bk,
                        u4=u4_kern2,
                        emit_regret_head=emit_regret_head,
                        **kw_f,
                    )
            else:
                desc_bk_fb = _unpack_desc_u32_to_bk(desc_u32) if desc_u32 is not None else desc_bk
                if want_q_opp:
                    action_logits, q4_ak2_out, regret_logits, q_opp_rank4_logits = (
                        edit_scorer_forward(
                            params,
                            cfg,
                            encoded,
                            desc_i8,
                            cand_game_id,
                            desc_bk=desc_bk_fb,
                            cand_feat_bf16=cand_feat_bf16,
                            cand_offsets=cand_offsets,
                            legal_counts=legal_counts,
                            return_dense_bk=return_dense_bk,
                            u4=u4,
                            emit_regret_head=emit_regret_head,
                            fix_qmse_jacobian=fix_qmse_jacobian,
                            return_q_opp_rank4=True,
                            skip_q_pub_head=skip_q_pub_head,
                            custom_gather_fn=ops.get("edit_scorer_gather"),
                        )
                    )
                else:
                    action_logits, q4_ak2_out, regret_logits = edit_scorer_forward(
                        params,
                        cfg,
                        encoded,
                        desc_i8,
                        cand_game_id,
                        desc_bk=desc_bk_fb,
                        cand_feat_bf16=cand_feat_bf16,
                        cand_offsets=cand_offsets,
                        legal_counts=legal_counts,
                        return_dense_bk=return_dense_bk,
                        u4=u4,
                        emit_regret_head=emit_regret_head,
                        fix_qmse_jacobian=fix_qmse_jacobian,
                        skip_q_pub_head=skip_q_pub_head,
                        custom_gather_fn=ops.get("edit_scorer_gather"),
                    )
            if cfg.is_priv_qcritic:
                q_rank4_logits = q4_ak2_out
            else:
                actor_q_pub_rank4_logits = q4_ak2_out
            if (
                cfg.is_priv_qcritic
                and used_all_k_vmem
                and u4_per_sample2
                and (u4 is not None)
                and (q_rank4_logits is not None)
            ):
                action_logits = _reprice_q_rank4_from_logits(
                    q_rank4_logits,
                    u4,
                    fix_qmse_jacobian=fix_qmse_jacobian,
                    cand_game_id=cand_game_id,
                    legal_counts=legal_counts,
                    batch_size=encoded.shape[0],
                )
            if used_all_k_vmem and use_cand_direct_vmem and (action_logits is not None):
                assert cand_feat_bf16 is not None
                action_logits = _apply_cand_direct_post_vmem(
                    params,
                    cfg,
                    action_logits,
                    desc_bk=desc_bk,
                    desc_u32=desc_u32,
                    desc_i8=desc_i8,
                    cand_game_id=cand_game_id,
                    cand_offsets=cand_offsets,
                    legal_counts=legal_counts,
                    cand_feat_bf16=cand_feat_bf16,
                    batch_size=encoded.shape[0],
                )
        else:
            desc_bk_fb = _unpack_desc_u32_to_bk(desc_u32) if desc_u32 is not None else desc_bk
            if want_q_opp:
                action_logits, q4_ak2_out, regret_logits, q_opp_rank4_logits = edit_scorer_forward(
                    params,
                    cfg,
                    encoded,
                    desc_i8,
                    cand_game_id,
                    desc_bk=desc_bk_fb,
                    cand_feat_bf16=cand_feat_bf16,
                    cand_offsets=cand_offsets,
                    legal_counts=legal_counts,
                    return_dense_bk=return_dense_bk,
                    u4=u4,
                    emit_regret_head=emit_regret_head,
                    fix_qmse_jacobian=fix_qmse_jacobian,
                    return_q_opp_rank4=True,
                    skip_q_pub_head=skip_q_pub_head,
                    custom_gather_fn=ops.get("edit_scorer_gather"),
                )
            else:
                action_logits, q4_ak2_out, regret_logits = edit_scorer_forward(
                    params,
                    cfg,
                    encoded,
                    desc_i8,
                    cand_game_id,
                    desc_bk=desc_bk_fb,
                    cand_feat_bf16=cand_feat_bf16,
                    cand_offsets=cand_offsets,
                    legal_counts=legal_counts,
                    return_dense_bk=return_dense_bk,
                    u4=u4,
                    emit_regret_head=emit_regret_head,
                    fix_qmse_jacobian=fix_qmse_jacobian,
                    skip_q_pub_head=skip_q_pub_head,
                    custom_gather_fn=ops.get("edit_scorer_gather"),
                )
            if cfg.is_priv_qcritic:
                q_rank4_logits = q4_ak2_out
            else:
                actor_q_pub_rank4_logits = q4_ak2_out

    rank4_logits = None
    hlgauss_logits = None
    perm24_logits = None
    assign4x4_logits = None
    if not skip_value_head:
        rank4_logits, hlgauss_logits, perm24_logits, assign4x4_logits = value_head_forward(
            params, cfg, encoded, return_perm24=True, return_assign4x4=True
        )

    b1_logits = None
    b1_probs = None
    b2_wait_logits = None
    b2_danger_logits = None
    if (not cfg.is_priv_qcritic) and (not skip_belief_heads):
        b1_logits, b1_probs, b2_wait_logits, b2_danger_logits = belief_heads_forward(
            params,
            encoded,
            cd1_row_sums=cd1_row_sums,
            cd1_col_sums=cd1_col_sums,
        )

    return ModelOutputs(
        encoded=encoded,
        action_logits=action_logits,
        q_rank4_logits=q_rank4_logits,
        regret_logits=regret_logits,
        rank4_logits=rank4_logits,
        hlgauss_logits=hlgauss_logits,
        b1_logits=b1_logits,
        b1_probs=b1_probs,
        b2_wait_logits=b2_wait_logits,
        b2_danger_logits=b2_danger_logits,
        q_opp_rank4_logits=q_opp_rank4_logits,
        actor_q_pub_rank4_logits=actor_q_pub_rank4_logits,
        loop_tap=loop_tap_ref,
        perm24_logits=perm24_logits,
        assign4x4_logits=assign4x4_logits,
    )
