from __future__ import annotations

import itertools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import (
    SEQ_LEN,
    V72ModelConfig,
    build_edge_type_39x39,
    build_edge_type_39x39_directed,
)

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


def _extract_kind_from_desc_u32(desc_u32: jax.Array) -> jax.Array:
    """Extract signed action kind (byte 1) as `int32` from `[..., 4]` little-endian `uint32` descriptors."""
    d0 = desc_u32[..., 0]
    d0_u = d0 if d0.dtype == jnp.uint32 else d0.astype(jnp.uint32)
    kind_u = ((d0_u >> jnp.uint32(8)) & jnp.uint32(0xFF)).astype(jnp.int32)
    return (kind_u ^ jnp.int32(128)) - jnp.int32(128)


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


def _unpack_desc_u32_to_bk(desc_u32: jax.Array) -> jax.Array:
    """Unpack `[B, K, 4]` little-endian `uint32` descriptors to `[B, K, 16]` `int8` for pure-JAX fallback."""
    d_u = desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32)
    return lax.bitcast_convert_type(d_u, jnp.int8).reshape(d_u.shape[0], d_u.shape[1], 16)
