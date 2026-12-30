from __future__ import annotations

import math
from functools import partial
from typing import Literal, overload

import jax
import jax.numpy as jnp
from jax import lax

from ..config import SEQ_LEN, V72ModelConfig
from ..vgrp_h3grp2 import perms24_to_marginals4x4
from .stem import (
    ParamsDict,
    _bf16,
    _bmm_nn_bf16,
    _f32,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    assignment4x4_perm24_and_marginals,
)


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


def _pma4_pool_sb_primal(
    enc_sb: jax.Array, seeds: jax.Array, orig_B: int
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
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
    out = pooled_sb.reshape(n_sb * 3, 4 * W)[:orig_B, :]
    return out, (enc_bf, seeds_bf, alpha_f)


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _pma4_pool_sb_xla(enc_sb: jax.Array, seeds: jax.Array, orig_B: int) -> jax.Array:
    """Pure-JAX 3-game packed PMA-4 pooling with single-dot K=16 VJP (zero standalone d_enc_z write)."""
    return _pma4_pool_sb_primal(enc_sb, seeds, orig_B)[0]


def _pma4_pool_sb_xla_fwd(enc_sb: jax.Array, seeds: jax.Array, orig_B: int):
    out, (enc_bf, seeds_bf, alpha_f) = _pma4_pool_sb_primal(enc_sb, seeds, orig_B)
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
        from ..kernels.attn_s39_packed import pma4_sb_pool_pallas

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
