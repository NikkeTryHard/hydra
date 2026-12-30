from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..safetensors_io import ParamsDict

BNET_BLOCKS: int = 12
BNET_ZONES: int = 4
BNET_FACES37: int = 37
BNET_MAX_FACES_PER_BLOCK: int = 4
BNET_WAIT_CLASSES: int = 35  # 0..33 tile faces, 34 = not_tenpai
BNET_NOT_TENPAI: int = 34
BNET_PREFIX_DIM: int = 152  # 148 prefix counts (4x37) + 4 remaining row caps
BNET_WAIT_OH_DIM: int = 3 * BNET_WAIT_CLASSES  # 105
BNET_CTX_DIM: int = BNET_PREFIX_DIM + BNET_WAIT_OH_DIM  # 257
BNET_INV_MAX_REM: float = 1.0 / 84.0
BNET_MAX_REM: int = 136
BNET_MAX_COMPS: int = 35  # C(4 + 3, 3) = 35 count compositions for copies <= 4
BNET_TOTAL_COMPS: int = 70  # 1 + 4 + 10 + 20 + 35 total valid compositions for copies in 0..4

# Exact 12 Suit-Rank Blocks matching v72_bnet.cu:58-87.
BLOCK_STARTS: tuple[int, ...] = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 31, 34)
BLOCK_LENS: tuple[int, ...] = (3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3)
FACE37_TO_TOK34: tuple[int, ...] = tuple(range(34)) + (4, 13, 22)


def _build_static_tables() -> tuple[np.ndarray, ...]:
    blk_face_ids = np.zeros((BNET_BLOCKS, BNET_MAX_FACES_PER_BLOCK), dtype=np.int32)
    blk_slot_valid = np.zeros((BNET_BLOCKS, BNET_MAX_FACES_PER_BLOCK), dtype=np.bool_)
    face_to_blk = np.zeros((BNET_FACES37,), dtype=np.int32)
    face_to_slot = np.zeros((BNET_FACES37,), dtype=np.int32)
    for b_idx, (f0, fl) in enumerate(zip(BLOCK_STARTS, BLOCK_LENS)):
        for i in range(BNET_MAX_FACES_PER_BLOCK):
            if i < fl:
                f = f0 + i
                blk_face_ids[b_idx, i] = f
                blk_slot_valid[b_idx, i] = True
                face_to_blk[f] = b_idx
                face_to_slot[f] = i
            else:
                blk_face_ids[b_idx, i] = f0 + fl - 1

    comp_table = np.zeros((5, BNET_MAX_COMPS, BNET_ZONES), dtype=np.int32)
    comp_valid = np.zeros((5, BNET_MAX_COMPS), dtype=np.bool_)
    comp_idx_lut = np.zeros((5, 5, 5, 5), dtype=np.int32)
    for total in range(5):
        idx = 0
        for c0 in range(total + 1):
            for c1 in range(total - c0 + 1):
                for c2 in range(total - c0 - c1 + 1):
                    c3 = total - c0 - c1 - c2
                    comp_table[total, idx] = (c0, c1, c2, c3)
                    comp_valid[total, idx] = True
                    comp_idx_lut[c0, c1, c2, c3] = idx
                    idx += 1

    log_comb = np.full((BNET_MAX_REM + 1, 5), -1.0e30, dtype=np.float32)
    for r in range(BNET_MAX_REM + 1):
        for c in range(min(r, 4) + 1):
            log_comb[r, c] = float(math.log(math.comb(r, c)))

    sub14 = np.array(
        [[(m >> z) & 1 for z in range(BNET_ZONES)] for m in range(1, 15)], dtype=np.int32
    )

    # Zero-gather MXU incidence / count / Hall-subset tables for 70-comp & 5x35=175-comp layouts.
    comp70_inc_t = np.zeros((BNET_TOTAL_COMPS, BNET_ZONES * 5), dtype=np.float32)
    comp70_k_t = np.zeros((BNET_TOTAL_COMPS, BNET_ZONES), dtype=np.float32)
    comp70_total = np.zeros((BNET_TOTAL_COMPS,), dtype=np.int32)
    comp70_sub14 = np.zeros((BNET_TOTAL_COMPS, 14), dtype=np.float32)
    comp175_inc_t = np.zeros((5 * BNET_MAX_COMPS, BNET_ZONES * 5), dtype=np.float32)
    comp175_k_t = np.zeros((5 * BNET_MAX_COMPS, BNET_ZONES), dtype=np.float32)
    flat70 = 0
    for total in range(5):
        for m in range(BNET_MAX_COMPS):
            if not comp_valid[total, m]:
                continue
            ks = comp_table[total, m]
            row175 = total * BNET_MAX_COMPS + m
            for z in range(BNET_ZONES):
                kz = int(ks[z])
                comp70_inc_t[flat70, z * 5 + kz] = 1.0
                comp70_k_t[flat70, z] = float(kz)
                comp175_inc_t[row175, z * 5 + kz] = 1.0
                comp175_k_t[row175, z] = float(kz)
            comp70_total[flat70] = total
            comp70_sub14[flat70] = sub14 @ ks
            flat70 += 1
    assert flat70 == BNET_TOTAL_COMPS
    comp175_sub14_flat = (
        np.einsum("cmz,qz->cmq", comp_table, sub14)
        .astype(np.float32)
        .transpose(1, 2, 0)
        .reshape(BNET_MAX_COMPS * 14, 5)
    )
    comp_valid_t = comp_valid.T.astype(np.float32)

    return (
        blk_face_ids,
        blk_slot_valid,
        face_to_blk,
        face_to_slot,
        comp_table,
        comp_valid,
        comp_idx_lut,
        log_comb,
        sub14,
        comp70_inc_t,
        comp70_k_t,
        comp70_total,
        comp70_sub14,
        comp175_inc_t,
        comp175_k_t,
        comp175_sub14_flat,
        comp_valid_t,
    )


(
    _BLK_FACE_IDS_NP,
    _BLK_SLOT_VALID_NP,
    _FACE_TO_BLK_NP,
    _FACE_TO_SLOT_NP,
    _COMP_TABLE_NP,
    _COMP_VALID_NP,
    _COMP_IDX_LUT_NP,
    _LOG_COMB_NP,
    _SUBSET_MASK_14_NP,
    _COMP70_INC_T_NP,
    _COMP70_K_T_NP,
    _COMP70_TOTAL_NP,
    _COMP70_SUB14_NP,
    _COMP175_INC_T_NP,
    _COMP175_K_T_NP,
    _COMP175_SUB14_FLAT_NP,
    _COMP_VALID_T_NP,
) = _build_static_tables()
_FACE37_TO_TOK34_NP: np.ndarray = np.asarray(FACE37_TO_TOK34, dtype=np.int32)
_FACE37_IS_RED_NP: np.ndarray = (np.arange(BNET_FACES37, dtype=np.int32) >= 34).astype(np.int32)
_BLOCK_PREFIX_MASK_NP: np.ndarray = (
    np.arange(BNET_FACES37, dtype=np.int32)[None, :]
    < np.asarray(BLOCK_STARTS, dtype=np.int32)[:, None]
)


def _build_sb_mean_zone_15x128() -> np.ndarray:
    """Build exact `{0, 1}` `[15, 128]` matrix extracting 3 game sums + 12 zone rows from `enc_sb`."""
    mat = np.zeros((15, 128), dtype=np.float32)
    for g in range(3):
        base = g * 39
        mat[g, base : base + 39] = 1.0
        for z in range(4):
            mat[3 + g * 4 + z, base + 35 + z] = 1.0
    return mat


_SB_MEAN_ZONE_15X128_NP: np.ndarray = _build_sb_mean_zone_15x128()


@dataclass(frozen=True)
class BNetV73Config:
    """Configuration for Wait-Conditioned 13-Step AR B-Net v7.3 (~4.73M default params)."""

    enc_dim: int = 384
    d_model: int = 384
    n_layers: int = 3
    n_heads: int = 6
    ffn_dim: int = 768
    sf_rank: int = 16
    n_blocks: int = 12
    cond_dropout: float = 0.20
    lambda_wait: float = 0.25
    rms_eps: float = 1.0e-6
    riichi_loss_weight: float = 2.0
    wait_rank: int = 32
    wait_emb_dim: int = 64
    enable_seat_face_res: bool = True

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        return self.d_model // self.n_heads


class BNetSampleOutput(NamedTuple):
    """Exact conserved worlds, Step-0 waits, and exact normalized log-probabilities."""

    worlds: jax.Array  # [K, 4, 37] int32 counts in 0..4
    wait_u: jax.Array  # [K, 3] int32 in 0..34
    log_prob: jax.Array  # [K] f32 exact log q_phi(w, u | enc)
    log_prob_wait: jax.Array  # [K] f32 exact Step-0 log q_phi(u | enc)
    log_prob_tiles: jax.Array  # [K] f32 exact Steps 1..12 log q_phi(w | u, enc)


class BNetLogProbOutput(NamedTuple):
    """Exact normalized density decomposition matching `bnet_v73_sample_worlds` 1:1."""

    log_prob: jax.Array  # [B] f32
    log_prob_wait: jax.Array  # [B] f32
    log_prob_tiles: jax.Array  # [B] f32


class BNetV73TrainState(NamedTuple):
    """AdamW + EMA training state for B-Net v7.3."""

    params: ParamsDict
    ema_params: ParamsDict
    adam_m: ParamsDict
    adam_v: ParamsDict
    step: jax.Array  # scalar int32


def _bf16(x: jax.Array) -> jax.Array:
    return x.astype(jnp.bfloat16)


def _f32(x: jax.Array) -> jax.Array:
    return x.astype(jnp.float32)


@jax.custom_vjp
def _linear_bf16_f32(x: jax.Array, w: jax.Array) -> jax.Array:
    """BF16 MXU linear `x @ w^T -> f32` with pure BF16 MXU VJP (zero F32xBF16 matmuls)."""
    return lax.dot_general(
        _bf16(x),
        _bf16(w),
        dimension_numbers=(((x.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def _linear_bf16_f32_fwd(
    x: jax.Array, w: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    x_bf = _bf16(x)
    w_bf = _bf16(w)
    y = lax.dot_general(
        x_bf,
        w_bf,
        dimension_numbers=(((x_bf.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return y, (x_bf, w_bf, jnp.empty((0,), dtype=x.dtype), jnp.empty((0,), dtype=w.dtype))


def _linear_bf16_f32_bwd(
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array], g_out: jax.Array
) -> tuple[jax.Array, jax.Array]:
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


_linear_bf16_f32.defvjp(_linear_bf16_f32_fwd, _linear_bf16_f32_bwd)


def _linear_bf16(x: jax.Array, w: jax.Array) -> jax.Array:
    """BF16 MXU linear `bf16(x_bf16 @ w_bf16^T)` with pure BF16 MXU VJP."""
    return _bf16(_linear_bf16_f32(x, w))


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _rmsnorm(x: jax.Array, gamma: jax.Array, eps: float) -> jax.Array:
    """FP32-accum RMSNorm -> BF16 saving BF16 `x` (halves saved activation HBM/VMEM)."""
    xf = _f32(_bf16(x))
    return _bf16(
        xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps)) * _f32(gamma)
    )


def _rmsnorm_fwd(
    x: jax.Array, gamma: jax.Array, eps: float
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    x_bf = _bf16(x)
    xf = _f32(x_bf)
    rstd = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    y = _bf16(xf * rstd * _f32(gamma))
    return y, (
        x_bf,
        rstd,
        gamma,
        jnp.empty((0,), dtype=x.dtype),
        jnp.empty((0,), dtype=gamma.dtype),
    )


def _rmsnorm_bwd(
    eps: float,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    g_out: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    del eps
    x_bf, rstd, gamma, x_dt, g_dt = res
    xf = _f32(x_bf)
    gf = _f32(gamma)
    dy_f = _f32(g_out)
    u = dy_f * gf
    lead_axes = tuple(range(x_bf.ndim - 1))
    dgamma = jnp.sum(dy_f * xf * rstd, axis=lead_axes)
    dx_f = rstd * (u - xf * (rstd * rstd * jnp.mean(u * xf, axis=-1, keepdims=True)))
    return dx_f.astype(x_dt.dtype), dgamma.astype(g_dt.dtype)


_rmsnorm.defvjp(_rmsnorm_fwd, _rmsnorm_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def _rmsnorm_linear_bf16_f32(x: jax.Array, gamma: jax.Array, w: jax.Array, eps: float) -> jax.Array:
    """Fused RMSNorm + BF16 MXU linear -> f32 recomputing `h_bf` in BWD (zero saved `h_bf` VMEM/HBM)."""
    xf = _f32(_bf16(x))
    rstd = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    h_bf = _bf16(xf * rstd * _f32(gamma))
    return lax.dot_general(
        h_bf,
        _bf16(w),
        dimension_numbers=(((h_bf.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def _rmsnorm_linear_bf16_f32_fwd(
    x: jax.Array, gamma: jax.Array, w: jax.Array, eps: float
) -> tuple[
    jax.Array,
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
]:
    x_bf = _bf16(x)
    w_bf = _bf16(w)
    xf = _f32(x_bf)
    rstd = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    h_bf = _bf16(xf * rstd * _f32(gamma))
    y = lax.dot_general(
        h_bf,
        w_bf,
        dimension_numbers=(((h_bf.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return y, (
        x_bf,
        rstd,
        gamma,
        w_bf,
        jnp.empty((0,), dtype=x.dtype),
        jnp.empty((0,), dtype=gamma.dtype),
        jnp.empty((0,), dtype=w.dtype),
    )


def _rmsnorm_linear_bf16_f32_bwd(
    eps: float,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    g_out: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    del eps
    x_bf, rstd, gamma, w_bf, x_dt, g_dt, w_dt = res
    g_bf = _bf16(g_out)
    xf = _f32(x_bf)
    gf = _f32(gamma)
    h_bf = _bf16(xf * rstd * gf)
    dh_f = lax.dot_general(
        g_bf,
        w_bf,
        dimension_numbers=(((g_bf.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    lead_axes = tuple(range(x_bf.ndim - 1))
    dw = lax.dot_general(
        g_bf,
        h_bf,
        dimension_numbers=((lead_axes, lead_axes), ((), ())),
        preferred_element_type=jnp.float32,
    )
    u = dh_f * gf
    dgamma = jnp.sum(dh_f * xf * rstd, axis=lead_axes)
    dx_f = rstd * (u - xf * (rstd * rstd * jnp.mean(u * xf, axis=-1, keepdims=True)))
    return dx_f.astype(x_dt.dtype), dgamma.astype(g_dt.dtype), dw.astype(w_dt.dtype)


_rmsnorm_linear_bf16_f32.defvjp(_rmsnorm_linear_bf16_f32_fwd, _rmsnorm_linear_bf16_f32_bwd)


def _rmsnorm_linear_bf16(x: jax.Array, gamma: jax.Array, w: jax.Array, eps: float) -> jax.Array:
    """Fused RMSNorm + BF16 MXU linear -> bf16 without saving intermediate `h_bf`."""
    return _bf16(_rmsnorm_linear_bf16_f32(x, gamma, w, eps))


@jax.custom_vjp
def _swiglu_bf16(gate: jax.Array, up: jax.Array) -> jax.Array:
    """BF16-saved SwiGLU (`silu(gate) * up`) eliminating FP32 `[B, 12, 1536]` VMEM spills."""
    g_f = _f32(_bf16(gate))
    return _bf16(g_f * jax.nn.sigmoid(g_f) * _f32(_bf16(up)))


def _swiglu_bf16_fwd(
    gate: jax.Array, up: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    g_bf = _bf16(gate)
    u_bf = _bf16(up)
    g_f = _f32(g_bf)
    out = _bf16(g_f * jax.nn.sigmoid(g_f) * _f32(u_bf))
    return out, (g_bf, u_bf, jnp.empty((0,), dtype=gate.dtype), jnp.empty((0,), dtype=up.dtype))


def _swiglu_bf16_bwd(
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array], g_out: jax.Array
) -> tuple[jax.Array, jax.Array]:
    g_bf, u_bf, g_dt, u_dt = res
    g_f = _f32(g_bf)
    u_f = _f32(u_bf)
    dy_f = _f32(g_out)
    sig = jax.nn.sigmoid(g_f)
    silu_g = g_f * sig
    dsilu = sig + silu_g * (jnp.float32(1.0) - sig)
    dg = (dy_f * u_f * dsilu).astype(g_dt.dtype)
    du = (dy_f * silu_g).astype(u_dt.dtype)
    return dg, du


_swiglu_bf16.defvjp(_swiglu_bf16_fwd, _swiglu_bf16_bwd)


def _masked_log_softmax(logits: jax.Array, valid_mask: jax.Array, axis: int = -1) -> jax.Array:
    """Zero-NaN-gradient masked log-softmax returning `-inf` on invalid entries."""
    safe_in = jnp.where(valid_mask, logits, jnp.float32(-1.0e30))
    mx = jnp.max(safe_in, axis=axis, keepdims=True)
    exp_v = jnp.where(
        valid_mask, jnp.exp(jnp.where(valid_mask, logits - mx, jnp.float32(-1.0e30))), 0.0
    )
    log_z = mx + jnp.log(
        jnp.maximum(jnp.sum(exp_v, axis=axis, keepdims=True), jnp.float32(1.0e-30))
    )
    return jnp.where(valid_mask, logits - log_z, jnp.float32(-jnp.inf))


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _masked_softmax_bf16(scores: jax.Array, valid_mask: jax.Array, axis: int = -1) -> jax.Array:
    """Strictly FP32 masked softmax returning BF16 probs, saving only BF16 probs for VJP."""
    safe_in = jnp.where(valid_mask, scores, jnp.float32(-1.0e30))
    mx = jnp.max(safe_in, axis=axis, keepdims=True)
    exp_v = jnp.where(
        valid_mask, jnp.exp(jnp.where(valid_mask, scores - mx, jnp.float32(-1.0e30))), 0.0
    )
    return _bf16(
        exp_v / jnp.maximum(jnp.sum(exp_v, axis=axis, keepdims=True), jnp.float32(1.0e-30))
    )


def _masked_softmax_bf16_fwd(
    scores: jax.Array, valid_mask: jax.Array, axis: int
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    safe_in = jnp.where(valid_mask, scores, jnp.float32(-1.0e30))
    mx = jnp.max(safe_in, axis=axis, keepdims=True)
    exp_v = jnp.where(
        valid_mask, jnp.exp(jnp.where(valid_mask, scores - mx, jnp.float32(-1.0e30))), 0.0
    )
    probs_bf = _bf16(
        exp_v / jnp.maximum(jnp.sum(exp_v, axis=axis, keepdims=True), jnp.float32(1.0e-30))
    )
    return probs_bf, (probs_bf, jnp.empty((0,), dtype=scores.dtype))


def _masked_softmax_bf16_bwd(
    axis: int, res: tuple[jax.Array, jax.Array], g_out: jax.Array
) -> tuple[jax.Array, None]:
    probs_bf, scores_dt = res
    p_f = _f32(probs_bf)
    gp = _f32(g_out) * p_f
    d_scores = gp - p_f * jnp.sum(gp, axis=axis, keepdims=True)
    return d_scores.astype(scores_dt.dtype), None


_masked_softmax_bf16.defvjp(_masked_softmax_bf16_fwd, _masked_softmax_bf16_bwd)
