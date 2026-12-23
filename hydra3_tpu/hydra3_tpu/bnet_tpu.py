"""Wait-Conditioned 13-Step Autoregressive B-Net v7.3 (JAX / TPU XLA).

Architecture (~4.73M params = ~9.5 MiB BF16):
- Step 0 (Joint Opponent Wait Head, ~36K params): sequential 3-seat conditional head
  predicting `(u_0, u_1, u_2) in {0..34}^3` (`34 = not_tenpai`) over detached `enc_final`
  zone/tile tokens + optional detached Actor `b2_wait_logits [B, 3, 34]` residual.
  Hard-masks `u_z = 34` and genbutsu/exhausted faces to `-inf` whenever opponent `z` is in Riichi.
- Steps 1..12 (12 Suit-Block Causal Transformer, D=384, L=3, H=6, F=768):
  Conditions on `ctx_in` (`148` prefix counts + `4` remaining row caps + `105` `one_hot(u_{0:2})`
  = `257` cols) + pooled `enc_final` + Seat x Tile-Face rank-16 bilinear skip (`0.25 * <s_z, t_f> + b_red`)
  matching `hydra3_cpp/cuda/v72/common/v72_bnet.cu:58-194`.
- Exact Conserved Multivariate-Hypergeometric Face Kernel (`<= 35` count compositions per face)
  with 14-subset Hall marriage lookahead: guarantees 100% exact `row_sum`, `col_sum`, `aka5` caps,
  and 1:1 bit-consistent `log q_phi(w, u | enc)` between `bnet_v73_sample_worlds` and
  `bnet_v73_log_prob` (fixing P1-24 Residual Bayes & P1-25 metadata auditing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from safetensors.numpy import load_file as st_load_numpy

from .kernels.bnet_s12_block_vmem import bnet_ffn_residual_selremat, bnet_s12_causal_attn
from .safetensors_io import (
    ParamsDict,
    get_git_sha,
    load_safetensors_metadata,
    params_to_numpy_f32,
    save_safetensors_numpy,
)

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


def expected_bnet_v73_specs(cfg: BNetV73Config) -> dict[str, tuple[int, ...]]:
    """Return ordered `{key: shape}` parameter specification for B-Net v7.3."""
    if cfg.n_blocks != BNET_BLOCKS:
        raise ValueError(f"B-Net v7.3 requires n_blocks={BNET_BLOCKS}, got {cfg.n_blocks}")
    D, E, F, R, WE = cfg.d_model, cfg.enc_dim, cfg.ffn_dim, cfg.wait_rank, cfg.wait_emb_dim
    specs: dict[str, tuple[int, ...]] = {
        "bnet.enc_proj": (D, E),
        "bnet.ctx_proj": (D, BNET_CTX_DIM),
        "bnet.blk_pos": (BNET_BLOCKS, D),
    }
    for l in range(cfg.n_layers):
        pre = f"bnet.l{l}."
        specs[pre + "ln1_g"] = (D,)
        specs[pre + "wqkv"] = (3 * D, D)
        specs[pre + "wo"] = (D, D)
        specs[pre + "ln2_g"] = (D,)
        specs[pre + "wup"] = (2 * F, D)
        specs[pre + "wdown"] = (D, F)
    specs.update({"bnet.lnf_g": (D,), "bnet.wout": (16, D), "bnet.bout": (16,)})
    if cfg.enable_seat_face_res:
        specs.update(
            {"bnet.sf_ws": (cfg.sf_rank, E), "bnet.sf_wt": (cfg.sf_rank, E), "bnet.sf_bred": (8,)}
        )
    specs.update(
        {
            "bnet.wait.w_tile": (R, E),
            "bnet.wait.w_zone": (R, E),
            "bnet.wait.w_not_tenpai": (3, E),
            "bnet.wait.b_not_tenpai": (3,),
            "bnet.wait.b_face": (3, 34),
            "bnet.wait.b2_alpha": (3,),
            "bnet.wait.prev_emb": (BNET_WAIT_CLASSES, WE),
            "bnet.wait.w_step1": (R, WE),
            "bnet.wait.w_step2": (R, 2 * WE),
            "bnet.wait.w_nt_cond": (2, WE),
            "bnet.wait.w_pair_face": (BNET_WAIT_CLASSES, BNET_WAIT_CLASSES),
        }
    )
    return specs


def init_bnet_v73_params(cfg: BNetV73Config, seed: int = 73000) -> ParamsDict:
    """Initialize FP32 master parameters for B-Net v7.3 matching `v72_bnet.cu` scaling."""
    rng = np.random.default_rng(int(seed))
    rs = 1.0 / math.sqrt(2.0 * float(cfg.n_layers))
    zero_keys = {
        "bnet.bout",
        "bnet.sf_bred",
        "bnet.wait.b_not_tenpai",
        "bnet.wait.b_face",
        "bnet.wait.w_pair_face",
    }
    out: ParamsDict = {}
    for key, shape in expected_bnet_v73_specs(cfg).items():
        if key.endswith((".ln1_g", ".ln2_g", ".lnf_g")) or key == "bnet.wait.b2_alpha":
            arr = np.ones(shape, dtype=np.float32)
        elif key in zero_keys:
            arr = np.zeros(shape, dtype=np.float32)
        elif key in ("bnet.blk_pos", "bnet.wait.prev_emb"):
            arr = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        elif key.endswith(".wo"):
            arr = rng.normal(0.0, rs / math.sqrt(float(cfg.d_model)), size=shape).astype(np.float32)
        elif key.endswith(".wdown"):
            arr = rng.normal(0.0, rs / math.sqrt(float(cfg.ffn_dim)), size=shape).astype(np.float32)
        elif key in ("bnet.sf_ws", "bnet.sf_wt"):
            arr = rng.normal(0.0, 0.5 / math.sqrt(float(cfg.enc_dim)), size=shape).astype(
                np.float32
            )
        else:
            arr = rng.normal(0.0, 1.0 / math.sqrt(float(shape[-1])), size=shape).astype(np.float32)
        out[key] = jnp.asarray(arr, dtype=jnp.float32)
    return out


def init_bnet_v73_train_state(cfg: BNetV73Config, seed: int = 73000) -> BNetV73TrainState:
    """Create initial AdamW + EMA state for B-Net v7.3."""
    params = init_bnet_v73_params(cfg, seed=seed)
    zeros = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()}
    return BNetV73TrainState(
        params=params, ema_params=params, adam_m=zeros, adam_v=zeros, step=jnp.int32(0)
    )


def _apply_cond_dropout(
    enc_final: jax.Array, drop_p: float, rng_key: jax.Array | None, is_training: bool
) -> jax.Array:
    enc = lax.stop_gradient(_bf16(enc_final))
    if (not is_training) or drop_p <= 0.0 or rng_key is None:
        return enc
    keep_p = 1.0 - float(drop_p)
    if keep_p <= 0.0:
        return jnp.zeros_like(enc)
    # Use XLA hardware RBG u16 compare (single fused VPU op on TPU vs software threefry while loop).
    seed_u32 = jax.random.bits(rng_key, shape=(), dtype=jnp.uint32)
    rbg_key = jax.random.key(seed_u32, impl="rbg")
    thresh = min(65535, max(1, round(keep_p * 65536.0)))
    mask = jax.random.bits(rbg_key, shape=enc.shape, dtype=jnp.uint16) < jnp.uint16(thresh)
    return jnp.where(mask, enc * jnp.bfloat16(1.0 / keep_p), jnp.bfloat16(0.0))


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _project_tiles_sb_f32(enc_sb: jax.Array, w_t: jax.Array, batch_b: int) -> jax.Array:
    """Zero-unpack BF16 MXU tile projection `enc_sb [n_sb, 128, E] @ w_t^T -> [B, 34, C]` f32."""
    tiles_sb = lax.dot_general(
        _bf16(enc_sb),
        _bf16(w_t),
        dimension_numbers=(((2,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    t_3g = jnp.stack(
        [tiles_sb[:, 0:34, :], tiles_sb[:, 39:73, :], tiles_sb[:, 78:112, :]], axis=1
    ).reshape(enc_sb.shape[0] * 3, 34, w_t.shape[0])
    return t_3g if t_3g.shape[0] == batch_b else t_3g[:batch_b]


def _project_tiles_sb_f32_fwd(
    enc_sb: jax.Array, w_t: jax.Array, batch_b: int
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    enc_bf = _bf16(enc_sb)
    out = _project_tiles_sb_f32(enc_bf, w_t, batch_b)
    return out, (enc_bf, jnp.empty((0,), dtype=w_t.dtype))


def _project_tiles_sb_f32_bwd(
    batch_b: int, res: tuple[jax.Array, jax.Array], g_out: jax.Array
) -> tuple[jax.Array, jax.Array]:
    enc_bf, w_dt = res
    n_sb = enc_bf.shape[0]
    c_dim = g_out.shape[-1]
    g_bf = _bf16(g_out)
    pad_b = n_sb * 3 - batch_b
    if pad_b > 0:
        g_bf = jnp.concatenate([g_bf, jnp.zeros((pad_b, 34, c_dim), dtype=jnp.bfloat16)], axis=0)
    g_3g = g_bf.reshape(n_sb, 3, 34, c_dim)
    z5 = jnp.zeros((n_sb, 5, c_dim), dtype=jnp.bfloat16)
    z16 = jnp.zeros((n_sb, 16, c_dim), dtype=jnp.bfloat16)
    g_sb = jnp.concatenate(
        [g_3g[:, 0, :, :], z5, g_3g[:, 1, :, :], z5, g_3g[:, 2, :, :], z16], axis=1
    )
    dw = lax.dot_general(
        g_sb,
        enc_bf,
        dimension_numbers=(((0, 1), (0, 1)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return jnp.zeros_like(enc_bf), dw.astype(w_dt.dtype)


_project_tiles_sb_f32.defvjp(_project_tiles_sb_f32_fwd, _project_tiles_sb_f32_bwd)


def _compute_sf_residual(params: ParamsDict, cfg: BNetV73Config, enc_bf16: jax.Array) -> jax.Array:
    """Seat x Tile-Face rank-16 bilinear residual `[B, 4, 37]` f32 (`v72_bnet.cu:175-194`)."""
    B = enc_bf16.shape[0]
    if not cfg.enable_seat_face_res:
        return jnp.zeros((B, BNET_ZONES, BNET_FACES37), dtype=jnp.float32)
    seat_p = _linear_bf16_f32(enc_bf16[:, 35:39, :], params["bnet.sf_ws"])
    tile_p = _linear_bf16_f32(enc_bf16[:, 0:34, :], params["bnet.sf_wt"])[:, _FACE37_TO_TOK34_NP, :]
    dot = jnp.einsum("bzr,bfr->bzf", seat_p, tile_p)
    bred37 = _f32(params["bnet.sf_bred"]).reshape(BNET_ZONES, 2)[:, _FACE37_IS_RED_NP]
    return dot * jnp.float32(0.25) + bred37[None, :, :]


def _encode_bnet_conditioning(
    params: ParamsDict,
    cfg: BNetV73Config,
    enc_final: jax.Array,
    batch_b: int,
    b2_wait_logits: jax.Array | None,
    rng_key: jax.Array | None,
    is_training: bool,
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Compute `(cond [B,D], sf_res [B,4,37], wait_cond)` from `[B,39,E]` or 3-game `enc_sb [n_sb,128,E]`."""
    r_w = cfg.wait_rank
    is_sb = enc_final.shape[1] == 128
    if is_sb:
        n_sb_use = (batch_b + 2) // 3
        if enc_final.shape[0] < n_sb_use:
            raise ValueError(
                f"enc_sb has {enc_final.shape[0]} superblocks, need >= {n_sb_use} for B={batch_b}"
            )
        enc_src = enc_final[:n_sb_use]
        enc_sb = _apply_cond_dropout(enc_src, cfg.cond_dropout, rng_key, is_training)
        g15 = jnp.asarray(_SB_MEAN_ZONE_15X128_NP, dtype=jnp.bfloat16)
        mz_15 = lax.dot_general(
            g15,
            enc_sb,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        e_dim = enc_sb.shape[-1]
        enc_sum = jnp.swapaxes(mz_15[0:3], 0, 1).reshape(n_sb_use * 3, e_dim)
        enc_mean_bf = _bf16(
            (enc_sum if n_sb_use * 3 == batch_b else enc_sum[:batch_b]) * jnp.float32(1.0 / 39.0)
        )
        zones_all = _bf16(jnp.swapaxes(mz_15[3:15], 0, 1)).reshape(n_sb_use * 3, BNET_ZONES, e_dim)
        enc_zones = zones_all if n_sb_use * 3 == batch_b else zones_all[:batch_b]
    else:
        enc_bf = _apply_cond_dropout(enc_final, cfg.cond_dropout, rng_key, is_training)
        enc_mean_bf = _bf16(jnp.mean(enc_bf, axis=1, dtype=jnp.float32))
        enc_zones = enc_bf[:, 35:39, :]
        enc_sb = enc_bf

    cond = _linear_bf16(enc_mean_bf, params["bnet.enc_proj"])
    if cfg.enable_seat_face_res:
        w_tile_all = jnp.concatenate([params["bnet.wait.w_tile"], params["bnet.sf_wt"]], axis=0)
        t_all = (
            _project_tiles_sb_f32(enc_sb, w_tile_all, batch_b)
            if is_sb
            else _linear_bf16_f32(enc_sb[:, 0:34, :], w_tile_all)
        )
        tile_q = t_all[:, :, :r_w]
        tile_p = t_all[:, :, r_w:][:, _FACE37_TO_TOK34_NP, :]
        w_zone_all = jnp.concatenate([params["bnet.wait.w_zone"], params["bnet.sf_ws"]], axis=0)
        z_all = _linear_bf16_f32(enc_zones, w_zone_all)
        zone_q = z_all[:, 0:3, :r_w]
        seat_p = z_all[:, :, r_w:]
        dot = jnp.einsum("bzr,bfr->bzf", seat_p, tile_p)
        bred37 = _f32(params["bnet.sf_bred"]).reshape(BNET_ZONES, 2)[:, _FACE37_IS_RED_NP]
        sf_res = dot * jnp.float32(0.25) + bred37[None, :, :]
    else:
        tile_q = (
            _project_tiles_sb_f32(enc_sb, params["bnet.wait.w_tile"], batch_b)
            if is_sb
            else _linear_bf16_f32(enc_sb[:, 0:34, :], params["bnet.wait.w_tile"])
        )
        zone_q = _linear_bf16_f32(enc_zones[:, 0:3, :], params["bnet.wait.w_zone"])
        sf_res = jnp.zeros((batch_b, BNET_ZONES, BNET_FACES37), dtype=jnp.float32)

    nt_base = (
        jnp.einsum("bze,ze->bz", _f32(enc_zones[:, 0:3, :]), _f32(params["bnet.wait.w_not_tenpai"]))
        + _f32(params["bnet.wait.b_not_tenpai"])[None, :]
    )
    b2_term = (
        jnp.zeros((batch_b, 3, 34), dtype=jnp.float32)
        if b2_wait_logits is None
        else lax.stop_gradient(_f32(b2_wait_logits))
        * _f32(params["bnet.wait.b2_alpha"])[None, :, None]
    )
    return cond, sf_res, (tile_q, zone_q, nt_base, b2_term)


def _riichi_wait_valid_mask(
    opp_riichi_z: jax.Array, genbutsu_z: jax.Array | None, exhausted: jax.Array | None
) -> jax.Array:
    """Return `[B, 35]` bool mask: for Riichi seats, hard-forbids `34` + genbutsu only (P1-10: keep Jigoku Tanki)."""
    del exhausted
    B = opp_riichi_z.shape[0]
    gb_bm = (
        jnp.zeros((34, B), dtype=jnp.bool_)
        if genbutsu_z is None
        else jnp.transpose(jnp.asarray(genbutsu_z, dtype=jnp.bool_), (1, 0))
    )
    fb1 = ~gb_bm
    valid34_bm = jnp.where(
        jnp.any(fb1, axis=0, keepdims=True), fb1, jnp.ones((34, B), dtype=jnp.bool_)
    )
    riichi_35_bm = jnp.concatenate([valid34_bm, jnp.zeros((1, B), dtype=jnp.bool_)], axis=0)
    out_bm = jnp.where(
        opp_riichi_z[None, :], riichi_35_bm, jnp.ones((BNET_WAIT_CLASSES, B), dtype=jnp.bool_)
    )
    return jnp.transpose(out_bm, (1, 0))


def _riichi_wait_valid_mask_3_bminor(
    opp_riichi_bm: jax.Array, genbutsu_mask: jax.Array | None
) -> jax.Array:
    """Batched `B`-minor `[3, 35, B]` bool valid mask for all 3 opponent seats (128-lane VPU ops)."""
    B = opp_riichi_bm.shape[1]
    gb_bm = (
        jnp.zeros((3, 34, B), dtype=jnp.bool_)
        if genbutsu_mask is None
        else jnp.transpose(jnp.asarray(genbutsu_mask, dtype=jnp.bool_), (1, 2, 0))
    )
    fb1 = ~gb_bm
    valid34_bm = jnp.where(
        jnp.any(fb1, axis=1, keepdims=True), fb1, jnp.ones((3, 34, B), dtype=jnp.bool_)
    )
    riichi_35_bm = jnp.concatenate([valid34_bm, jnp.zeros((3, 1, B), dtype=jnp.bool_)], axis=1)
    return jnp.where(
        opp_riichi_bm[:, None, :],
        riichi_35_bm,
        jnp.ones((3, BNET_WAIT_CLASSES, B), dtype=jnp.bool_),
    )


def _prepare_wait_cond(
    params: ParamsDict, enc_bf16: jax.Array, b2_wait_logits: jax.Array | None
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    B = enc_bf16.shape[0]
    tile_q = _linear_bf16_f32(enc_bf16[:, 0:34, :], params["bnet.wait.w_tile"])
    zone_q = _linear_bf16_f32(enc_bf16[:, 35:38, :], params["bnet.wait.w_zone"])
    nt_base = (
        jnp.einsum(
            "bze,ze->bz", _f32(enc_bf16[:, 35:38, :]), _f32(params["bnet.wait.w_not_tenpai"])
        )
        + _f32(params["bnet.wait.b_not_tenpai"])[None, :]
    )
    b2_term = (
        jnp.zeros((B, 3, 34), dtype=jnp.float32)
        if b2_wait_logits is None
        else lax.stop_gradient(_f32(b2_wait_logits))
        * _f32(params["bnet.wait.b2_alpha"])[None, :, None]
    )
    return tile_q, zone_q, nt_base, b2_term


def _wait_seat_raw35(
    params: ParamsDict,
    cfg: BNetV73Config,
    seat_z: int,
    wait_cond: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    u0: jax.Array | None,
    u1: jax.Array | None,
    inv_temp: float = 1.0,
) -> jax.Array:
    tile_q, zone_q, nt_base, b2_term = wait_cond
    inv_sqrt_r = jnp.float32(1.0 / math.sqrt(float(cfg.wait_rank)))
    prev_emb = _f32(params["bnet.wait.prev_emb"])
    pair_face = _f32(params["bnet.wait.w_pair_face"])
    w_nt = _f32(params["bnet.wait.w_nt_cond"])

    if seat_z == 0:
        q, nt, pair_add = zone_q[:, 0, :], nt_base[:, 0:1], jnp.float32(0.0)
    elif seat_z == 1:
        assert u0 is not None
        e0 = prev_emb[u0]
        q = zone_q[:, 1, :] + _linear_bf16_f32(e0, params["bnet.wait.w_step1"])
        nt = nt_base[:, 1:2] + jnp.sum(e0 * w_nt[0][None, :], axis=-1, keepdims=True)
        pair_add = pair_face[u0]
    else:
        assert u0 is not None and u1 is not None
        e0, e1 = prev_emb[u0], prev_emb[u1]
        q = zone_q[:, 2, :] + _linear_bf16_f32(
            jnp.concatenate([e0, e1], axis=-1), params["bnet.wait.w_step2"]
        )
        nt = nt_base[:, 2:3] + jnp.sum((e0 + e1) * w_nt[1][None, :], axis=-1, keepdims=True)
        pair_add = jnp.float32(0.5) * (pair_face[u0] + pair_face[u1])

    face_l = (
        jnp.einsum("br,bfr->bf", q, tile_q) * inv_sqrt_r
        + _f32(params["bnet.wait.b_face"])[seat_z][None, :]
        + b2_term[:, seat_z, :]
    )
    return (jnp.concatenate([face_l, nt], axis=-1) + pair_add) * jnp.float32(inv_temp)


def _wait_seat_logits(
    params: ParamsDict,
    cfg: BNetV73Config,
    seat_z: int,
    wait_cond: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    u0: jax.Array | None,
    u1: jax.Array | None,
    opp_riichi: jax.Array,
    genbutsu_mask: jax.Array | None,
    exhausted_mask: jax.Array | None,
    inv_temp: float = 1.0,
    valid35_bm_z: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    raw35 = _wait_seat_raw35(params, cfg, seat_z, wait_cond, u0, u1, inv_temp)
    raw35_bm = jnp.transpose(raw35, (1, 0))
    if valid35_bm_z is None:
        gb_z = None if genbutsu_mask is None else genbutsu_mask[:, seat_z, :]
        valid35_bm = jnp.transpose(
            _riichi_wait_valid_mask(opp_riichi[:, seat_z], gb_z, exhausted_mask), (1, 0)
        )
    else:
        valid35_bm = valid35_bm_z
    lp_bm = _masked_log_softmax(raw35_bm, valid35_bm, axis=0)
    return jnp.transpose(lp_bm, (1, 0)), jnp.transpose(valid35_bm, (1, 0))


def _wait_log_probs_from_cond_bminor(
    params: ParamsDict,
    cfg: BNetV73Config,
    wcond: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    u_i: jax.Array,
    opp_riichi_bm: jax.Array,
    genbutsu_mask: jax.Array | None,
    inv_t: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Return `B`-minor `(lp35_bm [3, 35, B], valid35_bm [3, 35, B])` with 128-lane VPU reductions."""
    valid35_bm = _riichi_wait_valid_mask_3_bminor(opp_riichi_bm, genbutsu_mask)
    r0 = jnp.transpose(_wait_seat_raw35(params, cfg, 0, wcond, None, None, inv_t), (1, 0))
    r1 = jnp.transpose(_wait_seat_raw35(params, cfg, 1, wcond, u_i[:, 0], None, inv_t), (1, 0))
    r2 = jnp.transpose(_wait_seat_raw35(params, cfg, 2, wcond, u_i[:, 0], u_i[:, 1], inv_t), (1, 0))
    raw_bm = jnp.stack([r0, r1, r2], axis=0)
    lp35_bm = _masked_log_softmax(raw_bm, valid35_bm, axis=1)
    return lp35_bm, valid35_bm


def bnet_v73_wait_log_probs(
    params: ParamsDict,
    cfg: BNetV73Config,
    enc_bf16: jax.Array,
    wait_u: jax.Array,
    *,
    b2_wait_logits: jax.Array | None = None,
    opp_riichi: jax.Array | None = None,
    genbutsu_mask: jax.Array | None = None,
    exhausted_mask: jax.Array | None = None,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Teacher-forced Step-0 wait log-probs `[B, 3, 35]` and valid masks `[B, 3, 35]`."""
    del exhausted_mask
    B = enc_bf16.shape[0]
    rii_bm = (
        jnp.zeros((3, B), dtype=jnp.bool_)
        if opp_riichi is None
        else jnp.transpose(jnp.asarray(opp_riichi, dtype=jnp.bool_), (1, 0))
    )
    u = jnp.clip(jnp.asarray(wait_u, dtype=jnp.int32), 0, BNET_NOT_TENPAI)
    inv_t = 1.0 / max(float(temperature), 1.0e-4)
    wcond = _prepare_wait_cond(params, enc_bf16, b2_wait_logits)
    lp35_bm, valid35_bm = _wait_log_probs_from_cond_bminor(
        params, cfg, wcond, u, rii_bm, genbutsu_mask, inv_t
    )
    return jnp.transpose(lp35_bm, (2, 0, 1)), jnp.transpose(valid35_bm, (2, 0, 1))


def _ffn_residual(params: ParamsDict, pre: str, x: jax.Array, eps: float) -> jax.Array:
    # P1-01: quantize `ln2_g` to BF16 in forward to match TPU `ffn_selremat` bit-for-bit,
    # using straight-through so FP32 gradients remain unbiased if differentiated.
    g_f = _f32(params[pre + "ln2_g"])
    g_q = g_f + lax.stop_gradient(_f32(_bf16(g_f)) - g_f)
    h2 = _rmsnorm(x, g_q, eps)
    gate, up = jnp.split(_linear_bf16(h2, params[pre + "wup"]), 2, axis=-1)
    act = _swiglu_bf16(gate, up)
    return _bf16(_f32(x) + _linear_bf16_f32(act, params[pre + "wdown"]))


def _transformer_parallel(
    params: ParamsDict, cfg: BNetV73Config, cond_bf16: jax.Array, ctx_in_bf16: jax.Array
) -> jax.Array:
    B, D, H, HD = cond_bf16.shape[0], cfg.d_model, cfg.n_heads, cfg.head_dim
    n_tok = B * BNET_BLOCKS
    scale = 1.0 / math.sqrt(float(HD))
    ctx_p = _linear_bf16(ctx_in_bf16.reshape(n_tok, BNET_CTX_DIM), params["bnet.ctx_proj"]).reshape(
        B, BNET_BLOCKS, D
    )
    # Keep activations in zero-padding 2D `[B*12, D]` (`1.00x` TPU tiling); 3D reshapes for Pallas cancel.
    x_2d = _bf16(
        _f32(cond_bf16)[:, None, :] + _f32(ctx_p) + _f32(_bf16(params["bnet.blk_pos"]))[None, :, :]
    ).reshape(n_tok, D)
    for l in range(cfg.n_layers):
        pre = f"bnet.l{l}."
        qkv_2d = _rmsnorm_linear_bf16(
            x_2d, params[pre + "ln1_g"], params[pre + "wqkv"], cfg.rms_eps
        )
        ctx_2d = bnet_s12_causal_attn(
            qkv_2d.reshape(B, BNET_BLOCKS, 3 * D), n_heads=H, scale=scale
        ).reshape(n_tok, D)
        x_2d = _bf16(_f32(x_2d) + _linear_bf16_f32(ctx_2d, params[pre + "wo"]))
        x_2d = bnet_ffn_residual_selremat(
            x_2d.reshape(B, BNET_BLOCKS, D),
            params[pre + "ln2_g"],
            params[pre + "wup"],
            params[pre + "wdown"],
            eps=cfg.rms_eps,
        ).reshape(n_tok, D)
    out_2d = _rmsnorm_linear_bf16_f32(x_2d, params["bnet.lnf_g"], params["bnet.wout"], cfg.rms_eps)
    return out_2d.reshape(B, BNET_BLOCKS, 16) + _f32(params["bnet.bout"])[None, None, :]


def _transformer_step_kv(
    params: ParamsDict,
    cfg: BNetV73Config,
    step_s: jax.Array,
    cond_bf16: jax.Array,
    ctx_s_bf16: jax.Array,
    kv_k: jax.Array,
    kv_v: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    K, D, H, HD = cond_bf16.shape[0], cfg.d_model, cfg.n_heads, cfg.head_dim
    scale = jnp.float32(1.0 / math.sqrt(float(HD)))
    valid_t = (jnp.arange(BNET_BLOCKS, dtype=jnp.int32) <= step_s)[None, :, None]
    ctx_p = _linear_bf16(ctx_s_bf16, params["bnet.ctx_proj"])
    x = _bf16(_f32(cond_bf16) + _f32(ctx_p) + _f32(_bf16(params["bnet.blk_pos"])[step_s])[None, :])
    for l in range(cfg.n_layers):
        pre = f"bnet.l{l}."
        h = _rmsnorm(x, params[pre + "ln1_g"], cfg.rms_eps)
        qkv = _linear_bf16(h, params[pre + "wqkv"]).reshape(K, 3, H, HD)
        # Mirror `_transformer_parallel` precision and K-minor layout (`[H, T, HD, K]`).
        qkv_kminor = jnp.transpose(qkv, (1, 2, 3, 0))
        q_hdk, k_hdk, v_hdk = qkv_kminor[0], qkv_kminor[1], qkv_kminor[2]
        kv_k = kv_k.at[l, :, step_s, :, :].set(k_hdk)
        kv_v = kv_v.at[l, :, step_s, :, :].set(v_hdk)
        scores_hkt = lax.dot_general(
            q_hdk,
            kv_k[l],
            dimension_numbers=(((1,), (2,)), ((0, 2), (0, 3))),
            preferred_element_type=jnp.float32,
        )
        scores = jnp.transpose(scores_hkt, (0, 2, 1)) * scale
        probs_bf = _masked_softmax_bf16(scores, valid_t, axis=1)
        attn_hkd = lax.dot_general(
            probs_bf,
            kv_v[l],
            dimension_numbers=(((1,), (1,)), ((0, 2), (0, 3))),
            preferred_element_type=jnp.float32,
        )
        attn = _bf16(jnp.transpose(attn_hkd, (1, 0, 2)).reshape(K, D))
        x = _ffn_residual(
            params, pre, _bf16(_f32(x) + _linear_bf16_f32(attn, params[pre + "wo"])), cfg.rms_eps
        )
    xf = _rmsnorm(x, params["bnet.lnf_g"], cfg.rms_eps)
    return (
        _linear_bf16_f32(xf, params["bnet.wout"]) + _f32(params["bnet.bout"])[None, :],
        kv_k,
        kv_v,
    )


def _compute_future_supply_14(col_sums: jax.Array, forbid_4x37: jax.Array | None) -> jax.Array:
    B = col_sums.shape[0]
    sub14 = jnp.asarray(_SUBSET_MASK_14_NP, dtype=jnp.int32)
    if forbid_4x37 is None:
        can_take = jnp.ones((B, BNET_FACES37, 14), dtype=jnp.int32)
    else:
        allowed = (~jnp.asarray(forbid_4x37, dtype=jnp.bool_)).astype(jnp.int32)
        can_take = (jnp.einsum("bzf,mz->bfm", allowed, sub14) > 0).astype(jnp.int32)
    sup = col_sums[:, :, None] * can_take
    return jnp.cumsum(sup[:, ::-1, :], axis=1)[:, ::-1, :] - sup


def _analytical_log_comb_20n(rem_4n: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return `(log_comb_safe [20, N] f32, k_le_rem [4, 5, N] bool)` with ZERO gathers."""
    r_c = jnp.clip(rem_4n, 0, BNET_MAX_REM).astype(jnp.float32)
    k0 = jnp.zeros_like(r_c)
    k1 = jnp.log(jnp.maximum(r_c, jnp.float32(1.0)))
    c2 = r_c * (r_c - jnp.float32(1.0)) * jnp.float32(0.5)
    k2 = jnp.log(jnp.maximum(c2, jnp.float32(1.0)))
    c3_num = r_c * (r_c - jnp.float32(1.0)) * (r_c - jnp.float32(2.0))
    k3 = jnp.log(jnp.maximum(c3_num, jnp.float32(1.0))) - jnp.float32(math.log(6.0))
    c2b = (r_c - jnp.float32(2.0)) * (r_c - jnp.float32(3.0)) * jnp.float32(0.5)
    k4 = k2 + jnp.log(jnp.maximum(c2b, jnp.float32(1.0))) - jnp.float32(math.log(6.0))
    lc_4x5xn = jnp.stack([k0, k1, k2, k3, k4], axis=1)
    k_vals = jnp.arange(5, dtype=jnp.int32)[None, :, None]
    k_le_rem = k_vals <= rem_4n[:, None, :]
    lc_safe = jnp.where(k_le_rem, lc_4x5xn, jnp.float32(0.0)).reshape(
        BNET_ZONES * 5, rem_4n.shape[1]
    )
    return lc_safe, k_le_rem


def _target_log_comb_n(rem_4n: jax.Array, tgt_4n: jax.Array) -> jax.Array:
    """Exact `sum_z log_comb(clip(rem_z, 0, 136), tgt_z)` for `[4, N]` with ZERO gathers."""
    lc_20n, _ = _analytical_log_comb_20n(rem_4n)
    lc_4x5xn = lc_20n.reshape(BNET_ZONES, 5, rem_4n.shape[1])
    t_oh = jax.nn.one_hot(tgt_4n, 5, axis=1, dtype=jnp.float32)
    return jnp.sum(lc_4x5xn * t_oh, axis=(0, 1))


def _face_log_z_70_impl(
    logits_4n: jax.Array, rem_4n: jax.Array, c_n: jax.Array
) -> tuple[jax.Array, jax.Array]:
    lc_20n, k_le_rem = _analytical_log_comb_20n(rem_4n)
    inv_20n = (~k_le_rem).reshape(BNET_ZONES * 5, rem_4n.shape[1]).astype(jnp.bfloat16)
    inc70_f32 = jnp.asarray(_COMP70_INC_T_NP, dtype=jnp.float32)
    inc70_bf16 = jnp.asarray(_COMP70_INC_T_NP, dtype=jnp.bfloat16)
    k70_f32 = jnp.asarray(_COMP70_K_T_NP, dtype=jnp.float32)

    lc70 = lax.dot_general(
        inc70_f32,
        lc_20n,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=lax.Precision.HIGHEST,
    )
    dot70 = lax.dot_general(
        k70_f32,
        logits_4n,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=lax.Precision.HIGHEST,
    )
    inv70 = lax.dot_general(
        inc70_bf16, inv_20n, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    c_clamped = jnp.clip(c_n, 0, 4)
    c_match70 = c_clamped[None, :] == jnp.asarray(_COMP70_TOTAL_NP, dtype=jnp.int32)[:, None]
    ok70 = c_match70 & (inv70 < jnp.float32(0.5))

    log_w70 = lc70 + dot70
    safe_lw = jnp.where(ok70, log_w70, jnp.float32(-1.0e30))
    mx = jnp.max(safe_lw, axis=0, keepdims=True)
    exp_v = jnp.where(
        ok70, jnp.exp(jnp.where(ok70, log_w70 - mx, jnp.float32(-1.0e30))), jnp.float32(0.0)
    )
    sum_exp = jnp.maximum(jnp.sum(exp_v, axis=0, keepdims=True), jnp.float32(1.0e-30))
    log_z = (mx + jnp.log(sum_exp))[0]
    probs70 = exp_v / sum_exp
    expected_k = lax.dot_general(
        k70_f32,
        probs70,
        (((0,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=lax.Precision.HIGHEST,
    )
    return log_z, expected_k


@jax.custom_vjp
def _face_log_z_70(logits_4n: jax.Array, rem_4n: jax.Array, c_n: jax.Array) -> jax.Array:
    """Exact Fisher-hypergeometric `log Z [N]` via 70-comp MXU matmul; saves only `[4, N]`."""
    log_z, _ = _face_log_z_70_impl(logits_4n, rem_4n, c_n)
    return log_z


def _face_log_z_70_fwd(
    logits_4n: jax.Array, rem_4n: jax.Array, c_n: jax.Array
) -> tuple[jax.Array, jax.Array]:
    return _face_log_z_70_impl(logits_4n, rem_4n, c_n)


def _face_log_z_70_bwd(expected_k: jax.Array, g_log_z: jax.Array) -> tuple[jax.Array, None, None]:
    return expected_k * g_log_z[None, :], None, None


_face_log_z_70.defvjp(_face_log_z_70_fwd, _face_log_z_70_bwd)


def _face_target_log_probs_70(
    logits_4x37: jax.Array,
    rem_4x37: jax.Array,
    c_37: jax.Array,
    tgt_4x37: jax.Array,
    forb_4x37: jax.Array | None,
    fut_sup_37x14: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-gather exact target face log-probs `[B, 37]` and valid mask `[B, 37]`."""
    B = c_37.shape[0]
    N = BNET_FACES37 * B
    # Keep B minor-most (`N = 37 * B`) for 1.00x TPU tiling and lane-parallel VPU reductions.
    logits_4n = jnp.transpose(logits_4x37, (1, 2, 0)).reshape(BNET_ZONES, N)
    rem_4n = jnp.transpose(rem_4x37, (1, 2, 0)).reshape(BNET_ZONES, N)
    c_n = jnp.transpose(c_37, (1, 0)).reshape(N)
    tgt_4n = jnp.transpose(jnp.clip(tgt_4x37, 0, 4), (1, 2, 0)).reshape(BNET_ZONES, N)
    c_clamped = jnp.clip(c_n, 0, 4)

    targ_lc = lax.stop_gradient(_target_log_comb_n(rem_4n, tgt_4n))
    targ_dot = jnp.sum(tgt_4n.astype(jnp.float32) * logits_4n, axis=0)
    targ_base_ok = (jnp.sum(tgt_4n, axis=0) == c_clamped) & jnp.all(tgt_4n <= rem_4n, axis=0)

    if forb_4x37 is None or fut_sup_37x14 is None:
        log_z = _face_log_z_70(logits_4n, rem_4n, c_n)
        targ_ok = targ_base_ok
    else:
        lc_20n, k_le_rem = _analytical_log_comb_20n(rem_4n)
        inv_20n = (~k_le_rem).reshape(BNET_ZONES * 5, N).astype(jnp.bfloat16)
        inc70_f32 = jnp.asarray(_COMP70_INC_T_NP, dtype=jnp.float32)
        inc70_bf16 = jnp.asarray(_COMP70_INC_T_NP, dtype=jnp.bfloat16)
        k70_f32 = jnp.asarray(_COMP70_K_T_NP, dtype=jnp.float32)
        lc70 = lax.dot_general(
            inc70_f32,
            lax.stop_gradient(lc_20n),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
        dot70 = lax.dot_general(
            k70_f32,
            logits_4n,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
        inv70 = lax.dot_general(
            inc70_bf16, inv_20n, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        c_match70 = c_clamped[None, :] == jnp.asarray(_COMP70_TOTAL_NP, dtype=jnp.int32)[:, None]
        base_ok70 = c_match70 & (inv70 < jnp.float32(0.5))

        forb_4n = jnp.transpose(forb_4x37, (1, 2, 0)).reshape(BNET_ZONES, N)
        fut_14n = jnp.transpose(fut_sup_37x14, (2, 1, 0)).reshape(14, N)
        k_pos = jnp.arange(5, dtype=jnp.int32)[None, :, None] > 0
        forb_inv_20n = (forb_4n[:, None, :] & k_pos).reshape(BNET_ZONES * 5, N).astype(jnp.bfloat16)
        forb_ok70 = lax.dot_general(
            inc70_bf16,
            forb_inv_20n,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ) < jnp.float32(0.5)
        sub14_f32 = jnp.asarray(_SUBSET_MASK_14_NP, dtype=jnp.float32)
        rem_sub14 = lax.dot_general(
            sub14_f32,
            rem_4n.astype(jnp.float32),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
        deficit14 = rem_sub14 - fut_14n.astype(jnp.float32)
        comp70_sub14 = jnp.asarray(_COMP70_SUB14_NP, dtype=jnp.float32)[:, :, None]
        hall_ok70 = jnp.all(deficit14[None, :, :] <= comp70_sub14 + jnp.float32(0.25), axis=1)
        strict_ok70 = base_ok70 & forb_ok70 & hall_ok70
        any_strict = jnp.any(strict_ok70, axis=0)
        ok70 = jnp.where(any_strict[None, :], strict_ok70, base_ok70)

        log_w70 = lc70 + dot70
        safe_lw = jnp.where(ok70, log_w70, jnp.float32(-1.0e30))
        mx = jnp.max(safe_lw, axis=0, keepdims=True)
        exp_v = jnp.where(
            ok70, jnp.exp(jnp.where(ok70, log_w70 - mx, jnp.float32(-1.0e30))), jnp.float32(0.0)
        )
        log_z = (
            mx + jnp.log(jnp.maximum(jnp.sum(exp_v, axis=0, keepdims=True), jnp.float32(1.0e-30)))
        )[0]

        targ_forb_ok = jnp.all((tgt_4n == 0) | (~forb_4n), axis=0)
        targ_sub14 = lax.dot_general(
            sub14_f32,
            tgt_4n.astype(jnp.float32),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
        targ_hall_ok = jnp.all(deficit14 <= targ_sub14 + jnp.float32(0.25), axis=0)
        targ_strict_ok = targ_base_ok & targ_forb_ok & targ_hall_ok
        targ_ok = jnp.where(any_strict, targ_strict_ok, targ_base_ok)

    targ_lp = (targ_lc + targ_dot) - log_z
    return (
        targ_lp.reshape(BNET_FACES37, B).T,
        targ_ok.reshape(BNET_FACES37, B).T,
    )


def _face_composition_log_probs(
    logits4: jax.Array,
    rem4: jax.Array,
    copies: jax.Array,
    forbid4: jax.Array | None,
    fut_supply14: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-gather exact Fisher-hypergeometric log-probs `[..., 35]` and valid mask `[..., 35]`."""
    lead_shape = copies.shape
    n_lead = len(lead_shape)
    if n_lead == 0:
        lp, ok = _face_composition_log_probs(
            logits4[None, :],
            rem4[None, :],
            copies[None],
            None if forbid4 is None else forbid4[None, :],
            None if fut_supply14 is None else fut_supply14[None, :],
        )
        return lp[0], ok[0]

    N = math.prod(lead_shape)
    perm_lead = tuple(range(1, n_lead)) + (0,)
    bminor_shape = lead_shape[1:] + (lead_shape[0],)
    inv_perm = (n_lead,) + perm_lead

    logits_4n = jnp.transpose(logits4, inv_perm).reshape(BNET_ZONES, N)
    rem_4n = jnp.transpose(rem4, inv_perm).reshape(BNET_ZONES, N)
    c_n = jnp.transpose(copies, perm_lead).reshape(N)

    lc_20n, k_le_rem = _analytical_log_comb_20n(rem_4n)
    inv_20n = (~k_le_rem).reshape(BNET_ZONES * 5, N).astype(jnp.bfloat16)
    inc175_f32 = jnp.asarray(_COMP175_INC_T_NP, dtype=jnp.float32)
    inc175_bf16 = jnp.asarray(_COMP175_INC_T_NP, dtype=jnp.bfloat16)
    k175_f32 = jnp.asarray(_COMP175_K_T_NP, dtype=jnp.float32)

    lc_5x35xn = lax.dot_general(
        inc175_f32,
        lax.stop_gradient(lc_20n),
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=lax.Precision.HIGHEST,
    ).reshape(5, BNET_MAX_COMPS, N)
    dot_5x35xn = lax.dot_general(
        k175_f32,
        logits_4n,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=lax.Precision.HIGHEST,
    ).reshape(5, BNET_MAX_COMPS, N)
    inv_5x35xn = lax.dot_general(
        inc175_bf16, inv_20n, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(5, BNET_MAX_COMPS, N)

    c_clamped = jnp.clip(c_n, 0, 4)
    c_oh_f32 = jax.nn.one_hot(c_clamped, 5, axis=0, dtype=jnp.float32)
    c_oh_bf16 = c_oh_f32.astype(jnp.bfloat16)

    log_w_35n = jnp.sum((lc_5x35xn + dot_5x35xn) * c_oh_f32[:, None, :], axis=0)
    inv_35n = jnp.sum(inv_5x35xn * c_oh_f32[:, None, :], axis=0)
    valid_c_35n = lax.dot_general(
        jnp.asarray(_COMP_VALID_T_NP, dtype=jnp.bfloat16),
        c_oh_bf16,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ) > jnp.float32(0.5)
    base_ok_35n = valid_c_35n & (inv_35n < jnp.float32(0.5))

    if forbid4 is not None and fut_supply14 is not None:
        forb_4n = jnp.transpose(forbid4, inv_perm).reshape(BNET_ZONES, N)
        fut_14n = jnp.transpose(fut_supply14, inv_perm).reshape(14, N)
        k_pos = jnp.arange(5, dtype=jnp.int32)[None, :, None] > 0
        forb_inv_20n = (forb_4n[:, None, :] & k_pos).reshape(BNET_ZONES * 5, N).astype(jnp.bfloat16)
        forb_inv_5x35xn = lax.dot_general(
            inc175_bf16, forb_inv_20n, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).reshape(5, BNET_MAX_COMPS, N)
        forb_ok_35n = jnp.sum(forb_inv_5x35xn * c_oh_f32[:, None, :], axis=0) < jnp.float32(0.5)

        sub14_f32 = jnp.asarray(_SUBSET_MASK_14_NP, dtype=jnp.float32)
        rem_sub14 = lax.dot_general(
            sub14_f32,
            rem_4n.astype(jnp.float32),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
        deficit14 = rem_sub14 - fut_14n.astype(jnp.float32)
        comp_sub14_35x14xn = lax.dot_general(
            jnp.asarray(_COMP175_SUB14_FLAT_NP, dtype=jnp.bfloat16),
            c_oh_bf16,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(BNET_MAX_COMPS, 14, N)
        hall_ok_35n = jnp.all(
            deficit14[None, :, :] <= comp_sub14_35x14xn + jnp.float32(0.25), axis=1
        )
        strict_ok_35n = base_ok_35n & forb_ok_35n & hall_ok_35n
        ok_35n = jnp.where(
            jnp.any(strict_ok_35n, axis=0, keepdims=True), strict_ok_35n, base_ok_35n
        )
    else:
        ok_35n = base_ok_35n

    lp_35n = _masked_log_softmax(log_w_35n, ok_35n, axis=0)
    lp_out = jnp.transpose(lp_35n.reshape((BNET_MAX_COMPS,) + bminor_shape), inv_perm)
    ok_out = jnp.transpose(ok_35n.reshape((BNET_MAX_COMPS,) + bminor_shape), inv_perm)
    return lp_out, ok_out


def _build_teacher_ctx_in(
    world_4x37: jax.Array, row_sums: jax.Array, wait_u: jax.Array
) -> jax.Array:
    B = world_4x37.shape[0]
    w_f = _f32(world_4x37)
    mask = jnp.asarray(_BLOCK_PREFIX_MASK_NP, dtype=jnp.bool_)[None, :, None, :]
    pref_flat = jnp.where(mask, w_f[:, None, :, :] * jnp.float32(0.25), 0.0).reshape(
        B, BNET_BLOCKS, 148
    )
    used_before = jnp.sum(jnp.where(mask, w_f[:, None, :, :], 0.0), axis=-1)
    rem_feat = jnp.maximum(0.0, _f32(row_sums)[:, None, :] - used_before) * jnp.float32(
        BNET_INV_MAX_REM
    )
    u_c = jnp.clip(jnp.asarray(wait_u, dtype=jnp.int32), 0, BNET_NOT_TENPAI)
    wait_oh = jax.nn.one_hot(u_c, BNET_WAIT_CLASSES, dtype=jnp.float32).reshape(
        B, 1, BNET_WAIT_OH_DIM
    )
    return _bf16(
        jnp.concatenate(
            [pref_flat, rem_feat, jnp.broadcast_to(wait_oh, (B, BNET_BLOCKS, BNET_WAIT_OH_DIM))],
            axis=-1,
        )
    )


def _block_logits_to_4x37(block_logits: jax.Array) -> jax.Array:
    bl = block_logits.reshape(
        block_logits.shape[0], BNET_BLOCKS, BNET_MAX_FACES_PER_BLOCK, BNET_ZONES
    )
    return jnp.swapaxes(bl[:, _FACE_TO_BLK_NP, _FACE_TO_SLOT_NP, :], 1, 2)


def sample_wait_targets_from_mask(
    rng_key: jax.Array, b2_wait_mask: jax.Array, *, col_sums_37: jax.Array | None = None
) -> jax.Array:
    """Sample a single primary wait target `u [B, 3]` in `0..34` (`34 = not_tenpai`) from multi-hot waits."""
    mask = jnp.asarray(b2_wait_mask, dtype=jnp.float32) > 0.5
    if col_sums_37 is not None:
        c34 = _f32(col_sums_37[:, :34])
        c34 = c34.at[:, 4].add(_f32(col_sums_37[:, 34]))
        c34 = c34.at[:, 13].add(_f32(col_sums_37[:, 35]))
        c34 = c34.at[:, 22].add(_f32(col_sums_37[:, 36]))
        weights = jnp.where(mask, jnp.maximum(c34[:, None, :], 0.25), 0.0)
    else:
        weights = mask.astype(jnp.float32)
    log_w = jnp.where(weights > 0.0, jnp.log(jnp.maximum(weights, 1.0e-6)), jnp.float32(-1.0e30))
    picked = jax.random.categorical(rng_key, log_w, axis=-1).astype(jnp.int32)
    return jnp.where(jnp.any(mask, axis=-1), picked, jnp.int32(BNET_NOT_TENPAI))


def bnet_v73_log_prob(
    params: ParamsDict,
    cfg: BNetV73Config,
    enc_final: jax.Array,
    world_4x37: jax.Array,
    wait_u: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    *,
    b2_wait_logits: jax.Array | None = None,
    opp_riichi: jax.Array | None = None,
    genbutsu_mask: jax.Array | None = None,
    exhausted_mask: jax.Array | None = None,
    forbid_4x37: jax.Array | None = None,
    temperature: float = 1.0,
    wait_temperature: float = 1.0,
) -> BNetLogProbOutput:
    """Compute exact normalized `log q_phi(w, u | enc)` matching `bnet_v73_sample_worlds` 1:1."""
    del exhausted_mask
    B = world_4x37.shape[0]
    w_i = jnp.asarray(world_4x37, dtype=jnp.int32)
    r_i = jnp.rint(_f32(row_sums)).astype(jnp.int32)
    c_i = jnp.rint(_f32(col_sums)).astype(jnp.int32)
    u_i = jnp.clip(jnp.asarray(wait_u, dtype=jnp.int32), 0, BNET_NOT_TENPAI)
    rii_bm = (
        jnp.zeros((3, B), dtype=jnp.bool_)
        if opp_riichi is None
        else jnp.transpose(jnp.asarray(opp_riichi, dtype=jnp.bool_), (1, 0))
    )

    cond, sf_res, wcond = _encode_bnet_conditioning(
        params, cfg, enc_final, B, b2_wait_logits, None, False
    )
    inv_wt = 1.0 / max(float(wait_temperature), 1.0e-4)
    wait_lp35_bm, _ = _wait_log_probs_from_cond_bminor(
        params, cfg, wcond, u_i, rii_bm, genbutsu_mask, inv_wt
    )
    u_oh_bm = jax.nn.one_hot(jnp.transpose(u_i, (1, 0)), BNET_WAIT_CLASSES, axis=1, dtype=jnp.bool_)
    lp_wait = jnp.sum(jnp.where(u_oh_bm, wait_lp35_bm, jnp.float32(0.0)), axis=(0, 1))

    block_logits = _transformer_parallel(params, cfg, cond, _build_teacher_ctx_in(w_i, r_i, u_i))
    inv_t = jnp.float32(1.0 / max(float(temperature), 1.0e-4))
    logits_4x37 = (_block_logits_to_4x37(block_logits) + sf_res) * inv_t

    rem_before_4x37 = r_i[:, :, None] - (jnp.cumsum(w_i, axis=-1) - w_i)
    forb_b = None if forbid_4x37 is None else jnp.asarray(forbid_4x37, dtype=jnp.bool_)
    fut_sup = None if forbid_4x37 is None else _compute_future_supply_14(c_i, forbid_4x37)
    targ_lp, targ_ok = _face_target_log_probs_70(
        logits_4x37, rem_before_4x37, c_i, w_i, forb_b, fut_sup
    )
    lp_tiles = jnp.sum(jnp.where(targ_ok, targ_lp, jnp.float32(-jnp.inf)), axis=-1)
    return BNetLogProbOutput(
        log_prob=lp_wait + lp_tiles, log_prob_wait=lp_wait, log_prob_tiles=lp_tiles
    )


def bnet_v73_sample_worlds(
    params: ParamsDict,
    cfg: BNetV73Config,
    rng_key: jax.Array,
    enc_final: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    *,
    num_worlds_per_state: int = 1,
    b2_wait_logits: jax.Array | None = None,
    opp_riichi: jax.Array | None = None,
    genbutsu_mask: jax.Array | None = None,
    exhausted_mask: jax.Array | None = None,
    forbid_4x37: jax.Array | None = None,
    temperature: float = 1.0,
    wait_temperature: float = 1.0,
) -> BNetSampleOutput:
    """Exact conserved 13-step AR sampler (`lax.scan`) returning worlds, waits, and exact log-probs."""
    enc_bf = lax.stop_gradient(_bf16(enc_final))
    K_per = int(num_worlds_per_state)
    K = enc_bf.shape[0] * K_per

    def _rep(arr: jax.Array) -> jax.Array:
        return arr if K_per == 1 else jnp.repeat(arr, K_per, axis=0)

    cond = _rep(
        _linear_bf16(_bf16(jnp.mean(enc_bf, axis=1, dtype=jnp.float32)), params["bnet.enc_proj"])
    )
    sf_res = _rep(_compute_sf_residual(params, cfg, enc_bf))
    wcond_in = _prepare_wait_cond(params, enc_bf, b2_wait_logits)
    wcond = (_rep(wcond_in[0]), _rep(wcond_in[1]), _rep(wcond_in[2]), _rep(wcond_in[3]))

    r_init = _rep(jnp.rint(_f32(row_sums)).astype(jnp.int32))
    c_all = _rep(jnp.rint(_f32(col_sums)).astype(jnp.int32))
    rii = (
        jnp.zeros((K, 3), dtype=jnp.bool_)
        if opp_riichi is None
        else _rep(jnp.asarray(opp_riichi, dtype=jnp.bool_))
    )
    gb = None if genbutsu_mask is None else _rep(jnp.asarray(genbutsu_mask, dtype=jnp.bool_))
    ex = None if exhausted_mask is None else _rep(jnp.asarray(exhausted_mask, dtype=jnp.bool_))
    forb = None if forbid_4x37 is None else _rep(jnp.asarray(forbid_4x37, dtype=jnp.bool_))
    fut_sup = None if forb is None else _compute_future_supply_14(c_all, forb)

    k_w0, k_w1, k_w2, k_blk = jax.random.split(rng_key, 4)
    inv_wt = 1.0 / max(float(wait_temperature), 1.0e-4)
    inv_t = jnp.float32(1.0 / max(float(temperature), 1.0e-4))

    valid35_bm = _riichi_wait_valid_mask_3_bminor(jnp.transpose(rii, (1, 0)), gb)
    lp0, _ = _wait_seat_logits(
        params, cfg, 0, wcond, None, None, rii, gb, ex, inv_wt, valid35_bm_z=valid35_bm[0]
    )
    u0 = jax.random.categorical(k_w0, lp0, axis=-1).astype(jnp.int32)
    lp1, _ = _wait_seat_logits(
        params, cfg, 1, wcond, u0, None, rii, gb, ex, inv_wt, valid35_bm_z=valid35_bm[1]
    )
    u1 = jax.random.categorical(k_w1, lp1, axis=-1).astype(jnp.int32)
    lp2, _ = _wait_seat_logits(
        params, cfg, 2, wcond, u0, u1, rii, gb, ex, inv_wt, valid35_bm_z=valid35_bm[2]
    )
    u2 = jax.random.categorical(k_w2, lp2, axis=-1).astype(jnp.int32)
    wait_u = jnp.stack([u0, u1, u2], axis=-1)
    lp_wait = (
        jnp.sum(
            jnp.where(
                jax.nn.one_hot(u0, BNET_WAIT_CLASSES, dtype=jnp.bool_), lp0, jnp.float32(0.0)
            ),
            axis=-1,
        )
        + jnp.sum(
            jnp.where(
                jax.nn.one_hot(u1, BNET_WAIT_CLASSES, dtype=jnp.bool_), lp1, jnp.float32(0.0)
            ),
            axis=-1,
        )
        + jnp.sum(
            jnp.where(
                jax.nn.one_hot(u2, BNET_WAIT_CLASSES, dtype=jnp.bool_), lp2, jnp.float32(0.0)
            ),
            axis=-1,
        )
    )

    wait_oh = jax.nn.one_hot(wait_u, BNET_WAIT_CLASSES, dtype=jnp.float32).reshape(
        K, BNET_WAIT_OH_DIM
    )
    blk_fids = jnp.asarray(_BLK_FACE_IDS_NP, dtype=jnp.int32)
    blk_sval = jnp.asarray(_BLK_SLOT_VALID_NP, dtype=jnp.bool_)
    comp175_k_bf16 = jnp.asarray(_COMP175_K_T_NP, dtype=jnp.bfloat16)

    kv0 = jnp.zeros((cfg.n_layers, cfg.n_heads, BNET_BLOCKS, cfg.head_dim, K), dtype=jnp.bfloat16)
    init_carry = (
        jnp.zeros((K, BNET_ZONES, BNET_FACES37), dtype=jnp.int32),
        jnp.zeros((K, BNET_ZONES, BNET_FACES37), dtype=jnp.float32),
        r_init,
        kv0,
        kv0,
        jnp.zeros((K,), dtype=jnp.float32),
    )

    def _scan_block(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        xs: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], None]:
        worlds, pref, rem, kv_k, kv_v, lp_acc = carry
        step_s, key_s = xs
        ctx_s = _bf16(
            jnp.concatenate(
                [pref.reshape(K, 148), _f32(rem) * jnp.float32(BNET_INV_MAX_REM), wait_oh], axis=-1
            )
        )
        logits16, kv_k, kv_v = _transformer_step_kv(params, cfg, step_s, cond, ctx_s, kv_k, kv_v)
        logits_4x4 = logits16.reshape(K, BNET_MAX_FACES_PER_BLOCK, BNET_ZONES)
        slot_keys = jax.random.split(key_s, BNET_MAX_FACES_PER_BLOCK)
        for i in range(BNET_MAX_FACES_PER_BLOCK):
            f_idx = blk_fids[step_s, i]
            s_val = blk_sval[step_s, i]
            c_f = jnp.where(s_val, c_all[:, f_idx], jnp.int32(0))
            ell_f = (logits_4x4[:, i, :] + sf_res[:, :, f_idx]) * inv_t
            face_lp35, _ = _face_composition_log_probs(
                ell_f,
                rem,
                c_f,
                None if forb is None else forb[:, :, f_idx],
                None if fut_sup is None else fut_sup[:, f_idx, :],
            )
            pick_k = jax.random.categorical(slot_keys[i], face_lp35, axis=-1).astype(jnp.int32)
            flat_oh = jax.nn.one_hot(
                jnp.clip(c_f, 0, 4) * BNET_MAX_COMPS + pick_k,
                5 * BNET_MAX_COMPS,
                dtype=jnp.bfloat16,
            )
            picked_c = jnp.rint(
                lax.dot_general(
                    flat_oh,
                    comp175_k_bf16,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            ).astype(jnp.int32)
            pick_oh = jax.nn.one_hot(pick_k, BNET_MAX_COMPS, dtype=jnp.bool_)
            picked_lp = jnp.sum(jnp.where(pick_oh, face_lp35, jnp.float32(0.0)), axis=-1)
            worlds = jnp.where(s_val, worlds.at[:, :, f_idx].set(picked_c), worlds)
            pref = jnp.where(
                s_val, pref.at[:, :, f_idx].set(_f32(picked_c) * jnp.float32(0.25)), pref
            )
            rem = jnp.where(s_val, rem - picked_c, rem)
            lp_acc = jnp.where(s_val, lp_acc + picked_lp, lp_acc)
        return (worlds, pref, rem, kv_k, kv_v, lp_acc), None

    (worlds, _, _, _, _, lp_tiles), _ = lax.scan(
        _scan_block,
        init_carry,
        (jnp.arange(BNET_BLOCKS, dtype=jnp.int32), jax.random.split(k_blk, BNET_BLOCKS)),
    )
    return BNetSampleOutput(
        worlds=worlds,
        wait_u=wait_u,
        log_prob=lp_wait + lp_tiles,
        log_prob_wait=lp_wait,
        log_prob_tiles=lp_tiles,
    )


def bnet_v73_loss(
    params: ParamsDict,
    cfg: BNetV73Config,
    enc_final: jax.Array,
    target_counts_4x37: jax.Array,
    wait_targets: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    *,
    b2_wait_logits: jax.Array | None = None,
    opp_riichi: jax.Array | None = None,
    genbutsu_mask: jax.Array | None = None,
    exhausted_mask: jax.Array | None = None,
    rng_key: jax.Array | None = None,
    is_training: bool = True,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Exact copy-conserved tile NLL + `2x` Riichi state upweight + `lambda_wait * L_CE(u_{0:2})`."""
    del exhausted_mask
    B = target_counts_4x37.shape[0]
    tgt_i = jnp.rint(_f32(target_counts_4x37)).astype(jnp.int32)
    r_i = jnp.rint(_f32(row_sums)).astype(jnp.int32)
    c_i = jnp.rint(_f32(col_sums)).astype(jnp.int32)
    u_i = jnp.clip(jnp.asarray(wait_targets, dtype=jnp.int32), 0, BNET_NOT_TENPAI)
    rii_bm = (
        jnp.zeros((3, B), dtype=jnp.bool_)
        if opp_riichi is None
        else jnp.transpose(jnp.asarray(opp_riichi, dtype=jnp.bool_), (1, 0))
    )
    any_rii = jnp.any(rii_bm, axis=0)
    state_w = jnp.where(any_rii, jnp.float32(cfg.riichi_loss_weight), jnp.float32(1.0))

    cond, sf_res, wcond = _encode_bnet_conditioning(
        params, cfg, enc_final, B, b2_wait_logits, rng_key, is_training
    )
    wait_lp35_bm, wait_valid35_bm = _wait_log_probs_from_cond_bminor(
        params, cfg, wcond, u_i, rii_bm, genbutsu_mask, 1.0
    )
    safe_wlp_bm = jnp.where(wait_valid35_bm, wait_lp35_bm, jnp.float32(0.0))
    u_bm = jnp.transpose(u_i, (1, 0))
    u_oh_bm = jax.nn.one_hot(u_bm, BNET_WAIT_CLASSES, axis=1, dtype=jnp.bool_)
    u_valid_bm = jnp.any(wait_valid35_bm & u_oh_bm, axis=1)
    u_lp_bm = jnp.sum(jnp.where(u_oh_bm & wait_valid35_bm, safe_wlp_bm, jnp.float32(0.0)), axis=1)
    wait_w_bm = state_w[None, :] * u_valid_bm.astype(jnp.float32)
    loss_wait = -jnp.sum(u_lp_bm * wait_w_bm) / jnp.maximum(jnp.sum(wait_w_bm), jnp.float32(1.0))

    pred_u_bm = jnp.argmax(wait_lp35_bm, axis=1)
    wait_acc = jnp.sum(((pred_u_bm == u_bm) & u_valid_bm).astype(jnp.float32)) / jnp.maximum(
        jnp.sum(u_valid_bm.astype(jnp.float32)), 1.0
    )
    rii_u_val_bm = rii_bm & u_valid_bm
    wait_rii_acc = jnp.sum(((pred_u_bm == u_bm) & rii_u_val_bm).astype(jnp.float32)) / jnp.maximum(
        jnp.sum(rii_u_val_bm.astype(jnp.float32)), 1.0
    )

    block_logits = _transformer_parallel(params, cfg, cond, _build_teacher_ctx_in(tgt_i, r_i, u_i))
    logits_4x37 = _block_logits_to_4x37(block_logits) + sf_res
    rem_before_4x37 = r_i[:, :, None] - (jnp.cumsum(tgt_i, axis=-1) - tgt_i)
    targ_lp, targ_ok = _face_target_log_probs_70(
        logits_4x37, rem_before_4x37, c_i, tgt_i, None, None
    )
    f_ok = targ_ok & (c_i > 0)
    f_lp = jnp.where(f_ok, targ_lp, jnp.float32(0.0))
    nll_state = -jnp.sum(f_lp, axis=-1)
    tiles_state = jnp.sum(jnp.where(f_ok, c_i, 0), axis=-1).astype(jnp.float32)
    loss_tiles = jnp.sum(nll_state * state_w) / jnp.maximum(jnp.sum(tiles_state * state_w), 1.0)
    raw_nll = jnp.sum(nll_state) / jnp.maximum(jnp.sum(tiles_state), 1.0)
    total_loss = loss_tiles + jnp.float32(cfg.lambda_wait) * loss_wait
    return total_loss, {
        "loss": total_loss,
        "loss_tiles": loss_tiles,
        "bnet_nll_per_tile": raw_nll,
        "loss_wait": loss_wait,
        "riichi_frac": jnp.mean(any_rii.astype(jnp.float32)),
        "wait_acc": wait_acc,
        "wait_riichi_acc": wait_rii_acc,
    }


def _bnet_param_allows_wd(key: str) -> bool:
    return not key.endswith(
        (
            ".ln1_g",
            ".ln2_g",
            ".lnf_g",
            ".bout",
            ".sf_bred",
            ".blk_pos",
            ".prev_emb",
            ".b_not_tenpai",
            ".b_face",
            ".b2_alpha",
        )
    )


def bnet_v73_train_step(
    state: BNetV73TrainState,
    cfg: BNetV73Config,
    *,
    enc_final: jax.Array,
    target_counts_4x37: jax.Array,
    wait_targets: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    rng_key: jax.Array,
    b2_wait_logits: jax.Array | None = None,
    opp_riichi: jax.Array | None = None,
    genbutsu_mask: jax.Array | None = None,
    exhausted_mask: jax.Array | None = None,
    lr: jax.Array | float = 6.0e-4,
    weight_decay: float = 1.0e-2,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1.0e-8,
    grad_clip: float = 1.0,
    ema_decay: float = 0.999,
) -> tuple[BNetV73TrainState, dict[str, jax.Array]]:
    """Pure-XLA AdamW + EMA optimization step for B-Net v7.3."""

    def _fn(p: ParamsDict) -> tuple[jax.Array, dict[str, jax.Array]]:
        return bnet_v73_loss(
            p,
            cfg,
            enc_final,
            target_counts_4x37,
            wait_targets,
            row_sums,
            col_sums,
            b2_wait_logits=b2_wait_logits,
            opp_riichi=opp_riichi,
            genbutsu_mask=genbutsu_mask,
            exhausted_mask=exhausted_mask,
            rng_key=rng_key,
            is_training=True,
        )

    (_, aux), grads = jax.value_and_grad(_fn, has_aux=True)(state.params)
    grad_norm = jnp.sqrt(
        jnp.maximum(sum((jnp.sum(g * g) for g in grads.values()), jnp.float32(0.0)), 0.0)
    )
    nonfinite = ~jnp.isfinite(grad_norm)
    clip = jnp.where(
        grad_norm > jnp.float32(grad_clip),
        jnp.float32(grad_clip) / jnp.maximum(grad_norm, 1.0e-12),
        1.0,
    )
    step_next = state.step + jnp.int32(1)
    step_f = step_next.astype(jnp.float32)
    bc1 = 1.0 - jnp.power(jnp.float32(beta1), step_f)
    bc2 = 1.0 - jnp.power(jnp.float32(beta2), step_f)
    lr_f = jnp.asarray(lr, dtype=jnp.float32)

    new_p, new_ema, new_m, new_v = {}, {}, {}, {}
    for k, w in state.params.items():
        g_c = grads[k] * clip
        m_n = jnp.float32(beta1) * state.adam_m[k] + jnp.float32(1.0 - beta1) * g_c
        v_n = jnp.float32(beta2) * state.adam_v[k] + jnp.float32(1.0 - beta2) * (g_c * g_c)
        wd = jnp.float32(weight_decay) if _bnet_param_allows_wd(k) else jnp.float32(0.0)
        w_n = w - lr_f * ((m_n / bc1) / (jnp.sqrt(v_n / bc2) + jnp.float32(eps)) + wd * w)
        w_out = jnp.where(nonfinite, w, w_n)
        new_p[k] = w_out
        new_m[k] = jnp.where(nonfinite, state.adam_m[k], m_n)
        new_v[k] = jnp.where(nonfinite, state.adam_v[k], v_n)
        new_ema[k] = jnp.where(
            nonfinite,
            state.ema_params[k],
            jnp.float32(ema_decay) * state.ema_params[k] + jnp.float32(1.0 - ema_decay) * w_out,
        )
    aux["grad_norm"] = grad_norm
    aux["nonfinite"] = nonfinite.astype(jnp.float32)
    return BNetV73TrainState(
        new_p, new_ema, new_m, new_v, jnp.where(nonfinite, state.step, step_next)
    ), aux


def save_bnet_v73_safetensors(
    path: str | Path,
    params: ParamsDict,
    cfg: BNetV73Config,
    *,
    wire_version: int = 6,
    raw_riichi_tenpai_rate: float | None = None,
    b2_wait_ece: float | None = None,
    opp_shanten_emd: float | None = None,
    bnet_nll_per_tile: float | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    """Atomically write B-Net v7.3 F32 safetensors with full P1-25 audit `__metadata__`."""

    def _fmt(val: float | None) -> str:
        return "nan" if (val is None or not math.isfinite(float(val))) else f"{float(val):.6f}"

    meta: dict[str, str] = {
        "wire_version": str(int(wire_version)),
        "bnet_version": "7.3",
        "enc_dim": str(cfg.enc_dim),
        "d_model": str(cfg.d_model),
        "n_layers": str(cfg.n_layers),
        "n_heads": str(cfg.n_heads),
        "ffn_dim": str(cfg.ffn_dim),
        "sf_rank": str(cfg.sf_rank),
        "n_blocks": str(cfg.n_blocks),
        "wait_rank": str(cfg.wait_rank),
        "wait_emb_dim": str(cfg.wait_emb_dim),
        "enable_seat_face_res": "true" if cfg.enable_seat_face_res else "false",
        "raw_riichi_tenpai_rate": _fmt(raw_riichi_tenpai_rate),
        "b2_wait_ece": _fmt(b2_wait_ece),
        "opp_shanten_emd": _fmt(opp_shanten_emd),
        "bnet_nll_per_tile": _fmt(bnet_nll_per_tile),
        "git_sha": get_git_sha(),
    }
    if extra_metadata:
        meta.update({str(k): str(v) for k, v in extra_metadata.items()})
    save_safetensors_numpy(path, params_to_numpy_f32(params), metadata=meta)


def load_bnet_v73_safetensors(
    path: str | Path, cfg: BNetV73Config | None = None, *, strict: bool = True
) -> tuple[ParamsDict, BNetV73Config, dict[str, str]]:
    """Load B-Net v7.3 parameters, reconstructed config, and `__metadata__`."""
    meta = load_safetensors_metadata(path)
    if "bnet_version" in meta and meta["bnet_version"] != "7.3":
        raise ValueError(f"Expected bnet_version='7.3', got {meta['bnet_version']!r} in {path}")
    resolved_cfg = cfg or BNetV73Config(
        enc_dim=int(meta.get("enc_dim", 384)),
        d_model=int(meta.get("d_model", 384)),
        n_layers=int(meta.get("n_layers", 3)),
        n_heads=int(meta.get("n_heads", 6)),
        ffn_dim=int(meta.get("ffn_dim", 768)),
        sf_rank=int(meta.get("sf_rank", 16)),
        n_blocks=int(meta.get("n_blocks", 12)),
        wait_rank=int(meta.get("wait_rank", 32)),
        wait_emb_dim=int(meta.get("wait_emb_dim", 64)),
        enable_seat_face_res=meta.get("enable_seat_face_res", "true").lower() == "true",
    )
    raw = st_load_numpy(str(path))
    specs = expected_bnet_v73_specs(resolved_cfg)
    missing = [k for k in specs if k not in raw]
    extra = [k for k in raw if k not in specs]
    if strict and (missing or extra):
        raise KeyError(
            f"B-Net v7.3 key mismatch in {path}: missing={missing[:6]}, extra={extra[:6]}"
        )
    params: ParamsDict = {}
    for k, shape in specs.items():
        if k not in raw:
            continue
        arr = raw[k]
        if arr.dtype != np.float32 or tuple(arr.shape) != shape:
            raise ValueError(f"B-Net {k!r} mismatch: ({arr.shape}, {arr.dtype}) != ({shape}, f32)")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in B-Net tensor {k!r} ({path})")
        params[k] = jnp.asarray(np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32)
    return params, resolved_cfg, meta
