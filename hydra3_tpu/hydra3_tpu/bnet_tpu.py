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
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from safetensors.numpy import load_file as st_load_numpy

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
) = _build_static_tables()
_FACE37_TO_TOK34_NP: np.ndarray = np.asarray(FACE37_TO_TOK34, dtype=np.int32)
_FACE37_IS_RED_NP: np.ndarray = (np.arange(BNET_FACES37, dtype=np.int32) >= 34).astype(np.int32)
_BLOCK_PREFIX_MASK_NP: np.ndarray = (
    np.arange(BNET_FACES37, dtype=np.int32)[None, :]
    < np.asarray(BLOCK_STARTS, dtype=np.int32)[:, None]
)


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


def _linear_bf16_f32(x: jax.Array, w: jax.Array) -> jax.Array:
    return lax.dot_general(
        _bf16(x), _bf16(w), (((x.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )


def _rmsnorm(x: jax.Array, gamma: jax.Array, eps: float) -> jax.Array:
    xf = _f32(x)
    return _bf16(
        xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps)) * _f32(gamma)
    )


def _masked_log_softmax(logits: jax.Array, valid_mask: jax.Array) -> jax.Array:
    """Zero-NaN-gradient masked log-softmax returning `-inf` on invalid entries."""
    safe_in = jnp.where(valid_mask, logits, jnp.float32(-1.0e30))
    mx = jnp.max(safe_in, axis=-1, keepdims=True)
    exp_v = jnp.where(
        valid_mask, jnp.exp(jnp.where(valid_mask, logits - mx, jnp.float32(-1.0e30))), 0.0
    )
    log_z = mx + jnp.log(jnp.maximum(jnp.sum(exp_v, axis=-1, keepdims=True), jnp.float32(1.0e-30)))
    return jnp.where(valid_mask, logits - log_z, jnp.float32(-jnp.inf))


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
    mask = jax.random.bernoulli(rng_key, p=keep_p, shape=enc.shape)
    return _bf16(jnp.where(mask, _f32(enc) * jnp.float32(1.0 / keep_p), jnp.float32(0.0)))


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


def _riichi_wait_valid_mask(
    opp_riichi_z: jax.Array, genbutsu_z: jax.Array | None, exhausted: jax.Array | None
) -> jax.Array:
    """Return `[B, 35]` bool mask: for Riichi seats, hard-forbids `34` + genbutsu + exhausted."""
    B = opp_riichi_z.shape[0]
    gb = (
        jnp.zeros((B, 34), dtype=jnp.bool_)
        if genbutsu_z is None
        else jnp.asarray(genbutsu_z, dtype=jnp.bool_)
    )
    ex = (
        jnp.zeros((B, 34), dtype=jnp.bool_)
        if exhausted is None
        else jnp.asarray(exhausted, dtype=jnp.bool_)
    )
    primary = ~(gb | ex)
    fb1 = ~gb
    valid34 = jnp.where(
        jnp.any(primary, axis=-1, keepdims=True),
        primary,
        jnp.where(jnp.any(fb1, axis=-1, keepdims=True), fb1, jnp.ones((B, 34), dtype=jnp.bool_)),
    )
    riichi_35 = jnp.concatenate([valid34, jnp.zeros((B, 1), dtype=jnp.bool_)], axis=-1)
    return jnp.where(
        opp_riichi_z[:, None], riichi_35, jnp.ones((B, BNET_WAIT_CLASSES), dtype=jnp.bool_)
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
) -> tuple[jax.Array, jax.Array]:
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
    raw35 = (jnp.concatenate([face_l, nt], axis=-1) + pair_add) * jnp.float32(inv_temp)
    gb_z = None if genbutsu_mask is None else genbutsu_mask[:, seat_z, :]
    valid35 = _riichi_wait_valid_mask(opp_riichi[:, seat_z], gb_z, exhausted_mask)
    return _masked_log_softmax(raw35, valid35), valid35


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
    B = enc_bf16.shape[0]
    rii = (
        jnp.zeros((B, 3), dtype=jnp.bool_)
        if opp_riichi is None
        else jnp.asarray(opp_riichi, dtype=jnp.bool_)
    )
    u = jnp.clip(jnp.asarray(wait_u, dtype=jnp.int32), 0, BNET_NOT_TENPAI)
    inv_t = 1.0 / max(float(temperature), 1.0e-4)
    wcond = _prepare_wait_cond(params, enc_bf16, b2_wait_logits)
    lp0, v0 = _wait_seat_logits(
        params, cfg, 0, wcond, None, None, rii, genbutsu_mask, exhausted_mask, inv_t
    )
    lp1, v1 = _wait_seat_logits(
        params, cfg, 1, wcond, u[:, 0], None, rii, genbutsu_mask, exhausted_mask, inv_t
    )
    lp2, v2 = _wait_seat_logits(
        params, cfg, 2, wcond, u[:, 0], u[:, 1], rii, genbutsu_mask, exhausted_mask, inv_t
    )
    return jnp.stack([lp0, lp1, lp2], axis=1), jnp.stack([v0, v1, v2], axis=1)


def _ffn_residual(params: ParamsDict, pre: str, x: jax.Array, eps: float) -> jax.Array:
    h2 = _rmsnorm(x, params[pre + "ln2_g"], eps)
    gate, up = jnp.split(_linear_bf16_f32(h2, params[pre + "wup"]), 2, axis=-1)
    return _bf16(_f32(x) + _linear_bf16_f32(_bf16(jax.nn.silu(gate) * up), params[pre + "wdown"]))


def _transformer_parallel(
    params: ParamsDict, cfg: BNetV73Config, cond_bf16: jax.Array, ctx_in_bf16: jax.Array
) -> jax.Array:
    B, D, H, HD = cond_bf16.shape[0], cfg.d_model, cfg.n_heads, cfg.head_dim
    scale = jnp.float32(1.0 / math.sqrt(float(HD)))
    causal = jnp.tril(jnp.ones((BNET_BLOCKS, BNET_BLOCKS), dtype=jnp.bool_))[None, None, :, :]
    ctx_p = _bf16(_linear_bf16_f32(ctx_in_bf16, params["bnet.ctx_proj"]))
    x = _bf16(
        _f32(cond_bf16)[:, None, :] + _f32(ctx_p) + _f32(_bf16(params["bnet.blk_pos"]))[None, :, :]
    )
    for l in range(cfg.n_layers):
        pre = f"bnet.l{l}."
        h = _rmsnorm(x, params[pre + "ln1_g"], cfg.rms_eps)
        qkv = _bf16(_linear_bf16_f32(h, params[pre + "wqkv"])).reshape(B, BNET_BLOCKS, 3, H, HD)
        scores = jnp.einsum("bqhd,bkhd->bhqk", _f32(qkv[:, :, 0]), _f32(qkv[:, :, 1])) * scale
        probs = jnp.exp(_masked_log_softmax(scores, causal))
        attn = _bf16(
            jnp.einsum("bhqk,bkhd->bqhd", probs, _f32(qkv[:, :, 2])).reshape(B, BNET_BLOCKS, D)
        )
        x = _ffn_residual(
            params, pre, _bf16(_f32(x) + _linear_bf16_f32(attn, params[pre + "wo"])), cfg.rms_eps
        )
    xf = _rmsnorm(x, params["bnet.lnf_g"], cfg.rms_eps)
    return _linear_bf16_f32(xf, params["bnet.wout"]) + _f32(params["bnet.bout"])[None, None, :]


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
    valid_t = (jnp.arange(BNET_BLOCKS, dtype=jnp.int32) <= step_s)[None, None, :]
    ctx_p = _bf16(_linear_bf16_f32(ctx_s_bf16, params["bnet.ctx_proj"]))
    x = _bf16(_f32(cond_bf16) + _f32(ctx_p) + _f32(_bf16(params["bnet.blk_pos"])[step_s])[None, :])
    for l in range(cfg.n_layers):
        pre = f"bnet.l{l}."
        h = _rmsnorm(x, params[pre + "ln1_g"], cfg.rms_eps)
        qkv = _bf16(_linear_bf16_f32(h, params[pre + "wqkv"])).reshape(K, 3, H, HD)
        kv_k = kv_k.at[l, :, step_s, :, :].set(qkv[:, 1])
        kv_v = kv_v.at[l, :, step_s, :, :].set(qkv[:, 2])
        scores = jnp.einsum("bhd,bthd->bht", _f32(qkv[:, 0]), _f32(kv_k[l])) * scale
        probs = jnp.exp(_masked_log_softmax(scores, valid_t))
        attn = _bf16(jnp.einsum("bht,bthd->bhd", probs, _f32(kv_v[l])).reshape(K, D))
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


def _face_composition_log_probs(
    logits4: jax.Array,
    rem4: jax.Array,
    copies: jax.Array,
    forbid4: jax.Array | None,
    fut_supply14: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Exact Fisher-hypergeometric log-probs `[..., 35]` and valid mask `[..., 35]`."""
    c_clamped = jnp.clip(copies, 0, 4)
    comps = jnp.asarray(_COMP_TABLE_NP, dtype=jnp.int32)[c_clamped]
    valid_c = jnp.asarray(_COMP_VALID_NP, dtype=jnp.bool_)[c_clamped]
    rem_after = rem4[..., None, :] - comps
    base_ok = valid_c & jnp.all(rem_after >= 0, axis=-1)
    if forbid4 is not None and fut_supply14 is not None:
        forb_ok = jnp.all((comps == 0) | (~forbid4[..., None, :]), axis=-1)
        sub_sums = jnp.einsum(
            "...cz,mz->...cm",
            jnp.maximum(rem_after, 0),
            jnp.asarray(_SUBSET_MASK_14_NP, dtype=jnp.int32),
        )
        strict_ok = base_ok & forb_ok & jnp.all(sub_sums <= fut_supply14[..., None, :], axis=-1)
        ok = jnp.where(jnp.any(strict_ok, axis=-1, keepdims=True), strict_ok, base_ok)
    else:
        ok = base_ok
    lc = jnp.asarray(_LOG_COMB_NP, dtype=jnp.float32)[
        jnp.clip(rem4, 0, BNET_MAX_REM)[..., None, :], comps
    ]
    log_w = jnp.sum(lc + comps.astype(jnp.float32) * logits4[..., None, :], axis=-1)
    return _masked_log_softmax(log_w, ok), ok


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
    enc_bf = lax.stop_gradient(_bf16(enc_final))
    w_i = jnp.asarray(world_4x37, dtype=jnp.int32)
    r_i = jnp.rint(_f32(row_sums)).astype(jnp.int32)
    c_i = jnp.rint(_f32(col_sums)).astype(jnp.int32)
    u_i = jnp.clip(jnp.asarray(wait_u, dtype=jnp.int32), 0, BNET_NOT_TENPAI)

    wait_lp35, _ = bnet_v73_wait_log_probs(
        params,
        cfg,
        enc_bf,
        u_i,
        b2_wait_logits=b2_wait_logits,
        opp_riichi=opp_riichi,
        genbutsu_mask=genbutsu_mask,
        exhausted_mask=exhausted_mask,
        temperature=wait_temperature,
    )
    lp_wait = jnp.sum(jnp.take_along_axis(wait_lp35, u_i[..., None], axis=-1)[..., 0], axis=-1)

    cond = _bf16(_linear_bf16_f32(_bf16(jnp.mean(_f32(enc_bf), axis=1)), params["bnet.enc_proj"]))
    block_logits = _transformer_parallel(params, cfg, cond, _build_teacher_ctx_in(w_i, r_i, u_i))
    sf_res = _compute_sf_residual(params, cfg, enc_bf)
    inv_t = jnp.float32(1.0 / max(float(temperature), 1.0e-4))
    logits_f4 = jnp.swapaxes(_block_logits_to_4x37(block_logits) + sf_res, 1, 2) * inv_t

    rem_before = jnp.swapaxes(r_i[:, :, None] - (jnp.cumsum(w_i, axis=-1) - w_i), 1, 2)
    forb_f4 = (
        None
        if forbid_4x37 is None
        else jnp.swapaxes(jnp.asarray(forbid_4x37, dtype=jnp.bool_), 1, 2)
    )
    fut_sup = None if forbid_4x37 is None else _compute_future_supply_14(c_i, forbid_4x37)
    face_lp35, _ = _face_composition_log_probs(logits_f4, rem_before, c_i, forb_f4, fut_sup)

    wc = jnp.clip(w_i, 0, 4)
    comp_idx = jnp.asarray(_COMP_IDX_LUT_NP, dtype=jnp.int32)[
        wc[:, 0], wc[:, 1], wc[:, 2], wc[:, 3]
    ]
    lp_tiles = jnp.sum(
        jnp.take_along_axis(face_lp35, comp_idx[..., None], axis=-1)[..., 0], axis=-1
    )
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
        _bf16(_linear_bf16_f32(_bf16(jnp.mean(_f32(enc_bf), axis=1)), params["bnet.enc_proj"]))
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
    ar_k = jnp.arange(K, dtype=jnp.int32)

    lp0, _ = _wait_seat_logits(params, cfg, 0, wcond, None, None, rii, gb, ex, inv_wt)
    u0 = jax.random.categorical(k_w0, lp0, axis=-1).astype(jnp.int32)
    lp1, _ = _wait_seat_logits(params, cfg, 1, wcond, u0, None, rii, gb, ex, inv_wt)
    u1 = jax.random.categorical(k_w1, lp1, axis=-1).astype(jnp.int32)
    lp2, _ = _wait_seat_logits(params, cfg, 2, wcond, u0, u1, rii, gb, ex, inv_wt)
    u2 = jax.random.categorical(k_w2, lp2, axis=-1).astype(jnp.int32)
    wait_u = jnp.stack([u0, u1, u2], axis=-1)
    lp_wait = lp0[ar_k, u0] + lp1[ar_k, u1] + lp2[ar_k, u2]

    wait_oh = jax.nn.one_hot(wait_u, BNET_WAIT_CLASSES, dtype=jnp.float32).reshape(
        K, BNET_WAIT_OH_DIM
    )
    blk_fids = jnp.asarray(_BLK_FACE_IDS_NP, dtype=jnp.int32)
    blk_sval = jnp.asarray(_BLK_SLOT_VALID_NP, dtype=jnp.bool_)
    comp_tbl = jnp.asarray(_COMP_TABLE_NP, dtype=jnp.int32)

    kv0 = jnp.zeros((cfg.n_layers, K, BNET_BLOCKS, cfg.n_heads, cfg.head_dim), dtype=jnp.bfloat16)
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
            picked_c = comp_tbl[jnp.clip(c_f, 0, 4), pick_k]
            worlds = jnp.where(s_val, worlds.at[:, :, f_idx].set(picked_c), worlds)
            pref = jnp.where(
                s_val, pref.at[:, :, f_idx].set(_f32(picked_c) * jnp.float32(0.25)), pref
            )
            rem = jnp.where(s_val, rem - picked_c, rem)
            lp_acc = jnp.where(s_val, lp_acc + face_lp35[ar_k, pick_k], lp_acc)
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
    B = enc_final.shape[0]
    enc_bf = _apply_cond_dropout(enc_final, cfg.cond_dropout, rng_key, is_training)
    tgt_i = jnp.rint(_f32(target_counts_4x37)).astype(jnp.int32)
    r_i = jnp.rint(_f32(row_sums)).astype(jnp.int32)
    c_i = jnp.rint(_f32(col_sums)).astype(jnp.int32)
    u_i = jnp.clip(jnp.asarray(wait_targets, dtype=jnp.int32), 0, BNET_NOT_TENPAI)
    rii = (
        jnp.zeros((B, 3), dtype=jnp.bool_)
        if opp_riichi is None
        else jnp.asarray(opp_riichi, dtype=jnp.bool_)
    )
    any_rii = jnp.any(rii, axis=-1)
    state_w = jnp.where(any_rii, jnp.float32(cfg.riichi_loss_weight), jnp.float32(1.0))

    wait_lp35, wait_valid35 = bnet_v73_wait_log_probs(
        params,
        cfg,
        enc_bf,
        u_i,
        b2_wait_logits=b2_wait_logits,
        opp_riichi=rii,
        genbutsu_mask=genbutsu_mask,
        exhausted_mask=exhausted_mask,
    )
    safe_wlp = jnp.where(wait_valid35, wait_lp35, jnp.float32(0.0))
    u_valid = jnp.take_along_axis(wait_valid35, u_i[..., None], axis=-1)[..., 0]
    u_lp = jnp.where(
        u_valid, jnp.take_along_axis(safe_wlp, u_i[..., None], axis=-1)[..., 0], jnp.float32(0.0)
    )
    wait_w = state_w[:, None] * u_valid.astype(jnp.float32)
    loss_wait = -jnp.sum(u_lp * wait_w) / jnp.maximum(jnp.sum(wait_w), jnp.float32(1.0))

    pred_u = jnp.argmax(wait_lp35, axis=-1)
    wait_acc = jnp.sum(((pred_u == u_i) & u_valid).astype(jnp.float32)) / jnp.maximum(
        jnp.sum(u_valid.astype(jnp.float32)), 1.0
    )
    rii_u_val = rii & u_valid
    wait_rii_acc = jnp.sum(((pred_u == u_i) & rii_u_val).astype(jnp.float32)) / jnp.maximum(
        jnp.sum(rii_u_val.astype(jnp.float32)), 1.0
    )

    cond = _bf16(_linear_bf16_f32(_bf16(jnp.mean(_f32(enc_bf), axis=1)), params["bnet.enc_proj"]))
    block_logits = _transformer_parallel(params, cfg, cond, _build_teacher_ctx_in(tgt_i, r_i, u_i))
    logits_f4 = jnp.swapaxes(
        _block_logits_to_4x37(block_logits) + _compute_sf_residual(params, cfg, enc_bf), 1, 2
    )
    rem_before = jnp.swapaxes(r_i[:, :, None] - (jnp.cumsum(tgt_i, axis=-1) - tgt_i), 1, 2)
    face_lp35, face_valid35 = _face_composition_log_probs(logits_f4, rem_before, c_i, None, None)

    tc = jnp.clip(tgt_i, 0, 4)
    comp_idx = jnp.asarray(_COMP_IDX_LUT_NP, dtype=jnp.int32)[
        tc[:, 0], tc[:, 1], tc[:, 2], tc[:, 3]
    ]
    safe_flp = jnp.where(face_valid35, face_lp35, jnp.float32(0.0))
    f_ok = jnp.take_along_axis(face_valid35, comp_idx[..., None], axis=-1)[..., 0] & (c_i > 0)
    f_lp = jnp.where(
        f_ok, jnp.take_along_axis(safe_flp, comp_idx[..., None], axis=-1)[..., 0], jnp.float32(0.0)
    )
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
        "wire_version": "6",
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
