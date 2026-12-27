"""Path C1 3M-param InfoNCE World-Plausibility Rescorer (JAX / TPU v6e).

Scores `K` proposed conserved hidden worlds `[G, K, 4, 37]` conditioned on frozen Actor
public representations `encoded_hero [G, 39, actor_width]` in `< 1.5 ms/tick` at
`G=32, K_prop=192` on TPU `v6e-1`:
- Public context `[G, 39, actor_width]` is projected & refined ONCE per root `G`, and
  cross-attention `K_ctx, V_ctx` tensors are pre-projected ONCE per root `G` (never
  repeated `K` times across candidate worlds).
- Opponent hidden hands + wall + cross-opponent complement + structural hand summaries
  form a 128-wide MXU-aligned per-seat descriptor `[G, K, 3, 128]`.
- `depth=2` Pre-RMSNorm blocks alternate cross-attention into public `K_ctx, V_ctx`,
  3-seat opponent interaction self-attention (`[G*K, 3, 256]`) capturing joint 4-copy and
  cross-opponent coherence, and SwiGLU FFN (`256 -> 768 -> 256`), regularized with
  `dropout=0.2` (Ataraxos Table S11) during training for OOD opponent robustness.
- Mean-pooling the 3 opponent seat tokens yields scalar FP32 log-plausibility `[G, K]`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file as st_load_numpy

from .config import (
    SEQ_LEN,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    default_max_events_for_wire,
)
from .model import _bf16, _f32, _gemm_bf16, _gemm_bf16_to_f32, _rmsnorm_bf16
from .safetensors_io import (
    ParamsDict,
    count_params,
    get_git_sha,
    load_safetensors_metadata,
    params_to_numpy_f32,
    save_safetensors_numpy,
)

RESCORER_VERSION: str = "v7.2.2_c1"
WORLD_FEAT_DIM: int = 128
NUM_OPP_SEATS: int = 3
_TERM_HONOR_IDX: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


@dataclass(frozen=True)
class InfoNCERescorerConfig:
    """Configuration for the Path C1 ~3.1M-param InfoNCE World-Plausibility Rescorer."""

    actor_width: int = 512
    width: int = 256
    depth: int = 2
    heads: int = 4
    ff_dim: int = 768
    dropout: float = 0.2
    rms_eps: float = 1.0e-6
    use_physics_feats: bool = False

    def __post_init__(self) -> None:
        if self.width <= 0 or self.heads <= 0 or (self.width % self.heads) != 0:
            raise ValueError(
                f"width ({self.width}) must be positive and divisible by heads ({self.heads})"
            )
        if self.depth <= 0 or self.ff_dim <= 0 or self.actor_width <= 0:
            raise ValueError(
                f"actor_width={self.actor_width}, depth={self.depth}, ff_dim={self.ff_dim} "
                "must all be positive"
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must lie in [0.0, 1.0), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.width // self.heads


def expected_infonce_rescorer_specs(cfg: InfoNCERescorerConfig) -> dict[str, tuple[int, ...]]:
    """Return ordered `{key: shape}` parameter specification for the InfoNCE rescorer."""
    W = cfg.width
    F = cfg.ff_dim
    specs: dict[str, tuple[int, ...]] = {
        "ctx.w_in": (W, cfg.actor_width),
        "ctx.b_in": (W,),
        "ctx.pos_emb": (SEQ_LEN, W),
        "ctx.gamma_in": (W,),
        "ctx.gamma_ffn": (W,),
        "ctx.w_gate_up": (2 * F, W),
        "ctx.w_down": (W, F),
        "ctx.gamma_out": (W,),
        "world.w_in": (W, WORLD_FEAT_DIM),
        "world.b_in": (W,),
        "world.w_in2": (W, W),
        "world.b_in2": (W,),
        "world.seat_emb": (NUM_OPP_SEATS, W),
    }
    for l in range(cfg.depth):
        specs[f"layers.{l}.gamma_xattn_q"] = (W,)
        specs[f"layers.{l}.w_q"] = (W, W)
        specs[f"layers.{l}.w_kv"] = (2 * W, W)
        specs[f"layers.{l}.w_xattn_o"] = (W, W)
        specs[f"layers.{l}.gamma_sattn"] = (W,)
        specs[f"layers.{l}.w_qkv_seat"] = (3 * W, W)
        specs[f"layers.{l}.w_sattn_o"] = (W, W)
        specs[f"layers.{l}.gamma_ffn"] = (W,)
        specs[f"layers.{l}.w_gate_up"] = (2 * F, W)
        specs[f"layers.{l}.w_down"] = (W, F)
    specs["head.gamma"] = (W,)
    specs["head.w_mid"] = (W, W)
    specs["head.b_mid"] = (W,)
    specs["head.w_out"] = (W,)
    specs["head.b_out"] = (1,)
    return specs


def init_infonce_rescorer_params(
    cfg: InfoNCERescorerConfig, key: jax.Array
) -> dict[str, jax.Array]:
    """Initialize FP32 master parameters for the Path C1 InfoNCE world rescorer."""
    specs = expected_infonce_rescorer_specs(cfg)
    keys_list = list(specs)
    subkeys = jax.random.split(key, len(keys_list))
    res_scale = 1.0 / math.sqrt(2.0 * float(max(1, 3 * cfg.depth)))

    params: dict[str, jax.Array] = {}
    for k, sk in zip(keys_list, subkeys):
        shape = specs[k]
        leaf = k.rsplit(".", 1)[-1]
        if leaf == "gamma" or leaf.startswith("gamma_"):
            arr = jnp.ones(shape, dtype=jnp.float32)
        elif leaf.startswith("b_"):
            arr = jnp.zeros(shape, dtype=jnp.float32)
        elif leaf in ("pos_emb", "seat_emb") or k == "head.w_out":
            arr = jax.random.normal(sk, shape, dtype=jnp.float32) * jnp.float32(0.02)
        elif leaf in ("w_xattn_o", "w_sattn_o", "w_down"):
            std = res_scale / math.sqrt(float(shape[1]))
            arr = jax.random.normal(sk, shape, dtype=jnp.float32) * jnp.float32(std)
        else:
            fan_in = float(shape[1]) if len(shape) == 2 else float(shape[0])
            std = 1.0 / math.sqrt(fan_in)
            arr = jax.random.normal(sk, shape, dtype=jnp.float32) * jnp.float32(std)
        params[k] = arr
    return params


def infonce_param_allows_wd(key: str) -> bool:
    """Return True for 2D weight matrices; False for norms, biases, embeddings, and 1D readout."""
    leaf = key.rsplit(".", 1)[-1]
    if leaf == "gamma" or leaf.startswith("gamma_"):
        return False
    if leaf.startswith("b_"):
        return False
    return leaf not in ("pos_emb", "seat_emb", "w_out")


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def _sdpa_bf16(q: jax.Array, k: jax.Array, v: jax.Array, scale: float) -> jax.Array:
    """Multi-head scaled dot-product attention (`[B, Q/S, H, D]`) with pure BF16 MXU VJP."""
    q_bf = _bf16(q)
    k_bf = _bf16(k)
    v_bf = _bf16(v)
    scores = jnp.float32(scale) * jnp.einsum(
        "bqhd,bshd->bhqs", q_bf, k_bf, preferred_element_type=jnp.float32
    )
    probs_bf = _bf16(jax.nn.softmax(scores, axis=-1))
    out = jnp.einsum("bhqs,bshd->bqhd", probs_bf, v_bf, preferred_element_type=jnp.float32)
    return _bf16(out)


def _sdpa_bf16_fwd(q: jax.Array, k: jax.Array, v: jax.Array, scale: float):
    q_bf = _bf16(q)
    k_bf = _bf16(k)
    v_bf = _bf16(v)
    scores = jnp.float32(scale) * jnp.einsum(
        "bqhd,bshd->bhqs", q_bf, k_bf, preferred_element_type=jnp.float32
    )
    probs = jax.nn.softmax(scores, axis=-1)
    probs_bf = _bf16(probs)
    out = _bf16(jnp.einsum("bhqs,bshd->bqhd", probs_bf, v_bf, preferred_element_type=jnp.float32))
    res = (
        q_bf,
        k_bf,
        v_bf,
        probs,
        probs_bf,
        jnp.empty((0,), dtype=q.dtype),
        jnp.empty((0,), dtype=k.dtype),
        jnp.empty((0,), dtype=v.dtype),
    )
    return out, res


def _sdpa_bf16_bwd(scale: float, res, g_out: jax.Array):
    q_bf, k_bf, v_bf, probs, probs_bf, q_dt, k_dt, v_dt = res
    g_bf = _bf16(g_out)
    dv = jnp.einsum("bhqs,bqhd->bshd", probs_bf, g_bf, preferred_element_type=jnp.float32)
    dp = jnp.einsum("bqhd,bshd->bhqs", g_bf, v_bf, preferred_element_type=jnp.float32)
    dot = jnp.sum(probs * dp, axis=-1, keepdims=True)
    dlogits_bf = _bf16(probs * (dp - dot) * jnp.float32(scale))
    dq = jnp.einsum("bhqs,bshd->bqhd", dlogits_bf, k_bf, preferred_element_type=jnp.float32)
    dk = jnp.einsum("bhqs,bqhd->bshd", dlogits_bf, q_bf, preferred_element_type=jnp.float32)
    return dq.astype(q_dt.dtype), dk.astype(k_dt.dtype), dv.astype(v_dt.dtype)


_sdpa_bf16.defvjp(_sdpa_bf16_fwd, _sdpa_bf16_bwd)


def _apply_dropout(
    x: jax.Array,
    rate: float,
    rng: jax.Array | None,
) -> jax.Array:
    """Inverted dropout; exact no-op when `rate <= 0.0`."""
    if rate <= 0.0:
        return x
    if rng is None:
        raise ValueError("rng must be provided when dropout_rate > 0.0")
    keep_prob = float(1.0 - rate)
    keep = jax.random.bernoulli(rng, p=keep_prob, shape=x.shape)
    scale = jnp.asarray(1.0 / keep_prob, dtype=x.dtype)
    return jnp.where(keep, x * scale, jnp.zeros_like(x))


def _unpack_world_physics_u32(
    world_phys_u32: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unpack packed SWAR `world_phys_u32 [G, K, 3, 4]` into dense float32 physics tensors.

    Bit layout (exact ABI match to C++ `compute_world_physics_batch`):
    - `word0`: bits 0..31 -> `can_win_34[0..31]`
    - `word1`: bits 0..31 -> `legal_ron_34[0..31]`
    - `word2`:
      - bit 0..1: `can_win_34[32..33]`
      - bit 2..3: `legal_ron_34[32..33]`
      - bit 4: `is_tenpai`, bit 5: `is_furiten`, bit 6: `has_ron_yaku`, bit 7: `is_riichi_opp`
      - bits 8..15: `shanten`, bits 16..23: `wait_live`, bits 24..31: `dora_plus_red`
    - `word3`: packed omote-only Ron base-point fields (0 if no legal Ron; intentionally unused
      by this unpacker to preserve the existing InfoNCE checkpoint feature ABI):
      - bits 0..1: `max_ron_tier`, bits 2..3: `mean_ron_tier`
      - bits 4..13: `max_ron_bp_10`, bits 14..23: `mean_ron_bp_10`
      - bits 24..27: `n_lr_waits`, bit 28: `has_yakuman`, bits 29..31: reserved (0).

    Returns `(can_win_34 [G, K, 3, 34], legal_ron_34 [G, K, 3, 34], phys_scalars [G, K, 3, 6])`.
    """
    if world_phys_u32.ndim != 4 or world_phys_u32.shape[2:] != (NUM_OPP_SEATS, 4):
        raise ValueError(
            f"Expected world_phys_u32 [G, K, {NUM_OPP_SEATS}, 4], got {world_phys_u32.shape}"
        )
    u = world_phys_u32.astype(jnp.uint32)
    word0 = u[..., 0]
    word1 = u[..., 1]
    word2 = u[..., 2]

    shifts32 = jnp.arange(32, dtype=jnp.uint32)
    one = jnp.uint32(1)
    mask8 = jnp.uint32(0xFF)

    can_win_lo = ((word0[..., None] >> shifts32) & one).astype(jnp.float32)
    can_win_hi = ((word2[..., None] >> jnp.asarray((0, 1), dtype=jnp.uint32)) & one).astype(
        jnp.float32
    )
    can_win_34 = jnp.concatenate([can_win_lo, can_win_hi], axis=-1)

    legal_ron_lo = ((word1[..., None] >> shifts32) & one).astype(jnp.float32)
    legal_ron_hi = ((word2[..., None] >> jnp.asarray((2, 3), dtype=jnp.uint32)) & one).astype(
        jnp.float32
    )
    legal_ron_34 = jnp.concatenate([legal_ron_lo, legal_ron_hi], axis=-1)

    is_tenpai = (word2 >> jnp.uint32(4)) & one
    is_furiten = (word2 >> jnp.uint32(5)) & one
    has_ron_yaku = (word2 >> jnp.uint32(6)) & one
    shanten = (word2 >> jnp.uint32(8)) & mask8
    wait_live = (word2 >> jnp.uint32(16)) & mask8
    dora_plus_red = (word2 >> jnp.uint32(24)) & mask8

    phys_scalars = jnp.stack(
        [
            jnp.minimum(shanten.astype(jnp.float32), jnp.float32(7.0)) * jnp.float32(1.0 / 7.0),
            is_tenpai.astype(jnp.float32),
            is_furiten.astype(jnp.float32),
            jnp.minimum(wait_live.astype(jnp.float32), jnp.float32(32.0)) * jnp.float32(1.0 / 32.0),
            has_ron_yaku.astype(jnp.float32),
            jnp.minimum(dora_plus_red.astype(jnp.float32), jnp.float32(8.0))
            * jnp.float32(1.0 / 8.0),
        ],
        axis=-1,
    )
    return can_win_34, legal_ron_34, phys_scalars


def _build_world_seat_features(
    worlds_4x37: jax.Array,
    world_phys_u32: jax.Array | None = None,
    *,
    use_physics_feats: bool = False,
) -> jax.Array:
    """Build MXU-aligned `[G, K, 3, 128]` BF16 opponent+structural/physics descriptors."""
    w = worlds_4x37.astype(jnp.float32)
    opp = w[:, :, :3, :]  # [G, K, 3, 37]
    wall = w[:, :, 3:4, :]  # [G, K, 1, 37]

    # Fold red-5 copies (34, 35, 36) into standard faces (4, 13, 22) for shape features.
    c34 = jnp.concatenate(
        [
            opp[..., 0:4],
            opp[..., 4:5] + opp[..., 34:35],
            opp[..., 5:13],
            opp[..., 13:14] + opp[..., 35:36],
            opp[..., 14:22],
            opp[..., 22:23] + opp[..., 36:37],
            opp[..., 23:34],
        ],
        axis=-1,
    )  # [G, K, 3, 34]

    hand_raw = jnp.sum(opp, axis=-1, keepdims=True)
    hand_cnt = hand_raw * jnp.float32(1.0 / 14.0)
    wall_cnt = jnp.broadcast_to(
        jnp.sum(wall, axis=-1, keepdims=True) * jnp.float32(1.0 / 70.0), hand_cnt.shape
    )
    man_cnt = jnp.sum(c34[..., 0:9], axis=-1, keepdims=True) * jnp.float32(1.0 / 14.0)
    pin_cnt = jnp.sum(c34[..., 9:18], axis=-1, keepdims=True) * jnp.float32(1.0 / 14.0)
    sou_cnt = jnp.sum(c34[..., 18:27], axis=-1, keepdims=True) * jnp.float32(1.0 / 14.0)
    hon_cnt = jnp.sum(c34[..., 27:34], axis=-1, keepdims=True) * jnp.float32(1.0 / 14.0)

    term_hon_idx = jnp.asarray(_TERM_HONOR_IDX, dtype=jnp.int32)
    term_hon_raw = jnp.sum(jnp.take(c34, term_hon_idx, axis=-1), axis=-1, keepdims=True)
    term_hon_cnt = term_hon_raw * jnp.float32(1.0 / 14.0)
    simple_cnt = (hand_raw - term_hon_raw) * jnp.float32(1.0 / 14.0)

    pair_cnt = jnp.sum((c34 >= 2.0).astype(jnp.float32), axis=-1, keepdims=True) * jnp.float32(
        1.0 / 7.0
    )
    trip_cnt = jnp.sum((c34 >= 3.0).astype(jnp.float32), axis=-1, keepdims=True) * jnp.float32(
        1.0 / 4.0
    )
    quad_cnt = jnp.sum((c34 >= 4.0).astype(jnp.float32), axis=-1, keepdims=True) * jnp.float32(
        1.0 / 4.0
    )
    distinct_cnt = jnp.sum((c34 >= 1.0).astype(jnp.float32), axis=-1, keepdims=True) * jnp.float32(
        1.0 / 14.0
    )
    red5_cnt = jnp.sum(opp[..., 34:37], axis=-1, keepdims=True) * jnp.float32(1.0 / 3.0)

    suits_pres = (c34[..., 0:27] >= 1.0).reshape(c34.shape[:-1] + (3, 9))
    adj_conn = jnp.sum(
        (suits_pres[..., :, :-1] & suits_pres[..., :, 1:]).astype(jnp.float32),
        axis=(-2, -1),
    )[..., None] * jnp.float32(1.0 / 13.0)
    gap1_conn = jnp.sum(
        (suits_pres[..., :, :-2] & suits_pres[..., :, 2:]).astype(jnp.float32),
        axis=(-2, -1),
    )[..., None] * jnp.float32(1.0 / 13.0)

    hon_pairs = jnp.sum(
        (c34[..., 27:34] >= 2.0).astype(jnp.float32), axis=-1, keepdims=True
    ) * jnp.float32(1.0 / 4.0)
    hon_singles = jnp.sum(
        (c34[..., 27:34] == 1.0).astype(jnp.float32), axis=-1, keepdims=True
    ) * jnp.float32(1.0 / 7.0)

    inv4 = jnp.float32(0.25)
    scalar_feats = (
        hand_cnt,
        wall_cnt,
        man_cnt,
        pin_cnt,
        sou_cnt,
        hon_cnt,
        term_hon_cnt,
        simple_cnt,
        pair_cnt,
        trip_cnt,
        quad_cnt,
        distinct_cnt,
        red5_cnt,
        adj_conn,
        gap1_conn,
        hon_pairs,
        hon_singles,
    )
    if use_physics_feats:
        if world_phys_u32 is None:
            raise ValueError("use_physics_feats=True requires world_phys_u32 [G, K, 3, 4] uint32")
        if world_phys_u32.ndim != 4 or world_phys_u32.shape != (
            worlds_4x37.shape[0],
            worlds_4x37.shape[1],
            NUM_OPP_SEATS,
            4,
        ):
            raise ValueError(
                "Expected world_phys_u32 "
                f"{(worlds_4x37.shape[0], worlds_4x37.shape[1], NUM_OPP_SEATS, 4)}, "
                f"got {world_phys_u32.shape}"
            )
        can_win_34, legal_ron_34, phys_scalars = _unpack_world_physics_u32(world_phys_u32)
        feats = jnp.concatenate(
            [
                opp * inv4,  # 37
                can_win_34,  # 34
                legal_ron_34,  # 34
                phys_scalars,  # 6
                *scalar_feats,  # 17
            ],
            axis=-1,
        )
        return _bf16(feats)

    opp_total = jnp.sum(opp, axis=2, keepdims=True)  # [G, K, 1, 37]
    other_opp = opp_total - opp  # [G, K, 3, 37]
    wall_bcast = jnp.broadcast_to(wall, opp.shape)  # [G, K, 3, 37]
    feats = jnp.concatenate(
        [
            opp * inv4,  # 37
            wall_bcast * inv4,  # 37
            other_opp * inv4,  # 37
            *scalar_feats,  # 17
        ],
        axis=-1,
    )
    return _bf16(feats)


def _encode_public_context(
    params: ParamsDict,
    cfg: InfoNCERescorerConfig,
    encoded_hero: jax.Array,
) -> jax.Array:
    """Project and refine Hero public encoding `[G, 39, actor_width]` ONCE per root `G`."""
    eps = float(cfg.rms_eps)
    F = cfg.ff_dim
    ctx_lin = (
        _gemm_bf16_to_f32(encoded_hero, params["ctx.w_in"])
        + _f32(params["ctx.b_in"])[None, None, :]
        + _f32(params["ctx.pos_emb"])[None, :, :]
    )
    ctx = _rmsnorm_bf16(ctx_lin, params["ctx.gamma_in"], eps)
    ctx_ln = _rmsnorm_bf16(ctx, params["ctx.gamma_ffn"], eps)
    gu = _gemm_bf16(ctx_ln, params["ctx.w_gate_up"])
    act = _bf16(jax.nn.silu(_f32(gu[:, :, :F])) * _f32(gu[:, :, F : 2 * F]))
    delta = _gemm_bf16(act, params["ctx.w_down"])
    ctx = _bf16(_f32(ctx) + _f32(delta))
    return _rmsnorm_bf16(ctx, params["ctx.gamma_out"], eps)


def score_worlds(
    params: dict[str, jax.Array],
    cfg: InfoNCERescorerConfig,
    encoded_hero: jax.Array,  # [G, 39, actor_width] bf16/f32
    worlds_4x37: jax.Array,  # [G, K, 4, 37] uint8 (0..2 = opp hands, 3 = wall)
    world_phys_u32: jax.Array | None = None,  # [G, K, 3, 4] uint32 (if cfg.use_physics_feats)
    *,
    dropout_rate: float = 0.0,
    rng: jax.Array | None = None,
) -> jax.Array:
    """Score `[G, K]` candidate worlds given public Hero encoding -> `[G, K]` float32 scores."""
    if encoded_hero.ndim != 3 or encoded_hero.shape[1] != SEQ_LEN:
        raise ValueError(
            f"Expected encoded_hero [G, {SEQ_LEN}, {cfg.actor_width}], got {encoded_hero.shape}"
        )
    if encoded_hero.shape[2] != cfg.actor_width:
        raise ValueError(
            f"encoded_hero width {encoded_hero.shape[2]} != cfg.actor_width {cfg.actor_width}"
        )
    if worlds_4x37.ndim != 4 or worlds_4x37.shape[2:] != (4, 37):
        raise ValueError(f"Expected worlds_4x37 [G, K, 4, 37], got {worlds_4x37.shape}")
    G = int(encoded_hero.shape[0])
    if int(worlds_4x37.shape[0]) != G:
        raise ValueError(
            f"Batch mismatch: encoded_hero G={G} vs worlds_4x37 G={worlds_4x37.shape[0]}"
        )
    K = int(worlds_4x37.shape[1])
    W = cfg.width
    H = cfg.heads
    D_h = cfg.head_dim
    F = cfg.ff_dim
    eps = float(cfg.rms_eps)
    scale = 1.0 / math.sqrt(float(D_h))

    dr = float(dropout_rate)
    if dr < 0.0 or dr >= 1.0:
        raise ValueError(f"dropout_rate must lie in [0.0, 1.0), got {dr}")
    use_drop = dr > 0.0
    if use_drop:
        if rng is None:
            raise ValueError("rng must be provided when dropout_rate > 0.0")
        n_drops = 2 + 3 * cfg.depth
        drop_keys = list(jax.random.split(rng, n_drops))
    else:
        drop_keys = [None] * (2 + 3 * cfg.depth)
    dk_idx = 0

    # 1. Encode public context ONCE per root G (NOT repeated K times).
    ctx = _encode_public_context(params, cfg, encoded_hero)  # [G, 39, W] bf16

    # 2. Encode each proposed world's 3 opponent hands + wall/physics + summaries -> [G, K*3, W]
    seat_feats = _build_world_seat_features(
        worlds_4x37,
        world_phys_u32,
        use_physics_feats=cfg.use_physics_feats,
    )  # [G, K, 3, 128] bf16
    h0 = jax.nn.silu(
        _gemm_bf16_to_f32(seat_feats, params["world.w_in"])
        + _f32(params["world.b_in"])[None, None, None, :]
    )
    h1 = (
        _gemm_bf16_to_f32(_bf16(h0), params["world.w_in2"])
        + _f32(params["world.b_in2"])[None, None, None, :]
        + _f32(params["world.seat_emb"])[None, None, :, :]
    )
    h = _bf16(h1).reshape(G, K * NUM_OPP_SEATS, W)
    h = _apply_dropout(h, dr, drop_keys[dk_idx])
    dk_idx += 1

    # 3. Depth blocks: cross-attn to pre-projected ctx K/V, 3-seat interaction self-attn, SwiGLU FFN
    for l in range(cfg.depth):
        # 3a. Cross-attention into public context (K_ctx, V_ctx projected ONCE per root G!)
        kv_ctx = _gemm_bf16(ctx, params[f"layers.{l}.w_kv"])  # [G, 39, 2W] bf16
        k_ctx = kv_ctx[:, :, :W].reshape(G, SEQ_LEN, H, D_h)
        v_ctx = kv_ctx[:, :, W : 2 * W].reshape(G, SEQ_LEN, H, D_h)

        h_xn = _rmsnorm_bf16(h, params[f"layers.{l}.gamma_xattn_q"], eps)
        q_x = _gemm_bf16(h_xn, params[f"layers.{l}.w_q"]).reshape(G, K * NUM_OPP_SEATS, H, D_h)
        x_out = _sdpa_bf16(q_x, k_ctx, v_ctx, scale).reshape(G, K * NUM_OPP_SEATS, W)
        x_proj = _gemm_bf16(x_out, params[f"layers.{l}.w_xattn_o"])
        x_proj = _apply_dropout(x_proj, dr, drop_keys[dk_idx])
        dk_idx += 1
        h = _bf16(_f32(h) + _f32(x_proj))

        # 3b. Lightweight 3-seat opponent interaction self-attention within each world [G*K, 3, W]
        h_seats = h.reshape(G * K, NUM_OPP_SEATS, W)
        h_sn = _rmsnorm_bf16(h_seats, params[f"layers.{l}.gamma_sattn"], eps)
        qkv_s = _gemm_bf16(h_sn, params[f"layers.{l}.w_qkv_seat"])  # [G*K, 3, 3W] bf16
        q_s = qkv_s[:, :, :W].reshape(G * K, NUM_OPP_SEATS, H, D_h)
        k_s = qkv_s[:, :, W : 2 * W].reshape(G * K, NUM_OPP_SEATS, H, D_h)
        v_s = qkv_s[:, :, 2 * W : 3 * W].reshape(G * K, NUM_OPP_SEATS, H, D_h)
        s_out = _sdpa_bf16(q_s, k_s, v_s, scale).reshape(G * K, NUM_OPP_SEATS, W)
        s_proj = _gemm_bf16(s_out, params[f"layers.{l}.w_sattn_o"]).reshape(G, K * NUM_OPP_SEATS, W)
        s_proj = _apply_dropout(s_proj, dr, drop_keys[dk_idx])
        dk_idx += 1
        h = _bf16(_f32(h) + _f32(s_proj))

        # 3c. SwiGLU FFN (256 -> 768 -> 256)
        h_fn = _rmsnorm_bf16(h, params[f"layers.{l}.gamma_ffn"], eps)
        gu_h = _gemm_bf16(h_fn, params[f"layers.{l}.w_gate_up"])  # [G, K*3, 2F] bf16
        ff_act = _bf16(jax.nn.silu(_f32(gu_h[:, :, :F])) * _f32(gu_h[:, :, F : 2 * F]))
        ff_out = _gemm_bf16(ff_act, params[f"layers.{l}.w_down"])
        ff_out = _apply_dropout(ff_out, dr, drop_keys[dk_idx])
        dk_idx += 1
        h = _bf16(_f32(h) + _f32(ff_out))

    # 4. Mean-pool 3 opponent seat tokens -> [G, K, W] -> scalar log-plausibility [G, K] FP32
    h_pool = _bf16(jnp.mean(_f32(h.reshape(G, K, NUM_OPP_SEATS, W)), axis=2))
    h_norm = _rmsnorm_bf16(h_pool, params["head.gamma"], eps)
    h_mid = _bf16(
        jax.nn.silu(
            _gemm_bf16_to_f32(h_norm, params["head.w_mid"])
            + _f32(params["head.b_mid"])[None, None, :]
        )
    )
    h_mid = _apply_dropout(h_mid, dr, drop_keys[dk_idx])
    w_out = _bf16(params["head.w_out"])[None, :]  # [1, W]
    scores = _gemm_bf16_to_f32(h_mid, w_out)[..., 0] + _f32(params["head.b_out"])[0]
    return scores.astype(jnp.float32)


def detect_duplicate_negatives(worlds_all: jax.Array) -> jax.Array:
    """Return `[G, K_neg]` bool mask where negative `k` equals true world `worlds_all[:, 0]`."""
    w_true = worlds_all[:, 0:1, :, :]
    w_neg = worlds_all[:, 1:, :, :]
    return jnp.all(w_neg == w_true, axis=(-2, -1))


def infonce_loss_and_metrics(
    scores: jax.Array,  # [G, 1 + K_neg] f32 (index 0 = w_true)
    *,
    score_offset: jax.Array | None = None,  # [G, 1 + K_neg] f32 (e.g. log_w_mis / log_w_base)
    world_valid: jax.Array | None = None,  # [G, 1 + K_neg] bool/u8
    dup_neg_mask: jax.Array | None = None,  # [G, K_neg] bool (True => duplicate of w_true)
    label_smoothing: float = 0.02,
    center_residual: bool = False,
    exclude_dup_neg: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Masked InfoNCE cross-entropy (`target=0`) with duplicate multiplicity preservation & stats.

    Default `exclude_dup_neg=False` preserves exact duplicate-of-positive multiplicity in the
    denominator (Report #6 §9.5, Lean Theorem #109) while still reporting `dup_neg_frac`
    telemetry; pass `exclude_dup_neg=True` only for legacy duplicate-exclusion ablations.

    When `score_offset` is provided, optimizes `s_total = stop_gradient(score_offset) + scores`
    so residual scoring trains with zero gradient flowing through the external offset. Requires
    pure cross-entropy (`label_smoothing == 0.0`) so residual scoring cannot shrink against the
    offset; set `center_residual=True` to zero-mean center `scores` over `cand_ok` (Theorem #11).
    """
    sc_res = scores.astype(jnp.float32)
    off: jax.Array | None = None
    if score_offset is not None:
        off = jax.lax.stop_gradient(score_offset.astype(jnp.float32))
        if off.shape != sc_res.shape:
            raise ValueError(
                f"score_offset shape {off.shape} must match scores shape {sc_res.shape}"
            )
        if float(label_smoothing) > 0.0:
            raise ValueError(
                "Residual InfoNCE with score_offset requires label_smoothing == 0.0 "
                f"(got {float(label_smoothing)!r}); non-zero smoothing shrinks the residual "
                "against the calibrated offset."
            )
    G, K_all = sc_res.shape
    if K_all < 2:
        raise ValueError(f"InfoNCE requires at least 2 candidates (1 true + >=1 neg), got {K_all}")
    K_neg = K_all - 1

    if world_valid is None:
        valid_cand = jnp.ones((G, K_all), dtype=jnp.bool_)
    else:
        valid_cand = world_valid.astype(jnp.bool_)

    dup_b: jax.Array | None = dup_neg_mask.astype(jnp.bool_) if dup_neg_mask is not None else None
    if dup_b is not None and bool(exclude_dup_neg):
        neg_ok = valid_cand[:, 1:] & (~dup_b)
    else:
        neg_ok = valid_cand[:, 1:]

    true_ok = valid_cand[:, 0]
    n_valid_neg = jnp.sum(neg_ok.astype(jnp.int32), axis=-1)  # [G]
    row_active = true_ok & (n_valid_neg >= jnp.int32(1))
    row_f = row_active.astype(jnp.float32)
    n_act = jnp.maximum(jnp.sum(row_f), jnp.float32(1.0))
    if dup_b is not None:
        dup_frac = jnp.sum(dup_b.astype(jnp.float32) * row_f[:, None]) / jnp.maximum(
            jnp.sum(row_f) * jnp.float32(dup_b.shape[1]), jnp.float32(1.0)
        )
    else:
        dup_frac = jnp.float32(0.0)
    cand_ok = jnp.concatenate([jnp.ones((G, 1), dtype=jnp.bool_), neg_ok], axis=1)
    cand_eff = cand_ok & row_active[:, None]
    neg_eff = neg_ok & row_active[:, None]
    n_cand_f = jnp.maximum(jnp.sum(cand_ok.astype(jnp.float32), axis=-1, keepdims=True), 1.0)

    if center_residual:
        r_mean = (
            jnp.sum(jnp.where(cand_eff, sc_res, jnp.float32(0.0)), axis=-1, keepdims=True)
            / n_cand_f
        )
        sc_res = jnp.where(cand_eff, sc_res - r_mean, jnp.float32(0.0))

    sc_raw = sc_res + off if off is not None else sc_res
    sc = jnp.where(cand_eff, sc_raw, jnp.float32(0.0))

    masked_sc = jnp.where(cand_ok, sc, jnp.float32(-1.0e30))
    mx = jnp.max(masked_sc, axis=-1, keepdims=True)
    shifted = jnp.where(cand_ok, sc - mx, jnp.float32(-1.0e30))
    ex = jnp.where(cand_ok, jnp.exp(jnp.maximum(shifted, jnp.float32(-80.0))), jnp.float32(0.0))
    sum_ex = jnp.maximum(jnp.sum(ex, axis=-1, keepdims=True), jnp.float32(1.0e-30))
    log_p = jnp.where(cand_ok, sc - (mx + jnp.log(sum_ex)), jnp.float32(0.0))
    probs = jnp.where(cand_ok, ex / sum_ex, jnp.float32(0.0))

    eps_ls = jnp.float32(max(0.0, min(0.5, float(label_smoothing))))
    is_pos = jax.nn.one_hot(jnp.zeros((G,), dtype=jnp.int32), K_all, dtype=jnp.float32)
    tgt = jnp.where(
        cand_ok,
        (jnp.float32(1.0) - eps_ls) * is_pos + eps_ls / n_cand_f,
        jnp.float32(0.0),
    )
    row_loss = -jnp.sum(tgt * log_p, axis=-1)  # [G]
    loss = jnp.sum(jnp.where(row_active, row_loss, jnp.float32(0.0))) / n_act

    # Exact 1-indexed rank of w_true among active candidates (ties broken conservatively)
    sc_true = sc[:, 0:1]
    n_ge = jnp.sum((neg_ok & (sc[:, 1:] >= sc_true)).astype(jnp.int32), axis=-1)
    true_rank = jnp.float32(1.0) + n_ge.astype(jnp.float32)
    top1 = (
        jnp.sum(jnp.where(row_active, (true_rank <= jnp.float32(1.0)).astype(jnp.float32), 0.0))
        / n_act
    )
    top5 = (
        jnp.sum(jnp.where(row_active, (true_rank <= jnp.float32(5.0)).astype(jnp.float32), 0.0))
        / n_act
    )
    top16 = (
        jnp.sum(jnp.where(row_active, (true_rank <= jnp.float32(16.0)).astype(jnp.float32), 0.0))
        / n_act
    )
    mean_rank = jnp.sum(jnp.where(row_active, true_rank, jnp.float32(0.0))) / n_act

    # Kish ESS / N_valid over the softmax posterior across valid candidates
    ess = jnp.float32(1.0) / jnp.maximum(jnp.sum(probs * probs, axis=-1), jnp.float32(1.0e-30))
    ess_frac_row = ess / n_cand_f[:, 0]
    ess_frac = jnp.sum(jnp.where(row_active, ess_frac_row, jnp.float32(0.0))) / n_act

    sc_neg_mean = jnp.sum(jnp.where(neg_eff, sc[:, 1:], jnp.float32(0.0))) / jnp.maximum(
        jnp.sum(neg_eff.astype(jnp.float32)), jnp.float32(1.0)
    )
    sc_true_mean = jnp.sum(jnp.where(row_active, sc[:, 0], jnp.float32(0.0))) / n_act
    sc_mean_all = jnp.sum(jnp.where(cand_eff, sc, jnp.float32(0.0))) / jnp.maximum(
        jnp.sum(cand_eff.astype(jnp.float32)), jnp.float32(1.0)
    )
    sc_var = jnp.sum(jnp.where(cand_eff, (sc - sc_mean_all) ** 2, jnp.float32(0.0))) / jnp.maximum(
        jnp.sum(cand_eff.astype(jnp.float32)), jnp.float32(1.0)
    )

    metrics = {
        "nce_loss": loss,
        "top1": top1,
        "top5": top5,
        "top16": top16,
        "mean_true_rank": mean_rank,
        "ess_frac": ess_frac,
        "dup_neg_frac": dup_frac,
        "valid_neg_mean": jnp.mean(n_valid_neg.astype(jnp.float32)),
        "active_rows": jnp.sum(row_f),
        "score_true_mean": sc_true_mean,
        "score_neg_mean": sc_neg_mean,
        "score_std": jnp.sqrt(jnp.maximum(sc_var, jnp.float32(0.0))),
        "k_neg": jnp.float32(K_neg),
    }
    return loss, metrics


class InfoNCEOptState(NamedTuple):
    """AdamW optimizer state for the Path C1 InfoNCE world rescorer."""

    step: jax.Array
    adam_m: ParamsDict
    adam_v: ParamsDict


def init_infonce_opt_state(params: ParamsDict) -> InfoNCEOptState:
    """Initialize zero FP32 AdamW first and second moment buffers."""
    return InfoNCEOptState(
        step=jnp.int32(0),
        adam_m={k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()},
        adam_v={k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()},
    )


def infonce_train_step(
    params: ParamsDict,
    opt_state: InfoNCEOptState,
    cfg: InfoNCERescorerConfig,
    encoded_hero: jax.Array,
    worlds_all: jax.Array,
    world_phys_u32: jax.Array | None = None,
    *,
    score_offset: jax.Array | None = None,
    world_valid: jax.Array | None = None,
    lr: jax.Array,
    rng: jax.Array | None = None,
    dropout_rate: float | None = None,
    label_smoothing: float = 0.02,
    center_residual: bool = False,
    exclude_dup_neg: bool = False,
    wd: float = 0.01,
    max_grad_norm: float = 1.0,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1.0e-8,
) -> tuple[ParamsDict, InfoNCEOptState, dict[str, jax.Array]]:
    """Run one masked InfoNCE AdamW step with duplicate multiplicity preservation & NaN skip."""
    dr = float(cfg.dropout if dropout_rate is None else dropout_rate)
    dup_neg = detect_duplicate_negatives(worlds_all)

    def _loss_fn(p: ParamsDict) -> tuple[jax.Array, dict[str, jax.Array]]:
        sc = score_worlds(
            p,
            cfg,
            encoded_hero,
            worlds_all,
            world_phys_u32=world_phys_u32,
            dropout_rate=dr,
            rng=rng,
        )
        return infonce_loss_and_metrics(
            sc,
            score_offset=score_offset,
            world_valid=world_valid,
            dup_neg_mask=dup_neg,
            label_smoothing=label_smoothing,
            center_residual=center_residual,
            exclude_dup_neg=exclude_dup_neg,
        )

    (_, metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)

    sum_sq = jnp.float32(0.0)
    has_nf = jnp.bool_(False)
    for g in grads.values():
        gf = g.astype(jnp.float32)
        has_nf = has_nf | (~jnp.all(jnp.isfinite(gf)))
        sum_sq = sum_sq + jnp.sum(gf * gf)
    has_nf = has_nf | (~jnp.isfinite(sum_sq))
    grad_norm = jnp.sqrt(jnp.maximum(sum_sq, jnp.float32(0.0)))

    max_gn = float(max_grad_norm)
    clip = jnp.where(
        has_nf,
        jnp.float32(0.0),
        jnp.where(
            (max_gn > 0.0) & (grad_norm > max_gn) & (grad_norm > 1.0e-12),
            jnp.float32(max_gn) / jnp.maximum(grad_norm, jnp.float32(1.0e-12)),
            jnp.float32(1.0),
        ),
    )

    step_next = opt_state.step + jnp.int32(1)
    step_out = jnp.where(has_nf, opt_state.step, step_next)
    t_f = jnp.maximum(step_next, jnp.int32(1)).astype(jnp.float32)
    bc1_inv = jnp.float32(1.0) / (jnp.float32(1.0) - (jnp.float32(beta1) ** t_f))
    bc2_inv = jnp.float32(1.0) / (jnp.float32(1.0) - (jnp.float32(beta2) ** t_f))
    lr_f = jnp.asarray(lr, dtype=jnp.float32)
    b1 = jnp.float32(beta1)
    b2 = jnp.float32(beta2)
    eps_f = jnp.float32(eps)

    new_params: ParamsDict = {}
    new_m: ParamsDict = {}
    new_v: ParamsDict = {}
    for k, w in params.items():
        wf = w.astype(jnp.float32)
        g = jnp.where(has_nf, jnp.float32(0.0), grads[k].astype(jnp.float32)) * clip
        m_n = b1 * opt_state.adam_m[k] + (jnp.float32(1.0) - b1) * g
        v_n = b2 * opt_state.adam_v[k] + (jnp.float32(1.0) - b2) * (g * g)
        wd_k = jnp.float32(wd) if infonce_param_allows_wd(k) else jnp.float32(0.0)
        upd = (m_n * bc1_inv) / (jnp.sqrt(v_n * bc2_inv) + eps_f) + wd_k * wf
        w_n = wf - lr_f * upd
        new_params[k] = jnp.where(has_nf, w, w_n.astype(w.dtype))
        new_m[k] = jnp.where(has_nf, opt_state.adam_m[k], m_n)
        new_v[k] = jnp.where(has_nf, opt_state.adam_v[k], v_n)

    metrics["grad_norm"] = grad_norm
    metrics["nonfinite"] = has_nf.astype(jnp.float32)
    return new_params, InfoNCEOptState(step=step_out, adam_m=new_m, adam_v=new_v), metrics


def _parse_bool_meta(val: str) -> bool:
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no", ""):
        return False
    raise ValueError(f"Invalid boolean metadata value: {val!r}")


def save_infonce_rescorer(
    path: str | Path,
    params: dict[str, jax.Array],
    cfg: InfoNCERescorerConfig,
    meta: dict[str, str] | None = None,
    wire_version: int | None = None,
    *,
    constructive_tenpai: bool | None = None,
    safebayes_residual_eta: float | None = None,
    exclude_dup_neg: bool | None = None,
    score_offset_mode: str | None = None,
) -> None:
    """Atomically write FP32 InfoNCE rescorer safetensors with full config metadata."""
    specs = expected_infonce_rescorer_specs(cfg)
    missing = [k for k in specs if k not in params]
    extra = [k for k in params if (not k.startswith("_")) and (k not in specs)]
    if missing or extra:
        raise KeyError(
            f"InfoNCE rescorer param key mismatch on save: missing={missing[:6]}, extra={extra[:6]}"
        )
    meta_in = meta or {}
    wv = (
        int(wire_version)
        if wire_version is not None
        else int(meta_in.get("wire_version", WIRE_VERSION_V72))
    )
    if wv not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
        raise ValueError(
            f"Unsupported wire_version={wv!r} on InfoNCE rescorer save "
            f"(expected {WIRE_VERSION_V72}, {WIRE_VERSION_V73}, or {WIRE_VERSION_V8})"
        )
    ct_bool = (
        bool(constructive_tenpai)
        if constructive_tenpai is not None
        else (
            _parse_bool_meta(meta_in["constructive_tenpai"])
            if "constructive_tenpai" in meta_in
            else False
        )
    )
    ex_dup_bool = (
        bool(exclude_dup_neg)
        if exclude_dup_neg is not None
        else (
            _parse_bool_meta(meta_in["exclude_dup_neg"]) if "exclude_dup_neg" in meta_in else False
        )
    )
    som_val = (
        str(score_offset_mode).strip()
        if score_offset_mode is not None
        else str(meta_in.get("score_offset_mode", "none")).strip()
    ) or "none"
    if som_val not in ("none", "log_w_mis_exact", "log_w_base_exact"):
        raise ValueError(
            f"Unsupported score_offset_mode={som_val!r} on InfoNCE rescorer save "
            "(expected 'none', 'log_w_mis_exact', or 'log_w_base_exact')"
        )
    eta_val = (
        float(safebayes_residual_eta)
        if safebayes_residual_eta is not None
        else float(meta_in.get("safebayes_residual_eta", "0.0"))
    )
    if not math.isfinite(eta_val):
        raise ValueError(
            f"safebayes_residual_eta must be finite on InfoNCE rescorer save, got {eta_val!r}"
        )
    if eta_val == 0.0:
        eta_val = 0.0

    np_dict = params_to_numpy_f32(params)
    for k, shape in specs.items():
        if tuple(np_dict[k].shape) != shape:
            raise ValueError(
                f"InfoNCE rescorer shape mismatch on save for {k!r}: {np_dict[k].shape} != {shape}"
            )

    full_meta: dict[str, str] = {
        "rescorer_version": RESCORER_VERSION,
        "actor_width": str(cfg.actor_width),
        "width": str(cfg.width),
        "depth": str(cfg.depth),
        "heads": str(cfg.heads),
        "ff_dim": str(cfg.ff_dim),
        "dropout": f"{float(cfg.dropout):.6f}",
        "rms_eps": f"{float(cfg.rms_eps):.12g}",
        "use_physics_feats": "1" if cfg.use_physics_feats else "0",
        "constructive_tenpai": "true" if ct_bool else "false",
        "exclude_dup_neg": "true" if ex_dup_bool else "false",
        "score_offset_mode": som_val,
        "safebayes_residual_eta": str(eta_val),
        "param_count": str(count_params(np_dict)),
        "git_sha": get_git_sha(),
    }
    if meta:
        full_meta.update({str(k): str(v) for k, v in meta.items()})
    full_meta["use_physics_feats"] = "1" if cfg.use_physics_feats else "0"
    full_meta["constructive_tenpai"] = "true" if ct_bool else "false"
    full_meta["exclude_dup_neg"] = "true" if ex_dup_bool else "false"
    full_meta["score_offset_mode"] = som_val
    full_meta["safebayes_residual_eta"] = str(eta_val)
    full_meta["wire_version"] = str(wv)
    full_meta["max_events"] = str(default_max_events_for_wire(wv))
    save_safetensors_numpy(path, np_dict, metadata=full_meta)


def load_infonce_rescorer(
    path: str | Path,
) -> tuple[dict[str, jax.Array], InfoNCERescorerConfig, dict[str, str]]:
    """Load InfoNCE rescorer parameters, reconstructed `InfoNCERescorerConfig`, and metadata."""
    meta = load_safetensors_metadata(path)
    if "rescorer_version" in meta and meta["rescorer_version"] != RESCORER_VERSION:
        raise ValueError(
            f"Unsupported rescorer_version={meta['rescorer_version']!r} in {path} "
            f"(expected {RESCORER_VERSION!r})"
        )
    cfg = InfoNCERescorerConfig(
        actor_width=int(meta.get("actor_width", 512)),
        width=int(meta.get("width", 256)),
        depth=int(meta.get("depth", 2)),
        heads=int(meta.get("heads", 4)),
        ff_dim=int(meta.get("ff_dim", 768)),
        dropout=float(meta.get("dropout", 0.2)),
        rms_eps=float(meta.get("rms_eps", 1.0e-6)),
        use_physics_feats=bool(int(meta.get("use_physics_feats", "0"))),
    )
    raw = st_load_numpy(str(path))
    specs = expected_infonce_rescorer_specs(cfg)
    missing = [k for k in specs if k not in raw]
    extra = [k for k in raw if k not in specs]
    if missing or extra:
        raise KeyError(
            f"InfoNCE rescorer key mismatch in {path}: missing={missing[:6]}, extra={extra[:6]}"
        )
    params: dict[str, jax.Array] = {}
    for k, shape in specs.items():
        arr = raw[k]
        if arr.dtype != np.float32 or tuple(arr.shape) != shape:
            raise ValueError(
                f"InfoNCE tensor {k!r} mismatch in {path}: ({arr.shape}, {arr.dtype}) != "
                f"({shape}, float32)"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in InfoNCE tensor {k!r} ({path})")
        params[k] = jnp.asarray(np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32)
    return params, cfg, meta
