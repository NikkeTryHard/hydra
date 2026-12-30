from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp

from ..config import SEQ_LEN
from ..model import _bf16, _f32, _gemm_bf16, _gemm_bf16_to_f32, _rmsnorm_bf16
from ..safetensors_io import ParamsDict
from .config import (
    _TERM_HONOR_IDX,
    NUM_OPP_SEATS,
    InfoNCERescorerConfig,
)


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
