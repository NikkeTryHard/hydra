"""Stateless 25D Markov 24-Perm H3GRP2 V_GRP Value Model (JAX + C++ Binary ABI).

Implements the unified leak-free post-kyoku game-result predictor (`H3GRP2`):
- Strictly public 25D canonical features in initial-East-wind (`init_wind`) order.
- 2-hidden-layer SiLU MLP: `Linear(25, 128) -> SiLU -> Linear(128, 128) -> SiLU -> Linear(128, 24)`
  (`22,936` FP32 parameters, `91,772`-byte binary ABI matching C++ `H3Grp2Mlp` bit-for-bit).
- Exact Birkhoff-polytope projection from `Softmax(24)` via lexicographic `K_PERMS_24`
  into a guaranteed doubly-stochastic `[4, 4]` placement matrix repriceable under any utility.
- Online 1-step Markov Bellman TD(0) + terminal 24-perm cross-entropy recalibrator (AdamW + EMA).
"""

from __future__ import annotations

import contextlib
import math
import os
import struct
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file as st_load_numpy

from .config import UtilityMode, payoff_vector
from .safetensors_io import get_git_sha, load_safetensors_metadata, save_safetensors_numpy

H3GRP2_MAGIC: bytes = b"H3GRP2\x00\x00"
H3GRP2_VERSION: int = 1
H3GRP2_IN_DIM: int = 25
H3GRP2_H1: int = 128
H3GRP2_H2: int = 128
H3GRP2_OUT_DIM: int = 24
H3GRP2_HEADER_STRUCT: struct.Struct = struct.Struct("<5I")
H3GRP2_HEADER_BYTES: int = len(H3GRP2_MAGIC) + H3GRP2_HEADER_STRUCT.size  # 28 bytes
H3GRP2_PARAM_COUNT: int = (
    H3GRP2_H1 * H3GRP2_IN_DIM
    + H3GRP2_H1
    + H3GRP2_H2 * H3GRP2_H1
    + H3GRP2_H2
    + H3GRP2_OUT_DIM * H3GRP2_H2
    + H3GRP2_OUT_DIM
)  # 22,936 floats
H3GRP2_BIN_BYTES: int = H3GRP2_HEADER_BYTES + H3GRP2_PARAM_COUNT * 4  # 91,772 bytes
H3GRP2_SUDDEN_DEATH_ROUNDS: int = 4  # mahcu::kSuddenDeathRounds == kPlayers
H3GRP2_TARGET_SCORE: float = 30000.0  # mahcu::kTargetScore * 100

# Lexicographic permutations of (0, 1, 2, 3): K_PERMS_24[perm][rank0] = iw_seat.
# Matches hydra3_cpp/src/v71_grp_markov.cpp:33-39 bit-for-bit.
K_PERMS_24: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (0, 1, 3, 2),
    (0, 2, 1, 3),
    (0, 2, 3, 1),
    (0, 3, 1, 2),
    (0, 3, 2, 1),
    (1, 0, 2, 3),
    (1, 0, 3, 2),
    (1, 2, 0, 3),
    (1, 2, 3, 0),
    (1, 3, 0, 2),
    (1, 3, 2, 0),
    (2, 0, 1, 3),
    (2, 0, 3, 1),
    (2, 1, 0, 3),
    (2, 1, 3, 0),
    (2, 3, 0, 1),
    (2, 3, 1, 0),
    (3, 0, 1, 2),
    (3, 0, 2, 1),
    (3, 1, 0, 2),
    (3, 1, 2, 0),
    (3, 2, 0, 1),
    (3, 2, 1, 0),
)


def _build_perm24_matrix() -> np.ndarray:
    mat = np.zeros((H3GRP2_OUT_DIM, 4, 4), dtype=np.float32)
    for p_idx, perm in enumerate(K_PERMS_24):
        for rank0, iw_seat in enumerate(perm):
            mat[p_idx, iw_seat, rank0] = 1.0
    return mat


_PERM24_MAT_4X4_NP: np.ndarray = _build_perm24_matrix()
_K_PERMS_24_NP: np.ndarray = np.asarray(K_PERMS_24, dtype=np.int32)
_H3GRP2_SPEC: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("w1", (H3GRP2_H1, H3GRP2_IN_DIM)),
    ("b1", (H3GRP2_H1,)),
    ("w2", (H3GRP2_H2, H3GRP2_H1)),
    ("b2", (H3GRP2_H2,)),
    ("w3", (H3GRP2_OUT_DIM, H3GRP2_H2)),
    ("b3", (H3GRP2_OUT_DIM,)),
)


class H3Grp2Params(NamedTuple):
    """FP32 parameters for the stateless 25D Markov 24-perm H3GRP2 MLP."""

    w1: jax.Array  # [128, 25] f32
    b1: jax.Array  # [128] f32
    w2: jax.Array  # [128, 128] f32
    b2: jax.Array  # [128] f32
    w3: jax.Array  # [24, 128] f32
    b3: jax.Array  # [24] f32


class H3Grp2TrainState(NamedTuple):
    """AdamW + EMA recalibrator state for H3GRP2."""

    params: H3Grp2Params
    ema_params: H3Grp2Params
    adam_m: H3Grp2Params
    adam_v: H3Grp2Params
    step: jax.Array  # scalar int32


def perm4_to_index(perm: tuple[int, int, int, int] | list[int] | np.ndarray) -> int:
    """Map a 4-seat ranking permutation `perm[rank0] = seat` to its Lehmer index in `0..23`."""
    p0, p1, p2, p3 = int(perm[0]), int(perm[1]), int(perm[2]), int(perm[3])
    c0 = int(p1 < p0) + int(p2 < p0) + int(p3 < p0)
    c1 = int(p2 < p1) + int(p3 < p1)
    c2 = int(p3 < p2)
    return c0 * 6 + c1 * 2 + c2


def ranks4_to_perm_index(
    ranks4: jax.Array | np.ndarray,
    init_wind: jax.Array | np.ndarray | None = None,
) -> jax.Array:
    """Convert per-physical-seat `ranks4 [..., 4]` (`0..3`) to canonical `init_wind` perm index `0..23`."""
    r = jnp.asarray(ranks4, dtype=jnp.int32)
    lead = r.shape[:-1]
    iw = (
        jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), lead + (4,))
        if init_wind is None
        else jnp.broadcast_to(jnp.asarray(init_wind, dtype=jnp.int32), lead + (4,))
    )
    rank_eq = r[..., :, None] == jnp.arange(4, dtype=jnp.int32)
    perm_iw = jnp.sum(jnp.where(rank_eq, iw[..., :, None], 0), axis=-2)
    p0, p1, p2, p3 = perm_iw[..., 0], perm_iw[..., 1], perm_iw[..., 2], perm_iw[..., 3]
    c0 = (p1 < p0).astype(jnp.int32) + (p2 < p0).astype(jnp.int32) + (p3 < p0).astype(jnp.int32)
    c1 = (p2 < p1).astype(jnp.int32) + (p3 < p1).astype(jnp.int32)
    c2 = (p3 < p2).astype(jnp.int32)
    return c0 * 6 + c1 * 2 + c2


def init_wind_from_dealer(init_dealer: jax.Array | np.ndarray | int) -> jax.Array:
    """Derive `init_wind[..., 4]` (`phys -> (phys - init_dealer) % 4`) from initial East dealer."""
    d = jnp.asarray(init_dealer, dtype=jnp.int32)
    return (jnp.arange(4, dtype=jnp.int32) - d[..., None]) & 3


def encode_h3grp2_features(
    grand_kyoku: jax.Array | np.ndarray | float,
    honba: jax.Array | np.ndarray | float,
    kyotaku: jax.Array | np.ndarray | float,
    scores: jax.Array | np.ndarray,
    init_wind: jax.Array | np.ndarray | None = None,
    *,
    round_limit: int = 7,
    west_round_enabled: bool = True,
) -> jax.Array:
    """Encode strictly public post-kyoku state into canonical 25D `H3GRP2` features `[..., 25]` f32.

    Matches C++ `H3Grp2Mlp` bit-for-bit (`scores` in 1-point units, e.g. `25000.0`):
    `[gk/12, honba/8, kyotaku/4, (iw_sc-25000)/10000, (iw_sc-mean)/10000, oh(clamp(gk,0,11),12),
    is_west, is_all_last]`.
    """
    sc = jnp.asarray(scores, dtype=jnp.float32)
    lead = sc.shape[:-1]
    gk_f = jnp.broadcast_to(jnp.asarray(grand_kyoku, dtype=jnp.float32), lead)
    gk_i = jnp.broadcast_to(jnp.asarray(grand_kyoku, dtype=jnp.int32), lead)
    hb_f = jnp.broadcast_to(jnp.asarray(honba, dtype=jnp.float32), lead)
    ky_f = jnp.broadcast_to(jnp.asarray(kyotaku, dtype=jnp.float32), lead)

    if init_wind is None:
        iw_scores = sc
    else:
        iw = jnp.broadcast_to(jnp.asarray(init_wind, dtype=jnp.int32), lead + (4,))
        iw_scores = jnp.einsum("...p,...ps->...s", sc, jax.nn.one_hot(iw, 4, dtype=jnp.float32))

    sc_abs = (iw_scores - 25000.0) * (1.0 / 10000.0)
    sc_rel = (iw_scores - jnp.mean(iw_scores, axis=-1, keepdims=True)) * (1.0 / 10000.0)
    gk_oh = jax.nn.one_hot(jnp.clip(gk_i, 0, 11), 12, dtype=jnp.float32)

    if west_round_enabled:
        is_west = (gk_i >= (int(round_limit) + 1)).astype(jnp.float32)
        is_all_last = ((gk_i == int(round_limit)) | (gk_i >= (int(round_limit) + 4))).astype(
            jnp.float32
        )
    else:
        is_west = jnp.zeros(lead, dtype=jnp.float32)
        is_all_last = (gk_i == int(round_limit)).astype(jnp.float32)

    return jnp.concatenate(
        [
            (gk_f * (1.0 / 12.0))[..., None],
            (hb_f * (1.0 / 8.0))[..., None],
            (ky_f * (1.0 / 4.0))[..., None],
            sc_abs,
            sc_rel,
            gk_oh,
            is_west[..., None],
            is_all_last[..., None],
        ],
        axis=-1,
    )


h3grp2_featurize = encode_h3grp2_features


def scores_to_ranks4(
    scores: jax.Array | np.ndarray,
    init_wind: jax.Array | np.ndarray | None = None,
) -> jax.Array:
    """Compute exact 0..3 placement per physical seat matching C++ `agari_compute_rank`."""
    sc = jnp.asarray(scores, dtype=jnp.float32)
    lead = sc.shape[:-1]
    iw = (
        jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), lead + (4,))
        if init_wind is None
        else jnp.broadcast_to(jnp.asarray(init_wind, dtype=jnp.int32) & 3, lead + (4,))
    )
    q_idx = jnp.arange(4, dtype=jnp.int32)[:, None]
    p_idx = jnp.arange(4, dtype=jnp.int32)[None, :]
    s_q, s_p = sc[..., :, None], sc[..., None, :]
    w_q, w_p = iw[..., :, None], iw[..., None, :]
    tie_break = (w_q < w_p) | ((w_q == w_p) & (q_idx < p_idx))
    q_beats_p = (q_idx != p_idx) & ((s_q > s_p) | ((s_q == s_p) & tie_break))
    return jnp.sum(q_beats_p.astype(jnp.int32), axis=-2)


def agari_game_ends_jax(
    scores: jax.Array | np.ndarray,
    round_num: jax.Array | np.ndarray | int,
    *,
    init_wind: jax.Array | np.ndarray | None = None,
    dealer: jax.Array | np.ndarray | int | None = None,
    dealer_continues: jax.Array | np.ndarray | bool = False,
    round_limit: int = 7,
    west_round_enabled: bool = True,
    agariyame_enabled: bool = True,
    tobi_enabled: bool = True,
    target_score: float = H3GRP2_TARGET_SCORE,
) -> jax.Array:
    """Exact vectorized Layer-0 `agari_game_ends` matching `mahcu/agari_order_certified.hpp:115-143`."""
    sc = jnp.asarray(scores, dtype=jnp.float32)
    lead = sc.shape[:-1]
    rnd = jnp.broadcast_to(jnp.asarray(round_num, dtype=jnp.int32), lead)
    dc = jnp.broadcast_to(jnp.asarray(dealer_continues, dtype=jnp.bool_), lead)
    tobi_end = jnp.any(sc < 0.0, axis=-1) if tobi_enabled else jnp.zeros(lead, dtype=jnp.bool_)

    ranks4 = scores_to_ranks4(sc, init_wind=init_wind)
    if dealer is not None:
        dlr = jnp.broadcast_to(jnp.asarray(dealer, dtype=jnp.int32) & 3, lead)
        dlr_is_top = jnp.take_along_axis(ranks4, dlr[..., None], axis=-1)[..., 0] == 0
    else:
        iw = (
            jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), lead + (4,))
            if init_wind is None
            else jnp.broadcast_to(jnp.asarray(init_wind, dtype=jnp.int32) & 3, lead + (4,))
        )
        dlr_is_top = jnp.any((iw == (rnd & 3)[..., None]) & (ranks4 == 0), axis=-1)

    deal_passes = (~dc) | (dlr_is_top if agariyame_enabled else jnp.zeros(lead, dtype=jnp.bool_))
    final_round = rnd >= jnp.int32(round_limit)
    last_extra = rnd >= jnp.int32(int(round_limit) + H3GRP2_SUDDEN_DEATH_ROUNDS)
    best_sc = jnp.max(sc, axis=-1)
    if west_round_enabled:
        round_end = (last_extra & (~dc)) | (
            final_round & deal_passes & (best_sc >= jnp.float32(target_score))
        )
    else:
        round_end = final_round & deal_passes
    return tobi_end | round_end


def h3grp2_plackett_luce_probs24(
    grand_kyoku: jax.Array | np.ndarray | float,
    scores: jax.Array | np.ndarray,
    init_wind: jax.Array | np.ndarray | None = None,
    *,
    round_limit: int = 7,
    west_round_enabled: bool = True,
) -> jax.Array:
    """Analytical Plackett-Luce 24-perm baseline matching C++ unloaded `H3Grp2Mlp::eval_mlp_only`."""
    sc = jnp.asarray(scores, dtype=jnp.float32)
    lead = sc.shape[:-1]
    gk_f = jnp.broadcast_to(jnp.asarray(grand_kyoku, dtype=jnp.float32), lead)
    if init_wind is None:
        iw_scores = sc
    else:
        iw = jnp.broadcast_to(jnp.asarray(init_wind, dtype=jnp.int32) & 3, lead + (4,))
        iw_scores = jnp.einsum("...p,...ps->...s", sc, jax.nn.one_hot(iw, 4, dtype=jnp.float32))
    rl_i = int(round_limit)
    reg_end = float(rl_i + 1)
    max_end = float(rl_i + 1 + (H3GRP2_SUDDEN_DEATH_ROUNDS if west_round_enabled else 0))
    rem_k = jnp.where(
        gk_f <= float(rl_i),
        jnp.maximum(1.0, reg_end - gk_f),
        jnp.maximum(1.0, max_end - gk_f),
    )
    inv_t = 1.0 / (4500.0 * jnp.sqrt(rem_k))
    s_sc = (iw_scores - 25000.0) * inv_t[..., None]
    perms = jnp.asarray(_K_PERMS_24_NP, dtype=jnp.int32)
    p_sc = s_sc[..., perms]  # [..., 24, 4]
    log_p = jnp.zeros(lead + (H3GRP2_OUT_DIM,), dtype=jnp.float32)
    for rk in range(3):
        rem_s = p_sc[..., rk:]
        mx = jnp.max(rem_s, axis=-1, keepdims=True)
        lse = mx[..., 0] + jnp.log(jnp.maximum(jnp.sum(jnp.exp(rem_s - mx), axis=-1), 1.0e-30))
        log_p = log_p + (p_sc[..., rk] - lse)
    return jax.nn.softmax(log_p, axis=-1)


def init_h3grp2_params(seed: int = 42) -> H3Grp2Params:
    """Initialize FP32 H3GRP2 MLP parameters (near-uniform output head)."""
    rng = np.random.default_rng(int(seed))
    w1 = rng.normal(0.0, math.sqrt(2.0 / H3GRP2_IN_DIM), (H3GRP2_H1, H3GRP2_IN_DIM))
    w2 = rng.normal(0.0, math.sqrt(2.0 / H3GRP2_H1), (H3GRP2_H2, H3GRP2_H1))
    w3 = rng.normal(0.0, 0.02, (H3GRP2_OUT_DIM, H3GRP2_H2))
    return H3Grp2Params(
        w1=jnp.asarray(w1, dtype=jnp.float32),
        b1=jnp.zeros((H3GRP2_H1,), dtype=jnp.float32),
        w2=jnp.asarray(w2, dtype=jnp.float32),
        b2=jnp.zeros((H3GRP2_H2,), dtype=jnp.float32),
        w3=jnp.asarray(w3, dtype=jnp.float32),
        b3=jnp.zeros((H3GRP2_OUT_DIM,), dtype=jnp.float32),
    )


def init_h3grp2_state(seed: int = 42) -> H3Grp2TrainState:
    """Create initial `H3Grp2TrainState` with zeroed AdamW moments and synced EMA copy."""
    params = init_h3grp2_params(seed=seed)
    zeros = jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), params)
    return H3Grp2TrainState(
        params=params, ema_params=params, adam_m=zeros, adam_v=zeros, step=jnp.int32(0)
    )


def h3grp2_logits(params: H3Grp2Params, x25: jax.Array) -> jax.Array:
    """Exact FP32 forward pass `Linear(25,128)->SiLU->Linear(128,128)->SiLU->Linear(128,24)`."""
    x = jnp.asarray(x25, dtype=jnp.float32)
    hi = jax.lax.Precision.HIGHEST
    h1 = jax.nn.silu(jnp.matmul(x, params.w1.T, precision=hi) + params.b1)
    h2 = jax.nn.silu(jnp.matmul(h1, params.w2.T, precision=hi) + params.b2)
    return jnp.matmul(h2, params.w3.T, precision=hi) + params.b3


def h3grp2_probs24(params: H3Grp2Params, x25: jax.Array) -> jax.Array:
    """Return `Softmax(24)` permutation probabilities in canonical initial-East order."""
    return jax.nn.softmax(h3grp2_logits(params, x25), axis=-1)


def perms24_to_marginals4x4(
    probs24: jax.Array,
    init_wind: jax.Array | np.ndarray | None = None,
) -> jax.Array:
    """Project `probs24 [..., 24]` onto exact doubly-stochastic `[..., 4, 4]` placement matrix."""
    p = jnp.asarray(probs24, dtype=jnp.float32)
    marg_iw = jnp.einsum(
        "...p,psr->...sr",
        p,
        jnp.asarray(_PERM24_MAT_4X4_NP, dtype=jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    if init_wind is None:
        return marg_iw
    iw = jnp.broadcast_to(jnp.asarray(init_wind, dtype=jnp.int32), p.shape[:-1] + (4,))
    return jnp.take_along_axis(marg_iw, iw[..., None], axis=-2)


def reprice_marginals4x4(
    marginals_4x4: jax.Array,
    u4: jax.Array | np.ndarray | None = None,
    *,
    mode: UtilityMode = "arena",
    lambda_4th: float = 8.5,
) -> jax.Array:
    """Reprice `[..., 4, 4]` placement probabilities under any 4-rank utility payoff vector."""
    payoff = (
        jnp.asarray(u4, dtype=jnp.float32)
        if u4 is not None
        else jnp.asarray(payoff_vector(mode=mode, lambda_4th=lambda_4th), dtype=jnp.float32)
    )
    return jnp.sum(jnp.asarray(marginals_4x4, dtype=jnp.float32) * payoff, axis=-1)


def h3grp2_predict(
    params: H3Grp2Params,
    grand_kyoku: jax.Array | np.ndarray | float,
    honba: jax.Array | np.ndarray | float,
    kyotaku: jax.Array | np.ndarray | float,
    scores: jax.Array | np.ndarray,
    init_wind: jax.Array | np.ndarray | None = None,
    *,
    round_limit: int = 7,
    west_round_enabled: bool = True,
    agariyame_enabled: bool = True,
    tobi_enabled: bool = True,
    target_score: float = H3GRP2_TARGET_SCORE,
    terminated: jax.Array | np.ndarray | bool | None = None,
    post_kyoku: bool = False,
    dealer: jax.Array | np.ndarray | int | None = None,
    dealer_continues: jax.Array | np.ndarray | bool = False,
    apply_layer0: bool = True,
    mode: UtilityMode = "arena",
    lambda_4th: float = 8.5,
    u4: jax.Array | np.ndarray | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """End-to-end H3GRP2 inference returning `(probs24, marginals_4x4, utility_4)`.

    P2-15: applies exact Layer-0 deterministic terminal ranking matching C++ `H3Grp2Mlp`:
    - When `post_kyoku=True` (or `dealer is not None`), evaluates `agari_game_ends_jax`
      (tobi, South-4/West termination, agariyame, West-4 cap) and advances `grand_kyoku`
      when `!dealer_continues` before MLP evaluation, matching `H3Grp2Mlp::eval_post_kyoku`.
    - Otherwise, checks `terminated`, `tobi` (`any(scores < 0)`), and round overflow past
      the maximum round, matching `H3Grp2Mlp::eval_state`.
    """
    sc = jnp.asarray(scores, dtype=jnp.float32)
    lead = sc.shape[:-1]
    gk_i = jnp.broadcast_to(jnp.asarray(grand_kyoku, dtype=jnp.int32), lead)
    dc = jnp.broadcast_to(jnp.asarray(dealer_continues, dtype=jnp.bool_), lead)
    is_post = bool(post_kyoku or (dealer is not None))

    if is_post:
        is_ended = agari_game_ends_jax(
            sc,
            gk_i,
            init_wind=init_wind,
            dealer=dealer,
            dealer_continues=dc,
            round_limit=round_limit,
            west_round_enabled=west_round_enabled,
            agariyame_enabled=agariyame_enabled,
            tobi_enabled=tobi_enabled,
            target_score=target_score,
        )
        gk_eval = jnp.where(dc, gk_i, gk_i + jnp.int32(1))
    else:
        tobi_end = jnp.any(sc < 0.0, axis=-1) if tobi_enabled else jnp.zeros(lead, dtype=jnp.bool_)
        max_gk = int(round_limit) + (H3GRP2_SUDDEN_DEATH_ROUNDS if west_round_enabled else 0)
        is_ended = tobi_end | (gk_i > jnp.int32(max_gk))
        gk_eval = gk_i

    if terminated is not None:
        is_ended = is_ended | jnp.broadcast_to(jnp.asarray(terminated, dtype=jnp.bool_), lead)

    x25 = encode_h3grp2_features(
        gk_eval,
        honba,
        kyotaku,
        sc,
        init_wind=init_wind,
        round_limit=round_limit,
        west_round_enabled=west_round_enabled,
    )
    mlp_probs24 = h3grp2_probs24(params, x25)
    if apply_layer0:
        ranks4 = scores_to_ranks4(sc, init_wind=init_wind)
        term_perm = ranks4_to_perm_index(ranks4, init_wind=init_wind)
        term_p24 = jax.nn.one_hot(term_perm, H3GRP2_OUT_DIM, dtype=jnp.float32)
        probs24 = jnp.where(is_ended[..., None], term_p24, mlp_probs24)
    else:
        probs24 = mlp_probs24
    marg = perms24_to_marginals4x4(probs24, init_wind=init_wind)
    util = reprice_marginals4x4(marg, u4=u4, mode=mode, lambda_4th=lambda_4th)
    return probs24, marg, util


def h3grp2_predict_post_kyoku(
    params: H3Grp2Params,
    round_num: jax.Array | np.ndarray | int,
    next_honba: jax.Array | np.ndarray | int,
    next_kyotaku: jax.Array | np.ndarray | int,
    scores: jax.Array | np.ndarray,
    init_wind: jax.Array | np.ndarray | None = None,
    *,
    dealer: jax.Array | np.ndarray | int | None = None,
    dealer_continues: jax.Array | np.ndarray | bool = False,
    round_limit: int = 7,
    west_round_enabled: bool = True,
    agariyame_enabled: bool = True,
    tobi_enabled: bool = True,
    target_score: float = H3GRP2_TARGET_SCORE,
    mode: UtilityMode = "arena",
    lambda_4th: float = 8.5,
    u4: jax.Array | np.ndarray | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Post-kyoku H3GRP2 evaluation matching C++ `H3Grp2Mlp::eval_post_kyoku` bit-for-bit."""
    return h3grp2_predict(
        params,
        round_num,
        next_honba,
        next_kyotaku,
        scores,
        init_wind=init_wind,
        round_limit=round_limit,
        west_round_enabled=west_round_enabled,
        agariyame_enabled=agariyame_enabled,
        tobi_enabled=tobi_enabled,
        target_score=target_score,
        post_kyoku=True,
        dealer=dealer,
        dealer_continues=dealer_continues,
        apply_layer0=True,
        mode=mode,
        lambda_4th=lambda_4th,
        u4=u4,
    )


def h3grp2_train_step(
    state: H3Grp2TrainState,
    *,
    x_cur: jax.Array,
    x_next: jax.Array,
    is_terminal: jax.Array,
    term_perm_idx: jax.Array,
    valid_mask: jax.Array | None = None,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1.0e-8,
    ema_decay: float = 0.99,
    td_weight: float = 1.0,
    term_weight: float = 1.0,
    grad_clip: float = 1.0,
) -> tuple[H3Grp2TrainState, dict[str, jax.Array]]:
    """Single AdamW + EMA recalibration step (1-step Markov Bellman TD(0) + terminal CE)."""
    x_c = jnp.asarray(x_cur, dtype=jnp.float32)
    x_n = jnp.asarray(x_next, dtype=jnp.float32)
    is_term = jnp.asarray(is_terminal, dtype=jnp.bool_)
    t_idx = jnp.clip(jnp.asarray(term_perm_idx, dtype=jnp.int32), 0, H3GRP2_OUT_DIM - 1)
    valid = (
        jnp.ones(x_c.shape[:-1], dtype=jnp.bool_)
        if valid_mask is None
        else jnp.asarray(valid_mask, dtype=jnp.bool_)
    )

    q_boot = jax.lax.stop_gradient(h3grp2_probs24(state.ema_params, x_n))
    q_tgt = jnp.where(
        is_term[..., None], jax.nn.one_hot(t_idx, H3GRP2_OUT_DIM, dtype=jnp.float32), q_boot
    )
    m_td = (valid & (~is_term)).astype(jnp.float32)
    m_term = (valid & is_term).astype(jnp.float32)
    w_row = m_td * jnp.float32(td_weight) + m_term * jnp.float32(term_weight)
    w_denom = jnp.maximum(jnp.sum(w_row), 1.0)

    def _loss_fn(p: H3Grp2Params) -> tuple[jax.Array, dict[str, jax.Array]]:
        logits = h3grp2_logits(p, x_c)
        ce = -jnp.sum(q_tgt * jax.nn.log_softmax(logits, axis=-1), axis=-1)
        loss = jnp.sum(ce * w_row) / w_denom
        loss_td = jnp.sum(ce * m_td) / jnp.maximum(jnp.sum(m_td), 1.0)
        loss_term = jnp.sum(ce * m_term) / jnp.maximum(jnp.sum(m_term), 1.0)
        p_marg = perms24_to_marginals4x4(jax.nn.softmax(logits, axis=-1))
        q_marg = perms24_to_marginals4x4(q_tgt)
        brier = jnp.sum(
            jnp.mean(jnp.square(p_marg - q_marg), axis=(-2, -1)) * valid.astype(jnp.float32)
        ) / jnp.maximum(jnp.sum(valid.astype(jnp.float32)), 1.0)
        return loss, {"loss": loss, "loss_td": loss_td, "loss_term": loss_term, "brier_marg": brier}

    (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)
    sq_norm = sum((jnp.sum(g * g) for g in jax.tree.leaves(grads)), jnp.float32(0.0))
    grad_norm = jnp.sqrt(jnp.maximum(sq_norm, 0.0))
    nonfinite = ~jnp.isfinite(grad_norm)
    clip = jnp.where(
        grad_norm > jnp.float32(grad_clip),
        jnp.float32(grad_clip) / jnp.maximum(grad_norm, 1.0e-12),
        jnp.float32(1.0),
    )

    step_next = state.step + jnp.int32(1)
    step_f = step_next.astype(jnp.float32)
    bc1 = 1.0 - jnp.power(jnp.float32(beta1), step_f)
    bc2 = 1.0 - jnp.power(jnp.float32(beta2), step_f)

    p_out, m_out, v_out = [], [], []
    for name, w, g, m, v in zip(
        H3Grp2Params._fields, state.params, grads, state.adam_m, state.adam_v
    ):
        g_c = g * clip
        m_n = jnp.float32(beta1) * m + jnp.float32(1.0 - beta1) * g_c
        v_n = jnp.float32(beta2) * v + jnp.float32(1.0 - beta2) * (g_c * g_c)
        wd = jnp.float32(weight_decay) if name.startswith("w") else jnp.float32(0.0)
        w_n = w - jnp.float32(lr) * (
            (m_n / bc1) / (jnp.sqrt(v_n / bc2) + jnp.float32(eps)) + wd * w
        )
        p_out.append(jnp.where(nonfinite, w, w_n))
        m_out.append(jnp.where(nonfinite, m, m_n))
        v_out.append(jnp.where(nonfinite, v, v_n))

    new_params = H3Grp2Params(*p_out)
    new_ema = jax.tree.map(
        lambda e, p: jnp.where(
            nonfinite, e, jnp.float32(ema_decay) * e + jnp.float32(1.0 - ema_decay) * p
        ),
        state.ema_params,
        new_params,
    )
    new_state = H3Grp2TrainState(
        params=new_params,
        ema_params=new_ema,
        adam_m=H3Grp2Params(*m_out),
        adam_v=H3Grp2Params(*v_out),
        step=jnp.where(nonfinite, state.step, step_next),
    )
    aux["grad_norm"] = grad_norm
    aux["nonfinite"] = nonfinite.astype(jnp.float32)
    return new_state, aux


def _validate_h3grp2_numpy(params: H3Grp2Params) -> list[np.ndarray]:
    host = jax.device_get(params)
    arrays: list[np.ndarray] = []
    for (name, expected_shape), arr_raw in zip(_H3GRP2_SPEC, host):
        arr = np.ascontiguousarray(arr_raw, dtype="<f4")
        if tuple(arr.shape) != expected_shape:
            raise ValueError(f"H3GRP2 {name!r} shape {arr.shape} != {expected_shape}")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"H3GRP2 {name!r} contains non-finite values")
        arrays.append(arr)
    return arrays


def save_h3grp2_bin(path: str | Path, params: H3Grp2Params) -> int:
    """Atomically write `H3GRP2` binary (`91,772` bytes exact) matching C++ `H3Grp2Mlp` ABI."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    arrays = _validate_h3grp2_numpy(params)
    header = H3GRP2_MAGIC + H3GRP2_HEADER_STRUCT.pack(
        H3GRP2_VERSION, H3GRP2_IN_DIM, H3GRP2_H1, H3GRP2_H2, H3GRP2_OUT_DIM
    )
    blob = header + b"".join(arr.tobytes(order="C") for arr in arrays)
    if len(blob) != H3GRP2_BIN_BYTES:
        raise RuntimeError(f"H3GRP2 binary size mismatch: {len(blob)} != {H3GRP2_BIN_BYTES}")
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
        with contextlib.suppress(OSError):
            dir_fd = os.open(str(dst.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise
    return len(blob)


def load_h3grp2_bin(path: str | Path) -> H3Grp2Params:
    """Load and validate an `H3GRP2` (`91,772`-byte) binary checkpoint into `H3Grp2Params`."""
    data = Path(path).read_bytes()
    if len(data) < H3GRP2_HEADER_BYTES:
        raise ValueError(f"H3GRP2 binary too small ({len(data)} bytes): {path}")
    if data[: len(H3GRP2_MAGIC)] != H3GRP2_MAGIC:
        raise ValueError(f"Invalid H3GRP2 magic header in {path}: {data[:8]!r}")
    hdr = H3GRP2_HEADER_STRUCT.unpack_from(data, len(H3GRP2_MAGIC))
    expected_hdr = (H3GRP2_VERSION, H3GRP2_IN_DIM, H3GRP2_H1, H3GRP2_H2, H3GRP2_OUT_DIM)
    if hdr != expected_hdr:
        raise ValueError(f"Unsupported H3GRP2 header in {path}: got {hdr}, expected {expected_hdr}")
    if len(data) != H3GRP2_BIN_BYTES:
        raise ValueError(f"H3GRP2 size mismatch in {path}: {len(data)} != {H3GRP2_BIN_BYTES}")
    off = H3GRP2_HEADER_BYTES
    loaded: list[jax.Array] = []
    for name, shape in _H3GRP2_SPEC:
        count = int(math.prod(shape))
        arr = np.frombuffer(data, dtype="<f4", count=count, offset=off).reshape(shape).copy()
        off += count * 4
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite weight in H3GRP2 binary {path} tensor {name!r}")
        loaded.append(jnp.asarray(arr, dtype=jnp.float32))
    return H3Grp2Params(*loaded)


def save_h3grp2_safetensors(
    path: str | Path,
    params: H3Grp2Params,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Atomically save `H3Grp2Params` as F32 safetensors with H3GRP2 ABI metadata."""
    arrays = _validate_h3grp2_numpy(params)
    tensors = {
        f"h3grp2.{name}": np.ascontiguousarray(arr, dtype=np.float32)
        for (name, _), arr in zip(_H3GRP2_SPEC, arrays)
    }
    meta: dict[str, str] = {
        "format": "H3GRP2",
        "version": str(H3GRP2_VERSION),
        "d_in": str(H3GRP2_IN_DIM),
        "h1": str(H3GRP2_H1),
        "h2": str(H3GRP2_H2),
        "d_out": str(H3GRP2_OUT_DIM),
        "git_sha": get_git_sha(),
    }
    if metadata:
        for k, v in metadata.items():
            meta[str(k)] = str(v)
    save_safetensors_numpy(path, tensors, metadata=meta)


def load_h3grp2_safetensors(path: str | Path) -> tuple[H3Grp2Params, dict[str, str]]:
    """Load `H3Grp2Params` and metadata from an F32 safetensors checkpoint."""
    meta = load_safetensors_metadata(path)
    raw = st_load_numpy(str(path))
    loaded: list[jax.Array] = []
    for name, shape in _H3GRP2_SPEC:
        key = f"h3grp2.{name}"
        if key not in raw:
            raise KeyError(f"Missing H3GRP2 safetensors key {key!r} in {path}")
        arr = raw[key]
        if arr.dtype != np.float32 or tuple(arr.shape) != shape:
            raise ValueError(
                f"H3GRP2 tensor {key!r} mismatch: got ({arr.shape}, {arr.dtype}), expected ({shape}, float32)"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in {key!r} ({path})")
        loaded.append(jnp.asarray(np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32))
    return H3Grp2Params(*loaded), meta
