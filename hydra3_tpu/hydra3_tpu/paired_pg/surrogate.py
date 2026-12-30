"""Distinct-Action Paired Placement Policy Gradient (Deep Report #6 §§18.1-18.4, Breakthrough #9).

Implements exact Lean 4 Theorem #89 (3-threshold PL120 decomposition) and Theorem #116
(distinct-action paired policy gradient identity, `V8Report6Remaining.lean:1656-1789`):

    g_{!=}(I) = (Z_{!=} / 2) * [s(a) - s(b)] * [Y_a - Y_b],   (a, b) ~ r(a, b | I),

where `Z_{!=} = 1 - sum_a pi(a | I)^2`, `r(a, b | I) = pi(a) * pi(b) * 1_{a != b} / Z_{!=}`,
and `Y_a - Y_b = 40*(F_a - F_b) + 60*(T_a - T_b) - 120*(L_a - L_b)`.

100% self-contained inside `hydra3_tpu` (zero imports from `hydra3_v8`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# Exact PL120 3-threshold placement weights (Lean Theorems #89 & #116, eval_ext_tpu.py:517-565):
# u_pl120(r) = 40*(1_{r=0} - 0.25) + 60*(1_{r<=1} - 0.50) - 120*(1_{r=3} - 0.25)
#            = (+90, +50, -10, -130) for 0-indexed ranks r in {0, 1, 2, 3}.
PL120_FIRST_WEIGHT: float = 40.0
PL120_TOP2_WEIGHT: float = 60.0
PL120_AVOID4_WEIGHT: float = -120.0

U_FIRST: tuple[float, float, float, float] = (30.0, -10.0, -10.0, -10.0)
U_TOP2: tuple[float, float, float, float] = (30.0, 30.0, -30.0, -30.0)
U_AVOID4: tuple[float, float, float, float] = (30.0, 30.0, 30.0, -90.0)
U_TOTAL: tuple[float, float, float, float] = (90.0, 50.0, -10.0, -130.0)
PLACEMENT_COMPONENTS: tuple[str, str, str, str] = ("total", "first", "top2", "avoid4")

_U_FIRST_F64: np.ndarray = np.asarray(U_FIRST, dtype=np.float64)
_U_TOP2_F64: np.ndarray = np.asarray(U_TOP2, dtype=np.float64)
_U_AVOID4_F64: np.ndarray = np.asarray(U_AVOID4, dtype=np.float64)


def _validate_ranks_i32(rank: Any, name: str) -> np.ndarray:
    arr = np.asarray(rank, dtype=np.int32)
    if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) > 3):
        raise ValueError(f"{name} entries must lie in [0, 3], got [{arr.min()}, {arr.max()}]")
    return arr


def placement_utility_components(
    rank: np.ndarray | list[int] | int, *, dtype: Any = np.float32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centered PL120 utility `(u_total, u_first, u_top2, u_avoid4)` for 0-indexed ranks."""
    r = _validate_ranks_i32(rank, "rank")
    u_f, u_t, u_a = _U_FIRST_F64[r], _U_TOP2_F64[r], _U_AVOID4_F64[r]
    u_tot = u_f + u_t + u_a
    return (
        np.asarray(u_tot, dtype=dtype),
        np.asarray(u_f, dtype=dtype),
        np.asarray(u_t, dtype=dtype),
        np.asarray(u_a, dtype=dtype),
    )


def placement_contrast_components(
    rank_a: np.ndarray | list[int] | int,
    rank_b: np.ndarray | list[int] | int,
    *,
    dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact linear contrast `(du_total, du_first, du_top2, du_avoid4)` (Report #6 §18.2)."""
    ra = _validate_ranks_i32(rank_a, "rank_a")
    rb = _validate_ranks_i32(rank_b, "rank_b")
    if ra.shape != rb.shape:
        raise ValueError(f"rank_a shape {ra.shape} != rank_b shape {rb.shape}")
    du_f = PL120_FIRST_WEIGHT * ((ra == 0).astype(np.float64) - (rb == 0).astype(np.float64))
    du_t = PL120_TOP2_WEIGHT * ((ra <= 1).astype(np.float64) - (rb <= 1).astype(np.float64))
    du_a = PL120_AVOID4_WEIGHT * ((ra == 3).astype(np.float64) - (rb == 3).astype(np.float64))
    du_tot = du_f + du_t + du_a
    return (
        np.asarray(du_tot, dtype=dtype),
        np.asarray(du_f, dtype=dtype),
        np.asarray(du_t, dtype=dtype),
        np.asarray(du_a, dtype=dtype),
    )


def _sample_categorical_rows_f64(probs_f64: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorized exact inverse-CDF categorical sampler on positive-support `[M, K]` rows."""
    n_rows, k_max = probs_f64.shape
    if n_rows == 0:
        return np.zeros((0,), dtype=np.int32)
    pos = probs_f64 > 0.0
    cdf = np.cumsum(probs_f64, axis=-1)
    cdf /= np.maximum(cdf[:, -1:], 1.0e-300)
    last_pos = (k_max - 1) - np.argmax(pos[:, ::-1], axis=-1)
    cdf[np.arange(n_rows), last_pos] = 1.0
    u = rng.random(size=(n_rows, 1))
    return np.argmax(np.where(pos, cdf, -1.0) > u, axis=-1).astype(np.int32)


def sample_distinct_action_pair_np(
    probs_np: np.ndarray,
    legal_counts_np: np.ndarray,
    rng: np.random.Generator,
    *,
    z_ne_min: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rejection-free sequential distinct-action sampler from `r(a, b) = pi(a)pi(b)1_{a!=b}/Z`.

    Computes `1 - p(k*) = sum_{j != k*} p(j)` in FP64 to avoid subtractive cancellation at
    `max(p) = 0.9999+`, then samples `a ~ p(a)(1-p(a))/Z_{!=}` and `b ~ p(b)1_{b!=a}/(1-p(a))`.
    Returns `(act_a_i32, act_b_i32, z_ne_f32, active_bool)`.
    """
    probs = np.asarray(probs_np, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D probs_np [B, K], got shape {probs.shape}")
    bsz, k_max = probs.shape
    lc = np.asarray(legal_counts_np, dtype=np.int32).reshape(-1)
    if lc.shape[0] != bsz:
        raise ValueError(f"legal_counts_np length {lc.shape[0]} != batch size {bsz}")

    valid = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    p = np.where(valid & np.isfinite(probs), np.maximum(probs, 0.0), 0.0)
    rsum = np.sum(p, axis=-1, keepdims=True)
    safe_lc = np.maximum(lc[:, None], 1).astype(np.float64)
    p = np.where(rsum > 0.0, p / np.maximum(rsum, 1.0e-300), np.where(valid, 1.0 / safe_lc, 0.0))

    one_minus_p = np.maximum(1.0 - p, 0.0)
    if bsz > 0 and k_max > 0:
        argmax_k = np.argmax(p, axis=-1)
        row_ar = np.arange(bsz)
        p_no_max = p.copy()
        p_no_max[row_ar, argmax_k] = 0.0
        one_minus_p[row_ar, argmax_k] = np.sum(p_no_max, axis=-1)

    w1 = np.where(valid, p * one_minus_p, 0.0)
    z_ne = np.maximum(np.sum(w1, axis=-1), 0.0)
    active = (lc >= 2) & (z_ne > float(z_ne_min))
    act_a = np.zeros((bsz,), dtype=np.int32)
    act_b = np.zeros((bsz,), dtype=np.int32)

    aidx = np.flatnonzero(active)
    if aidx.size > 0:
        p_act = p[aidx]
        w1_act = w1[aidx]
        p1 = w1_act / np.maximum(np.sum(w1_act, axis=-1, keepdims=True), 1.0e-300)
        a_act = _sample_categorical_rows_f64(p1, rng)

        p2_unnorm = p_act.copy()
        p2_unnorm[np.arange(aidx.size), a_act] = 0.0
        p2_sum = np.sum(p2_unnorm, axis=-1)
        ok_b = p2_sum > 0.0
        if not np.all(ok_b):
            active[aidx[~ok_b]] = False
            aidx, a_act = aidx[ok_b], a_act[ok_b]
            p2_unnorm, p2_sum = p2_unnorm[ok_b], p2_sum[ok_b]
        if aidx.size > 0:
            act_a[aidx] = a_act
            act_b[aidx] = _sample_categorical_rows_f64(p2_unnorm / p2_sum[:, None], rng)

    return act_a, act_b, z_ne.astype(np.float32), active.astype(np.bool_)


def masked_log_softmax_bk(logits: jax.Array, legal_counts: jax.Array) -> jax.Array:
    """NaN-free masked log-softmax over `[B, K]` actions `< legal_counts` (zero grad on invalid)."""
    logits_f = logits.astype(jnp.float32)
    slot_k = jnp.arange(int(logits_f.shape[-1]), dtype=jnp.int32)[None, :]
    lc_i32 = legal_counts.astype(jnp.int32)
    safe_valid = jnp.where((lc_i32 > 0)[:, None], slot_k < lc_i32[:, None], slot_k == 0)

    row_max = jnp.max(
        jnp.where(safe_valid, logits_f, jnp.float32(-jnp.inf)), axis=-1, keepdims=True
    )
    row_max = jax.lax.stop_gradient(jnp.where(jnp.isfinite(row_max), row_max, jnp.float32(0.0)))
    shifted = jnp.where(safe_valid, logits_f - row_max, jnp.float32(0.0))
    exp_s = jnp.where(safe_valid, jnp.exp(shifted), jnp.float32(0.0))
    log_z = jnp.log(jnp.maximum(jnp.sum(exp_s, axis=-1, keepdims=True), jnp.float32(1.0e-30)))
    return jnp.where(safe_valid, shifted - log_z, jnp.float32(0.0))


def paired_pg_surrogate_loss(
    logits: jax.Array,
    legal_counts: jax.Array,
    act_a: jax.Array,
    act_b: jax.Array,
    z_ne: jax.Array,
    delta_y: jax.Array,
    active_mask: jax.Array,
) -> jax.Array:
    """Exact Lean Theorem #116 paired PG surrogate (`-grad L == g_{!=}`)."""
    logits_f = logits.astype(jnp.float32)
    bsz, k_max = int(logits_f.shape[0]), int(logits_f.shape[1])
    lc_i32 = legal_counts.astype(jnp.int32)
    log_probs = masked_log_softmax_bk(logits_f, lc_i32)

    b_ar = jnp.arange(bsz, dtype=jnp.int32)
    lim = max(k_max - 1, 0)
    log_pi_a = log_probs[b_ar, jnp.clip(act_a.astype(jnp.int32), 0, lim)]
    log_pi_b = log_probs[b_ar, jnp.clip(act_b.astype(jnp.int32), 0, lim)]
    active_f = active_mask.astype(jnp.float32) * (lc_i32 >= 2).astype(jnp.float32)
    w = (
        jax.lax.stop_gradient(
            jnp.float32(0.5) * z_ne.astype(jnp.float32) * delta_y.astype(jnp.float32)
        )
        * active_f
    )
    return -jnp.sum(w * (log_pi_a - log_pi_b)) / jnp.maximum(jnp.sum(active_f), jnp.float32(1.0))


def single_rollout_pg_surrogate_loss(
    logits: jax.Array,
    legal_counts: jax.Array,
    act: jax.Array,
    y_val: jax.Array,
    active_mask: jax.Array,
) -> jax.Array:
    """Matched single-rollout REINFORCE surrogate (`-grad L == g_std`) with identical denom."""
    logits_f = logits.astype(jnp.float32)
    bsz, k_max = int(logits_f.shape[0]), int(logits_f.shape[1])
    lc_i32 = legal_counts.astype(jnp.int32)
    log_probs = masked_log_softmax_bk(logits_f, lc_i32)
    log_pi = log_probs[
        jnp.arange(bsz, dtype=jnp.int32), jnp.clip(act.astype(jnp.int32), 0, max(k_max - 1, 0))
    ]
    active_f = active_mask.astype(jnp.float32) * (lc_i32 >= 2).astype(jnp.float32)
    w = jax.lax.stop_gradient(y_val.astype(jnp.float32)) * active_f
    return -jnp.sum(w * log_pi) / jnp.maximum(jnp.sum(active_f), jnp.float32(1.0))


def paired_pg_component_grads(
    params: Any,
    forward_fn: Callable[[Any, Mapping[str, Any]], jax.Array],
    batch: Mapping[str, Any],
    du_first: jax.Array,
    du_top2: jax.Array,
    du_avoid4: jax.Array,
) -> dict[str, Any]:
    """Compute exact ascent grads `g_c = -grad L_pair(delta_y_c)` via one shared `jax.vjp`."""
    lc = jnp.asarray(batch["legal_counts"], dtype=jnp.int32)
    act_a = jnp.asarray(batch["act_a"], dtype=jnp.int32)
    act_b = jnp.asarray(batch["act_b"], dtype=jnp.int32)
    z_ne = jnp.asarray(batch["z_ne"], dtype=jnp.float32)
    active = jnp.asarray(batch["active_mask"], dtype=jnp.bool_)
    du_f, du_t, du_a = (
        jnp.asarray(du_first, dtype=jnp.float32),
        jnp.asarray(du_top2, dtype=jnp.float32),
        jnp.asarray(du_avoid4, dtype=jnp.float32),
    )

    logits, vjp_fn = jax.vjp(lambda p: forward_fn(p, batch).astype(jnp.float32), params)
    d_logits = jax.grad(paired_pg_surrogate_loss, argnums=0)
    g_first = vjp_fn(-d_logits(logits, lc, act_a, act_b, z_ne, du_f, active))[0]
    g_top2 = vjp_fn(-d_logits(logits, lc, act_a, act_b, z_ne, du_t, active))[0]
    g_avoid4 = vjp_fn(-d_logits(logits, lc, act_a, act_b, z_ne, du_a, active))[0]
    g_total = jax.tree_util.tree_map(lambda gf, gt, ga: gf + gt + ga, g_first, g_top2, g_avoid4)
    return {
        "total": g_total,
        "first": g_first,
        "top2": g_top2,
        "avoid4": g_avoid4,
    }


def single_rollout_component_grads(
    params: Any,
    forward_fn: Callable[[Any, Mapping[str, Any]], jax.Array],
    batch: Mapping[str, Any],
    u_first: jax.Array,
    u_top2: jax.Array,
    u_avoid4: jax.Array,
) -> dict[str, Any]:
    """Compute matched single-rollout ascent grads `g_std = -grad L_std` via one shared `jax.vjp`."""
    lc = jnp.asarray(batch["legal_counts"], dtype=jnp.int32)
    act = jnp.asarray(batch["act_std"], dtype=jnp.int32)
    active = jnp.asarray(batch["active_mask"], dtype=jnp.bool_)
    u_f, u_t, u_a = (
        jnp.asarray(u_first, dtype=jnp.float32),
        jnp.asarray(u_top2, dtype=jnp.float32),
        jnp.asarray(u_avoid4, dtype=jnp.float32),
    )

    logits, vjp_fn = jax.vjp(lambda p: forward_fn(p, batch).astype(jnp.float32), params)
    d_logits = jax.grad(single_rollout_pg_surrogate_loss, argnums=0)
    g_first = vjp_fn(-d_logits(logits, lc, act, u_f, active))[0]
    g_top2 = vjp_fn(-d_logits(logits, lc, act, u_t, active))[0]
    g_avoid4 = vjp_fn(-d_logits(logits, lc, act, u_a, active))[0]
    g_total = jax.tree_util.tree_map(lambda gf, gt, ga: gf + gt + ga, g_first, g_top2, g_avoid4)
    return {
        "total": g_total,
        "first": g_first,
        "top2": g_top2,
        "avoid4": g_avoid4,
    }


def sample_paired_gumbel_actions_dense_bk(
    rng_key: jax.Array,
    logits_bk: jax.Array,
    legal_counts: jax.Array,
    *,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Dense `[2*P, K]` Gumbel-Max sampling sharing `jnp.repeat(gumbel_p, 2, axis=0)` per pair."""
    n_lanes, k_max = int(logits_bk.shape[0]), int(logits_bk.shape[1])
    if n_lanes % 2 != 0:
        raise ValueError(f"Expected even paired lane count 2*P, got {n_lanes}")
    slot_k = jnp.arange(k_max, dtype=jnp.int32)[None, :]
    lc_i32 = legal_counts.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, None]
    scaled = (
        logits_bk.astype(jnp.float32) / jnp.float32(temperature)
        if temperature != 1.0
        else logits_bk.astype(jnp.float32)
    )
    masked = jnp.where(valid_bk, scaled, jnp.float32(-1.0e30))
    logp_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked, axis=-1), jnp.float32(-1.0e30))

    u_p = jax.random.uniform(
        rng_key, shape=(n_lanes // 2, k_max), dtype=jnp.float32, minval=1.0e-7, maxval=1.0 - 1.0e-7
    )
    gumbel_2p = jnp.repeat(-jnp.log(-jnp.log(u_p)), 2, axis=0)
    noisy = jnp.where(valid_bk, logp_bk + gumbel_2p, jnp.float32(-1.0e30))
    chosen_local = jnp.clip(
        jnp.argmax(noisy, axis=-1).astype(jnp.int32), 0, jnp.maximum(lc_i32 - 1, 0)
    )
    chosen_logp = logp_bk[jnp.arange(n_lanes, dtype=jnp.int32), chosen_local]
    return chosen_local, logp_bk, chosen_logp
