from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

DEFAULT_RANK4_UTILITIES: tuple[float, float, float, float] = (1.0, 0.6, 0.0, -1.2)
DEFAULT_READOUT_KEYS: tuple[str, ...] = (
    "readout",
    "w_out",
    "w_hlgauss",
    "w_rank4",
    "w_q_rank4",
    "w_q_rank4_opp",
    "w_q_pub_rank4",
    "w_perm24",
    "w_b2_danger",
    "w_b2_wait",
    "w_b2_tier",
)
DEFAULT_EXCLUDE_LEAF_NAMES: tuple[str, ...] = ("b_graph", "b1_bias", "pma_seeds", "w_sb1", "w_sb2")
VAPO_DEFAULT_ALPHA_LEN: float = 0.30
_LOG_RATIO_CLIP: float = 20.0
_F32 = jnp.float32


def _is_bool_scalar(v: Any) -> bool:
    return bool(
        isinstance(v, bool)
        or type(v).__name__ == "bool_"
        or (hasattr(v, "dtype") and jnp.dtype(v.dtype) == jnp.bool_)
    )


def _check_int(value: int, name: str, min_value: int = 1) -> int:
    if _is_bool_scalar(value) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be int >= {min_value}, got {value!r}")
    return value


def _check_float(
    value: float,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite float, got {value!r}") from exc
    if _is_bool_scalar(value) or not math.isfinite(fval):
        raise ValueError(f"{name} must be finite real float, got {value!r}")
    if lo is not None and (fval <= lo if strict_lo else fval < lo):
        raise ValueError(f"{name} must be {'>' if strict_lo else '>='} {lo}, got {value!r}")
    if hi is not None and (fval >= hi if strict_hi else fval > hi):
        raise ValueError(f"{name} must be {'<' if strict_hi else '<='} {hi}, got {value!r}")
    return fval


def _is_array_like(x: Any) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype") and hasattr(x, "ndim")


def _safe_frob_parts(w: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return `(wu, safe_s, norm_u, ok, max_abs)` via two-step rsqrt scaling (FTZ/1e20-safe)."""
    wf = jnp.asarray(w, dtype=_F32)
    z0, z1 = _F32(0.0), _F32(1.0)
    max_abs = jnp.max(jnp.abs(wf))
    ok = (max_abs > z0) & jnp.isfinite(max_abs)
    safe_s = lax.stop_gradient(jnp.where(ok, max_abs, z1))
    inv_h = lax.stop_gradient(lax.rsqrt(safe_s))
    wu = jnp.where(ok, (wf * inv_h) * inv_h, z0)
    return wu, safe_s, jnp.sqrt(jnp.where(ok, jnp.sum(wu * wu), z1)), ok, max_abs


def safe_frob_norm_jax(w: jax.Array) -> jax.Array:
    """Overflow- and zero-gradient-safe Frobenius norm in `float32`."""
    wf = jnp.asarray(w, dtype=_F32)
    if wf.size == 0:
        raise ValueError("safe_frob_norm_jax requires a non-empty array")
    _, safe_s, norm_u, ok, max_abs = _safe_frob_parts(wf)
    return jnp.where(ok, safe_s * norm_u, jnp.where(jnp.isfinite(max_abs), _F32(0.0), max_abs))


def extract_frob_norms_jax(params: Any) -> Any:
    """Snapshot per-leaf `float32` Frobenius norms for floating array leaves of a pytree."""

    def _norm(leaf: Any) -> Any:
        if not _is_array_like(leaf):
            return leaf
        arr = jnp.asarray(leaf)
        if arr.size > 0 and jnp.issubdtype(arr.dtype, jnp.floating):
            return safe_frob_norm_jax(arr)
        return leaf

    return jax.tree_util.tree_map(_norm, params)


def _masked_mean(values: jax.Array, mask: jax.Array | None) -> jax.Array:
    vals = jnp.asarray(values, dtype=_F32)
    if mask is None:
        return jnp.mean(vals)
    m_arr = jnp.asarray(mask)
    if m_arr.shape != vals.shape:
        raise ValueError(f"mask shape {m_arr.shape} must match values shape {vals.shape}")
    z0, z1 = _F32(0.0), _F32(1.0)
    w = m_arr.astype(_F32)
    act = w > z0
    wc = jnp.where(act, w, z0)
    denom = jnp.sum(wc)
    ok = denom > z0
    num = jnp.sum(jnp.where(act, vals, z0) * wc)
    mean_v = jnp.where(ok, num / jnp.where(ok, denom, z1), z0)
    return jnp.where(jnp.any(jnp.isnan(w)), _F32(jnp.nan), mean_v)


def _episode_lengths_from_dones(dones_b: jax.Array) -> jax.Array:
    """Compute per-step episode lengths `[T, B]` in `float32` via two `lax.scan` passes."""
    i32 = jnp.int32
    _, fwd = lax.scan(
        lambda r, d: (jnp.where(d, i32(0), r + i32(1)), r + i32(1)),
        jnp.zeros((dones_b.shape[1],), dtype=i32),
        dones_b,
    )
    _, ep_lens = lax.scan(
        lambda c, s: (jnp.where(s[0], s[1], c),) * 2, fwd[-1], (dones_b, fwd), reverse=True
    )
    return ep_lens.astype(_F32)


def compute_decoupled_gae_jax(
    rewards: jax.Array,
    values: jax.Array,
    dones: jax.Array,
    next_value: jax.Array,
    gamma: float = 1.0,
    lambda_actor: float = 0.97,
    lambda_critic: float = 1.0,
    vapo_length_adaptive: bool = False,
    alpha_len: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Decoupled-GAE (`arXiv:2503.01491`) + VAPO length-adaptive lambda (`2504.05118`)."""
    if type(vapo_length_adaptive) is not bool:
        raise ValueError(f"vapo_length_adaptive must be bool, got {vapo_length_adaptive!r}")
    gamma_f = _check_float(gamma, "gamma", lo=0.0, hi=1.0)
    lam_a_f = _check_float(lambda_actor, "lambda_actor", lo=0.0, hi=1.0)
    lam_c_f = _check_float(lambda_critic, "lambda_critic", lo=0.0, hi=1.0)
    alpha_f = _check_float(alpha_len, "alpha_len", lo=0.0)

    rew, val = jnp.asarray(rewards, dtype=_F32), jnp.asarray(values, dtype=_F32)
    don, nv = jnp.asarray(dones), jnp.asarray(next_value, dtype=_F32)
    if rew.ndim != 2 or rew.shape[0] < 1 or rew.shape[1] < 1:
        raise ValueError(f"rewards must have shape [T>=1, B>=1], got {rew.shape}")
    if val.shape != rew.shape or don.shape != rew.shape or nv.shape != (rew.shape[1],):
        raise ValueError(
            f"shape mismatch: rew={rew.shape}, val={val.shape}, don={don.shape}, nv={nv.shape}"
        )

    if don.dtype == jnp.bool_:
        has_bad_done, dones_b = jnp.bool_(False), don
    else:
        don_f = don.astype(_F32)
        valid_d = (don_f == _F32(0.0)) | (don_f == _F32(1.0))
        has_bad_done = jnp.any(~valid_d)
        dones_b = jnp.where(valid_d, don_f == _F32(1.0), False)

    use_vapo = vapo_length_adaptive or alpha_f > 0.0
    if use_vapo:
        eff_a = _F32(alpha_f if alpha_f > 0.0 else VAPO_DEFAULT_ALPHA_LEN)
        ep_l = _episode_lengths_from_dones(dones_b)
        la_tb = jnp.clip(_F32(1.0) - _F32(1.0) / (eff_a * ep_l), _F32(0.0), _F32(1.0))
    else:
        la_tb = jnp.full(rew.shape, _F32(lam_a_f), dtype=_F32)

    g_c, lc, om_lc = _F32(gamma_f), _F32(lam_c_f), _F32(1.0 - lam_c_f)
    z_b = jnp.zeros((rew.shape[1],), dtype=_F32)

    def _step(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        inp: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        gae_nxt, ret_nxt, v_nxt = carry
        r_t, v_t, d_t, la_t = inp
        if gamma_f == 0.0:
            v_boot = gae_boot = ret_boot = z_b
        else:
            v_s, ret_s = jnp.where(d_t, z_b, v_nxt), jnp.where(d_t, z_b, ret_nxt)
            v_boot = g_c * v_s
            gae_s = jnp.where(d_t | (la_t == _F32(0.0)), z_b, gae_nxt)
            gae_boot = z_b if (not use_vapo and lam_a_f == 0.0) else (g_c * la_t * gae_s)
            ret_boot = g_c * (
                ret_s if lam_c_f == 1.0 else (v_s if lam_c_f == 0.0 else om_lc * v_s + lc * ret_s)
            )
        adv_a_t, ret_c_t = (r_t + v_boot - v_t) + gae_boot, r_t + ret_boot
        return (adv_a_t, ret_c_t, v_t), (adv_a_t, ret_c_t)

    _, (adv_a, ret_c) = lax.scan(_step, (z_b, nv, nv), (rew, val, dones_b, la_tb), reverse=True)
    nan_v = _F32(jnp.nan)
    return (
        jnp.where(has_bad_done, nan_v, adv_a),
        jnp.where(has_bad_done, nan_v, ret_c),
        jnp.where(has_bad_done, nan_v, ret_c - val),
    )


def _validate_hl_cfg(
    v_min: float, v_max: float, num_bins: int, sigma_ratio: float
) -> tuple[float, float, int, float]:
    vmin, vmax = _check_float(v_min, "v_min"), _check_float(v_max, "v_max")
    if vmax <= vmin:
        raise ValueError(f"v_max ({vmax}) must be > v_min ({vmin})")
    k = _check_int(num_bins, "num_bins", 2)
    sr = _check_float(sigma_ratio, "sigma_ratio", lo=0.0, strict_lo=True)
    return vmin, vmax, k, sr


def hl_gauss_targets_jax(
    targets: jax.Array,
    v_min: float,
    v_max: float,
    num_bins: int = 101,
    sigma_ratio: float = 0.75,
) -> jax.Array:
    """Exact HL-Gauss bin targets via `jax.lax.erf` (`arXiv:2403.03950`), clamped to `[v_min, v_max]`."""
    vmin, vmax, k, sr = _validate_hl_cfg(v_min, v_max, num_bins, sigma_ratio)
    y_raw = jnp.asarray(targets)
    if y_raw.dtype == jnp.bool_ or y_raw.size == 0:
        raise ValueError(f"targets must be non-empty numeric, got {y_raw.shape} {y_raw.dtype}")
    y = jnp.clip(y_raw.astype(_F32), _F32(vmin), _F32(vmax))
    edges = jnp.linspace(vmin, vmax, k + 1, dtype=_F32)
    f32_max = float(jnp.finfo(_F32).max)
    denom_s = math.sqrt(2.0) * sr * ((vmax - vmin) / float(k))
    inv_s2 = _F32(f32_max if denom_s <= 0.0 or (1.0 / denom_s) > f32_max else (1.0 / denom_s))
    cdf = _F32(0.5) * lax.erf((edges - y[..., None]) * inv_s2)
    raw = jnp.maximum(cdf[..., 1:] - cdf[..., :-1], _F32(0.0))
    total = jnp.sum(raw, axis=-1, keepdims=True)
    ok = jnp.isfinite(total) & (total > _F32(0.0))
    probs = jnp.where(ok, raw / jnp.where(ok, total, _F32(1.0)), _F32(1.0 / float(k)))
    return jnp.where(jnp.isnan(total), _F32(jnp.nan), probs)


def hl_gauss_ce_loss_and_expectation_jax(
    logits: jax.Array,
    targets: jax.Array,
    v_min: float,
    v_max: float,
    *,
    num_bins: int = 101,
    sigma_ratio: float = 0.75,
    mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """HL-Gauss cross-entropy loss (masked mean) and exact decoded expected value `[...]`."""
    vmin, vmax, k, sr = _validate_hl_cfg(v_min, v_max, num_bins, sigma_ratio)
    lg = jnp.asarray(logits, dtype=_F32)
    if lg.ndim < 1 or lg.size == 0 or lg.shape[-1] != k:
        raise ValueError(f"logits must be non-empty with last dim {k}, got {lg.shape}")
    tg = jnp.asarray(targets)
    if tg.dtype == jnp.bool_ or tg.shape != lg.shape[:-1]:
        raise ValueError(f"targets must be numeric with shape {lg.shape[:-1]}, got {tg.shape}")

    m_arr, lg_l, tg_l = None, lg, tg
    if mask is not None:
        m_arr = jnp.asarray(mask)
        if m_arr.shape != lg.shape[:-1]:
            raise ValueError(f"mask shape {m_arr.shape} must match {lg.shape[:-1]}")
        act = m_arr.astype(_F32) > _F32(0.0)
        lg_l = jnp.where(act[..., None], lg, _F32(0.0))
        tg_l = jnp.where(act, tg.astype(_F32), _F32(vmin))

    p_tgt = lax.stop_gradient(hl_gauss_targets_jax(tg_l, vmin, vmax, num_bins=k, sigma_ratio=sr))
    log_p = jax.nn.log_softmax(lg_l, axis=-1)
    pos_p = p_tgt > _F32(0.0)
    ce = -jnp.sum(jnp.where(pos_p, p_tgt * jnp.where(pos_p, log_p, _F32(0.0)), _F32(0.0)), axis=-1)
    bw = (vmax - vmin) / float(k)
    centers = jnp.linspace(vmin + 0.5 * bw, vmax - 0.5 * bw, k, dtype=_F32)
    return _masked_mean(ce, m_arr), jnp.sum(jax.nn.softmax(lg, axis=-1) * centers, axis=-1)


def rank4_ce_loss_and_utility_jax(
    logits_4: jax.Array,
    rank_idx: jax.Array,
    *,
    mask: jax.Array | None = None,
    rank_utilities: Sequence[float] | jax.Array = DEFAULT_RANK4_UTILITIES,
) -> tuple[jax.Array, jax.Array]:
    """Exact 4-class end-rank cross-entropy and expected Hydra3 placement utility."""
    lg = jnp.asarray(logits_4, dtype=_F32)
    if lg.ndim < 1 or lg.size == 0 or lg.shape[-1] != 4:
        raise ValueError(f"logits_4 must be non-empty with last dim 4, got {lg.shape}")
    idx = jnp.asarray(rank_idx)
    is_int = idx.dtype != jnp.bool_ and jnp.issubdtype(idx.dtype, jnp.integer)
    if not is_int or idx.shape != lg.shape[:-1]:
        raise ValueError(f"rank_idx must be int {lg.shape[:-1]}, got {idx.shape} {idx.dtype}")
    if isinstance(rank_utilities, jax.Array):
        if rank_utilities.dtype == jnp.bool_ or rank_utilities.shape != (4,):
            raise ValueError(f"rank_utilities must be numeric (4,), got {rank_utilities.shape}")
        util = rank_utilities.astype(_F32)
    else:
        if len(rank_utilities) != 4:
            raise ValueError(f"rank_utilities must have length 4, got {len(rank_utilities)}")
        util = jnp.asarray(
            [_check_float(u, f"rank_utilities[{i}]") for i, u in enumerate(rank_utilities)], _F32
        )

    idx_i = idx.astype(jnp.int32)
    valid, g_idx = (idx_i >= 0) & (idx_i < 4), jnp.clip(idx_i, 0, 3)[..., None]
    m_arr = None if mask is None else jnp.asarray(mask)
    if m_arr is not None and m_arr.shape != lg.shape[:-1]:
        raise ValueError(f"mask shape {m_arr.shape} must match {lg.shape[:-1]}")
    act = None if m_arr is None else (m_arr.astype(_F32) > _F32(0.0))
    lg_l = lg if act is None else jnp.where(act[..., None], lg, _F32(0.0))
    ce_raw = -jnp.take_along_axis(jax.nn.log_softmax(lg_l, axis=-1), g_idx, axis=-1)[..., 0]
    bad_idx = (~valid) if act is None else (act & (~valid))
    return _masked_mean(jnp.where(bad_idx, _F32(jnp.nan), ce_raw), m_arr), jnp.sum(
        jax.nn.softmax(lg, axis=-1) * util, axis=-1
    )
