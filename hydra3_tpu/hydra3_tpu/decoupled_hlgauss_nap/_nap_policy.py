from __future__ import annotations

import contextlib
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ._gae_hlgauss import (
    _F32,
    _LOG_RATIO_CLIP,
    DEFAULT_EXCLUDE_LEAF_NAMES,
    DEFAULT_READOUT_KEYS,
    _check_float,
    _check_int,
    _is_array_like,
    _is_bool_scalar,
    _masked_mean,
    _safe_frob_parts,
    safe_frob_norm_jax,
)


def _scale_frob(
    wf: jax.Array, target_norm: jax.Array, eps_f: jax.Array, *, cap_only: bool = False
) -> jax.Array:
    wu, safe_s, norm_u, ok, _ = _safe_frob_parts(wf)
    if cap_only:
        return jnp.where(ok & (safe_s > (target_norm / norm_u)), wu * (target_norm / norm_u), wf)
    above = ok & (safe_s > (eps_f / norm_u))
    wf_lo = jnp.where(ok & (~above), wf, _F32(0.0))
    return jnp.where(above, wu * (target_norm / norm_u), (wf_lo / eps_f) * target_norm)


def _is_bias_leaf(leaf_name: str) -> bool:
    return leaf_name in ("b", "bias") or leaf_name.startswith("b_") or leaf_name.endswith("_bias")


def _matches_readout(segs: tuple[str, ...], leaf_name: str, ro_keys: tuple[str, ...]) -> bool:
    return (not _is_bias_leaf(leaf_name)) and any(
        leaf_name == rk
        or rk in segs
        or leaf_name.endswith(f"_{rk}")
        or (rk == "readout" and leaf_name.startswith("readout_"))
        for rk in ro_keys
    )


def _resolve_target_norm(ref: Any, w_shape: tuple[int, ...], pstr: str) -> jax.Array:
    if _is_bool_scalar(ref):
        raise ValueError(f"init_norms_or_params leaf {pstr!r} cannot be bool")
    if isinstance(ref, (int, float)):
        return _F32(_check_float(ref, f"init_norm[{pstr}]", lo=0.0))
    if not _is_array_like(ref):
        raise ValueError(f"Unsupported init_norms_or_params leaf {pstr!r}: {type(ref).__name__}")
    arr = jnp.asarray(ref)
    if arr.dtype == jnp.bool_:
        raise ValueError(f"init_norms_or_params leaf {pstr!r} cannot be bool array")
    if arr.ndim == 0:
        if not isinstance(ref, jax.Array):
            return _F32(_check_float(ref.item(), f"init_norm[{pstr}]", lo=0.0))
        with contextlib.suppress(jax.errors.ConcretizationTypeError):
            _check_float(float(ref), f"init_norm[{pstr}]", lo=0.0)
        return arr.astype(_F32)
    if arr.shape == w_shape:
        return safe_frob_norm_jax(arr.astype(_F32))
    raise ValueError(f"init_norms_or_params leaf {pstr!r} shape {arr.shape} != {w_shape}")


def apply_nap_and_readout_cap_jax(
    params: Any,
    init_norms_or_params: Any,
    *,
    trunk_min_ndim: int = 2,
    readout_key_substrings: tuple[str, ...] = DEFAULT_READOUT_KEYS,
    exclude_leaf_names: tuple[str, ...] = DEFAULT_EXCLUDE_LEAF_NAMES,
    exclude_key_substrings: tuple[str, ...] = ("embed", "emb"),
    exclude_prefixes: tuple[str, ...] = (),
    readout_max_norm: float | None = None,
    shrink_beta: float = 0.0,
    rng_key: jax.Array | None = None,
    eps: float = 1e-12,
) -> Any:
    """NaP Frobenius projection (`arXiv:2407.01800`) + readout norm cap + Soft Shrink-and-Perturb."""
    min_ndim = _check_int(trunk_min_ndim, "trunk_min_ndim", 1)
    beta_f = _check_float(shrink_beta, "shrink_beta", lo=0.0, hi=1.0, strict_hi=True)
    eps_f = _F32(_check_float(eps, "eps", lo=0.0, strict_lo=True))
    cap_val = None
    if readout_max_norm is not None:
        cap_val = _F32(_check_float(readout_max_norm, "readout_max_norm", lo=0.0, strict_lo=True))

    treedef = jax.tree_util.tree_structure(params)
    if treedef.num_leaves == 0 or treedef != jax.tree_util.tree_structure(init_norms_or_params):
        raise ValueError(
            "params and init_norms_or_params must be non-empty with identical structure"
        )

    ro_keys = tuple(s.lower() for s in readout_key_substrings)
    ex_leaves = frozenset(s.lower() for s in exclude_leaf_names)
    ex_subs = tuple(s.lower() for s in exclude_key_substrings)
    ex_prefixes = tuple(s.lower() for s in exclude_prefixes if s)
    b_c, omb = _F32(beta_f), _F32(1.0 - beta_f)

    def _sp(wf: jax.Array, ref: Any, tn: jax.Array, key: jax.Array | None, ps: str) -> jax.Array:
        if key is not None:
            z = jax.random.normal(key, shape=wf.shape, dtype=_F32)
            return omb * wf + b_c * _scale_frob(z, tn, eps_f)
        if _is_array_like(ref) and jnp.asarray(ref).shape == wf.shape:
            return omb * wf + b_c * jnp.asarray(ref, dtype=_F32)
        raise ValueError(f"shrink_beta > 0 requires rng_key or init_params array for {ps!r}")

    def _leaf(kp: Any, leaf: Any, ref: Any, key: jax.Array | None = None) -> Any:
        if not _is_array_like(leaf):
            return leaf
        arr = jnp.asarray(leaf)
        if arr.size == 0 or not jnp.issubdtype(arr.dtype, jnp.floating) or arr.ndim < 1:
            return leaf
        ps = jax.tree_util.keystr(kp, simple=True, separator=".").lower()
        segs = tuple(s for s in ps.split(".") if s)
        leaf_name, wf = (segs[-1] if segs else ""), arr.astype(_F32)

        if any(ps.startswith(p) for p in ex_prefixes) or any(s in ps for s in ex_subs):
            return leaf

        if _matches_readout(segs, leaf_name, ro_keys):
            tn = _resolve_target_norm(ref, arr.shape, ps)
            out = wf
            if beta_f > 0.0:
                has_tn = jnp.isfinite(tn) & (tn > eps_f)
                out = jnp.where(has_tn, _sp(wf, ref, jnp.where(has_tn, tn, _F32(1.0)), key, ps), wf)
            if cap_val is not None:
                out = _scale_frob(out, cap_val, eps_f, cap_only=True)
            return out.astype(arr.dtype)

        skip = arr.ndim < min_ndim or _is_bias_leaf(leaf_name) or leaf_name in ex_leaves
        if skip:
            return leaf

        tn = _resolve_target_norm(ref, arr.shape, ps)
        has_tn = jnp.isfinite(tn) & (tn > eps_f)
        safe_tn = jnp.where(has_tn, tn, _F32(1.0))
        proj = _scale_frob(wf, safe_tn, eps_f)
        if beta_f > 0.0:
            proj = _scale_frob(_sp(proj, ref, safe_tn, key, ps), safe_tn, eps_f)
        return jnp.where(has_tn, proj, wf).astype(arr.dtype)

    if rng_key is None:
        return jax.tree_util.tree_map_with_path(_leaf, params, init_norms_or_params)
    subkeys = list(jax.random.split(rng_key, treedef.num_leaves))
    return jax.tree_util.tree_map_with_path(
        _leaf, params, init_norms_or_params, jax.tree_util.tree_unflatten(treedef, subkeys)
    )


def apply_singular_clip_jax(
    params: Any,
    *,
    c_max: float = 2.0,
    c_min: float | None = None,
    readout_key_substrings: tuple[str, ...] = DEFAULT_READOUT_KEYS,
    exclude_leaf_names: tuple[str, ...] = DEFAULT_EXCLUDE_LEAF_NAMES,
    exclude_key_substrings: tuple[str, ...] = ("embed", "emb"),
    exclude_prefixes: tuple[str, ...] = (),
    eps: float = 1e-12,
) -> Any:
    """Exact scale-guarded SVD SingularClip (`arXiv:2608.18319` Thm. 4.2) on 2D trunk weights."""
    cmax_f = _check_float(c_max, "c_max", lo=0.0, strict_lo=True)
    if c_min is None:
        if cmax_f < 1.0:
            raise ValueError(f"c_max must be >= 1.0 when c_min is None, got {c_max!r}")
        cmin_f = 1.0 / cmax_f
    else:
        cmin_f = _check_float(c_min, "c_min", lo=0.0, strict_lo=True)
        if cmin_f > cmax_f:
            raise ValueError(f"c_min ({cmin_f}) must be <= c_max ({cmax_f})")
    eps_f = _F32(_check_float(eps, "eps", lo=0.0, strict_lo=True))

    treedef = jax.tree_util.tree_structure(params)
    if treedef.num_leaves == 0:
        raise ValueError("params must be non-empty")

    ro_keys = tuple(s.lower() for s in readout_key_substrings)
    ex_leaves = frozenset(s.lower() for s in exclude_leaf_names)
    ex_subs = tuple(s.lower() for s in exclude_key_substrings)
    ex_prefixes = tuple(s.lower() for s in exclude_prefixes if s)
    cmin_c, cmax_c, z0, z1 = _F32(cmin_f), _F32(cmax_f), _F32(0.0), _F32(1.0)

    def _leaf(kp: Any, leaf: Any) -> Any:
        if not _is_array_like(leaf):
            return leaf
        arr = jnp.asarray(leaf)
        if arr.size == 0 or not jnp.issubdtype(arr.dtype, jnp.floating) or arr.ndim != 2:
            return leaf
        ps = jax.tree_util.keystr(kp, simple=True, separator=".").lower()
        segs = tuple(s for s in ps.split(".") if s)
        leaf_name = segs[-1] if segs else ""
        if (
            any(ps.startswith(p) for p in ex_prefixes)
            or any(s in ps for s in ex_subs)
            or _matches_readout(segs, leaf_name, ro_keys)
            or _is_bias_leaf(leaf_name)
            or leaf_name in ex_leaves
        ):
            return leaf

        wf = arr.astype(_F32)
        max_abs = jnp.max(jnp.abs(wf))
        ok = (max_abs > eps_f) & jnp.isfinite(max_abs)
        safe_s = jnp.where(ok, max_abs, z1)
        wu = jnp.where(ok, wf / safe_s, z0)
        u, s_u, vh = jnp.linalg.svd(wu, full_matrices=False)
        s_true = jnp.where(s_u > z0, safe_s * s_u, z0)
        s_clip = jnp.clip(s_true, cmin_c, cmax_c)
        proj = (u * s_clip[None, :]) @ vh
        return jnp.where(ok, proj, wf).astype(arr.dtype)

    return jax.tree_util.tree_map_with_path(_leaf, params)


def _policy_prep(
    logp_new: jax.Array,
    logp_old: jax.Array,
    adv: jax.Array,
    mask: jax.Array | None,
    eps_low: float,
    eps_high: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array, jax.Array]:
    el = _check_float(eps_low, "eps_low", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)
    eh = _check_float(eps_high, "eps_high", lo=0.0)
    lp_n, lp_o = jnp.asarray(logp_new, dtype=_F32), jnp.asarray(logp_old, dtype=_F32)
    adv_sg = lax.stop_gradient(jnp.asarray(adv, dtype=_F32))
    if lp_n.size == 0 or lp_o.shape != lp_n.shape or adv_sg.shape != lp_n.shape:
        raise ValueError(f"mismatched/empty shapes: {lp_n.shape}, {lp_o.shape}, {adv_sg.shape}")
    m_arr = None if mask is None else jnp.asarray(mask)
    if m_arr is not None:
        if m_arr.shape != lp_n.shape:
            raise ValueError(f"mask shape {m_arr.shape} must match logp_new {lp_n.shape}")
        act, z0 = m_arr.astype(_F32) > _F32(0.0), _F32(0.0)
        lp_n, lp_o = jnp.where(act, lp_n, z0), jnp.where(act, lp_o, z0)
        adv_sg = jnp.where(act, adv_sg, z0)
    log_r = jnp.clip(lp_n - lp_o, _F32(-_LOG_RATIO_CLIP), _F32(_LOG_RATIO_CLIP))
    return lp_n, adv_sg, log_r, jnp.exp(log_r), m_arr, _F32(1.0 - el), _F32(1.0 + eh)


def _policy_metrics(
    lo_m: jax.Array, hi_m: jax.Array, ratio: jax.Array, log_r: jax.Array, m: jax.Array | None
) -> dict[str, jax.Array]:
    return {
        "clip_frac_low": _masked_mean(lo_m.astype(_F32), m),
        "clip_frac_high": _masked_mean(hi_m.astype(_F32), m),
        "approx_kl": _masked_mean((ratio - _F32(1.0)) - log_r, m),
    }


def _top_adv_mask(
    adv_sg: jax.Array, base_mask: jax.Array | None, frac: float
) -> tuple[jax.Array | None, jax.Array]:
    if frac >= 1.0:
        return base_mask, jnp.bool_(False)
    flat = adv_sg.reshape((-1,))
    bw = jnp.ones(flat.shape, _F32) if base_mask is None else base_mask.reshape((-1,)).astype(_F32)
    has_nan_m = jnp.bool_(False) if base_mask is None else jnp.any(jnp.isnan(bw))
    active = bw > _F32(0.0)
    has_active_nan = jnp.any(active & jnp.isnan(flat))
    clean = jnp.where(jnp.isnan(flat), _F32(-jnp.inf), flat)
    s_desc = jnp.sort(jnp.where(active, clean, _F32(-jnp.inf)))[::-1]
    i32 = jnp.int32
    k_keep = jnp.maximum(i32(1), jnp.ceil(jnp.sum(active.astype(_F32)) * _F32(frac)).astype(i32))
    thresh = s_desc[jnp.clip(k_keep - i32(1), i32(0), i32(flat.size - 1))]
    keep_w = jnp.where(active & (clean >= thresh), bw, _F32(0.0)).reshape(adv_sg.shape)
    return lax.stop_gradient(jnp.where(has_nan_m, _F32(jnp.nan), keep_w)), has_active_nan


def dapo_clip_higher_loss_jax(
    logp_new: jax.Array,
    logp_old: jax.Array,
    adv: jax.Array,
    mask: jax.Array | None = None,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    top_adv_frac: float = 1.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """DAPO Asymmetric Clip-Higher PPO loss (`arXiv:2503.14476`) + optional top-k% adv filter."""
    frac = _check_float(top_adv_frac, "top_adv_frac", lo=0.0, hi=1.0, strict_lo=True)
    _, adv_sg, lr, r, m_arr, lo, hi = _policy_prep(logp_new, logp_old, adv, mask, eps_low, eps_high)
    em, has_nan_adv = _top_adv_mask(adv_sg, m_arr, frac)
    surr = jnp.minimum(r * adv_sg, jnp.clip(r, lo, hi) * adv_sg)
    loss = jnp.where(has_nan_adv, _F32(jnp.nan), -_masked_mean(surr, em))
    m = _policy_metrics((r < lo) & (adv_sg < _F32(0.0)), (r > hi) & (adv_sg > _F32(0.0)), r, lr, em)
    return loss, m


def cispo_policy_loss_jax(
    logp_new: jax.Array,
    logp_old: jax.Array,
    adv: jax.Array,
    mask: jax.Array | None = None,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Exact CISPO policy loss (`arXiv:2506.13585`) preserving rare high-advantage gradients."""
    lp_n, adv_sg, lr, r, m_arr, lo, hi = _policy_prep(
        logp_new, logp_old, adv, mask, eps_low, eps_high
    )
    clipped_is = lax.stop_gradient(jnp.clip(r, lo, hi))
    return -_masked_mean(clipped_is * lp_n * adv_sg, m_arr), _policy_metrics(
        r < lo, r > hi, r, lr, m_arr
    )
