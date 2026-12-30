"""Pure-JAX S-LR-AttnRes (arXiv:2607.09694), OASIS Softmax_1 (arXiv:2605.17887),
and Saunshi Zero-Inference-Cost Cosine Block Regularizer (arXiv:2502.17416).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

OASIS_RAW_BETA_INIT: float = -5.0
OASIS_BETA_INIT: float = 0.007
BASELINE_5M_CLEAN_PARAMS: int = 5_460_000
_LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.(.+)$")


def _check_pos_int(value: int, name: str, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}")
    return value


def _check_pos_float(value: float, name: str) -> float:
    fval = float(value)
    if isinstance(value, bool) or not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}")
    return fval


def _scale_unit(x: jax.Array, safe_scale: jax.Array) -> jax.Array:
    """Divide `x` by positive `safe_scale` via two half-exponent steps to avoid FTZ subnormals."""
    inv_half = lax.stop_gradient(lax.rsqrt(safe_scale))
    return (x * inv_half) * inv_half


def oasis_beta_from_raw(raw_beta: float | jax.Array = OASIS_RAW_BETA_INIT) -> jax.Array:
    """Map unconstrained `raw_beta` to non-negative OASIS coupling `softplus(raw_beta)`."""
    return jax.nn.softplus(jnp.asarray(raw_beta, dtype=jnp.float32))


def _broadcast_null_bias(
    null_bias: float | jax.Array, logits_shape: tuple[int, ...], axis_norm: int, dtype: Any
) -> jax.Array:
    kd_shape = logits_shape[:axis_norm] + (1,) + logits_shape[axis_norm + 1 :]
    nb = jnp.asarray(null_bias, dtype=dtype)
    if nb.ndim in (0, len(logits_shape)):
        return jnp.broadcast_to(nb, kd_shape)
    if nb.ndim == len(logits_shape) - 1:
        return jnp.broadcast_to(jnp.expand_dims(nb, axis=axis_norm), kd_shape)
    raise ValueError(f"null_bias shape {nb.shape} incompatible with logits shape {logits_shape}")


def softmax1_with_null_mass(
    logits: jax.Array,
    axis: int = -1,
    mask: jax.Array | None = None,
    null_bias: float | jax.Array = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Stable OASIS `Softmax_1`: `exp(z_i)/(exp(b)+sum exp(z_j))` returning `(weights, null_mass)`.

    Handles `+/-1e4` logits, all-masked rows (exact `0.0`, finite `jax.grad`), `null_bias=-inf`
    (exact standard `softmax`), `null_bias=+inf` (exact `w=0.0, null_mass=1.0` for finite logits),
    and explicit `NaN` propagation when `null_bias` or unmasked logits are `NaN`.
    """
    dtype = jnp.result_type(logits, jnp.float32)
    z = jnp.asarray(logits, dtype=dtype)
    if z.ndim == 0:
        raise ValueError("softmax1 requires logits with ndim >= 1")
    if isinstance(axis, bool) or not isinstance(axis, int) or not (-z.ndim <= axis < z.ndim):
        raise ValueError(f"axis={axis!r} out of bounds for logits with ndim={z.ndim}")
    ax = axis % z.ndim
    if z.shape[ax] == 0:
        raise ValueError(f"softmax1 cannot reduce over empty axis {axis} of shape {z.shape}")

    zero, one, neg_inf, nan_v = (jnp.asarray(v, dtype=dtype) for v in (0.0, 1.0, -jnp.inf, jnp.nan))
    nb = _broadcast_null_bias(null_bias, z.shape, ax, dtype)
    mask_b = (
        jnp.ones(z.shape, dtype=jnp.bool_)
        if mask is None
        else jnp.broadcast_to(jnp.asarray(mask, dtype=jnp.bool_), z.shape)
    )
    null_disabled = jnp.isneginf(nb)
    null_pos_inf = jnp.isposinf(nb)
    nb_is_nan = jnp.isnan(nb)
    has_finite_null = (~null_disabled) & (~null_pos_inf) & (~nb_is_nan)

    valid_nan = jnp.any(mask_b & jnp.isnan(z), axis=ax, keepdims=True)
    valid_pos_inf_or_nan = jnp.any(
        mask_b & (jnp.isposinf(z) | jnp.isnan(z)), axis=ax, keepdims=True
    )
    null_dominates = null_pos_inf & (~valid_pos_inf_or_nan)
    bad_row = nb_is_nan | valid_nan | (null_pos_inf & valid_pos_inf_or_nan)

    max_valid = jnp.max(
        z if mask is None else jnp.where(mask_b, z, neg_inf), axis=ax, keepdims=True
    )
    m_raw = jnp.maximum(jnp.where(has_finite_null, nb, neg_inf), max_valid)
    m = lax.stop_gradient(jnp.where(jnp.isfinite(m_raw), m_raw, zero))

    active_z = mask_b & (~null_dominates)
    exp_z = jnp.where(active_z, jnp.exp(jnp.where(active_z, z - m, zero)), zero)
    exp_null = jnp.where(
        null_dominates,
        one,
        jnp.where(has_finite_null, jnp.exp(jnp.where(has_finite_null, nb - m, zero)), zero),
    )
    denom = exp_null + jnp.sum(exp_z, axis=ax, keepdims=True)
    has_denom = denom > zero
    safe_denom = jnp.where(has_denom, denom, one)

    weights = jnp.where(bad_row, nan_v, jnp.where(has_denom, exp_z / safe_denom, zero))
    null_mass_kd = jnp.where(bad_row, nan_v, jnp.where(has_denom, exp_null / safe_denom, zero))
    return weights, jnp.squeeze(null_mass_kd, axis=ax)


def softmax1(
    logits: jax.Array,
    axis: int = -1,
    mask: jax.Array | None = None,
    null_bias: float | jax.Array = 0.0,
) -> jax.Array:
    """Numerically stable OASIS / Miller `Softmax_1` (`exp(z_i) / (exp(b) + sum exp(z_j))`)."""
    weights, _ = softmax1_with_null_mass(logits, axis=axis, mask=mask, null_bias=null_bias)
    return weights


def _stack_sources(sources: Sequence[jax.Array] | jax.Array) -> jax.Array:
    if isinstance(sources, jax.Array):
        if sources.ndim < 2 or sources.shape[0] < 1:
            raise ValueError(f"Stacked sources must have shape [N>=1, ..., D], got {sources.shape}")
        return sources
    src_list = list(sources)
    if not src_list:
        raise ValueError("sources sequence must be non-empty")
    return jnp.stack(src_list, axis=0)


def slr_attnres_combine(
    sources: Sequence[jax.Array] | jax.Array,
    query_r: jax.Array,
    *,
    key_rank: int = 32,
    use_softmax1: bool = True,
    null_coupling_beta: float | jax.Array | None = None,
    token_null_mass: jax.Array | None = None,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
    """Sliced Low-Rank Attention Residuals (`arXiv:2607.09694`) + OASIS (`arXiv:2605.17887`).

    Slices `k_i = sources[..., -key_rank:]` (0% extra key cache), applies overflow-proof
    parameter-free RMSNorm over `key_rank`, scores unscaled `s_i = dot(RMSNorm(k_i), query_r)`,
    and mixes full-width values `[N, ..., D]`. Returns `(combined [..., D], weights [N, ...])`.

    OASIS coupling & edge behavior:
    - `null_coupling_beta` must be `>= 0` (parameterize via `oasis_beta_from_raw(raw_beta)`).
    - Per-branch `token_null_mass [N, ...]`: subtracts centered `beta * delta_psi` from logits.
    - Per-token/scalar `token_null_mass [...]`: requires `use_softmax1=True` (`null_bias = +beta*u`);
      raises `ValueError` if `use_softmax1=False` to prevent silently dropping the coupling.
    - When `N == 1` and `use_softmax1=True`, the null path remains active (`weight = sigmoid(s_0 - b) < 1`).
    """
    src_stack = _stack_sources(sources)
    n_src, width = int(src_stack.shape[0]), int(src_stack.shape[-1])
    rank = _check_pos_int(key_rank, "key_rank")
    if rank > width:
        raise ValueError(f"key_rank={rank} exceeds source width D={width}")
    eps_f = jnp.float32(_check_pos_float(eps, "eps"))
    q = jnp.asarray(query_r, dtype=jnp.float32)
    if q.shape != (rank,):
        raise ValueError(f"query_r must have shape ({rank},), got {q.shape}")

    out_dtype = src_stack.dtype if jnp.issubdtype(src_stack.dtype, jnp.floating) else jnp.float32
    xs = jnp.asarray(src_stack, dtype=jnp.float32)
    keys = xs[..., -rank:]
    k_max = lax.stop_gradient(jnp.max(jnp.abs(keys), axis=-1, keepdims=True))
    k_pos = k_max > jnp.float32(0.0)
    safe_k = jnp.where(k_pos, k_max, jnp.float32(1.0))
    ku = jnp.where(k_pos, _scale_unit(keys, safe_k), jnp.float32(0.0))
    eps_k = jnp.square(jnp.minimum(jnp.sqrt(eps_f) / safe_k, jnp.float32(1e18)))
    k_ms = jnp.where(k_pos, jnp.mean(ku * ku, axis=-1, keepdims=True) + eps_k, jnp.float32(1.0))
    keys_norm = jnp.where(k_pos, ku * lax.rsqrt(k_ms), jnp.float32(0.0))
    logits = jnp.sum(keys_norm * q, axis=-1)

    null_bias: float | jax.Array = 0.0
    if token_null_mass is not None:
        beta = (
            jnp.float32(OASIS_BETA_INIT)
            if null_coupling_beta is None
            else jnp.asarray(null_coupling_beta, dtype=jnp.float32)
        )
        psi = jnp.asarray(token_null_mass, dtype=jnp.float32)
        if psi.ndim == logits.ndim and psi.shape[0] == n_src:
            logits = logits - beta * (psi - jnp.mean(psi, axis=0, keepdims=True))
        elif psi.ndim in (0, logits.ndim - 1):
            if not use_softmax1:
                raise ValueError(
                    "Per-token/scalar token_null_mass requires use_softmax1=True "
                    "(standard softmax has no null path)"
                )
            null_bias = beta * psi
        else:
            raise ValueError(
                f"token_null_mass shape {psi.shape} incompatible with logits {logits.shape}"
            )

    weights = (
        softmax1(logits, axis=0, null_bias=null_bias)
        if use_softmax1
        else jax.nn.softmax(logits, axis=0)
    )
    return jnp.sum(weights[..., None] * xs, axis=0).astype(out_dtype), weights


def slr_attnres_residual_delta(
    sources: Sequence[jax.Array] | jax.Array,
    query_r: jax.Array,
    alpha_gate: float | jax.Array = 0.0,
    *,
    key_rank: int = 32,
    use_softmax1: bool = True,
    null_coupling_beta: float | jax.Array | None = None,
    token_null_mass: jax.Array | None = None,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
    """Zero-init warm-start bypass `sources[-1] + alpha_gate * (combined - sources[-1])`.

    At `query_r = 0, alpha_gate = 0`, yields exact `0.0` initial perturbation on `5m_clean`.
    Step-0 gradient flows directly to `alpha_gate` (`<dL/dy, combined - sources[-1]>`), while
    `dL/d(query_r)` is `0` at step 0 and becomes nonzero on step 1 once `alpha_gate != 0`.
    `null_coupling_beta` must be `>= 0`; see `slr_attnres_combine` for `N=1` `softmax1` details.
    """
    src_stack = _stack_sources(sources)
    combined, weights = slr_attnres_combine(
        src_stack,
        query_r,
        key_rank=key_rank,
        use_softmax1=use_softmax1,
        null_coupling_beta=null_coupling_beta,
        token_null_mass=token_null_mass,
        eps=eps,
    )
    out_dtype = src_stack.dtype if jnp.issubdtype(src_stack.dtype, jnp.floating) else jnp.float32
    latest_f = src_stack[-1].astype(jnp.float32)
    gate = jnp.asarray(alpha_gate, dtype=jnp.float32)
    return (latest_f + gate * (combined.astype(jnp.float32) - latest_f)).astype(out_dtype), weights


def count_slr_attnres_params(
    num_layers: int = 6,
    num_blocks: int = 3,
    key_rank: int = 32,
    *,
    include_final_read: bool = False,
    include_oasis_beta: bool = False,
    include_residual_gate: bool = False,
) -> int:
    """Return exact S-LR-AttnRes param count (`2*L*r`, independent of `num_blocks`, 0 cache)."""
    n_layers, n_blocks = (
        _check_pos_int(num_layers, "num_layers"),
        _check_pos_int(num_blocks, "num_blocks"),
    )
    rank = _check_pos_int(key_rank, "key_rank")
    if n_blocks > 2 * n_layers:
        raise ValueError(f"num_blocks={n_blocks} exceeds 2*num_layers={2 * n_layers}")
    sites = 2 * n_layers + int(include_final_read)
    return sites * (rank + int(include_oasis_beta) + int(include_residual_gate))


def slr_attnres_param_summary(
    num_layers: int = 6,
    num_blocks: int = 3,
    key_rank: int = 32,
    *,
    include_final_read: bool = False,
    include_oasis_beta: bool = False,
    include_residual_gate: bool = False,
    base_model_params: int = BASELINE_5M_CLEAN_PARAMS,
) -> dict[str, int | float]:
    """Return structured parameter and key-cache overhead summary for S-LR-AttnRes."""
    base_n = _check_pos_int(base_model_params, "base_model_params")
    total = count_slr_attnres_params(
        num_layers,
        num_blocks,
        key_rank,
        include_final_read=include_final_read,
        include_oasis_beta=include_oasis_beta,
        include_residual_gate=include_residual_gate,
    )
    sites = 2 * num_layers + int(include_final_read)
    return {
        "total_params": total,
        "query_params": sites * key_rank,
        "beta_params": sites if include_oasis_beta else 0,
        "gate_params": sites if include_residual_gate else 0,
        "num_read_sites": sites,
        "num_blocks": num_blocks,
        "key_rank": key_rank,
        "extra_key_cache_bytes": 0,
        "pct_of_base": 100.0 * float(total) / float(base_n),
    }


def init_slr_attnres_params(
    num_layers: int = 6,
    key_rank: int = 32,
    *,
    include_final_read: bool = False,
    include_oasis_beta: bool = False,
    include_residual_gate: bool = False,
) -> dict[str, jax.Array]:
    """Initialize zero-perturbation S-LR-AttnRes (+ optional OASIS beta/gate) parameters."""
    n_layers, rank = _check_pos_int(num_layers, "num_layers"), _check_pos_int(key_rank, "key_rank")
    params: dict[str, jax.Array] = {}
    for site in range(2 * n_layers + int(include_final_read)):
        params[f"slr_attnres.q.{site}"] = jnp.zeros((rank,), dtype=jnp.float32)
        if include_oasis_beta:
            params[f"slr_attnres.raw_beta.{site}"] = jnp.float32(OASIS_RAW_BETA_INIT)
        if include_residual_gate:
            params[f"slr_attnres.alpha_gate.{site}"] = jnp.float32(0.0)
    return params


def _normalize_layer_mapping(mapping: Mapping[Any, Any]) -> dict[str, Any]:
    parsed = [(str(k), _LAYER_KEY_RE.match(str(k)), v) for k, v in mapping.items()]
    layer_idxs = [int(m.group(1)) for _, m, _ in parsed if m is not None]
    min_idx = min(layer_idxs) if layer_idxs else 0
    out: dict[str, Any] = {}
    for raw_k, match, val in parsed:
        norm_k = f"layers.{int(match.group(1)) - min_idx}.{match.group(2)}" if match else raw_k
        if norm_k in out:
            raise ValueError(f"Key collision normalizing layer key {raw_k!r} -> {norm_k!r}")
        out[norm_k] = val
    return out


def _pair_2d_leaves(
    block_params_a: Any,
    block_params_b: Any,
    *,
    exclude_suffixes: tuple[str, ...] = ("b_graph",),
    _allow_prefix_strip: bool = True,
) -> list[tuple[jax.Array, jax.Array]]:
    if jax.tree_util.tree_structure(block_params_a) == jax.tree_util.tree_structure(block_params_b):
        pa, _ = jax.tree_util.tree_flatten_with_path(block_params_a)
        pb, _ = jax.tree_util.tree_flatten_with_path(block_params_b)
        pairs: list[tuple[jax.Array, jax.Array]] = []
        for (kp, wa), (_, wb) in zip(pa, pb):
            pstr = jax.tree_util.keystr(kp, simple=True, separator=".")
            is_a = isinstance(wa, (jax.Array, np.ndarray))
            is_b = isinstance(wb, (jax.Array, np.ndarray))
            if is_a != is_b:
                raise ValueError(
                    f"Mismatched leaf types at {pstr!r}: {type(wa).__name__} vs {type(wb).__name__}"
                )
            if not is_a:
                continue
            flt_a = bool(jnp.issubdtype(wa.dtype, jnp.floating))
            flt_b = bool(jnp.issubdtype(wb.dtype, jnp.floating))
            if flt_a != flt_b:
                raise ValueError(f"Mismatched dtypes at {pstr!r}: {wa.dtype} vs {wb.dtype}")
            if not flt_a:
                continue
            if wa.ndim >= 2 or wb.ndim >= 2:
                if wa.shape != wb.shape:
                    raise ValueError(
                        f"Mismatched weight shapes at {pstr!r}: {wa.shape} vs {wb.shape}"
                    )
                if exclude_suffixes and any(
                    pstr == s or pstr.endswith(f".{s}") for s in exclude_suffixes
                ):
                    continue
                pairs.append((jnp.asarray(wa), jnp.asarray(wb)))
        return pairs

    if (
        _allow_prefix_strip
        and isinstance(block_params_a, Mapping)
        and isinstance(block_params_b, Mapping)
    ):
        na = _normalize_layer_mapping(block_params_a)
        nb = _normalize_layer_mapping(block_params_b)
        if set(na) == set(nb):
            return _pair_2d_leaves(
                {k: na[k] for k in sorted(na)},
                {k: nb[k] for k in sorted(nb)},
                exclude_suffixes=exclude_suffixes,
                _allow_prefix_strip=False,
            )
    raise ValueError("block_params_a and block_params_b must share matching pytree structure")


def saunshi_cosine_block_reg(
    block_params_a: Any,
    block_params_b: Any,
    *,
    eps: float = 1e-8,
    exclude_suffixes: tuple[str, ...] = ("b_graph",),
) -> jax.Array:
    """Saunshi zero-inference-cost cosine block reg (`arXiv:2502.17416` Section 4).

    Computes scale-invariant `mean_k (1 - cos(W_{a,k}, W_{b,k}))` over paired `ndim >= 2`
    floating weight leaves (`jax.Array` or `np.ndarray`, skipping `exclude_suffixes` such
    as zero-init `b_graph`). Pre-scaled with double-where guards for `1e-25..1e35` and `0.0`.
    """
    eps_f = jnp.float32(_check_pos_float(eps, "eps"))
    pairs = _pair_2d_leaves(block_params_a, block_params_b, exclude_suffixes=exclude_suffixes)
    if not pairs:
        return jnp.float32(0.0)
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    dists: list[jax.Array] = []
    for wa, wb in pairs:
        af, bf = jnp.asarray(wa, dtype=jnp.float32), jnp.asarray(wb, dtype=jnp.float32)
        sa = lax.stop_gradient(jnp.max(jnp.abs(af)))
        sb = lax.stop_gradient(jnp.max(jnp.abs(bf)))
        sa_pos, sb_pos = sa > zero, sb > zero
        safe_sa, safe_sb = jnp.where(sa_pos, sa, one), jnp.where(sb_pos, sb, one)
        au = jnp.where(sa_pos, _scale_unit(af, safe_sa), zero)
        bu = jnp.where(sb_pos, _scale_unit(bf, safe_sb), zero)
        nau = jnp.sqrt(jnp.where(sa_pos, jnp.sum(au * au), one))
        nbu = jnp.sqrt(jnp.where(sb_pos, jnp.sum(bu * bu), one))
        na, nb = sa * nau, sb * nbu
        valid = sa_pos & sb_pos & (na > eps_f) & (nb > eps_f)
        raw_cos = jnp.sum(au * bu) / jnp.where(valid, nau * nbu, one)
        dists.append(one - jnp.where(valid, jnp.clip(raw_cos, -one, one), zero))
    return jnp.mean(jnp.stack(dists))


def saunshi_stack_cosine_reg(
    layer_blocks: Sequence[Any],
    *,
    block_size: int = 1,
    eps: float = 1e-8,
    exclude_suffixes: tuple[str, ...] = ("b_graph",),
) -> jax.Array:
    """Average `saunshi_cosine_block_reg` across adjacent `block_size`-layer blocks (Eq. 3)."""
    k = _check_pos_int(block_size, "block_size")
    n_layers = len(layer_blocks)
    if n_layers < 2 * k or (n_layers % k) != 0:
        raise ValueError(f"len(layer_blocks)={n_layers} must be a multiple of {k} and >= {2 * k}")
    terms = [
        saunshi_cosine_block_reg(
            layer_blocks[i * k + j],
            layer_blocks[(i + 1) * k + j],
            eps=eps,
            exclude_suffixes=exclude_suffixes,
        )
        for i in range(n_layers // k - 1)
        for j in range(k)
    ]
    return jnp.mean(jnp.stack(terms))


def measure_kurtosis_and_max_norm(x: jax.Array, *, eps: float = 1e-8) -> dict[str, jax.Array]:
    """Compute overflow-proof Pearson kurtosis `E[(x-mu)^4] / (Var(x)+eps)^2` and `max(|x|)`."""
    eps_f = jnp.float32(_check_pos_float(eps, "eps"))
    xf = jnp.asarray(x, dtype=jnp.float32)
    if xf.size == 0:
        raise ValueError("measure_kurtosis_and_max_norm requires a non-empty array")
    zero, one, cap = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(1e18)
    sqrt_eps = jnp.sqrt(eps_f)

    max_abs = jnp.max(jnp.abs(xf))
    has_mag = max_abs > zero
    safe_s = lax.stop_gradient(jnp.where(has_mag, max_abs, one))
    xs = jnp.where(has_mag, _scale_unit(xf, safe_s), zero)
    centered_s = xs - jnp.mean(xs)
    c_max_s = jnp.max(jnp.abs(centered_s))
    has_var = has_mag & (c_max_s > zero)
    safe_cs = lax.stop_gradient(jnp.where(has_var, c_max_s, one))
    u = jnp.where(has_var, _scale_unit(centered_s, safe_cs), zero)
    u2 = u * u
    eps_c = jnp.square(jnp.minimum((sqrt_eps / safe_s) / safe_cs, cap))
    safe_k_denom = jnp.where(has_var, jnp.square(jnp.mean(u2) + eps_c), one)
    kurtosis = jnp.where(has_var, jnp.mean(u2 * u2) / safe_k_denom, zero)
    eps_s = jnp.square(jnp.minimum(sqrt_eps / safe_s, cap))
    safe_rms_in = jnp.where(has_mag, jnp.mean(xs * xs) + eps_s, one)
    rms_norm = jnp.where(has_mag, safe_s * jnp.sqrt(safe_rms_in), sqrt_eps)
    return {
        "kurtosis": kurtosis,
        "excess_kurtosis": kurtosis - jnp.float32(3.0),
        "max_norm": max_abs,
        "rms_norm": rms_norm,
    }
