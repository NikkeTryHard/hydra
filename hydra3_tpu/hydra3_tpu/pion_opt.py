"""Per-head high-pass Pion optimizer (arXiv:2605.19282) and SingularClip guard (arXiv:2608.18319)."""

from __future__ import annotations

import functools
import importlib
import importlib.util
import math
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

PION_PROMO_COEFFS: tuple[float, float, float] = (1.875, -1.25, 0.375)
PION_SUPP_COEFFS: tuple[float, float, float] = (0.0, 2.5, -1.5)
MUON_NS5_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
MOONSHOT_RMS_SCALE: float = 0.2

ScalarSchedule = float | Callable[[jax.Array], jax.Array]
LeafPredicate = Callable[[str, Any], bool]
HeadSpecFn = Callable[[str, jax.Array], tuple[int, int]]
NsScheduleFn = Callable[[str, jax.Array], tuple[int, int]]

_SKIP_ROOTS = frozenset(
    ("stem", "readout", "belief", "reading", "attnres", "event_gru", "draw_cv37", "cand_target")
)
_SKIP_HEAD_NAMES = frozenset(
    ("w_out", "lm_head", "head", "w_rank4", "w_hlgauss", "w_perm24", "w_cand_feat", "pma_seeds")
)
_WD_EXEMPT_NAMES = frozenset(("gamma", "b", "bias", "b1_bias", "pma_seeds", "w_sb1", "w_sb2"))
_QKV_OUT = frozenset(("w_q", "w_k", "w_v", "q_proj", "k_proj", "v_proj"))
_O_PROJ = frozenset(("w_o", "o_proj"))
_ATTN_NAMES = _QKV_OUT | _O_PROJ | frozenset(("w_qgkv", "qgkv_proj", "w_qkv", "qkv_proj"))
_CLIP_KEYS = (
    ("max_sv", jnp.max, "max_sv"),
    ("min_sv", jnp.min, "min_sv"),
    ("max_cond_num", jnp.max, "cond_num"),
    ("mean_eff_rank", jnp.mean, "eff_rank"),
    ("clipped_frac", jnp.mean, "clipped_frac"),
    ("post_max_cond_num", jnp.max, "post_cond_num"),
)


class GradientTransformation(NamedTuple):
    init: Callable[[Any], Any]
    update: Callable[..., tuple[Any, Any]]


class PionAdamWState(NamedTuple):
    step: jax.Array
    pion_m: Any
    adam_m: Any
    adam_v: Any


def _check_int(value: int, name: str, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}")
    return value


def _check_float(
    value: float,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    lo_open: bool = False,
    hi_open: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if lo is not None and (fval <= lo if lo_open else fval < lo):
        raise ValueError(f"{name} out of lower bound ({lo}), got {value!r}")
    if hi is not None and (fval >= hi if hi_open else fval > hi):
        raise ValueError(f"{name} out of upper bound ({hi}), got {value!r}")
    return fval


def _validate_2d_float(arr: jax.Array, fn_name: str) -> None:
    if not isinstance(arr, jax.Array) or not jnp.issubdtype(arr.dtype, jnp.floating):
        raise ValueError(
            f"{fn_name} expects a floating jax.Array, got {type(arr)} / {getattr(arr, 'dtype', None)}"
        )
    if arr.ndim != 2 or min(arr.shape) <= 0:
        raise ValueError(f"{fn_name} expects non-empty 2D matrix, got shape {arr.shape}")


def apply_updates(params: Any, updates: Any) -> Any:
    """Apply additive updates (`p + u`), matching `optax.apply_updates`."""
    return jax.tree_util.tree_map(
        lambda p, u: p if u is None else jnp.asarray(p + u, dtype=jnp.asarray(p).dtype),
        params,
        updates,
        is_leaf=lambda x: x is None,
    )


def eval_ns_polynomial(s: jax.Array, coeffs: tuple[float, float, float]) -> jax.Array:
    """Evaluate odd quintic spectral transfer polynomial `a*s + b*s^3 + c*s^5`."""
    a, b, c = coeffs
    s1 = jnp.asarray(s, dtype=jnp.float32)
    s2 = s1 * s1
    return jnp.float32(a) * s1 + (jnp.float32(b) + jnp.float32(c) * s2) * s2 * s1


def _run_ns_2d(
    g: jax.Array, coeffs: tuple[tuple[float, float, float], ...], eps: float, compute_dtype: Any
) -> jax.Array:
    _validate_2d_float(g, "Newton-Schulz")
    eps_f = jnp.float32(_check_float(eps, "eps", lo=0.0, lo_open=True))
    g32 = jnp.asarray(g, dtype=jnp.float32)
    is_finite = jnp.all(jnp.isfinite(g32))
    g_fin = jnp.where(is_finite, g32, jnp.float32(0.0))

    # Max-abs prescaling prevents float32 overflow on ~1e20 and underflow on ~1e-22 gradients.
    max_abs = jnp.max(jnp.abs(g_fin))
    has_norm = max_abs > jnp.float32(0.0)
    g_scaled = jnp.where(has_norm, g_fin / jnp.where(has_norm, max_abs, jnp.float32(1.0)), 0.0)
    norm_s_sq = jnp.sum(g_scaled * g_scaled)
    norm_s = jnp.sqrt(jnp.where(has_norm, norm_s_sq, jnp.float32(1.0)))
    cur = jnp.where(has_norm, g_scaled / (norm_s + eps_f), jnp.float32(0.0))

    transposed, dt = g.shape[0] > g.shape[1], jnp.dtype(compute_dtype)
    cur = cur.T if transposed else cur
    prec = lax.Precision.DEFAULT if dt == jnp.bfloat16 else lax.Precision.HIGHEST
    # Preserve free FP32 MXU accumulation on TPU/GPU while avoiding XLA:CPU BF16xBF16->F32 crash.
    dot_out = dt if (dt == jnp.bfloat16 and jax.default_backend() == "cpu") else jnp.float32
    for a, b, c in coeffs:
        x_in = cur.astype(dt)
        a_m = jnp.matmul(x_in, x_in.T, precision=prec, preferred_element_type=dot_out)
        a_in = a_m.astype(dt)
        a2_m = jnp.matmul(a_in, a_in, precision=prec, preferred_element_type=dot_out)
        b_f = jnp.float32(b) * a_m.astype(jnp.float32) + jnp.float32(c) * a2_m.astype(jnp.float32)
        bx32 = jnp.matmul(
            b_f.astype(dt), x_in, precision=prec, preferred_element_type=dot_out
        ).astype(jnp.float32)
        cur = bx32 if a == 0.0 else (jnp.float32(a) * x_in.astype(jnp.float32) + bx32)
    cur = cur.T if transposed else cur
    out = jnp.where(is_finite, cur, jnp.float32(jnp.nan))
    return out.astype(g.dtype)


def pion_newton_schulz_5(
    g: jax.Array,
    *,
    k_promote: int = 2,
    k_suppress: int = 3,
    eps: float = 1e-7,
    compute_dtype: Any = jnp.bfloat16,
) -> jax.Array:
    """Fan et al. (arXiv:2605.19282) high-pass Promotion-then-Suppression Newton-Schulz."""
    kp, ks = _check_int(k_promote, "k_promote"), _check_int(k_suppress, "k_suppress")
    if kp + ks < 1:
        raise ValueError("k_promote + k_suppress must be >= 1")
    return _run_ns_2d(g, (PION_PROMO_COEFFS,) * kp + (PION_SUPP_COEFFS,) * ks, eps, compute_dtype)


def muon_newton_schulz_5(
    g: jax.Array, *, steps: int = 5, eps: float = 1e-7, compute_dtype: Any = jnp.bfloat16
) -> jax.Array:
    """Vanilla 5-step Muon Newton-Schulz `(3.4445, -4.7750, 2.0315)` for spectral comparison."""
    return _run_ns_2d(g, (MUON_NS5_COEFFS,) * _check_int(steps, "steps", 1), eps, compute_dtype)


def pion_orthogonalize_matrix(
    g: jax.Array,
    *,
    num_heads: int = 1,
    head_axis: int = -1,
    rms_match: bool = True,
    rms_scale: float = MOONSHOT_RMS_SCALE,
    k_promote: int = 2,
    k_suppress: int = 3,
    eps: float = 1e-7,
    compute_dtype: Any = jnp.bfloat16,
) -> jax.Array:
    """Orthogonalize 2D matrix with batched per-head `vmap` slicing and Moonshot RMS matching."""
    _validate_2d_float(g, "pion_orthogonalize_matrix")
    heads_n = _check_int(num_heads, "num_heads", 1)
    if head_axis not in (-2, -1, 0, 1):
        raise ValueError(f"head_axis must be in (-2, -1, 0, 1), got {head_axis!r}")
    axis, (rows, cols) = head_axis % 2, g.shape
    if g.shape[axis] % heads_n != 0:
        raise ValueError(f"Axis {axis} size {g.shape[axis]} not divisible by num_heads={heads_n}")
    kp, ks = _check_int(k_promote, "k_promote"), _check_int(k_suppress, "k_suppress")
    if kp + ks < 1:
        raise ValueError("k_promote + k_suppress must be >= 1")
    coeffs = (PION_PROMO_COEFFS,) * kp + (PION_SUPP_COEFFS,) * ks
    ns = functools.partial(_run_ns_2d, coeffs=coeffs, eps=eps, compute_dtype=compute_dtype)
    if heads_n == 1:
        out, s_max = ns(g), max(rows, cols)
    else:
        h_dim, src = g.shape[axis] // heads_n, (g if axis == 0 else g.T)
        out_2d = jnp.reshape(
            jax.vmap(ns)(jnp.reshape(src, (heads_n, h_dim, src.shape[1]))), src.shape
        )
        out, s_max = (out_2d if axis == 0 else out_2d.T), max(h_dim, src.shape[1])
    if rms_match:
        scale_val = _check_float(rms_scale, "rms_scale", lo=0.0, lo_open=True)
        scale = jnp.float32(scale_val * math.sqrt(float(s_max)))
        out = (out.astype(jnp.float32) * scale).astype(out.dtype)
    return out


def singular_clip_matrix(
    w: jax.Array, *, c: float = 4.0, eps: float = 1e-12, skip_zero: bool = True
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Exact Frobenius projection `U @ diag(clip(S, 1/c, c)) @ V^T` guaranteeing `kappa <= c^2`."""
    _validate_2d_float(w, "singular_clip_matrix")
    c_val = _check_float(c, "c", lo=1.0)
    eps_f = jnp.float32(_check_float(eps, "eps", lo=0.0, lo_open=True))

    w32 = jnp.asarray(w, dtype=jnp.float32)
    all_finite = jnp.all(jnp.isfinite(w32))
    # Replace non-finite inputs before LAPACK/TPU SVD so sgesdd can never hang on +/-Inf.
    w_safe = jnp.where(all_finite, w32, jnp.float32(0.0))
    is_zero = jnp.max(jnp.abs(w_safe)) == jnp.float32(0.0)
    u, s, vh = jnp.linalg.svd(w_safe, full_matrices=False)

    lo, hi = jnp.float32(1.0 / c_val), jnp.float32(c_val)
    raw_mask = (s < lo) | (s > hi)
    bypass = is_zero if skip_zero else jnp.bool_(False)
    clipped_mask = jnp.where(bypass, jnp.zeros_like(raw_mask), raw_mask)
    s_clip = jnp.where(bypass, s, jnp.clip(s, lo, hi))
    do_proj = all_finite & (~bypass) & jnp.any(raw_mask)
    w_out = jnp.where(do_proj, ((u * s_clip[None, :]) @ vh).astype(w.dtype), w)

    max_sv, min_sv, s_sum = jnp.max(s), jnp.min(s), jnp.sum(s)
    has_mass = s_sum > jnp.float32(0.0)
    p = jnp.where(has_mass, s / jnp.maximum(s_sum, eps_f), jnp.float32(0.0))
    ent = -jnp.sum(jnp.where(p > 0.0, p * jnp.log(jnp.maximum(p, jnp.float32(1e-30))), 0.0))
    nan = jnp.float32(jnp.nan)
    post_cond = jnp.where(
        bypass, jnp.float32(0.0), jnp.max(s_clip) / jnp.maximum(jnp.min(s_clip), eps_f)
    )
    raw_stats = {
        "max_sv": max_sv,
        "min_sv": min_sv,
        "cond_num": jnp.where(has_mass, max_sv / jnp.maximum(min_sv, eps_f), jnp.float32(0.0)),
        "eff_rank": jnp.where(has_mass, jnp.exp(ent), jnp.float32(0.0)),
        "clipped_frac": jnp.mean(clipped_mask.astype(jnp.float32)),
        "post_cond_num": post_cond,
    }
    return w_out, {k: jnp.where(all_finite, v, nan) for k, v in raw_stats.items()}


def default_allows_weight_decay(path: str, param: Any) -> bool:
    """Disable decoupled WD on 1D/non-float leaves, norms, biases, embeddings, and SimBaV2."""
    if not isinstance(param, jax.Array) or not jnp.issubdtype(param.dtype, jnp.floating):
        return False
    if param.ndim < 2:
        return False
    low = path.lower()
    name = low.rsplit(".", 1)[-1]
    return not (
        "embed" in low
        or "norm" in low
        or "emb" in name
        or name in _WD_EXEMPT_NAMES
        or name.startswith(("gamma_", "b_", "bias_"))
        or name.endswith("_bias")
    )


def default_singular_clip_skip(path: str, leaf: Any) -> bool:
    """Skip non-2D/non-float leaves, embeddings, norms, biases, and readout/aux/GRU heads."""
    if not isinstance(leaf, jax.Array) or not jnp.issubdtype(leaf.dtype, jnp.floating):
        return True
    if leaf.ndim != 2:
        return True
    low = path.lower()
    parts = low.split(".")
    name = parts[-1]
    return (
        "embed" in low
        or "norm" in low
        or "emb" in name
        or name in ("gamma", "b", "bias", "b1_bias")
        or name.startswith(("gamma_", "b_", "bias_", "w_q_rank4"))
        or name.endswith("_bias")
        or name in _SKIP_HEAD_NAMES
        or parts[0] in _SKIP_ROOTS
    )


def _clip_summary(stats: list[dict[str, jax.Array]]) -> dict[str, jax.Array]:
    z = jnp.float32(0.0)
    if not stats:
        return {"num_clipped_tensors": jnp.int32(0), **{d: z for d, _, _ in _CLIP_KEYS}}
    n_clipped = jnp.sum(
        jnp.stack([(s["clipped_frac"] > jnp.float32(0.0)).astype(jnp.int32) for s in stats])
    )
    return {
        "num_clipped_tensors": n_clipped,
        **{dst: fn(jnp.stack([s[src] for s in stats])) for dst, fn, src in _CLIP_KEYS},
    }


def singular_clip_pytree(
    params: Any,
    *,
    c: float = 4.0,
    min_dim: int = 16,
    skip_pred: LeafPredicate | None = None,
    skip_zero: bool = True,
) -> tuple[Any, dict[str, jax.Array]]:
    """Apply `singular_clip_matrix` across eligible 2D hidden matrices in any JAX PyTree."""
    min_d, skip = _check_int(min_dim, "min_dim", 1), skip_pred or default_singular_clip_skip
    pl, td = jax.tree_util.tree_flatten_with_path(params)
    new_l, sts = [], []
    for kp, lf in pl:
        pstr = jax.tree_util.keystr(kp, simple=True, separator=".")
        ok = isinstance(lf, jax.Array) and jnp.issubdtype(lf.dtype, jnp.floating) and lf.ndim == 2
        if ok and min(lf.shape) >= min_d and not skip(pstr, lf):
            cl, st = singular_clip_matrix(lf, c=c, skip_zero=skip_zero)
            new_l.append(cl)
            sts.append(st)
        else:
            new_l.append(lf)
    return jax.tree_util.tree_unflatten(td, new_l), _clip_summary(sts)


def maybe_singular_clip_pytree(
    params: Any,
    step: jax.Array,
    *,
    every: int = 128,
    c: float = 4.0,
    min_dim: int = 16,
    skip_pred: LeafPredicate | None = None,
    skip_zero: bool = True,
) -> tuple[Any, dict[str, jax.Array]]:
    """JIT-pure periodic `singular_clip_pytree` triggered when `step > 0 and step % every == 0`."""
    period, s_i32 = _check_int(every, "every", 1), jnp.asarray(step, dtype=jnp.int32)
    return lax.cond(
        (s_i32 > jnp.int32(0)) & ((s_i32 % jnp.int32(period)) == jnp.int32(0)),
        functools.partial(
            singular_clip_pytree, c=c, min_dim=min_dim, skip_pred=skip_pred, skip_zero=skip_zero
        ),
        lambda p: (p, _clip_summary([])),
        params,
    )


def default_qkv_head_spec(
    path: str, param: jax.Array, *, num_heads: int = 4, out_axis: int = 0
) -> tuple[int, int]:
    """Infer `(num_slices, slice_axis)` for Hydra3 `[out, in]` Q/K/V/O & `w_gate_up` layouts."""
    if not isinstance(param, jax.Array) or param.ndim != 2:
        return (1, -1)
    if out_axis not in (-2, -1, 0, 1):
        raise ValueError(f"out_axis must be in (-2, -1, 0, 1), got {out_axis!r}")
    name, (rows, cols), o_ax = path.lower().rsplit(".", 1)[-1], param.shape, out_axis % 2
    if name in ("w_gate_up", "gate_up_proj"):
        if rows >= cols and rows % 2 == 0:
            return (2, 0)
        return (2, 1) if cols % 2 == 0 else (1, -1)
    if num_heads <= 1:
        return (1, -1)
    if name in ("w_qgkv", "qgkv_proj"):
        c_ax = 0 if rows == 4 * cols else (1 if cols == 4 * rows else o_ax)
        return (4 * num_heads, c_ax) if param.shape[c_ax] % (4 * num_heads) == 0 else (1, -1)
    if name in ("w_qkv", "qkv_proj"):
        c_ax = 0 if rows == 3 * cols else (1 if cols == 3 * rows else o_ax)
        return (3 * num_heads, c_ax) if param.shape[c_ax] % (3 * num_heads) == 0 else (1, -1)
    if name in _QKV_OUT:
        c_ax = o_ax if param.shape[o_ax] % num_heads == 0 else 1 - o_ax
        return (num_heads, c_ax) if param.shape[c_ax] % num_heads == 0 else (1, -1)
    if name in _O_PROJ:
        in_ax = 1 - o_ax
        c_ax = in_ax if param.shape[in_ax] % num_heads == 0 else o_ax
        return (num_heads, c_ax) if param.shape[c_ax] % num_heads == 0 else (1, -1)
    return (1, -1)


def default_pion_ns_schedule(
    path: str,
    param: jax.Array,
    *,
    attn_ks: tuple[int, int] = (2, 3),
    ffn_ks: tuple[int, int] = (3, 2),
) -> tuple[int, int]:
    """Use `Pion(2, 3)` on per-head attention slices and `Pion(3, 2)` on whole-matrix FFN/critic."""
    del param
    name = path.lower().rsplit(".", 1)[-1]
    return attn_ks if name in _ATTN_NAMES else ffn_ks


def make_pion_adamw_tx(
    learning_rate: ScalarSchedule = 1e-3,
    *,
    pion_learning_rate: ScalarSchedule | None = None,
    momentum: float = 0.95,
    nesterov: bool = True,
    k_promote: int = 2,
    k_suppress: int = 3,
    ffn_k_promote: int = 3,
    ffn_k_suppress: int = 2,
    ns_eps: float = 1e-7,
    compute_dtype: Any = jnp.bfloat16,
    rms_match: bool = True,
    rms_scale: float = MOONSHOT_RMS_SCALE,
    pion_weight_decay: float = 0.01,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    adam_weight_decay: float = 0.01,
    num_heads: int = 4,
    qkv_out_axis: int = 0,
    min_pion_dim: int = 16,
    is_pion_fn: LeafPredicate | None = None,
    head_spec_fn: HeadSpecFn | None = None,
    ns_schedule_fn: NsScheduleFn | None = None,
    weight_decay_mask_fn: LeafPredicate | None = None,
) -> GradientTransformation:
    """Build JIT-pure hybrid Pion (2D hidden, 1 buffer) + AdamW (1D/emb/readout, 2 buffers) tx."""
    if not callable(learning_rate):
        _check_float(learning_rate, "learning_rate", lo=0.0)
    if pion_learning_rate is not None and not callable(pion_learning_rate):
        _check_float(pion_learning_rate, "pion_learning_rate", lo=0.0)
    kp, ks = _check_int(k_promote, "k_promote"), _check_int(k_suppress, "k_suppress")
    fkp, fks = (
        _check_int(ffn_k_promote, "ffn_k_promote"),
        _check_int(ffn_k_suppress, "ffn_k_suppress"),
    )
    if kp + ks < 1 or fkp + fks < 1:
        raise ValueError("k_promote + k_suppress must be >= 1 for both attn and FFN schedules")
    heads_n, min_d = _check_int(num_heads, "num_heads", 1), _check_int(min_pion_dim, "min_dim", 1)
    mom = _check_float(momentum, "momentum", lo=0.0, hi=1.0, hi_open=True)
    b1 = _check_float(adam_b1, "adam_b1", lo=0.0, hi=1.0, hi_open=True)
    b2 = _check_float(adam_b2, "adam_b2", lo=0.0, hi=1.0, hi_open=True)
    _check_float(ns_eps, "ns_eps", lo=0.0, lo_open=True)
    _check_float(adam_eps, "adam_eps", lo=0.0, lo_open=True)
    rms_s = _check_float(rms_scale, "rms_scale", lo=0.0, lo_open=True)
    p_wd = _check_float(pion_weight_decay, "pion_weight_decay", lo=0.0)
    a_wd = _check_float(adam_weight_decay, "adam_weight_decay", lo=0.0)

    p_lr_s = learning_rate if pion_learning_rate is None else pion_learning_rate
    pion_pred = is_pion_fn or (
        lambda p, a: (
            isinstance(a, jax.Array)
            and jnp.issubdtype(a.dtype, jnp.floating)
            and a.ndim == 2
            and min(a.shape) >= min_d
            and not default_singular_clip_skip(p, a)
        )
    )
    qkv_spec = head_spec_fn or functools.partial(
        default_qkv_head_spec, num_heads=heads_n, out_axis=qkv_out_axis
    )
    ns_sched = ns_schedule_fn or functools.partial(
        default_pion_ns_schedule, attn_ks=(kp, ks), ffn_ks=(fkp, fks)
    )
    wd_mask = weight_decay_mask_fn or default_allows_weight_decay

    def init_fn(params: Any) -> PionAdamWState:
        pl, td = jax.tree_util.tree_flatten_with_path(params, is_leaf=lambda x: x is None)
        fl = [
            isinstance(lf, jax.Array)
            and jnp.issubdtype(lf.dtype, jnp.floating)
            and lf.ndim == 2
            and pion_pred(jax.tree_util.keystr(kp_, simple=True, separator="."), lf)
            for kp_, lf in pl
        ]
        pm = [jnp.zeros(lf.shape, jnp.float32) if f else None for (_, lf), f in zip(pl, fl)]
        am = [
            None if (lf is None or f) else jnp.zeros(jnp.shape(lf), jnp.float32)
            for (_, lf), f in zip(pl, fl)
        ]
        av = [None if m is None else jnp.zeros_like(m) for m in am]
        uf = jax.tree_util.tree_unflatten
        return PionAdamWState(jnp.int32(0), uf(td, pm), uf(td, am), uf(td, av))

    def update_fn(
        updates: Any, state: PionAdamWState, params: Any = None
    ) -> tuple[Any, PionAdamWState]:
        s_new = state.step + jnp.int32(1)
        lr_a = jnp.float32(learning_rate(state.step) if callable(learning_rate) else learning_rate)
        lr_p = jnp.float32(p_lr_s(state.step) if callable(p_lr_s) else p_lr_s)
        bc1 = jnp.float32(1.0) - jnp.power(jnp.float32(b1), s_new.astype(jnp.float32))
        bc2 = jnp.float32(1.0) - jnp.power(jnp.float32(b2), s_new.astype(jnp.float32))
        pg, td = jax.tree_util.tree_flatten_with_path(updates, is_leaf=lambda x: x is None)
        lv = jax.tree_util.tree_leaves
        pm_l, am_l, av_l = (lv(t, is_leaf=lambda x: x is None) for t in state[1:])
        p_l = [None] * len(pg) if params is None else lv(params, is_leaf=lambda x: x is None)
        b1p, b1a, b2a = jnp.float32(mom), jnp.float32(b1), jnp.float32(b2)
        rows: list[tuple[Any, Any, Any, Any]] = []
        for (kp_, g), pm, am, av, p in zip(pg, pm_l, am_l, av_l, p_l):
            if g is None:
                rows.append((None, pm, am, av))
                continue
            pstr = jax.tree_util.keystr(kp_, simple=True, separator=".")
            ref = g if p is None else p
            ref_arr = jnp.asarray(ref)
            g32 = jnp.asarray(g, jnp.float32)
            out_dt = ref_arr.dtype if jnp.issubdtype(ref_arr.dtype, jnp.floating) else jnp.float32
            if pm is not None:
                m_new = b1p * pm + (jnp.float32(1.0) - b1p) * g32
                g_in = (b1p * m_new + (jnp.float32(1.0) - b1p) * g32) if nesterov else m_new
                n_h, h_ax = qkv_spec(pstr, ref_arr)
                l_kp, l_ks = ns_sched(pstr, ref_arr)
                u_s = pion_orthogonalize_matrix(
                    g_in,
                    num_heads=n_h,
                    head_axis=h_ax,
                    rms_match=rms_match,
                    rms_scale=rms_s,
                    k_promote=l_kp,
                    k_suppress=l_ks,
                    eps=ns_eps,
                    compute_dtype=compute_dtype,
                )
                wd, lr, st_r = p_wd, lr_p, (m_new, None, None)
            else:
                m_new = b1a * am + (jnp.float32(1.0) - b1a) * g32
                v_new = b2a * av + (jnp.float32(1.0) - b2a) * (g32 * g32)
                v_hat = v_new / bc2
                has_v = v_hat > jnp.float32(0.0)
                v_sqrt = jnp.where(has_v, jnp.sqrt(jnp.where(has_v, v_hat, jnp.float32(1.0))), 0.0)
                u_s = (m_new / bc1) / (v_sqrt + jnp.float32(adam_eps))
                wd, lr, st_r = a_wd, lr_a, (None, m_new, v_new)
            if wd_mask(pstr, ref) and wd > 0.0:
                if p is None:
                    raise ValueError(f"params required for weight decay on {pstr!r}")
                u_s = u_s + jnp.float32(wd) * jnp.asarray(p, dtype=jnp.float32)
            rows.append(((-lr * u_s).astype(out_dt), *st_r))
        nu, npm, nam, nav = (list(c) for c in zip(*rows)) if rows else ([], [], [], [])
        uf = jax.tree_util.tree_unflatten
        return uf(td, nu), PionAdamWState(s_new, uf(td, npm), uf(td, nam), uf(td, nav))

    if importlib.util.find_spec("optax") is not None:
        return importlib.import_module("optax").GradientTransformation(init_fn, update_fn)
    return GradientTransformation(init_fn, update_fn)
