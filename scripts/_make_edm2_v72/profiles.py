from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .common import _SIGMA_COMPACT_RE, _SIGMA_DEC_RE, MAX_SIGMA_REL, _extract_gen


def _cap_affine_weight_l2(
    A: np.ndarray,
    b_col: np.ndarray,
    w_raw: np.ndarray,
    max_w_l2: float,
) -> tuple[np.ndarray, float]:
    """Project affine synthesis weights onto {sum(w)=1, ||w||_2 <= max_w_l2} via KKT ridge."""
    k = A.shape[0]
    min_feasible = 1.0 / math.sqrt(float(k))
    if max_w_l2 < min_feasible - 1.0e-12:
        raise ValueError(
            f"max_w_l2={max_w_l2:.6f} is infeasible for K={k} snapshots (min possible={min_feasible:.6f})"
        )
    if float(np.linalg.norm(w_raw)) <= max_w_l2 + 1.0e-12:
        return w_raw, 0.0

    ones = np.ones((k, 1), dtype=np.float64)
    eye = np.eye(k, dtype=np.float64)
    rhs = np.concatenate([b_col, np.array([1.0], dtype=np.float64)])

    def _solve_kkt_ridge(lam: float) -> np.ndarray:
        kkt = np.block([[A + lam * eye, ones], [ones.T, np.zeros((1, 1), dtype=np.float64)]])
        try:
            sol = np.linalg.solve(kkt, rhs)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(kkt, rhs, rcond=None)
        return sol[:k]

    lo = 0.0
    hi = max(float(np.mean(np.diag(A))) * 1.0e-6, 1.0e-9)
    while float(np.linalg.norm(_solve_kkt_ridge(hi))) > max_w_l2 and hi < 1.0e12:
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if float(np.linalg.norm(_solve_kkt_ridge(mid))) > max_w_l2:
            lo = mid
        else:
            hi = mid
    return _solve_kkt_ridge(hi), hi


def edm2_sigma_str(sigma_rel: float) -> str:
    """Format canonical EDM2 sigma suffix matching trainer._edm2_key_for_sigma.

    Examples: 0.03 -> '003', 0.05 -> '005', 0.075 -> '0075', 0.10 -> '010'.
    """
    s = float(sigma_rel)
    if (not math.isfinite(s)) or not (0.0 < s < MAX_SIGMA_REL):
        raise ValueError(
            f"sigma_rel must be finite and in (0, sqrt(1/12)≈{MAX_SIGMA_REL:.6f}), got {sigma_rel!r}"
        )
    scaled = s * 100.0
    if abs(scaled - round(scaled)) < 1.0e-6:
        return f"{round(scaled):03d}"
    return f"{s:.4f}".rstrip("0").replace(".", "")


def parse_sigma_from_label(label: str) -> float | None:
    """Extract sigma_rel float from an ema_kind tag or checkpoint filename."""
    s = label.strip()
    if not s:
        return None
    m_dec = _SIGMA_DEC_RE.search(s)
    if m_dec:
        val = float(m_dec.group(1))
        return val if 0.0 < val < MAX_SIGMA_REL else None
    m_cmp = _SIGMA_COMPACT_RE.search(s)
    if m_cmp:
        digits = m_cmp.group(1)
        val = float(f"{digits[0]}.{digits[1:]}")
        return val if 0.0 < val < MAX_SIGMA_REL else None
    return None


def infer_source_sigma(path: Path, meta: dict[str, str]) -> float:
    """Infer recorded EDM2 sigma_rel from checkpoint metadata or filename."""
    for meta_key in ("edm2_sigma_rel", "edm2_target_sigma_rel"):
        raw = meta.get(meta_key, "").strip()
        if raw:
            val = float(raw)
            if not (0.0 < val < MAX_SIGMA_REL):
                raise ValueError(f"{path}: invalid {meta_key}={raw!r}")
            return val
    for text in (meta.get("ema_kind", ""), path.name):
        parsed = parse_sigma_from_label(text)
        if parsed is not None:
            return parsed
    raise ValueError(
        f"{path}: could not infer EDM2 sigma_rel from metadata or filename; "
        "pass --src-sigmas explicitly"
    )


def infer_source_steps(paths: Sequence[Path], metas: Sequence[dict[str, str]]) -> list[float]:
    """Infer consistent positive training step offsets for all source checkpoints."""
    edm2_steps: list[float] = []
    for meta in metas:
        raw = meta.get("edm2_step", "").strip()
        try:
            val = float(raw) if raw else 0.0
        except ValueError:
            val = 0.0
        edm2_steps.append(val if math.isfinite(val) else 0.0)
    if all(s > 0.0 for s in edm2_steps):
        return edm2_steps

    decs: list[float] = []
    for meta in metas:
        raw = meta.get("total_decisions", "").strip()
        try:
            val = float(raw) if raw else 0.0
        except ValueError:
            val = 0.0
        decs.append(val if math.isfinite(val) else 0.0)
    if all(d > 0.0 for d in decs):
        return decs

    gens = [float(_extract_gen(p, m)) for p, m in zip(paths, metas)]
    if all(g > 0.0 for g in gens):
        return gens
    if (
        all(s == 0.0 for s in edm2_steps)
        and all(g == 0.0 for g in gens)
        and all(d == 0.0 for d in decs)
    ):
        return [1.0 for _ in paths]

    raise ValueError(
        "Inconsistent step metadata (edm2_step/total_decisions/gen) across EDM2 source "
        "checkpoints; pass --src-steps explicitly"
    )


def edm2_exp_to_sigma_rel(gamma: float) -> float:
    """Convert EDM2 power-function exponent gamma >= 0 to relative width sigma_rel (Eq. 123)."""
    g = float(gamma)
    if (not math.isfinite(g)) or g < 0.0:
        raise ValueError(f"gamma must be finite and >= 0, got {gamma!r}")
    return math.sqrt((g + 1.0) / (((g + 2.0) ** 2) * (g + 3.0)))


def edm2_sigma_rel_to_gamma(sigma_rel: float) -> float:
    """Convert EDM2 relative width sigma_rel to power-function exponent gamma (Eq. 126 / Alg. 2)."""
    s = float(sigma_rel)
    if (not math.isfinite(s)) or not (0.0 < s < MAX_SIGMA_REL):
        raise ValueError(
            f"sigma_rel must be finite and in (0, sqrt(1/12)≈{MAX_SIGMA_REL:.6f}), got {sigma_rel!r}"
        )
    t = 1.0 / (s * s)
    roots = np.roots([1.0, 7.0, 16.0 - t, 12.0 - t])
    real_roots = roots[np.abs(roots.imag) < 1.0e-7].real
    gamma = float(np.max(real_roots)) if real_roots.size > 0 else float(np.max(roots.real))
    return max(0.0, gamma)


def edm2_power_ema_beta(step: int, gamma: float) -> float:
    """Return EDM2 power-function EMA decay beta_t = (1 - 1/t)^(gamma + 1) (Eq. 127)."""
    t = max(1, int(step))
    if t <= 1:
        return 0.0
    return float((1.0 - 1.0 / float(t)) ** (float(gamma) + 1.0))


def power_function_response(ofs: float, sigma_rel: float, length: int) -> np.ndarray:
    """Construct normalized discrete power-EMA temporal response over t in [0, length) (Eq. 121)."""
    if ofs <= 0.0 or length <= 0:
        raise ValueError(f"ofs and length must be positive, got ofs={ofs}, length={length}")
    gamma = edm2_sigma_rel_to_gamma(sigma_rel)
    t = np.arange(length, dtype=np.float64)
    ratio = np.clip(t / float(ofs), 0.0, 1.0)
    resp = np.where(t <= float(ofs), np.power(ratio, gamma), 0.0) * (gamma + 1.0) / float(ofs)
    total = float(np.sum(resp))
    if total <= 0.0:
        raise ValueError(f"degenerate power-function response for ofs={ofs}, length={length}")
    return resp / total


def power_function_correlation(
    a_ofs: np.ndarray,
    a_std: np.ndarray,
    b_ofs: np.ndarray,
    b_std: np.ndarray,
) -> np.ndarray:
    """Compute exact analytical L2 inner products between power-EMA profiles (Eq. 151 / Alg. 3)."""
    a_ofs_f, a_std_f, b_ofs_f, b_std_f = np.broadcast_arrays(
        np.asarray(a_ofs, dtype=np.float64),
        np.asarray(a_std, dtype=np.float64),
        np.asarray(b_ofs, dtype=np.float64),
        np.asarray(b_std, dtype=np.float64),
    )
    a_exp = np.array(
        [edm2_sigma_rel_to_gamma(float(v)) for v in a_std_f.ravel()],
        dtype=np.float64,
    ).reshape(a_std_f.shape)
    b_exp = np.array(
        [edm2_sigma_rel_to_gamma(float(v)) for v in b_std_f.ravel()],
        dtype=np.float64,
    ).reshape(b_std_f.shape)
    t_ratio = a_ofs_f / b_ofs_f
    t_exp = np.where(a_ofs_f < b_ofs_f, b_exp, -a_exp)
    t_max = np.maximum(a_ofs_f, b_ofs_f)
    # Safe log-exp power: t_exp * log(t_ratio) <= 0 everywhere, preventing overflow at high gamma.
    pow_term = np.exp(t_exp * np.log(t_ratio))
    num = (a_exp + 1.0) * (b_exp + 1.0) * pow_term
    den = (a_exp + b_exp + 1.0) * t_max
    return num / den


def solve_edm2_posthoc_weights(
    src_sigmas: Sequence[float],
    target_sigmas: Sequence[float],
    *,
    src_steps: Sequence[float] | None = None,
    target_step: float | None = None,
    method: str = "constrained",
    max_w_l2: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve affine synthesis weights W[K, M] reconstructing target power-EMA profiles.

    Parameters
    ----------
    src_sigmas:
        Relative widths sigma_rel for K >= 2 recorded power-EMA snapshots.
    target_sigmas:
        Desired target sigma_rel values (length M >= 1).
    src_steps:
        Optional positive step offsets for each source snapshot (defaults to equal steps = 1.0).
    target_step:
        Optional target step offset (defaults to max(src_steps)).
    method:
        ``"constrained"`` (default): exact KKT affine-constrained L2 projection minimizing
        ``||sum_i w_i p_i - p_target||_2^2`` subject to ``sum_i w_i = 1``.
        ``"karras"``: exact NVlabs/edm2 Algorithm 3 (``solve(A, B)`` followed by ``X / sum(X)``).
    max_w_l2:
        Optional upper cap on ``||w||_2`` (``None`` or ``<= 0`` disables capping). When a
        target column exceeds ``max_w_l2``, solves the affine trust-region KKT problem
        ``min ||Aw - b||_2^2 + lam ||w||_2^2`` s.t. ``sum(w) = 1, ||w||_2 <= max_w_l2``.
    """
    k = len(src_sigmas)
    m = len(target_sigmas)
    if k < 2:
        raise ValueError(f"EDM2 post-hoc synthesis requires K >= 2 source snapshots, got {k}")
    if m < 1:
        raise ValueError("at least one target sigma_rel is required")
    if method not in ("constrained", "karras"):
        raise ValueError(
            f"unsupported solver method {method!r}; expected 'constrained' or 'karras'"
        )

    s_in = np.asarray([float(s) for s in src_sigmas], dtype=np.float64)
    s_out = np.asarray([float(s) for s in target_sigmas], dtype=np.float64)
    for s in (*s_in.tolist(), *s_out.tolist()):
        if (not math.isfinite(s)) or not (0.0 < s < MAX_SIGMA_REL):
            raise ValueError(
                f"sigma_rel must be finite and in (0, sqrt(1/12)≈{MAX_SIGMA_REL:.6f}), got {s!r}"
            )

    if src_steps is None:
        t_in = np.ones((k,), dtype=np.float64)
    else:
        if len(src_steps) != k:
            raise ValueError(f"src_steps length {len(src_steps)} != src_sigmas length {k}")
        t_in = np.asarray([float(t) for t in src_steps], dtype=np.float64)
        if np.any(~np.isfinite(t_in)) or np.any(t_in <= 0.0):
            raise ValueError(f"src_steps must be finite and positive, got {src_steps}")

    t_out_scalar = float(np.max(t_in)) if target_step is None else float(target_step)
    if (not math.isfinite(t_out_scalar)) or t_out_scalar <= 0.0:
        raise ValueError(f"target_step must be finite and positive, got {target_step!r}")
    t_out = np.full((m,), t_out_scalar, dtype=np.float64)

    for i in range(k):
        for j in range(i + 1, k):
            if abs(t_in[i] - t_in[j]) <= 1.0e-12 * max(t_in[i], t_in[j], 1.0) and (
                abs(s_in[i] - s_in[j]) <= 1.0e-12
            ):
                raise ValueError(
                    f"duplicate EDM2 source profile at indices {i} and {j}: "
                    f"(step={t_in[i]}, sigma={s_in[i]})"
                )

    A = power_function_correlation(
        t_in[:, None],
        s_in[:, None],
        t_in[None, :],
        s_in[None, :],
    )
    B = power_function_correlation(
        t_in[:, None],
        s_in[:, None],
        t_out[None, :],
        s_out[None, :],
    )
    tt = power_function_correlation(t_out, s_out, t_out, s_out)

    if method == "constrained":
        ones = np.ones((k, 1), dtype=np.float64)
        kkt = np.block([[A, ones], [ones.T, np.zeros((1, 1), dtype=np.float64)]])
        rhs = np.vstack([B, np.ones((1, m), dtype=np.float64)])
        try:
            sol = np.linalg.solve(kkt, rhs)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(kkt, rhs, rcond=None)
        weights = sol[:k, :]
    else:
        try:
            raw = np.linalg.solve(A, B)
        except np.linalg.LinAlgError:
            raw, *_ = np.linalg.lstsq(A, B, rcond=None)
        col_sums = np.sum(raw, axis=0, keepdims=True)
        if np.any(np.abs(col_sums) < 1.0e-12):
            raise ValueError("degenerate Karras synthesis weights summed to zero")
        weights = raw / col_sums

    if not np.all(np.isfinite(weights)):
        raise ValueError("non-finite EDM2 synthesis weights computed")

    eff_max_w_l2 = (
        float(max_w_l2)
        if (max_w_l2 is not None and math.isfinite(float(max_w_l2)) and float(max_w_l2) > 0.0)
        else None
    )
    uncapped_l2_norms: list[float] = []
    capped_flags: list[bool] = []
    ridge_lambdas: list[float] = []
    warnings: list[str] = []
    for idx in range(m):
        w_col = weights[:, idx]
        raw_norm = float(np.linalg.norm(w_col))
        uncapped_l2_norms.append(raw_norm)
        if eff_max_w_l2 is not None and raw_norm > eff_max_w_l2 + 1.0e-12:
            w_cap, lam = _cap_affine_weight_l2(A, B[:, idx], w_col, eff_max_w_l2)
            weights[:, idx] = w_cap
            capped_flags.append(True)
            ridge_lambdas.append(lam)
            warnings.append(
                f"sigma={s_out[idx]:.4g}: uncapped ||w||_2={raw_norm:.4f} > max_w_l2={eff_max_w_l2:.3f}; "
                f"applied affine KKT trust-region cap (||w||_2={float(np.linalg.norm(w_cap)):.4f}, "
                f"ridge_lam={lam:.3e})"
            )
        else:
            capped_flags.append(False)
            ridge_lambdas.append(0.0)

    col_sums_check = np.sum(weights, axis=0)
    if np.any(np.abs(col_sums_check - 1.0) > 1.0e-9):
        raise ValueError(f"affine sum-to-1 check failed: sums={col_sums_check.tolist()}")

    rel_l2_errors: list[float] = []
    weight_l2_norms: list[float] = []
    for idx in range(m):
        w_col = weights[:, idx]
        b_col = B[:, idx]
        quad = float(w_col @ A @ w_col - 2.0 * (w_col @ b_col) + tt[idx])
        rel_err = math.sqrt(max(0.0, quad) / max(float(tt[idx]), 1.0e-30))
        rel_l2_errors.append(rel_err)
        weight_l2_norms.append(float(np.linalg.norm(w_col)))

    diag = {
        "method": method,
        "src_sigmas": s_in.tolist(),
        "src_steps": t_in.tolist(),
        "target_sigmas": s_out.tolist(),
        "target_step": t_out_scalar,
        "cond_A": float(np.linalg.cond(A)),
        "max_w_l2": eff_max_w_l2,
        "uncapped_weight_l2_norms": uncapped_l2_norms,
        "weight_l2_capped": capped_flags,
        "ridge_lambdas": ridge_lambdas,
        "warnings": warnings,
        "rel_l2_errors": rel_l2_errors,
        "weight_l2_norms": weight_l2_norms,
    }
    return weights, diag


def _select_anchor_index(
    src_steps: Sequence[float],
    src_sigmas: Sequence[float],
    target_step: float,
    target_sigma: float,
) -> int:
    """Select closest-step, closest-sigma source (tie-breaking toward highest sigma)."""
    return min(
        range(len(src_sigmas)),
        key=lambda i: (
            round(abs(float(src_steps[i]) - float(target_step)), 9),
            round(abs(float(src_sigmas[i]) - float(target_sigma)), 9),
            -float(src_sigmas[i]),
        ),
    )
