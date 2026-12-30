"""Exact 3-Threshold PL120 Decomposition & 4x4 Assignment-Family Critic Primitive.

Pure-NumPy implementations of Hydra3 v8 Deep Report #5 (§1.1, §1.3, §8.2),
backed 1:1 by Lean 4 Theorems 89 and 90:

1. Theorem 89 (`decompose_pl120_from_rank_probs`, `decompose_eval_json`, `compare_eval_jsons`):
   For Hydra's Arena utility `u = (1.0, 0.6, 0.0, -1.2)` (uniform mean `0.1`, sum `0.4`),
   `PL120(P) = 100 * (u @ P - 0.1) = 120 * (PL120_RAW_WEIGHTS @ P) = 90*P_1 + 50*P_2 - 10*P_3 - 130*P_4`
   decomposes identically into:
       40 * (P_1 - 0.25) + 60 * ((P_1 + P_2) - 0.50) - 120 * (P_4 - 0.25).

2. Theorem 90 (`assignment_perm24_probs`, `assignment_rank_marginals`,
   `assignment_cross_entropy_and_grad`):
   Parameterizes `P(sigma) proportional to exp(sum_i A[i, sigma(i)])` over all 24 permutations
   `sigma in S_4`, giving doubly-stochastic marginals `M`, constant-sum utilities `V = M @ u`
   (`sum_i V_i == 0.4`), exact analytical gradient `dL/dA = M - target_marginal`, and exact
   9-DoF row/column gauge invariance under `A' = A + row[:, None] + col[None, :]`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

HYDRA_ARENA_UTILITY: np.ndarray = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float64)
HYDRA_ARENA_CONSTANT_SUM: float = 0.4
HYDRA_ARENA_UNIFORM_MEAN: float = 0.1

# Exact evaluator weights matching `v72_eval_stats_internal.hpp` and `eval_ext_tpu.py`:
#   arena_pl120 = 120 * (PL120_RAW_WEIGHTS @ P) = 100 * (HYDRA_ARENA_UTILITY @ P - 0.1).
PL120_RAW_WEIGHTS: np.ndarray = np.array(
    [0.75, 5.0 / 12.0, -1.0 / 12.0, -13.0 / 12.0], dtype=np.float64
)
PL120_WEIGHTS: np.ndarray = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float64)
PL120_SCALE_FROM_NORM: float = 100.0
PL120_SCALE_FROM_RAW: float = 120.0
PL120_FIRST_COEFF: float = 40.0
PL120_TOP2_COEFF: float = 60.0
PL120_AVOID4_COEFF: float = -120.0

# Lexicographic seat-to-rank bijections `sigma: {0,1,2,3} -> {0,1,2,3}` (`S4_PERMS[k][seat] = rank`).
S4_PERMS: tuple[tuple[int, int, int, int], ...] = tuple(
    (int(p[0]), int(p[1]), int(p[2]), int(p[3])) for p in itertools.permutations(range(4))
)
_S4_PERMS_ARR: np.ndarray = np.asarray(S4_PERMS, dtype=np.intp)
_S4_R0, _S4_R1, _S4_R2, _S4_R3 = (
    _S4_PERMS_ARR[:, 0],
    _S4_PERMS_ARR[:, 1],
    _S4_PERMS_ARR[:, 2],
    _S4_PERMS_ARR[:, 3],
)


def _build_s4_perm_matrices() -> np.ndarray:
    mats = np.zeros((24, 4, 4), dtype=np.float64)
    for k, perm in enumerate(S4_PERMS):
        for seat, rank in enumerate(perm):
            mats[k, seat, rank] = 1.0
    mats.setflags(write=False)
    return mats


S4_PERM_MATRICES: np.ndarray = _build_s4_perm_matrices()
_S4_PERM_FLAT: np.ndarray = S4_PERM_MATRICES.reshape(24, 16)
_S4_PERM_FLAT.setflags(write=False)
HYDRA_ARENA_UTILITY.setflags(write=False)
PL120_RAW_WEIGHTS.setflags(write=False)
PL120_WEIGHTS.setflags(write=False)


def _to_json_value(val: Any) -> Any:
    if hasattr(val, "to_dict"):
        return val.to_dict()
    if isinstance(val, np.ndarray):
        return float(val) if val.ndim == 0 else val.tolist()
    return val


@dataclass(frozen=True, slots=True)
class Pl120Decomposition:
    """Exact 3-threshold decomposition of Arena PL120 (Deep Report #5 §1.1, Lean Thm 89)."""

    pl120_first: np.ndarray
    pl120_top2: np.ndarray
    pl120_avoid4: np.ndarray
    pl120_total: np.ndarray
    rank_probs: np.ndarray
    identity_abs_err: np.ndarray
    max_identity_abs_err: float

    @property
    def first(self) -> np.ndarray:
        return self.pl120_first

    @property
    def top2(self) -> np.ndarray:
        return self.pl120_top2

    @property
    def avoid4(self) -> np.ndarray:
        return self.pl120_avoid4

    @property
    def total(self) -> np.ndarray:
        return self.pl120_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "first": _to_json_value(self.pl120_first),
            "top2": _to_json_value(self.pl120_top2),
            "avoid4": _to_json_value(self.pl120_avoid4),
            "total": _to_json_value(self.pl120_total),
            "rank_probs": self.rank_probs.tolist(),
            "max_identity_abs_err": float(self.max_identity_abs_err),
        }


def decompose_pl120_from_rank_probs(
    rank_probs: np.ndarray | Sequence[float],
    *,
    sum_tol: float = 1.0e-5,
    identity_tol: float = 1.0e-12,
    check_nonnegative: bool = False,
) -> Pl120Decomposition:
    """Decompose `[4]` or `[..., 4]` rank distribution `P` into exact 3-threshold PL120 terms."""
    if sum_tol < 0.0 or not math.isfinite(sum_tol):
        raise ValueError(f"sum_tol must be finite and >= 0, got {sum_tol}")
    if identity_tol <= 0.0 or not math.isfinite(identity_tol):
        raise ValueError(f"identity_tol must be finite and > 0, got {identity_tol}")

    p = np.asarray(rank_probs, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] != 4:
        raise ValueError(f"Expected rank_probs with trailing dim 4, got shape {p.shape}")
    if not bool(np.all(np.isfinite(p))):
        raise ValueError("rank_probs contains non-finite values")

    if p.size > 0:
        max_sum_err = float(np.max(np.abs(np.sum(p, axis=-1) - 1.0)))
        if max_sum_err > sum_tol:
            raise ValueError(
                f"rank_probs must sum to 1 within {sum_tol:.1e}; max |sum(P) - 1| = {max_sum_err:.3e}"
            )
        if check_nonnegative:
            min_val = float(np.min(p))
            if min_val < -sum_tol:
                raise ValueError(f"rank_probs contains negative entry {min_val:.3e} below -sum_tol")

    p1, p2, p3, p4 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    # Exact integer-coefficient expansion of `100.0 * (1.0*p1 + 0.6*p2 + 0.0*p3 - 1.2*p4 - 0.1)`,
    # matching `120.0 * (PL120_RAW_WEIGHTS @ P)` on `sum(P) == 1` with zero binary-fraction drift.
    pl120_total = np.asarray(
        100.0 * p1 + 60.0 * p2 + 0.0 * p3 - 120.0 * p4 - 10.0, dtype=np.float64
    )
    pl120_first = np.asarray(PL120_FIRST_COEFF * (p1 - 0.25), dtype=np.float64)
    pl120_top2 = np.asarray(PL120_TOP2_COEFF * ((p1 + p2) - 0.50), dtype=np.float64)
    pl120_avoid4 = np.asarray(PL120_AVOID4_COEFF * (p4 - 0.25), dtype=np.float64)

    identity_err = np.asarray(
        np.abs(pl120_total - (pl120_first + pl120_top2 + pl120_avoid4)), dtype=np.float64
    )
    max_err = float(np.max(identity_err)) if identity_err.size > 0 else 0.0
    if max_err >= identity_tol:
        raise ValueError(
            f"Exact 3-threshold PL120 identity violated: max_abs_err={max_err:.3e} >= {identity_tol:.1e}"
        )

    return Pl120Decomposition(
        pl120_first=pl120_first,
        pl120_top2=pl120_top2,
        pl120_avoid4=pl120_avoid4,
        pl120_total=pl120_total,
        rank_probs=p.copy(),
        identity_abs_err=identity_err,
        max_identity_abs_err=max_err,
    )


def _validate_score_matrix(A: np.ndarray | Sequence[Any]) -> np.ndarray:
    arr = np.asarray(A, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] != (4, 4):
        raise ValueError(f"Expected score matrix A with shape [..., 4, 4], got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Score matrix A contains non-finite values")
    return arr


def project_assignment_gauge(A: np.ndarray | Sequence[Any]) -> np.ndarray:
    """Project `[..., 4, 4]` matrix `A` orthogonally onto the 9-DoF double-centered subspace."""
    arr = _validate_score_matrix(A)
    return (
        arr
        - np.mean(arr, axis=-1, keepdims=True)
        - np.mean(arr, axis=-2, keepdims=True)
        + np.mean(arr, axis=(-2, -1), keepdims=True)
    )


def _perm24_scores_and_lse(
    A_centered: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scores = (
        A_centered[..., 0, _S4_R0]
        + A_centered[..., 1, _S4_R1]
        + A_centered[..., 2, _S4_R2]
        + A_centered[..., 3, _S4_R3]
    )
    max_s = np.max(scores, axis=-1, keepdims=True)
    shifted_log_z = np.log(np.sum(np.exp(scores - max_s), axis=-1, keepdims=True))
    log_probs = scores - (max_s + shifted_log_z)
    return scores, max_s[..., 0], shifted_log_z[..., 0], log_probs


def assignment_perm24_probs(A: np.ndarray | Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized exact 24-permutation `(log_probs, probs)` for `[..., 4, 4]` matrix `A`."""
    _, _, _, log_probs = _perm24_scores_and_lse(project_assignment_gauge(A))
    return log_probs, np.exp(log_probs)


def assignment_rank_marginals(
    A: np.ndarray | Sequence[Any],
    *,
    utility: np.ndarray | Sequence[float] = HYDRA_ARENA_UTILITY,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact doubly-stochastic `4x4` marginals `M` and constant-sum utilities `V = M @ u`."""
    u = np.asarray(utility, dtype=np.float64)
    if u.ndim != 1 or u.shape != (4,) or not bool(np.all(np.isfinite(u))):
        raise ValueError(f"Expected finite 1D utility vector of shape (4,), got {u.shape}")
    a_arr = _validate_score_matrix(A)
    _, probs = assignment_perm24_probs(a_arr)
    marginals = (probs @ _S4_PERM_FLAT).reshape((*a_arr.shape[:-2], 4, 4))
    return marginals, np.asarray(marginals @ u, dtype=np.float64)


def _resolve_target_marginal(
    target: np.ndarray | Sequence[Any] | int,
    batch_shape: tuple[int, ...],
    *,
    marginal_tol: float,
) -> np.ndarray:
    t_arr = np.asarray(target)

    if t_arr.shape == batch_shape:
        if not np.issubdtype(t_arr.dtype, np.integer) or t_arr.dtype == np.bool_:
            raise ValueError(
                f"Permutation index target with shape {t_arr.shape} must have integer dtype, "
                f"got {t_arr.dtype}"
            )
        idx = t_arr.astype(np.intp)
        if idx.size > 0 and (int(np.min(idx)) < 0 or int(np.max(idx)) >= 24):
            raise ValueError("Permutation index target must lie in 0..23")
        return S4_PERM_MATRICES[idx].copy()

    if t_arr.shape == (*batch_shape, 4):
        if not np.issubdtype(t_arr.dtype, np.integer) or t_arr.dtype == np.bool_:
            raise ValueError(
                f"Permutation vector target with shape {t_arr.shape} must have integer dtype, "
                f"got {t_arr.dtype}"
            )
        sig = t_arr.astype(np.intp)
        if sig.size > 0 and (int(np.min(sig)) < 0 or int(np.max(sig)) >= 4):
            raise ValueError("Permutation vector entries must lie in 0..3")
        marginal = (sig[..., :, None] == np.arange(4, dtype=np.intp)).astype(np.float64)
        if sig.size > 0 and not bool(np.all(np.sum(marginal, axis=-2) == 1.0)):
            raise ValueError(
                "Permutation vector target must be a bijection of {0, 1, 2, 3} per batch item"
            )
        return marginal

    if t_arr.shape == (*batch_shape, 24):
        q = np.asarray(t_arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(q))):
            raise ValueError("24-permutation target distribution contains non-finite values")
        if q.size > 0:
            if float(np.min(q)) < -marginal_tol:
                raise ValueError("24-permutation target distribution contains negative entries")
            if float(np.max(np.abs(np.sum(q, axis=-1) - 1.0))) > marginal_tol:
                raise ValueError("24-permutation target distribution must sum to 1 along last axis")
        return (q @ _S4_PERM_FLAT).reshape((*batch_shape, 4, 4))

    if t_arr.shape == (*batch_shape, 4, 4):
        m_tgt = np.asarray(t_arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(m_tgt))):
            raise ValueError("Target marginal matrix contains non-finite values")
        if m_tgt.size > 0:
            if float(np.min(m_tgt)) < -marginal_tol or float(np.max(m_tgt)) > 1.0 + marginal_tol:
                raise ValueError("Target marginal matrix entries must lie in [0, 1]")
            row_err = float(np.max(np.abs(np.sum(m_tgt, axis=-1) - 1.0)))
            col_err = float(np.max(np.abs(np.sum(m_tgt, axis=-2) - 1.0)))
            if row_err > marginal_tol or col_err > marginal_tol:
                raise ValueError(
                    f"Target marginal matrix must be doubly stochastic within {marginal_tol:.1e}; "
                    f"max row err={row_err:.3e}, max col err={col_err:.3e}"
                )
        return m_tgt

    raise ValueError(
        f"Unsupported target shape {t_arr.shape} for batch_shape {batch_shape}; expected "
        f"{batch_shape} (perm idx), {(*batch_shape, 4)} (perm vec), "
        f"{(*batch_shape, 24)} (perm24 probs), or {(*batch_shape, 4, 4)} (4x4 marginal)"
    )


def assignment_cross_entropy_and_grad(
    A: np.ndarray | Sequence[Any],
    target_perm_or_marginal: np.ndarray | Sequence[Any] | int,
    *,
    marginal_tol: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact assignment-family NLL and analytical gradient `dL/dA = M - target_marginal`.

    Accepts `target_perm_or_marginal` as `(*batch,)` perm index in `0..23`, `(*batch, 4)`
    seat-to-rank permutation bijection, `(*batch, 24)` soft distribution over `S_4`, or
    `(*batch, 4, 4)` doubly-stochastic marginal matrix. Strictly invariant under 7-DoF
    row/column gauge shifts `A' = A + row[:, None] + col[None, :]`.
    """
    if marginal_tol < 0.0 or not math.isfinite(marginal_tol):
        raise ValueError(f"marginal_tol must be finite and >= 0, got {marginal_tol}")

    a_arr = _validate_score_matrix(A)
    batch_shape = a_arr.shape[:-2]
    target_marginal = _resolve_target_marginal(
        target_perm_or_marginal, batch_shape, marginal_tol=marginal_tol
    )

    a_centered = project_assignment_gauge(a_arr)
    _, max_s, shifted_log_z, log_probs = _perm24_scores_and_lse(a_centered)
    marginals = (np.exp(log_probs) @ _S4_PERM_FLAT).reshape((*batch_shape, 4, 4))

    # Sum rows left-to-right to match `_perm24_scores_and_lse` addition order, eliminating
    # 1-ULP associative drift at |A| ~ 1e4, and clamp tiny negative roundoff to 0.0.
    row_dots = np.sum(a_centered * target_marginal, axis=-1)
    target_score = ((row_dots[..., 0] + row_dots[..., 1]) + row_dots[..., 2]) + row_dots[..., 3]
    loss = np.asarray(np.maximum(0.0, shifted_log_z + (max_s - target_score)), dtype=np.float64)
    grad = np.asarray(marginals - target_marginal, dtype=np.float64)
    return loss, grad
