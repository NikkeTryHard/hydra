#!/usr/bin/env python3
"""Standalone sibling-branch model merger for Hydra3 v7.2 / 7.3-Mini checkpoints (MRG-3).

Supports three shared-anchor branch merging algorithms in pure Python stdlib + NumPy:
  1. ``slerp``   : WARP layerwise task-vector SLERP (M=2) / order-invariant spherical Karcher
                   mean (M>2) + LITI outer step (arXiv:2406.16768), preserving S3-C equivariance.
  2. ``bone``    : Bone Soups B^{-1} mu multi-utility inversion (arXiv:2502.10762) with optional
                   conservative convex control export.
  3. ``regmean`` : RegMean++ sequential prefix activation-Gram merge (arXiv:2508.03121) using exact
                   5m / 5m_clean tensor keys, mean-shift bias alignment, S3 red-5 Gram
                   symmetrization before FP64 Cholesky, and post-layer S3 projection.

Strictly rejects independent from-scratch seeds via shared-anchor compatibility and generation
checks, applies post-merge S3-C projection and SimBaV2 unit-sphere row renormalization, and runs
a built-in S3 equivariance verification (< 1e-5) before atomic FP32 safetensors export.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common.safetensors_io import sha256_file, write_safetensors_atomic  # noqa: E402
from make_soup_v72 import (  # noqa: E402
    PRESERVE_META_KEYS,
    SIMBAV2_RMS_EPS,
    SIMBAV2_ROW_UNIT_KEYS,
    STRIP_META_KEYS,
    _extract_gen,
    _has_nonzero_simbav2_rows,
    _load_f32_tensors,
    _norm_meta_val,
    _renorm_simbav2_rows_f64,
    validate_v72_candidates,
)

DEFAULT_MIN_ANCHOR_GEN: int = 64
DEFAULT_REGMEAN_ALPHA: float = 0.90
REGMEAN_ALPHA_MIN: float = 0.50
REGMEAN_ALPHA_MAX: float = 0.98
DEFAULT_S3_TOL: float = 1.0e-5
S3_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)
PARENT_SHA_META_KEYS: tuple[str, ...] = (
    "parent_ckpt_sha256",
    "anchor_sha256",
    "init_actor_sha256",
    "init_ckpt_sha256",
)
SCORER_SHARED_BIAS_WEIGHTS: tuple[str, ...] = (
    "scorer.w_tile_prim",
    "scorer.w_tile_edit",
    "scorer.w_seat",
    "scorer.w_glob",
    "scorer.w_hero_seat",
    "scorer.w_cand_feat",
)


@dataclass(frozen=True)
class RegMeanLayerSpec:
    """Descriptor for one mergeable linear weight tensor in Hydra3 5m / 5m_clean."""

    weight_key: str
    bias_key: str | None = None
    layout: str = "out_in"  # "out_in" ([O, I]), "in_out" ([I, O]), or "vec_1d" ([I])
    s3_red5: bool = False
    shared_bias_group: str | None = None


def _layer_group(key: str) -> str:
    if key.startswith("layers."):
        parts = key.split(".")
        return f"layers.{parts[1]}" if len(parts) >= 2 else "layers"
    return key.split(".", 1)[0]


def project_s3_equiv_numpy(tensors: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Orthogonally project the 4 suit-indexed Region-B tensors onto the S3-tied subspace.

    Exact pure-NumPy mirror of ``hydra3_tpu.s3_symmetry.project_s3_equiv_params``.
    """
    out: dict[str, np.ndarray] = {k: np.array(v, copy=True) for k, v in tensors.items()}

    if "stem.pos_emb" in out:
        arr = out["stem.pos_emb"]
        if arr.ndim == 2 and arr.shape[0] >= 27:
            w_dim = arr.shape[1]
            suited = arr[0:27].astype(np.float64).reshape(3, 9, w_dim)
            suited_mean = np.broadcast_to(np.mean(suited, axis=0, keepdims=True), (3, 9, w_dim))
            arr = arr.copy()
            arr[0:27] = suited_mean.reshape(27, w_dim).astype(arr.dtype)
            out["stem.pos_emb"] = arr

    if "event_gru.emb_table" in out:
        arr = out["event_gru.emb_table"]
        if arr.ndim == 2 and arr.shape[0] >= 51:
            d_dim = arr.shape[1]
            arr = arr.copy()
            suited = arr[14:41].astype(np.float64).reshape(3, 9, d_dim)
            suited_mean = np.broadcast_to(np.mean(suited, axis=0, keepdims=True), (3, 9, d_dim))
            arr[14:41] = suited_mean.reshape(27, d_dim).astype(arr.dtype)
            red5 = arr[48:51].astype(np.float64)
            red5_mean = np.broadcast_to(np.mean(red5, axis=0, keepdims=True), (3, d_dim))
            arr[48:51] = red5_mean.astype(arr.dtype)
            out["event_gru.emb_table"] = arr

    if "belief.w_b1_red5" in out:
        arr = out["belief.w_b1_red5"]
        if arr.ndim == 2 and arr.shape[0] % 3 == 0:
            r_dim = arr.shape[0] // 3
            w_dim = arr.shape[1]
            red5_w = arr.astype(np.float64).reshape(3, r_dim, w_dim)
            red5_mean = np.broadcast_to(np.mean(red5_w, axis=0, keepdims=True), (3, r_dim, w_dim))
            out["belief.w_b1_red5"] = red5_mean.reshape(arr.shape).astype(arr.dtype)

    if "belief.b1_bias" in out:
        arr = out["belief.b1_bias"]
        if arr.ndim == 2 and arr.shape[1] >= 37:
            n_zones = arr.shape[0]
            arr = arr.copy()
            suited_b = arr[:, 0:27].astype(np.float64).reshape(n_zones, 3, 9)
            suited_mean = np.broadcast_to(np.mean(suited_b, axis=1, keepdims=True), (n_zones, 3, 9))
            arr[:, 0:27] = suited_mean.reshape(n_zones, 27).astype(arr.dtype)
            red5_b = arr[:, 34:37].astype(np.float64)
            red5_mean = np.broadcast_to(np.mean(red5_b, axis=1, keepdims=True), (n_zones, 3))
            arr[:, 34:37] = red5_mean.astype(arr.dtype)
            out["belief.b1_bias"] = arr

    return out


def verify_s3_equivariance(
    tensors: Mapping[str, np.ndarray],
    *,
    tol: float = DEFAULT_S3_TOL,
    seed: int = 7203,
) -> dict[str, Any]:
    """Verify S3 suit equivariance across all 4 suit-indexed tensors and all 6 S3 permutations."""
    proj = project_s3_equiv_numpy(tensors)
    per_key_err: dict[str, float] = {}
    max_subspace_err = 0.0
    for key in ("stem.pos_emb", "event_gru.emb_table", "belief.w_b1_red5", "belief.b1_bias"):
        if key in tensors:
            diff = float(
                np.max(
                    np.abs(
                        tensors[key].astype(np.float64) - proj[key].astype(np.float64),
                    )
                )
            )
            per_key_err[key] = diff
            max_subspace_err = max(max_subspace_err, diff)

    # Also verify direct forward output permutation equivariance across all 6 S3 permutations.
    rng = np.random.default_rng(seed)
    max_perm_err = 0.0
    if "belief.w_b1_red5" in tensors:
        w_r5 = tensors["belief.w_b1_red5"].astype(np.float64)
        if w_r5.ndim == 2 and w_r5.shape[0] % 3 == 0:
            r_dim = w_r5.shape[0] // 3
            w_dim = w_r5.shape[1]
            w_suits = w_r5.reshape(3, r_dim, w_dim)
            x_r5 = rng.standard_normal((8, 3, w_dim))
            y_base = np.einsum("bsw,srw->bsr", x_r5, w_suits)
            for perm in S3_PERMS:
                p_idx = np.asarray(perm, dtype=np.int64)
                y_perm_in = np.einsum("bsw,srw->bsr", x_r5[:, p_idx, :], w_suits)
                y_perm_out = y_base[:, p_idx, :]
                max_perm_err = max(max_perm_err, float(np.max(np.abs(y_perm_in - y_perm_out))))

    if "stem.pos_emb" in tensors:
        pe = tensors["stem.pos_emb"].astype(np.float64)
        if pe.ndim == 2 and pe.shape[0] >= 27:
            pe_suits = pe[0:27].reshape(3, 9, pe.shape[1])
            for perm in S3_PERMS:
                p_idx = np.asarray(perm, dtype=np.int64)
                max_perm_err = max(max_perm_err, float(np.max(np.abs(pe_suits[p_idx] - pe_suits))))

    if "belief.b1_bias" in tensors:
        b1 = tensors["belief.b1_bias"].astype(np.float64)
        if b1.ndim == 2 and b1.shape[1] >= 37:
            b1_suits = b1[:, 0:27].reshape(b1.shape[0], 3, 9)
            b1_r5 = b1[:, 34:37]
            for perm in S3_PERMS:
                p_idx = np.asarray(perm, dtype=np.int64)
                max_perm_err = max(
                    max_perm_err, float(np.max(np.abs(b1_suits[:, p_idx, :] - b1_suits)))
                )
                max_perm_err = max(max_perm_err, float(np.max(np.abs(b1_r5[:, p_idx] - b1_r5))))

    max_err = max(max_subspace_err, max_perm_err)
    passed = max_err < float(tol)
    if not passed:
        raise ValueError(
            f"S3 equivariance verification failed: max_err={max_err:.3e} >= tol={tol:.1e} "
            f"(per_key={per_key_err})"
        )
    return {
        "passed": passed,
        "tol": float(tol),
        "max_subspace_err": max_subspace_err,
        "max_perm_err": max_perm_err,
        "max_err": max_err,
        "per_key_err": per_key_err,
    }


def validate_branch_ancestry(
    anchor_path: Path | None,
    branch_paths: Sequence[Path],
    *,
    mode: str,
    min_anchor_gen: int = DEFAULT_MIN_ANCHOR_GEN,
    force_early_anchor: bool = False,
) -> tuple[dict[str, str] | None, list[dict[str, str]], dict[str, tuple[tuple[int, ...], str]]]:
    """Validate architecture compatibility and enforce shared-anchor ancestry across branches."""
    if len(branch_paths) < 2:
        raise ValueError(f"Branch merging requires >= 2 branches, got {len(branch_paths)}")
    if anchor_path is None:
        raise ValueError(
            f"mode={mode!r} requires a shared --anchor checkpoint to reject independent "
            "from-scratch seeds"
        )

    all_paths = [anchor_path, *branch_paths]
    all_metas, ref_specs = validate_v72_candidates(
        all_paths,
        allow_mixed_ema=True,
        allow_eval_ema=True,
    )
    anchor_meta = all_metas[0]
    branch_metas = all_metas[1:]

    anchor_gen = _extract_gen(anchor_path, anchor_meta)
    if (not force_early_anchor) and (anchor_gen < int(min_anchor_gen)):
        raise ValueError(
            f"Refusing early/from-scratch anchor {anchor_path.name} (gen={anchor_gen} < "
            f"min_anchor_gen={min_anchor_gen}); pass --force-early-anchor only for controlled tests"
        )

    anchor_sha = sha256_file(anchor_path)
    recorded_parents: set[str] = set()
    scratch_seeds: set[str] = set()
    for p, m in zip(branch_paths, branch_metas):
        b_gen = _extract_gen(p, m)
        if (not force_early_anchor) and anchor_gen > 0 and b_gen > 0 and b_gen < anchor_gen:
            raise ValueError(
                f"Branch {p.name} (gen={b_gen}) predates anchor {anchor_path.name} "
                f"(gen={anchor_gen}); branches must descend from the shared anchor"
            )

        branch_parent = ""
        for pk in PARENT_SHA_META_KEYS:
            val = m.get(pk, "").strip().lower()
            if val:
                branch_parent = val
                break
        if branch_parent:
            recorded_parents.add(branch_parent)
            if not anchor_sha.startswith(branch_parent) and not branch_parent.startswith(
                anchor_sha[:12]
            ):
                raise ValueError(
                    f"Branch {p.name} records parent SHA {branch_parent!r} != anchor "
                    f"{anchor_path.name} SHA {anchor_sha[:16]!r}; refusing mismatched ancestry"
                )
        elif _norm_meta_val("from_scratch", m.get("from_scratch", "")) == "true":
            seed_val = m.get("seed", "").strip()
            if seed_val:
                scratch_seeds.add(seed_val)

    if len(recorded_parents) > 1:
        raise ValueError(
            f"Branches have conflicting parent anchor SHAs ({sorted(recorded_parents)}); "
            "refusing independent-seed merge"
        )
    if len(scratch_seeds) > 1:
        raise ValueError(
            f"Refusing merge of independent from-scratch seeds ({sorted(scratch_seeds)}) "
            "without matching shared parent anchor SHA metadata"
        )

    return anchor_meta, branch_metas, ref_specs


def compute_task_vector_diagnostics(
    anchor_tensors: Mapping[str, np.ndarray],
    branch_tensors_list: Sequence[Mapping[str, np.ndarray]],
    branch_names: Sequence[str],
) -> dict[str, Any]:
    """Compute per-group and global FP64 task-vector norms and pairwise cosines."""
    keys = sorted(anchor_tensors)
    n_branches = len(branch_tensors_list)
    deltas: list[dict[str, np.ndarray]] = [
        {
            k: bt[k].astype(np.float64, copy=False)
            - anchor_tensors[k].astype(np.float64, copy=False)
            for k in keys
        }
        for bt in branch_tensors_list
    ]

    anchor_norm_sq = sum(float(np.sum(anchor_tensors[k].astype(np.float64) ** 2)) for k in keys)
    anchor_norm = math.sqrt(max(anchor_norm_sq, 1.0e-30))
    branch_norms = [
        math.sqrt(max(sum(float(np.sum(d[k] * d[k])) for k in keys), 0.0)) for d in deltas
    ]

    pairs: list[dict[str, Any]] = []
    for i in range(n_branches):
        for j in range(i + 1, n_branches):
            dot = sum(float(np.sum(deltas[i][k] * deltas[j][k])) for k in keys)
            denom = max(branch_norms[i] * branch_norms[j], 1.0e-30)
            cos_v = max(-1.0, min(1.0, dot / denom))
            pairs.append(
                {
                    "branch_a": branch_names[i],
                    "branch_b": branch_names[j],
                    "task_vec_cos": cos_v,
                    "angle_deg": math.degrees(math.acos(cos_v)),
                }
            )

    groups = sorted({_layer_group(k) for k in keys})
    group_cos: dict[str, float] = {}
    for grp in groups:
        g_keys = [k for k in keys if _layer_group(k) == grp]
        vals: list[float] = []
        for i in range(n_branches):
            for j in range(i + 1, n_branches):
                ni = math.sqrt(max(sum(float(np.sum(deltas[i][k] ** 2)) for k in g_keys), 0.0))
                nj = math.sqrt(max(sum(float(np.sum(deltas[j][k] ** 2)) for k in g_keys), 0.0))
                if ni <= 1.0e-30 or nj <= 1.0e-30:
                    continue
                dot = sum(float(np.sum(deltas[i][k] * deltas[j][k])) for k in g_keys)
                vals.append(max(-1.0, min(1.0, dot / (ni * nj))))
        if vals:
            group_cos[grp] = float(sum(vals) / len(vals))

    return {
        "anchor_l2": anchor_norm,
        "branch_task_l2": dict(zip(branch_names, branch_norms)),
        "branch_rel_l2": {
            name: norm / anchor_norm for name, norm in zip(branch_names, branch_norms)
        },
        "pairs": pairs,
        "group_mean_cos": group_cos,
    }


def _slerp_vectors_f64(
    deltas: Sequence[np.ndarray],
    weights: np.ndarray,
    *,
    karcher_iters: int = 12,
) -> np.ndarray:
    """Layerwise task-vector SLERP (M=2) or order-invariant spherical Karcher mean (M>2)."""
    shape = deltas[0].shape
    vecs = [d.astype(np.float64, copy=False).ravel() for d in deltas]
    norms = np.asarray([float(np.linalg.norm(v)) for v in vecs], dtype=np.float64)
    target_norm = float(np.dot(weights, norms))
    if target_norm <= 1.0e-30:
        return np.zeros(shape, dtype=np.float64)

    if len(vecs) == 2:
        lam = float(weights[1])
        if norms[0] <= 1.0e-30 or norms[1] <= 1.0e-30:
            return ((1.0 - lam) * vecs[0] + lam * vecs[1]).reshape(shape)
        u0 = vecs[0] / norms[0]
        u1 = vecs[1] / norms[1]
        cos_v = max(-1.0, min(1.0, float(np.dot(u0, u1))))
        omega = math.acos(cos_v)
        if omega < 1.0e-4 or omega > math.pi - 1.0e-4:
            blended = (1.0 - lam) * vecs[0] + lam * vecs[1]
            b_norm = float(np.linalg.norm(blended))
            if b_norm > 1.0e-30 and omega < 1.0e-4:
                return (blended * (target_norm / b_norm)).reshape(shape)
            return blended.reshape(shape)
        sin_o = math.sin(omega)
        c0 = math.sin((1.0 - lam) * omega) / sin_o
        c1 = math.sin(lam * omega) / sin_o
        u_mid = c0 * u0 + c1 * u1
        u_mid_norm = float(np.linalg.norm(u_mid))
        if u_mid_norm > 1.0e-30:
            u_mid = u_mid / u_mid_norm
        return (target_norm * u_mid).reshape(shape)

    active = [i for i, nr in enumerate(norms) if nr > 1.0e-30 and weights[i] > 0.0]
    if not active:
        return np.zeros(shape, dtype=np.float64)
    w_act = weights[active]
    w_act = w_act / float(np.sum(w_act))
    units = [vecs[i] / norms[i] for i in active]

    mu = sum(float(w_act[k]) * units[k] for k in range(len(active)))
    mu_norm = float(np.linalg.norm(mu))
    if mu_norm <= 1.0e-12:
        return sum(float(weights[i]) * vecs[i] for i in range(len(vecs))).reshape(shape)
    mu = mu / mu_norm

    for _ in range(karcher_iters):
        tangent = np.zeros_like(mu)
        for k, u_k in enumerate(units):
            c = max(-1.0, min(1.0, float(np.dot(mu, u_k))))
            theta = math.acos(c)
            if theta < 1.0e-7:
                continue
            scale = theta / math.sin(theta)
            tangent += float(w_act[k]) * scale * (u_k - c * mu)
        tau = float(np.linalg.norm(tangent))
        if tau < 1.0e-11:
            break
        mu = math.cos(tau) * mu + math.sin(tau) * (tangent / tau)
        mu = mu / max(float(np.linalg.norm(mu)), 1.0e-30)

    return (target_norm * mu).reshape(shape)


def merge_slerp_tensors(
    anchor_tensors: Mapping[str, np.ndarray],
    branch_tensors_list: Sequence[Mapping[str, np.ndarray]],
    *,
    weights: Sequence[float] | None = None,
    liti_alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    """Perform WARP layerwise task-vector SLERP / Karcher mean + LITI in FP64."""
    n = len(branch_tensors_list)
    if weights is None:
        w_arr = np.full((n,), 1.0 / float(n), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.shape != (n,) or np.any(~np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError(
                f"SLERP weights must be {n} finite non-negative numbers, got {weights}"
            )
        w_sum = float(np.sum(w_arr))
        if w_sum <= 0.0:
            raise ValueError("SLERP weights sum must be positive")
        w_arr = w_arr / w_sum

    alpha = float(liti_alpha)
    if not math.isfinite(alpha):
        raise ValueError(f"liti_alpha must be finite, got {liti_alpha}")

    merged: dict[str, np.ndarray] = {}
    for key in sorted(anchor_tensors):
        base = anchor_tensors[key].astype(np.float64, copy=False)
        deltas = [bt[key].astype(np.float64, copy=False) - base for bt in branch_tensors_list]
        d_slerp = _slerp_vectors_f64(deltas, w_arr)
        merged[key] = base + alpha * d_slerp
    return merged


def solve_bone_soup_weights(
    n_branches: int,
    *,
    beta: float = 0.70,
    target_pref: Sequence[float] | None = None,
    bone_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve Bone Soups weights lambda = (B^T)^{-1} mu and convex control B mu.

    Returns ``(lam_bone, lam_convex, B)`` in FP64.
    """
    if n_branches < 2:
        raise ValueError(f"Bone Soups requires n >= 2 branches, got {n_branches}")
    if bone_matrix is None:
        b = float(beta)
        if (not math.isfinite(b)) or not (0.0 < b <= 1.0):
            raise ValueError(f"bone_beta must be in (0, 1], got {beta}")
        if abs(b - 1.0 / float(n_branches)) < 1.0e-9:
            raise ValueError(
                f"bone_beta={b} equals 1/n ({1.0 / n_branches:.6f}); circulant matrix is singular"
            )
        off = (1.0 - b) / float(n_branches - 1)
        B = np.full((n_branches, n_branches), off, dtype=np.float64)
        np.fill_diagonal(B, b)
    else:
        B = np.asarray(bone_matrix, dtype=np.float64)
        if B.shape != (n_branches, n_branches):
            raise ValueError(f"bone_matrix shape {B.shape} != ({n_branches}, {n_branches})")
        if not np.all(np.isfinite(B)):
            raise ValueError("bone_matrix contains non-finite values")

    if target_pref is None:
        mu = np.zeros((n_branches,), dtype=np.float64)
        mu[0] = 1.0
    else:
        mu = np.asarray(target_pref, dtype=np.float64)
        if mu.shape != (n_branches,) or np.any(~np.isfinite(mu)) or np.any(mu < 0.0):
            raise ValueError(
                f"target_pref must have {n_branches} non-negative floats, got {target_pref}"
            )
        mu_sum = float(np.sum(mu))
        if mu_sum <= 0.0:
            raise ValueError("target_pref sum must be positive")
        mu = mu / mu_sum

    lam_bone = np.linalg.solve(B.T, mu)
    lam_convex = np.maximum(B @ mu, 0.0)
    lam_convex = lam_convex / max(float(np.sum(lam_convex)), 1.0e-30)
    return lam_bone, lam_convex, B


def merge_bone_tensors(
    anchor_tensors: Mapping[str, np.ndarray],
    branch_tensors_list: Sequence[Mapping[str, np.ndarray]],
    lam: np.ndarray,
    *,
    liti_alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    """Apply signed Bone Soups task-vector combination theta_0 + alpha * sum_i lam_i (theta_i - theta_0)."""
    alpha = float(liti_alpha)
    merged: dict[str, np.ndarray] = {}
    for key in sorted(anchor_tensors):
        base = anchor_tensors[key].astype(np.float64, copy=False)
        acc = np.zeros_like(base, dtype=np.float64)
        for idx, bt in enumerate(branch_tensors_list):
            wi = float(lam[idx])
            if wi != 0.0:
                acc += wi * (bt[key].astype(np.float64, copy=False) - base)
        merged[key] = base + alpha * acc
    return merged


def build_regmean_layer_plan(keys: Sequence[str]) -> list[RegMeanLayerSpec]:
    """Return exact topological linear-layer merge plan for Hydra3 5m / 5m_clean checkpoints."""
    key_set = set(keys)
    plan: list[RegMeanLayerSpec] = []

    def _add(
        w_key: str,
        b_key: str | None = None,
        *,
        layout: str = "out_in",
        s3_red5: bool = False,
        shared_bias_group: str | None = None,
    ) -> None:
        if w_key in key_set:
            eff_b = b_key if (b_key is not None and b_key in key_set) else None
            plan.append(
                RegMeanLayerSpec(
                    weight_key=w_key,
                    bias_key=eff_b,
                    layout=layout,
                    s3_red5=s3_red5,
                    shared_bias_group=shared_bias_group,
                )
            )

    # 1. Stem (exact 5m/5m_clean keys: stem.w, stem.w_ext, optional BoardMix)
    _add("stem.w")
    _add("stem.w_ext")
    for bm_k in (
        "stem.bm_in",
        "stem.bm_ext",
        "stem.bm_pw0",
        "stem.bm_pw1",
        "stem.bm_pw2",
        "stem.bm_pw3",
        "stem.bm_gpool",
        "stem.bm_out",
    ):
        _add(bm_k)

    # 2. EventGRU (gru_wx and gru_wh have [in, out] layout in Hydra3!)
    _add("event_gru.gru_wx", "event_gru.gru_bx", layout="in_out")
    _add("event_gru.gru_wh", "event_gru.gru_bh", layout="in_out")
    _add("event_gru.w_out_proj")

    # 3. Transformer layers in exact forward topological order (fused w_gate_up, w_down)
    layer_indices: list[int] = []
    for k in key_set:
        if k.startswith("layers.") and k.endswith(".w_qgkv"):
            mid = k[len("layers.") : -len(".w_qgkv")]
            if mid.isdigit():
                layer_indices.append(int(mid))
    for l_idx in sorted(layer_indices):
        _add(f"layers.{l_idx}.w_qgkv")
        _add(f"layers.{l_idx}.w_o")
        _add(f"layers.{l_idx}.w_gate_up")
        _add(f"layers.{l_idx}.w_down")

    # 4. EditScorer (shared additive bias scorer.b across input projections, then w_mid, w_out)
    for sc_w in SCORER_SHARED_BIAS_WEIGHTS:
        _add(sc_w, shared_bias_group="scorer.b" if "scorer.b" in key_set else None)
    _add("scorer.w_mid", "scorer.b_mid")
    _add("scorer.w_out", "scorer.b_out", layout="vec_1d")
    _add("scorer.w_q_rank4", "scorer.b_q_rank4")
    _add("scorer.w_q_rank4_opp", "scorer.b_q_rank4_opp")
    _add("scorer.w_q_pub_rank4", "scorer.b_q_pub_rank4")

    # 5. BeliefHeads (belief.w_b1_red5 uses exact S3 3-suit Gram symmetrization)
    _add("belief.w_b1_seat")
    _add("belief.w_b1_tile")
    _add("belief.w_b1_red5", s3_red5=True)
    _add("belief.w_b2_wait", "belief.b_b2_wait")
    _add("belief.w_b2_danger", "belief.b_b2_danger")

    # 6. Auxiliary Reading / CandTarget / DrawCV37 heads
    _add("reading.w_opp_seat", "reading.b_opp_seat")
    _add("reading.w_tile_dpts", "reading.b_tile_dpts")
    _add("cand_target.w", "cand_target.b")
    _add("draw_cv37.w_ctx", "draw_cv37.b_ctx")
    _add("draw_cv37.w_tile")
    _add("draw_cv37.w_red5")
    _add("draw_cv37.w_out", "draw_cv37.b_out")

    # 7. ValueHead / ActorVH (SimBaV2 w_sb1/w_sb2 renormed post-merge)
    _add("critic.w_in", "critic.b_in")
    _add("critic.w_sb1")
    _add("critic.w_sb2")
    _add("critic.w_rank4", "critic.b_rank4")
    _add("critic.w_hlgauss", "critic.b_hlgauss")
    return plan


def shrink_gram_f64(gram: np.ndarray, alpha: float, eps_scale: float = 1.0e-6) -> np.ndarray:
    """Apply mandatory RegMean++ diagonal shrinkage + Tikhonov floor in FP64."""
    a = float(alpha)
    if not (REGMEAN_ALPHA_MIN <= a <= REGMEAN_ALPHA_MAX):
        raise ValueError(
            f"RegMean++ alpha must be in [{REGMEAN_ALPHA_MIN}, {REGMEAN_ALPHA_MAX}], got {alpha}"
        )
    g = np.asarray(gram, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"Expected square 2D Gram matrix, got shape {g.shape}")
    g = 0.5 * (g + g.T)
    diag = np.diag(g)
    mean_diag = float(np.mean(np.maximum(diag, 0.0)))
    eps = float(eps_scale) * max(mean_diag, 1.0e-12)
    return a * g + (1.0 - a) * np.diag(diag) + eps * np.eye(g.shape[0], dtype=np.float64)


def _cholesky_solve_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve SPD linear system A @ X = B via FP64 Cholesky with progressive jitter fallback."""
    a64 = 0.5 * (np.asarray(a, dtype=np.float64) + np.asarray(a, dtype=np.float64).T)
    b64 = np.asarray(b, dtype=np.float64)
    n = a64.shape[0]
    scale = max(float(np.mean(np.abs(np.diag(a64)))), 1.0e-12)
    for jitter in (0.0, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2):
        try:
            mat = a64 if jitter == 0.0 else (a64 + (jitter * scale) * np.eye(n, dtype=np.float64))
            L = np.linalg.cholesky(mat)
            y = np.linalg.solve(L, b64)
            return np.linalg.solve(L.T, y)
        except np.linalg.LinAlgError:
            continue
    sol, *_ = np.linalg.lstsq(a64, b64, rcond=None)
    return sol


def _to_out_in_f64(arr: np.ndarray, layout: str) -> np.ndarray:
    a64 = np.asarray(arr, dtype=np.float64)
    if layout == "out_in":
        return a64
    if layout == "in_out":
        return a64.T
    if layout == "vec_1d":
        return a64.reshape(1, -1)
    raise ValueError(f"Unsupported linear layout {layout!r}")


def _from_out_in_f64(arr_oi: np.ndarray, layout: str) -> np.ndarray:
    if layout == "out_in":
        return arr_oi
    if layout == "in_out":
        return arr_oi.T
    if layout == "vec_1d":
        return arr_oi.reshape(-1)
    raise ValueError(f"Unsupported linear layout {layout!r}")


def regmean_merge_linear_f64(
    weights_list: Sequence[np.ndarray],
    grams_list: Sequence[np.ndarray],
    omega: Sequence[float],
    *,
    alpha: float = DEFAULT_REGMEAN_ALPHA,
    layout: str = "out_in",
    biases_list: Sequence[np.ndarray] | None = None,
    means_list: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Closed-form FP64 RegMean++ merge for one linear layer with exact mean-shift bias alignment."""
    k = len(weights_list)
    if len(grams_list) != k or len(omega) != k:
        raise ValueError("weights_list, grams_list, and omega must have identical length")
    w_norm = np.asarray(omega, dtype=np.float64)
    w_norm = w_norm / float(np.sum(w_norm))

    w_oi_list = [_to_out_in_f64(w, layout) for w in weights_list]
    d_out, d_in = w_oi_list[0].shape
    lhs = np.zeros((d_in, d_in), dtype=np.float64)
    rhs = np.zeros((d_in, d_out), dtype=np.float64)
    for i in range(k):
        g_tilde = shrink_gram_f64(grams_list[i], alpha)
        if g_tilde.shape != (d_in, d_in):
            raise ValueError(f"Gram shape {g_tilde.shape} != expected ({d_in}, {d_in})")
        wi = float(w_norm[i])
        lhs += wi * g_tilde
        rhs += wi * (g_tilde @ w_oi_list[i].T)

    w_m_oi = _cholesky_solve_f64(lhs, rhs).T
    w_m = _from_out_in_f64(w_m_oi, layout)

    b_m: np.ndarray | None = None
    if biases_list is not None:
        b_m = np.zeros_like(biases_list[0], dtype=np.float64)
        for i in range(k):
            wi = float(w_norm[i])
            bi = np.asarray(biases_list[i], dtype=np.float64)
            if means_list is not None:
                mu_i = np.asarray(means_list[i], dtype=np.float64).reshape(d_in)
                shift = (w_oi_list[i] - w_m_oi) @ mu_i
                b_m += wi * (bi + shift.reshape(bi.shape))
            else:
                b_m += wi * bi
    return w_m, b_m


def regmean_merge_s3_red5_f64(
    weights_list: Sequence[np.ndarray],
    suit_grams_list: Sequence[np.ndarray],
    omega: Sequence[float],
    *,
    alpha: float = DEFAULT_REGMEAN_ALPHA,
) -> np.ndarray:
    """S3-symmetrized RegMean++ merge for ``belief.w_b1_red5`` ([3*R, W]).

    Sums the 3 red-5 suit Grams (G_0m + G_0p + G_0s) per branch BEFORE shrinkage and FP64
    Cholesky so the merged weight is automatically 100% S3-equivariant with zero projection loss.
    """
    k = len(weights_list)
    if len(suit_grams_list) != k or len(omega) != k:
        raise ValueError("weights_list, suit_grams_list, and omega must have identical length")
    w_norm = np.asarray(omega, dtype=np.float64)
    w_norm = w_norm / float(np.sum(w_norm))

    first = np.asarray(weights_list[0], dtype=np.float64)
    if first.ndim != 2 or first.shape[0] % 3 != 0:
        raise ValueError(f"Expected belief.w_b1_red5 shape [3*R, W], got {first.shape}")
    r_dim = first.shape[0] // 3
    w_dim = first.shape[1]

    lhs = np.zeros((w_dim, w_dim), dtype=np.float64)
    rhs = np.zeros((w_dim, r_dim), dtype=np.float64)
    for i in range(k):
        g_raw = np.asarray(suit_grams_list[i], dtype=np.float64)
        if g_raw.ndim == 3 and g_raw.shape == (3, w_dim, w_dim):
            g_sym = g_raw[0] + g_raw[1] + g_raw[2]
        elif g_raw.ndim == 2 and g_raw.shape == (w_dim, w_dim):
            g_sym = g_raw
        else:
            raise ValueError(
                f"Expected suit Grams [3, {w_dim}, {w_dim}] or [{w_dim}, {w_dim}], got {g_raw.shape}"
            )
        g_tilde = shrink_gram_f64(g_sym, alpha)
        w_suits = np.asarray(weights_list[i], dtype=np.float64).reshape(3, r_dim, w_dim)
        w_bar = np.mean(w_suits, axis=0)
        wi = float(w_norm[i])
        lhs += wi * g_tilde
        rhs += wi * (g_tilde @ w_bar.T)

    w_shared = _cholesky_solve_f64(lhs, rhs).T  # [R, W]
    return np.broadcast_to(w_shared[None, :, :], (3, r_dim, w_dim)).reshape(3 * r_dim, w_dim).copy()


def _rmsnorm_np(x: np.ndarray, gamma: np.ndarray, eps: float = 1.0e-5) -> np.ndarray:
    rstd = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * rstd * gamma


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_np(x)


def _gram_and_mean_from_acts(acts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(acts, dtype=np.float64).reshape(-1, acts.shape[-1])
    n = max(x.shape[0], 1)
    gram = (x.T @ x) / float(n)
    mean = np.mean(x, axis=0)
    return gram, mean


def _block_attnres_np(
    sources: Sequence[np.ndarray], q: np.ndarray, eps: float = 1.0e-5
) -> np.ndarray:
    if len(sources) == 1:
        return sources[0]
    xs = np.stack(sources, axis=0)  # [M, B, S, W]
    rstd = 1.0 / np.sqrt(np.mean(xs * xs, axis=-1) + eps)
    logits = np.sum(xs * q, axis=-1) * rstd
    alpha = _softmax_np(logits, axis=0)
    return np.sum(alpha[..., None] * xs, axis=0)


def _attnres_source_slots(sub: int) -> list[int]:
    block = sub // 4
    slots = [0] + [4 * b for b in range(1, block + 1)]
    if sub not in slots:
        slots.append(sub)
    return slots


def _build_cal_prefix_stats_fn(
    cal_batches: Sequence[Mapping[str, np.ndarray]],
) -> Callable[
    [Mapping[str, np.ndarray], RegMeanLayerSpec],
    tuple[list[np.ndarray], list[np.ndarray] | None] | None,
]:
    """Sequential pure-NumPy prefix activation collector for RegMean++ on ``--cal-npz`` states."""

    def _run_prefix_to_layer(
        params: Mapping[str, np.ndarray],
        batch: Mapping[str, np.ndarray],
        target_key: str,
    ) -> tuple[np.ndarray, np.ndarray | None] | None:
        if "tok_pub" not in batch:
            return None
        tok_pub = np.asarray(batch["tok_pub"], dtype=np.float64)
        if tok_pub.ndim != 3:
            raise ValueError(f"cal_npz tok_pub must be 3D [B, 39, C], got {tok_pub.shape}")
        B, S, _C = tok_pub.shape
        if target_key == "stem.w":
            return _gram_and_mean_from_acts(tok_pub)
        if target_key == "stem.w_ext":
            if "tok_ext" not in batch:
                return None
            return _gram_and_mean_from_acts(np.asarray(batch["tok_ext"], dtype=np.float64))

        res = tok_pub @ params["stem.w"].astype(np.float64).T
        if "stem.w_ext" in params and "tok_ext" in batch:
            res = (
                res
                + np.asarray(batch["tok_ext"], dtype=np.float64)
                @ params["stem.w_ext"].astype(np.float64).T
            )
        if "stem.pos_emb" in params:
            res = res + params["stem.pos_emb"].astype(np.float64)[None, :S, :]
        if "stem.gamma" in params:
            res = _rmsnorm_np(res, params["stem.gamma"].astype(np.float64))

        W = res.shape[-1]
        has_ar = "attnres.q.0" in params
        res_hist: list[np.ndarray] = [res]

        layer_ids = sorted(
            int(k.split(".")[1])
            for k in params
            if k.startswith("layers.") and k.endswith(".w_qgkv") and k.split(".")[1].isdigit()
        )
        for l_idx in layer_ids:
            sub_a = 2 * l_idx
            sub_f = 2 * l_idx + 1
            attn_in = (
                _block_attnres_np(
                    [res_hist[s] for s in _attnres_source_slots(sub_a)],
                    params[f"attnres.q.{sub_a}"].astype(np.float64),
                )
                if (has_ar and f"attnres.q.{sub_a}" in params)
                else res_hist[-1]
            )
            ln_attn = (
                _rmsnorm_np(attn_in, params[f"layers.{l_idx}.gamma_pre_attn"].astype(np.float64))
                if f"layers.{l_idx}.gamma_pre_attn" in params
                else attn_in
            )
            if target_key == f"layers.{l_idx}.w_qgkv":
                return _gram_and_mean_from_acts(ln_attn)

            qgkv = ln_attn @ params[f"layers.{l_idx}.w_qgkv"].astype(np.float64).T
            head_dim = 64 if (W % 64 == 0 and W >= 64) else W
            n_heads = W // head_dim
            q_raw = qgkv[:, :, 0:W].reshape(B, S, n_heads, head_dim)
            g_gate = qgkv[:, :, W : 2 * W].reshape(B, S, n_heads, head_dim)
            k_raw = qgkv[:, :, 2 * W : 3 * W].reshape(B, S, n_heads, head_dim)
            v_val = qgkv[:, :, 3 * W : 4 * W].reshape(B, S, n_heads, head_dim)
            if f"layers.{l_idx}.gamma_q" in params:
                q_raw = _rmsnorm_np(
                    q_raw,
                    params[f"layers.{l_idx}.gamma_q"].astype(np.float64).reshape(n_heads, head_dim),
                )
            if f"layers.{l_idx}.gamma_k" in params:
                k_raw = _rmsnorm_np(
                    k_raw,
                    params[f"layers.{l_idx}.gamma_k"].astype(np.float64).reshape(n_heads, head_dim),
                )
            scores = np.einsum("brhd,bchd->bhrc", q_raw, k_raw) / math.sqrt(float(head_dim))
            probs = _softmax_np(scores, axis=-1)
            o_raw = np.einsum("bhrc,bchd->brhd", probs, v_val)
            attn_gated = (o_raw * _sigmoid_np(g_gate)).reshape(B, S, W)
            if target_key == f"layers.{l_idx}.w_o":
                return _gram_and_mean_from_acts(attn_gated)

            delta_attn = attn_gated @ params[f"layers.{l_idx}.w_o"].astype(np.float64).T
            res_next_a = (
                delta_attn if (has_ar and (sub_a % 4 == 0)) else (res_hist[-1] + delta_attn)
            )
            res_hist.append(res_next_a)

            ffn_in = (
                _block_attnres_np(
                    [res_hist[s] for s in _attnres_source_slots(sub_f)],
                    params[f"attnres.q.{sub_f}"].astype(np.float64),
                )
                if (has_ar and f"attnres.q.{sub_f}" in params)
                else res_hist[-1]
            )
            ln_ffn = (
                _rmsnorm_np(ffn_in, params[f"layers.{l_idx}.gamma_pre_ffn"].astype(np.float64))
                if f"layers.{l_idx}.gamma_pre_ffn" in params
                else ffn_in
            )
            if target_key == f"layers.{l_idx}.w_gate_up":
                return _gram_and_mean_from_acts(ln_ffn)

            ffn_gu = ln_ffn @ params[f"layers.{l_idx}.w_gate_up"].astype(np.float64).T
            f_dim = ffn_gu.shape[-1] // 2
            ffn_act = _silu_np(ffn_gu[:, :, :f_dim]) * ffn_gu[:, :, f_dim:]
            if target_key == f"layers.{l_idx}.w_down":
                return _gram_and_mean_from_acts(ffn_act)

            delta_ffn = ffn_act @ params[f"layers.{l_idx}.w_down"].astype(np.float64).T
            res_hist.append(res_hist[-1] + delta_ffn)

        enc = (
            _rmsnorm_np(res_hist[-1], params["final_norm.gamma"].astype(np.float64))
            if "final_norm.gamma" in params
            else res_hist[-1]
        )
        if target_key in (
            "belief.w_b1_tile",
            "belief.w_b2_wait",
            "belief.w_b2_danger",
            "reading.w_tile_dpts",
        ):
            return _gram_and_mean_from_acts(enc[:, 0 : min(34, S), :])
        if target_key == "belief.w_b1_seat" and S >= 39:
            return _gram_and_mean_from_acts(enc[:, 35:39, :])
        if target_key == "reading.w_opp_seat" and S >= 38:
            return _gram_and_mean_from_acts(enc[:, 35:38, :])
        if target_key == "belief.w_b1_red5" and S >= 23:
            suit_grams = np.stack(
                [_gram_and_mean_from_acts(enc[:, face, :])[0] for face in (4, 13, 22)],
                axis=0,
            )
            return suit_grams, None
        if target_key in (
            "critic.w_in",
            "critic.w_sb1",
            "critic.w_sb2",
            "critic.w_rank4",
            "critic.w_hlgauss",
        ):
            if "critic.pma_seeds" not in params:
                return None
            seeds = params["critic.pma_seeds"].astype(np.float64)  # [4, W]
            pma_logits = np.einsum("kw,bsw->bks", seeds, enc) / math.sqrt(float(W))
            pma_w = _softmax_np(pma_logits, axis=-1)
            pooled = np.einsum("bks,bsw->bkw", pma_w, enc).reshape(B, -1)
            if target_key == "critic.w_in":
                return _gram_and_mean_from_acts(pooled)
            h = pooled @ params["critic.w_in"].astype(np.float64).T + params["critic.b_in"].astype(
                np.float64
            )
            h = h / np.sqrt(np.sum(h * h, axis=-1, keepdims=True) + SIMBAV2_RMS_EPS)
            if target_key == "critic.w_sb1":
                return _gram_and_mean_from_acts(h)
            if "critic.w_sb1" in params and "critic.alpha_sb1" in params:
                z1 = _silu_np(h @ params["critic.w_sb1"].astype(np.float64).T)
                a1 = float(np.ravel(params["critic.alpha_sb1"])[0])
                h = h + a1 * z1
                h = h / np.sqrt(np.sum(h * h, axis=-1, keepdims=True) + SIMBAV2_RMS_EPS)
            if target_key == "critic.w_sb2":
                return _gram_and_mean_from_acts(h)
            if "critic.w_sb2" in params and "critic.alpha_sb2" in params:
                z2 = _silu_np(h @ params["critic.w_sb2"].astype(np.float64).T)
                a2 = float(np.ravel(params["critic.alpha_sb2"])[0])
                h = h + a2 * z2
                h = h / np.sqrt(np.sum(h * h, axis=-1, keepdims=True) + SIMBAV2_RMS_EPS)
            if target_key in ("critic.w_rank4", "critic.w_hlgauss"):
                return _gram_and_mean_from_acts(h)
        return None

    def _stats_fn(
        merged_params: Mapping[str, np.ndarray],
        spec: RegMeanLayerSpec,
    ) -> tuple[list[np.ndarray], list[np.ndarray] | None] | None:
        grams: list[np.ndarray] = []
        means: list[np.ndarray] = []
        have_all_means = True
        for batch in cal_batches:
            res = _run_prefix_to_layer(merged_params, batch, spec.weight_key)
            if res is None:
                return None
            g, mu = res
            grams.append(g)
            if mu is None:
                have_all_means = False
            else:
                means.append(mu)
        return grams, (means if have_all_means else None)

    return _stats_fn


def _build_npz_gram_stats_fn(
    gram_dicts: Sequence[Mapping[str, np.ndarray]],
) -> Callable[
    [Mapping[str, np.ndarray], RegMeanLayerSpec],
    tuple[list[np.ndarray], list[np.ndarray] | None] | None,
]:
    """Lookup precomputed per-branch Grams and activation means from ``--gram-npz`` archives."""

    def _stats_fn(
        _merged_params: Mapping[str, np.ndarray],
        spec: RegMeanLayerSpec,
    ) -> tuple[list[np.ndarray], list[np.ndarray] | None] | None:
        k = spec.weight_key
        grams: list[np.ndarray] = []
        means: list[np.ndarray] = []
        have_all_means = True
        for gd in gram_dicts:
            if spec.s3_red5 and f"{k}__gram_suits" in gd:
                grams.append(np.asarray(gd[f"{k}__gram_suits"], dtype=np.float64))
            elif f"{k}__gram" in gd:
                grams.append(np.asarray(gd[f"{k}__gram"], dtype=np.float64))
            elif k in gd:
                grams.append(np.asarray(gd[k], dtype=np.float64))
            else:
                return None
            if f"{k}__mean" in gd:
                means.append(np.asarray(gd[f"{k}__mean"], dtype=np.float64))
            else:
                have_all_means = False
        return grams, (means if have_all_means else None)

    return _stats_fn


def merge_regmean_tensors(
    anchor_tensors: Mapping[str, np.ndarray],
    branch_tensors_list: Sequence[Mapping[str, np.ndarray]],
    prefix_stats_fn: Callable[
        [Mapping[str, np.ndarray], RegMeanLayerSpec],
        tuple[list[np.ndarray], list[np.ndarray] | None] | None,
    ],
    *,
    weights: Sequence[float] | None = None,
    alpha: float = DEFAULT_REGMEAN_ALPHA,
    project_s3: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run sequential topological RegMean++ merge with exact bias alignment & S3 symmetrization."""
    if not (REGMEAN_ALPHA_MIN <= float(alpha) <= REGMEAN_ALPHA_MAX):
        raise ValueError(
            f"RegMean++ alpha must be in [{REGMEAN_ALPHA_MIN}, {REGMEAN_ALPHA_MAX}], got {alpha}"
        )
    n = len(branch_tensors_list)
    if weights is None:
        w_arr = np.full((n,), 1.0 / float(n), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr = w_arr / float(np.sum(w_arr))

    # Initialize all tensors (including non-linear norms, embeddings, non-Gram layers) via SLERP.
    merged = merge_slerp_tensors(anchor_tensors, branch_tensors_list, weights=w_arr, liti_alpha=1.0)
    if project_s3:
        merged = project_s3_equiv_numpy(merged)

    plan = build_regmean_layer_plan(sorted(anchor_tensors))
    merged_layers: list[str] = []
    bias_aligned_keys: list[str] = []
    skipped_layers: list[str] = []
    shared_bias_shifts: dict[str, np.ndarray] = {}

    for spec in plan:
        stats = prefix_stats_fn(merged, spec)
        if stats is None:
            skipped_layers.append(spec.weight_key)
            continue
        grams_list, means_list = stats
        w_list = [bt[spec.weight_key] for bt in branch_tensors_list]

        if spec.s3_red5:
            merged[spec.weight_key] = regmean_merge_s3_red5_f64(
                w_list, grams_list, w_arr, alpha=alpha
            )
            merged_layers.append(spec.weight_key)
        else:
            b_list = (
                [bt[spec.bias_key] for bt in branch_tensors_list]
                if spec.bias_key is not None
                else None
            )
            w_m, b_m = regmean_merge_linear_f64(
                w_list,
                grams_list,
                w_arr,
                alpha=alpha,
                layout=spec.layout,
                biases_list=b_list,
                means_list=means_list,
            )
            merged[spec.weight_key] = w_m
            merged_layers.append(spec.weight_key)
            if spec.bias_key is not None and b_m is not None:
                merged[spec.bias_key] = b_m
                if means_list is not None:
                    bias_aligned_keys.append(spec.bias_key)
            if spec.shared_bias_group is not None and means_list is not None:
                bg = spec.shared_bias_group
                w_m_oi = _to_out_in_f64(w_m, spec.layout)
                shift = np.zeros(merged[bg].shape, dtype=np.float64)
                for i in range(n):
                    w_i_oi = _to_out_in_f64(w_list[i], spec.layout)
                    mu_i = np.asarray(means_list[i], dtype=np.float64).reshape(-1)
                    shift += float(w_arr[i]) * ((w_i_oi - w_m_oi) @ mu_i).reshape(shift.shape)
                if bg not in shared_bias_shifts:
                    shared_bias_shifts[bg] = shift
                else:
                    shared_bias_shifts[bg] += shift

        if project_s3:
            merged = project_s3_equiv_numpy(merged)

    for bg, total_shift in shared_bias_shifts.items():
        b_avg = sum(
            float(w_arr[i]) * branch_tensors_list[i][bg].astype(np.float64, copy=False)
            for i in range(n)
        )
        merged[bg] = b_avg + total_shift
        bias_aligned_keys.append(bg)

    if project_s3:
        merged = project_s3_equiv_numpy(merged)

    diag = {
        "alpha": float(alpha),
        "merged_linear_layers": merged_layers,
        "bias_aligned_keys": sorted(set(bias_aligned_keys)),
        "skipped_layers": skipped_layers,
    }
    return merged, diag


def _finalize_and_write_merged(
    merged_f64: dict[str, np.ndarray],
    out_path: Path,
    *,
    anchor_meta: Mapping[str, str],
    branch_metas: Sequence[Mapping[str, str]],
    anchor_path: Path,
    branch_paths: Sequence[Path],
    merge_kind: str,
    project_s3: bool,
    verify_s3: bool,
    s3_tol: float,
    renorm_simbav2_rows: bool | None,
    nap_w_out_cap: float | None,
    extra_meta: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Apply post-merge S3/SimBaV2/NaP projections, verify S3, and write atomic FP32 safetensors."""
    work = dict(merged_f64)
    if project_s3:
        work = project_s3_equiv_numpy(work)

    has_simbav2 = any(
        (sb_k in work) and _has_nonzero_simbav2_rows(work[sb_k]) for sb_k in SIMBAV2_ROW_UNIT_KEYS
    )
    do_renorm_sb = has_simbav2 if renorm_simbav2_rows is None else bool(renorm_simbav2_rows)
    renormed_sb_keys: list[str] = []
    if do_renorm_sb:
        for sb_k in SIMBAV2_ROW_UNIT_KEYS:
            if (sb_k in work) and _has_nonzero_simbav2_rows(work[sb_k]):
                work[sb_k] = _renorm_simbav2_rows_f64(work[sb_k], eps=SIMBAV2_RMS_EPS)
                renormed_sb_keys.append(sb_k)

    nap_capped = False
    if nap_w_out_cap is not None and float(nap_w_out_cap) > 0.0 and "scorer.w_out" in work:
        w_out_norm = float(np.linalg.norm(work["scorer.w_out"]))
        if w_out_norm > float(nap_w_out_cap):
            work["scorer.w_out"] = work["scorer.w_out"] * (float(nap_w_out_cap) / w_out_norm)
            nap_capped = True

    out_tensors: dict[str, np.ndarray] = {}
    digest = hashlib.sha256()
    for k in sorted(work):
        arr_f32 = np.ascontiguousarray(work[k], dtype=np.float32)
        if not np.all(np.isfinite(arr_f32)):
            raise ValueError(f"non-finite value produced in merged tensor {k!r}")
        out_tensors[k] = arr_f32
        digest.update(k.encode("utf-8"))
        digest.update(arr_f32.tobytes())

    s3_report: dict[str, Any] | None = None
    if verify_s3:
        s3_report = verify_s3_equivariance(out_tensors, tol=s3_tol)

    max_gen = max(_extract_gen(p, m) for p, m in zip(branch_paths, branch_metas))
    max_decs = 0
    for m in branch_metas:
        if m.get("total_decisions"):
            with contextlib.suppress(ValueError):
                max_decs = max(max_decs, int(float(m["total_decisions"])))

    out_meta: dict[str, str] = {}
    for k in PRESERVE_META_KEYS:
        if k in anchor_meta and anchor_meta[k] != "" and k not in STRIP_META_KEYS:
            out_meta[k] = _norm_meta_val(k, anchor_meta[k])
    out_meta["is_ema"] = "true"
    out_meta["ema_kind"] = merge_kind
    out_meta["gen"] = str(max_gen)
    if max_decs > 0:
        out_meta["total_decisions"] = str(max_decs)
    out_meta["merge_anchor_file"] = anchor_path.name
    out_meta["merge_anchor_sha256"] = sha256_file(anchor_path)[:16]
    out_meta["merge_branch_count"] = str(len(branch_paths))
    out_meta["merge_tensor_sha256"] = digest.hexdigest()[:16]
    if renormed_sb_keys:
        out_meta["soup_renorm_simbav2_rows"] = "true"
    if extra_meta:
        for k, v in extra_meta.items():
            if k not in STRIP_META_KEYS:
                out_meta[str(k)] = str(v)

    write_safetensors_atomic(out_path, out_tensors, out_meta)
    return {
        "out_path": str(out_path),
        "out_sha256": sha256_file(out_path),
        "merge_kind": merge_kind,
        "max_gen": max_gen,
        "renorm_simbav2_keys": renormed_sb_keys,
        "nap_w_out_capped": nap_capped,
        "s3_verification": s3_report,
    }


def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    """Load an .npz archive cleanly and close the underlying file handle."""
    with np.load(path) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def _parse_float_list(raw: str) -> list[float]:
    vals = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"expected comma-separated floats, got {raw!r}")
    return vals


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Merge Hydra3 v7.2 / 7.3-Mini sibling branches (SLERP+LITI, Bone Soups, RegMean++)."
    )
    ap.add_argument(
        "--mode",
        required=True,
        choices=("slerp", "bone", "bone_soup", "regmean", "regmean_pp"),
        help="Merge algorithm: 'slerp', 'bone' (Bone Soups), or 'regmean' (RegMean++)",
    )
    ap.add_argument("--anchor", type=Path, required=True, help="Shared ancestor checkpoint path")
    ap.add_argument(
        "--branches",
        type=Path,
        nargs="+",
        required=True,
        help="Two or more sibling branch checkpoint paths descending from --anchor",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output merged .safetensors path")
    ap.add_argument("--weights", default="", help="Optional comma-separated branch weights")
    ap.add_argument(
        "--liti-alpha",
        "--liti-eta",
        dest="liti_alpha",
        type=float,
        default=1.0,
        help="LITI outer task-vector step scale (default: 1.0; e.g. 0.85)",
    )
    ap.add_argument(
        "--bone-beta",
        type=float,
        default=0.70,
        help="Circulant Bone Soups diagonal dominance beta (default: 0.70)",
    )
    ap.add_argument(
        "--target-pref",
        default="",
        help="Comma-separated Bone Soups target preference vector mu (default: 1,0,...,0)",
    )
    ap.add_argument(
        "--convex-control-out",
        type=Path,
        default=None,
        help="Optional path to also export Bone Soups conservative convex control checkpoint",
    )
    ap.add_argument(
        "--alpha",
        "--regmean-alpha",
        dest="alpha",
        type=float,
        default=DEFAULT_REGMEAN_ALPHA,
        help=f"RegMean++ Gram shrinkage alpha in [0.50, 0.98] (default: {DEFAULT_REGMEAN_ALPHA})",
    )
    ap.add_argument(
        "--gram-npz",
        type=Path,
        nargs="+",
        default=None,
        help="Per-branch precomputed Gram+mean .npz archives for --mode regmean",
    )
    ap.add_argument(
        "--cal-npz",
        type=Path,
        nargs="+",
        default=None,
        help="Per-branch on-policy calibration state .npz files for sequential --mode regmean",
    )
    ap.add_argument(
        "--min-anchor-gen",
        type=int,
        default=DEFAULT_MIN_ANCHOR_GEN,
        help=f"Minimum anchor generation to guard against from-scratch collapse (default: {DEFAULT_MIN_ANCHOR_GEN})",
    )
    ap.add_argument(
        "--force-early-anchor",
        action="store_true",
        help="Override min-anchor-gen guard (for controlled synthetic tests only)",
    )
    ap.add_argument(
        "--project-s3",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Project suit-indexed parameters onto S3-equivariant subspace (default: auto from metadata)",
    )
    ap.add_argument(
        "--verify-s3-equiv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run built-in S3 equivariance check (< 1e-5) before export (default: auto from metadata)",
    )
    ap.add_argument(
        "--s3-tol",
        type=float,
        default=DEFAULT_S3_TOL,
        help=f"Max allowed S3 equivariance error (default: {DEFAULT_S3_TOL:.1e})",
    )
    ap.add_argument(
        "--renorm-simbav2-rows",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="L2-renormalize critic.w_sb1/critic.w_sb2 rows to unit norm (default: auto when non-zero)",
    )
    ap.add_argument(
        "--nap-w-out-cap",
        type=float,
        default=None,
        help="Optional NaP L2 ball cap on scorer.w_out",
    )
    ap.add_argument("--json-report", type=Path, default=None, help="Optional JSON report path")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    mode = (
        "bone"
        if args.mode == "bone_soup"
        else ("regmean" if args.mode == "regmean_pp" else args.mode)
    )

    anchor_meta, branch_metas, _ref_specs = validate_branch_ancestry(
        args.anchor,
        args.branches,
        mode=mode,
        min_anchor_gen=args.min_anchor_gen,
        force_early_anchor=args.force_early_anchor,
    )
    assert anchor_meta is not None

    anchor_tensors = _load_f32_tensors(args.anchor)
    branch_tensors_list = [_load_f32_tensors(p) for p in args.branches]
    branch_names = [p.name for p in args.branches]
    tv_diag = compute_task_vector_diagnostics(anchor_tensors, branch_tensors_list, branch_names)

    meta_s3 = _norm_meta_val("enable_s3_equiv", anchor_meta.get("enable_s3_equiv", "")) == "true"
    do_project_s3 = meta_s3 if args.project_s3 is None else bool(args.project_s3)
    do_verify_s3 = do_project_s3 if args.verify_s3_equiv is None else bool(args.verify_s3_equiv)
    weights = _parse_float_list(args.weights) if args.weights.strip() else None

    mode_diag: dict[str, Any] = {}
    extra_meta: dict[str, str] = {"merge_mode": mode}
    convex_summary: dict[str, Any] | None = None

    if mode == "slerp":
        merged_f64 = merge_slerp_tensors(
            anchor_tensors,
            branch_tensors_list,
            weights=weights,
            liti_alpha=args.liti_alpha,
        )
        mode_diag = {"liti_alpha": float(args.liti_alpha), "weights": weights}
        extra_meta["merge_liti_alpha"] = f"{float(args.liti_alpha):.6g}"
        merge_kind = "merge_slerp_liti"
    elif mode == "bone":
        target_pref = _parse_float_list(args.target_pref) if args.target_pref.strip() else None
        lam_bone, lam_convex, bone_b = solve_bone_soup_weights(
            len(args.branches),
            beta=args.bone_beta,
            target_pref=target_pref,
        )
        merged_f64 = merge_bone_tensors(
            anchor_tensors,
            branch_tensors_list,
            lam_bone,
            liti_alpha=args.liti_alpha,
        )
        mode_diag = {
            "bone_beta": float(args.bone_beta),
            "liti_alpha": float(args.liti_alpha),
            "lambda_bone": lam_bone.tolist(),
            "lambda_bone_l2": float(np.linalg.norm(lam_bone)),
            "lambda_convex": lam_convex.tolist(),
            "bone_matrix": bone_b.tolist(),
        }
        extra_meta["merge_bone_weights"] = json.dumps(
            [round(float(x), 8) for x in lam_bone.tolist()], separators=(",", ":")
        )
        merge_kind = "merge_bone_soup"
        if args.convex_control_out is not None:
            conv_f64 = merge_bone_tensors(
                anchor_tensors,
                branch_tensors_list,
                lam_convex,
                liti_alpha=args.liti_alpha,
            )
            convex_summary = _finalize_and_write_merged(
                conv_f64,
                args.convex_control_out,
                anchor_meta=anchor_meta,
                branch_metas=branch_metas,
                anchor_path=args.anchor,
                branch_paths=args.branches,
                merge_kind="merge_bone_convex_control",
                project_s3=do_project_s3,
                verify_s3=do_verify_s3,
                s3_tol=args.s3_tol,
                renorm_simbav2_rows=args.renorm_simbav2_rows,
                nap_w_out_cap=args.nap_w_out_cap,
                extra_meta={
                    "merge_mode": "bone_convex_control",
                    "merge_bone_weights": json.dumps(
                        [round(float(x), 8) for x in lam_convex.tolist()], separators=(",", ":")
                    ),
                },
            )
    else:
        if args.gram_npz is not None:
            if len(args.gram_npz) != len(args.branches):
                raise SystemExit("--gram-npz count must match --branches count")
            gram_dicts = [_load_npz_dict(p) for p in args.gram_npz]
            stats_fn = _build_npz_gram_stats_fn(gram_dicts)
        elif args.cal_npz is not None:
            if len(args.cal_npz) != len(args.branches):
                raise SystemExit("--cal-npz count must match --branches count")
            cal_batches = [_load_npz_dict(p) for p in args.cal_npz]
            stats_fn = _build_cal_prefix_stats_fn(cal_batches)
        else:
            raise SystemExit("--mode regmean requires per-branch --gram-npz or --cal-npz inputs")
        merged_f64, mode_diag = merge_regmean_tensors(
            anchor_tensors,
            branch_tensors_list,
            stats_fn,
            weights=weights,
            alpha=args.alpha,
            project_s3=do_project_s3,
        )
        extra_meta["merge_regmean_alpha"] = f"{float(args.alpha):.4f}"
        extra_meta["merge_regmean_layers"] = str(len(mode_diag["merged_linear_layers"]))
        merge_kind = "merge_regmean_pp"

    summary = _finalize_and_write_merged(
        merged_f64,
        args.out,
        anchor_meta=anchor_meta,
        branch_metas=branch_metas,
        anchor_path=args.anchor,
        branch_paths=args.branches,
        merge_kind=merge_kind,
        project_s3=do_project_s3,
        verify_s3=do_verify_s3,
        s3_tol=args.s3_tol,
        renorm_simbav2_rows=args.renorm_simbav2_rows,
        nap_w_out_cap=args.nap_w_out_cap,
        extra_meta=extra_meta,
    )
    summary["mode"] = mode
    summary["mode_diagnostics"] = mode_diag
    summary["task_vector_diagnostics"] = tv_diag
    if convex_summary is not None:
        summary["convex_control"] = convex_summary

    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    s3_txt = (
        f"s3_err={summary['s3_verification']['max_err']:.2e}"
        if summary["s3_verification"] is not None
        else "s3_check=off"
    )
    print(
        f"[MERGE-V72] mode={mode} -> {summary['out_path']} | branches={len(args.branches)} "
        f"| {s3_txt} | sha={summary['out_sha256'][:12]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
