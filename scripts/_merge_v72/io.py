"""Checkpoint validation, S3 verification, and atomic safetensors I/O for merge_v72_branches."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from _common.safetensors_io import sha256_file, write_safetensors_atomic
from make_soup_v72 import (
    PRESERVE_META_KEYS,
    SIMBAV2_RMS_EPS,
    SIMBAV2_ROW_UNIT_KEYS,
    STRIP_META_KEYS,
    _extract_gen,
    _has_nonzero_simbav2_rows,
    _norm_meta_val,
    _renorm_simbav2_rows_f64,
    validate_v72_candidates,
)

from .merge_ops import (
    DEFAULT_MIN_ANCHOR_GEN,
    DEFAULT_S3_TOL,
    PARENT_SHA_META_KEYS,
    S3_PERMS,
)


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
