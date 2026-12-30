from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .common import (
    DEFAULT_MAX_W_L2,
    PRESERVE_META_KEYS,
    SIMBAV2_RMS_EPS,
    SIMBAV2_ROW_UNIT_KEYS,
    STRIP_META_KEYS,
    _extract_gen,
    _has_nonzero_simbav2_rows,
    _load_f32_tensors,
    _norm_meta_val,
    _renorm_simbav2_rows_f64,
    average_v72_checkpoints,
    partition_dual_sigma_keys,
    sha256_file,
    validate_v72_candidates,
    write_safetensors_atomic,
)
from .profiles import (
    _select_anchor_index,
    edm2_sigma_rel_to_gamma,
    edm2_sigma_str,
    infer_source_sigma,
    infer_source_steps,
    solve_edm2_posthoc_weights,
)


def _synthesize_dual_sigma_v72(
    paths: Sequence[Path],
    metas: Sequence[dict[str, str]],
    ref_specs: dict[str, tuple[tuple[int, ...], str]],
    *,
    body_sigma: float,
    head_sigma: float,
    resolved_src_sigmas: Sequence[float],
    resolved_src_steps: Sequence[float],
    eff_target_step: float,
    out_path: Path | None,
    method: str,
    max_w_l2: float | None,
    renorm_simbav2_rows: bool | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Synthesize a dual-sigma checkpoint applying w_body to backbone and w_head to heads."""
    body_keys, head_keys = partition_dual_sigma_keys(sorted(ref_specs))
    weights_mat, diag = solve_edm2_posthoc_weights(
        resolved_src_sigmas,
        [body_sigma, head_sigma],
        src_steps=resolved_src_steps,
        target_step=eff_target_step,
        method=method,
        max_w_l2=max_w_l2,
    )
    w_body = [float(x) for x in weights_mat[:, 0].tolist()]
    w_head = [float(x) for x in weights_mat[:, 1].tolist()]
    body_str = edm2_sigma_str(body_sigma)
    head_str = edm2_sigma_str(head_sigma)
    anchor_idx = _select_anchor_index(
        resolved_src_steps,
        resolved_src_sigmas,
        eff_target_step,
        body_sigma,
    )
    dual_sources = [
        {
            "file": p.name,
            "step": resolved_src_steps[i],
            "sigma_rel": resolved_src_sigmas[i],
            "weight_body": round(w_body[i], 10),
            "weight_head": round(w_head[i], 10),
        }
        for i, p in enumerate(paths)
    ]

    if dry_run:
        return {
            "dual_sigma": [float(body_sigma), float(head_sigma)],
            "ema_kind": f"edm2_dual_{body_str}_{head_str}",
            "anchor_file": paths[anchor_idx].name,
            "weights_body": w_body,
            "weights_head": w_head,
            "body_key_count": len(body_keys),
            "head_key_count": len(head_keys),
            "rel_l2_error_body": float(diag["rel_l2_errors"][0]),
            "rel_l2_error_head": float(diag["rel_l2_errors"][1]),
            "weight_l2_norm_body": float(diag["weight_l2_norms"][0]),
            "weight_l2_norm_head": float(diag["weight_l2_norms"][1]),
            "weight_l2_capped_body": bool(diag["weight_l2_capped"][0]),
            "weight_l2_capped_head": bool(diag["weight_l2_capped"][1]),
            "warnings": list(diag["warnings"]),
            "sources": dual_sources,
        }

    if out_path is None:
        raise ValueError("out_path is required for dual-sigma synthesis when dry_run=False")

    body_set = set(body_keys)
    all_keys = sorted(ref_specs)
    accum: dict[str, np.ndarray] = {
        k: np.zeros(ref_specs[k][0], dtype=np.float64) for k in all_keys
    }
    max_gen = 0
    max_decs = 0
    for idx, p in enumerate(paths):
        wb = w_body[idx]
        wh = w_head[idx]
        meta = metas[idx]
        max_gen = max(max_gen, _extract_gen(p, meta))
        if meta.get("total_decisions"):
            with contextlib.suppress(ValueError):
                max_decs = max(max_decs, int(float(meta["total_decisions"])))
        if wb == 0.0 and wh == 0.0:
            continue
        tensors = _load_f32_tensors(p)
        for k in all_keys:
            wi = wb if k in body_set else wh
            if wi != 0.0:
                accum[k] += wi * tensors[k].astype(np.float64, copy=False)

    has_simbav2 = any(
        (sb_key in accum) and _has_nonzero_simbav2_rows(accum[sb_key])
        for sb_key in SIMBAV2_ROW_UNIT_KEYS
    )
    do_renorm_sb = has_simbav2 if renorm_simbav2_rows is None else bool(renorm_simbav2_rows)
    renormed_sb_keys: list[str] = []
    if do_renorm_sb:
        for sb_key in SIMBAV2_ROW_UNIT_KEYS:
            if (sb_key in accum) and _has_nonzero_simbav2_rows(accum[sb_key]):
                accum[sb_key] = _renorm_simbav2_rows_f64(accum[sb_key], eps=SIMBAV2_RMS_EPS)
                renormed_sb_keys.append(sb_key)

    out_tensors: dict[str, np.ndarray] = {}
    digest = hashlib.sha256()
    for k in all_keys:
        arr_f32 = np.ascontiguousarray(accum[k], dtype=np.float32)
        if not np.all(np.isfinite(arr_f32)):
            raise ValueError(f"non-finite value produced while dual-synthesizing tensor {k!r}")
        out_tensors[k] = arr_f32
        digest.update(k.encode("utf-8"))
        digest.update(arr_f32.tobytes())

    anchor_meta = metas[anchor_idx]
    out_meta: dict[str, str] = {}
    for k in PRESERVE_META_KEYS:
        if k in anchor_meta and anchor_meta[k] != "" and k not in STRIP_META_KEYS:
            out_meta[k] = _norm_meta_val(k, anchor_meta[k])
    out_meta["is_ema"] = "true"
    out_meta["ema_kind"] = f"edm2_dual_{body_str}_{head_str}"
    out_meta["gen"] = str(max_gen)
    if max_decs > 0:
        out_meta["total_decisions"] = str(max_decs)
    out_meta["soup_count"] = str(len(paths))
    out_meta["soup_tensor_sha256"] = digest.hexdigest()[:16]
    out_meta["edm2_body_sigma_rel"] = f"{body_sigma:.6g}"
    out_meta["edm2_head_sigma_rel"] = f"{head_sigma:.6g}"
    out_meta["edm2_body_weights"] = json.dumps(
        [round(w, 10) for w in w_body], separators=(",", ":")
    )
    out_meta["edm2_head_weights"] = json.dumps(
        [round(w, 10) for w in w_head], separators=(",", ":")
    )
    out_meta["edm2_synthesis_sources_json"] = json.dumps(dual_sources, separators=(",", ":"))
    out_meta["edm2_synthesis_method"] = method
    out_meta["edm2_profile_rel_l2_err_body"] = f"{float(diag['rel_l2_errors'][0]):.6f}"
    out_meta["edm2_profile_rel_l2_err_head"] = f"{float(diag['rel_l2_errors'][1]):.6f}"
    if renormed_sb_keys:
        out_meta["soup_renorm_simbav2_rows"] = "true"

    write_safetensors_atomic(out_path, out_tensors, out_meta)
    return {
        "out_path": str(out_path),
        "out_sha256": sha256_file(out_path),
        "ema_kind": out_meta["ema_kind"],
        "dual_sigma": [float(body_sigma), float(head_sigma)],
        "count": len(paths),
        "max_gen": max_gen,
        "anchor_file": paths[anchor_idx].name,
        "renorm_simbav2_keys": renormed_sb_keys,
        "body_key_count": len(body_keys),
        "head_key_count": len(head_keys),
        "weights_body": w_body,
        "weights_head": w_head,
        "rel_l2_error_body": float(diag["rel_l2_errors"][0]),
        "rel_l2_error_head": float(diag["rel_l2_errors"][1]),
        "weight_l2_norm_body": float(diag["weight_l2_norms"][0]),
        "weight_l2_norm_head": float(diag["weight_l2_norms"][1]),
        "weight_l2_capped_body": bool(diag["weight_l2_capped"][0]),
        "weight_l2_capped_head": bool(diag["weight_l2_capped"][1]),
        "warnings": list(diag["warnings"]),
        "sources": dual_sources,
    }


def synthesize_edm2_v72(
    paths: Sequence[Path],
    target_sigmas: Sequence[float],
    *,
    out_dir: Path | None = None,
    out_path: Path | None = None,
    out_prefix: str = "actor.edm2_posthoc",
    dual_sigma: tuple[float, float] | None = None,
    dual_out_path: Path | None = None,
    dual_out_prefix: str = "actor.edm2_dual",
    src_sigmas: Sequence[float] | None = None,
    src_steps: Sequence[float] | None = None,
    target_step: float | None = None,
    method: str = "constrained",
    max_w_l2: float | None = DEFAULT_MAX_W_L2,
    renorm_simbav2_rows: bool | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate source EDM2 checkpoints and synthesize arbitrary target power-EMA profiles."""
    if len(paths) < 2:
        raise ValueError(f"EDM2 post-hoc synthesis requires >= 2 checkpoints, got {len(paths)}")
    if (not target_sigmas) and (dual_sigma is None):
        raise ValueError("at least one of target_sigmas or dual_sigma must be specified")
    metas, ref_specs = validate_v72_candidates(
        paths,
        allow_mixed_ema=True,
        allow_eval_ema=False,
    )

    resolved_src_sigmas = (
        [float(s) for s in src_sigmas]
        if src_sigmas is not None
        else [infer_source_sigma(p, m) for p, m in zip(paths, metas)]
    )
    resolved_src_steps = (
        [float(t) for t in src_steps] if src_steps is not None else infer_source_steps(paths, metas)
    )
    eff_target_step = float(max(resolved_src_steps)) if target_step is None else float(target_step)

    if not dry_run:
        if out_path is not None and len(target_sigmas) > 1:
            raise ValueError("--out can only be used with a single target sigma; use --out-dir")
        if target_sigmas and out_path is None and out_dir is None:
            raise ValueError("either out_path or out_dir is required unless dry_run=True")
        if (
            dual_sigma is not None
            and dual_out_path is None
            and out_dir is None
            and (out_path is None or bool(target_sigmas))
        ):
            raise ValueError(
                "either --dual-out, --out-dir, or --out (without --target-sigmas) "
                "is required for --dual-sigma unless dry_run=True"
            )

    outputs: list[dict[str, Any]] = []
    diag: dict[str, Any] = {}
    if target_sigmas:
        weights_mat, diag = solve_edm2_posthoc_weights(
            resolved_src_sigmas,
            target_sigmas,
            src_steps=resolved_src_steps,
            target_step=eff_target_step,
            method=method,
            max_w_l2=max_w_l2,
        )

        for m_idx, raw_tgt in enumerate(target_sigmas):
            sigma_t = float(raw_tgt)
            sigma_str = edm2_sigma_str(sigma_t)
            w_vec = [float(x) for x in weights_mat[:, m_idx].tolist()]
            rel_l2 = float(diag["rel_l2_errors"][m_idx])
            w_norm = float(diag["weight_l2_norms"][m_idx])
            w_uncapped = float(diag["uncapped_weight_l2_norms"][m_idx])
            w_capped = bool(diag["weight_l2_capped"][m_idx])
            anchor_idx = _select_anchor_index(
                resolved_src_steps,
                resolved_src_sigmas,
                eff_target_step,
                sigma_t,
            )
            synthesis_sources = [
                {
                    "file": p.name,
                    "step": resolved_src_steps[i],
                    "sigma_rel": resolved_src_sigmas[i],
                    "weight": round(w_vec[i], 10),
                }
                for i, p in enumerate(paths)
            ]
            if dry_run:
                outputs.append(
                    {
                        "target_sigma_rel": sigma_t,
                        "ema_kind": f"edm2_posthoc_{sigma_str}",
                        "anchor_file": paths[anchor_idx].name,
                        "weights": w_vec,
                        "rel_l2_error": rel_l2,
                        "weight_l2_norm": w_norm,
                        "uncapped_weight_l2_norm": w_uncapped,
                        "weight_l2_capped": w_capped,
                        "sources": synthesis_sources,
                    }
                )
                continue

            if out_path is not None:
                dst = out_path
            else:
                assert out_dir is not None
                dst = out_dir / f"{out_prefix}_{sigma_str}.safetensors"

            extra_meta = {
                "edm2_sigma_rel": f"{sigma_t:.6g}",
                "edm2_target_sigma_rel": f"{sigma_t:.6g}",
                "edm2_target_gamma": f"{edm2_sigma_rel_to_gamma(sigma_t):.8f}",
                "edm2_synthesis_weights": json.dumps(
                    [round(w, 10) for w in w_vec],
                    separators=(",", ":"),
                ),
                "edm2_synthesis_sources_json": json.dumps(synthesis_sources, separators=(",", ":")),
                "edm2_synthesis_method": method,
                "edm2_profile_rel_l2_err": f"{rel_l2:.6f}",
                "edm2_weight_l2_norm": f"{w_norm:.6f}",
            }
            if w_capped:
                extra_meta["edm2_weight_l2_capped"] = "true"
            res = average_v72_checkpoints(
                paths,
                dst,
                weights=w_vec,
                allow_negative_weights=True,
                allow_mixed_ema=True,
                allow_eval_ema=False,
                renorm_simbav2_rows=renorm_simbav2_rows,
                anchor_index=anchor_idx,
                soup_kind=f"edm2_posthoc_{sigma_str}",
                extra_meta=extra_meta,
            )
            res["target_sigma_rel"] = sigma_t
            res["weights"] = w_vec
            res["rel_l2_error"] = rel_l2
            res["weight_l2_norm"] = w_norm
            res["uncapped_weight_l2_norm"] = w_uncapped
            res["weight_l2_capped"] = w_capped
            res["edm2_sources"] = synthesis_sources
            outputs.append(res)

    dual_output: dict[str, Any] | None = None
    if dual_sigma is not None:
        b_sig, h_sig = float(dual_sigma[0]), float(dual_sigma[1])
        resolved_dual_dst: Path | None = None
        if not dry_run:
            if dual_out_path is not None:
                resolved_dual_dst = dual_out_path
            elif out_path is not None and not target_sigmas:
                resolved_dual_dst = out_path
            else:
                assert out_dir is not None
                resolved_dual_dst = (
                    out_dir
                    / f"{dual_out_prefix}_{edm2_sigma_str(b_sig)}_{edm2_sigma_str(h_sig)}.safetensors"
                )
        dual_output = _synthesize_dual_sigma_v72(
            paths,
            metas,
            ref_specs,
            body_sigma=b_sig,
            head_sigma=h_sig,
            resolved_src_sigmas=resolved_src_sigmas,
            resolved_src_steps=resolved_src_steps,
            eff_target_step=eff_target_step,
            out_path=resolved_dual_dst,
            method=method,
            max_w_l2=max_w_l2,
            renorm_simbav2_rows=renorm_simbav2_rows,
            dry_run=dry_run,
        )

    result: dict[str, Any] = {
        "diagnostics": diag,
        "outputs": outputs,
    }
    if dual_output is not None:
        result["dual_output"] = dual_output
    return result
