#!/usr/bin/env python3
"""FP64 uniform and Wortsman greedy model-soup builder for Hydra3 v7.2 checkpoints.

Uses pure Python stdlib + NumPy via ``scripts/_common/safetensors_io.py`` so it runs
identically on local workstations, DeltaAI GH200, and Google Colab TPU v6e-1.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

try:
    from _common.safetensors_io import (
        read_safetensors_header,
        read_tensor_f32,
        sha256_file,
        write_safetensors_atomic,
    )
except ModuleNotFoundError:

    def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
        """Compute lowercase SHA-256 hex digest of a file in fixed-size chunks."""
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while chunk := fh.read(chunk_size):
                h.update(chunk)
        return h.hexdigest()

    def read_safetensors_header(
        path: Path,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, str], int]:
        """Read and validate safetensors JSON header without loading tensor payloads."""
        file_size = path.stat().st_size
        if file_size < 8:
            raise ValueError(f"{path}: truncated safetensors file ({file_size} bytes)")
        with path.open("rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            if header_len == 0 or 8 + header_len > file_size:
                raise ValueError(
                    f"{path}: invalid safetensors header length {header_len} "
                    f"(file size {file_size})"
                )
            raw_header = fh.read(header_len)

        header = json.loads(raw_header.decode("utf-8"))
        if not isinstance(header, dict):
            raise TypeError(f"{path}: safetensors header is not a JSON object")

        raw_meta = header.pop("__metadata__", {})
        if raw_meta is None:
            raw_meta = {}
        if not isinstance(raw_meta, dict):
            raise TypeError(f"{path}: __metadata__ is not a JSON object")
        metadata = {str(k): str(v) for k, v in raw_meta.items()}

        data_base = 8 + header_len
        data_size = file_size - data_base
        tensors_info: dict[str, dict[str, Any]] = {}
        for name, info in header.items():
            if not isinstance(info, dict):
                raise TypeError(f"{path}: tensor entry '{name}' is not an object")
            offsets = info.get("data_offsets")
            shape = info.get("shape")
            dtype = info.get("dtype")
            if (
                not isinstance(dtype, str)
                or not isinstance(shape, list)
                or not isinstance(offsets, list)
                or len(offsets) != 2
            ):
                raise ValueError(f"{path}: malformed tensor header for '{name}'")
            start, end = int(offsets[0]), int(offsets[1])
            if start < 0 or end < start or end > data_size:
                raise ValueError(
                    f"{path}: out-of-bounds data_offsets [{start}, {end}] for '{name}' "
                    f"(payload size {data_size})"
                )
            tensors_info[str(name)] = {
                "dtype": dtype,
                "shape": [int(d) for d in shape],
                "data_offsets": [start, end],
            }
        return tensors_info, metadata, data_base

    def read_tensor_f32(
        fh: Any,
        data_base: int,
        info: dict[str, Any],
        name: str,
        path: Path,
    ) -> Any:
        """Read a single FP32 tensor from an open safetensors file handle as a NumPy ndarray."""
        if info["dtype"] != "F32":
            raise ValueError(f"{path}: tensor '{name}' has dtype {info['dtype']}, expected F32")
        shape = tuple(int(d) for d in info["shape"])
        numel = math.prod(shape) if shape else 1
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        expected_bytes = numel * 4
        if end - start != expected_bytes:
            raise ValueError(
                f"{path}: tensor '{name}' byte size {end - start} != expected {expected_bytes}"
            )
        fh.seek(data_base + start)
        buf = fh.read(expected_bytes)
        if len(buf) != expected_bytes:
            raise ValueError(f"{path}: short read on tensor '{name}'")
        return np.frombuffer(buf, dtype=np.dtype("<f4")).reshape(shape)

    def write_safetensors_atomic(
        path: Path,
        tensors: dict[str, Any],
        metadata: dict[str, str],
    ) -> None:
        """Crash-safely write an FP32 NumPy safetensors file via temp file + fsync + os.replace."""
        header: dict[str, Any] = {}
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}
        chunks: list[bytes] = []
        offset = 0
        for name in sorted(tensors):
            arr = np.ascontiguousarray(tensors[name], dtype=np.dtype("<f4"))
            raw = arr.tobytes()
            end = offset + len(raw)
            header[name] = {
                "dtype": "F32",
                "shape": [int(d) for d in arr.shape],
                "data_offsets": [offset, end],
            }
            chunks.append(raw)
            offset = end

        header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        pad = (8 - (len(header_bytes) % 8)) % 8
        if pad:
            header_bytes += b" " * pad

        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(struct.pack("<Q", len(header_bytes)))
                fh.write(header_bytes)
                for chunk in chunks:
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise


INCOMPATIBLE_FORMATS: frozenset[str] = frozenset({"hydra3.policy.v71"})
REQUIRED_COMPAT_META_KEYS: frozenset[str] = frozenset(
    {
        "arch",
        "privq_factorization_a",
        "wire_version",
        "wire_features_v2",
    }
)
COMPAT_META_KEYS: tuple[str, ...] = (
    "arch",
    "privq_factorization_a",
    "wire_version",
    "wire_features_v2",
    "max_events",
    "enable_event_gru",
    "enable_s3_equiv",
    "directed_graph_bias",
    "enable_boardmix",
    "enable_cand_direct",
    "rec_core_start",
    "rec_core_len",
    "rec_loops",
    "untie_loop_norms",
    "attnres_max_sources",
    "pin_prelude_attnres",
)
EMA_META_KEYS: tuple[str, ...] = ("ema_kind", "is_ema")
BOOL_META_KEYS: frozenset[str] = frozenset(
    {
        "is_ema",
        "privq_factorization_a",
        "wire_features_v2",
        "enable_event_gru",
        "enable_s3_equiv",
        "directed_graph_bias",
        "enable_boardmix",
        "enable_cand_direct",
        "b1_norm_unseen",
        "use_muon",
        "untie_loop_norms",
        "pin_prelude_attnres",
    }
)
SIMBAV2_ROW_UNIT_KEYS: tuple[str, ...] = ("critic.w_sb1", "critic.w_sb2")
SIMBAV2_RMS_EPS: float = 1.0e-6
DEFAULT_BASIN_STEP_COS_MAX: float = 0.35
DEFAULT_MIN_GAIN: float = 0.35
DEFAULT_SNAPSHOT_GLOB: str = "actor.latest.gen*.safetensors"
PRESERVE_META_KEYS: tuple[str, ...] = (
    "arch",
    "backend",
    "b1_norm_unseen",
    "b1_norm_90",
    "b2_pos_weight",
    "git_sha",
    "opt_mode",
    "privq_factorization_a",
    "use_muon",
    "wire_version",
    "wire_features_v2",
    "max_events",
    "enable_event_gru",
    "enable_s3_equiv",
    "directed_graph_bias",
    "enable_boardmix",
    "enable_cand_direct",
    "rec_core_start",
    "rec_core_len",
    "rec_loops",
    "untie_loop_norms",
    "attnres_max_sources",
    "pin_prelude_attnres",
)
STRIP_META_KEYS: frozenset[str] = frozenset({"canary_logit_hash"})


def _norm_meta_val(key: str, val: str) -> str:
    """Normalize metadata values so legacy CUDA '1'/'0' and TPU 'true'/'false' bools match."""
    s = val.strip()
    if not s:
        return ""
    if key in BOOL_META_KEYS or key.startswith("enable_"):
        low = s.lower()
        if low in ("1", "true", "yes"):
            return "true"
        if low in ("0", "false", "no"):
            return "false"
        return low
    return s


def _natural_sort_key(path: Path) -> list[tuple[int, int | str]]:
    parts = re.split(r"(\d+)", path.name)
    return [(0, int(tok)) if tok.isdigit() else (1, tok) for tok in parts if tok]


def _extract_gen(path: Path, meta: dict[str, str]) -> int:
    raw = meta.get("gen", "").strip()
    if raw:
        try:
            return int(float(raw))
        except ValueError:
            pass
    m = re.search(r"gen(\d+)", path.name)
    return int(m.group(1)) if m else 0


def discover_snapshots(snapshot_dir: Path, glob_pattern: str, last_n: int) -> list[Path]:
    """Return the last N naturally sorted checkpoint files matching ``glob_pattern``."""
    if last_n <= 0:
        raise ValueError(f"--last-n must be positive, got {last_n}")
    if not snapshot_dir.is_dir():
        raise ValueError(f"snapshot directory does not exist: {snapshot_dir}")
    matched = sorted(
        (p for p in snapshot_dir.glob(glob_pattern) if p.is_file()),
        key=_natural_sort_key,
    )
    if not matched:
        raise ValueError(f"no snapshots matched {glob_pattern!r} in {snapshot_dir}")
    return matched[-last_n:]


def _inspect_checkpoint(
    path: Path,
) -> tuple[dict[str, str], dict[str, tuple[tuple[int, ...], str]], int]:
    tensors_info, meta, data_start = read_safetensors_header(path)
    fmt = meta.get("format", "")
    if fmt in INCOMPATIBLE_FORMATS or meta.get("arch_version") == "v7.1":
        raise ValueError(f"{path}: incompatible legacy checkpoint format ({fmt or 'v7.1'})")
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        key: (tuple(int(d) for d in entry["shape"]), str(entry["dtype"]))
        for key, entry in tensors_info.items()
    }
    if not specs:
        raise ValueError(f"{path}: checkpoint contains zero tensors")
    return meta, specs, data_start


def validate_v72_candidates(
    paths: Sequence[Path],
    *,
    allow_mixed_ema: bool = False,
    allow_eval_ema: bool = False,
) -> tuple[list[dict[str, str]], dict[str, tuple[tuple[int, ...], str]]]:
    """Validate that all candidate v7.2 checkpoints share identical keys, shapes, and metadata."""
    if not paths:
        raise ValueError("at least one checkpoint is required")
    metas: list[dict[str, str]] = []
    ref_specs: dict[str, tuple[tuple[int, ...], str]] | None = None
    ref_compat: dict[str, str] = {}
    ref_ema: dict[str, str] = {}
    ref_path = paths[0]

    for p in paths:
        meta, specs, _ = _inspect_checkpoint(p)
        metas.append(meta)

        for ck in COMPAT_META_KEYS:
            cur_v = _norm_meta_val(ck, meta.get(ck, ""))
            if (ck in REQUIRED_COMPAT_META_KEYS) and (not cur_v):
                raise ValueError(f"{p}: missing required compatibility metadata key {ck!r}")

        ema_kind_v = meta.get("ema_kind", "").strip()
        if (not allow_eval_ema) and ema_kind_v.lower() == "eval_ema":
            raise ValueError(
                f"{p}: refusing to soup eval_ema checkpoint (double-smoothing lag); "
                "use raw actor.latest snapshots or pass --allow-eval-ema to override"
            )
        if not allow_mixed_ema:
            for ek in EMA_META_KEYS:
                if not _norm_meta_val(ek, meta.get(ek, "")):
                    raise ValueError(
                        f"{p}: missing required EMA metadata key {ek!r} "
                        "(pass --allow-mixed-ema to override)"
                    )

        if ref_specs is None:
            ref_specs = specs
            ref_compat = {ck: _norm_meta_val(ck, meta.get(ck, "")) for ck in COMPAT_META_KEYS}
            if not allow_mixed_ema:
                ref_ema = {ek: _norm_meta_val(ek, meta[ek]) for ek in EMA_META_KEYS}
            continue

        if specs.keys() != ref_specs.keys():
            missing = sorted(set(ref_specs) - set(specs))[:5]
            extra = sorted(set(specs) - set(ref_specs))[:5]
            raise ValueError(
                f"{p}: tensor key mismatch vs {ref_path.name} (missing={missing}, extra={extra})"
            )
        for k, (shape, _dt) in specs.items():
            ref_shape, _ = ref_specs[k]
            if shape != ref_shape:
                raise ValueError(
                    f"{p}: tensor {k!r} shape {shape} != {ref_shape} in {ref_path.name}"
                )
        for ck, ref_v in ref_compat.items():
            cur_v = _norm_meta_val(ck, meta.get(ck, ""))
            if cur_v != ref_v:
                raise ValueError(f"{p}: metadata {ck}={cur_v!r} != {ref_v!r} in {ref_path.name}")
        if not allow_mixed_ema:
            for ek, ref_v in ref_ema.items():
                cur_v = _norm_meta_val(ek, meta[ek])
                if cur_v != ref_v:
                    raise ValueError(
                        f"{p}: metadata {ek}={cur_v!r} != {ref_v!r} in {ref_path.name} "
                        "(pass --allow-mixed-ema to override)"
                    )

    assert ref_specs is not None
    return metas, ref_specs


def _load_f32_tensors(path: Path) -> dict[str, np.ndarray]:
    tensors_info, _meta, data_start = read_safetensors_header(path)
    out: dict[str, np.ndarray] = {}
    with path.open("rb") as fh:
        for key, entry in tensors_info.items():
            arr = read_tensor_f32(fh, data_start, entry, key, path)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{path}: non-finite values detected in tensor {key!r}")
            out[key] = arr
    return out


def compute_basin_diagnostics(
    paths: Sequence[Path],
    *,
    max_step_delta_cos: float = DEFAULT_BASIN_STEP_COS_MAX,
    sort_by_gen: bool = True,
) -> dict[str, Any]:
    """Compute FP64 raw parameter cosine and consecutive step-delta cosine basin diagnostics.

    For ordered checkpoints ``theta_0, ..., theta_{n-1}`` (sorted stably by gen metadata when
    ``sort_by_gen=True``), computes both:
      - ``raw_param_cos`` = ``cos(theta_{i-1}, theta_i)`` (visibility / backward compatibility)
      - ``step_delta_cos`` = ``cos(theta_i - theta_{i-1}, theta_{i+1} - theta_i)`` across triples

    The basin gate requires ``len(paths) >= 3`` and ``mean_step_delta_cos < max_step_delta_cos``.
    """
    if not paths:
        return {
            "ordered_files": [],
            "ordered_gens": [],
            "pairs": [],
            "step_deltas": [],
            "step_delta_cos_values": [],
            "mean_step_delta_cos": None,
            "min_step_delta_cos": None,
            "max_step_delta_cos": None,
            "threshold": float(max_step_delta_cos),
            "basin_gate_passed": False,
            "status": "INSUFFICIENT_CHECKPOINTS",
            "warning": "Basin gate requires >= 3 ordered checkpoints; got 0.",
        }

    indexed_items: list[tuple[int, int, Path]] = []
    for idx, p in enumerate(paths):
        meta, _specs, _ = _inspect_checkpoint(p)
        indexed_items.append((_extract_gen(p, meta), idx, p))
    if sort_by_gen:
        indexed_items.sort(key=lambda item: (item[0], item[1]))

    ordered_paths = [p for _g, _i, p in indexed_items]
    ordered_gens = [g for g, _i, _p in indexed_items]
    ordered_files = [p.name for p in ordered_paths]

    pairs: list[dict[str, Any]] = []
    step_deltas: list[dict[str, Any]] = []
    step_delta_cos_values: list[float] = []
    has_zero_step = False

    if len(ordered_paths) >= 2:
        prev_prev_t: dict[str, np.ndarray] | None = None
        prev_t = _load_f32_tensors(ordered_paths[0])
        keys = sorted(prev_t)
        for idx in range(1, len(ordered_paths)):
            cur_t = _load_f32_tensors(ordered_paths[idx])
            diff_sq = 0.0
            prev_sq = 0.0
            cur_sq = 0.0
            dot = 0.0
            d1_sq = 0.0
            d2_sq = 0.0
            d12_dot = 0.0
            for k in keys:
                a = prev_t[k].astype(np.float64, copy=False).ravel()
                b = cur_t[k].astype(np.float64, copy=False).ravel()
                d2 = b - a
                diff_sq += float(np.dot(d2, d2))
                prev_sq += float(np.dot(a, a))
                cur_sq += float(np.dot(b, b))
                dot += float(np.dot(a, b))
                if prev_prev_t is not None:
                    z = prev_prev_t[k].astype(np.float64, copy=False).ravel()
                    d1 = a - z
                    d1_sq += float(np.dot(d1, d1))
                    d2_sq += float(np.dot(d2, d2))
                    d12_dot += float(np.dot(d1, d2))

            rel_l2 = math.sqrt(diff_sq / max(prev_sq, 1.0e-30))
            raw_cos = max(-1.0, min(1.0, dot / max(math.sqrt(prev_sq * cur_sq), 1.0e-30)))
            pairs.append(
                {
                    "from": ordered_paths[idx - 1].name,
                    "to": ordered_paths[idx].name,
                    "from_gen": ordered_gens[idx - 1],
                    "to_gen": ordered_gens[idx],
                    "rel_l2": rel_l2,
                    "raw_param_cos": raw_cos,
                    "cosine": raw_cos,
                }
            )
            if prev_prev_t is not None:
                norm_d1 = math.sqrt(max(d1_sq, 0.0))
                norm_d2 = math.sqrt(max(d2_sq, 0.0))
                denom = norm_d1 * norm_d2
                if denom <= 1.0e-30:
                    has_zero_step = True
                    delta_cos = 1.0
                else:
                    delta_cos = max(-1.0, min(1.0, d12_dot / denom))
                step_delta_cos_values.append(delta_cos)
                step_deltas.append(
                    {
                        "prev": ordered_paths[idx - 2].name,
                        "mid": ordered_paths[idx - 1].name,
                        "next": ordered_paths[idx].name,
                        "prev_gen": ordered_gens[idx - 2],
                        "mid_gen": ordered_gens[idx - 1],
                        "next_gen": ordered_gens[idx],
                        "step_delta_cos": delta_cos,
                        "prev_delta_l2": norm_d1,
                        "next_delta_l2": norm_d2,
                    }
                )
            prev_prev_t = prev_t
            prev_t = cur_t

    if len(ordered_paths) < 3:
        return {
            "ordered_files": ordered_files,
            "ordered_gens": ordered_gens,
            "pairs": pairs,
            "step_deltas": step_deltas,
            "step_delta_cos_values": step_delta_cos_values,
            "mean_step_delta_cos": None,
            "min_step_delta_cos": None,
            "max_step_delta_cos": None,
            "threshold": float(max_step_delta_cos),
            "basin_gate_passed": False,
            "status": "INSUFFICIENT_CHECKPOINTS",
            "warning": (
                "Basin gate requires >= 3 ordered checkpoints to compute step_delta_cos; "
                f"got {len(ordered_paths)}."
            ),
        }

    mean_cos = float(sum(step_delta_cos_values) / len(step_delta_cos_values))
    min_cos = float(min(step_delta_cos_values))
    max_cos = float(max(step_delta_cos_values))
    passed = (not has_zero_step) and (mean_cos < float(max_step_delta_cos))
    warning: str | None = None
    if has_zero_step:
        warning = (
            "Zero parameter movement detected between consecutive checkpoints; "
            "step_delta_cos is degenerate and basin gate failed."
        )
    elif not passed:
        warning = (
            f"mean_step_delta_cos={mean_cos:.5f} >= {max_step_delta_cos:.2f} "
            "(trajectory is still moving linearly; avoid souping until basin curvature settles)."
        )
    return {
        "ordered_files": ordered_files,
        "ordered_gens": ordered_gens,
        "pairs": pairs,
        "step_deltas": step_deltas,
        "step_delta_cos_values": step_delta_cos_values,
        "mean_step_delta_cos": mean_cos,
        "min_step_delta_cos": min_cos,
        "max_step_delta_cos": max_cos,
        "threshold": float(max_step_delta_cos),
        "basin_gate_passed": passed,
        "status": "PASS" if passed else "FAIL",
        "warning": warning,
    }


def _has_nonzero_simbav2_rows(arr: np.ndarray) -> bool:
    """Return True iff a 2D+ SimBaV2 weight matrix has at least one non-zero row."""
    if arr.ndim < 2 or arr.size == 0:
        return False
    return bool(np.any(np.sum(arr * arr, axis=-1) > 0.0))


def _renorm_simbav2_rows_f64(arr: np.ndarray, eps: float = SIMBAV2_RMS_EPS) -> np.ndarray:
    """Re-project non-zero SimBaV2 Hyper-MLP weight rows onto the unit L2 sphere in FP64."""
    row_sq = np.sum(arr * arr, axis=-1, keepdims=True)
    nonzero = row_sq > 0.0
    row_inv = 1.0 / np.sqrt(row_sq + float(eps))
    return np.where(nonzero, arr * row_inv, arr)


def average_v72_checkpoints(
    paths: Sequence[Path],
    out_path: Path,
    *,
    weights: Sequence[float] | None = None,
    allow_negative_weights: bool = False,
    allow_mixed_ema: bool = False,
    allow_eval_ema: bool = False,
    renorm_simbav2_rows: bool | None = None,
    anchor_index: int = 0,
    soup_kind: str = "soup_uniform",
    extra_meta: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Average v7.2 checkpoints in FP64 and atomically write C-contiguous F32 safetensors."""
    metas, ref_specs = validate_v72_candidates(
        paths,
        allow_mixed_ema=allow_mixed_ema,
        allow_eval_ema=allow_eval_ema,
    )
    n = len(paths)
    if not (0 <= anchor_index < n):
        raise ValueError(f"anchor_index {anchor_index} out of range for {n} checkpoints")

    if weights is None:
        w_arr = np.full((n,), 1.0 / float(n), dtype=np.float64)
    else:
        if len(weights) != n:
            raise ValueError(f"weights length {len(weights)} != checkpoints length {n}")
        w_arr = np.asarray(weights, dtype=np.float64)
        if not np.all(np.isfinite(w_arr)):
            raise ValueError(f"weights must be finite, got {weights}")
        w_sum = float(np.sum(w_arr))
        if allow_negative_weights:
            if abs(w_sum - 1.0) >= 1.0e-6:
                raise ValueError(
                    "affine weights with allow_negative_weights=True must sum to 1.0 "
                    f"within 1e-6, got sum={w_sum:.10f}"
                )
        else:
            if np.any(w_arr < 0.0):
                raise ValueError(
                    f"weights must be finite and non-negative, got {weights} "
                    "(pass --allow-negative-weights for signed affine synthesis)"
                )
            if w_sum <= 0.0:
                raise ValueError("weights sum must be positive")
            w_arr = w_arr / w_sum

    keys = sorted(ref_specs)
    accum: dict[str, np.ndarray] = {k: np.zeros(ref_specs[k][0], dtype=np.float64) for k in keys}
    sources: list[dict[str, Any]] = []
    max_gen = 0
    max_decs = 0
    for idx, p in enumerate(paths):
        wi = float(w_arr[idx])
        meta = metas[idx]
        g = _extract_gen(p, meta)
        max_gen = max(max_gen, g)
        if meta.get("total_decisions"):
            try:
                max_decs = max(max_decs, int(float(meta["total_decisions"])))
            except ValueError:
                pass
        sources.append(
            {
                "file": p.name,
                "gen": g,
                "weight": round(wi, 10),
                "sha256": sha256_file(p),
            }
        )
        if wi == 0.0:
            continue
        tensors = _load_f32_tensors(p)
        for k in keys:
            accum[k] += wi * tensors[k].astype(np.float64, copy=False)

    anchor_meta = metas[anchor_index]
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
    for k in keys:
        arr_f32 = np.ascontiguousarray(accum[k], dtype=np.float32)
        if not np.all(np.isfinite(arr_f32)):
            raise ValueError(f"non-finite value produced while averaging tensor {k!r}")
        out_tensors[k] = arr_f32
        digest.update(k.encode("utf-8"))
        digest.update(arr_f32.tobytes())

    out_meta: dict[str, str] = {}
    for k in PRESERVE_META_KEYS:
        if k in anchor_meta and anchor_meta[k] != "" and k not in STRIP_META_KEYS:
            out_meta[k] = _norm_meta_val(k, anchor_meta[k])
    out_meta["is_ema"] = "true"
    out_meta["ema_kind"] = soup_kind
    out_meta["gen"] = str(max_gen)
    if max_decs > 0:
        out_meta["total_decisions"] = str(max_decs)
    out_meta["soup_count"] = str(n)
    out_meta["soup_tensor_sha256"] = digest.hexdigest()[:16]
    out_meta["soup_sources_json"] = json.dumps(sources, separators=(",", ":"))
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
        "soup_kind": soup_kind,
        "count": n,
        "max_gen": max_gen,
        "anchor_file": paths[anchor_index].name,
        "renorm_simbav2_keys": renormed_sb_keys,
        "sources": sources,
    }


def _run_eval_cmd(eval_cmd_template: str, ckpt_path: Path, json_out: Path) -> tuple[float, float]:
    cmd_str = eval_cmd_template.replace("{ckpt}", shlex.quote(str(ckpt_path))).replace(
        "{json_out}", shlex.quote(str(json_out))
    )
    res = subprocess.run(cmd_str, shell=True, text=True, capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"eval command failed (rc={res.returncode}) for {ckpt_path.name}:\n"
            f"{res.stderr[-800:] or res.stdout[-800:]}"
        )
    if not json_out.exists():
        raise RuntimeError(f"eval command did not produce {json_out}")
    rec = json.loads(json_out.read_text(encoding="utf-8"))
    if "arena_pl120" in rec and rec["arena_pl120"] is not None:
        pl = float(rec["arena_pl120"])
        se = float(rec.get("arena_pl120_se") or (float(rec.get("arena_pl_raw_se") or 0.0) * 120.0))
    elif "arena_pl_raw" in rec and rec["arena_pl_raw"] is not None:
        pl = float(rec["arena_pl_raw"]) * 120.0
        se = float(rec.get("arena_pl_raw_se") or 0.0) * 120.0
    else:
        raise ValueError(f"{json_out}: missing arena_pl120 / arena_pl_raw")
    if not (math.isfinite(pl) and math.isfinite(se)):
        raise ValueError(f"{json_out}: non-finite eval score pl120={pl!r}, se={se!r}")
    return pl, se


def run_greedy_soup(
    paths: Sequence[Path],
    out_path: Path,
    eval_cmd_template: str,
    *,
    min_gain: float = DEFAULT_MIN_GAIN,
    work_dir: Path | None = None,
    allow_mixed_ema: bool = False,
    allow_eval_ema: bool = False,
    renorm_simbav2_rows: bool | None = None,
) -> dict[str, Any]:
    """Run Wortsman greedy soup selection over v7.2 checkpoints using ``eval_cmd_template``."""
    if "{ckpt}" not in eval_cmd_template or "{json_out}" not in eval_cmd_template:
        raise ValueError("--eval-cmd must contain both {ckpt} and {json_out} placeholders")
    validate_v72_candidates(
        paths,
        allow_mixed_ema=allow_mixed_ema,
        allow_eval_ema=allow_eval_ema,
    )

    if work_dir is not None:
        base_work_dir = Path(work_dir)
        created_default_work_dir = False
    else:
        base_work_dir = out_path.parent / ".soup_work"
        created_default_work_dir = not base_work_dir.exists()
    base_work_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(prefix="hydra3_soup_v72_", dir=base_work_dir) as td:
            tmp_dir = Path(td)
            ranked: list[tuple[float, float, Path]] = []
            for idx, p in enumerate(paths):
                j_out = tmp_dir / f"indiv_{idx:02d}_{p.stem}.json"
                pl, se = _run_eval_cmd(eval_cmd_template, p, j_out)
                ranked.append((pl, se, p))
                print(f"[SOUP-INDIV] {p.name:34s} | PL120={pl:+7.2f}±{se:4.2f}", flush=True)

            ranked.sort(key=lambda item: item[0], reverse=True)
            best_pl, best_se, best_p = ranked[0]
            selected: list[Path] = [best_p]
            history: list[dict[str, Any]] = [
                {
                    "step": 0,
                    "candidate": best_p.name,
                    "accepted": True,
                    "pl120": best_pl,
                    "se": best_se,
                    "selected_count": 1,
                }
            ]
            print(
                f"[SOUP-SEED]  {best_p.name:34s} | best PL120={best_pl:+7.2f}±{best_se:4.2f}",
                flush=True,
            )

            for step, (_cand_pl, _cand_se, cand_p) in enumerate(ranked[1:], start=1):
                trial_paths = [*selected, cand_p]
                trial_ckpt = tmp_dir / f"trial_step_{step:02d}.safetensors"
                trial_json = tmp_dir / f"trial_step_{step:02d}.json"
                try:
                    average_v72_checkpoints(
                        trial_paths,
                        trial_ckpt,
                        allow_mixed_ema=allow_mixed_ema,
                        allow_eval_ema=allow_eval_ema,
                        renorm_simbav2_rows=renorm_simbav2_rows,
                        soup_kind="soup_greedy_trial",
                    )
                    pl, se = _run_eval_cmd(eval_cmd_template, trial_ckpt, trial_json)
                finally:
                    trial_ckpt.unlink(missing_ok=True)
                accepted = (pl - best_pl) >= min_gain
                if accepted:
                    selected.append(cand_p)
                    best_pl, best_se = pl, se
                tag = "ACCEPT" if accepted else "REJECT"
                print(
                    f"[SOUP-{tag}] +{cand_p.name:32s} | PL120={pl:+7.2f}±{se:4.2f} "
                    f"(best={best_pl:+7.2f}, k={len(selected)})",
                    flush=True,
                )
                history.append(
                    {
                        "step": step,
                        "candidate": cand_p.name,
                        "accepted": accepted,
                        "pl120": pl,
                        "se": se,
                        "best_pl120": best_pl,
                        "selected_count": len(selected),
                    }
                )

            summary = average_v72_checkpoints(
                selected,
                out_path,
                allow_mixed_ema=allow_mixed_ema,
                allow_eval_ema=allow_eval_ema,
                renorm_simbav2_rows=renorm_simbav2_rows,
                soup_kind="soup_greedy",
                extra_meta={
                    "soup_greedy_pl120": f"{best_pl:.4f}",
                    "soup_greedy_se": f"{best_se:.4f}",
                },
            )
            summary["greedy_pl120"] = best_pl
            summary["greedy_se"] = best_se
            summary["individual_scores"] = [
                {"file": p.name, "pl120": pl, "se": se} for pl, se, p in ranked
            ]
            summary["greedy_history"] = history
            return summary
    finally:
        if created_default_work_dir and base_work_dir.exists():
            with contextlib.suppress(OSError):
                base_work_dir.rmdir()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build FP64 uniform or Wortsman greedy model soup for Hydra3 v7.2 checkpoints."
    )
    ap.add_argument("checkpoints", nargs="*", help="Explicit checkpoint paths to soup")
    ap.add_argument(
        "--snapshot-dir", type=Path, default=None, help="Directory to scan for snapshots"
    )
    ap.add_argument(
        "--glob",
        default=DEFAULT_SNAPSHOT_GLOB,
        help=f"Glob within --snapshot-dir (default: {DEFAULT_SNAPSHOT_GLOB})",
    )
    ap.add_argument("--last-n", type=int, default=9, help="Last N matching snapshots to include")
    ap.add_argument("--out", type=Path, default=None, help="Output .safetensors path")
    ap.add_argument(
        "--weights",
        default="",
        help="Optional comma-separated weights (non-negative unless --allow-negative-weights)",
    )
    ap.add_argument(
        "--allow-negative-weights",
        action="store_true",
        help="Allow signed affine weights summing to 1.0 within 1e-6 (e.g. EDM2 synthesis)",
    )
    ap.add_argument(
        "--allow-mixed-ema",
        action="store_true",
        help="Allow mixing checkpoints with differing ema_kind/is_ema metadata",
    )
    ap.add_argument(
        "--allow-eval-ema",
        action="store_true",
        help="Explicitly override the safety ban on souping eval_ema checkpoints",
    )
    ap.add_argument(
        "--renorm-simbav2-rows",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "L2-renormalize critic.w_sb1/critic.w_sb2 rows to unit norm "
            "(default: auto whenever critic.w_sb1/critic.w_sb2 is present with non-zero rows)"
        ),
    )
    ap.add_argument("--greedy", action="store_true", help="Run Wortsman greedy soup selection")
    ap.add_argument(
        "--eval-cmd",
        default="",
        help="Shell command template with {ckpt} and {json_out} placeholders for --greedy",
    )
    ap.add_argument(
        "--min-gain",
        type=float,
        default=DEFAULT_MIN_GAIN,
        help=f"Minimum PL120 gain to accept a greedy candidate (default: {DEFAULT_MIN_GAIN})",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Working directory for temporary greedy trial checkpoints (default: <out.parent>/.soup_work)",
    )
    ap.add_argument(
        "--check-distances",
        action="store_true",
        help="Print consecutive rel_l2, raw_param_cos, and step_delta_cos basin diagnostics",
    )
    ap.add_argument(
        "--max-step-delta-cos",
        type=float,
        default=DEFAULT_BASIN_STEP_COS_MAX,
        help=f"Basin gate upper bound on mean_step_delta_cos (default: {DEFAULT_BASIN_STEP_COS_MAX})",
    )
    ap.add_argument(
        "--require-basin-gate",
        action="store_true",
        help="Abort with non-zero exit if step_delta_cos basin gate does not PASS",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs without writing output")
    ap.add_argument("--json-report", type=Path, default=None, help="Optional JSON summary output")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    paths: list[Path] = [Path(p) for p in args.checkpoints]
    if args.snapshot_dir is not None:
        paths.extend(discover_snapshots(args.snapshot_dir, args.glob, args.last_n))
    if not paths:
        raise SystemExit("Provide explicit checkpoint paths or --snapshot-dir")

    metas, ref_specs = validate_v72_candidates(
        paths,
        allow_mixed_ema=args.allow_mixed_ema,
        allow_eval_ema=args.allow_eval_ema,
    )
    print(
        f"[SOUP-V72] Validated {len(paths)} v7.2 checkpoints "
        f"({len(ref_specs)} tensors, arch={metas[0].get('arch', '?')}, "
        f"ema_kind={metas[0].get('ema_kind', '?')}): {[p.name for p in paths]}",
        flush=True,
    )

    basin_diag: dict[str, Any] | None = None
    if args.check_distances or args.dry_run or args.require_basin_gate:
        basin_diag = compute_basin_diagnostics(paths, max_step_delta_cos=args.max_step_delta_cos)
        for row in basin_diag["pairs"]:
            print(
                f"  [BASIN-PAIR] {row['from']} -> {row['to']}: "
                f"rel_l2={row['rel_l2']:.5f} raw_param_cos={row['raw_param_cos']:.6f}",
                flush=True,
            )
        for row in basin_diag["step_deltas"]:
            print(
                f"  [BASIN-STEP] {row['prev']} -> {row['mid']} -> {row['next']}: "
                f"step_delta_cos={row['step_delta_cos']:+.5f} "
                f"(|d1|={row['prev_delta_l2']:.4f}, |d2|={row['next_delta_l2']:.4f})",
                flush=True,
            )
        mean_c = basin_diag["mean_step_delta_cos"]
        if mean_c is None:
            print(
                f"  [BASIN-GATE] {basin_diag['status']}: {basin_diag['warning']}",
                flush=True,
            )
        else:
            print(
                f"  [BASIN-GATE] {basin_diag['status']} | "
                f"mean_step_delta_cos={mean_c:+.5f} "
                f"(min={basin_diag['min_step_delta_cos']:+.5f}, "
                f"max={basin_diag['max_step_delta_cos']:+.5f}, "
                f"threshold<{basin_diag['threshold']:.2f})",
                flush=True,
            )
            if basin_diag["warning"]:
                print(f"  [BASIN-WARN] {basin_diag['warning']}", flush=True)
        if args.require_basin_gate and not basin_diag["basin_gate_passed"]:
            raise SystemExit(f"Basin gate failed ({basin_diag['status']}): {basin_diag['warning']}")

    if args.dry_run:
        if args.json_report is not None and basin_diag is not None:
            args.json_report.parent.mkdir(parents=True, exist_ok=True)
            args.json_report.write_text(
                json.dumps({"basin_diagnostics": basin_diag}, indent=2) + "\n",
                encoding="utf-8",
            )
        return 0
    if args.out is None:
        raise SystemExit("--out is required unless --dry-run is set")

    if args.greedy:
        if not args.eval_cmd:
            raise SystemExit("--eval-cmd with {ckpt} and {json_out} is required for --greedy")
        summary = run_greedy_soup(
            paths,
            args.out,
            args.eval_cmd,
            min_gain=args.min_gain,
            work_dir=args.work_dir,
            allow_mixed_ema=args.allow_mixed_ema,
            allow_eval_ema=args.allow_eval_ema,
            renorm_simbav2_rows=args.renorm_simbav2_rows,
        )
    else:
        weights = (
            [float(tok.strip()) for tok in args.weights.split(",") if tok.strip()]
            if args.weights.strip()
            else None
        )
        summary = average_v72_checkpoints(
            paths,
            args.out,
            weights=weights,
            allow_negative_weights=args.allow_negative_weights,
            allow_mixed_ema=args.allow_mixed_ema,
            allow_eval_ema=args.allow_eval_ema,
            renorm_simbav2_rows=args.renorm_simbav2_rows,
        )

    if basin_diag is not None:
        summary["basin_diagnostics"] = basin_diag
    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[SOUP-V72 DONE] wrote {summary['out_path']} "
        f"(count={summary['count']}, max_gen={summary['max_gen']}, sha={summary['out_sha256'][:12]})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
