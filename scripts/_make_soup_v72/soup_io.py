"""Safetensors IO fallbacks, v7.2 metadata schema, discovery, and candidate validation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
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
