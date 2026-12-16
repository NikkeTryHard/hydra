"""Pure-Python safetensors header/metadata/tensor I/O shared across Hydra3 scripts.

Metadata helpers and raw atomic writes use only the Python standard library so
cluster/monitoring scripts never require NumPy or PyTorch. NumPy is imported
lazily only by FP32 array helpers (`read_tensor_f32`, `write_safetensors_atomic`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute lowercase SHA-256 hex digest of a file in fixed-size chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_meta(path: Path) -> dict[str, str]:
    """Read only `__metadata__` strings from a safetensors header."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"truncated safetensors: {path}")
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"truncated safetensors: {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or 8 + hdr_len > file_size:
            raise ValueError(
                f"{path}: invalid safetensors header length {hdr_len} (file size {file_size})"
            )
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise TypeError(f"{path}: safetensors header is not a JSON object")
    meta = hdr.get("__metadata__", {}) or {}
    if not isinstance(meta, dict):
        raise TypeError(f"{path}: __metadata__ is not a JSON object")
    return {str(k): str(v) for k, v in meta.items()}


def read_ckpt_updates(path: Path) -> int:
    """Return integer `updates` metadata from a safetensors checkpoint (0 if missing)."""
    if not path.exists():
        return 0
    return int(read_safetensors_meta(path).get("updates", "0"))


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
                f"{path}: invalid safetensors header length {header_len} (file size {file_size})"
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
    import numpy as np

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


def write_safetensors_raw_atomic(
    path: Path,
    header: dict[str, Any],
    chunks: Sequence[bytes],
) -> None:
    """Crash-safely write a safetensors header + payload chunks via fsync + os.replace."""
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


def write_safetensors_atomic(
    path: Path,
    tensors: dict[str, Any],
    metadata: dict[str, str],
) -> None:
    """Crash-safely write an FP32 NumPy safetensors file via temp file + fsync + os.replace."""
    import numpy as np

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    ordered_names = sorted(tensors)
    chunks: list[bytes] = []
    offset = 0
    for name in ordered_names:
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

    write_safetensors_raw_atomic(path, header, chunks)
