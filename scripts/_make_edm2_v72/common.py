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
    from _common.safetensors_io import sha256_file, write_safetensors_atomic
except ModuleNotFoundError:

    def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
        """Compute lowercase SHA-256 hex digest of a file in fixed-size chunks."""
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while chunk := fh.read(chunk_size):
                h.update(chunk)
        return h.hexdigest()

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
    average_v72_checkpoints,
    discover_snapshots,
    validate_v72_candidates,
)

MAX_SIGMA_REL: float = math.sqrt(1.0 / 12.0)
DEFAULT_MAX_W_L2: float = 1.50
DEFAULT_EDM2_GLOB: str = "actor.edm2_*.safetensors"
_SIGMA_DEC_RE = re.compile(r"edm2_(?:posthoc_)?(\d+\.\d+)")
_SIGMA_COMPACT_RE = re.compile(r"edm2_(?:posthoc_)?(0\d+)")

# Explicit body vs head key routing for --dual-sigma (100% tensor coverage asserted).
EDM2_BODY_PREFIXES: tuple[str, ...] = (
    "stem.",
    "event_gru.",
    "layers.",
    "attnres.",
    "rec.",
    "final_norm.",
)
EDM2_BODY_EXACT_KEYS: frozenset[str] = frozenset({"final_norm.gamma", "rec_pass_emb"})
EDM2_HEAD_PREFIXES: tuple[str, ...] = (
    "scorer.",
    "critic.",
    "belief.",
    "reading.",
    "cand_target.",
    "draw_cv37.",
    "draw_cv.",
)


def partition_dual_sigma_keys(keys: Sequence[str]) -> tuple[list[str], list[str]]:
    """Partition tensor keys into disjoint (body_keys, head_keys) with 100% coverage."""
    body_keys: list[str] = []
    head_keys: list[str] = []
    unclassified: list[str] = []
    for k in sorted(keys):
        if k in EDM2_BODY_EXACT_KEYS or k.startswith(EDM2_BODY_PREFIXES):
            body_keys.append(k)
        elif k.startswith(EDM2_HEAD_PREFIXES):
            head_keys.append(k)
        else:
            unclassified.append(k)
    if unclassified:
        raise ValueError(
            f"Unclassified tensor keys for --dual-sigma routing ({len(unclassified)}): "
            f"{unclassified[:10]}"
        )
    assert set(body_keys).isdisjoint(head_keys)
    assert (len(body_keys) + len(head_keys)) == len(keys), (
        f"dual-sigma key coverage mismatch: {len(body_keys)}+{len(head_keys)} != {len(keys)}"
    )
    return body_keys, head_keys


__all__ = [
    "DEFAULT_EDM2_GLOB",
    "DEFAULT_MAX_W_L2",
    "EDM2_BODY_EXACT_KEYS",
    "EDM2_BODY_PREFIXES",
    "EDM2_HEAD_PREFIXES",
    "MAX_SIGMA_REL",
    "PRESERVE_META_KEYS",
    "SIMBAV2_RMS_EPS",
    "SIMBAV2_ROW_UNIT_KEYS",
    "STRIP_META_KEYS",
    "_SIGMA_COMPACT_RE",
    "_SIGMA_DEC_RE",
    "_extract_gen",
    "_has_nonzero_simbav2_rows",
    "_load_f32_tensors",
    "_norm_meta_val",
    "_renorm_simbav2_rows_f64",
    "average_v72_checkpoints",
    "discover_snapshots",
    "partition_dual_sigma_keys",
    "sha256_file",
    "validate_v72_candidates",
    "write_safetensors_atomic",
]
