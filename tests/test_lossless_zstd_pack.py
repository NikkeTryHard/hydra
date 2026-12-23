"""Unit tests for scripts/lossless_zstd_pack.py bit-exact round-trip verification."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lossless_zstd_pack as lzp


def _make_safetensors(arr_f32: np.ndarray, meta_tag: str) -> bytes:
    payload = np.ascontiguousarray(arr_f32, dtype=np.float32).tobytes()
    hdr = json.dumps(
        {
            "__metadata__": {"tag": meta_tag},
            "w": {"dtype": "F32", "shape": list(arr_f32.shape), "data_offsets": [0, len(payload)]},
        }
    ).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + payload


def test_lossless_pack_verify_and_unpack_bit_exact(tmp_path: Path) -> None:
    src = tmp_path / "sample_run"
    (src / "league").mkdir(parents=True)
    rng = np.random.default_rng(12345)
    w0 = rng.normal(0.0, 0.2, size=(1024,)).astype(np.float32)
    w1 = w0 + rng.normal(0.0, 1.0e-3, size=(1024,)).astype(np.float32)
    w2 = w1 + rng.normal(0.0, 1.0e-3, size=(1024,)).astype(np.float32)

    b0 = _make_safetensors(w0, "gen256")
    b1 = _make_safetensors(w1, "gen512")
    b2 = _make_safetensors(w2, "gen768")
    (src / "actor.edm2_005.gen00256.safetensors").write_bytes(b0)
    (src / "actor.edm2_005.gen00512.safetensors").write_bytes(b1)
    (src / "actor.edm2_005.gen00768.safetensors").write_bytes(b2)
    # Exact duplicate (should dedup to 0 extra bytes)
    (src / "actor.edm2_005.safetensors").write_bytes(b2)
    (src / "league" / "snap_001.safetensors").write_bytes(b1)
    (src / "metrics.jsonl").write_text('{"gen":1,"loss":0.5}\n' * 200, encoding="utf-8")

    orig_hashes = {
        str(p.relative_to(src)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(src.rglob("*"))
        if p.is_file()
    }

    arch = tmp_path / "sample_run.h3zst"
    manifest = lzp.pack_directory(src, arch, level=6, threads=2, min_age_s=0.0)
    assert manifest["file_count"] == 6
    assert manifest["dedup_files"] == 2
    assert manifest["unique_safetensors"] == 3
    assert manifest["compressed_bytes"] < manifest["orig_bytes"]

    lzp.verify_archive(arch)

    restored = tmp_path / "restored"
    lzp.unpack_directory(arch, restored)
    restored_hashes = {
        str(p.relative_to(restored)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(restored.rglob("*"))
        if p.is_file()
    }
    assert restored_hashes == orig_hashes
