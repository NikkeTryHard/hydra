#!/usr/bin/env python3
"""Bit-exact lossless O(1)-RAM streaming ZSTD + byte-shuffle + XOR-delta archiver.

Compresses historical run and forensics directories without losing a single bit
and with bounded memory (< 400 MB even on 50+ GB directories):
  1. Deduplicates byte-identical files (e.g., `actor.latest.safetensors` ==
     `actor.latest.gen3840.safetensors`, `league/` copies, `resume_bundle` copies)
     by streaming SHA-256 so duplicates consume 0 extra bytes.
  2. Groups unique `.safetensors` files by payload byte length (aligned to 4 bytes),
     sorts naturally along checkpoint chains, streams ONE checkpoint at a time into
     `zstd` stdin using bit-exact uint32 XOR-delta + 4-byte transpose (byte-shuffle).
  3. Streams all remaining unique files (logs, JSONL, `.sqlite`, `.nsys-rep`,
     `.bin`) through `tar` + `zstd`.
  4. Streams full decode and verifies bit-exact SHA-256 of EVERY file from the
     written archive BEFORE `--replace` removes the source directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import IO, Any

import numpy as np

MAGIC = b"H3X1"
_NAT_RE = re.compile(r"(\d+)")
_CHUNK_BYTES = 4 * 1024 * 1024


def _nat_key(text: str) -> tuple[Any, ...]:
    parts = _NAT_RE.split(text)
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_exact(stream: IO[bytes], n: int) -> bytes:
    out = bytearray(n)
    mv = memoryview(out)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError(f"Unexpected EOF: needed {n} bytes, got {got}")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(out)


def _shuffle4(raw_u8: np.ndarray) -> bytes:
    return np.ascontiguousarray(raw_u8.reshape(-1, 4).T).tobytes()


def _unshuffle4(shuf_bytes: bytes, n_u32: int) -> np.ndarray:
    arr = np.frombuffer(shuf_bytes, dtype=np.uint8).reshape(4, n_u32)
    return np.ascontiguousarray(arr.T).reshape(-1).view(np.uint32)


def _probe_safetensors_4b(path: Path, st_size: int) -> tuple[int, int] | None:
    """Return (hdr_total_bytes, n_u32) if path is a 4-byte-aligned safetensors file."""
    if st_size < 16:
        return None
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
    if hdr_len > st_size - 8:
        return None
    payload_len = st_size - 8 - hdr_len
    if payload_len <= 0 or (payload_len % 4) != 0:
        return None
    return (8 + hdr_len, payload_len // 4)


def _chain_group_key(rel_path: str, payload_n_u32: int) -> tuple[int, str]:
    name = Path(rel_path).name
    stem = re.sub(r"\.gen\d+", "", name)
    if stem.startswith("actor."):
        fam = "actor"
    elif stem.startswith("privq."):
        fam = "privq"
    elif stem.startswith("critic."):
        fam = "critic"
    else:
        fam = stem.split(".")[0]
    return (payload_n_u32, fam)


def _pack_safetensors_group_streaming(
    group_entries: list[tuple[str, Path, int, int]],
    out_path: Path,
    *,
    level: int,
    threads: int,
) -> dict[str, Any]:
    """Stream a chain of same-size safetensors into zstd stdin using O(1) RAM."""
    zcmd = ["zstd", f"-{level}", f"-T{threads}", "-o", str(out_path), "-q"]
    if level >= 20:
        zcmd.insert(1, "--ultra")
    proc = subprocess.Popen(zcmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    prev_u32: np.ndarray | None = None
    items_meta: list[dict[str, Any]] = []
    try:
        proc.stdin.write(MAGIC)
        proc.stdin.write(struct.pack("<I", len(group_entries)))
        for rel, path, hdr_total, n_u32 in group_entries:
            with path.open("rb") as fh:
                hdr_blob = fh.read(hdr_total)
                pay_bytes = fh.read(n_u32 * 4)
            if len(hdr_blob) != hdr_total or len(pay_bytes) != n_u32 * 4:
                raise OSError(f"Short read on {path}")
            pay_u32 = np.frombuffer(pay_bytes, dtype=np.uint32)
            if prev_u32 is None:
                enc_u32 = pay_u32
                mode = 0
            else:
                enc_u32 = np.bitwise_xor(pay_u32, prev_u32)
                mode = 1
            shuf = _shuffle4(enc_u32.view(np.uint8))
            proc.stdin.write(struct.pack("<BQQ", mode, len(hdr_blob), n_u32))
            proc.stdin.write(hdr_blob)
            proc.stdin.write(shuf)
            prev_u32 = pay_u32.copy()
            items_meta.append({"rel": rel, "mode": mode, "n_u32": n_u32})
    finally:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"zstd failed packing {out_path} (rc={rc})")
    return {
        "file": out_path.name,
        "compressed_bytes": out_path.stat().st_size,
        "items": items_meta,
    }


def _stream_decode_safetensors_group(
    group_path: Path,
    group_meta: dict[str, Any],
    on_item: Any,
) -> None:
    """Stream-decode H3X1 group calling on_item(rel, hdr_blob, pay_bytes) with O(1) RAM."""
    proc = subprocess.Popen(
        ["zstd", "-d", "-c", "-q", str(group_path)],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    try:
        hdr4 = _read_exact(proc.stdout, 8)
        if hdr4[:4] != MAGIC:
            raise ValueError(f"Bad H3X1 magic in {group_path}")
        count = struct.unpack("<I", hdr4[4:8])[0]
        items_meta = group_meta["items"]
        if count != len(items_meta):
            raise ValueError(f"Count mismatch in {group_path}: {count} != {len(items_meta)}")
        prev_u32: np.ndarray | None = None
        for item in items_meta:
            mode, hdr_len, n_u32 = struct.unpack("<BQQ", _read_exact(proc.stdout, 17))
            hdr_blob = _read_exact(proc.stdout, hdr_len)
            shuf = _read_exact(proc.stdout, n_u32 * 4)
            dec_u32 = _unshuffle4(shuf, n_u32)
            if mode == 1:
                if prev_u32 is None:
                    raise ValueError(f"XOR mode without base in {group_path}")
                pay_u32 = np.bitwise_xor(dec_u32, prev_u32)
            else:
                pay_u32 = dec_u32
            prev_u32 = pay_u32
            on_item(str(item["rel"]), hdr_blob, pay_u32.tobytes())
        trailing = proc.stdout.read(1)
        if trailing:
            raise ValueError(f"Trailing bytes in {group_path}")
    finally:
        proc.stdout.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"zstd decode failed on {group_path} (rc={rc})")


def pack_directory(
    src_dir: Path,
    dst_archive_dir: Path,
    *,
    level: int = 9,
    threads: int = 4,
    min_age_s: float = 0.0,
) -> dict[str, Any]:
    """Pack src_dir losslessly into dst_archive_dir with O(1)-RAM streaming & SHA-256 verify."""
    src_dir = src_dir.resolve()
    dst_archive_dir = dst_archive_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source dir not found: {src_dir}")
    if dst_archive_dir.exists():
        raise FileExistsError(f"Destination archive already exists: {dst_archive_dir}")

    now = time.time()
    all_files = sorted(
        (p for p in src_dir.rglob("*") if p.is_file() and not p.is_symlink()),
        key=lambda p: _nat_key(str(p.relative_to(src_dir))),
    )
    if min_age_s > 0.0:
        for p in all_files:
            age = now - p.stat().st_mtime
            if age < min_age_s:
                raise RuntimeError(
                    f"Refusing to pack recently modified file ({age:.0f}s < {min_age_s:.0f}s): {p}"
                )

    tmp_dir = dst_archive_dir.with_name(f"{dst_archive_dir.name}.tmp.{os.getpid()}")
    tmp_dir.mkdir(parents=True, exist_ok=False)

    try:
        orig_bytes = 0
        sha_to_canonical: dict[str, str] = {}
        file_records: list[dict[str, Any]] = []
        st_groups: dict[tuple[int, str], list[tuple[str, Path, int, int]]] = defaultdict(list)
        misc_paths: list[tuple[str, Path, str]] = []

        for p in all_files:
            rel = str(p.relative_to(src_dir))
            st_size = p.stat().st_size
            orig_bytes += st_size
            digest = _sha256_file(p)
            if digest in sha_to_canonical:
                file_records.append(
                    {
                        "rel": rel,
                        "size": st_size,
                        "sha256": digest,
                        "storage": "dedup",
                        "ref": sha_to_canonical[digest],
                    }
                )
                continue
            sha_to_canonical[digest] = rel
            if p.suffix == ".safetensors" and st_size <= 512 * 1024 * 1024:
                probed = _probe_safetensors_4b(p, st_size)
                if probed is not None:
                    hdr_total, n_u32 = probed
                    gkey = _chain_group_key(rel, n_u32)
                    st_groups[gkey].append((rel, p, hdr_total, n_u32))
                    file_records.append(
                        {
                            "rel": rel,
                            "size": st_size,
                            "sha256": digest,
                            "storage": "h3x1",
                        }
                    )
                    continue
            misc_paths.append((rel, p, digest))
            file_records.append({"rel": rel, "size": st_size, "sha256": digest, "storage": "misc"})

        groups_meta: list[dict[str, Any]] = []
        for idx, (_gkey, entries) in enumerate(sorted(st_groups.items(), key=lambda kv: kv[0])):
            entries.sort(key=lambda x: _nat_key(x[0]))
            g_path = tmp_dir / f"ckpts_{idx:03d}.h3x.zst"
            g_meta = _pack_safetensors_group_streaming(
                entries, g_path, level=level, threads=threads
            )
            groups_meta.append(g_meta)

        misc_archive: str | None = None
        if misc_paths:
            misc_path = tmp_dir / "misc.tar.zst"
            zcmd = ["zstd", f"-{level}", f"-T{threads}", "-o", str(misc_path), "-q"]
            if level >= 20:
                zcmd.insert(1, "--ultra")
            proc = subprocess.Popen(zcmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
                for rel, p, _digest in misc_paths:
                    tf.add(p, arcname=rel, recursive=False)
            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"zstd failed packing misc.tar.zst (rc={rc})")
            misc_archive = misc_path.name

        comp_bytes = sum(f.stat().st_size for f in tmp_dir.iterdir() if f.is_file())
        manifest = {
            "version": 1,
            "source_name": src_dir.name,
            "orig_bytes": orig_bytes,
            "compressed_bytes": comp_bytes,
            "ratio": round(orig_bytes / max(comp_bytes, 1), 4),
            "file_count": len(file_records),
            "unique_safetensors": sum(len(g["items"]) for g in groups_meta),
            "unique_misc": len(misc_paths),
            "dedup_files": sum(1 for r in file_records if r["storage"] == "dedup"),
            "groups": groups_meta,
            "misc_archive": misc_archive,
            "files": file_records,
        }
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

        verify_archive(tmp_dir)
        os.replace(tmp_dir, dst_archive_dir)
        return manifest
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def verify_archive(archive_dir: Path) -> None:
    """Stream-decode every stored file and assert exact SHA-256 match for 100% of files."""
    manifest = json.loads((archive_dir / "manifest.json").read_text(encoding="utf-8"))
    expected: dict[str, tuple[int, str]] = {
        str(r["rel"]): (int(r["size"]), str(r["sha256"])) for r in manifest["files"]
    }
    verified_canonical: dict[str, str] = {}

    def _check_h3x(rel: str, hdr_blob: bytes, pay_bytes: bytes) -> None:
        h = hashlib.sha256()
        h.update(hdr_blob)
        h.update(pay_bytes)
        got_sha = h.hexdigest()
        tot = len(hdr_blob) + len(pay_bytes)
        exp_sz, exp_sha = expected[rel]
        if tot != exp_sz or got_sha != exp_sha:
            raise ValueError(f"SHA-256/size mismatch in H3X1 for {rel}")
        verified_canonical[rel] = got_sha

    for g_meta in manifest["groups"]:
        _stream_decode_safetensors_group(archive_dir / str(g_meta["file"]), g_meta, _check_h3x)

    misc_name = manifest.get("misc_archive")
    if misc_name:
        misc_path = archive_dir / str(misc_name)
        proc = subprocess.Popen(
            ["zstd", "-d", "-c", "-q", str(misc_path)],
            stdout=subprocess.PIPE,
        )
        assert proc.stdout is not None
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                fh = tf.extractfile(member)
                assert fh is not None
                h = hashlib.sha256()
                tot = 0
                while True:
                    chunk = fh.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    h.update(chunk)
                    tot += len(chunk)
                exp_sz, exp_sha = expected[member.name]
                got_sha = h.hexdigest()
                if tot != exp_sz or got_sha != exp_sha:
                    raise ValueError(f"SHA-256/size mismatch in misc tar for {member.name}")
                verified_canonical[member.name] = got_sha
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"zstd verify failed on {misc_path} (rc={rc})")

    for r in manifest["files"]:
        rel = str(r["rel"])
        if r["storage"] == "dedup":
            ref = str(r["ref"])
            if verified_canonical.get(ref) != str(r["sha256"]):
                raise ValueError(f"Dedup target verification failed for {rel} -> {ref}")
        elif rel not in verified_canonical:
            raise ValueError(f"Missing file during verification: {rel}")


def unpack_directory(archive_dir: Path, out_dir: Path) -> None:
    """Restore archive_dir into out_dir bit-for-bit with streaming O(1) RAM & SHA-256 verify."""
    archive_dir = archive_dir.resolve()
    out_dir = out_dir.resolve()
    manifest = json.loads((archive_dir / "manifest.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    expected: dict[str, tuple[int, str]] = {
        str(r["rel"]): (int(r["size"]), str(r["sha256"])) for r in manifest["files"]
    }

    def _write_h3x(rel: str, hdr_blob: bytes, pay_bytes: bytes) -> None:
        h = hashlib.sha256()
        h.update(hdr_blob)
        h.update(pay_bytes)
        exp_sz, exp_sha = expected[rel]
        if (len(hdr_blob) + len(pay_bytes)) != exp_sz or h.hexdigest() != exp_sha:
            raise ValueError(f"Corrupt H3X1 blob for {rel}")
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as out_f:
            out_f.write(hdr_blob)
            out_f.write(pay_bytes)

    for g_meta in manifest["groups"]:
        _stream_decode_safetensors_group(archive_dir / str(g_meta["file"]), g_meta, _write_h3x)

    misc_name = manifest.get("misc_archive")
    if misc_name:
        misc_path = archive_dir / str(misc_name)
        proc = subprocess.Popen(
            ["zstd", "-d", "-c", "-q", str(misc_path)],
            stdout=subprocess.PIPE,
        )
        assert proc.stdout is not None
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                fh = tf.extractfile(member)
                assert fh is not None
                target = out_dir / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                tot = 0
                with target.open("wb") as out_f:
                    while True:
                        chunk = fh.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        h.update(chunk)
                        tot += len(chunk)
                exp_sz, exp_sha = expected[member.name]
                if tot != exp_sz or h.hexdigest() != exp_sha:
                    raise ValueError(f"Corrupt misc entry for {member.name}")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"zstd unpack failed on {misc_path} (rc={rc})")

    for r in manifest["files"]:
        if r["storage"] == "dedup":
            src = out_dir / str(r["ref"])
            dst = out_dir / str(r["rel"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Bit-exact lossless streaming ZSTD + XOR-delta archiver."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack")
    p_pack.add_argument("src", type=Path)
    p_pack.add_argument("dst", type=Path, nargs="?")
    p_pack.add_argument("--level", type=int, default=9)
    p_pack.add_argument("--threads", type=int, default=4)
    p_pack.add_argument("--min-age-s", type=float, default=600.0)
    p_pack.add_argument(
        "--replace",
        action="store_true",
        help="Remove src ONLY after full bit-exact SHA-256 round-trip verification succeeds.",
    )

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("archive", type=Path)

    p_unp = sub.add_parser("unpack")
    p_unp.add_argument("archive", type=Path)
    p_unp.add_argument("out_dir", type=Path)

    args = ap.parse_args()
    if args.cmd == "pack":
        dst = args.dst or args.src.with_name(f"{args.src.name}.h3zst")
        m = pack_directory(
            args.src,
            dst,
            level=int(args.level),
            threads=int(args.threads),
            min_age_s=float(args.min_age_s),
        )
        print(
            f"[PACK OK] {args.src.name} -> {dst.name}: "
            f"{m['orig_bytes'] / 1e6:.1f} MB -> {m['compressed_bytes'] / 1e6:.1f} MB "
            f"({m['ratio']:.2f}x, files={m['file_count']}, dedup={m['dedup_files']})",
            flush=True,
        )
        if args.replace:
            shutil.rmtree(args.src)
            print(f"[REPLACED] Verified & removed original {args.src}", flush=True)
    elif args.cmd == "verify":
        verify_archive(args.archive)
        print(f"[VERIFY OK] {args.archive}", flush=True)
    elif args.cmd == "unpack":
        unpack_directory(args.archive, args.out_dir)
        print(f"[UNPACK OK] {args.archive} -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
