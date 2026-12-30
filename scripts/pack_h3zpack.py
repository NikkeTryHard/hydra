#!/usr/bin/env python3
"""Pack and verify `.h3zpack` indexed flat-blob MJAI archives (`H3ZPACK1`)."""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
from pathlib import Path

MAGIC, HEADER_LEN = b"H3ZPACK1", 16
SUFFIXES = (".mjai.json.zst", ".mjai.json.gz", ".mjai.json", ".jsonl.zst", ".jsonl.gz", ".jsonl")


def _is_supported(name: str, *, only_00a9: bool) -> bool:
    return name.endswith(SUFFIXES) and not (only_00a9 and "gm-" in name and "gm-00a9-" not in name)


def _read_index(pack_path: Path) -> list[tuple[str, int, int]]:
    file_size = pack_path.stat().st_size
    if file_size < HEADER_LEN + 8:
        raise ValueError(f"Truncated h3zpack ({file_size} B): {pack_path}")
    with pack_path.open("rb") as fh:
        hdr = fh.read(HEADER_LEN)
        (index_offset,) = struct.unpack("<Q", hdr[8:16])
        if hdr[:8] != MAGIC or not (HEADER_LEN <= index_offset <= file_size - 8):
            raise ValueError(f"Invalid h3zpack header in {pack_path}")
        fh.seek(index_offset)
        idx = fh.read()
    (count,) = struct.unpack_from("<Q", idx, 0)
    pos, entries = 8, []
    for i in range(count):
        if pos + 2 > len(idx):
            raise ValueError(f"Truncated index at entry {i}")
        (name_len,) = struct.unpack_from("<H", idx, pos)
        pos += 2
        if name_len == 0 or pos + name_len + 16 > len(idx):
            raise ValueError(f"Invalid name_len={name_len} at entry {i}")
        name = idx[pos : pos + name_len].decode("utf-8")
        offset, byte_len, reserved = struct.unpack_from("<QII", idx, pos + name_len)
        pos += name_len + 16
        if reserved != 0 or offset < HEADER_LEN or offset + byte_len > index_offset:
            raise ValueError(f"Corrupt record {i} ({name}): off={offset} len={byte_len}")
        entries.append((name, offset, byte_len))
    if pos != len(idx):
        raise ValueError(f"Trailing {len(idx) - pos} bytes in index of {pack_path}")
    return entries


def verify_h3zpack(
    pack_path: Path,
    *,
    src_dir: Path | None = None,
    samples: int = 64,
    expected_sha: str | None = None,
) -> tuple[int, int, str]:
    """Validate footer index and SHA-256 spot-check (or full verify when samples <= 0)."""
    entries = _read_index(pack_path)
    n = len(entries)
    if samples <= 0 or samples >= n or expected_sha is not None:
        indices = list(range(n))
    else:
        step = max(1, (n - 1) // max(samples - 1, 1))
        indices = sorted({0, n - 1, *range(0, n, step)})[:samples]
    h, checked, fd = hashlib.sha256(), 0, os.open(pack_path, os.O_RDONLY)
    try:
        for i in indices:
            name, offset, byte_len = entries[i]
            data = os.pread(fd, byte_len, offset)
            if len(data) != byte_len:
                raise ValueError(f"Short pread for {name}: got {len(data)} != {byte_len}")
            h.update(name.encode("utf-8") + b"\0" + data)
            checked += byte_len
            if src_dir is not None:
                want = hashlib.sha256((src_dir / name).read_bytes()).digest()
                if want != hashlib.sha256(data).digest():
                    raise ValueError(f"SHA-256 mismatch vs source for {name}")
    finally:
        os.close(fd)
    digest = h.hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"Archive SHA-256 mismatch: {digest} != {expected_sha}")
    return n, checked, digest


def pack_directory(src_dir: Path, out_path: Path, *, tenhou_00a9_only: bool = False) -> None:
    """Pack supported MJAI files from src_dir into out_path with full SHA-256 verification."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")
    names = sorted(
        e.name
        for e in os.scandir(src_dir)
        if e.is_file() and _is_supported(e.name, only_00a9=tenhou_00a9_only)
    )
    if not names:
        raise ValueError(f"No supported MJAI files found in {src_dir}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    records: list[tuple[bytes, int, int]] = []
    src_sha, offset = hashlib.sha256(), HEADER_LEN
    try:
        with tmp.open("wb") as fh:
            fh.write(MAGIC + struct.pack("<Q", 0))
            for name in names:
                data, nb = (src_dir / name).read_bytes(), name.encode("utf-8")
                fh.write(data)
                src_sha.update(nb + b"\0" + data)
                records.append((nb, offset, len(data)))
                offset += len(data)
            fh.write(struct.pack("<Q", len(records)))
            for nb, rec_off, rec_len in records:
                fh.write(struct.pack("<H", len(nb)) + nb + struct.pack("<QII", rec_off, rec_len, 0))
            fh.seek(0)
            fh.write(MAGIC + struct.pack("<Q", offset))
        cnt, pay_b, dig = verify_h3zpack(tmp, samples=0, expected_sha=src_sha.hexdigest())
        os.replace(tmp, out_path)
        print(f"[PACK OK] {out_path} files={cnt} payload={pay_b} B sha256={dig[:16]}", flush=True)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack or verify .h3zpack MJAI archives.")
    ap.add_argument("paths", nargs="+", type=Path, help="<src_dir> <out.h3zpack> or <pack>")
    ap.add_argument("--tenhou-00a9-only", action="store_true")
    ap.add_argument("--verify", action="store_true", help="Verify/spot-check an existing pack")
    ap.add_argument("--src-dir", type=Path, default=None)
    ap.add_argument("--samples", type=int, default=64, help="Spot-check count (0 = all)")
    args = ap.parse_args()
    if args.verify:
        if len(args.paths) == 1:
            pack_path, src_dir = args.paths[0], args.src_dir
        elif len(args.paths) == 2 and args.paths[0].is_dir() and args.paths[1].is_file():
            src_dir, pack_path = args.paths[0], args.paths[1]
        else:
            ap.error("--verify expects <pack.h3zpack> (or <src_dir> <pack.h3zpack>)")
        n, checked, dig = verify_h3zpack(pack_path, src_dir=src_dir, samples=args.samples)
        print(f"[VERIFY OK] {pack_path} files={n} checked={checked} B sha256={dig[:16]}")
        return 0
    if len(args.paths) != 2:
        ap.error("packing expects <src_dir> <out.h3zpack>")
    pack_directory(args.paths[0], args.paths[1], tenhou_00a9_only=args.tenhou_00a9_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
