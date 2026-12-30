"""Semantic ELF hashing, cache keys, and persistent timing/resource helpers."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import tempfile
from contextlib import suppress
from functools import cache

from .job_specs import ShardJob
from .memcheck_sync import (
    _GTEST_FAIL_RE,
    _GTEST_SKIP_RE,
    _MPS_FLAKE_RE,
    _NON_GTEST_FAIL_RE,
    _SAN_FINDING_RE,
    COMMON,
    EXT_WEIGHTS_BINS,
    SanCaps,
    _effective_rc_kns,
)

# Runner-control HYDRA3_* env vars that affect scheduling/caching rather than GPU kernel execution.
_RUNNER_CONTROL_ENV_KEYS = frozenset(
    {
        "HYDRA3_AFFECTED",
        "HYDRA3_AFFECTED_NO_COMMENT_SKIP",
        "HYDRA3_AUTO_REBUILD_RUST",
        "HYDRA3_SANITIZER_BIN",
        "HYDRA3_SANITIZER_JOBS",
        "HYDRA3_SANITIZER_NO_CACHE",
        "HYDRA3_SANITIZER_SHARD_SECS",
        "HYDRA3_SANITIZER_SHARD_TIMEOUT_S",
        "HYDRA3_MEMCHECK_BUILD_DIR",
        "HYDRA3_MEMCHECK_MIN_HEADROOM_MB",
        "HYDRA3_RACECHECK_MAX_CONCURRENT",
        "HYDRA3_RACECHECK_WORKERS",
        "HYDRA3_RACECHECK_MIN_HEADROOM_MB",
        "HYDRA3_RACECHECK_SYNC_LIMIT",
        "HYDRA3_RACECHECK_LAUNCH_COUNT",
        "HYDRA3_RACECHECK_MAHCU",
        "HYDRA3_RACECHECK_MPS",
        "HYDRA3_MEM_GUARD_ACTIVE",
        "HYDRA3_IN_MEM_GUARD",
        "HYDRA3_NO_MEM_GUARD",
        "HYDRA3_MEM_HEADROOM_MIB",
        "HYDRA3_MEM_RESERVE_GIB",
        "HYDRA3_MEM_SWAP_MAX_GIB",
        "HYDRA3_MEM_GUARD_MAX_MIB",
        "HYDRA3_NO_MPS",
    }
)

# ELF64 sections excluded from semantic code+fatbin hash (metadata/provenance/debug only).
_IGNORED_ELF_SECTIONS = frozenset(
    {
        ".hydra3_build_info",
        ".rodata.hydra3_build_info",
        ".comment",
        ".note.gnu.build-id",
        ".gnu_debuglink",
        ".gnu_debugaltlink",
        ".shstrtab",
        ".strtab",
        ".symtab",
    }
)


def _elf_code_sha256_impl(path: str) -> str | None:
    """Hash executable + CUDA fatbin ELF64 sections, ignoring build provenance/debug metadata."""
    try:
        with open(path, "rb") as f:
            ehdr = f.read(64)
            if len(ehdr) < 64 or ehdr[:4] != b"\x7fELF" or ehdr[4] != 2 or ehdr[5] != 1:
                return None
            e_shoff = struct.unpack_from("<Q", ehdr, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", ehdr, 58)
            if e_shoff == 0 or e_shentsize < 64:
                return None
            # Handle extended section numbering (SHN_XINDEX).
            f.seek(e_shoff)
            sh0 = f.read(e_shentsize)
            if len(sh0) < 64:
                return None
            if e_shnum == 0:
                e_shnum = struct.unpack_from("<Q", sh0, 32)[0]
            if e_shstrndx == 0xFFFF:
                e_shstrndx = struct.unpack_from("<I", sh0, 40)[0]
            if e_shnum == 0 or e_shstrndx >= e_shnum:
                return None

            f.seek(e_shoff)
            sh_table = f.read(e_shnum * e_shentsize)
            if len(sh_table) < e_shnum * e_shentsize:
                return None

            str_off, str_size = struct.unpack_from("<QQ", sh_table, e_shstrndx * e_shentsize + 24)
            f.seek(str_off)
            shstrtab = f.read(str_size)

            h = hashlib.sha256()
            h.update(b"hydra3-elf64-code-v1\0")
            # SHT_NOBITS=8 has no file bytes; hash section header metadata + bytes for all loadable
            # / executable / CUDA device / relocation / dynamic sections outside ignored metadata.
            for idx in range(e_shnum):
                base = idx * e_shentsize
                sh_name, sh_type, sh_flags, _addr, sh_offset, sh_size = struct.unpack_from(
                    "<IIQQQQ", sh_table, base
                )
                if sh_type == 0 or sh_size == 0:
                    continue
                nul = shstrtab.find(b"\0", sh_name)
                name = shstrtab[sh_name : nul if nul >= 0 else None].decode(
                    "ascii", errors="replace"
                )
                if name in _IGNORED_ELF_SECTIONS or name.startswith(".debug_"):
                    continue
                # Skip non-allocated non-CUDA metadata sections (keep all SHF_ALLOC=2 + .nv*).
                if (sh_flags & 0x2) == 0 and not name.startswith((".nv", "__nv")):
                    continue
                h.update(name.encode("ascii", errors="replace"))
                h.update(struct.pack("<IQQ", sh_type, sh_flags, sh_size))
                if sh_type == 8:  # SHT_NOBITS (.bss)
                    continue
                f.seek(sh_offset)
                remaining = sh_size
                while remaining > 0:
                    chunk = f.read(min(remaining, 1 << 20))
                    if not chunk:
                        return None
                    h.update(chunk)
                    remaining -= len(chunk)
            return h.hexdigest()
    except (OSError, struct.error):
        return None


@cache
def _file_sha256(path: str) -> str:
    semantic = _elf_code_sha256_impl(path)
    if semantic is not None:
        return semantic
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _ambient_hydra_env() -> tuple[tuple[str, str], ...]:
    """Capture runtime-affecting ambient HYDRA3_* and NV_COMPUTE_SANITIZER_* env overrides."""
    items: dict[str, str] = {
        "HYDRA3_DISABLE_LT_AUTOTUNE": os.environ.get("HYDRA3_DISABLE_LT_AUTOTUNE", "1"),
        "HYDRA3_CUBLAS_FAST_PROBE": os.environ.get("HYDRA3_CUBLAS_FAST_PROBE", "1"),
    }
    for k, v in os.environ.items():
        if (
            k.startswith("HYDRA3_")
            and not k.startswith("HYDRA3_MPS_")
            and k not in _RUNNER_CONTROL_ENV_KEYS
        ) or k.startswith("NV_COMPUTE_SANITIZER_"):
            items[k] = v
    return tuple(sorted(items.items()))


def _ext_weights_sig(repo_dir: str) -> str:
    """Hash external adapter weight file metadata (follows symlinks) for ext_parity/v72_eval caches."""
    env_dir = os.environ.get("HYDRA3_EXT_WEIGHTS_DIR", "").strip()
    wdir = (
        os.path.abspath(env_dir)
        if env_dir
        else os.path.join(repo_dir, "v7", "v7.2", "eval", "ext_weights")
    )
    entries: list[tuple[str, int, int]] = []
    if os.path.isdir(wdir):
        for fn in sorted(os.listdir(wdir)):
            fp = os.path.join(wdir, fn)
            try:
                if os.path.isfile(fp):
                    st = os.stat(fp)
                    entries.append((fn, st.st_size, st.st_mtime_ns))
            except OSError:
                continue
    raw = json.dumps([wdir, entries], separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _has_sanitizer_error(out: str) -> bool:
    """Return True if output contains a concrete compute-sanitizer error or hazard report."""
    return bool(out and _SAN_FINDING_RE.search(out))


def _has_gtest_skip(out: str) -> bool:
    """Return True if GTest skipped any test case (must never be permanently cached as PASS)."""
    return bool(out and _GTEST_SKIP_RE.search(out))


def _has_gtest_failure(out: str) -> bool:
    """Return True if GTest reported a test assertion failure ([  FAILED  ])."""
    return bool(out and _GTEST_FAIL_RE.search(out))


def _can_waive_mps_flake(
    shard: ShardJob,
    rc1: int,
    out1: str,
    *,
    use_mps: bool,
    had_san_err: bool,
) -> tuple[bool, list[str]]:
    """Return `(can_waive, unwaivable_reasons)` for a parallel failure whose serial retry passed."""
    reasons: list[str] = []
    if had_san_err:
        reasons.append("san-error")
    if not use_mps:
        reasons.append("non-mps")
    if rc1 < 0 or rc1 >= 128:
        reasons.append(f"signal={rc1}")
    if _has_gtest_failure(out1):
        reasons.append("gtest-failed")
    if not shard.is_gtest:
        if _NON_GTEST_FAIL_RE.search(out1 or ""):
            reasons.append("non-gtest-fail")
        elif not _MPS_FLAKE_RE.search(out1 or ""):
            reasons.append("non-gtest-no-mps-marker")
    return (not reasons), reasons


@cache
def _san_env_sig(
    san: str,
    assets: str,
    caps: SanCaps,
    ambient_env: tuple[tuple[str, str], ...] = (),
    *,
    include_cutlass: bool = False,
    gpu_id: str = "",
) -> str:
    san_ver = subprocess.run(
        [san, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    ).stdout
    drv = subprocess.run(
        [
            "nvidia-smi",
            *([f"--id={gpu_id}"] if gpu_id else []),
            "--query-gpu=driver_version,name",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    ).stdout
    assets_sig = []
    if os.path.isdir(assets):
        for fn in sorted(os.listdir(assets)):
            fp = os.path.join(assets, fn)
            if os.path.isfile(fp):
                st = os.stat(fp)
                assets_sig.append((fn, st.st_size, st.st_mtime_ns))
    rc_kns = _effective_rc_kns(caps, include_cutlass=include_cutlass)
    raw = json.dumps(
        [
            san_ver.strip(),
            drv.strip(),
            COMMON,
            rc_kns,
            caps.is_hopper,
            assets_sig,
            list(ambient_env),
        ],
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _unit_cache_key(
    tool: str,
    exe: str,
    unit_id: str,
    extra_env: tuple[tuple[str, str], ...],
    env_sig: str,
    track_stream_races: bool = False,
    ext_weights_sig: str = "",
    rc_launch_count: int = 0,
    rc_sync_limit: int = 8,
    *,
    full_initcheck: bool = False,
    check_tensor_ops: bool = False,
) -> str:
    payload: list[object] = [
        7,
        tool,
        _file_sha256(exe),
        unit_id,
        list(extra_env),
        env_sig,
    ]
    if track_stream_races:
        payload.append("stream_races=all")
    if tool == "racecheck" and (rc_launch_count != 0 or rc_sync_limit != 8):
        payload.append(f"rc={rc_launch_count}:{rc_sync_limit}")
    if tool == "initcheck" and full_initcheck:
        payload.append("initcheck=unfiltered")
    if check_tensor_ops:
        payload.append("check_tensor_ops=yes")
    if ext_weights_sig and os.path.basename(exe) in EXT_WEIGHTS_BINS:
        payload.append(f"ext_weights={ext_weights_sig}")
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _write_cache_marker(path: str, meta: dict) -> None:
    os.makedirs(parent := os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(meta, f, separators=(",", ":"))
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def load_timings(path: str) -> dict[str, dict]:
    with suppress(OSError, json.JSONDecodeError):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("tests"), dict):
            return data["tests"]
    return {}


def save_timings(path: str, timings: dict[str, dict]) -> None:
    _write_cache_marker(path, {"version": 1, "tests": timings})


def _update_timings(timings: dict[str, dict], shard: ShardJob, dt: float) -> None:
    if shard.whole_binary_key:
        old = timings.get(shard.whole_binary_key)
        val = dt if old is None else (0.3 * float(old["dt"]) + 0.7 * dt)
        timings[shard.whole_binary_key] = {
            "dt": round(val, 3),
            "n": int(old["n"]) + 1 if old else 1,
        }
    if len(shard.timing_keys) == 1:
        k = shard.timing_keys[0]
        if k != shard.whole_binary_key:
            old = timings.get(k)
            val = dt if old is None else (0.3 * float(old["dt"]) + 0.7 * dt)
            timings[k] = {"dt": round(val, 3), "n": int(old["n"]) + 1 if old else 1}
        return
    weights = [
        max(0.15, float(timings[k]["dt"]) if k in timings else 1.0) for k in shard.timing_keys
    ]
    tot = sum(weights)
    for k, w in zip(shard.timing_keys, weights, strict=True):
        share = dt * (w / tot)
        old = timings.get(k)
        val = share if old is None else (0.4 * float(old["dt"]) + 0.6 * share)
        timings[k] = {"dt": round(val, 3), "n": int(old["n"]) + 1 if old else 1}
