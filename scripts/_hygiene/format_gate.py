"""Main hygiene gate CLI: params, FP8, pragmas, isolation, capsules, clang-format, banners."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check_no_banners import scan_repo as scan_banners

from _hygiene.active_rails import (
    _collect_active_source_files,
    check_active_line_cap,
    check_active_no_legacy,
)
from _hygiene.isolation import (
    LEGACY_MAHCU_PARAM_EXEMPT,
    check_gpu_isolation,
    check_tpu_isolation,
)
from _hygiene.params import (
    COMMENT_STR_RE,
    CPP_HYGIENE_SUFFIXES,
    CPP_SUFFIXES,
    FP8_SPECS,
    PRAGMA_RE,
    TCGEN05_RE,
    WORD_CH,
    bad_lines,
    find_signatures,
    strip_comments,
)


def _collect_cpp_files(root_dir: Path, *, suffixes: frozenset[str] = CPP_SUFFIXES) -> list[Path]:
    if not root_dir.exists():
        return []
    out: list[Path] = []
    for p in root_dir.rglob("*"):
        rel_parts = p.relative_to(root_dir).parts
        if any(part.startswith("build") or part == "__pycache__" for part in rel_parts):
            continue
        if not p.is_symlink() and p.is_file() and p.suffix in suffixes:
            out.append(p)
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    skip_banners = False
    pos_args: list[str] = []
    for arg in args:
        if arg == "--skip-banners":
            skip_banners = True
        else:
            pos_args.append(arg)

    sdir = Path(__file__).resolve().parents[1]
    root = Path(pos_args[0]).resolve() if pos_args else sdir.parent
    target_dir = root / "hydra3_cpp"
    legacy_p = sdir / "hygiene_legacy_files.txt"
    exempt_p = sdir / "hygiene_legacy_arg_exempt.txt"
    for p in (target_dir, legacy_p, exempt_p):
        if not p.exists():
            sys.exit(f"ERROR: not found: {p}")

    env = os.environ.get
    max_lines = int(env("HYDRA3_MAX_FILE_LINES") or 900)
    new_max = int(env("HYDRA3_NEW_FILE_MAX_LINES") or 600)
    max_params = int(env("HYDRA3_MAX_KERNEL_PARAMS") or 10)
    cf = shutil.which(env("CLANG_FORMAT") or "clang-format")
    if cf is None:
        sys.exit("ERROR: clang-format missing")

    files = _collect_cpp_files(target_dir)
    if not files:
        sys.exit(f"ERROR: no source files found under {target_dir}")

    mahcu_files = _collect_cpp_files(root / "mahcu")
    tpu_cpp_files = _collect_cpp_files(root / "hydra3_tpu" / "cpp")
    format_files = sorted({*files, *mahcu_files, *tpu_cpp_files})
    inc_suffix = frozenset({".inc"})
    inc_files = sorted(
        {
            *_collect_cpp_files(target_dir, suffixes=inc_suffix),
            *_collect_cpp_files(root / "mahcu", suffixes=inc_suffix),
            *_collect_cpp_files(root / "hydra3_tpu" / "cpp", suffixes=inc_suffix),
        }
    )
    hygiene_files = sorted({*format_files, *inc_files})

    n_workers = min(len(format_files), os.cpu_count() or 8)
    chunks: list[list[str]] = [[] for _ in range(n_workers)]
    loads = [0] * n_workers
    for sz, pstr in sorted(((p.stat().st_size, str(p)) for p in format_files), reverse=True):
        idx = loads.index(min(loads))
        chunks[idx].append(pstr)
        loads[idx] += sz

    legacy, exempt = (
        {s for ln in p.read_text("utf-8").splitlines() if (s := ln.split("#", 1)[0].strip())}
        for p in (legacy_p, exempt_p)
    )
    exempt = exempt | LEGACY_MAHCU_PARAM_EXEMPT
    fails: list[str] = []
    warns: list[str] = []

    active_n, cap_fails = check_active_line_cap(
        root,
        sdir / "hygiene_kernel_body_exempt.txt",
    )
    fails += cap_fails
    active_legacy_fails: list[str] = []
    tpu_iso_fails: list[str] = []
    for rel, _ in _collect_active_source_files(root):
        if not (rel.endswith((".py", ".rs")) or Path(rel).suffix in CPP_HYGIENE_SUFFIXES):
            continue
        raw_text = (root / rel).read_bytes().decode("utf-8", errors="replace")
        active_legacy_fails += check_active_no_legacy(rel, raw_text)
        if rel.startswith(("hydra3_tpu/hydra3_tpu/kernels/", "hydra3_tpu/hydra3_tpu/ext/")):
            tpu_iso_fails += check_tpu_isolation(rel, raw_text)
    fails += active_legacy_fails
    fails += tpu_iso_fails
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        cf_futs = [
            pool.submit(
                subprocess.run,
                [cf, "--dry-run", "--Werror", *sorted(c)],
                capture_output=True,
                check=False,
            )
            for c in chunks
            if c
        ]
        for path in hygiene_files:
            rel = path.relative_to(root).as_posix()
            is_hydra3_cpp = rel.startswith("hydra3_cpp/")
            raw_bytes = path.read_bytes()
            if is_hydra3_cpp:
                lines = raw_bytes.count(b"\n")
                if lines > max_lines:
                    warns.append(
                        f"NOTE: file >{max_lines} lines (recommended cap): {rel} ({lines} lines)"
                    )
                elif lines > new_max and rel not in legacy:
                    warns.append(
                        f"NOTE: non-legacy >{new_max} lines (recommended cap): {rel} ({lines} lines)"
                    )
            raw = raw_bytes.decode("utf-8", errors="replace")
            no_comments = strip_comments(raw)
            if "pragma" in no_comments:
                fails += bad_lines(path, no_comments, PRAGMA_RE, f"unapproved pragma in {rel}")
            if (
                rel.startswith(
                    (
                        "hydra3_cpp/cuda/",
                        "hydra3_cpp/include/",
                        "hydra3_cpp/legacy/cuda/",
                        "hydra3_cpp/legacy/include/",
                        "mahcu/",
                    )
                )
                and "tcgen05" in no_comments
            ):
                fails += bad_lines(path, no_comments, TCGEN05_RE, f"forbidden tcgen05 in {rel}")
            clean = COMMENT_STR_RE.sub(lambda m: " " + "\n" * m.group(0).count("\n") + " ", raw)
            if path.suffix in {".cu", ".cuh", ".hpp"} and rel not in exempt:
                fails += [
                    f"FAIL: {rel}:{ln}: {k} {nm} has {cnt} params (>{max_params})"
                    for k, nm, ln, cnt in find_signatures(clean)
                    if cnt > max_params
                ]
            if rel != "hydra3_cpp/include/hydra3/slot_layout.hpp":
                fails += [
                    f"FAIL: {rel}:{clean.count('\n', 0, m.start()) + 1}: raw FP8 slot '{m.group(0)}'"
                    for wb, pat in FP8_SPECS
                    for m in pat.finditer(clean)
                    if not (wb and m.start() and clean[m.start() - 1] in WORD_CH)
                ]
            fails += check_gpu_isolation(rel, no_comments, clean)
        cf_res = [f.result() for f in cf_futs]

    for r in cf_res:
        sys.stdout.buffer.write(r.stdout)
        sys.stderr.buffer.write(r.stderr)
    if any(r.returncode for r in cf_res):
        fails.append("FAIL: clang-format drift detected in hydra3_cpp/mahcu/hydra3_tpu/cpp")

    banner_count = 0
    if not skip_banners:
        banner_count, banner_fails = scan_banners(root)
        fails.extend(banner_fails)

    if warns:
        print("\n".join(warns))
    if fails:
        print("\n".join(fails), file=sys.stderr)
        return 1
    banner_note = f", {banner_count} banner-checked" if not skip_banners else ""
    print(
        f"OK: {len(format_files)} C++/CUDA hygiene+format checked "
        f"({len(files)} hydra3_cpp, {len(mahcu_files)} mahcu, {len(tpu_cpp_files)} tpu_cpp)"
        f", {active_n} active source files capped"
        f"{banner_note} passed"
    )
    return 0
