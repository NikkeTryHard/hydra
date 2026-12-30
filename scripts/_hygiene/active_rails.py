"""Active-file line cap allowlist and active->legacy import/include gates."""

from __future__ import annotations

import subprocess
from pathlib import Path

from _hygiene.params import (
    CPP_HYGIENE_SUFFIXES,
    INCLUDE_RE,
    PY_IMPORT_LINE_RE,
    RS_LEGACY_USE_RE,
    SKIP_ACTIVE_PREFIXES,
    SOURCE_SUFFIXES,
    _strip_py_comments_and_strings,
)

LEGACY_COMPAT_FACADES = frozenset(
    {
        "hydra3_tpu/hydra3_tpu/kernels/attnres_fused.py",
        "hydra3_tpu/hydra3_tpu/kernels/edit_scorer_sc.py",
        "hydra3_tpu/hydra3_tpu/kernels/stem_pack_3g_vmem.py",
    }
)
# Narrow Rust C ABI re-export allowlist: `lib.rs` wires the frozen `legacy` module into the
# crate and `ffi/mod.rs` mounts frozen v7/v7.1 C ABI stream modules via `#[path = "../legacy/..."]`.
# No other active Rust file may reference `legacy` via `use`, `mod`, or `#[path = ...]`.
RUST_LEGACY_ABI_ALLOWLIST = frozenset(
    {
        "native/bc/src/lib.rs",
        "native/bc/src/ffi/mod.rs",
    }
)


def _is_legacy_rel(rel: str) -> bool:
    return "legacy" in Path(rel).parts[:-1] or rel.startswith("legacy/")


def _collect_active_source_files(root: Path) -> list[tuple[str, int]]:
    """Return sorted `(rel_path, line_count)` for non-vendor, non-legacy source/test files."""
    res = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"],
        capture_output=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout:
        rels = [
            entry.decode("utf-8", errors="surrogateescape") for entry in res.stdout.split(b"\0")
        ]
    else:
        rels = [
            str(p.relative_to(root))
            for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        ]
    out: list[tuple[str, int]] = []
    for rel in sorted({r for r in rels if r}):
        if rel.startswith(SKIP_ACTIVE_PREFIXES) or _is_legacy_rel(rel):
            continue
        if Path(rel).suffix not in SOURCE_SUFFIXES:
            continue
        path = root / rel
        if not path.is_file() or path.is_symlink():
            continue
        out.append((rel, path.read_bytes().count(b"\n")))
    return out


def _read_allowlist(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        entry
        for line in path.read_text("utf-8").splitlines()
        if (entry := line.split("#", 1)[0].strip())
    }


def check_active_line_cap(root: Path, kernel_exempt_path: Path) -> tuple[int, list[str]]:
    """Enforce permanent hard `<= 600` line cap on active non-legacy files."""
    kernel_exempt = _read_allowlist(kernel_exempt_path)
    active = _collect_active_source_files(root)
    fails: list[str] = []
    over: list[tuple[str, int]] = []
    for rel, lines in active:
        if lines <= 600:
            continue
        over.append((rel, lines))
        if rel not in kernel_exempt:
            fails.append(f"active source file >600 lines: {rel} ({lines})")
    return len(active), fails


def _py_imported_modules(line: str) -> list[tuple[str, bool]]:
    """Return `(module_or_name, is_from_imported_name)` pairs for one import line."""
    s = line.strip()
    if s.startswith("from "):
        body = s[5:]
        mod_part, _, names_part = body.partition(" import ")
        out: list[tuple[str, bool]] = [(mod_part.strip(), False)]
        for name in names_part.replace("(", "").replace(")", "").split(","):
            nm = name.strip().split(" as ", 1)[0].strip()
            if nm and nm != "*":
                out.append((nm, True))
        return out
    if s.startswith("import "):
        out = []
        for part in s[7:].split(","):
            mod = part.strip().split(" as ", 1)[0].strip()
            if mod:
                out.append((mod, False))
        return out
    return []


def _has_legacy_segment(target: str, *, from_name: bool) -> bool:
    if from_name:
        return target == "legacy"
    return any(seg == "legacy" for seg in target.split("."))


def check_active_no_legacy(rel: str, raw: str) -> list[str]:
    out: list[str] = []
    if rel in LEGACY_COMPAT_FACADES:
        return out
    suffix = Path(rel).suffix
    if suffix in CPP_HYGIENE_SUFFIXES:
        for m in INCLUDE_RE.finditer(raw):
            hdr = m.group(1)
            if _is_legacy_rel(hdr) or "/legacy/" in f"/{hdr}":
                ln = raw.count("\n", 0, m.start()) + 1
                out.append(f"FAIL: active->legacy include violation: {rel}:{ln}: #include '{hdr}'")
    elif suffix == ".py":
        code = _strip_py_comments_and_strings(raw)
        for n, line in enumerate(code.split("\n"), 1):
            if not PY_IMPORT_LINE_RE.match(line):
                continue
            if any(
                _has_legacy_segment(target, from_name=is_name)
                for target, is_name in _py_imported_modules(line)
            ):
                out.append(f"FAIL: active->legacy import violation: {rel}:{n}: {line.strip()}")
    elif suffix == ".rs":
        if rel in RUST_LEGACY_ABI_ALLOWLIST:
            return out
        for m in RS_LEGACY_USE_RE.finditer(raw):
            ln = raw.count("\n", 0, m.start()) + 1
            out.append(f"FAIL: active->legacy import violation: {rel}:{ln}: {m.group(0).strip()}")
    return out
