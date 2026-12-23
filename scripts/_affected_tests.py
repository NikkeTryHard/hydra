"""Exact compiler-dependency affected-test resolver using Git diff + Ninja graph/deps.

Resolves which test binaries and CTests are affected by uncommitted changes (or a git ref
range) using Ninja's compiler-emitted `.ninja_deps` (every transitive `#include`) plus the
`build.ninja` target graph (`ninja -t graph`). Fails safe to running the full suite whenever
build definitions, shared assets/fixtures, test harnesses, incomplete build dirs, or
unindexed C++/CUDA headers change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

_HEADER_EXTS = (".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl")
_CPP_CUDA_EXTS = (".c", ".cc", ".cpp", ".cxx", ".cu", *_HEADER_EXTS)
_CODE_EXTS = (*_CPP_CUDA_EXTS, ".py", ".rs", ".sh", ".bash", ".slurm", ".cmake")
_HYGIENE_TRIGGER_FILES = frozenset(
    {
        "scripts/check_code_hygiene.py",
        "scripts/check_no_banners.py",
        "scripts/hygiene_legacy_files.txt",
        "scripts/hygiene_legacy_arg_exempt.txt",
        ".clang-format",
        ".githooks/pre-commit",
    }
)
_GLOBAL_TRIGGER_BASENAMES = frozenset({"CMakeLists.txt", "CMakePresets.json", "pyproject.toml"})
_GLOBAL_TRIGGER_PREFIXES = (
    "cmake/",
    "mahcu/assets/",
    "tests/fixtures/",
    "hydra3_cpp/cmake/",
)
_GLOBAL_TRIGGER_FILES = frozenset(
    {
        "scripts/run_test_fast.py",
        "scripts/run_gpu_sanitizers.py",
        "scripts/run_check_all.py",
        "scripts/_mps.py",
        "scripts/_gpu_sched.py",
        "scripts/_mem_guard.py",
        "scripts/_affected_tests.py",
        "scripts/gen_build_info.py",
    }
)
_HOPPER_ARCH_RE = re.compile(r"(?:^|/)arch/(?:h100|gh200)/")
_AMPERE_ARCH_RE = re.compile(r"(?:^|/)arch/a100/")
_BUILT_GIT_SHA_RE = re.compile(r'kGitShaBuf\s*\[\s*\d*\s*\]\s*[^=]*=\s*"([^"]*)"')
_BUILT_GIT_DIRTY_RE = re.compile(r"\bkGitDirty\b[^=]*=\s*(true|false)\b")
_BUILT_GIT_DIFF_SHA_RE = re.compile(r'kGitDiffSha256Buf\s*\[\s*\d*\s*\]\s*[^=]*=\s*"([^"]*)"')
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{4,40}$")
_GRAPH_NODE_RE = re.compile(r'^"(0x[0-9a-fA-F]+)" \[label="([^"]+)"')
_GRAPH_EDGE_RE = re.compile(r'^"(0x[0-9a-fA-F]+)" -> "(0x[0-9a-fA-F]+)"')
_HWS_RE = re.compile(r"[ \t\v\f]+")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUM_RE = re.compile(r"(?:\d|\.\d)(?:[eEpP][+-]|'[0-9A-Za-z_]|[0-9A-Za-z_.])*")
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DIR_KW_RE = re.compile(r"^(?:#|%:)(?:[ \t\v\f]|/\*.*?\*/)*([A-Za-z_][A-Za-z0-9_]*)", re.DOTALL)
_DEFINE_NAME_RE = re.compile(
    r"^(?:#|%:)(?:[ \t\v\f]|/\*.*?\*/)*define(?:[ \t\v\f]|/\*.*?\*/)+([A-Za-z_][A-Za-z0-9_]*)",
    re.DOTALL,
)
_LIT_PREFIXES = (
    'u8R"',
    'uR"',
    'UR"',
    'LR"',
    'R"',
    'u8"',
    'u"',
    'U"',
    'L"',
    "u8'",
    "u'",
    "U'",
    "L'",
    '"',
    "'",
)
_PUNC4 = frozenset({"%:%:"})
_PUNC3 = frozenset({"...", "<=>", "<<=", ">>=", "->*", "<<<", ">>>"})
_PUNC2 = frozenset(
    {
        "::",
        ".*",
        "->",
        "++",
        "--",
        "<<",
        ">>",
        "<=",
        ">=",
        "==",
        "!=",
        "&&",
        "||",
        "+=",
        "-=",
        "*=",
        "/=",
        "%=",
        "^=",
        "&=",
        "|=",
        "##",
        "<:",
        ":>",
        "<%",
        "%>",
        "%:",
    }
)
_UNSUPPORTED_GTEST_MACROS = frozenset(
    {
        "TYPED_TEST",
        "TYPED_TEST_P",
        "TYPED_TEST_SUITE",
        "TYPED_TEST_SUITE_P",
        "FRIEND_TEST",
        "INSTANTIATE_TYPED_TEST_SUITE_P",
    }
)
_GTEST_FILTER_PREFIX = "--gtest_filter="


_RUST_BC_MANIFEST = "native/bc/Cargo.toml"
_RUST_BC_STATICLIB = "native/bc/target/release/libhydra3_bc.a"
TPU_CPU_CORE_TESTS = (
    "hydra3_tpu/tests/test_p0_clean_zerorl.py",
    "hydra3_tpu/tests/test_vr2_tpu.py",
    "hydra3_tpu/tests/test_zero_risk_regressions.py",
    "hydra3_tpu/tests/test_tier1_parity.py",
    "hydra3_tpu/tests/test_production_features.py",
)
TPU_CPU_EXT_TESTS = ("hydra3_tpu/tests/test_ext_tpu_parity.py",)
TPU_HOST_TEST_BINS = (
    "test_mahcu_tpu_host",
    "test_ext_mortal_host",
    "test_ext_epsilon_host",
)
_TPU_HOST_TEST_SRCS = frozenset(
    {
        "hydra3_tpu/cpp/test_mahcu_tpu_host.cpp",
        "hydra3_tpu/cpp/test_ext_mortal_host.cpp",
        "hydra3_tpu/cpp/test_ext_epsilon_host.cpp",
    }
)


@dataclass(frozen=True)
class AffectedPlan:
    run_all: bool
    reason: str
    diff_label: str
    changed_files: tuple[str, ...]
    affected_bins: frozenset[str]
    affected_ctests: tuple[str, ...] = ()
    total_ctests: int = 0
    needs_rust_rebuild: bool = False
    affected_script_tests: bool = False
    affected_tpu_tests: tuple[str, ...] = ()
    affected_tpu_host: bool = False
    affected_tpu_host_bins: tuple[str, ...] = ()
    affected_gtest_filters: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dirty_diff_mismatch: bool = False


_TPU_SHARED_CORE_EXT_FILES = frozenset(
    {
        "hydra3_tpu/cpp/mahcu_tpu_nb.cpp",
        "hydra3_tpu/cpp/mahcu_tpu_pool.hpp",
        "hydra3_tpu/cpp/mahcu_tpu_wire.hpp",
        "hydra3_tpu/hydra3_tpu/config.py",
        "hydra3_tpu/hydra3_tpu/eval_tpu.py",
        "hydra3_tpu/hydra3_tpu/kernels/__init__.py",
        "hydra3_tpu/hydra3_tpu/kernels/dispatch.py",
        "hydra3_tpu/hydra3_tpu/model.py",
        "hydra3_tpu/hydra3_tpu/safetensors_io.py",
    }
)
_TPU_SHARED_CORE_EXT_PREFIXES = ("mahcu/include/", "mahcu/src/", "mahcu/assets/")


def _is_tpu_shared_core_ext_file(rel: str) -> bool:
    return rel in _TPU_SHARED_CORE_EXT_FILES or rel.startswith(_TPU_SHARED_CORE_EXT_PREFIXES)


def _is_tpu_ext_file(rel: str) -> bool:
    return (
        rel.startswith(("hydra3_tpu/hydra3_tpu/ext/", "hydra3_tpu/cpp/ext_"))
        or _is_tpu_shared_core_ext_file(rel)
        or rel
        in (
            "hydra3_tpu/scripts/eval_ext_tpu.py",
            "scripts/v72_clearml_eval_log.py",
            *TPU_CPU_EXT_TESTS,
        )
    )


def _run_all_tpu_tests(changed: Sequence[str]) -> tuple[str, ...]:
    if any(_is_tpu_ext_file(rel) for rel in changed):
        return tuple(sorted((*TPU_CPU_CORE_TESTS, *TPU_CPU_EXT_TESTS)))
    return TPU_CPU_CORE_TESTS


def resolve_affected_tpu_host_bins(
    changed: Sequence[str],
    *,
    run_all: bool = False,
) -> tuple[str, ...]:
    """Return the affected subset of C++23 TPU host test binaries for `changed`."""
    if run_all:
        return TPU_HOST_TEST_BINS
    bins: set[str] = set()
    for rel in changed:
        if rel in (
            "hydra3_tpu/cpp/test_mahcu_tpu_host.cpp",
            "hydra3_tpu/cpp/mahcu_tpu_pool.hpp",
            "hydra3_tpu/cpp/mahcu_tpu_wire.hpp",
        ):
            bins.add("test_mahcu_tpu_host")
        elif rel in (
            "hydra3_tpu/cpp/test_ext_mortal_host.cpp",
            "hydra3_tpu/cpp/ext_mortal_tpu.hpp",
        ):
            bins.add("test_ext_mortal_host")
        elif rel in (
            "hydra3_tpu/cpp/test_ext_epsilon_host.cpp",
            "hydra3_tpu/cpp/ext_epsilon_tpu.hpp",
        ):
            bins.add("test_ext_epsilon_host")
        elif rel.startswith(("hydra3_tpu/cpp/", "mahcu/include/", "mahcu/src/", "mahcu/assets/")):
            bins.update(TPU_HOST_TEST_BINS)
    return tuple(b for b in TPU_HOST_TEST_BINS if b in bins)


def resolve_affected_non_ctest(
    changed: Sequence[str],
    *,
    run_all: bool = False,
) -> tuple[bool, tuple[str, ...], bool]:
    """Return `(affected_script_tests, affected_tpu_tests, affected_tpu_host)` for `changed`."""
    if run_all:
        return True, _run_all_tpu_tests(changed), True
    script_hit = any(rel.startswith("scripts/") or rel == "pyproject.toml" for rel in changed)
    tpu_host_hit = bool(resolve_affected_tpu_host_bins(changed))
    tpu_tests: set[str] = set()
    for rel in changed:
        if rel.startswith("hydra3_tpu/tests/") and rel.endswith(".py"):
            tpu_tests.add(rel)
        elif _is_tpu_shared_core_ext_file(rel):
            tpu_tests.update(TPU_CPU_CORE_TESTS)
            tpu_tests.update(TPU_CPU_EXT_TESTS)
        elif rel in _TPU_HOST_TEST_SRCS:
            continue
        elif _is_tpu_ext_file(rel):
            tpu_tests.update(TPU_CPU_EXT_TESTS)
        elif rel.startswith("hydra3_tpu/"):
            tpu_tests.update(TPU_CPU_CORE_TESTS)
    return script_hit, tuple(sorted(tpu_tests)), tpu_host_hit


def is_rust_bc_source(rel: str) -> bool:
    """Return True if repo-relative path is a Rust source or Cargo manifest under native/bc/."""
    if not rel.startswith("native/bc/") or rel.startswith("native/bc/target/"):
        return False
    base = os.path.basename(rel)
    return rel.endswith(".rs") or base in ("Cargo.toml", "Cargo.lock")


def rust_bc_staleness(repo_dir: str, changed: Sequence[str]) -> tuple[bool, str]:
    """Check whether libhydra3_bc.a is missing or older than changed Rust sources/Cargo files."""
    rust_files = [rel for rel in changed if is_rust_bc_source(rel)]
    if not rust_files:
        return False, ""
    manifest = os.path.join(repo_dir, _RUST_BC_MANIFEST)
    if not os.path.isfile(manifest):
        return False, ""
    lib_path = os.path.join(repo_dir, _RUST_BC_STATICLIB)
    if not os.path.isfile(lib_path):
        return True, f"missing {_RUST_BC_STATICLIB} after {rust_files[0]} changed"
    try:
        lib_mtime = os.stat(lib_path).st_mtime_ns
    except OSError:
        return True, f"cannot stat {_RUST_BC_STATICLIB}"
    for rel in rust_files:
        src_path = os.path.join(repo_dir, rel)
        if not os.path.isfile(src_path):
            return True, f"deleted/moved Rust source ({rel}) requires rebuilding libhydra3_bc.a"
        try:
            if os.stat(src_path).st_mtime_ns > lib_mtime:
                return True, f"{rel} is newer than {_RUST_BC_STATICLIB}"
        except OSError:
            return True, f"cannot stat {rel}"
    return False, ""


def rebuild_rust_bc(repo_dir: str) -> int:
    """Rebuild native/bc release static library via Cargo so Ninja relinks fresh FFI symbols."""
    manifest = os.path.join(repo_dir, _RUST_BC_MANIFEST)
    if not os.path.isfile(manifest):
        print(f"ERROR: Rust manifest not found: {manifest}", file=sys.stderr, flush=True)
        return 2
    cmd = ["cargo", "build", "--release", "--manifest-path", manifest]
    print(f"[affected] rebuilding stale Rust archive: {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=repo_dir, check=False).returncode
    if rc == 0:
        lib_path = os.path.join(repo_dir, _RUST_BC_STATICLIB)
        if os.path.isfile(lib_path):
            # Touch mtime so Ninja relinks and staleness checks clear even on no-op Cargo builds.
            os.utime(lib_path, None)
    return rc


def find_repo_root(start_dir: str) -> str:
    p = subprocess.run(
        ["git", "-C", start_dir, "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if p.returncode == 0 and p.stdout.strip():
        return os.path.realpath(p.stdout.strip())
    return os.path.realpath(start_dir)


def _read_build_info_git_state(build_dir: str) -> tuple[str | None, bool, str]:
    """Read `(kGitShaBuf, kGitDirty, kGitDiffSha256Buf)` from `<build_dir>/generated/build_info_gen.cpp`.

    Returns `(None, False, "")` when the generated file is absent, or `("", False, "")` if the
    file exists but cannot be read or parsed (fail-safe signal).
    """
    gen_path = os.path.join(build_dir, "generated", "build_info_gen.cpp")
    if not os.path.isfile(gen_path):
        return None, False, ""
    try:
        with open(gen_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return "", False, ""
    m_sha = _BUILT_GIT_SHA_RE.search(text)
    if m_sha is None:
        return "", False, ""
    m_dirty = _BUILT_GIT_DIRTY_RE.search(text)
    is_dirty = bool(m_dirty and m_dirty.group(1) == "true")
    m_diff = _BUILT_GIT_DIFF_SHA_RE.search(text)
    diff_sha = m_diff.group(1).strip() if m_diff is not None else ""
    return m_sha.group(1).strip(), is_dirty, diff_sha


def _read_built_git_sha(build_dir: str) -> str | None:
    """Read `kGitShaBuf` from `<build_dir>/generated/build_info_gen.cpp` when present.

    Returns `None` when the generated file is absent, the stripped SHA string when parsed,
    or `""` if the file exists but cannot be read or parsed (fail-safe signal).
    """
    return _read_build_info_git_state(build_dir)[0]


def _git_tracked_dirty_diff_sha256(repo_dir: str) -> tuple[bool, str, bool]:
    """Return `(is_tracked_dirty, sha256(git diff HEAD), ok)` matching `gen_build_info.py`."""
    st_p = subprocess.run(
        ["git", "-C", repo_dir, "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        check=False,
    )
    if st_p.returncode != 0:
        return False, "", False
    if not st_p.stdout.strip():
        return False, "", True
    df_p = subprocess.run(
        ["git", "-C", repo_dir, "diff", "HEAD"],
        capture_output=True,
        check=False,
    )
    if df_p.returncode != 0:
        return True, "", False
    return True, hashlib.sha256(df_p.stdout).hexdigest(), True


def _git_rev_parse(repo_dir: str, rev: str) -> str | None:
    p = subprocess.run(
        ["git", "-C", repo_dir, "rev-parse", "--verify", "--quiet", rev],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if p.returncode != 0:
        return None
    out = p.stdout.strip()
    return out or None


def compute_effective_affected_ref(
    repo_dir: str,
    build_dir: str,
    git_ref: str | None = None,
) -> tuple[str | None, bool, str]:
    """Capture pre-build effective ref BEFORE Ninja overwrites `build_info_gen.cpp` to `HEAD`.

    Returns `(effective_ref, force_full, reason)`.
    - Explicit refs pass through unchanged: `(ref, False, "")`.
    - Auto mode (`None` / `""` / `"auto"`): inspects `build_info_gen.cpp`:
      - Lags `HEAD` with `kGitDirty=true`: returns `(None, True, reason)` because reverted or
        discarded dirty edits from an older commit cannot be recovered from `built_full..HEAD`.
      - Lags `HEAD` (clean ancestor): returns `built_full` when worktree is dirty
        (`built_full..WORKTREE`) or `f"{built_full}..HEAD"` when clean.
      - Corrupt / unreachable / non-ancestor SHA: returns `(None, True, reason)`.
      - `built_sha == HEAD` with `kGitDirty=true` while tracked worktree is now clean (reverted
        dirty build): returns `(None, True, reason)`; dirty iterative loops stay fast (`False`).
    """
    ref = (git_ref or "").strip()
    if ref.lower() not in ("", "1", "true", "yes", "auto"):
        return ref, False, ""
    repo_real = os.path.realpath(repo_dir)
    bdir_real = os.path.realpath(build_dir)
    built_sha, built_dirty, _built_diff_sha = _read_build_info_git_state(bdir_real)
    if built_sha is None:
        return None, False, ""
    if not _HEX_SHA_RE.fullmatch(built_sha):
        return (
            None,
            True,
            f"unreadable or invalid built git SHA in build_info_gen.cpp ({built_sha!r})",
        )
    head_full = _git_rev_parse(repo_real, "HEAD")
    if head_full is None:
        return None, True, "git rev-parse HEAD failed while checking built SHA drift"
    built_full = _git_rev_parse(repo_real, f"{built_sha}^{{commit}}")
    if built_full is None:
        return (
            None,
            True,
            f"built git SHA {built_sha} from build_info_gen.cpp is unreachable in repo",
        )
    if built_full == head_full:
        if built_dirty:
            tracked_dirty, _cur_diff_sha, ok = _git_tracked_dirty_diff_sha256(repo_real)
            if not ok:
                return None, True, "git status/diff failed while checking kGitDirty build state"
            if not tracked_dirty:
                return (
                    None,
                    True,
                    (
                        "built binaries recorded kGitDirty=true while tracked worktree is now "
                        "clean (reverted dirty build)"
                    ),
                )
        return None, False, ""

    if built_dirty:
        return (
            None,
            True,
            (
                f"built_info_gen.cpp recorded dirty build at older commit "
                f"{built_full[:8]} != {head_full[:8]} -> running full suite"
            ),
        )

    anc_p = subprocess.run(
        ["git", "-C", repo_real, "merge-base", "--is-ancestor", built_full, "HEAD"],
        capture_output=True,
        check=False,
    )
    if anc_p.returncode != 0:
        return None, True, f"built git SHA {built_full[:12]} is not an ancestor of HEAD"

    st_p = subprocess.run(
        ["git", "-C", repo_real, "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        capture_output=True,
        check=False,
    )
    if st_p.returncode != 0:
        return None, True, "git status failed while checking built SHA drift"
    if _parse_porcelain_z(st_p.stdout):
        return built_full, False, f"built git SHA {built_full[:12]} lags HEAD (dirty worktree)"
    return f"{built_full}..HEAD", False, f"built git SHA {built_full[:12]} lags HEAD"


def _apply_built_sha_drift(
    repo_dir: str,
    build_dir: str,
    changed: list[str],
    diff_label: str,
) -> tuple[list[str], str, str | None, bool]:
    """Union unbuilt `built_sha..HEAD` commits when `build_info_gen.cpp` lags behind `HEAD`."""
    built_sha, built_dirty, built_diff_sha = _read_build_info_git_state(build_dir)
    if built_sha is None:
        return changed, diff_label, None, False
    if not _HEX_SHA_RE.fullmatch(built_sha):
        return (
            changed,
            diff_label,
            f"unreadable or invalid built git SHA in build_info_gen.cpp ({built_sha!r})",
            False,
        )
    head_full = _git_rev_parse(repo_dir, "HEAD")
    if head_full is None:
        return (
            changed,
            diff_label,
            "git rev-parse HEAD failed while checking built SHA drift",
            False,
        )
    built_full = _git_rev_parse(repo_dir, f"{built_sha}^{{commit}}")
    if built_full is None:
        return (
            changed,
            diff_label,
            f"built git SHA {built_sha} from build_info_gen.cpp is unreachable in repo",
            False,
        )
    if built_full == head_full:
        if built_dirty:
            tracked_dirty, cur_diff_sha, ok = _git_tracked_dirty_diff_sha256(repo_dir)
            if not ok:
                return (
                    changed,
                    diff_label,
                    "git status/diff failed while checking kGitDirty build state",
                    False,
                )
            if not tracked_dirty:
                return (
                    changed,
                    diff_label,
                    (
                        "built binaries recorded kGitDirty=true while tracked worktree is now "
                        "clean (reverted dirty build)"
                    ),
                    False,
                )
            dirty_mismatch = (not built_diff_sha) or (cur_diff_sha != built_diff_sha)
            return changed, diff_label, None, dirty_mismatch
        return changed, diff_label, None, False

    if built_dirty:
        return (
            changed,
            diff_label,
            (
                f"built_info_gen.cpp recorded dirty build at older commit "
                f"{built_full[:8]} != {head_full[:8]} -> running full suite"
            ),
            True,
        )

    anc_p = subprocess.run(
        ["git", "-C", repo_dir, "merge-base", "--is-ancestor", built_full, "HEAD"],
        capture_output=True,
        check=False,
    )
    if anc_p.returncode != 0:
        return (
            changed,
            diff_label,
            f"built git SHA {built_full[:12]} is not an ancestor of HEAD",
            False,
        )

    committed, rc_comm = _git_z_paths(
        repo_dir, ["diff", "--no-renames", "--name-only", "-z", f"{built_full}..HEAD"]
    )
    if rc_comm != 0:
        return changed, diff_label, f"git diff {built_full[:12]}..HEAD failed", False

    if diff_label == "working-tree":
        wt_vs_built, rc_wt = _git_z_paths(
            repo_dir, ["diff", "--no-renames", "--name-only", "-z", built_full]
        )
        if rc_wt != 0:
            return changed, diff_label, f"git diff {built_full[:12]} failed", False
        merged = sorted(set(changed) | set(committed) | set(wt_vs_built))
        return merged, f"{built_full}..WORKTREE", None, False

    merged = sorted(set(changed) | set(committed))
    return merged, f"{built_full}..HEAD", None, False


def _git_z_paths(repo_dir: str, args: list[str]) -> tuple[list[str], int]:
    p = subprocess.run(
        ["git", "-C", repo_dir, *args],
        capture_output=True,
        check=False,
    )
    if p.returncode != 0:
        return [], p.returncode
    items = [tok.decode("utf-8", errors="surrogateescape") for tok in p.stdout.split(b"\0") if tok]
    return items, 0


def _parse_porcelain_z(raw: bytes) -> list[str]:
    """Parse `git status --porcelain=v1 -z` into unique repo-relative paths (both rename sides)."""
    tokens = raw.split(b"\0")
    out: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        idx += 1
        if len(tok) < 4:
            continue
        xy = tok[:2]
        path = tok[3:].decode("utf-8", errors="surrogateescape")
        if path:
            out.append(path)
        if (
            (xy[:1] in (b"R", b"C") or xy[1:2] in (b"R", b"C"))
            and idx < len(tokens)
            and tokens[idx]
        ):
            out.append(tokens[idx].decode("utf-8", errors="surrogateescape"))
            idx += 1
    return sorted(set(out))


def detect_changed_files(
    repo_dir: str, base_ref: str | None = None
) -> tuple[list[str], str, str | None]:
    """Return `(changed_files, diff_label, error_reason)` for working tree or explicit git ref."""
    ref = (base_ref or "").strip()
    if ref.lower() in ("", "1", "true", "yes", "auto"):
        p = subprocess.run(
            ["git", "-C", repo_dir, "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            capture_output=True,
            check=False,
        )
        if p.returncode != 0:
            return [], "worktree", "git status failed"
        changed = _parse_porcelain_z(p.stdout)
        if changed:
            return changed, "working-tree", None
        # Clean working tree: inspect the most recent commit (including root commit fallback).
        head_changed, rc = _git_z_paths(
            repo_dir, ["diff", "--no-renames", "--name-only", "-z", "HEAD~1..HEAD"]
        )
        if rc == 0:
            return sorted(set(head_changed)), "HEAD~1..HEAD", None
        root_changed, rc_root = _git_z_paths(
            repo_dir,
            [
                "diff-tree",
                "--root",
                "--no-commit-id",
                "--no-renames",
                "--name-only",
                "-r",
                "-z",
                "HEAD",
            ],
        )
        if rc_root == 0:
            return sorted(set(root_changed)), "HEAD(root)", None
        return [], "HEAD", "HEAD~1 unavailable and git diff-tree HEAD failed"

    if ".." in ref:
        diff_files, rc = _git_z_paths(repo_dir, ["diff", "--no-renames", "--name-only", "-z", ref])
        if rc != 0:
            return [], ref, f"git diff {ref} failed"
        return sorted(set(diff_files)), ref, None

    diff_files, rc = _git_z_paths(repo_dir, ["diff", "--no-renames", "--name-only", "-z", ref])
    if rc != 0:
        return [], ref, f"git diff {ref} failed"
    untracked, _ = _git_z_paths(repo_dir, ["ls-files", "--others", "--exclude-standard", "-z"])
    return sorted(set(diff_files) | set(untracked)), f"{ref}..WORKTREE", None


def parse_ninja_deps(
    deps_text: str, repo_dir: str, build_dir: str
) -> tuple[dict[str, set[str]], set[str]]:
    """Parse `ninja -t deps` into `(repo_rel_to_objs, valid_obj_set)` handling symlinked roots."""
    prefixes = sorted(
        {
            os.path.realpath(repo_dir).rstrip(os.sep) + os.sep,
            os.path.normpath(os.path.abspath(repo_dir)).rstrip(os.sep) + os.sep,
        },
        key=len,
        reverse=True,
    )
    bdir_real = os.path.realpath(build_dir)
    file_to_objs: dict[str, set[str]] = defaultdict(set)
    valid_objs: set[str] = set()
    cur_obj: str | None = None
    for ln in deps_text.splitlines():
        if not ln:
            cur_obj = None
        elif not ln[0].isspace():
            cur_obj = ln.split(":", 1)[0].strip()
            if "(VALID)" in ln:
                valid_objs.add(cur_obj)
        elif cur_obj:
            dep = ln.strip()
            full = (
                os.path.normpath(dep)
                if os.path.isabs(dep)
                else os.path.normpath(os.path.join(bdir_real, dep))
            )
            for pref in prefixes:
                if full.startswith(pref):
                    file_to_objs[full[len(pref) :]].add(cur_obj)
                    break
    return file_to_objs, valid_objs


def parse_ninja_graph(graph_text: str) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Parse `ninja -t graph` DOT output into `(label_to_node_ids, forward_adjacency)`."""
    lbl_to_ids: dict[str, set[str]] = defaultdict(set)
    fwd: dict[str, set[str]] = defaultdict(set)
    for ln in graph_text.splitlines():
        m = _GRAPH_NODE_RE.match(ln)
        if m:
            lbl_to_ids[m.group(2)].add(m.group(1))
            continue
        m = _GRAPH_EDGE_RE.match(ln)
        if m:
            fwd[m.group(1)].add(m.group(2))
    return lbl_to_ids, fwd


def _read_configured_cuda_archs(build_dir: str) -> str:
    cache = os.path.join(build_dir, "CMakeCache.txt")
    try:
        with open(cache, encoding="utf-8", errors="replace") as f:
            for ln in f:
                if ln.startswith("HYDRA3_CUDA_ARCHS:"):
                    return ln.split("=", 1)[1].strip()
    except OSError:
        pass
    return ""


def _is_inactive_arch_file(rel: str, configured_archs: str) -> bool:
    if not configured_archs:
        return False
    arch_tokens = [
        tok.strip().lower() for tok in configured_archs.replace(",", ";").split(";") if tok.strip()
    ]
    has_hopper = any(tok.startswith("90") for tok in arch_tokens)
    has_ampere = any(tok.startswith("80") for tok in arch_tokens)
    if _HOPPER_ARCH_RE.search(rel) and not has_hopper:
        return True
    return bool(_AMPERE_ARCH_RE.search(rel) and not has_ampere)


def _global_trigger_reason(rel: str) -> str | None:
    base = os.path.basename(rel)
    if base in _GLOBAL_TRIGGER_BASENAMES or rel.endswith(".cmake"):
        return f"build config changed ({rel})"
    if rel in _GLOBAL_TRIGGER_FILES:
        return f"test harness changed ({rel})"
    for pref in _GLOBAL_TRIGGER_PREFIXES:
        if rel.startswith(pref):
            return f"global dependency changed ({rel})"
    return None


def _bfs_reachable(seeds: set[str], fwd: dict[str, set[str]]) -> set[str]:
    seen = set(seeds)
    q = deque(seeds)
    while q:
        u = q.popleft()
        for v in fwd.get(u, ()):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return seen


@dataclass(frozen=True)
class _CppToken:
    kind: str
    text: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class _GTestSpan:
    macro: str
    suite: str
    name: str
    header_line: int
    open_brace_line: int
    close_brace_line: int


@dataclass(frozen=True)
class _ParsedGTestFile:
    spans: tuple[_GTestSpan, ...]
    directive_lines: tuple[tuple[int, int], ...]
    defined_macros: frozenset[str]


def _match_line_splice(src: str, pos: int) -> int:
    if pos >= len(src) or src[pos] != "\\":
        return -1
    j = pos + 1
    n = len(src)
    while j < n and src[j] in " \t\v\f":
        j += 1
    if j < n and src[j] == "\n":
        return j + 1
    return -1


def _scan_block_comment(src: str, pos: int, line: int) -> tuple[int, int] | None:
    n = len(src)
    end = src.find("*/", pos + 2)
    limit = end if end != -1 else n
    # Fail safe on line-spliced block-comment terminators (`*\\\n/`).
    search = pos + 2
    while True:
        star = src.find("*\\", search, limit)
        if star == -1:
            break
        sp = _match_line_splice(src, star + 1)
        while sp != -1:
            nxt = _match_line_splice(src, sp)
            if nxt == -1:
                break
            sp = nxt
        if sp != -1 and sp < n and src[sp] == "/":
            return None
        search = star + 1
    if end == -1:
        return None
    return end + 2, line + src.count("\n", pos + 2, end)


def _scan_line_comment(src: str, pos: int, line: int) -> tuple[int, int]:
    n = len(src)
    i = pos + 2
    while i < n:
        nl = src.find("\n", i)
        if nl == -1:
            return n, line
        if src[i:nl].rstrip(" \t\v\f").endswith("\\"):
            line += 1
            i = nl + 1
            continue
        return nl, line
    return n, line


def _scan_raw_string(src: str, pos: int, line: int, lit_pref: str) -> tuple[int, int] | None:
    after_q = pos + len(lit_pref)
    paren = src.find("(", after_q)
    if paren == -1:
        return None
    delim = src[after_q:paren]
    if len(delim) > 16 or any(c in " ()\\\t\v\f\n\r" for c in delim):
        return None
    close_seq = f'){delim}"'
    end_pos = src.find(close_seq, paren + 1)
    if end_pos == -1:
        return None
    end_i = end_pos + len(close_seq)
    m_udl = _IDENT_RE.match(src, end_i)
    if m_udl is not None:
        end_i = m_udl.end()
    return end_i, line + src.count("\n", pos, end_i)


def _scan_directive(src: str, pos: int, line: int) -> tuple[int, int] | None:
    n = len(src)
    i = pos + (2 if src.startswith("%:", pos) else 1)
    while i < n:
        c = src[i]
        if c == "\n":
            break
        if c == "\\":
            sp = _match_line_splice(src, i)
            if sp != -1:
                i = sp
                line += 1
                continue
            i += 1
            continue
        if c == "/" and i + 1 < n:
            nxt = src[i + 1]
            if nxt == "*":
                res = _scan_block_comment(src, i, line)
                if res is None:
                    return None
                i, line = res
                continue
            if nxt == "/":
                i, line = _scan_line_comment(src, i, line)
                break
            if nxt == "\\" and _match_line_splice(src, i + 1) != -1:
                return None
        lit_pref = _match_lit_prefix(src, i)
        if lit_pref is not None:
            if lit_pref.endswith('R"'):
                res = _scan_raw_string(src, i, line, lit_pref)
                if res is None:
                    return None
                i, line = res
                continue
            quote = lit_pref[-1]
            i += len(lit_pref)
            while i < n:
                qc = src[i]
                if qc == "\n":
                    break
                if qc == "\\":
                    sp = _match_line_splice(src, i)
                    if sp != -1:
                        i = sp
                        line += 1
                        continue
                    j = i + 1
                    while j < n:
                        sp2 = _match_line_splice(src, j)
                        if sp2 == -1:
                            break
                        j = sp2
                        line += 1
                    if j >= n or src[j] == "\n":
                        return None
                    i = j + 1
                    continue
                if qc == quote:
                    i += 1
                    break
                i += 1
            continue
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            m_num = _NUM_RE.match(src, i)
            i = m_num.end() if m_num is not None else i + 1
            continue
        if c.isascii() and (c.isalpha() or c == "_"):
            m_id = _IDENT_RE.match(src, i)
            i = m_id.end() if m_id is not None else i + 1
            continue
        i += 1
    return i, line


def _match_lit_prefix(src: str, pos: int) -> str | None:
    if src[pos] not in ('"', "'", "R", "u", "U", "L"):
        return None
    for pref in _LIT_PREFIXES:
        if src.startswith(pref, pos):
            return pref
    return None


def _tokenize_cpp23(src: str) -> list[_CppToken] | None:
    """Lex normalized (LF-only) C++23/CUDA source into tokens; return None on ambiguity."""
    tokens: list[_CppToken] = []
    n = len(src)
    i = 0
    line = 1
    at_line_start = True

    while i < n:
        ch = src[i]
        if ch == "\n":
            j = i + 1
            while j < n and src[j] == "\n":
                j += 1
            line += j - i
            i = j
            at_line_start = True
            continue
        if ch in " \t\v\f":
            m_ws = _HWS_RE.match(src, i)
            i = m_ws.end() if m_ws is not None else i + 1
            continue
        # Fail safe on top-level line splices (`\\\n`) outside directives/comments/literals,
        # which can form tokens across physical lines (e.g. `/\\\n*`, `%\\\n:define`, `TE\\\nST`).
        if ch == "\\" and _match_line_splice(src, i) != -1:
            return None
        if at_line_start and (ch == "#" or src.startswith("%:", i)):
            start_line = line
            res = _scan_directive(src, i, line)
            if res is None:
                return None
            end_i, end_line = res
            tokens.append(_CppToken("DIR", src[i:end_i], start_line, end_line))
            i = end_i
            line = end_line
            at_line_start = False
            continue
        if ch == "/" and i + 1 < n:
            nxt = src[i + 1]
            if nxt == "/":
                i, line = _scan_line_comment(src, i, line)
                continue
            if nxt == "*":
                res = _scan_block_comment(src, i, line)
                if res is None:
                    return None
                new_i, new_line = res
                if new_line > line and not at_line_start:
                    # Multiline `/* ... */` ending on a new line before `#`/`%:` is ambiguous
                    # across preprocessors; fail safe unless nothing preceded `/*` on its line.
                    m_ws = _HWS_RE.match(src, new_i)
                    peek = m_ws.end() if m_ws is not None else new_i
                    if peek < n and (src[peek] == "#" or src.startswith("%:", peek)):
                        return None
                i, line = new_i, new_line
                continue

        lit_pref = _match_lit_prefix(src, i)
        if lit_pref is not None:
            start = i
            start_line = line
            if lit_pref.endswith('R"'):
                res = _scan_raw_string(src, i, line, lit_pref)
                if res is None:
                    return None
                i, line = res
                tokens.append(_CppToken("STR", src[start:i], start_line, line))
                at_line_start = False
                continue
            quote = lit_pref[-1]
            i += len(lit_pref)
            closed = False
            while i < n:
                c = src[i]
                if c == "\\":
                    sp = _match_line_splice(src, i)
                    if sp != -1:
                        i = sp
                        line += 1
                        continue
                    j = i + 1
                    while j < n:
                        sp2 = _match_line_splice(src, j)
                        if sp2 == -1:
                            break
                        j = sp2
                        line += 1
                    if j >= n or src[j] == "\n":
                        return None
                    i = j + 1
                    continue
                if c == "\n":
                    return None
                if c == quote:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return None
            m_udl = _IDENT_RE.match(src, i)
            if m_udl is not None:
                i = m_udl.end()
            kind = "STR" if quote == '"' else "CHAR"
            tokens.append(_CppToken(kind, src[start:i], start_line, line))
            at_line_start = False
            continue

        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            m_num = _NUM_RE.match(src, i)
            end_i = m_num.end() if m_num is not None else i + 1
            tokens.append(_CppToken("NUM", src[i:end_i], line, line))
            i = end_i
            at_line_start = False
            continue

        if ch.isascii() and (ch.isalpha() or ch == "_"):
            m_id = _IDENT_RE.match(src, i)
            end_i = m_id.end() if m_id is not None else i + 1
            tokens.append(_CppToken("IDENT", src[i:end_i], line, line))
            i = end_i
            at_line_start = False
            continue

        if i + 4 <= n and src[i : i + 4] in _PUNC4:
            tokens.append(_CppToken("PUNC", src[i : i + 4], line, line))
            i += 4
        elif i + 3 <= n and src[i : i + 3] in _PUNC3:
            tokens.append(_CppToken("PUNC", src[i : i + 3], line, line))
            i += 3
        elif i + 2 <= n and src[i : i + 2] in _PUNC2:
            tokens.append(_CppToken("PUNC", src[i : i + 2], line, line))
            i += 2
        else:
            kind = "PUNC" if ch.isascii() and not ch.isalnum() else "OTHER"
            tokens.append(_CppToken(kind, ch, line, line))
            i += 1
        at_line_start = False

    return tokens


def is_comment_or_ws_only_cpp_diff(pre_src: str, post_src: str) -> bool:
    """Return True iff pre_src and post_src are C++23 token-equivalent (comments/ws only).

    Conservatively returns False on any preprocessor directive line change, any string/raw-string
    or char literal change, any lexer ambiguity, or shifted `__LINE__` / `source_location`.
    """
    pre_norm = pre_src.replace("\r\n", "\n").replace("\r", "\n")
    post_norm = post_src.replace("\r\n", "\n").replace("\r", "\n")
    if pre_norm == post_norm:
        return True
    pre_toks = _tokenize_cpp23(pre_norm)
    if pre_toks is None:
        return False
    post_toks = _tokenize_cpp23(post_norm)
    if post_toks is None:
        return False
    if len(pre_toks) != len(post_toks):
        return False
    for a, b in zip(pre_toks, post_toks):
        if a.kind != b.kind or a.text != b.text:
            return False
        if (
            a.kind == "IDENT"
            and a.text in ("__LINE__", "source_location")
            and a.start_line != b.start_line
        ):
            return False
    return True


def _parse_gtest_spans(src: str) -> _ParsedGTestFile | None:
    """Parse namespace/top-level brace-balanced TEST/TEST_F/TEST_P spans; fail safe on ambiguity."""
    norm = src.replace("\r\n", "\n").replace("\r", "\n")
    tokens = _tokenize_cpp23(norm)
    if tokens is None:
        return None

    spans: list[_GTestSpan] = []
    directive_lines: list[tuple[int, int]] = []
    defined_macros: set[str] = set()
    pp_if_stack: list[int] = []
    scope_stack: list[str] = []
    ns_brace_indices: set[int] = set()
    active_test: tuple[str, str, str, int, int, int] | None = None

    k = 0
    m = len(tokens)
    while k < m:
        tok = tokens[k]
        if tok.kind == "DIR":
            directive_lines.append((tok.start_line, tok.end_line))
            m_kw = _DIR_KW_RE.match(tok.text)
            kw = m_kw.group(1) if m_kw is not None else ""
            if kw == "define":
                m_def = _DEFINE_NAME_RE.match(tok.text)
                if m_def is not None:
                    defined_macros.add(m_def.group(1))
            elif kw in ("if", "ifdef", "ifndef"):
                pp_if_stack.append(len(scope_stack))
            elif kw in ("else", "elif", "elifdef", "elifndef"):
                if not pp_if_stack or len(scope_stack) != pp_if_stack[-1]:
                    return None
            elif kw == "endif" and (not pp_if_stack or len(scope_stack) != pp_if_stack.pop()):
                return None
            k += 1
            continue

        if tok.kind == "IDENT" and tok.text in _UNSUPPORTED_GTEST_MACROS:
            return None

        in_ns_scope = all(s == "ns" for s in scope_stack)
        if in_ns_scope and tok.kind == "IDENT" and tok.text == "namespace":
            j = k + 1
            while j < m:
                jt = tokens[j]
                if jt.kind == "DIR":
                    j += 1
                    continue
                if jt.kind == "PUNC" and jt.text == "{":
                    ns_brace_indices.add(j)
                    break
                if jt.kind == "PUNC" and jt.text in ("=", ";"):
                    break
                if jt.kind == "IDENT" or (jt.kind == "PUNC" and jt.text == "::"):
                    j += 1
                    continue
                break

        if (
            in_ns_scope
            and active_test is None
            and tok.kind == "IDENT"
            and tok.text in ("TEST", "TEST_F", "TEST_P")
        ):
            if (
                k + 6 < m
                and tokens[k + 1].kind == "PUNC"
                and tokens[k + 1].text == "("
                and tokens[k + 2].kind == "IDENT"
                and tokens[k + 3].kind == "PUNC"
                and tokens[k + 3].text == ","
                and tokens[k + 4].kind == "IDENT"
                and tokens[k + 5].kind == "PUNC"
                and tokens[k + 5].text == ")"
                and tokens[k + 6].kind == "PUNC"
                and tokens[k + 6].text == "{"
            ):
                active_test = (
                    tok.text,
                    tokens[k + 2].text,
                    tokens[k + 4].text,
                    tok.start_line,
                    tokens[k + 6].start_line,
                    len(pp_if_stack),
                )
                scope_stack.append("test")
                k += 7
                continue
            if k + 1 < m and tokens[k + 1].kind == "PUNC" and tokens[k + 1].text == "(":
                return None

        if tok.kind == "PUNC" and tok.text in ("<%", "%>"):
            return None
        if tok.kind == "PUNC" and tok.text == "{":
            scope_stack.append("ns" if k in ns_brace_indices else "other")
        elif tok.kind == "PUNC" and tok.text == "}":
            if not scope_stack:
                return None
            closed_kind = scope_stack.pop()
            if closed_kind == "test":
                if active_test is None:
                    return None
                macro, suite, name, hdr_ln, open_ln, entry_pp = active_test
                if len(pp_if_stack) != entry_pp:
                    return None
                spans.append(_GTestSpan(macro, suite, name, hdr_ln, open_ln, tok.start_line))
                active_test = None
        k += 1

    if scope_stack or pp_if_stack or active_test is not None:
        return None
    if any(name in defined_macros for name in ("TEST", "TEST_F", "TEST_P")):
        return None
    seen_cases: set[tuple[str, str]] = set()
    for sp in spans:
        if sp.suite in defined_macros or sp.name in defined_macros:
            return None
        key = (sp.suite, sp.name)
        if key in seen_cases:
            return None
        seen_cases.add(key)

    return _ParsedGTestFile(
        spans=tuple(spans),
        directive_lines=tuple(directive_lines),
        defined_macros=frozenset(defined_macros),
    )


def _split_git_range(repo_dir: str, ref_spec: str) -> tuple[str | None, str | None]:
    if "..." in ref_spec:
        lhs, rhs = ref_spec.split("...", 1)
        lhs_rev = lhs or "HEAD"
        rhs_rev = rhs or "HEAD"
        p = subprocess.run(
            ["git", "-C", repo_dir, "merge-base", lhs_rev, rhs_rev],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if p.returncode != 0 or not p.stdout.strip():
            return None, None
        return p.stdout.strip(), rhs_rev
    if ".." in ref_spec:
        lhs, rhs = ref_spec.split("..", 1)
        return lhs or "HEAD", rhs or "HEAD"
    return ref_spec, None


def _resolve_diff_endpoints(repo_dir: str, diff_label: str) -> tuple[str | None, str | None]:
    if diff_label == "working-tree":
        return "HEAD", None
    if diff_label == "HEAD(root)":
        return None, None
    if diff_label.endswith("..WORKTREE"):
        pre_rev = diff_label[: -len("..WORKTREE")]
        return (pre_rev or None), None
    if ".." in diff_label:
        return _split_git_range(repo_dir, diff_label)
    return None, None


def _git_show_text(repo_dir: str, rev: str, rel_path: str) -> str | None:
    p = subprocess.run(
        ["git", "-C", repo_dir, "show", f"{rev}:{rel_path}"],
        capture_output=True,
        check=False,
    )
    if p.returncode != 0:
        return None
    try:
        return p.stdout.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _read_diff_pair(
    repo_dir: str,
    rel_path: str,
    pre_rev: str,
    post_rev: str | None = None,
) -> tuple[str, str] | None:
    pre_src = _git_show_text(repo_dir, pre_rev, rel_path)
    if pre_src is None:
        return None
    if post_rev is None:
        abs_p = os.path.join(repo_dir, rel_path)
        if not os.path.isfile(abs_p):
            return None
        try:
            with open(abs_p, encoding="utf-8") as f:
                post_src = f.read()
        except (OSError, UnicodeDecodeError):
            return None
    else:
        post_src = _git_show_text(repo_dir, post_rev, rel_path)
        if post_src is None:
            return None
    return pre_src, post_src


def _is_comment_only_changed_file(
    repo_dir: str,
    rel_path: str,
    pre_rev: str | None,
    post_rev: str | None,
) -> bool:
    if pre_rev is None or not rel_path.endswith(_CPP_CUDA_EXTS):
        return False
    pair = _read_diff_pair(repo_dir, rel_path, pre_rev, post_rev)
    if pair is None:
        return False
    return is_comment_or_ws_only_cpp_diff(pair[0], pair[1])


def _is_gtest_source(rel: str) -> bool:
    return rel.startswith("hydra3_cpp/tests/gtest_") and rel.endswith((".cu", ".cpp"))


def _find_containing_span(spans: Sequence[_GTestSpan], start: int, count: int) -> _GTestSpan | None:
    if count == 0:
        for sp in spans:
            if sp.open_brace_line <= start < sp.close_brace_line:
                return sp
        return None
    end = start + count - 1
    for sp in spans:
        if sp.open_brace_line < start and end < sp.close_brace_line:
            return sp
    return None


def _hunk_overlaps_directive(
    directive_lines: Sequence[tuple[int, int]], start: int, count: int
) -> bool:
    if count == 0:
        return any(d_start <= start < d_end for d_start, d_end in directive_lines)
    end = start + count - 1
    return any(not (end < d_start or start > d_end) for d_start, d_end in directive_lines)


def narrow_gtest_cases_for_diff(
    repo_dir: str,
    rel_path: str,
    git_ref: str = "HEAD",
    *,
    post_ref: str | None = None,
) -> tuple[str, ...] | None:
    """Return sorted affected `Suite.Name` cases iff every diff hunk lies strictly inside TEST bodies.

    Returns None (fail-safe to full binary) whenever any hunk touches outside a TEST/TEST_F body,
    touches a preprocessor directive even inside a test, adds/removes/renames a test header,
    modifies a parameterized TEST_P body (whose runtime name carries an instantiation prefix),
    or hits any git/parse ambiguity.
    """
    if post_ref is None and ".." in git_ref:
        pre_rev, eff_post_rev = _split_git_range(repo_dir, git_ref)
        if pre_rev is None:
            return None
    else:
        pre_rev = git_ref
        eff_post_rev = post_ref

    pair = _read_diff_pair(repo_dir, rel_path, pre_rev, eff_post_rev)
    if pair is None:
        return None
    pre_src, post_src = pair

    diff_cmd = [
        "git",
        "-C",
        repo_dir,
        "diff",
        "-U0",
        "--no-ext-diff",
        "--no-color",
        "--no-renames",
        pre_rev,
    ]
    if eff_post_rev is not None:
        diff_cmd.append(eff_post_rev)
    diff_cmd.extend(["--", rel_path])
    p = subprocess.run(
        diff_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if p.returncode != 0:
        return None

    hunks: list[tuple[int, int, int, int]] = []
    for ln in p.stdout.splitlines():
        if ln.startswith("Binary files "):
            return None
        m = _HUNK_RE.match(ln)
        if m is not None:
            old_start = int(m.group(1))
            old_count = 1 if m.group(2) is None else int(m.group(2))
            new_start = int(m.group(3))
            new_count = 1 if m.group(4) is None else int(m.group(4))
            hunks.append((old_start, old_count, new_start, new_count))

    if not hunks:
        if pre_src.replace("\r\n", "\n").replace("\r", "\n") == post_src.replace(
            "\r\n", "\n"
        ).replace("\r", "\n"):
            return ()
        return None

    pre_parsed = _parse_gtest_spans(pre_src)
    post_parsed = _parse_gtest_spans(post_src)
    if pre_parsed is None or post_parsed is None or not pre_parsed.spans:
        return None

    pre_keys = [(sp.macro, sp.suite, sp.name) for sp in pre_parsed.spans]
    post_keys = [(sp.macro, sp.suite, sp.name) for sp in post_parsed.spans]
    if pre_keys != post_keys:
        return None

    hit_cases: set[str] = set()
    for old_start, old_count, new_start, new_count in hunks:
        pre_sp = _find_containing_span(pre_parsed.spans, old_start, old_count)
        post_sp = _find_containing_span(post_parsed.spans, new_start, new_count)
        if pre_sp is None or post_sp is None:
            return None
        if (pre_sp.macro, pre_sp.suite, pre_sp.name) != (
            post_sp.macro,
            post_sp.suite,
            post_sp.name,
        ):
            return None
        # TEST_P runtime names carry instantiation/index prefixes (`Inst/Suite.Name/0`), so
        # passing literal `Suite.Name` to `--gtest_filter` would risk a false negative.
        if pre_sp.macro == "TEST_P":
            return None
        if _hunk_overlaps_directive(
            pre_parsed.directive_lines, old_start, old_count
        ) or _hunk_overlaps_directive(post_parsed.directive_lines, new_start, new_count):
            return None
        hit_cases.add(f"{pre_sp.suite}.{pre_sp.name}")

    return tuple(sorted(hit_cases))


def _extract_gtest_filter(cmd: Sequence[str]) -> str | None:
    for arg in cmd[1:]:
        if arg.startswith(_GTEST_FILTER_PREFIX):
            return arg[len(_GTEST_FILTER_PREFIX) :]
    return None


def _gtest_pattern_matches(pattern: str, case_name: str) -> bool:
    parts = []
    for ch in pattern:
        if ch == "*":
            parts.append(".*")
        elif ch == "?":
            parts.append(".")
        else:
            parts.append(re.escape(ch))
    return re.fullmatch("".join(parts), case_name) is not None


def _gtest_filter_matches(filter_expr: str, case_name: str) -> bool:
    if "-" in filter_expr:
        pos_raw, neg_raw = filter_expr.split("-", 1)
    else:
        pos_raw, neg_raw = filter_expr, ""
    pos_pats = [p for p in pos_raw.split(":") if p] if pos_raw else ["*"]
    neg_pats = [p for p in neg_raw.split(":") if p] if neg_raw else []
    if not any(_gtest_pattern_matches(pat, case_name) for pat in pos_pats):
        return False
    return not any(_gtest_pattern_matches(pat, case_name) for pat in neg_pats)


def resolve_affected_binaries(
    repo_dir: str,
    build_dir: str,
    target_bins: Sequence[str],
    base_ref: str | None = None,
    *,
    auto_rebuild_rust: bool | None = None,
    allow_comment_only_skip: bool | None = None,
) -> AffectedPlan:
    """Resolve the exact subset of `target_bins` (build_dir-relative) affected by git diff."""
    repo_real = os.path.realpath(repo_dir)
    repo_abs = os.path.normpath(os.path.abspath(repo_dir))
    bdir_real = os.path.realpath(build_dir)
    changed, diff_label, err = detect_changed_files(repo_real, base_ref)
    orig_worktree_changed: frozenset[str] = frozenset()
    dirty_diff_mismatch = False
    is_auto_ref = (base_ref or "").strip().lower() in ("", "1", "true", "yes", "auto")
    if not err and is_auto_ref and diff_label in ("working-tree", "HEAD~1..HEAD", "HEAD(root)"):
        if diff_label == "working-tree":
            orig_worktree_changed = frozenset(changed)
        changed, diff_label, err, dirty_diff_mismatch = _apply_built_sha_drift(
            repo_real, bdir_real, changed, diff_label
        )
    if err:
        return AffectedPlan(
            True,
            err,
            diff_label,
            tuple(changed),
            frozenset(target_bins),
            affected_script_tests=True,
            affected_tpu_tests=_run_all_tpu_tests(changed),
            affected_tpu_host=True,
            affected_tpu_host_bins=TPU_HOST_TEST_BINS,
            dirty_diff_mismatch=dirty_diff_mismatch,
        )
    if not changed:
        return AffectedPlan(
            False,
            "no changed files",
            diff_label,
            (),
            frozenset(),
            dirty_diff_mismatch=dirty_diff_mismatch,
        )

    for rel in changed:
        trig = _global_trigger_reason(rel)
        if trig:
            return AffectedPlan(
                True,
                trig,
                diff_label,
                tuple(changed),
                frozenset(target_bins),
                affected_script_tests=True,
                affected_tpu_tests=_run_all_tpu_tests(changed),
                affected_tpu_host=True,
                affected_tpu_host_bins=TPU_HOST_TEST_BINS,
                dirty_diff_mismatch=dirty_diff_mismatch,
            )

    pre_rev, post_rev = _resolve_diff_endpoints(repo_real, diff_label)
    eff_allow_comment_skip = (
        allow_comment_only_skip
        if allow_comment_only_skip is not None
        else (os.environ.get("HYDRA3_AFFECTED_NO_COMMENT_SKIP", "").strip() != "1")
    ) and (not dirty_diff_mismatch)
    semantic_changed: list[str] = []
    comment_only_files: list[str] = []
    for rel in changed:
        is_cmt_only = eff_allow_comment_skip and _is_comment_only_changed_file(
            repo_real, rel, pre_rev, post_rev
        )
        if (
            is_cmt_only
            and rel in orig_worktree_changed
            and pre_rev is not None
            and pre_rev != "HEAD"
        ):
            is_cmt_only = _is_comment_only_changed_file(repo_real, rel, "HEAD", None)
        if is_cmt_only:
            comment_only_files.append(rel)
        else:
            semantic_changed.append(rel)

    if not semantic_changed:
        reason = (
            f"0 C++/CUDA binaries affected "
            f"({len(comment_only_files)} comment/ws-only C++/CUDA edit(s) skipped)"
        )
        return AffectedPlan(False, reason, diff_label, tuple(changed), frozenset())

    script_hit, tpu_tests, tpu_host_hit = resolve_affected_non_ctest(semantic_changed)
    tpu_host_bins = resolve_affected_tpu_host_bins(semantic_changed)

    rust_stale, rust_stale_reason = rust_bc_staleness(repo_real, semantic_changed)
    needs_rust_rebuild = rust_stale
    if rust_stale:
        should_rebuild = (
            auto_rebuild_rust
            if auto_rebuild_rust is not None
            else (
                "--build" in sys.argv
                and os.environ.get("HYDRA3_AUTO_REBUILD_RUST", "1").lower()
                not in ("0", "false", "no", "off")
            )
        )
        if should_rebuild:
            rc_cargo = rebuild_rust_bc(repo_real)
            if rc_cargo != 0:
                print(
                    f"ERROR: cargo build failed (exit={rc_cargo}) while refreshing stale "
                    f"libhydra3_bc.a ({rust_stale_reason})",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(rc_cargo)
            needs_rust_rebuild = False
        else:
            print(
                f"WARNING: [affected] {rust_stale_reason}; run with --build or "
                "`pixi run build-bc` first so C++ targets do not link stale Rust code.",
                file=sys.stderr,
                flush=True,
            )

    if not os.path.isfile(os.path.join(bdir_real, "build.ninja")):
        return AffectedPlan(
            True,
            "build.ninja missing",
            diff_label,
            tuple(changed),
            frozenset(target_bins),
            affected_script_tests=True,
            affected_tpu_tests=_run_all_tpu_tests(changed),
            affected_tpu_host=True,
            affected_tpu_host_bins=TPU_HOST_TEST_BINS,
        )

    deps_p = subprocess.run(
        ["ninja", "-C", bdir_real, "-t", "deps"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if deps_p.returncode != 0:
        return AffectedPlan(
            True,
            "ninja -t deps failed",
            diff_label,
            tuple(changed),
            frozenset(target_bins),
            affected_script_tests=True,
            affected_tpu_tests=_run_all_tpu_tests(changed),
            affected_tpu_host=True,
            affected_tpu_host_bins=TPU_HOST_TEST_BINS,
        )

    uniq_bins = sorted(set(target_bins))
    graph_cmd = ["ninja", "-C", bdir_real, "-t", "graph", *uniq_bins]
    graph_p = subprocess.run(
        graph_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if graph_p.returncode != 0:
        return AffectedPlan(
            True,
            "ninja -t graph failed",
            diff_label,
            tuple(changed),
            frozenset(target_bins),
            affected_script_tests=True,
            affected_tpu_tests=_run_all_tpu_tests(changed),
            affected_tpu_host=True,
            affected_tpu_host_bins=TPU_HOST_TEST_BINS,
        )

    file_to_objs, valid_objs = parse_ninja_deps(deps_p.stdout, repo_dir, bdir_real)
    lbl_to_ids, fwd = parse_ninja_graph(graph_p.stdout)
    configured_archs = _read_configured_cuda_archs(bdir_real)

    # Soundness guard for partial/fresh builds: if any header changed semantically, every target
    # binary and every compiled `.o` node in the graph must have valid `.ninja_deps`; otherwise
    # an unbuilt target that includes the edited header would be missed.
    header_changed = any(
        rel.startswith(("hydra3_cpp/", "mahcu/")) and rel.endswith(_HEADER_EXTS)
        for rel in semantic_changed
    )
    if header_changed:
        missing_bin = next(
            (b for b in uniq_bins if not os.path.isfile(os.path.join(bdir_real, b))), None
        )
        if missing_bin is not None:
            return AffectedPlan(
                True,
                f"header changed with unbuilt target ({missing_bin})",
                diff_label,
                tuple(changed),
                frozenset(uniq_bins),
                affected_script_tests=True,
                affected_tpu_tests=_run_all_tpu_tests(changed),
                affected_tpu_host=True,
                affected_tpu_host_bins=TPU_HOST_TEST_BINS,
            )
        graph_objs = [lbl for lbl in lbl_to_ids if lbl.endswith(".o")]
        unindexed_obj = next((o for o in graph_objs if o not in valid_objs), None)
        if unindexed_obj is not None:
            return AffectedPlan(
                True,
                f"header changed with incomplete .ninja_deps ({unindexed_obj})",
                diff_label,
                tuple(changed),
                frozenset(uniq_bins),
                affected_script_tests=True,
                affected_tpu_tests=_run_all_tpu_tests(changed),
                affected_tpu_host=True,
                affected_tpu_host_bins=TPU_HOST_TEST_BINS,
            )

    rust_lib_ids = {
        nid for lbl, nids in lbl_to_ids.items() if "libhydra3_bc.a" in lbl for nid in nids
    }

    seed_ids: set[str] = set()
    full_bins: set[str] = set()
    narrow_cases_by_bin: dict[str, set[str]] = defaultdict(set)
    for rel in semantic_changed:
        if rel.startswith("native/bc/"):
            if rel.startswith("native/bc/target/"):
                continue
            if rust_lib_ids:
                seed_ids.update(rust_lib_ids)
                rust_reach = _bfs_reachable(rust_lib_ids, fwd)
                full_bins.update(
                    b for b in uniq_bins if any(nid in rust_reach for nid in lbl_to_ids.get(b, ()))
                )
            else:
                return AffectedPlan(
                    True,
                    f"Rust static lib node absent from graph ({rel})",
                    diff_label,
                    tuple(changed),
                    frozenset(uniq_bins),
                    needs_rust_rebuild=needs_rust_rebuild,
                    affected_script_tests=True,
                    affected_tpu_tests=_run_all_tpu_tests(changed),
                    affected_tpu_host=True,
                    affected_tpu_host_bins=TPU_HOST_TEST_BINS,
                )
            continue

        matched_ids: set[str] = set()
        for obj in file_to_objs.get(rel, ()):
            matched_ids.update(lbl_to_ids.get(obj, ()))
        for cand_lbl in (os.path.join(repo_real, rel), os.path.join(repo_abs, rel), rel):
            matched_ids.update(lbl_to_ids.get(cand_lbl, ()))

        if matched_ids:
            seed_ids.update(matched_ids)
            rel_reach = _bfs_reachable(matched_ids, fwd)
            rel_bins = {
                b for b in uniq_bins if any(nid in rel_reach for nid in lbl_to_ids.get(b, ()))
            }
            narrowed_cases: tuple[str, ...] | None = None
            if (
                _is_gtest_source(rel)
                and pre_rev is not None
                and len(rel_bins) == 1
                and len(file_to_objs.get(rel, ())) <= 1
            ):
                narrowed_cases = narrow_gtest_cases_for_diff(
                    repo_real, rel, pre_rev, post_ref=post_rev
                )
            if narrowed_cases:
                for b in rel_bins:
                    narrow_cases_by_bin[b].update(narrowed_cases)
            else:
                full_bins.update(rel_bins)
            continue

        # Soundness guard: if an edited C++/CUDA file under hydra3_cpp/ or mahcu/ is absent
        # from both .ninja_deps and build.ninja, fail safe unless it is an existing inactive-arch TU.
        if rel.startswith(("hydra3_cpp/", "mahcu/")) and rel.endswith(_CPP_CUDA_EXTS):
            abs_p = os.path.join(repo_real, rel)
            if os.path.exists(abs_p) and _is_inactive_arch_file(rel, configured_archs):
                continue
            return AffectedPlan(
                True,
                f"unindexed C++/CUDA file ({rel})",
                diff_label,
                tuple(changed),
                frozenset(uniq_bins),
                affected_script_tests=True,
                affected_tpu_tests=_run_all_tpu_tests(changed),
                affected_tpu_host=True,
                affected_tpu_host_bins=TPU_HOST_TEST_BINS,
            )

    if not seed_ids:
        non_cpp_notes: list[str] = []
        if script_hit:
            non_cpp_notes.append("script tests")
        if tpu_tests:
            non_cpp_notes.append(f"{len(tpu_tests)} TPU Python test(s)")
        if tpu_host_bins:
            non_cpp_notes.append(", ".join(tpu_host_bins))
        reason = (
            f"0 C++/CUDA binaries affected; affected non-CTest: {', '.join(non_cpp_notes)}"
            if non_cpp_notes
            else "no C++/CUDA binaries affected"
        )
        if comment_only_files:
            reason += f"; {len(comment_only_files)} comment/ws-only C++/CUDA edit(s) skipped"
        return AffectedPlan(
            False,
            reason,
            diff_label,
            tuple(changed),
            frozenset(),
            needs_rust_rebuild=needs_rust_rebuild,
            affected_script_tests=script_hit,
            affected_tpu_tests=tpu_tests,
            affected_tpu_host=tpu_host_hit,
            affected_tpu_host_bins=tpu_host_bins,
            dirty_diff_mismatch=dirty_diff_mismatch,
        )

    reachable = _bfs_reachable(seed_ids, fwd)
    hit_bins = frozenset(
        b for b in uniq_bins if any(nid in reachable for nid in lbl_to_ids.get(b, ()))
    )
    affected_gtest_filters: dict[str, tuple[str, ...]] = {
        b: tuple(sorted(cases))
        for b, cases in sorted(narrow_cases_by_bin.items())
        if b in hit_bins and b not in full_bins and cases
    }
    reason = f"{len(hit_bins)}/{len(uniq_bins)} binaries affected"
    if affected_gtest_filters:
        total_cases = sum(len(v) for v in affected_gtest_filters.values())
        reason += (
            f" (sub-file narrowed: {total_cases} case(s) across "
            f"{len(affected_gtest_filters)} bin(s))"
        )
    if comment_only_files:
        reason += f" ({len(comment_only_files)} comment/ws-only skipped)"
    if needs_rust_rebuild:
        reason += " (WARNING: libhydra3_bc.a stale; run pixi run build-bc)"
    return AffectedPlan(
        False,
        reason,
        diff_label,
        tuple(changed),
        hit_bins,
        needs_rust_rebuild=needs_rust_rebuild,
        affected_script_tests=script_hit,
        affected_tpu_tests=tpu_tests,
        affected_tpu_host=tpu_host_hit,
        affected_tpu_host_bins=tpu_host_bins,
        affected_gtest_filters=affected_gtest_filters,
        dirty_diff_mismatch=dirty_diff_mismatch,
    )


def _extract_ctest_bin(cmd: Sequence[str], bdir_real: str) -> str | None:
    if not cmd:
        return None
    pref = bdir_real.rstrip(os.sep) + os.sep
    exe = os.path.realpath(cmd[0]) if os.path.isabs(cmd[0]) else cmd[0]
    if exe.startswith(pref):
        return exe[len(pref) :]
    if "python" in os.path.basename(cmd[0]).lower():
        for arg in cmd[1:]:
            if os.path.isabs(arg):
                cand = os.path.realpath(arg)
                if cand.startswith(pref):
                    return cand[len(pref) :]
    return None


def _extract_unbuilt_ctest_bin(
    test_entry: Mapping[str, object],
    bdir_real: str,
    ninja_text: str | None,
) -> str | None:
    """Resolve an unbuilt add_test(NAME target COMMAND target) whose JSON omits `command`."""
    if not ninja_text:
        return None
    name = str(test_entry.get("name", ""))
    if not name or "/" in name or "\\" in name:
        return None
    props = test_entry.get("properties")
    if isinstance(props, list):
        for prop in props:
            if isinstance(prop, Mapping) and prop.get("name") == "WORKING_DIRECTORY":
                val = prop.get("value")
                if isinstance(val, str) and val:
                    wd = os.path.realpath(val)
                    pref = bdir_real.rstrip(os.sep) + os.sep
                    if wd == bdir_real or wd.startswith(pref):
                        cand = os.path.relpath(os.path.join(wd, name), bdir_real).replace("\\", "/")
                        if f"\nbuild {cand}:" in ninja_text or ninja_text.startswith(
                            f"build {cand}:"
                        ):
                            return cand
                break
    # Fallback for read-only CTest shadow dirs whose WORKING_DIRECTORY points outside bdir_real.
    m = re.search(
        rf"^build ([^\s:]+/{re.escape(name)}):\s+(?!phony\b)",
        ninja_text,
        re.MULTILINE,
    )
    return m.group(1) if m else None


def _fallback_all_tpu_tests(
    repo_real: str, bdir_real: str, base_ref: str | None
) -> tuple[str, ...]:
    """Return conservative TPU Python test scope (preserving ext triggers) on CTest fallback."""
    try:
        changed, diff_label, err = detect_changed_files(repo_real, base_ref)
        is_auto_ref = (base_ref or "").strip().lower() in ("", "1", "true", "yes", "auto")
        if not err and is_auto_ref and diff_label in ("working-tree", "HEAD~1..HEAD", "HEAD(root)"):
            changed, _, err, _ = _apply_built_sha_drift(repo_real, bdir_real, changed, diff_label)
    except (OSError, TypeError):
        return tuple(sorted((*TPU_CPU_CORE_TESTS, *TPU_CPU_EXT_TESTS)))
    if err:
        return tuple(sorted((*TPU_CPU_CORE_TESTS, *TPU_CPU_EXT_TESTS)))
    return _run_all_tpu_tests(changed)


def resolve_affected_ctests(
    repo_dir: str,
    build_dir: str,
    base_ref: str | None = None,
    *,
    auto_rebuild_rust: bool | None = None,
    allow_comment_only_skip: bool | None = None,
) -> AffectedPlan:
    """Resolve the exact subset of CTests affected by git diff using Ninja deps + CTest JSON."""
    repo_real = os.path.realpath(repo_dir)
    bdir_real = os.path.realpath(build_dir)
    p = subprocess.run(
        ["ctest", "--show-only=json-v1"],
        cwd=bdir_real,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if p.returncode != 0:
        return AffectedPlan(
            True,
            "ctest metadata query failed",
            base_ref or "auto",
            (),
            frozenset(),
            affected_script_tests=True,
            affected_tpu_tests=_fallback_all_tpu_tests(repo_real, bdir_real, base_ref),
            affected_tpu_host=True,
            affected_tpu_host_bins=TPU_HOST_TEST_BINS,
        )
    try:
        tests = json.loads(p.stdout).get("tests", [])
    except json.JSONDecodeError:
        return AffectedPlan(
            True,
            "ctest JSON parse failed",
            base_ref or "auto",
            (),
            frozenset(),
            affected_script_tests=True,
            affected_tpu_tests=_fallback_all_tpu_tests(repo_real, bdir_real, base_ref),
            affected_tpu_host=True,
            affected_tpu_host_bins=TPU_HOST_TEST_BINS,
        )

    bin_to_tests: dict[str, list[tuple[str, str | None]]] = defaultdict(list)
    zero_spill_tests: list[str] = []
    hygiene_tests: list[str] = []
    other_tests: list[str] = []
    ninja_text: str | None = None
    ninja_loaded = False

    for t in tests:
        name = str(t.get("name", ""))
        cmd = t.get("command") or []
        if not name:
            continue
        if name.endswith("_NOT_BUILT"):
            return AffectedPlan(
                True,
                f"unbuilt PRE_TEST target ({name})",
                base_ref or "auto",
                (),
                frozenset(),
                (),
                len(tests),
                affected_script_tests=True,
                affected_tpu_tests=_fallback_all_tpu_tests(repo_real, bdir_real, base_ref),
                affected_tpu_host=True,
                affected_tpu_host_bins=TPU_HOST_TEST_BINS,
            )
        if name.endswith("_zero_spill"):
            zero_spill_tests.append(name)
        rel_bin = _extract_ctest_bin(cmd, bdir_real)
        if not rel_bin and not cmd:
            if not ninja_loaded:
                ninja_loaded = True
                ninja_path = os.path.join(bdir_real, "build.ninja")
                if os.path.isfile(ninja_path):
                    try:
                        with open(ninja_path, encoding="utf-8", errors="replace") as nf:
                            ninja_text = nf.read()
                    except OSError:
                        ninja_text = None
            rel_bin = _extract_unbuilt_ctest_bin(t, bdir_real, ninja_text)
        if rel_bin:
            bin_to_tests[rel_bin].append((name, _extract_gtest_filter(cmd)))
        elif name == "hydra3_code_hygiene":
            hygiene_tests.append(name)
        else:
            other_tests.append(name)

    bin_plan = resolve_affected_binaries(
        repo_real,
        bdir_real,
        sorted(bin_to_tests),
        base_ref,
        auto_rebuild_rust=auto_rebuild_rust,
        allow_comment_only_skip=allow_comment_only_skip,
    )
    if bin_plan.run_all:
        return AffectedPlan(
            True,
            bin_plan.reason,
            bin_plan.diff_label,
            bin_plan.changed_files,
            bin_plan.affected_bins,
            (),
            len(tests),
            needs_rust_rebuild=bin_plan.needs_rust_rebuild,
            affected_script_tests=True,
            affected_tpu_tests=bin_plan.affected_tpu_tests or TPU_CPU_CORE_TESTS,
            affected_tpu_host=True,
            affected_tpu_host_bins=bin_plan.affected_tpu_host_bins or TPU_HOST_TEST_BINS,
            dirty_diff_mismatch=bin_plan.dirty_diff_mismatch,
        )

    selected: set[str] = set()
    effective_gtest_filters = dict(bin_plan.affected_gtest_filters)
    for b in bin_plan.affected_bins:
        entries = bin_to_tests.get(b, ())
        narrow_cases = effective_gtest_filters.get(b)
        if narrow_cases:
            filtered_entries: list[tuple[str, str]] = []
            for tname, gtest_flt in entries:
                if gtest_flt is None:
                    selected.add(tname)
                else:
                    filtered_entries.append((tname, gtest_flt))
            if filtered_entries:
                all_cases_matched = all(
                    any(_gtest_filter_matches(gtest_flt, case) for _, gtest_flt in filtered_entries)
                    for case in narrow_cases
                )
                if all_cases_matched:
                    selected.update(
                        tname
                        for tname, gtest_flt in filtered_entries
                        if any(_gtest_filter_matches(gtest_flt, case) for case in narrow_cases)
                    )
                else:
                    selected.update(tname for tname, _ in entries)
                    effective_gtest_filters.pop(b, None)
        else:
            selected.update(tname for tname, _ in entries)

    changed = bin_plan.changed_files
    if any(rel == "scripts/check_zero_spill.py" for rel in changed):
        selected.update(zero_spill_tests)
    if any(rel in _HYGIENE_TRIGGER_FILES or rel.endswith(_CODE_EXTS) for rel in changed):
        selected.update(hygiene_tests)
    # Fail-safe: never drop unrecognized non-binary CTests when any file changed.
    if changed and other_tests:
        selected.update(other_tests)

    ordered = tuple(sorted(selected))
    reason = f"{len(ordered)}/{len(tests)} CTests affected ({bin_plan.reason})"
    return AffectedPlan(
        False,
        reason,
        bin_plan.diff_label,
        changed,
        bin_plan.affected_bins,
        ordered,
        len(tests),
        needs_rust_rebuild=bin_plan.needs_rust_rebuild,
        affected_script_tests=bin_plan.affected_script_tests,
        affected_tpu_tests=bin_plan.affected_tpu_tests,
        affected_tpu_host=bin_plan.affected_tpu_host,
        affected_tpu_host_bins=bin_plan.affected_tpu_host_bins,
        affected_gtest_filters=effective_gtest_filters,
        dirty_diff_mismatch=bin_plan.dirty_diff_mismatch,
    )


def build_ctest_regex(test_names: Sequence[str]) -> str:
    """Build an exact anchored CTest `-R` regex compatible with kwsys::RegularExpression."""
    return "^(" + "|".join(re.escape(name) for name in test_names) + ")$"


def _cli_main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Inspect affected CTests, GPU binaries, and TPU/script suites for a git diff."
    )
    ap.add_argument(
        "--build-dir",
        default="build/hydra3",
        help="CMake/Ninja build directory (default: build/hydra3)",
    )
    ap.add_argument(
        "--ref",
        default=None,
        help="Git ref or range (default: uncommitted working tree or HEAD~1..HEAD)",
    )
    ap.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Explicit repo-relative file paths for dry-run non-CTest TPU/script resolution",
    )
    args = ap.parse_args(argv)
    repo = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
    if args.files is not None:
        script_hit, tpu_tests, tpu_host_hit = resolve_affected_non_ctest(args.files)
        host_bins = resolve_affected_tpu_host_bins(args.files)
        print(
            json.dumps(
                {
                    "changed_files": list(args.files),
                    "affected_script_tests": script_hit,
                    "affected_tpu_tests": list(tpu_tests),
                    "affected_tpu_host": tpu_host_hit,
                    "affected_tpu_host_bins": list(host_bins),
                },
                indent=2,
            )
        )
        return 0
    bdir = args.build_dir if os.path.isabs(args.build_dir) else os.path.join(repo, args.build_dir)
    plan = resolve_affected_ctests(repo, bdir, args.ref, auto_rebuild_rust=False)
    print(
        json.dumps(
            {
                "run_all": plan.run_all,
                "reason": plan.reason,
                "diff_label": plan.diff_label,
                "changed_files": list(plan.changed_files),
                "affected_bins": sorted(plan.affected_bins),
                "affected_gtest_filters": {
                    k: list(v) for k, v in sorted(plan.affected_gtest_filters.items())
                },
                "affected_ctests_count": len(plan.affected_ctests),
                "total_ctests": plan.total_ctests,
                "affected_script_tests": plan.affected_script_tests,
                "affected_tpu_tests": list(plan.affected_tpu_tests),
                "affected_tpu_host": plan.affected_tpu_host,
                "affected_tpu_host_bins": list(plan.affected_tpu_host_bins),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
