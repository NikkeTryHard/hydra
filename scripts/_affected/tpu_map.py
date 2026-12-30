"""TPU test scope mapping, Rust BC staleness checks, repo root discovery, and AffectedPlan."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import _affected as _pkg

_DEFAULT_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PY_FROM_IMPORT_RE = re.compile(
    r"^[ \t]*from[ \t]+(\.*(?:[A-Za-z0-9_.]+)?)[ \t]+import[ \t]+(?:\(([^)]*)\)|([^\n#;]+))",
    re.MULTILINE,
)
_PY_IMPORT_RE = re.compile(r"^[ \t]*import[ \t]+([A-Za-z0-9_., \t]+)", re.MULTILINE)
_PY_IMPORTLIB_RE = re.compile(r"""import_module\(\s*["']([A-Za-z0-9_.]+)["']""")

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
        "hydra3_tpu/hydra3_tpu/config/__init__.py",
        "hydra3_tpu/hydra3_tpu/eval_tpu.py",
        "hydra3_tpu/hydra3_tpu/kernels/__init__.py",
        "hydra3_tpu/hydra3_tpu/kernels/common/dispatch.py",
        "hydra3_tpu/hydra3_tpu/kernels/dispatch.py",
        "hydra3_tpu/hydra3_tpu/model/__init__.py",
        "hydra3_tpu/hydra3_tpu/safetensors_io/__init__.py",
    }
)
_TPU_SHARED_CORE_EXT_PREFIXES = (
    "mahcu/include/",
    "mahcu/src/",
    "mahcu/assets/",
    "hydra3_tpu/hydra3_tpu/config/",
    "hydra3_tpu/hydra3_tpu/eval/",
    "hydra3_tpu/hydra3_tpu/model/",
    "hydra3_tpu/hydra3_tpu/safetensors_io/",
    "hydra3_tpu/cpp/ext_epsilon_tpu/",
    "hydra3_tpu/cpp/ext_eval_pool_tpu/",
    "hydra3_tpu/cpp/ext_mortal_tpu/",
    "hydra3_tpu/cpp/h3grp2_mlp/",
    "hydra3_tpu/cpp/mahcu_tpu_bc/",
    "hydra3_tpu/cpp/mahcu_tpu_belief_search/",
    "hydra3_tpu/cpp/mahcu_tpu_pool/",
    "hydra3_tpu/cpp/mahcu_tpu_wire/",
    "hydra3_tpu/cpp/mahcu_tpu_wire_packed/",
    "hydra3_tpu/cpp/nb/",
    "hydra3_tpu/cpp/v73_wire_features/",
    "hydra3_tpu/cpp/v8_bernoulli_ep_batch/",
    "hydra3_tpu/cpp/v8_defensive_mis_sampler/",
    "hydra3_tpu/cpp/v8_joint_dfa_sampler/",
    "hydra3_tpu/cpp/v8_marked_wait_dora_dfa/",
    "hydra3_tpu/cpp/v8_rank_cube_batch/",
    "hydra3_tpu/cpp/v8_root_gate_batch/",
    "hydra3_tpu/cpp/v8_search_select_batch/",
    "hydra3_tpu/cpp/v8_unified_tenpai_dfa/",
)


def _is_tpu_shared_core_ext_file(rel: str) -> bool:
    return rel in _TPU_SHARED_CORE_EXT_FILES or rel.startswith(_TPU_SHARED_CORE_EXT_PREFIXES)


def _is_tpu_ext_file(rel: str) -> bool:
    return (
        rel.startswith(
            (
                "hydra3_tpu/hydra3_tpu/ext/",
                "hydra3_tpu/cpp/ext_",
                "scripts/_v72_clearml/",
            )
        )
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


def _build_tpu_test_reverse_imports(test_dir: Path) -> dict[str, set[str]]:
    """Build `{imported_stem: {importing_stem, ...}}` for `.py` files under `test_dir`."""
    if not test_dir.is_dir():
        return {}
    py_files = sorted(test_dir.glob("*.py"))
    stems = {p.stem for p in py_files}
    rev: dict[str, set[str]] = defaultdict(set)
    for path in py_files:
        try:
            text = path.read_text("utf-8", errors="replace")
        except OSError:
            continue
        importer = path.stem
        deps: set[str] = set()
        for m in _PY_FROM_IMPORT_RE.finditer(text):
            mod = m.group(1).lstrip(".")
            if mod:
                parts = mod.split(".")
                if parts[-1] in stems:
                    deps.add(parts[-1])
                if parts[0] in stems:
                    deps.add(parts[0])
            names_raw = m.group(2) if m.group(2) is not None else (m.group(3) or "")
            for tok in names_raw.split(","):
                nm = tok.strip().split(" as ", 1)[0].strip()
                if nm in stems:
                    deps.add(nm)
        for m in _PY_IMPORT_RE.finditer(text):
            for tok in m.group(1).split(","):
                mod = tok.strip().split(" as ", 1)[0].strip()
                if not mod:
                    continue
                parts = mod.split(".")
                if parts[-1] in stems:
                    deps.add(parts[-1])
                if parts[0] in stems:
                    deps.add(parts[0])
        for m in _PY_IMPORTLIB_RE.finditer(text):
            cand = m.group(1).rsplit(".", 1)[-1]
            if cand in stems:
                deps.add(cand)
        deps.discard(importer)
        for dep in deps:
            rev[dep].add(importer)
    return rev


def _resolve_tpu_helper_parents(
    rel: str,
    repo_dir: str,
    rev_cache: dict[str, dict[str, set[str]]],
) -> tuple[str, ...]:
    """Map a changed `hydra3_tpu/**/tests/_*.py` helper transitively to its `test_*.py` parents."""
    test_dir_rel = (
        "hydra3_tpu/legacy/tests"
        if rel.startswith("hydra3_tpu/legacy/tests/")
        else "hydra3_tpu/tests"
    )
    rev = rev_cache.get(test_dir_rel)
    if rev is None:
        rev = _build_tpu_test_reverse_imports(Path(repo_dir) / test_dir_rel)
        rev_cache[test_dir_rel] = rev
    start_stem = Path(rel).stem
    seen: set[str] = {start_stem}
    queue: deque[str] = deque([start_stem])
    parents: set[str] = set()
    while queue:
        cur = queue.popleft()
        for nxt in rev.get(cur, ()):
            if nxt in seen:
                continue
            seen.add(nxt)
            queue.append(nxt)
            if nxt.startswith("test_"):
                parents.add(f"{test_dir_rel}/{nxt}.py")
    return tuple(sorted(parents))


def resolve_affected_non_ctest(
    changed: Sequence[str],
    *,
    run_all: bool = False,
    repo_dir: str | None = None,
) -> tuple[bool, tuple[str, ...], bool]:
    """Return `(affected_script_tests, affected_tpu_tests, affected_tpu_host)` for `changed`."""
    if run_all:
        return True, _run_all_tpu_tests(changed), True
    eff_repo_dir = repo_dir or _DEFAULT_REPO_ROOT
    script_hit = any(
        rel.startswith(("scripts/", "legacy/cluster/")) or rel == "pyproject.toml"
        for rel in changed
    )
    tpu_host_hit = bool(resolve_affected_tpu_host_bins(changed))
    tpu_tests: set[str] = set()
    rev_cache: dict[str, dict[str, set[str]]] = {}
    for rel in changed:
        if rel.startswith(("hydra3_tpu/tests/", "hydra3_tpu/legacy/tests/")) and rel.endswith(
            ".py"
        ):
            base = os.path.basename(rel)
            if base.startswith("test_"):
                tpu_tests.add(rel)
            else:
                parents = _resolve_tpu_helper_parents(rel, eff_repo_dir, rev_cache)
                if parents:
                    tpu_tests.update(parents)
                else:
                    tpu_tests.update(TPU_CPU_CORE_TESTS)
                    tpu_tests.update(TPU_CPU_EXT_TESTS)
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


def _fallback_all_tpu_tests(
    repo_real: str, bdir_real: str, base_ref: str | None
) -> tuple[str, ...]:
    """Return conservative TPU Python test scope (preserving ext triggers) on CTest fallback."""
    try:
        changed, diff_label, err = _pkg.detect_changed_files(repo_real, base_ref)
        is_auto_ref = (base_ref or "").strip().lower() in ("", "1", "true", "yes", "auto")
        if not err and is_auto_ref and diff_label in ("working-tree", "HEAD~1..HEAD", "HEAD(root)"):
            changed, _, err, _ = _pkg._apply_built_sha_drift(
                repo_real, bdir_real, changed, diff_label
            )
    except (OSError, TypeError):
        return tuple(sorted((*TPU_CPU_CORE_TESTS, *TPU_CPU_EXT_TESTS)))
    if err:
        return tuple(sorted((*TPU_CPU_CORE_TESTS, *TPU_CPU_EXT_TESTS)))
    return _run_all_tpu_tests(changed)
