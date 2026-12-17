"""Exact compiler-dependency affected-test resolver using Git diff + Ninja graph/deps.

Resolves which test binaries and CTests are affected by uncommitted changes (or a git ref
range) using Ninja's compiler-emitted `.ninja_deps` (every transitive `#include`) plus the
`build.ninja` target graph (`ninja -t graph`). Fails safe to running the full suite whenever
build definitions, shared assets/fixtures, test harnesses, incomplete build dirs, or
unindexed C++/CUDA headers change.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass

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
        "scripts/_mem_guard.py",
        "scripts/_affected_tests.py",
        "scripts/gen_build_info.py",
    }
)
_HOPPER_ARCH_RE = re.compile(r"(?:^|/)arch/(?:h100|gh200)/")
_AMPERE_ARCH_RE = re.compile(r"(?:^|/)arch/a100/")
_GRAPH_NODE_RE = re.compile(r'^"(0x[0-9a-fA-F]+)" \[label="([^"]+)"')
_GRAPH_EDGE_RE = re.compile(r'^"(0x[0-9a-fA-F]+)" -> "(0x[0-9a-fA-F]+)"')


_RUST_BC_MANIFEST = "native/bc/Cargo.toml"
_RUST_BC_STATICLIB = "native/bc/target/release/libhydra3_bc.a"
TPU_CPU_CORE_TESTS = (
    "hydra3_tpu/tests/test_p0_clean_zerorl.py",
    "hydra3_tpu/tests/test_vr2_tpu.py",
    "hydra3_tpu/tests/test_zero_risk_regressions.py",
    "hydra3_tpu/tests/test_tier1_parity.py",
    "hydra3_tpu/tests/test_production_features.py",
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


def resolve_affected_non_ctest(
    changed: Sequence[str],
    *,
    run_all: bool = False,
) -> tuple[bool, tuple[str, ...], bool]:
    """Return `(affected_script_tests, affected_tpu_tests, affected_tpu_host)` for `changed`."""
    if run_all:
        return True, TPU_CPU_CORE_TESTS, True
    script_hit = any(rel.startswith("scripts/") or rel == "pyproject.toml" for rel in changed)
    tpu_host_hit = any(
        rel.startswith(("hydra3_tpu/cpp/", "mahcu/include/", "mahcu/src/")) for rel in changed
    )
    tpu_tests: set[str] = set()
    for rel in changed:
        if rel.startswith("hydra3_tpu/tests/") and rel.endswith(".py"):
            tpu_tests.add(rel)
        elif rel.startswith(("hydra3_tpu/", "mahcu/include/", "mahcu/src/", "mahcu/assets/")):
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
        check=False,
    )
    if p.returncode == 0 and p.stdout.strip():
        return os.path.realpath(p.stdout.strip())
    return os.path.realpath(start_dir)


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
    if ref in ("", "1", "true", "yes", "auto"):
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


def resolve_affected_binaries(
    repo_dir: str,
    build_dir: str,
    target_bins: Sequence[str],
    base_ref: str | None = None,
    *,
    auto_rebuild_rust: bool | None = None,
) -> AffectedPlan:
    """Resolve the exact subset of `target_bins` (build_dir-relative) affected by git diff."""
    repo_real = os.path.realpath(repo_dir)
    repo_abs = os.path.normpath(os.path.abspath(repo_dir))
    bdir_real = os.path.realpath(build_dir)
    changed, diff_label, err = detect_changed_files(repo_real, base_ref)
    if err:
        return AffectedPlan(
            True,
            err,
            diff_label,
            tuple(changed),
            frozenset(target_bins),
            affected_script_tests=True,
            affected_tpu_tests=TPU_CPU_CORE_TESTS,
            affected_tpu_host=True,
        )
    if not changed:
        return AffectedPlan(False, "no changed files", diff_label, (), frozenset())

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
                affected_tpu_tests=TPU_CPU_CORE_TESTS,
                affected_tpu_host=True,
            )

    script_hit, tpu_tests, tpu_host_hit = resolve_affected_non_ctest(changed)

    rust_stale, rust_stale_reason = rust_bc_staleness(repo_real, changed)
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
            True, "build.ninja missing", diff_label, tuple(changed), frozenset(target_bins)
        )

    deps_p = subprocess.run(
        ["ninja", "-C", bdir_real, "-t", "deps"],
        capture_output=True,
        text=True,
        check=False,
    )
    if deps_p.returncode != 0:
        return AffectedPlan(
            True, "ninja -t deps failed", diff_label, tuple(changed), frozenset(target_bins)
        )

    uniq_bins = sorted(set(target_bins))
    graph_cmd = ["ninja", "-C", bdir_real, "-t", "graph", *uniq_bins]
    graph_p = subprocess.run(graph_cmd, capture_output=True, text=True, check=False)
    if graph_p.returncode != 0:
        return AffectedPlan(
            True, "ninja -t graph failed", diff_label, tuple(changed), frozenset(target_bins)
        )

    file_to_objs, valid_objs = parse_ninja_deps(deps_p.stdout, repo_dir, bdir_real)
    lbl_to_ids, fwd = parse_ninja_graph(graph_p.stdout)
    configured_archs = _read_configured_cuda_archs(bdir_real)

    # Soundness guard for partial/fresh builds: if any header changed, every target binary and
    # every compiled `.o` node in the graph must have valid `.ninja_deps`; otherwise an unbuilt
    # target that includes the edited header would be missed.
    header_changed = any(
        rel.startswith(("hydra3_cpp/", "mahcu/")) and rel.endswith(_HEADER_EXTS) for rel in changed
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
            )

    rust_lib_ids = {
        nid for lbl, nids in lbl_to_ids.items() if "libhydra3_bc.a" in lbl for nid in nids
    }

    seed_ids: set[str] = set()
    for rel in changed:
        if rel.startswith("native/bc/"):
            if rel.startswith("native/bc/target/"):
                continue
            if rust_lib_ids:
                seed_ids.update(rust_lib_ids)
            else:
                return AffectedPlan(
                    True,
                    f"Rust static lib node absent from graph ({rel})",
                    diff_label,
                    tuple(changed),
                    frozenset(uniq_bins),
                    needs_rust_rebuild=needs_rust_rebuild,
                )
            continue

        matched_ids: set[str] = set()
        for obj in file_to_objs.get(rel, ()):
            matched_ids.update(lbl_to_ids.get(obj, ()))
        for cand_lbl in (os.path.join(repo_real, rel), os.path.join(repo_abs, rel), rel):
            matched_ids.update(lbl_to_ids.get(cand_lbl, ()))

        if matched_ids:
            seed_ids.update(matched_ids)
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
            )

    if not seed_ids:
        non_cpp_notes: list[str] = []
        if script_hit:
            non_cpp_notes.append("script tests")
        if tpu_tests:
            non_cpp_notes.append(f"{len(tpu_tests)} TPU Python test(s)")
        if tpu_host_hit:
            non_cpp_notes.append("test_mahcu_tpu_host")
        reason = (
            f"0 C++/CUDA binaries affected; affected non-CTest: {', '.join(non_cpp_notes)}"
            if non_cpp_notes
            else "no C++/CUDA binaries affected"
        )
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
        )

    reachable = _bfs_reachable(seed_ids, fwd)
    hit_bins = frozenset(
        b for b in uniq_bins if any(nid in reachable for nid in lbl_to_ids.get(b, ()))
    )
    reason = f"{len(hit_bins)}/{len(uniq_bins)} binaries affected"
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


def resolve_affected_ctests(
    repo_dir: str,
    build_dir: str,
    base_ref: str | None = None,
    *,
    auto_rebuild_rust: bool | None = None,
) -> AffectedPlan:
    """Resolve the exact subset of CTests affected by git diff using Ninja deps + CTest JSON."""
    repo_real = os.path.realpath(repo_dir)
    bdir_real = os.path.realpath(build_dir)
    p = subprocess.run(
        ["ctest", "--show-only=json-v1"],
        cwd=bdir_real,
        capture_output=True,
        text=True,
        check=False,
    )
    if p.returncode != 0:
        return AffectedPlan(
            True, "ctest metadata query failed", base_ref or "auto", (), frozenset()
        )
    try:
        tests = json.loads(p.stdout).get("tests", [])
    except json.JSONDecodeError:
        return AffectedPlan(True, "ctest JSON parse failed", base_ref or "auto", (), frozenset())

    bin_to_tests: dict[str, list[str]] = defaultdict(list)
    zero_spill_tests: list[str] = []
    hygiene_tests: list[str] = []
    other_tests: list[str] = []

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
            )
        if name.endswith("_zero_spill"):
            zero_spill_tests.append(name)
        rel_bin = _extract_ctest_bin(cmd, bdir_real)
        if rel_bin:
            bin_to_tests[rel_bin].append(name)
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
            affected_tpu_tests=TPU_CPU_CORE_TESTS,
            affected_tpu_host=True,
        )

    selected: set[str] = set()
    for b in bin_plan.affected_bins:
        selected.update(bin_to_tests.get(b, ()))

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
    )


def build_ctest_regex(test_names: Sequence[str]) -> str:
    """Build an exact anchored CTest `-R` regex compatible with kwsys::RegularExpression."""
    return "^(" + "|".join(re.escape(name) for name in test_names) + ")$"
