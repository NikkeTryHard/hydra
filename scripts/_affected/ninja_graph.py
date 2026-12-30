"""Ninja deps/graph parsing, build-graph helpers, and CTest discovery helpers."""

from __future__ import annotations

import os
import re
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence


class _HygieneTriggerSet(frozenset[str]):
    """Exact hygiene trigger files plus any path under `scripts/_hygiene/`."""

    def __contains__(self, item: object) -> bool:
        if super().__contains__(item):
            return True
        return isinstance(item, str) and item.startswith("scripts/_hygiene/")


_HYGIENE_TRIGGER_FILES = _HygieneTriggerSet(
    {
        "scripts/check_code_hygiene.py",
        "scripts/check_no_banners.py",
        "scripts/check_phase11_clean.py",
        "scripts/hygiene_legacy_files.txt",
        "scripts/hygiene_legacy_arg_exempt.txt",
        "scripts/hygiene_kernel_body_exempt.txt",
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
    "scripts/_affected/",
    "scripts/_gpu_sanitizers/",
    "scripts/_check_all/",
    "scripts/_mps/",
    "scripts/_mem_guard_pkg/",
    "scripts/_gpu_sched_pkg/",
)
_GLOBAL_TRIGGER_FILES = frozenset(
    {
        "scripts/run_test_fast.py",
        "scripts/run_gpu_sanitizers.py",
        "scripts/run_check_all.py",
        "scripts/_gpu_sched.py",
        "scripts/_mem_guard.py",
        "scripts/_affected_tests.py",
        "scripts/gen_build_info.py",
    }
)
_HOPPER_ARCH_RE = re.compile(r"(?:^|/)arch/(?:h100|gh200)/")
_AMPERE_ARCH_RE = re.compile(r"(?:^|/)arch/a100/")
_GRAPH_NODE_RE = re.compile(r'^"(0x[0-9a-fA-F]+)" \[label="([^"]+)"')
_GRAPH_EDGE_RE = re.compile(r'^"(0x[0-9a-fA-F]+)" -> "(0x[0-9a-fA-F]+)"')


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


def build_ctest_regex(test_names: Sequence[str]) -> str:
    """Build an exact anchored CTest `-R` regex compatible with kwsys::RegularExpression."""
    return "^(" + "|".join(re.escape(name) for name in test_names) + ")$"
