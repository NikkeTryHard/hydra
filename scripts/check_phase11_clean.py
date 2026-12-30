#!/usr/bin/env python3
"""Phase 11 exit gate enforcing clean modular structure across all active tracked files."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

EXCLUDED_PREFIXES = (
    "v7/",
    "v7.1/",
    "v8/",
    "legacy/",
    "third_party/",
    "vendor/",
    "docs/",
    "benchmarks/",
    "mahcu/bench/",
)
SOURCE_SUFFIXES = frozenset({".py", ".cu", ".cuh", ".cpp", ".hpp", ".h", ".inc", ".rs"})
SPLIT_DIR_SUFFIXES = ("_parts", "_frags", "_chunks", "_splits")
MECHANICAL_NAME_RE = re.compile(
    r"(?:(?:^|_)part_?\d+|_p\d+[a-z]?(?=\.)|^p\d{2}_|^\d{2}_|_0[1-9]_"
    r"|_body_?\d+|_methods_0?\d+|_split_?\d+|_chunk_?\d+|_frag_?\d+"
    r"|_step_[1-9]\d*|_branch_[1-9]\d*|_helpers_?0?\d+|_decls0?\d+(?=\.)"
    r"|_h3_.*_(?:p|h)\d+|^core[12]\.py$|_b\d+(?=\.))"
)
SIBLING_ABC_RE = re.compile(r"^(.+)_([abc])(\.(?:cpp|hpp|cu|cuh|h|py|rs))$")
MAX_ACTIVE_LINES = 600


def _is_active_rel(rel: str) -> bool:
    if rel.startswith(EXCLUDED_PREFIXES):
        return False
    return "legacy" not in Path(rel).parts[:-1]


def _list_active_tracked(root: Path) -> list[str]:
    res = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"git ls-files failed (exit {res.returncode})")
    rels = [
        entry.decode("utf-8", errors="surrogateescape")
        for entry in res.stdout.split(b"\0")
        if entry
    ]
    return sorted(rel for rel in rels if _is_active_rel(rel))


def _read_exempt_set(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        entry
        for line in path.read_text("utf-8").splitlines()
        if (entry := line.split("#", 1)[0].strip())
    }


def _is_locals_call(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "locals"
        and not node.args
        and not node.keywords
    )


def _scan_py_locals_hacks(rel: str, tree: ast.Module) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Return) and _is_locals_call(node.value):
            hits.append(f"{rel}:{node.lineno}: return locals()")
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "copy"
                and _is_locals_call(node.func.value)
            ):
                hits.append(f"{rel}:{node.lineno}: locals().copy()")
            for kw in node.keywords:
                if kw.arg is None and _is_locals_call(kw.value):
                    hits.append(f"{rel}:{node.lineno}: **locals()")
        elif isinstance(node, ast.Dict):
            for key, val in zip(node.keys, node.values):
                if key is None and _is_locals_call(val):
                    hits.append(f"{rel}:{node.lineno}: **locals()")
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "__missing__"
        ):
            hits.append(f"{rel}:{node.lineno}: def __missing__")
    return hits


def _nested_blocks(node: ast.stmt) -> list[list[ast.stmt]]:
    if isinstance(node, ast.If):
        return [node.body, node.orelse]
    if isinstance(node, ast.Try):
        return [node.body, node.orelse, node.finalbody, *(h.body for h in node.handlers)]
    if isinstance(node, ast.With):
        return [node.body]
    return []


def _collect_module_exports(stmts: list[ast.stmt]) -> tuple[set[str], bool]:
    """Return `(defined_names, has_dynamic_export)` for module-level statements."""
    names: set[str] = set()
    has_dynamic = False
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Import):
            names.update(a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    has_dynamic = True
                else:
                    names.add(alias.asname or alias.name)
        else:
            for block in _nested_blocks(node):
                sub, dyn = _collect_module_exports(block)
                names |= sub
                has_dynamic = has_dynamic or dyn
    return names, has_dynamic


def _has_module_test_entry(stmts: list[ast.stmt]) -> bool:
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            "test_"
        ):
            return True
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            return True
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id.startswith(("test_", "Test")) for t in node.targets
        ):
            return True
        if isinstance(node, ast.ImportFrom) and any(
            (a.asname or a.name) == "*" or (a.asname or a.name).startswith(("test_", "Test"))
            for a in node.names
        ):
            return True
        if any(_has_module_test_entry(block) for block in _nested_blocks(node)):
            return True
    return False


def _is_hollow_test(tree: ast.Module, raw: str) -> bool:
    if _has_module_test_entry(tree.body):
        return False
    has_direct_assert = any(
        isinstance(n, ast.Assert)
        or (
            isinstance(n, ast.Raise)
            and isinstance(n.exc, ast.Call)
            and isinstance(n.exc.func, ast.Name)
            and n.exc.func.id == "AssertionError"
        )
        for n in ast.walk(tree)
    )
    delegates_parts = "_PART_MODULES" in raw or "import_module" in raw
    return delegates_parts or not has_direct_assert


def _check_broken_sibling_imports(
    root: Path,
    rel: str,
    tree: ast.Module,
    export_cache: dict[Path, tuple[set[str], bool]],
) -> list[str]:
    hits: list[str] = []
    parent = (root / rel).parent
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        mod = node.module
        cand: Path | None = None
        if node.level == 1:
            cand = parent / f"{mod.replace('.', '/')}.py"
        elif node.level == 0:
            if "." not in mod:
                c1 = parent / f"{mod}.py"
                if c1.is_file():
                    cand = c1
            else:
                head, tail = mod.split(".", 1)
                if head == parent.name and "." not in tail:
                    c2 = parent / f"{tail}.py"
                    if c2.is_file():
                        cand = c2
        if cand is None or not cand.is_file():
            continue
        cached = export_cache.get(cand)
        if cached is None:
            csrc = cand.read_text("utf-8", errors="replace")
            if "sys.modules[__name__]" in csrc:
                cached = (set(), True)
            else:
                try:
                    ctree = ast.parse(csrc, filename=str(cand))
                except SyntaxError:
                    cached = (set(), True)
                else:
                    cached = _collect_module_exports(ctree.body)
            export_cache[cand] = cached
        defined, has_dynamic = cached
        if has_dynamic:
            continue
        for alias in node.names:
            if alias.name != "*" and alias.name not in defined:
                hits.append(f"{rel}:{node.lineno}: from {mod} import {alias.name}")
    return hits


def scan_repo(root: Path) -> tuple[int, dict[str, list[str]]]:
    active = _list_active_tracked(root)
    exempt = _read_exempt_set(root / "scripts" / "hygiene_kernel_body_exempt.txt")
    violations: dict[str, list[str]] = {
        "inc_files": [],
        "split_dirs": [],
        "split_filenames": [],
        "python_locals_hacks": [],
        "over_600_lines": [],
        "hollow_tests": [],
        "broken_test_imports": [],
    }
    split_dirs_seen: set[str] = set()
    sibling_abc: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    export_cache: dict[Path, tuple[set[str], bool]] = {}

    for rel in active:
        p = Path(rel)
        name = p.name
        if p.suffix == ".inc":
            violations["inc_files"].append(rel)
        for idx, part in enumerate(p.parts[:-1]):
            if part == "parts" or part.endswith(SPLIT_DIR_SUFFIXES):
                split_dirs_seen.add("/".join(p.parts[: idx + 1]))
        if MECHANICAL_NAME_RE.search(name):
            violations["split_filenames"].append(rel)
        else:
            m_abc = SIBLING_ABC_RE.match(name)
            if m_abc is not None:
                key = (p.parent.as_posix(), m_abc.group(1), m_abc.group(3))
                sibling_abc[key].append(rel)

        full = root / rel
        if not full.is_file() or full.is_symlink():
            continue
        raw_bytes = full.read_bytes()
        if p.suffix in SOURCE_SUFFIXES:
            lines = raw_bytes.count(b"\n")
            if lines > MAX_ACTIVE_LINES and rel not in exempt:
                violations["over_600_lines"].append(f"{rel} ({lines} lines)")
        if p.suffix == ".py":
            raw_text = raw_bytes.decode("utf-8", errors="replace")
            try:
                tree = ast.parse(raw_text, filename=rel)
            except SyntaxError as exc:
                if name.startswith("test_"):
                    violations["hollow_tests"].append(f"{rel}: SyntaxError: {exc.msg}")
                continue
            violations["python_locals_hacks"].extend(_scan_py_locals_hacks(rel, tree))
            if name.startswith("test_"):
                if _is_hollow_test(tree, raw_text):
                    violations["hollow_tests"].append(rel)
                violations["broken_test_imports"].extend(
                    _check_broken_sibling_imports(root, rel, tree, export_cache)
                )

    violations["split_dirs"] = sorted(split_dirs_seen)
    for group in sibling_abc.values():
        if len(group) >= 2:
            violations["split_filenames"].extend(group)
    violations["split_filenames"] = sorted(set(violations["split_filenames"]))
    return len(active), violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 11 clean-structure exit gate across active tracked files."
    )
    parser.add_argument("root", nargs="?", default=None, help="Repository root (default: auto)")
    parser.add_argument("--summary", action="store_true", help="Print grouped counts only")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    active_count, violations = scan_repo(root)
    counts = {k: len(v) for k, v in violations.items()}
    total = sum(counts.values())

    if args.as_json:
        payload: dict[str, object] = {
            "passed": total == 0,
            "active_files": active_count,
            "total_violations": total,
            "counts": counts,
        }
        if not args.summary:
            payload["violations"] = violations
        print(json.dumps(payload, indent=2))
        return 0 if total == 0 else 1

    if total == 0:
        print(f"OK: Phase 11 clean gate passed ({active_count} active files, 0 violations)")
        return 0

    out = sys.stdout if args.summary else sys.stderr
    print(
        f"FAIL: Phase 11 clean gate detected {total} violation(s) "
        f"across {active_count} active tracked files:",
        file=out,
    )
    for cat, items in violations.items():
        print(f"  {cat}: {len(items)}", file=out)
        if not args.summary:
            for item in items:
                print(f"    - {item}", file=out)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
