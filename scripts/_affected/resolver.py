"""CTest and binary affected-resolution orchestration."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from collections.abc import Sequence

import _affected as _pkg

from .cpp_tokens import _extract_gtest_filter, _gtest_filter_matches
from .git_diff import (
    _CODE_EXTS,
    _CPP_CUDA_EXTS,
    _HEADER_EXTS,
    _apply_built_sha_drift,
    _is_comment_only_changed_file,
    _is_gtest_source,
    _resolve_diff_endpoints,
    narrow_gtest_cases_for_diff,
)
from .ninja_graph import (
    _HYGIENE_TRIGGER_FILES,
    _bfs_reachable,
    _extract_ctest_bin,
    _extract_unbuilt_ctest_bin,
    _global_trigger_reason,
    _is_inactive_arch_file,
    _read_configured_cuda_archs,
    parse_ninja_deps,
    parse_ninja_graph,
)
from .tpu_map import (
    TPU_CPU_CORE_TESTS,
    TPU_HOST_TEST_BINS,
    AffectedPlan,
    _fallback_all_tpu_tests,
    _run_all_tpu_tests,
    rebuild_rust_bc,
    resolve_affected_non_ctest,
    resolve_affected_tpu_host_bins,
    rust_bc_staleness,
)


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
    changed, diff_label, err = _pkg.detect_changed_files(repo_real, base_ref)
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

    bin_plan = _pkg.resolve_affected_binaries(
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
