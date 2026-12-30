"""Git diff, built-info state, and diff-hunk narrowing helpers."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from collections.abc import Sequence

from .cpp_tokens import _GTestSpan, _parse_gtest_spans, is_comment_or_ws_only_cpp_diff

_HEADER_EXTS = (".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl", ".inc")
_CPP_CUDA_EXTS = (".c", ".cc", ".cpp", ".cxx", ".cu", *_HEADER_EXTS)
_CODE_EXTS = (*_CPP_CUDA_EXTS, ".py", ".rs", ".sh", ".bash", ".slurm", ".cmake")
_BUILT_GIT_SHA_RE = re.compile(r'kGitShaBuf\s*\[\s*\d*\s*\]\s*[^=]*=\s*"([^"]*)"')
_BUILT_GIT_DIRTY_RE = re.compile(r"\bkGitDirty\b[^=]*=\s*(true|false)\b")
_BUILT_GIT_DIFF_SHA_RE = re.compile(r'kGitDiffSha256Buf\s*\[\s*\d*\s*\]\s*[^=]*=\s*"([^"]*)"')
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{4,40}$")
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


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
