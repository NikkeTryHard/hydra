#!/usr/bin/env python3
"""Zero-false-positive repo-wide decorative banner comment detector.

Scans only comment tokens (C/C++/CUDA, Rust, Python, Shell/Slurm/CMake) across
all repository source files outside vendor/ and flags decorative divider lines
(e.g. `// ====`, `# ----`, `/* **** */`), framed headers (`// --- Foo ---`),
and ASCII/Unicode box-drawing frames while preserving all technical comments.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

C_EXTS = frozenset({".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hh", ".hpp", ".inc"})
RS_EXTS = frozenset({".rs"})
PY_EXTS = frozenset({".py"})
SH_EXTS = frozenset({".sh", ".bash", ".slurm", ".cmake"})
SKIP_DIRS = frozenset(
    {".git", ".pixi", "build", "target", "vendor", "v7", "v7.1", "v8", "__pycache__"}
)
SKIP_EXTS = frozenset(
    {".md", ".yml", ".yaml", ".json", ".txt", ".toml", ".npz", ".bin", ".lock", ".webp"}
)
SKIP_NAMES = frozenset({".clang-format", ".clang-tidy", ".gitignore", "LICENSE"})

# Guard char literals against C++14 digit separators (0x0000'0003) while matching u8/u/U/L prefixes.
C_BANNER_TOK_RE = re.compile(
    r"(?P<line>//[^\n]*)"
    r"|(?P<block>/\*[\s\S]*?\*/)"
    r'|(?:u8|[uUL])?R"([^\s()\\]{0,16})\([\s\S]*?\)\3"'
    r'|(?:u8|[uUL])?"(?:\\.|[^"\\\n])*"'
    r"|(?:u8|[uUL])'(?:\\.|[^'\\\n])*'"
    r"|(?<![0-9A-Fa-f])'(?:\\.|[^'\\\n])*'"
)
# Rust lexer matches single-line char literals (including '"') without mis-lexing lifetimes ('a).
RS_BANNER_TOK_RE = re.compile(
    r"(?P<line>//[^\n]*)"
    r"|(?P<block>/\*[\s\S]*?\*/)"
    r'|r(#*)"[\s\S]*?"\3'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\(?:x[0-9A-Fa-f]{2}|u\{[0-9A-Fa-f_]+\}|.)|[^'\\\n])'"
)
SH_HEREDOC_SCAN_RE = re.compile(
    r"\$\(\((?:[^()]|\([^()]*\))*\)\)"
    r"|'(?:[^']*)'"
    r'|"(?:\\.|[^"\\])*"'
    r"|(?P<heredoc>(?<!<)<<(?P<strip>-?)\s*"
    r"(?:'(?P<sq>[^']+)'|\"(?P<dq>[^\"]+)\"|\\(?P<esc>[A-Za-z_][A-Za-z0-9_]*)|(?P<bare>[A-Za-z_][A-Za-z0-9_]*)))"
)

BOX_CHARS = frozenset("╔╗╚╝╠╣╦╩╬═║┌┐└┘├┤┬┴┼─│┏┓┗┛━┃")
MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
PURE_DIVIDER_CHAR_RE = re.compile(r"([=\-~*_#─═━/])\1{3,}")
FRAMED_BANNER_RE = re.compile(
    r"(?:^([=\-~*─═━#])\1{2,}\s+\S)"  # e.g. "--- Section", "=== Foo ===", "### Bar"
    r"|(?:\S\s+([=\-~*─═━#])\2{2,}\s*$)"  # e.g. "Section ---", "Foo ==="
)
TRAILING_BANNER_RE = re.compile(r"\S\s+([=\-~*─═━#])\1{2,}\s*$")
MD_DOC_HEADING_RE = re.compile(r"^#{1,6}\s+\S")


def classify_banner(body: str, *, allow_md_heading: bool = False) -> str | None:
    """Return banner category if a stripped comment body is a decorative banner."""
    s = body.strip()
    if not s or MD_TABLE_SEP_RE.match(s):
        return None
    if sum(1 for c in s if c in BOX_CHARS) >= 3:
        return "box-drawing"
    if not any(ch.isalnum() for ch in s) and PURE_DIVIDER_CHAR_RE.search(s):
        return "pure-divider"
    if allow_md_heading and MD_DOC_HEADING_RE.match(s):
        return "framed-header" if TRAILING_BANNER_RE.search(s) else None
    if FRAMED_BANNER_RE.search(s):
        return "framed-header"
    return None


def _scan_c_like(
    rel: str, text: str, tok_re: re.Pattern[str], *, is_rust: bool = False
) -> list[str]:
    hits: list[str] = []
    for m in tok_re.finditer(text):
        line_tok = m.group("line")
        if line_tok is not None:
            is_doc = is_rust and line_tok.startswith(("///", "//!"))
            body = line_tok[2:]
            if body.startswith(("/", "!")):
                body = body[1:]
            kind = classify_banner(body, allow_md_heading=is_doc)
            if kind is not None:
                ln = text.count("\n", 0, m.start()) + 1
                hits.append(f"FAIL: decorative banner ({kind}): {rel}:{ln}: {line_tok.strip()}")
            continue
        block_tok = m.group("block")
        if block_tok is not None:
            is_block_doc = is_rust and (
                (block_tok.startswith("/**") and not block_tok.startswith("/***"))
                or block_tok.startswith("/*!")
            )
            inner = block_tok[3:-2] if is_block_doc else block_tok[2:-2]
            start_ln = text.count("\n", 0, m.start()) + 1
            for offset, raw_line in enumerate(inner.split("\n")):
                body = raw_line.strip()
                if body.startswith("*") and not body.startswith("**"):
                    body = body[1:]
                kind = classify_banner(body, allow_md_heading=is_block_doc)
                if kind is not None:
                    hits.append(
                        f"FAIL: decorative banner ({kind}): {rel}:{start_ln + offset}: "
                        f"{raw_line.strip()}"
                    )
    return hits


def _scan_python(rel: str, text: str) -> list[str]:
    hits: list[str] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in tokens:
            if tok.type != tokenize.COMMENT:
                continue
            if tok.start[0] == 1 and tok.string.startswith("#!"):
                continue
            body = tok.string[1:]
            kind = classify_banner(body)
            if kind is not None:
                hits.append(
                    f"FAIL: decorative banner ({kind}): {rel}:{tok.start[0]}: {tok.string.strip()}"
                )
    except tokenize.TokenError:
        for ln, raw_line in enumerate(text.splitlines(), 1):
            stripped = raw_line.lstrip()
            if not stripped.startswith("#") or (ln == 1 and stripped.startswith("#!")):
                continue
            kind = classify_banner(stripped[1:])
            if kind is not None:
                hits.append(f"FAIL: decorative banner ({kind}): {rel}:{ln}: {stripped}")
    return hits


def _extract_shell_comment(line: str) -> str | None:
    """Return the `#...` comment portion outside single/double quotes, if any."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif (
            ch == "#"
            and not in_single
            and not in_double
            and (idx == 0 or line[idx - 1].isspace() or line[idx - 1] == ";")
        ):
            return line[idx:]
    return None


def _scan_shell_like(rel: str, text: str) -> list[str]:
    hits: list[str] = []
    heredoc_delim: str | None = None
    heredoc_strip_tabs = False
    for ln, raw_line in enumerate(text.splitlines(), 1):
        if heredoc_delim is not None:
            candidate = raw_line.lstrip("\t") if heredoc_strip_tabs else raw_line
            if candidate == heredoc_delim:
                heredoc_delim = None
                heredoc_strip_tabs = False
            continue
        if ln == 1 and raw_line.lstrip().startswith("#!"):
            continue
        comment = _extract_shell_comment(raw_line)
        code_part = raw_line[: len(raw_line) - len(comment)] if comment is not None else raw_line
        if comment is not None:
            kind = classify_banner(comment[1:])
            if kind is not None:
                hits.append(f"FAIL: decorative banner ({kind}): {rel}:{ln}: {comment.strip()}")
        for hm in SH_HEREDOC_SCAN_RE.finditer(code_part):
            if hm.group("heredoc") is not None:
                heredoc_delim = (
                    hm.group("sq") or hm.group("dq") or hm.group("esc") or hm.group("bare")
                )
                heredoc_strip_tabs = hm.group("strip") == "-"
                break
    return hits


def _is_scannable(rel_path: Path) -> str | None:
    if any(part in SKIP_DIRS for part in rel_path.parts):
        return None
    name = rel_path.name
    if name in SKIP_NAMES:
        return None
    suffix = rel_path.suffix.lower()
    if suffix in SKIP_EXTS:
        return None
    if suffix in C_EXTS:
        return "c"
    if suffix in RS_EXTS:
        return "rs"
    if suffix in PY_EXTS or rel_path.as_posix() == ".githooks/pre-commit":
        return "py"
    if suffix in SH_EXTS or name == "CMakeLists.txt":
        return "sh"
    return None


def scan_file(root: Path, path: Path) -> list[str]:
    """Scan a single file for decorative banner comments."""
    if path.is_symlink() or not path.is_file():
        return []
    rel_path = path.relative_to(root)
    mode = _is_scannable(rel_path)
    if mode is None:
        return []
    text = path.read_text("utf-8", errors="replace")
    rel = rel_path.as_posix()
    if mode == "c":
        return _scan_c_like(rel, text, C_BANNER_TOK_RE, is_rust=False)
    if mode == "rs":
        return _scan_c_like(rel, text, RS_BANNER_TOK_RE, is_rust=True)
    if mode == "py":
        return _scan_python(rel, text)
    return _scan_shell_like(rel, text)


def _iter_repo_files(root: Path) -> list[Path]:
    res = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout:
        paths: list[Path] = []
        seen: set[Path] = set()
        for entry in res.stdout.split(b"\0"):
            if not entry:
                continue
            p = root / entry.decode("utf-8", errors="surrogateescape")
            if p not in seen and not p.is_symlink() and p.is_file():
                seen.add(p)
                paths.append(p)
        return sorted(paths)
    out: list[Path] = []
    for p in root.rglob("*"):
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        if not p.is_symlink() and p.is_file():
            out.append(p)
    return sorted(out)


def scan_repo(root: Path, explicit_files: list[Path] | None = None) -> tuple[int, list[str]]:
    """Scan all tracked/untracked non-ignored (or explicit) files under root."""
    files = explicit_files if explicit_files is not None else _iter_repo_files(root)
    scanned = 0
    fails: list[str] = []
    for path in files:
        if path.is_symlink():
            continue
        if not path.exists():
            fails.append(f"FAIL: path not found: {path}")
            continue
        if path.is_dir():
            resolved_dir = path.resolve()
            try:
                resolved_dir.relative_to(root)
            except ValueError:
                fails.append(f"FAIL: path outside repository root ({root}): {path}")
                continue
            for child in sorted(resolved_dir.rglob("*")):
                if child.is_symlink() or not child.is_file():
                    continue
                resolved_c = child.resolve()
                try:
                    rel_c = resolved_c.relative_to(root)
                except ValueError:
                    continue
                if _is_scannable(rel_c) is None:
                    continue
                scanned += 1
                fails.extend(scan_file(root, resolved_c))
            continue
        resolved = path.resolve()
        try:
            rel_path = resolved.relative_to(root)
        except ValueError:
            fails.append(f"FAIL: path outside repository root ({root}): {path}")
            continue
        if _is_scannable(rel_path) is None:
            continue
        scanned += 1
        fails.extend(scan_file(root, resolved))
    return scanned, fails


def main(argv: list[str]) -> int:
    sdir = Path(__file__).resolve().parent
    root = sdir.parent
    cwd = Path.cwd()
    explicit: list[Path] = []
    if argv:
        first_raw = Path(argv[0])
        first = first_raw if first_raw.is_absolute() else (cwd / first_raw)
        if len(argv) == 1 and first.is_dir() and (first / ".git").exists():
            root = first.resolve()
        else:
            for arg in argv:
                p = Path(arg)
                explicit.append(p if p.is_absolute() else (cwd / p))
    scanned, fails = scan_repo(root, explicit or None)
    if fails:
        print("\n".join(fails), file=sys.stderr)
        print(
            f"FAIL: {len(fails)} decorative banner/path issue(s) across {scanned} files",
            file=sys.stderr,
        )
        return 1
    print(f"OK: {scanned} files passed no-banner check (0 decorative banners)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
