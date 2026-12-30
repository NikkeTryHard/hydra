"""Shared regexes, constants, and signature/parameter parsing helpers."""

from __future__ import annotations

import io
import re
import tokenize
from pathlib import Path

PRAGMA_RE = re.compile(
    r"#[ \t]*pragma[ \t]+(?:(?:GCC|clang)[ \t]+diagnostic[ \t]+ignored|nv_diag_suppress)"
)
TCGEN05_RE = re.compile(r"\btcgen05\b", re.ASCII)
COMMENT_STR_RE = re.compile(
    r'R"([^\s()\\]{0,16})\(.*?\)\1"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|(?<![0-9A-Fa-f])'(?:\\.|[^'\\\n])*'"
    r"|//[^\n]*"
    r"|/\*.*?\*/",
    re.DOTALL,
)
INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^">]+)[">]', re.MULTILINE)
CPP_SUFFIXES = frozenset({".cu", ".cuh", ".cpp", ".hpp", ".h"})
CPP_HYGIENE_SUFFIXES = CPP_SUFFIXES | frozenset({".inc"})
SOURCE_SUFFIXES = frozenset({".py", ".cu", ".cuh", ".cpp", ".hpp", ".h", ".inc", ".rs"})
PY_IMPORT_LINE_RE = re.compile(r"^[ \t]*(?:from|import)[ \t]+\S")
RS_LEGACY_USE_RE = re.compile(
    r"^[ \t]*(?:"
    r"(?:#\[[^\]]*\][ \t]+)*(?:pub(?:\s*\([^)]*\))?[ \t]+)?(?:use|mod)[ \t]+[^;\n]*\blegacy\b"
    r'|#\[[ \t]*path[ \t]*=[ \t]*(?:r#*)?"[^"\n]*\blegacy\b[^"\n]*"#*[ \t]*\]'
    r")",
    re.MULTILINE,
)
SKIP_ACTIVE_PREFIXES = (
    "vendor/",
    "build/",
    ".pixi/",
    ".git/",
    "v7/",
    "v7.1/",
    "v8/",
    "target/",
)

GLOBAL_RE = re.compile(r"__global__")
LAUNCH_RE = re.compile(r"(?:try_)?launch_[A-Za-z0-9_]+")
IDENT_RE = re.compile(r"[A-Za-z_]\w*", re.ASCII)
WS_RE = re.compile(r"\s*")
PREFIX_RE = re.compile(
    r"(?:->|::|([A-Za-z0-9_]+)(?=\s)|([*&>]))\s*((?:[A-Za-z_]\w*::)*)$", re.ASCII
)
DECL_AFTER_RE = re.compile(
    r"\s*(?:(?:const|noexcept(?:\s*\([^)]*\))?|override|final|\[\[[^\]]*\]\])\s*)*(?:->\s*[^{;]+?)?[;{]"
)
FP8_SPECS = (
    (False, re.compile(r"depth\s*\*\s*[45]\s*\+\s*5")),
    (True, re.compile(r"5U?\s*\*\s*(?:static_cast<[^>]+>\s*\()?(?:cfg\.depth|L)\)?\s*\+\s*5")),
    (True, re.compile(r"9U?\s*\*\s*(?:L|cfg\.depth)\s*\+\s*6")),
)
WORD_CH = frozenset("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz")
ATTR_MACROS = {
    "__launch_bounds__",
    "__cluster_dims__",
    "__maxnreg__",
    "__attribute__",
    "__declspec",
    "alignas",
}
NON_TYPE_WORDS = {
    "return",
    "if",
    "else",
    "while",
    "for",
    "switch",
    "case",
    "do",
    "try",
    "throw",
    "delete",
    "new",
    "sizeof",
    "alignof",
    "decltype",
    "co_return",
    "co_await",
    "and",
    "or",
    "not",
    "namespace",
    "using",
    "typedef",
}


def _skip_ws(s: str, pos: int) -> int:
    m = WS_RE.match(s, pos)
    return m.end() if m is not None else pos


def match_delim(s: str, i: int, op: str, cl: str, step: int = 1) -> int:
    d = 0
    for j in range(i, len(s) if step > 0 else -1, step):
        if (d := d + (s[j] == op) - (s[j] == cl)) == 0:
            return j + step
    return -1


def count_params(raw: str) -> int:
    s = raw.strip()
    if not s or s == "void":
        return 0
    nest, angle, count, n = 0, 0, 1, len(s)
    for i, c in enumerate(s):
        if c in "({[)}]":
            nest = max(0, nest + (c in "({[") - (c in ")}]"))
        elif not nest and c in "<>,":
            p, q = s[i - 1] if i else "", s[i + 1] if i + 1 < n else ""
            if c == "<":
                if q not in ("<", "=") and p != "<":
                    angle += 1
            elif c == ">":
                if angle > 0 and p != "-":
                    angle -= 1
            elif c == "," and not angle:
                count += 1
    return count


def find_signatures(clean: str) -> list[tuple[str, str, int, int]]:
    out: list[tuple[str, str, int, int]] = []
    n, close = len(clean), {"<": ">", "(": ")", "[": "]"}
    for m in GLOBAL_RE.finditer(clean) if "__global__" in clean else ():
        ms, me = m.start(), m.end()
        if (ms and clean[ms - 1] in WORD_CH) or (me < n and clean[me] in WORD_CH):
            continue
        if clean[clean.rfind("\n", 0, ms) + 1 : ms].lstrip().startswith("#"):
            continue
        i, name = me, ""
        while (i := _skip_ws(clean, i)) < n and clean[i] not in ";{}":
            c = clean[i]
            if c == "[" and clean[i : i + 2] != "[[":
                break
            if c in "<([":
                if c == "(" and name not in ATTR_MACROS:
                    rp = match_delim(clean, i, "(", ")")
                    if rp > 0:
                        out.append(
                            (
                                "__global__",
                                name or "<anon>",
                                clean.count("\n", 0, ms) + 1,
                                count_params(clean[i + 1 : rp - 1]),
                            )
                        )
                    break
                name, i = ("" if c == "(" else name), match_delim(clean, i, c, close[c])
                if i < 0:
                    break
            elif tok := IDENT_RE.match(clean, i):
                name, i = tok.group(0), tok.end()
            else:
                i += 1
    for m in LAUNCH_RE.finditer(clean) if "launch_" in clean else ():
        ms, me = m.start(), m.end()
        if ms and clean[ms - 1] in WORD_CH:
            continue
        pm = PREFIX_RE.search(clean, max(0, ms - 64), ms)
        if not pm or not (pm.group(1) or pm.group(2)) or pm.group(1) in NON_TYPE_WORDS:
            continue
        if pm.group(2) == ">":
            k = match_delim(clean, pm.end(2) - 1, ">", "<", -1)
            if k < 0 or not re.search(r"\w\s*$", clean[max(0, k - 63) : k + 1]):
                continue
        qs = ms - len(pm.group(3))
        if clean[clean.rfind("\n", 0, qs) + 1 : qs].lstrip().startswith("#"):
            continue
        i = _skip_ws(clean, me)
        if i < n and clean[i] == "<":
            if (i := match_delim(clean, i, "<", ">")) < 0:
                continue
            i = _skip_ws(clean, i)
        if i < n and clean[i] == "(":
            rp = match_delim(clean, i, "(", ")")
            if rp > 0 and DECL_AFTER_RE.match(clean, rp):
                out.append(
                    (
                        "launch",
                        m.group(0),
                        clean.count("\n", 0, qs) + 1,
                        count_params(clean[i + 1 : rp - 1]),
                    )
                )
    return out


def strip_comments(raw: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        s = m.group(0)
        return (" " + "\n" * s.count("\n") + " ") if s.startswith(("//", "/*")) else s

    return COMMENT_STR_RE.sub(_repl, raw)


def bad_lines(path: Path, raw: str, pat: re.Pattern[str], msg: str) -> list[str]:
    hits = (
        [f"{path}:{n}:{ln}" for n, ln in enumerate(raw.split("\n"), 1) if pat.search(ln)]
        if pat.search(raw)
        else []
    )
    return [*hits, f"FAIL: {msg}"] if hits else []


def _strip_py_comments_and_strings(raw: str) -> str:
    """Blank out Python comments/strings while preserving offsets and newlines."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(raw).readline))
    except (tokenize.TokenError, IndentationError):
        return raw
    lines = raw.splitlines(keepends=True)
    offsets = [0]
    for ln in lines:
        offsets.append(offsets[-1] + len(ln))
    chars = list(raw)
    for tok in toks:
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            continue
        (sr, sc), (er, ec) = tok.start, tok.end
        start = offsets[sr - 1] + sc
        end = offsets[er - 1] + ec
        for i in range(start, min(end, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)
