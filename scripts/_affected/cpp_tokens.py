"""C++23/CUDA lexer, GTest span parser, and GTest filter matcher."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_HWS_RE = re.compile(r"[ \t\v\f]+")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUM_RE = re.compile(r"(?:\d|\.\d)(?:[eEpP][+-]|'[0-9A-Za-z_]|[0-9A-Za-z_.])*")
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
