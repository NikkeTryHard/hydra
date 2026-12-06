#!/usr/bin/env bash
# Automated CTest & pre-commit hygiene gate for hydra3_cpp/:
#   1. <=900-line legacy cap and <=600-line cap for non-legacy files
#   2. clang-format compliance
#   3. zero unapproved warning-suppression pragmas
#   4. no sm_100 tcgen05 instructions in hydra3_cpp/cuda/
#   5. <=10 parameters on non-legacy __global__ kernels and launch_* functions
#   6. no raw hand-typed FP8 scale-slot formulas outside slot_layout.hpp
set -euo pipefail

REPO_ROOT="${1:-$(git rev-parse --show-toplevel)}"
REPO_ROOT="${REPO_ROOT%/}"
MAX_LINES="${HYDRA3_MAX_FILE_LINES:-900}"
NEW_FILE_MAX_LINES="${HYDRA3_NEW_FILE_MAX_LINES:-600}"
MAX_KERNEL_PARAMS="${HYDRA3_MAX_KERNEL_PARAMS:-10}"
TARGET_DIR="${REPO_ROOT}/hydra3_cpp"
LEGACY_FILES_LIST="${REPO_ROOT}/hydra3_cpp/tests/hygiene_legacy_files.txt"
LEGACY_ARG_EXEMPT_LIST="${REPO_ROOT}/hydra3_cpp/tests/hygiene_legacy_arg_exempt.txt"

if [[ ! -d "$TARGET_DIR" ]]; then
    echo "ERROR: directory not found: $TARGET_DIR" >&2
    exit 2
fi
if [[ ! -f "$LEGACY_FILES_LIST" ]]; then
    echo "ERROR: legacy file allowlist not found: $LEGACY_FILES_LIST" >&2
    exit 2
fi
if [[ ! -f "$LEGACY_ARG_EXEMPT_LIST" ]]; then
    echo "ERROR: legacy kernel-arg allowlist not found: $LEGACY_ARG_EXEMPT_LIST" >&2
    exit 2
fi

mapfile -t FILES < <(
    find "$TARGET_DIR" -type f \
        \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.hpp' \) \
        | sort
)

if (( ${#FILES[@]} == 0 )); then
    echo "ERROR: no source files found under $TARGET_DIR" >&2
    exit 2
fi

FAIL=0

# 1 & 1b. File-length caps (<=900 legacy hard cap, <=600 for non-legacy files).
declare -A LEGACY_FILES=()
while IFS= read -r line; do
    line="${line%%#*}"
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" ]] && continue
    LEGACY_FILES["$line"]=1
done < "$LEGACY_FILES_LIST"

for f in "${FILES[@]}"; do
    lines="$(wc -l < "$f")"
    rel="${f#"${REPO_ROOT}/"}"
    if (( lines > MAX_LINES )); then
        echo "FAIL: file exceeds ${MAX_LINES}-line cap: ${rel} (${lines} lines)" >&2
        FAIL=1
    elif (( lines > NEW_FILE_MAX_LINES )) && [[ -z "${LEGACY_FILES[$rel]+x}" ]]; then
        echo "FAIL: non-legacy file exceeds ${NEW_FILE_MAX_LINES}-line cap: ${rel} (${lines} lines)" >&2
        FAIL=1
    fi
done

# 2. Formatting check via clang-format.
CLANG_FORMAT="${CLANG_FORMAT:-$(command -v clang-format || true)}"
if [[ -z "$CLANG_FORMAT" ]]; then
    echo "ERROR: clang-format not found" >&2
    exit 1
fi
if ! "$CLANG_FORMAT" --dry-run --Werror "${FILES[@]}"; then
    echo "FAIL: clang-format drift detected in hydra3_cpp/" >&2
    FAIL=1
fi

# 3. Block warning-suppression pragmas that hide defects.
for f in "${FILES[@]}"; do
    if grep -En '#pragma[[:space:]]+(GCC|clang)[[:space:]]+diagnostic[[:space:]]+ignored|#pragma[[:space:]]+nv_diag_suppress' "$f" >&2; then
        rel="${f#"${REPO_ROOT}/"}"
        echo "FAIL: unapproved warning-suppression pragma in ${rel}" >&2
        FAIL=1
    fi
done

# 4. Block non-portable sm_100 tcgen05 instructions in sm_90a/sm_120a CUDA sources.
for f in "${FILES[@]}"; do
    if [[ "$f" == "${REPO_ROOT}/hydra3_cpp/cuda/"* ]] && grep -En '\btcgen05\b' "$f" >&2; then
        rel="${f#"${REPO_ROOT}/"}"
        echo "FAIL: forbidden tcgen05 instruction in ${rel}" >&2
        FAIL=1
    fi
done

# 5 & 6. Kernel/launch parameter cap (<=10) and centralized FP8 scale-slot check.
PYTHON3="${PYTHON3:-$(command -v python3 || true)}"
if [[ -z "$PYTHON3" ]]; then
    echo "ERROR: python3 not found" >&2
    exit 1
fi

if ! "$PYTHON3" - "$REPO_ROOT" "$LEGACY_ARG_EXEMPT_LIST" "$MAX_KERNEL_PARAMS" <<'PY'
import pathlib
import re
import sys

repo_root = pathlib.Path(sys.argv[1])
exempt_path = pathlib.Path(sys.argv[2])
max_params = int(sys.argv[3])
target_dir = repo_root / "hydra3_cpp"

COMMENT_STR_RE = re.compile(
    r'R"([^\s()\\]{0,16})\(.*?\)\1"|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',
    re.DOTALL,
)
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
LAST_IDENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*$")
LAUNCH_RE = re.compile(r"(?:[A-Za-z_][A-Za-z0-9_]*::)*\b(launch_[A-Za-z0-9_]+)\b")
DECL_AFTER_RE = re.compile(
    r"^(?:(?:const|noexcept(?:\s*\([^)]*\))?|override|final|\[\[[^\]]*\]\])\s*)*"
    r"(?:->\s*[^{;]+?)?([;{])"
)
KERNEL_ATTR_MACROS = {
    "__launch_bounds__",
    "__cluster_dims__",
    "__maxnreg__",
    "__attribute__",
    "__declspec",
    "alignas",
}
NON_TYPE_WORDS = {
    "return", "if", "else", "while", "for", "switch", "case", "do", "try",
    "throw", "delete", "new", "sizeof", "alignof", "decltype", "co_return",
    "co_await", "and", "or", "not", "namespace", "using", "typedef",
}
FP8_FORMULA_RES = [
    re.compile(r"depth\s*\*\s*4\s*\+\s*5"),
    re.compile(r"depth\s*\*\s*5\s*\+\s*5"),
    re.compile(r"\b5U?\s*\*\s*(?:static_cast<[^>]+>\s*\()?(?:cfg\.depth|L)\)?\s*\+\s*5"),
    re.compile(r"\b9U?\s*\*\s*(?:L|cfg\.depth)\s*\+\s*6"),
]
SLOT_LAYOUT_REL = "hydra3_cpp/include/hydra3/slot_layout.hpp"


def strip_comments_and_strings(text: str) -> str:
    return COMMENT_STR_RE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def skip_balanced(s: str, i: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def ends_with_template_type(before: str) -> bool:
    depth = 0
    i = len(before) - 1
    while i >= 0:
        c = before[i]
        if c == ">":
            depth += 1
        elif c == "<":
            depth -= 1
            if depth == 0:
                prefix = before[:i].rstrip()
                return bool(prefix) and (prefix[-1].isalnum() or prefix[-1] == "_")
        i -= 1
    return False


def count_params(param_str: str) -> int:
    s = param_str.strip()
    if not s or s == "void":
        return 0
    depth_paren = 0
    depth_angle = 0
    depth_brace = 0
    depth_bracket = 0
    count = 1
    n = len(s)
    for i, c in enumerate(s):
        if c == "(":
            depth_paren += 1
        elif c == ")":
            depth_paren = max(0, depth_paren - 1)
        elif c == "{":
            depth_brace += 1
        elif c == "}":
            depth_brace = max(0, depth_brace - 1)
        elif c == "[":
            depth_bracket += 1
        elif c == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif c == "<" and depth_paren == 0 and depth_brace == 0 and depth_bracket == 0:
            if (i + 1 < n and s[i + 1] in "<=") or (i > 0 and s[i - 1] == "<"):
                continue
            depth_angle += 1
        elif c == ">" and depth_paren == 0 and depth_brace == 0 and depth_bracket == 0:
            if (i + 1 < n and s[i + 1] in ">=") or (i > 0 and s[i - 1] in "->"):
                continue
            if depth_angle > 0:
                depth_angle -= 1
        elif c == "," and depth_paren == 0 and depth_angle == 0 and depth_brace == 0 and depth_bracket == 0:
            count += 1
    return count


def find_kernel_and_launch_signatures(clean: str) -> list[tuple[str, str, int, int]]:
    results: list[tuple[str, str, int, int]] = []
    n = len(clean)

    for m in re.finditer(r"\b__global__\b", clean):
        line = clean.count("\n", 0, m.start()) + 1
        line_start = clean.rfind("\n", 0, m.start()) + 1
        if clean[line_start : m.start()].lstrip().startswith("#"):
            continue
        i = m.end()
        last_ident = ""
        found_lparen = -1
        while i < n:
            while i < n and clean[i].isspace():
                i += 1
            if i >= n:
                break
            c = clean[i]
            if c in ";{}":
                break
            if c == "[":
                if i + 1 < n and clean[i + 1] == "[":
                    end_attr = clean.find("]]", i + 2)
                    if end_attr == -1:
                        break
                    i = end_attr + 2
                    continue
                break
            if c == "<":
                nxt = skip_balanced(clean, i, "<", ">")
                if nxt == -1:
                    break
                i = nxt
                continue
            if c == "(":
                if last_ident in KERNEL_ATTR_MACROS:
                    nxt = skip_balanced(clean, i, "(", ")")
                    if nxt == -1:
                        break
                    i = nxt
                    last_ident = ""
                    continue
                found_lparen = i
                break
            m_tok = IDENT_RE.match(clean, i)
            if m_tok:
                last_ident = m_tok.group(0)
                i = m_tok.end()
                continue
            i += 1
        if found_lparen != -1:
            end_p = skip_balanced(clean, found_lparen, "(", ")")
            if end_p != -1:
                params = clean[found_lparen + 1 : end_p - 1]
                results.append(("__global__", last_ident or "<anon>", line, count_params(params)))

    for m in LAUNCH_RE.finditer(clean):
        line = clean.count("\n", 0, m.start()) + 1
        line_start = clean.rfind("\n", 0, m.start()) + 1
        if clean[line_start : m.start()].lstrip().startswith("#"):
            continue
        before = clean[: m.start()].rstrip()
        if not before or before.endswith("->") or before.endswith("::"):
            continue
        last_ch = before[-1]
        if not (last_ch.isalnum() or last_ch in "_*&>"):
            continue
        if last_ch == ">" and not ends_with_template_type(before):
            continue
        m_prev = LAST_IDENT_RE.search(before)
        if m_prev and m_prev.group(1) in NON_TYPE_WORDS:
            continue
        i = m.end()
        while i < n and clean[i].isspace():
            i += 1
        if i < n and clean[i] == "<":
            i = skip_balanced(clean, i, "<", ">")
            if i == -1:
                continue
            while i < n and clean[i].isspace():
                i += 1
        if i >= n or clean[i] != "(":
            continue
        end_p = skip_balanced(clean, i, "(", ")")
        if end_p == -1:
            continue
        after = clean[end_p:].lstrip()
        if not DECL_AFTER_RE.match(after):
            continue
        params = clean[i + 1 : end_p - 1]
        results.append(("launch", m.group(1), line, count_params(params)))

    return results


arg_exempt: set[str] = set()
for raw_line in exempt_path.read_text(encoding="utf-8").splitlines():
    entry = raw_line.split("#", 1)[0].strip()
    if entry:
        arg_exempt.add(entry)

failed = False
exts = {".cu", ".cuh", ".cpp", ".hpp"}
all_files = sorted(p for p in target_dir.rglob("*") if p.is_file() and p.suffix in exts)

for path in all_files:
    rel = path.relative_to(repo_root).as_posix()
    clean = strip_comments_and_strings(path.read_text(encoding="utf-8", errors="replace"))

    if path.suffix in {".cu", ".cuh"} and rel not in arg_exempt:
        for kind, name, line, cnt in find_kernel_and_launch_signatures(clean):
            if cnt > max_params:
                print(
                    f"FAIL: {rel}:{line}: {kind} {name} has {cnt} parameters "
                    f"(cap <= {max_params}; pack into a named struct)",
                    file=sys.stderr,
                )
                failed = True

    if rel != SLOT_LAYOUT_REL:
        for pat in FP8_FORMULA_RES:
            for match in pat.finditer(clean):
                line = clean.count("\n", 0, match.start()) + 1
                print(
                    f"FAIL: {rel}:{line}: raw FP8 scale-slot formula '{match.group(0)}' "
                    f"(use hydra3/slot_layout.hpp helpers)",
                    file=sys.stderr,
                )
                failed = True

sys.exit(1 if failed else 0)
PY
then
    FAIL=1
fi

if (( FAIL != 0 )); then
    exit 1
fi

echo "OK: ${#FILES[@]} files passed <=${MAX_LINES}/${NEW_FILE_MAX_LINES}-line caps, clang-format, pragma, tcgen05, <=${MAX_KERNEL_PARAMS}-param, and slot_layout hygiene"
