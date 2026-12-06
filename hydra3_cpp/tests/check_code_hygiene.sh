#!/usr/bin/env bash
# Automated CTest hygiene gate enforcing file-length caps, clang-format
# compliance, and zero unapproved warning suppressions in hydra3_cpp/.
set -euo pipefail

REPO_ROOT="${1:-$(git rev-parse --show-toplevel)}"
MAX_LINES="${HYDRA3_MAX_FILE_LINES:-900}"
TARGET_DIR="${REPO_ROOT}/hydra3_cpp"

if [[ ! -d "$TARGET_DIR" ]]; then
    echo "ERROR: directory not found: $TARGET_DIR" >&2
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

# 1. File-length cap (prevents god files from re-entering the codebase).
for f in "${FILES[@]}"; do
    lines="$(wc -l < "$f")"
    if (( lines > MAX_LINES )); then
        rel="${f#"${REPO_ROOT}/"}"
        echo "FAIL: file exceeds ${MAX_LINES}-line cap: ${rel} (${lines} lines)" >&2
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

if (( FAIL != 0 )); then
    exit 1
fi

echo "OK: ${#FILES[@]} files passed <=${MAX_LINES}-line cap, clang-format, pragma, and tcgen05 hygiene"
