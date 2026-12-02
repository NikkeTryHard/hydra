#!/usr/bin/env bash
# Automated CTest gate enforcing AGENTS.md hot-kernel STACK: 0 invariant via cuobjdump.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <cuda-binary-or-archive> [kernel-substring ...]" >&2
  exit 2
fi

TARGET="$1"
shift

CUOBJDUMP="${CUOBJDUMP:-/opt/cuda/bin/cuobjdump}"
if [[ ! -x "$CUOBJDUMP" ]]; then
  CUOBJDUMP="$(command -v cuobjdump || true)"
fi
if [[ -z "$CUOBJDUMP" || ! -x "$CUOBJDUMP" ]]; then
  echo "ERROR: cuobjdump not found" >&2
  exit 1
fi

if [[ $# -gt 0 ]]; then
  PATTERNS=("$@")
else
  # Default AGENTS.md MahCu hot kernels
  PATTERNS=(
    "self_play_hot_kernel"
    "observe_warp_kernel"
    "packet_warp_kernel"
    "lookahead_kernel"
    "fast_yaku_discard_kernel"
    "fast_init_reset_kernel"
    "fast_round_reset_kernel"
  )
fi

DUMP="$("$CUOBJDUMP" --dump-resource-usage "$TARGET")"

FAIL=0
MATCHED_ANY=0
for pat in "${PATTERNS[@]}"; do
  found=0
  while IFS= read -r line; do
    if [[ "$line" == *"Function "*"$pat"* ]]; then
      func="${line#*Function }"
      func="${func%:}"
      read -r res_line || true
      found=1
      MATCHED_ANY=1
      stack="$(echo "$res_line" | sed -n 's/.*STACK:\([0-9]\+\).*/\1/p')"
      regs="$(echo "$res_line" | sed -n 's/.*REG:\([0-9]\+\).*/\1/p')"
      smem="$(echo "$res_line" | sed -n 's/.*SHARED:\([0-9]\+\).*/\1/p')"
      if [[ -z "$stack" ]]; then
        echo "FAIL: could not parse STACK for $func ($res_line)" >&2
        FAIL=1
      elif (( stack != 0 )); then
        echo "FAIL: SPILL DETECTED in $func -> REG:$regs STACK:$stack SHARED:$smem" >&2
        FAIL=1
      else
        echo "OK: $func -> REG:$regs STACK:0 SHARED:$smem"
      fi
    fi
  done <<< "$DUMP"
  if (( found == 0 )); then
    echo "FAIL: required hot kernel pattern '$pat' not found in $TARGET" >&2
    FAIL=1
  fi
done

if (( MATCHED_ANY == 0 || FAIL != 0 )); then
  exit 1
fi
echo "OK: all ${#PATTERNS[@]} hot-kernel patterns passed STACK: 0 gate in $TARGET"
