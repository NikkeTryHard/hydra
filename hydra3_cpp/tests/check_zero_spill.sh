#!/usr/bin/env bash
# Automated CTest gate enforcing AGENTS.md hot-kernel STACK: 0 invariant via cuobjdump.
# Supports single- and multi-arch fatbins via --require-archs / --forbid-archs and
# arch-qualified patterns (e.g. sm_90a:my_kernel or sm_120a:my_kernel).
set -euo pipefail

REQUIRE_ARCHS_CSV=""
FORBID_ARCHS_CSV=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --require-archs=*)
      REQUIRE_ARCHS_CSV="${1#*=}"
      shift
      ;;
    --forbid-archs=*)
      FORBID_ARCHS_CSV="${1#*=}"
      shift
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "ERROR: unknown option '$1'" >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -lt 1 ]]; then
  echo "usage: $0 [--require-archs=a,b] [--forbid-archs=c,d] <cuda-binary-or-archive> [kernel-substring ...]" >&2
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

declare -a REC_ARCHS=()
declare -a REC_FUNCS=()
declare -a REC_REGS=()
declare -a REC_STACKS=()
declare -a REC_SMEMS=()
declare -A SEEN_ARCH_MAP=()
declare -A CODE_ARCH_MAP=()

cur_arch="unknown"
pending_func=""
while IFS= read -r line; do
  if [[ "$line" =~ arch[[:space:]]*=[[:space:]]*([^,[:space:]]+) ]]; then
    cur_arch="${BASH_REMATCH[1]}"
    SEEN_ARCH_MAP["$cur_arch"]=1
    pending_func=""
  elif [[ "$line" =~ Function[[:space:]]+(.+):[[:space:]]*$ ]]; then
    pending_func="${BASH_REMATCH[1]}"
  elif [[ -n "$pending_func" && "$line" == *"REG:"* ]]; then
    reg="$(echo "$line" | sed -n 's/.*REG:\([0-9]\+\).*/\1/p')"
    stack="$(echo "$line" | sed -n 's/.*STACK:\([0-9]\+\).*/\1/p')"
    smem="$(echo "$line" | sed -n 's/.*SHARED:\([0-9]\+\).*/\1/p')"
    REC_ARCHS+=("$cur_arch")
    REC_FUNCS+=("$pending_func")
    REC_REGS+=("${reg:-?}")
    REC_STACKS+=("${stack:-}")
    REC_SMEMS+=("${smem:-?}")
    CODE_ARCH_MAP["$cur_arch"]=1
    pending_func=""
  fi
done <<< "$DUMP"

FAIL=0

if [[ -n "$FORBID_ARCHS_CSV" ]]; then
  IFS=',' read -ra _forbid_arr <<< "$FORBID_ARCHS_CSV"
  for fa in "${_forbid_arr[@]}"; do
    [[ -z "$fa" ]] && continue
    if [[ -n "${SEEN_ARCH_MAP[$fa]:-}" || -n "${CODE_ARCH_MAP[$fa]:-}" ]]; then
      echo "FAIL: forbidden arch '$fa' present in $TARGET" >&2
      FAIL=1
    fi
  done
fi

declare -a CHECK_ARCHS=()
if [[ -n "$REQUIRE_ARCHS_CSV" ]]; then
  IFS=',' read -ra _req_arr <<< "$REQUIRE_ARCHS_CSV"
  for ra in "${_req_arr[@]}"; do
    [[ -z "$ra" ]] && continue
    if [[ -z "${CODE_ARCH_MAP[$ra]:-}" ]]; then
      echo "FAIL: required code-bearing arch '$ra' missing from $TARGET" >&2
      FAIL=1
    fi
    CHECK_ARCHS+=("$ra")
  done
else
  for ca in "${!CODE_ARCH_MAP[@]}"; do
    CHECK_ARCHS+=("$ca")
  done
fi

MATCHED_ANY=0
check_one_arch_pattern() {
  local req_arch="$1"
  local pat="$2"
  local found=0
  local i
  for (( i = 0; i < ${#REC_FUNCS[@]}; ++i )); do
    if [[ "${REC_ARCHS[$i]}" == "$req_arch" && "${REC_FUNCS[$i]}" == *"$pat"* ]]; then
      found=1
      MATCHED_ANY=1
      local func="${REC_FUNCS[$i]}"
      local reg="${REC_REGS[$i]}"
      local stack="${REC_STACKS[$i]}"
      local smem="${REC_SMEMS[$i]}"
      if [[ -z "$stack" ]]; then
        echo "FAIL [${req_arch}]: could not parse STACK for $func" >&2
        FAIL=1
      elif (( stack != 0 )); then
        echo "FAIL [${req_arch}]: SPILL DETECTED in $func -> REG:$reg STACK:$stack SHARED:$smem" >&2
        FAIL=1
      else
        echo "OK [${req_arch}]: $func -> REG:$reg STACK:0 SHARED:$smem"
      fi
    fi
  done
  if (( found == 0 )); then
    echo "FAIL [${req_arch}]: required hot kernel pattern '$pat' not found in $TARGET" >&2
    FAIL=1
  fi
}

for raw_pat in "${PATTERNS[@]}"; do
  if [[ "$raw_pat" == *:* ]]; then
    target_arch="${raw_pat%%:*}"
    sub_pat="${raw_pat#*:}"
    if [[ -n "${CODE_ARCH_MAP[$target_arch]:-}" ]]; then
      check_one_arch_pattern "$target_arch" "$sub_pat"
    else
      echo "SKIP [${target_arch}]: arch not built in $TARGET for pattern '$sub_pat'"
    fi
  else
    for ca in "${CHECK_ARCHS[@]}"; do
      check_one_arch_pattern "$ca" "$raw_pat"
    done
  fi
done

if (( MATCHED_ANY == 0 || FAIL != 0 )); then
  exit 1
fi
echo "OK: all ${#PATTERNS[@]} hot-kernel patterns passed STACK: 0 gate in $TARGET (arches: ${CHECK_ARCHS[*]})"
