#!/usr/bin/env bash
# Sequential GPU compute-sanitizer memcheck and racecheck gate for MahCu and Hydra3 NN suites.
set -euo pipefail

BUILD_DIR="${1:-}"
ASSETS_DIR="${2:-}"
if [[ -z "$BUILD_DIR" || -z "$ASSETS_DIR" ]]; then
    echo "Usage: $0 <build_dir> <assets_dir> [--full]" >&2
    exit 2
fi
shift 2

FULL=0
for arg in "$@"; do
    case "$arg" in
        --full) FULL=1 ;;
        *)
            echo "ERROR: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

if [[ -x /opt/cuda/bin/compute-sanitizer ]]; then
    SANITIZER=/opt/cuda/bin/compute-sanitizer
else
    SANITIZER="$(command -v compute-sanitizer || true)"
fi
if [[ -z "$SANITIZER" || ! -x "$SANITIZER" ]]; then
    echo "ERROR: compute-sanitizer not found" >&2
    exit 1
fi

run_memcheck() {
    local label="$1"
    shift
    if [[ ! -x "$1" ]]; then
        echo "ERROR: executable not found: $1" >&2
        exit 2
    fi
    echo "[compute-sanitizer:memcheck] ${label}"
    "$SANITIZER" --tool memcheck --error-exitcode=1 "$@"
}

run_racecheck() {
    local label="$1"
    shift
    if [[ ! -x "$1" ]]; then
        echo "ERROR: executable not found: $1" >&2
        exit 2
    fi
    echo "[compute-sanitizer:racecheck] ${label}"
    "$SANITIZER" --tool racecheck --racecheck-report=hazard --error-exitcode=1 "$@"
}

run_memcheck "mahcu_cuda_parity" "${BUILD_DIR}/mahcu/cuda/mahcu_cuda_parity" "${ASSETS_DIR}"
run_memcheck "hydra3_gtest_v7" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_v7" --gtest_brief=1
run_memcheck "hydra3_gtest_v7_rl" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_v7_rl" --gtest_brief=1
run_memcheck "hydra3_gtest_scorer_opt" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_scorer_opt" --gtest_brief=1
run_memcheck "hydra3_gtest_scorer_mlp" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_scorer_mlp" --gtest_brief=1
run_memcheck "hydra3_gtest_ln" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_ln" --gtest_brief=1
run_memcheck "hydra3_gtest_attn" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_attn" --gtest_brief=1
run_memcheck "hydra3_gtest_mxfp8" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_mxfp8" --gtest_brief=1
run_memcheck "hydra3_gtest_v8_kernels" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_v8_kernels" --gtest_brief=1
run_memcheck "hydra3_gtest_g4" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_g4" --gtest_brief=1
run_memcheck "hydra3_gtest_g4_wave3" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_g4_wave3" --gtest_brief=1

run_racecheck "hydra3_gtest_v7" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_v7" --gtest_brief=1
run_racecheck "hydra3_gtest_scorer_opt" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_scorer_opt" --gtest_brief=1
run_racecheck "hydra3_gtest_ln" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_ln" --gtest_brief=1
run_racecheck "hydra3_gtest_attn" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_attn" --gtest_brief=1
run_racecheck "hydra3_gtest_mxfp8" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_mxfp8" --gtest_brief=1
run_racecheck "hydra3_gtest_v8_kernels" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_v8_kernels" --gtest_brief=1
run_racecheck "hydra3_gtest_g4" "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_g4" --gtest_brief=1
run_racecheck "hydra3_gtest_g4_wave3 (custom kernels)" \
    "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_g4_wave3" \
    --gtest_brief=1 \
    "--gtest_filter=G4Wave3.AttnBwdFp8G1G4Parity:G4Wave3.ScorerEditBwdW512G4Parity"
run_racecheck "hydra3_gtest_v7_rl (custom kernels)" \
    "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_v7_rl" \
    --gtest_brief=1 \
    "--gtest_filter=V7RlTest.TokenPackRoundTripV7:V7RlTest.GaeEasyPpoAtaraxosAndAnchorKl:V7RlTest.ChordParabolicAndBcEvalMetrics:BcUpgradeTest.RichBcEvalMetricsPerActionAndValueCalibration:BcUpgradeTest.BcStateJsonBackwardCompatRoundTrip:BcUpgradeTest.PpoRolloutDiagCollect:BcUpgradeTest.PpoRolloutDiagRichSplitAndDefense:BcUpgradeTest.ExactAnalyticAnchorKlLossAndGrad"

if (( FULL == 1 )); then
    run_racecheck "hydra3_gtest_scorer_mlp (--full)" \
        "${BUILD_DIR}/hydra3_cpp/hydra3_gtest_scorer_mlp" --gtest_brief=1
fi

echo "OK: GPU compute-sanitizer memcheck and racecheck passed"
