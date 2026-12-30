#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>

#include "cublas_plan_h100_helpers.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "shared/cublas_internal.hpp"

namespace hydra3::detail {

[[nodiscard]] std::int32_t active_h100_cublas_sm_count_target() noexcept {
    // Opt-in Hopper SM-count cap for cuBLASLt plans so 4x H100 DDP can A/B test
    // CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET (e.g. 112/110 vs 114) without touching
    // default 1x H100, Generic (RTX 5070), or BlackwellG4 behavior.
    //   0 / unset: disabled (default 100% no-op)
    //   1:         prof.sm_count - query_h100_ddp_reserved_sms() when reserved > 0
    //   N >= 2:    explicit Hopper SM target clamped to [1, prof.sm_count]
    static const int kMode = []() noexcept -> int {
        int parsed = 0;
        if (!parse_env_number("HYDRA3_H100_CUBLAS_SM_TARGET", parsed) || parsed <= 0) {
            return 0;
        }
        return parsed;
    }();
    if (kMode <= 0) {
        return 0;
    }
    const DeviceProfile& prof = query_device_profile();
    if (!prof.is_h100) {
        return 0;
    }
    if (kMode == 1) {
        const int reserved = query_h100_ddp_reserved_sms();
        if (reserved <= 0) {
            return 0;
        }
        return static_cast<std::int32_t>(std::max(1, prof.sm_count - reserved));
    }
    return static_cast<std::int32_t>(std::clamp(kMode, 1, prof.sm_count));
}

[[nodiscard]] bool cublas_select_plan_candidate(
    const CublasProbeInput& in,
    const cublasLtMatmulHeuristicResult_t* results,
    int found,
    bool reject_streamk,
    cublasLtMatmulAlgo_t& out_algo,
    std::size_t& out_ws
) {
    const DeviceProfile& prof = query_device_profile();
    const bool tall_k_dw = is_tall_k_dw(*in.key, prof);
    const bool h100_det_rl =
        prof.is_h100 && !in.allow_inplace && is_h100_det_rl_dtype(in.key->dtype);
    const bool h100_det_fp32 =
        prof.is_h100 && !in.allow_inplace && is_h100_det_fp32_eval_shape(*in.key);
    const bool h100_det_cached = h100_det_rl || h100_det_fp32;
    if (h100_det_cached && lookup_h100_det_plan(in, out_algo, out_ws)) {
        return true;
    }
    // In deterministic Stage-2 RL (allow_inplace == false), restrict timed tall-K dW autotuning
    // to canonical steady-state encoder K >= 8192 (e.g. B=256/512/1024 x 39) so small scorer
    // buckets and one-off tail microbatches (b_tail = n_dec % 512) avoid mid-gen stalls while
    // Stage-1A BC (allow_inplace == true) is 100% untouched.
    const bool eff_tall_k_dw = h100_det_rl
        ? (tall_k_dw && (in.key->k >= 8192) && is_h100_det_rl_hot_batch_dim(in.key->k))
        : tall_k_dw;
    const bool h100_det_timed = !in.fast_probe &&
        ((h100_det_rl && (eff_tall_k_dw || is_h100_det_autotune_shape(*in.key))) || h100_det_fp32);
    if (in.fast_probe || (!in.allow_inplace && !eff_tall_k_dw && !h100_det_timed)) {
        const bool ok =
            cublas_pick_fast_candidate(in, results, found, reject_streamk, out_algo, out_ws);
        if (ok && h100_det_cached) {
            store_h100_det_plan(in, out_algo, out_ws);
        }
        return ok;
    }
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    ScopeGuard ev_guard{[&]() noexcept {
        if (ev1 != nullptr) {
            (void)cudaEventDestroy(ev1);
        }
        if (ev0 != nullptr) {
            (void)cudaEventDestroy(ev0);
        }
    }};
    cuda_check(cudaEventCreate(&ev0), "probe event create 0");
    cuda_check(cudaEventCreate(&ev1), "probe event create 1");
    ProbeSweepState st{in, prof, ev0, ev1, results, found, -1, reject_streamk};
    const bool use_ws_cap = (splitk_compute_type_ws_cap(prof) > 0U);
    if (use_ws_cap) {
        bool any_under_cap = false;
        for (int i = 0; i < found; ++i) {
            if (st.allowed(results[i], st.ws_limit(get_algo_reduction_scheme(results[i].algo)))) {
                any_under_cap = true;
                break;
            }
        }
        st.enforce_cap = any_under_cap;
    }
    for (int i = 0; i < found; ++i) {
        const std::uint32_t red =
            (prof.is_h100 || use_ws_cap) ? get_algo_reduction_scheme(results[i].algo) : kRedNone;
        const std::size_t ws_lim = st.ws_limit(red);
        if (st.allowed(results[i], ws_lim) &&
            st.try_score(results[i].algo, results[i].workspaceSize, red)) {
            st.best_idx = i;
        }
    }
    if (st.best_idx < 0) {
        return false;
    }
    if (!h100_det_fp32) {
        sweep_splitk(st);
        sweep_hopper_clusters(st);
    }
    probe_hopper_cta_swizzle(st);
    out_algo = st.best_algo;
    out_ws = st.best_ws;
    if (h100_det_cached) {
        store_h100_det_plan(in, out_algo, out_ws);
    }
    return true;
}

[[nodiscard]] int cublas_query_plan_heuristics(
    const CublasProbeInput& probe_in,
    cudaDataType_t out_dt,
    cublasLtMatmulHeuristicResult_t* results,
    int max_results
) {
    const DeviceProfile& prof = query_device_profile();
    const bool tall_k_dw = is_tall_k_dw(*probe_in.key, prof);
    const bool h100_det_rl =
        prof.is_h100 && !probe_in.allow_inplace && is_h100_det_rl_dtype(probe_in.key->dtype);
    const bool h100_det_fp32 =
        prof.is_h100 && !probe_in.allow_inplace && is_h100_det_fp32_eval_shape(*probe_in.key);
    const bool eff_tall_k_dw = h100_det_rl
        ? (tall_k_dw && (probe_in.key->k >= 8192) && is_h100_det_rl_hot_batch_dim(probe_in.key->k))
        : tall_k_dw;
    if (h100_det_fp32 && !probe_in.fast_probe) {
        // Pure-FP32 sm80_xmma_gemm_f32f32 exposes all distinct FFMA tile families within the
        // top 16 heuristics; capping avoids ~520ms of redundant timed probing during eval.
        return cublas_query_heuristics(
            probe_in,
            probe_in.max_ws,
            kRedMaskAll,
            std::min(16, max_results),
            results
        );
    }
    const bool h100_det_large =
        !probe_in.fast_probe && (h100_det_rl && is_h100_det_autotune_shape(*probe_in.key));
    if (!prof.is_h100 || probe_in.fast_probe || (!eff_tall_k_dw && !h100_det_large)) {
        const int max_cand = probe_in.fast_probe ? 8 : 64;
        // On Blackwell (sm_120) deterministic inference/eval (!allow_inplace), querying with
        // max_ws > 0 can return zero-workspace aid=67 CUTLASS/cuBLASLt kernels whose row
        // accumulation differs by row-index mod 16 (breaking identical-row bit-invariance in
        // paired self-play evaluation). Prefer single-pass max_ws=0 / kRedNone heuristics first
        // for deterministic non-H100 forward shapes, falling back to full max_ws if none exist.
        if (!prof.is_h100 && !probe_in.allow_inplace && !eff_tall_k_dw) {
            const int det_found = cublas_query_heuristics(
                probe_in,
                0U,
                kRedNone,
                std::min(max_cand, max_results),
                results
            );
            if (det_found > 0) {
                return det_found;
            }
        }
        return cublas_query_heuristics(
            probe_in,
            probe_in.max_ws,
            kRedMaskAll,
            std::min(max_cand, max_results),
            results
        );
    }
    // Query A: default reduction mask (0x7) discovers COMPUTE_TYPE split-K & Stream-K.
    int found = cublas_query_heuristics(
        probe_in,
        probe_in.max_ws,
        kRedMaskAll,
        std::min(64, max_results),
        results
    );
    // Query B: zero-workspace NONE discovers Hopper sm90_xmma WGMMA and fine-tile kernels.
    cublasLtMatmulHeuristicResult_t extra_b[32]{};
    const int found_b = cublas_query_heuristics(probe_in, 0U, kRedNone, 32, extra_b);
    found = cublas_append_unique_heuristics(results, found, max_results, extra_b, found_b);
    // Query C: explicit INPLACE discovery for FP32-output dW when in-place reduction is allowed.
    if (tall_k_dw && probe_in.allow_inplace && prof.cublas_probe_inplace_dw &&
        out_dt == CUDA_R_32F) {
        cublasLtMatmulHeuristicResult_t extra_c[16]{};
        const std::size_t inplace_ws = std::min(probe_in.max_ws, std::size_t{4U} * 1024U * 1024U);
        const int found_c = cublas_query_heuristics(probe_in, inplace_ws, kRedInplace, 16, extra_c);
        found = cublas_append_unique_heuristics(results, found, max_results, extra_c, found_c);
    }
    return found;
}

}  // namespace hydra3::detail
