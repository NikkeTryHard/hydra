#include <cublasLt.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72_gh200_gemm_cache_detail.cuh"

namespace hydra3::v72::gh200 {
using namespace gemm_detail;

namespace {

// 64 MiB cached read-modify-write pass to evict GH200's 50 MB L2 before each timed autotune run.
__global__ void __launch_bounds__(
    256,
    4
) v72_gh200_l2_scrub_kernel(uint4* __restrict__ buf, std::size_t n_u4, std::uint32_t salt) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    for (std::size_t i =
             static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
         i < n_u4;
         i += stride) {
        uint4 v = buf[i];
        v.x ^= salt;
        buf[i] = v;
    }
}

}  // namespace

bool autotune_plan_algo(
    cublasLtHandle_t lt_handle,
    void* lt_ws,
    std::size_t lt_ws_bytes,
    const Gh200LtKey& key,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    cudaDataType_t type_c,
    float beta,
    cudaStream_t stream,
    Gh200LtPlan& p
) {
    if (lt_autotune_disabled()) {
        p.autotuned = true;
        return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    p.autotuned = true;

    const bool is_dw = (op_a == CUBLAS_OP_N && op_b == CUBLAS_OP_T);
    const Gh200DeviceSig sig = query_dev_sig(key.dev);
    if (try_load_cached_algo(lt_handle, lt_ws_bytes, sig, key, p)) {
        return true;
    }

    // Multi-query Hopper WGMMA candidate discovery (up to 128 deduplicated candidates):
    //   1) Full MASK=0x7 FIRST (guarantees native Hopper WGMMA 2x1/1x2 cluster & split-K plans
    //      like w_qgkv 128x160_2x1 and dW splitK_NTT are never truncated from the pool)
    //   2) Single-kernel NONE w/ workspace (discovers extra Stream-K / persistent WGMMA plans)
    //   3) Zero-workspace NONE (discovers fine-tile Hopper WGMMA hidden behind workspace plans)
    constexpr int kMaxPool = 128;
    cublasLtMatmulHeuristicResult_t pool[kMaxPool]{};
    int pool_n = 0;
    {
        constexpr int kQ1Max = 64;
        cublasLtMatmulHeuristicResult_t tmp[kQ1Max]{};
        const int n1 =
            query_heuristics_filtered(lt_handle, p, lt_ws_bytes, kRedMaskAll, kQ1Max, tmp);
        pool_n =
            append_unique_heuristics(pool, pool_n, kMaxPool, tmp, n1, lt_ws_bytes, key.in_place_cd);
        const int n2 = query_heuristics_filtered(lt_handle, p, lt_ws_bytes, kRedNone, 32, tmp);
        pool_n =
            append_unique_heuristics(pool, pool_n, kMaxPool, tmp, n2, lt_ws_bytes, key.in_place_cd);
        const int n3 = query_heuristics_filtered(lt_handle, p, 0U, kRedNone, 24, tmp);
        pool_n =
            append_unique_heuristics(pool, pool_n, kMaxPool, tmp, n3, lt_ws_bytes, key.in_place_cd);
    }
    if (pool_n <= 0) {
        return true;
    }

    const std::uint64_t a_cols = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.k : key.m);
    const std::uint64_t b_cols = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.n : key.k);
    const std::size_t a_bytes = static_cast<std::size_t>(key.lda) * a_cols * std::size_t{2U};
    const std::size_t b_bytes = static_cast<std::size_t>(key.ldb) * b_cols * std::size_t{2U};
    const std::size_t c_elem = (type_c == CUDA_R_32F) ? std::size_t{4U} : std::size_t{2U};
    const std::size_t c_bytes =
        static_cast<std::size_t>(key.ldc) * static_cast<std::size_t>(key.n) * c_elem;
    const bool distinct_cd = (key.in_place_cd == 0) && (beta != 0.0F);
    const std::size_t b_off = align_up_256(a_bytes);
    const std::size_t c_off = align_up_256(b_off + b_bytes);
    const std::size_t d_off = distinct_cd ? align_up_256(c_off + c_bytes) : c_off;
    const std::size_t total_bytes = d_off + c_bytes;

    ScopedDeviceBuf d_buf{stream};
    if (!d_buf.alloc(total_bytes)) {
        return true;
    }
    // 64 MiB L2-eviction scrub buffer (>50 MB GH200 L2) so candidates are scored on true cold L2.
    constexpr std::size_t kScrubBytes = std::size_t{64U} << 20U;
    constexpr std::size_t kScrubU4 = kScrubBytes / sizeof(uint4);
    ScopedDeviceBuf d_scrub{stream};
    if (d_scrub.alloc(kScrubBytes)) {
        (void)cudaMemsetAsync(d_scrub.ptr, 0x5A, kScrubBytes, stream);
    }

    (void)cudaMemsetAsync(d_buf.ptr, 0x3C, c_off, stream);
    (void)cudaMemsetAsync(
        static_cast<std::uint8_t*>(d_buf.ptr) + c_off,
        0,
        total_bytes - c_off,
        stream
    );
    auto* base = static_cast<std::uint8_t*>(d_buf.ptr);
    const void* ta = base;
    const void* tb = base + b_off;
    const void* tc_in = base + c_off;
    void* td_out = base + d_off;

    ScopedCudaEvent e0{};
    ScopedCudaEvent e1{};
    if (!e0.create() || !e1.create()) {
        return true;
    }

    const unsigned int scrub_blocks = static_cast<unsigned int>(std::max(1, sig.sm_count) * 8);
    const float alpha = 1.0F;
    std::uint32_t salt_seq = 1U;

    auto time_cand = [&](const cublasLtMatmulAlgo_t& cand,
                         std::size_t cand_ws,
                         int warm_iters,
                         int timed_iters,
                         float& out_score_ms) -> bool {
        if (cand_ws > lt_ws_bytes || !algo_allowed_for_key(cand, key.in_place_cd)) {
            return false;
        }
        for (int w = 0; w < warm_iters; ++w) {
            if (cublasLtMatmul(
                    lt_handle,
                    p.op_desc,
                    &alpha,
                    ta,
                    p.a_desc,
                    tb,
                    p.b_desc,
                    &beta,
                    tc_in,
                    p.c_desc,
                    td_out,
                    p.c_desc,
                    &cand,
                    lt_ws,
                    lt_ws_bytes,
                    stream
                ) != CUBLAS_STATUS_SUCCESS) {
                (void)cudaStreamSynchronize(stream);
                (void)cudaGetLastError();
                return false;
            }
        }
        (void)cudaStreamSynchronize(stream);
        constexpr int kMaxTimed = 5;
        const int n_it = (timed_iters < kMaxTimed) ? timed_iters : kMaxTimed;
        float samples[kMaxTimed]{};
        for (int it = 0; it < n_it; ++it) {
            if (d_scrub.ptr != nullptr) {
                v72_gh200_l2_scrub_kernel<<<scrub_blocks, 256U, 0U, stream>>>(
                    static_cast<uint4*>(d_scrub.ptr),
                    kScrubU4,
                    salt_seq++
                );
                if (cudaGetLastError() != cudaSuccess) {
                    return false;
                }
            }
            if (cudaEventRecord(e0.ev, stream) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            if (cublasLtMatmul(
                    lt_handle,
                    p.op_desc,
                    &alpha,
                    ta,
                    p.a_desc,
                    tb,
                    p.b_desc,
                    &beta,
                    tc_in,
                    p.c_desc,
                    td_out,
                    p.c_desc,
                    &cand,
                    lt_ws,
                    lt_ws_bytes,
                    stream
                ) != CUBLAS_STATUS_SUCCESS) {
                (void)cudaStreamSynchronize(stream);
                (void)cudaGetLastError();
                return false;
            }
            if (cudaEventRecord(e1.ev, stream) != cudaSuccess ||
                cudaEventSynchronize(e1.ev) != cudaSuccess ||
                cudaEventElapsedTime(&samples[it], e0.ev, e1.ev) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        for (int i = 1; i < n_it; ++i) {
            const float key_v = samples[i];
            int j = i - 1;
            while (j >= 0 && samples[j] > key_v) {
                samples[j + 1] = samples[j];
                --j;
            }
            samples[j + 1] = key_v;
        }
        out_score_ms = samples[n_it / 2] + two_kernel_splitk_penalty_ms(cand);
        return true;
    };

    auto check_cand = [&](const cublasLtMatmulAlgo_t& cand,
                          cublasLtMatmulHeuristicResult_t& chk) noexcept -> bool {
        return cublasLtMatmulAlgoCheck(
                   lt_handle,
                   p.op_desc,
                   p.a_desc,
                   p.b_desc,
                   p.c_desc,
                   p.c_desc,
                   &cand,
                   &chk
               ) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= lt_ws_bytes &&
            algo_allowed_for_key(cand, key.in_place_cd);
    };

    struct RankedCand {
        cublasLtMatmulAlgo_t algo{};
        std::size_t ws_bytes = 0U;
        float score_ms = 1.0e30F;
    };

    constexpr int kTopK = 8;
    RankedCand top[kTopK]{};
    int top_n = 0;

    auto record_top = [&](const cublasLtMatmulAlgo_t& cand, std::size_t cand_ws, float score_ms) {
        for (int i = 0; i < top_n; ++i) {
            if (top[i].ws_bytes == cand_ws &&
                std::memcmp(&top[i].algo, &cand, sizeof(cublasLtMatmulAlgo_t)) == 0) {
                if (score_ms < top[i].score_ms) {
                    top[i].score_ms = score_ms;
                }
                while (i > 0 && top[i].score_ms < top[i - 1].score_ms) {
                    std::swap(top[i], top[i - 1]);
                    --i;
                }
                return;
            }
        }
        if (top_n < kTopK) {
            top[top_n++] = RankedCand{cand, cand_ws, score_ms};
            int i = top_n - 1;
            while (i > 0 && top[i].score_ms < top[i - 1].score_ms) {
                std::swap(top[i], top[i - 1]);
                --i;
            }
        } else if (score_ms < top[kTopK - 1].score_ms) {
            top[kTopK - 1] = RankedCand{cand, cand_ws, score_ms};
            int i = kTopK - 1;
            while (i > 0 && top[i].score_ms < top[i - 1].score_ms) {
                std::swap(top[i], top[i - 1]);
                --i;
            }
        }
    };

    // Stage 1: Cold-L2 3-iter screen over all deduplicated heuristic candidates.
    for (int i = 0; i < pool_n; ++i) {
        float sc = 1.0e30F;
        if (time_cand(pool[i].algo, pool[i].workspaceSize, 1, 3, sc)) {
            record_top(pool[i].algo, pool[i].workspaceSize, sc);
        }
    }
    if (top_n <= 0) {
        return true;
    }

    // Stage 2: Tall-K FP32 dW single-kernel NONE (sk=1) + COMPUTE_TYPE split-K sweep on top bases.
    const bool tall_k_dw =
        is_dw && type_c == CUDA_R_32F && key.k >= 4096 && key.m <= 2048 && key.n <= 2048;
    if (tall_k_dw) {
        cublasLtMatmulAlgo_t sk_bases[4]{};
        int n_sk_bases = 0;
        for (int i = 0; i < top_n && n_sk_bases < 4; ++i) {
            std::int32_t sk_sup = 0;
            if (get_algo_cap(top[i].algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, sk_sup) &&
                sk_sup != 0) {
                sk_bases[n_sk_bases++] = top[i].algo;
            }
        }
        constexpr std::int32_t kSplitKGrid[] = {2, 4, 6, 8, 12, 16, 24, 32};
        for (int bi = 0; bi < n_sk_bases; ++bi) {
            const cublasLtMatmulAlgo_t& base_algo = sk_bases[bi];
            std::int32_t base_sk = 1;
            (void)get_algo_cfg(base_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, base_sk);
            const std::uint32_t base_red = algo_reduction_scheme(base_algo);
            if (base_sk > 1 || base_red != kRedNone) {
                cublasLtMatmulAlgo_t cand = base_algo;
                cublasLtMatmulHeuristicResult_t chk{};
                if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, std::int32_t{1}) &&
                    set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, kRedNone) &&
                    check_cand(cand, chk)) {
                    float sc = 1.0e30F;
                    if (time_cand(cand, chk.workspaceSize, 1, 3, sc)) {
                        record_top(cand, chk.workspaceSize, sc);
                    }
                }
            }
            std::uint32_t rmask = 0U;
            if (get_algo_cap(base_algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, rmask) &&
                (rmask & (kRedComputeType | kRedOutputType)) != 0U) {
                const std::uint32_t sk_red =
                    ((rmask & kRedComputeType) != 0U) ? kRedComputeType : kRedOutputType;
                for (const std::int32_t sk : kSplitKGrid) {
                    if (sk == base_sk && base_red == sk_red) {
                        continue;
                    }
                    cublasLtMatmulAlgo_t cand = base_algo;
                    cublasLtMatmulHeuristicResult_t chk{};
                    if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, sk) &&
                        set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, sk_red) &&
                        check_cand(cand, chk)) {
                        float sc = 1.0e30F;
                        if (time_cand(cand, chk.workspaceSize, 1, 3, sc)) {
                            record_top(cand, chk.workspaceSize, sc);
                        }
                    }
                }
            }
        }
    }

    // Stage 3: Hopper TMA cluster-shape sweep on top 4 finalists + CTA-swizzle probe on leader.
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    {
        constexpr std::uint16_t kClusters[] = {
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_1x1x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x1x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_1x2x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x2x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_4x1x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_1x4x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x4x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_4x2x1),
        };
        cublasLtMatmulAlgo_t cl_bases[4]{};
        const int n_cl_bases = (top_n < 4) ? top_n : 4;
        for (int bi = 0; bi < n_cl_bases; ++bi) {
            cl_bases[bi] = top[bi].algo;
        }
        for (int bi = 0; bi < n_cl_bases; ++bi) {
            std::uint16_t orig_cl = 0U;
            (void)get_algo_cfg(cl_bases[bi], CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, orig_cl);
            for (const std::uint16_t cs : kClusters) {
                if (cs == orig_cl) {
                    continue;
                }
                cublasLtMatmulAlgo_t cand = cl_bases[bi];
                cublasLtMatmulHeuristicResult_t chk{};
                if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, cs) &&
                    check_cand(cand, chk)) {
                    float sc = 1.0e30F;
                    if (time_cand(cand, chk.workspaceSize, 1, 3, sc)) {
                        record_top(cand, chk.workspaceSize, sc);
                    }
                }
            }
        }
    }
#endif
    // Probe supported TMA pipeline stage counts on narrow-K Fwd/dX (e.g. W=256/F=512 K=256..512)
    // where shorter 3-4 stage pipelines can eliminate prologue/epilogue bubbles over default 5-7.
    if (!is_dw && key.k <= 1024) {
        cublasLtMatmulAlgo_t st_bases[2]{};
        const int n_st_bases = (top_n < 2) ? top_n : 2;
        for (int bi = 0; bi < n_st_bases; ++bi) {
            st_bases[bi] = top[bi].algo;
        }
        for (int bi = 0; bi < n_st_bases; ++bi) {
            std::size_t need_bytes = 0U;
            if (cublasLtMatmulAlgoCapGetAttribute(
                    &st_bases[bi],
                    CUBLASLT_ALGO_CAP_STAGES_IDS,
                    nullptr,
                    0U,
                    &need_bytes
                ) != CUBLAS_STATUS_SUCCESS ||
                need_bytes == 0U || (need_bytes % sizeof(std::uint32_t)) != 0U) {
                continue;
            }
            constexpr std::size_t kMaxStagesCap = 32U;
            if (need_bytes > kMaxStagesCap * sizeof(std::uint32_t)) {
                continue;
            }
            std::uint32_t stage_ids[kMaxStagesCap]{};
            std::size_t written = 0U;
            if (cublasLtMatmulAlgoCapGetAttribute(
                    &st_bases[bi],
                    CUBLASLT_ALGO_CAP_STAGES_IDS,
                    stage_ids,
                    need_bytes,
                    &written
                ) != CUBLAS_STATUS_SUCCESS) {
                continue;
            }
            const std::size_t n_stages = written / sizeof(std::uint32_t);
            std::uint32_t orig_st = 0U;
            (void)get_algo_cfg(st_bases[bi], CUBLASLT_ALGO_CONFIG_STAGES_ID, orig_st);
            int tried = 0;
            for (std::size_t si = 0U; si < n_stages && tried < 6; ++si) {
                if (stage_ids[si] == orig_st ||
                    stage_ids[si] == static_cast<std::uint32_t>(CUBLASLT_MATMUL_STAGES_UNDEFINED)) {
                    continue;
                }
                cublasLtMatmulAlgo_t cand = st_bases[bi];
                cublasLtMatmulHeuristicResult_t chk{};
                if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_STAGES_ID, stage_ids[si]) &&
                    check_cand(cand, chk)) {
                    ++tried;
                    float sc = 1.0e30F;
                    if (time_cand(cand, chk.workspaceSize, 1, 3, sc)) {
                        record_top(cand, chk.workspaceSize, sc);
                    }
                }
            }
        }
    }
    {
        cublasLtMatmulAlgo_t sw_bases[2]{};
        const int n_sw_bases = (top_n < 2) ? top_n : 2;
        for (int bi = 0; bi < n_sw_bases; ++bi) {
            sw_bases[bi] = top[bi].algo;
        }
        for (int bi = 0; bi < n_sw_bases; ++bi) {
            std::uint32_t swiz_sup = 0U;
            if (get_algo_cap(sw_bases[bi], CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, swiz_sup) &&
                swiz_sup != 0U) {
                std::uint32_t orig_swiz = 0U;
                (void)get_algo_cfg(sw_bases[bi], CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, orig_swiz);
                const std::uint32_t flipped = (orig_swiz == 0U) ? 1U : 0U;
                cublasLtMatmulAlgo_t cand = sw_bases[bi];
                cublasLtMatmulHeuristicResult_t chk{};
                if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, flipped) &&
                    check_cand(cand, chk)) {
                    float sc = 1.0e30F;
                    if (time_cand(cand, chk.workspaceSize, 1, 3, sc)) {
                        record_top(cand, chk.workspaceSize, sc);
                    }
                }
            }
        }
    }

    // Stage 4: Final low-variance 5-iter cold-L2 re-score across top finalists.
    float best_ms = 1.0e30F;
    bool found_winner = false;
    for (int i = 0; i < top_n; ++i) {
        float sc = 1.0e30F;
        if (time_cand(top[i].algo, top[i].ws_bytes, 2, 5, sc) && sc < best_ms) {
            best_ms = sc;
            p.algo = top[i].algo;
            p.algo_ws_bytes = top[i].ws_bytes;
            p.has_algo = true;
            found_winner = true;
        }
    }
    if (found_winner) {
        auto& reg = registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        persist_disk_cache_algo_locked(reg, sig, key, p.algo);
    }
    return true;
}

}  // namespace hydra3::v72::gh200
