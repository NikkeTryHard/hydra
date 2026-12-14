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

#include "detail/cublas_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"

namespace hydra3::detail {

namespace {

// Process-wide Hopper-only deterministic plan cache shared across separate
// CublasLtContext instances (e.g. V71PolicyRunner and V71PolicyTrainer in Stage-2 RL)
// so timed Hopper WGMMA autotuning still guarantees bit-identical forward selection
// (ep0_init_kl == 0.0) without altering Generic/BlackwellG4/FP32/BC paths.
struct H100DetPlanKey {
    int dev_id = 0;
    GemmKey gemm{};
    GemmEpilogue ep_try = GemmEpilogue::Default;
    std::int32_t sm_count_target = 0;

    [[nodiscard]] bool operator==(const H100DetPlanKey&) const noexcept = default;
};

struct H100DetPlanKeyHash {
    [[nodiscard]] std::size_t operator()(const H100DetPlanKey& k) const noexcept {
        std::size_t h = GemmKeyHash{}(k.gemm);
        h = h * 1315423911U ^ static_cast<std::size_t>(k.dev_id);
        h = h * 1315423911U ^ static_cast<std::size_t>(k.ep_try);
        h = h * 1315423911U ^ static_cast<std::size_t>(k.sm_count_target);
        return h;
    }
};

struct H100DetPlanVal {
    cublasLtMatmulAlgo_t algo{};
    std::size_t ws_bytes = 0U;
};

struct H100DetPlanCache {
    std::mutex mu;
    std::unordered_map<H100DetPlanKey, H100DetPlanVal, H100DetPlanKeyHash> entries;
};

H100DetPlanCache& h100_det_plan_cache() {
    static H100DetPlanCache cache;
    return cache;
}

[[nodiscard]] bool is_h100_det_rl_dtype(GemmDtype dt) noexcept {
    return dt == GemmDtype::TF32 || dt == GemmDtype::BF16 || dt == GemmDtype::BF16_OUT_FP32;
}

[[nodiscard]] bool is_h100_det_fp32_eval_shape(const GemmKey& key) noexcept {
    if (key.dtype != GemmDtype::FP32 || key.trans_a || !key.trans_b || key.accumulate) {
        return false;
    }
    const std::uint64_t m = static_cast<std::uint64_t>(std::max(key.m, 0));
    const std::uint64_t n = static_cast<std::uint64_t>(std::max(key.n, 0));
    const std::uint64_t k = static_cast<std::uint64_t>(std::max(key.k, 0));
    if ((m * n * k) < 400000000ULL) {
        return false;
    }
    switch (key.m) {
        case 48 * 39:
        case 64 * 39:
        case 96 * 39:
        case 128 * 39:
        case 168 * 39:
        case 192 * 39:
        case 256 * 39:
        case 512 * 39:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] bool is_h100_det_rl_hot_batch_dim(int dim) noexcept {
    // Only run expensive timed Hopper autotuning on canonical steady-state RL batch sizes
    // (B in {128, 168, 192, 256, 512, 768, 1024} x T=39 tokens) so random per-generation
    // tail microbatches (e.g. b_tail = n_dec % 512) never trigger mid-run autotune stalls.
    switch (dim) {
        case 128 * 39:
        case 168 * 39:
        case 192 * 39:
        case 256 * 39:
        case 512 * 39:
        case 768 * 39:
        case 1024 * 39:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] bool is_h100_det_autotune_shape(const GemmKey& key) noexcept {
    const std::uint64_t m = static_cast<std::uint64_t>(std::max(key.m, 0));
    const std::uint64_t n = static_cast<std::uint64_t>(std::max(key.n, 0));
    const std::uint64_t k = static_cast<std::uint64_t>(std::max(key.k, 0));
    if ((m * n * k) < 4000000000ULL) {
        return false;
    }
    // For Hopper BF16 deterministic inference (B <= 256, !dW), CUDA 13.1 top-1 heuristics
    // already select optimal nvjet_sm90 WGMMA tiles without paying ~280ms of cuLibraryLoadData
    // stalls across 96+ candidates; keep full autotune on B >= 512 training and TF32 shapes.
    if ((key.dtype == GemmDtype::BF16 || key.dtype == GemmDtype::BF16_OUT_FP32) &&
        key.m < 512 * 39 && key.k < 512 * 39) {
        return false;
    }
    return is_h100_det_rl_hot_batch_dim(key.m) || is_h100_det_rl_hot_batch_dim(key.k);
}

[[nodiscard]] bool lookup_h100_det_plan(
    const CublasProbeInput& in,
    cublasLtMatmulAlgo_t& out_algo,
    std::size_t& out_ws
) {
    const H100DetPlanKey cache_key{in.dev_id, *in.key, in.ep_try, in.sm_count_target};
    auto& cache = h100_det_plan_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    const auto it = cache.entries.find(cache_key);
    if (it == cache.entries.end() || it->second.ws_bytes > in.max_ws) {
        return false;
    }
    out_algo = it->second.algo;
    out_ws = it->second.ws_bytes;
    return true;
}

void store_h100_det_plan(
    const CublasProbeInput& in,
    const cublasLtMatmulAlgo_t& algo,
    std::size_t ws_bytes
) {
    const H100DetPlanKey cache_key{in.dev_id, *in.key, in.ep_try, in.sm_count_target};
    auto& cache = h100_det_plan_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.entries.emplace(cache_key, H100DetPlanVal{algo, ws_bytes});
}

template <typename T>
[[nodiscard]] bool set_algo_cfg(
    cublasLtMatmulAlgo_t& algo,
    cublasLtMatmulAlgoConfigAttributes_t attr,
    const T& val
) noexcept {
    return cublasLtMatmulAlgoConfigSetAttribute(&algo, attr, &val, sizeof(val)) ==
        CUBLAS_STATUS_SUCCESS;
}

template <typename T>
[[nodiscard]] bool get_algo_cap(
    const cublasLtMatmulAlgo_t& algo,
    cublasLtMatmulAlgoCapAttributes_t attr,
    T& val
) noexcept {
    std::size_t wsz = 0U;
    return cublasLtMatmulAlgoCapGetAttribute(&algo, attr, &val, sizeof(val), &wsz) ==
        CUBLAS_STATUS_SUCCESS;
}

template <typename T>
[[nodiscard]] bool get_algo_cfg(
    const cublasLtMatmulAlgo_t& algo,
    cublasLtMatmulAlgoConfigAttributes_t attr,
    T& val
) noexcept {
    std::size_t wsz = 0U;
    return cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &val, sizeof(val), &wsz) ==
        CUBLAS_STATUS_SUCCESS;
}

constexpr std::uint32_t kRedNone = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
constexpr std::uint32_t kRedInplace = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_INPLACE);
constexpr std::uint32_t kRedComputeType =
    static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
constexpr std::uint32_t kRedMaskAll = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_MASK);

[[nodiscard]] bool is_tall_k_dw(const GemmKey& key, const DeviceProfile& prof) noexcept {
    return key.trans_a && !key.trans_b && key.k >= prof.cublas_splitk_min_k && key.m <= 2048 &&
        key.n <= 2048;
}

[[nodiscard]] std::uint32_t get_algo_reduction_scheme(const cublasLtMatmulAlgo_t& algo) noexcept {
    std::uint32_t red = kRedNone;
    (void)get_algo_cfg(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, red);
    return red;
}

template <typename T>
[[nodiscard]] bool parse_env_number(const char* name, T& out) noexcept {
    const char* const env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return false;
    }
    const std::string_view sv(env);
    T parsed{};
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
    if (ec != std::errc{} || ptr != (sv.data() + sv.size())) {
        return false;
    }
    out = parsed;
    return true;
}

// Matches the 8 timed launches in cublas_time_probe_candidate (cublas_fp32_plan.cu).
constexpr float kProbeTimedReps = 8.0F;

[[nodiscard]] std::size_t splitk_compute_type_ws_cap(const DeviceProfile& prof) noexcept {
    if (!prof.is_h100) {
        return prof.cublas_splitk_max_ws;
    }
    constexpr std::size_t kUnset = std::numeric_limits<std::size_t>::max();
    static const std::size_t kOverrideBytes = []() noexcept -> std::size_t {
        std::size_t mb = 0U;
        constexpr std::size_t kMiB = std::size_t{1024U} * 1024U;
        if (!parse_env_number("HYDRA3_H100_SPLITK_MAX_WS_MB", mb) ||
            mb > (std::numeric_limits<std::size_t>::max() / kMiB)) {
            return kUnset;
        }
        return mb * kMiB;
    }();
    return (kOverrideBytes != kUnset) ? kOverrideBytes : prof.cublas_splitk_max_ws;
}

[[nodiscard]] float h100_splitk_ws_penalty_gbps() noexcept {
    static const float kGbps = []() noexcept -> float {
        constexpr float kDefaultGbps = 600.0F;
        float parsed = 0.0F;
        if (!parse_env_number("HYDRA3_H100_SPLITK_WS_PENALTY_GBPS", parsed) ||
            !std::isfinite(parsed)) {
            return kDefaultGbps;
        }
        return (parsed > 0.0F) ? parsed : 0.0F;
    }();
    return kGbps;
}

struct ProbeSweepState {
    const CublasProbeInput& in;
    const DeviceProfile& prof;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    const cublasLtMatmulHeuristicResult_t* results = nullptr;
    int found = 0;
    int best_idx = -1;
    bool reject_streamk = false;
    bool enforce_cap = true;
    float best_score_ms = std::numeric_limits<float>::infinity();
    cublasLtMatmulAlgo_t best_algo{};
    std::size_t best_ws = 0U;

    [[nodiscard]] std::size_t ws_limit(std::uint32_t scheme) const noexcept {
        if (!enforce_cap) {
            return in.max_ws;
        }
        const std::size_t cap = (scheme == kRedComputeType) ? splitk_compute_type_ws_cap(prof) : 0U;
        return (cap > 0U) ? std::min(in.max_ws, cap) : in.max_ws;
    }

    // Hopper concurrent-HBM / L2-eviction cost model for COMPUTE_TYPE split-K workspaces
    // (written by the GEMM and read back by splitKreduce_kernel while main_stream runs).
    [[nodiscard]] float ws_penalty_ms(std::uint32_t scheme, std::size_t ws_bytes) const noexcept {
        if (!prof.is_h100 || ws_bytes == 0U || scheme != kRedComputeType) {
            return 0.0F;
        }
        const float gbps = h100_splitk_ws_penalty_gbps();
        return (gbps > 0.0F)
            ? (kProbeTimedReps * (2.0F * static_cast<float>(ws_bytes)) / (gbps * 1.0e6F))
            : 0.0F;
    }

    [[nodiscard]] bool check_algo(
        const cublasLtMatmulAlgo_t& cand,
        cublasLtMatmulHeuristicResult_t& chk
    ) const noexcept {
        const auto* p = in.plan;
        return cublasLtMatmulAlgoCheck(
                   in.handle,
                   p->op_desc,
                   p->a_layout,
                   p->b_layout,
                   p->c_layout,
                   p->d_layout,
                   &cand,
                   &chk
               ) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS;
    }

    [[nodiscard]] bool allowed(
        const cublasLtMatmulHeuristicResult_t& r,
        std::size_t ws_lim
    ) const noexcept {
        return r.state == CUBLAS_STATUS_SUCCESS && r.workspaceSize <= ws_lim &&
            cublas_algo_allowed(r.algo, in.allow_inplace) &&
            !(reject_streamk && cublas_algo_is_streamk(r.algo, r.workspaceSize));
    }

    [[nodiscard]] bool try_score(
        const cublasLtMatmulAlgo_t& cand,
        std::size_t ws_bytes,
        std::uint32_t scheme
    ) {
        float ms = 0.0F;
        if (cublas_time_probe_candidate(in, ev0, ev1, cand, ws_bytes, ms)) {
            const float score_ms = ms + ws_penalty_ms(scheme, ws_bytes);
            if (score_ms < best_score_ms) {
                best_score_ms = score_ms;
                best_algo = cand;
                best_ws = ws_bytes;
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] int build_sweep_indices(int max_lim, int* out) const noexcept {
        const int lim = std::min(found, max_lim);
        int n_sweep = 0;
        for (int i = 0; i < lim; ++i) {
            out[n_sweep++] = i;
        }
        if (best_idx >= lim) {
            out[n_sweep++] = best_idx;
        }
        return n_sweep;
    }
};

void sweep_splitk(ProbeSweepState& st) {
    const DeviceProfile& prof = st.prof;
    const GemmKey& key = *st.in.key;
    if (st.best_idx < 0 || key.k < prof.cublas_splitk_min_k || key.m > 2048 || key.n > 2048) {
        return;
    }
    constexpr std::int32_t kGridDef[] = {2, 3, 4, 6, 8, 12, 16, 24};
    constexpr std::int32_t kGridG4[] =
        {2, 3, 4, 6, 7, 8, 11, 12, 15, 16, 17, 19, 23, 24, 31, 32, 35, 47, 48};
    constexpr std::int32_t kGridH100[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 19, 24, 28, 32, 38};
    const std::span<const std::int32_t> grid = prof.cublas_use_h100_splitk_grid
        ? std::span<const std::int32_t>(kGridH100)
        : (prof.cublas_use_g4_splitk_grid ? std::span<const std::int32_t>(kGridG4)
                                          : std::span<const std::int32_t>(kGridDef));
    const bool is_f32_dw =
        (key.dtype == GemmDtype::FP8_E5M2_E4M3_FP32 || key.dtype == GemmDtype::BF16_OUT_FP32 ||
         key.dtype == GemmDtype::FP32 || key.dtype == GemmDtype::TF32);
    const bool try_inplace = prof.cublas_probe_inplace_dw && st.in.allow_inplace && is_f32_dw;
    int idx_list[13]{};
    const int lim = (prof.is_h100 && key.dtype == GemmDtype::TF32)
        ? 12
        : std::min(prof.cublas_splitk_sweep_lim, 8);
    const int n_sweep = st.build_sweep_indices(lim, idx_list);
    constexpr std::uint32_t kSchemes[2] = {kRedComputeType, kRedInplace};
    for (int si = 0; si < n_sweep; ++si) {
        const auto& base = st.results[idx_list[si]];
        std::int32_t sk_sup = 0;
        if (base.state != CUBLAS_STATUS_SUCCESS ||
            !get_algo_cap(base.algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, sk_sup) || sk_sup == 0) {
            continue;
        }
        std::uint32_t rmask = 0U;
        if (try_inplace) {
            (void)get_algo_cap(base.algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, rmask);
        }
        if (prof.is_h100) {
            // REDUCTION_SCHEME_NONE is 0 (not a bit in ALGO_CAP_REDUCTION_SCHEME_MASK);
            // probe sk=1 with NONE via cublasLtMatmulAlgoCheck for split-K bases.
            std::int32_t base_sk = 1;
            (void)get_algo_cfg(base.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, base_sk);
            if (base_sk > 1 || get_algo_reduction_scheme(base.algo) != kRedNone) {
                cublasLtMatmulAlgo_t cand = base.algo;
                cublasLtMatmulHeuristicResult_t chk{};
                const std::size_t ws_lim = st.ws_limit(kRedNone);
                if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, std::int32_t{1}) &&
                    set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, kRedNone) &&
                    cublas_algo_allowed(cand, st.in.allow_inplace) && st.check_algo(cand, chk) &&
                    chk.workspaceSize <= ws_lim &&
                    !(st.reject_streamk && cublas_algo_is_streamk(cand, chk.workspaceSize))) {
                    (void)st.try_score(cand, chk.workspaceSize, kRedNone);
                }
            }
        }
        const int n_sch = (try_inplace && ((rmask & kRedInplace) != 0U)) ? 2 : 1;
        for (const std::int32_t sk : grid) {
            for (int ri = 0; ri < n_sch; ++ri) {
                const std::size_t ws_lim = st.ws_limit(kSchemes[ri]);
                cublasLtMatmulAlgo_t cand = base.algo;
                cublasLtMatmulHeuristicResult_t chk{};
                if (!set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, sk) ||
                    !set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, kSchemes[ri]) ||
                    !cublas_algo_allowed(cand, st.in.allow_inplace) || !st.check_algo(cand, chk) ||
                    chk.workspaceSize > ws_lim) {
                    continue;
                }
                (void)st.try_score(cand, chk.workspaceSize, kSchemes[ri]);
            }
        }
    }
}

void sweep_hopper_clusters(ProbeSweepState& st) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (!st.prof.cublas_probe_hopper_clusters || st.best_idx < 0) {
        return;
    }
    // Curated sm_90a cluster shapes (uint16_t REQUIRED by cublasLt.h).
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
    // Probe clusters on the post-splitK winner first, then unique top heuristic bases.
    cublasLtMatmulAlgo_t bases[6]{};
    int n_bases = 0;
    bases[n_bases++] = st.best_algo;
    int idx_list[5]{};
    const int n_sweep = st.build_sweep_indices(4, idx_list);
    for (int si = 0; si < n_sweep; ++si) {
        const auto& base = st.results[idx_list[si]];
        if (!st.allowed(base, st.in.max_ws)) {
            continue;
        }
        bool dup = false;
        for (int bi = 0; bi < n_bases; ++bi) {
            if (std::memcmp(&base.algo, &bases[bi], sizeof(cublasLtMatmulAlgo_t)) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup && n_bases < 6) {
            bases[n_bases++] = base.algo;
        }
    }
    for (int bi = 0; bi < n_bases; ++bi) {
        const cublasLtMatmulAlgo_t& base_algo = bases[bi];
        std::uint16_t orig_cluster = 0U;
        (void)get_algo_cfg(base_algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, orig_cluster);
        const std::uint32_t base_red = get_algo_reduction_scheme(base_algo);
        const std::size_t ws_lim = st.ws_limit(base_red);
        for (const std::uint16_t cs : kClusters) {
            if (cs == orig_cluster) {
                continue;
            }
            cublasLtMatmulAlgo_t cand = base_algo;
            cublasLtMatmulHeuristicResult_t chk{};
            if (!set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, cs) ||
                !st.check_algo(cand, chk) || chk.workspaceSize > ws_lim ||
                (st.reject_streamk && cublas_algo_is_streamk(cand, chk.workspaceSize))) {
                continue;
            }
            (void)st.try_score(cand, chk.workspaceSize, base_red);
        }
    }
#else
    (void)st;
#endif
}

void probe_hopper_cta_swizzle(ProbeSweepState& st) {
    if (!st.prof.is_h100 || st.best_idx < 0) {
        return;
    }
    std::uint32_t swiz_sup = 0U;
    if (!get_algo_cap(st.best_algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, swiz_sup) ||
        swiz_sup == 0U) {
        return;
    }
    std::uint32_t orig_swiz = 0U;
    (void)get_algo_cfg(st.best_algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, orig_swiz);
    const std::uint32_t flipped_swiz = (orig_swiz == 0U) ? 1U : 0U;
    cublasLtMatmulAlgo_t cand = st.best_algo;
    cublasLtMatmulHeuristicResult_t chk{};
    const std::uint32_t scheme = get_algo_reduction_scheme(cand);
    const std::size_t ws_lim = st.ws_limit(scheme);
    if (!set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, flipped_swiz) ||
        !cublas_algo_allowed(cand, st.in.allow_inplace) || !st.check_algo(cand, chk) ||
        chk.workspaceSize > ws_lim ||
        (st.reject_streamk && cublas_algo_is_streamk(cand, chk.workspaceSize))) {
        return;
    }
    (void)st.try_score(cand, chk.workspaceSize, scheme);
}

}  // namespace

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
