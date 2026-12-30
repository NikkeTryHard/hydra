#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v72/v72_bc.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "../../../../src/v72_bc_state_bridge.hpp"
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v72 {

using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Bf16 = __nv_bfloat16;

inline constexpr U32 kFullMask = 0xFFFFFFFFU;
inline constexpr int kMaxActV71 = 125;
inline constexpr int kCeThreads = 256;
inline constexpr int kCeWarps = kCeThreads / 32;
inline constexpr unsigned int kCeMaxCtas = 64U;

inline std::atomic<double> g_last_ddp_max_abs_diff{0.0};
inline std::atomic<bool> g_last_ddp_bit_identical{false};

inline void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ float bc_warp_sum_f32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float bc_warp_max_f32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ int bc_warp_sum_i32(int v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

struct V72BcMatchArgs {
    const std::int8_t* desc_compact = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_action_id = nullptr;
    const std::uint8_t* term_ranks4_abs = nullptr;
    const std::uint8_t* actor_seat = nullptr;
    const std::uint8_t* critic_keep = nullptr;
    std::uint8_t* chosen_idx_out = nullptr;
    std::uint8_t* rank4_rel_out = nullptr;
    float* hlgauss_mask_out = nullptr;
    U32* mismatch_count = nullptr;
    int batch = 0;
};

struct V72BcCeArgs {
    const float* logits = nullptr;
    const std::int8_t* desc_compact = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint8_t* forced = nullptr;
    const float* actor_weight = nullptr;
    float* d_logits_out = nullptr;
    // [0]=w_ce, [1]=w_top1, [2]=w_top3, [3]=w_ent, [4]=w_sum, [5]=act_cnt, [6]=w_smooth_ce
    float* stats_out7 = nullptr;
    int batch = 0;
    int cand_cap = 0;
    float label_smoothing = 0.0F;
    float grad_scale = 1.0F;
};

struct V72BcQScatterArgs {
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint8_t* critic_keep = nullptr;
    const std::uint8_t* rank4_rel = nullptr;
    const float* kyoku_delta_pts = nullptr;
    float* q_rank4_soft_targets = nullptr;
    float* q_rank4_mask = nullptr;
    float* q_targets = nullptr;
    float* q_mask = nullptr;
    float* q_rank4_opp_soft_targets = nullptr;
    float* q_rank4_opp_mask = nullptr;
    float* cand_target_out = nullptr;
    float* cand_target_mask_out = nullptr;
    V72PayoffVec payoff{};
    int batch = 0;
};

#ifdef HYDRA3_HAS_BC_RUST
struct V72BcUnpackB2Args {
    const U64* b2_wait_u64 = nullptr;
    const U64* b2_danger_u64 = nullptr;
    const std::uint8_t* chosen_action_id = nullptr;
    float* b2_wait_out = nullptr;
    float* b2_danger_out = nullptr;
    int batch = 0;
};

struct V72BcMaskPadArgs {
    const std::uint8_t* chosen_action_id = nullptr;
    float* b1_rows = nullptr;
    float* b1_cols = nullptr;
    float* b1_counts = nullptr;
    float* reading_opp = nullptr;
    float* reading_tile = nullptr;
    int batch = 0;
};

struct V72BcCriticEvalArgs {
    const float* q_rank4_logits = nullptr;
    const float* rank4_logits = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint8_t* critic_keep = nullptr;
    const std::uint8_t* rank4_rel = nullptr;
    float* stats_out4 = nullptr;  // {q_ce_sum, q_cnt, v_ce_sum, v_cnt}
    int batch = 0;
};

__device__ __forceinline__ float ce4_hard(const float* z, int tgt) noexcept {
    const float mx = fmaxf(fmaxf(z[0], z[1]), fmaxf(z[2], z[3]));
    const float sm = expf(z[0] - mx) + expf(z[1] - mx) + expf(z[2] - mx) + expf(z[3] - mx);
    return (mx + logf(fmaxf(sm, 1.0e-30F))) - z[tgt];
}
#endif

__global__ void __launch_bounds__(256, 4) v72_bc_match_chosen_kernel(V72BcMatchArgs a);
__global__ void __launch_bounds__(kCeThreads, 4) v72_bc_ce_loss_bwd_kernel(V72BcCeArgs a);
__global__ void __launch_bounds__(256, 4) v72_bc_scatter_q_targets_kernel(V72BcQScatterArgs a);
#ifdef HYDRA3_HAS_BC_RUST
__global__ void __launch_bounds__(256, 4) v72_bc_unpack_b2_kernel(V72BcUnpackB2Args a);
__global__ void __launch_bounds__(256, 4) v72_bc_mask_padded_aux_kernel(V72BcMaskPadArgs a);
__global__ void __launch_bounds__(256, 4) v72_bc_critic_eval_metrics_kernel(V72BcCriticEvalArgs a);
#endif

void launch_match_chosen_impl(const V72BcMatchArgs& a, cudaStream_t stream);
void launch_ce_loss_bwd_impl(const V72BcCeArgs& a, cudaStream_t stream);
void launch_scatter_q_targets_impl(const V72BcQScatterArgs& a, cudaStream_t stream);

#ifdef HYDRA3_HAS_BC_RUST

struct ResolvedCorpusArgs {
    std::string root_dir;
    std::string allow_dirs_csv;
    std::string val_dirs_csv;
};

struct ManifestGuard {
    H3BcManifest* ptr = nullptr;

    ManifestGuard() noexcept = default;

    explicit ManifestGuard(H3BcManifest* p) noexcept : ptr(p) {}

    void reset(H3BcManifest* p) noexcept {
        if (ptr != nullptr) {
            h3_bc_manifest_free(ptr);
        }
        ptr = p;
    }

    ~ManifestGuard() {
        if (ptr != nullptr) {
            h3_bc_manifest_free(ptr);
            ptr = nullptr;
        }
    }

    ManifestGuard(const ManifestGuard&) = delete;
    ManifestGuard& operator=(const ManifestGuard&) = delete;
};

struct ValMetrics {
    bool ran = false;
    double ce = 0.0;
    double top1 = 0.0;
    double top3 = 0.0;
    double ent = 0.0;
    double q_ce = 0.0;
    double v_ce = 0.0;
    U64 decisions = 0ULL;
};

U64 mix_u64_bc(U64 x) noexcept;
float wsd_lr_bc(
    float base_lr,
    float min_ratio,
    float warmup_frac,
    float stable_frac,
    U64 step,
    U64 total_steps
) noexcept;
std::string infer_arch_name(const V72ModelConfig& c);
ResolvedCorpusArgs resolve_corpus_dirs(const V72BcConfig& cfg);
V72CkptMetaInfo make_bc_ckpt_meta(
    const V72ModelConfig& mcfg,
    const std::string& arch_name,
    V72UtilityMode umode,
    U64 step,
    U64 total_decisions,
    bool is_ema,
    const char* ema_kind
);

template <typename Fn>
void run_ranks(const std::vector<int>& devs, bool sequential, Fn&& fn) {
    const int w = static_cast<int>(devs.size());
    if (sequential || w <= 1) {
        for (int r = 0; r < w; ++r) {
            ck(cudaSetDevice(devs[static_cast<Sz>(r)]), "bc ddp setDevice");
            fn(r);
        }
        return;
    }
    std::vector<std::exception_ptr> errs(static_cast<Sz>(w), nullptr);
    std::vector<std::thread> th;
    th.reserve(static_cast<Sz>(w));
    for (int r = 0; r < w; ++r) {
        th.emplace_back([&, r]() {
            try {
                ck(cudaSetDevice(devs[static_cast<Sz>(r)]), "bc ddp setDevice");
                fn(r);
            } catch (...) {
                errs[static_cast<Sz>(r)] = std::current_exception();
            }
        });
    }
    for (auto& t : th) {
        t.join();
    }
    for (auto& e : errs) {
        if (e) {
            std::rethrow_exception(e);
        }
    }
}

#endif

}  // namespace hydra3::v72
