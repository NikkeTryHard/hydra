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
#include "../../../src/v72_bc_state_bridge.hpp"
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v72 {

namespace bc_test {

struct CeLossTestArgs {
    const float* logits = nullptr;
    const std::int8_t* desc_compact = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint8_t* forced = nullptr;
    const float* actor_weight = nullptr;
    float* d_logits_out = nullptr;
    float* stats_out7 = nullptr;
    int batch = 0;
    int cand_cap = 0;
    float label_smoothing = 0.0F;
    float grad_scale = 1.0F;
};

struct MatchChosenTestArgs {
    const std::int8_t* desc_compact = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_action_id = nullptr;
    const std::uint8_t* term_ranks4_abs = nullptr;
    const std::uint8_t* actor_seat = nullptr;
    const std::uint8_t* critic_keep = nullptr;
    std::uint8_t* chosen_idx_out = nullptr;
    std::uint8_t* rank4_rel_out = nullptr;
    float* hlgauss_mask_out = nullptr;
    std::uint32_t* mismatch_count = nullptr;
    int batch = 0;
};

struct ScatterQTestArgs {
    const std::uint32_t* offsets = nullptr;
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

void launch_ce_loss_bwd(const CeLossTestArgs& a, cudaStream_t stream);
void launch_match_chosen(const MatchChosenTestArgs& a, cudaStream_t stream);
void launch_scatter_q_targets(const ScatterQTestArgs& a, cudaStream_t stream);
double last_ddp_max_abs_diff() noexcept;
bool last_ddp_ranks_bit_identical() noexcept;

}  // namespace bc_test

namespace {

using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
#ifdef HYDRA3_HAS_BC_RUST
using Bf16 = __nv_bfloat16;
#endif

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kMaxActV71 = 125;
constexpr int kCeThreads = 256;
constexpr int kCeWarps = kCeThreads / 32;
constexpr unsigned int kCeMaxCtas = 64U;

std::atomic<double> g_last_ddp_max_abs_diff{0.0};
std::atomic<bool> g_last_ddp_bit_identical{false};

void ck(cudaError_t err, const char* msg) {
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

__global__ void __launch_bounds__(256, 4) v72_bc_match_chosen_kernel(V72BcMatchArgs a) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= a.batch) {
        return;
    }
    const std::uint8_t want_aid = a.chosen_action_id[b];
    std::uint8_t found = 255U;
    if (want_aid < static_cast<std::uint8_t>(kMaxActV71)) {
        const U32 off = a.offsets[b];
        const int cnt = static_cast<int>(a.lc[b]);
        for (int k = 0; k < cnt; ++k) {
            const Sz row = (static_cast<Sz>(off) + static_cast<Sz>(k)) * 16U;
            if (static_cast<int>(a.desc_compact[row]) == static_cast<int>(want_aid)) {
                found = static_cast<std::uint8_t>(k);
                break;
            }
        }
        if (found == 255U && a.mismatch_count != nullptr) {
            atomicAdd(a.mismatch_count, 1U);
        }
    }
    a.chosen_idx_out[b] = found;

    const bool keep_val = (want_aid < static_cast<std::uint8_t>(kMaxActV71)) &&
        (a.critic_keep == nullptr || a.critic_keep[b] != 0U);
    if (a.rank4_rel_out != nullptr && a.term_ranks4_abs != nullptr && a.actor_seat != nullptr) {
        const int seat = static_cast<int>(a.actor_seat[b]) & 3;
        const Sz base = static_cast<Sz>(b) * 4U;
#pragma unroll
        for (int r_rel = 0; r_rel < 4; ++r_rel) {
            const int abs_s = (seat + r_rel) & 3;
            a.rank4_rel_out[base + static_cast<Sz>(r_rel)] = keep_val
                ? a.term_ranks4_abs[base + static_cast<Sz>(abs_s)]
                : static_cast<std::uint8_t>(255U);
        }
    }
    if (a.hlgauss_mask_out != nullptr) {
        a.hlgauss_mask_out[b] = keep_val ? 1.0F : 0.0F;
    }
}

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

__global__ void __launch_bounds__(kCeThreads, 4) v72_bc_ce_loss_bwd_kernel(V72BcCeArgs a) {
    __shared__ float s_aw[kCeWarps];
    __shared__ float s_inv_aw;
    __shared__ float s_red[kCeWarps][6];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Pass 1: exact active actor-weight sum across all B lanes (zero host sync).
    float loc_aw = 0.0F;
    for (int i = tid; i < a.batch; i += kCeThreads) {
        const int cnt = static_cast<int>(a.lc[i]);
        const int ch = static_cast<int>(a.chosen_idx[i]);
        const int fr = (a.forced != nullptr) ? static_cast<int>(a.forced[i]) : 0;
        const float aw = (a.actor_weight != nullptr) ? fmaxf(a.actor_weight[i], 0.0F) : 1.0F;
        const U64 end = static_cast<U64>(a.offsets[i]) + static_cast<U64>(cnt);
        if (cnt > 1 && fr == 0 && ch < cnt && aw > 0.0F && end <= static_cast<U64>(a.cand_cap)) {
            loc_aw += aw;
        }
    }
    loc_aw = bc_warp_sum_f32(loc_aw);
    if (lane == 0) {
        s_aw[warp] = loc_aw;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float tot_aw = 0.0F;
#pragma unroll
        for (int w = 0; w < kCeWarps; ++w) {
            tot_aw += s_aw[w];
        }
        s_inv_aw = (tot_aw > 0.0F) ? (a.grad_scale / tot_aw) : 0.0F;
        if (blockIdx.x == 0U && a.stats_out7 != nullptr && tot_aw > 0.0F) {
            atomicAdd(&a.stats_out7[4], tot_aw);
        }
    }
    __syncthreads();

    // Pass 2: warp-cooperative softmax CE, win-masked label smoothing, top-1/top-3, and entropy.
    const float inv_aw = s_inv_aw;
    float a_ce = 0.0F;
    float a_top1 = 0.0F;
    float a_top3 = 0.0F;
    float a_ent = 0.0F;
    float a_cnt = 0.0F;
    float a_smooth_ce = 0.0F;

    const int stride = static_cast<int>(gridDim.x) * kCeWarps;
    for (int b = static_cast<int>(blockIdx.x) * kCeWarps + warp; b < a.batch; b += stride) {
        const int cnt = static_cast<int>(a.lc[b]);
        const U32 off = a.offsets[b];
        if (cnt <= 0 ||
            static_cast<U64>(off) + static_cast<U64>(cnt) > static_cast<U64>(a.cand_cap)) {
            continue;
        }
        const int ch = static_cast<int>(a.chosen_idx[b]);
        const int fr = (a.forced != nullptr) ? static_cast<int>(a.forced[b]) : 0;
        const float aw = (a.actor_weight != nullptr) ? fmaxf(a.actor_weight[b], 0.0F) : 1.0F;
        if (!(cnt > 1 && fr == 0 && ch < cnt && aw > 0.0F)) {
            if (a.d_logits_out != nullptr) {
                for (int k = lane; k < cnt; k += 32) {
                    a.d_logits_out[off + static_cast<U32>(k)] = 0.0F;
                }
            }
            continue;
        }

        float mx = -INFINITY;
        float zcl = 0.0F;
        bool local_win = false;
        for (int k = lane; k < cnt; k += 32) {
            const U32 idx = off + static_cast<U32>(k);
            const float z = a.logits[idx];
            mx = fmaxf(mx, z);
            if (k == ch) {
                zcl = z;
            }
            if (a.desc_compact != nullptr) {
                const int kd = static_cast<int>(a.desc_compact[static_cast<Sz>(idx) * 16U + 1U]);
                if (kd == 9 || kd == 10) {
                    local_win = true;
                }
            }
        }
        mx = bc_warp_max_f32(mx);
        const float z_ch = __shfl_sync(kFullMask, zcl, ch & 31);
        const bool has_win = (__any_sync(kFullMask, local_win) != 0);

        float se = 0.0F;
        float sedz = 0.0F;
        float sum_dz = 0.0F;
        int better = 0;
        for (int k = lane; k < cnt; k += 32) {
            const float z = a.logits[off + static_cast<U32>(k)];
            const float dz = z - mx;
            const float ex = expf(dz);
            se += ex;
            sedz += (ex > 0.0F) ? (ex * dz) : 0.0F;
            sum_dz += dz;
            if (k != ch && (z > z_ch || (z == z_ch && k < ch))) {
                ++better;
            }
        }
        se = fmaxf(bc_warp_sum_f32(se), 1.0e-30F);
        sedz = bc_warp_sum_f32(sedz);
        sum_dz = bc_warp_sum_f32(sum_dz);
        better = bc_warp_sum_i32(better);

        const float inv_se = 1.0F / se;
        const float lse_o = logf(se);
        const float eps = (a.label_smoothing > 0.0F && cnt > 2 && !has_win)
            ? fminf(a.label_smoothing, 1.0F)
            : 0.0F;
        const float eu = eps / static_cast<float>(cnt);

        if (lane == 0) {
            const float dz_ch = z_ch - mx;
            a_ce += aw * (lse_o - dz_ch);
            a_top1 += (better == 0) ? aw : 0.0F;
            a_top3 += (better < 3) ? aw : 0.0F;
            a_ent += aw * (lse_o - sedz * inv_se);
            a_cnt += 1.0F;
            a_smooth_ce += aw * (lse_o - (1.0F - eps) * dz_ch - eu * sum_dz);
        }
        if (a.d_logits_out != nullptr) {
            const float gsc = aw * inv_aw;
            for (int k = lane; k < cnt; k += 32) {
                const U32 idx = off + static_cast<U32>(k);
                const float pk = expf(a.logits[idx] - mx) * inv_se;
                const float qk = ((k == ch) ? (1.0F - eps) : 0.0F) + eu;
                a.d_logits_out[idx] = gsc * (pk - qk);
            }
        }
    }

    if (a.stats_out7 == nullptr) {
        return;
    }
    if (lane == 0) {
        s_red[warp][0] = a_ce;
        s_red[warp][1] = a_top1;
        s_red[warp][2] = a_top3;
        s_red[warp][3] = a_ent;
        s_red[warp][4] = a_cnt;
        s_red[warp][5] = a_smooth_ce;
    }
    __syncthreads();
    if (warp == 0 && lane < 6) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < kCeWarps; ++w) {
            tot += s_red[w][lane];
        }
        if (tot != 0.0F) {
            const int dst_slot = (lane < 4) ? lane : (lane + 1);
            atomicAdd(&a.stats_out7[dst_slot], tot);
        }
    }
}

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

__global__ void __launch_bounds__(256, 4) v72_bc_scatter_q_targets_kernel(V72BcQScatterArgs a) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= a.batch) {
        return;
    }
    const U32 off = a.offsets[b];
    const int cnt = static_cast<int>(a.lc[b]);
    for (int k = 0; k < cnt; ++k) {
        const U32 idx = off + static_cast<U32>(k);
        if (a.q_rank4_mask != nullptr) {
            a.q_rank4_mask[idx] = 0.0F;
        }
        if (a.q_mask != nullptr) {
            a.q_mask[idx] = 0.0F;
        }
        if (a.q_rank4_opp_mask != nullptr) {
            a.q_rank4_opp_mask[idx] = 0.0F;
        }
        if (a.cand_target_mask_out != nullptr) {
            a.cand_target_mask_out[idx] = 0.0F;
        }
    }

    const int ch = static_cast<int>(a.chosen_idx[b]);
    if (ch < 0 || ch >= cnt || ch == 255) {
        return;
    }
    const bool keep = (a.critic_keep == nullptr || a.critic_keep[b] != 0U);
    if (!keep) {
        return;
    }

    const U32 c = off + static_cast<U32>(ch);
    const Sz rbase = static_cast<Sz>(b) * 4U;
    const int hero_rk = static_cast<int>(a.rank4_rel[rbase]);
    if (hero_rk >= 0 && hero_rk < 4) {
        if (a.q_rank4_soft_targets != nullptr && a.q_rank4_mask != nullptr) {
            float* dst4 = a.q_rank4_soft_targets + static_cast<Sz>(c) * 4U;
            dst4[0] = (hero_rk == 0) ? 1.0F : 0.0F;
            dst4[1] = (hero_rk == 1) ? 1.0F : 0.0F;
            dst4[2] = (hero_rk == 2) ? 1.0F : 0.0F;
            dst4[3] = (hero_rk == 3) ? 1.0F : 0.0F;
            a.q_rank4_mask[c] = 1.0F;
        }
        if (a.q_targets != nullptr && a.q_mask != nullptr) {
            const float u_val = (hero_rk == 0) ? a.payoff.u[0]
                : (hero_rk == 1)               ? a.payoff.u[1]
                : (hero_rk == 2)               ? a.payoff.u[2]
                                               : a.payoff.u[3];
            a.q_targets[c] = u_val;
            a.q_mask[c] = 1.0F;
        }
    }
    if (a.q_rank4_opp_soft_targets != nullptr && a.q_rank4_opp_mask != nullptr) {
        float* dst12 = a.q_rank4_opp_soft_targets + static_cast<Sz>(c) * 12U;
        bool any_opp = false;
#pragma unroll
        for (int opp = 0; opp < 3; ++opp) {
            const int ork = static_cast<int>(a.rank4_rel[rbase + static_cast<Sz>(opp + 1)]);
            if (ork >= 0 && ork < 4) {
                any_opp = true;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                dst12[opp * 4 + r] = (ork == r) ? 1.0F : 0.0F;
            }
        }
        a.q_rank4_opp_mask[c] = any_opp ? 1.0F : 0.0F;
    }
    if (a.cand_target_out != nullptr && a.cand_target_mask_out != nullptr &&
        a.kyoku_delta_pts != nullptr) {
        const float h = a.kyoku_delta_pts[b];
        float* dst = a.cand_target_out + static_cast<Sz>(c) * static_cast<Sz>(kV73CandTargetDim);
        dst[0] = (h >= 1000.0F) ? 1.0F : 0.0F;
        dst[1] = (h >= 3900.0F) ? 1.0F : 0.0F;
        dst[2] = (h <= -2000.0F) ? 1.0F : 0.0F;
        dst[3] = fminf(3.0F, fmaxf(-3.0F, h * (1.0F / 8000.0F)));
        a.cand_target_mask_out[c] = 1.0F;
    }
}

void launch_match_chosen_impl(const V72BcMatchArgs& a, cudaStream_t stream) {
    if (a.batch <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.batch + 255) / 256);
    v72_bc_match_chosen_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "v72_bc_match_chosen");
}

void launch_ce_loss_bwd_impl(const V72BcCeArgs& a, cudaStream_t stream) {
    if (a.batch <= 0) {
        return;
    }
    const unsigned int need = static_cast<unsigned int>((a.batch + kCeWarps - 1) / kCeWarps);
    const unsigned int grid = (need < kCeMaxCtas) ? need : kCeMaxCtas;
    v72_bc_ce_loss_bwd_kernel<<<grid, kCeThreads, 0U, stream>>>(a);
    ck(cudaGetLastError(), "v72_bc_ce_loss_bwd");
}

void launch_scatter_q_targets_impl(const V72BcQScatterArgs& a, cudaStream_t stream) {
    if (a.batch <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.batch + 255) / 256);
    v72_bc_scatter_q_targets_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "v72_bc_scatter_q_targets");
}

#ifdef HYDRA3_HAS_BC_RUST

struct V72BcUnpackB2Args {
    const U64* b2_wait_u64 = nullptr;
    const U64* b2_danger_u64 = nullptr;
    const std::uint8_t* chosen_action_id = nullptr;
    float* b2_wait_out = nullptr;
    float* b2_danger_out = nullptr;
    int batch = 0;
};

__global__ void __launch_bounds__(256, 4) v72_bc_unpack_b2_kernel(V72BcUnpackB2Args a) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(a.batch) * 102U;
    if (idx >= total) {
        return;
    }
    const Sz b = idx / 102U;
    if (a.chosen_action_id != nullptr &&
        a.chosen_action_id[b] >= static_cast<std::uint8_t>(kMaxActV71)) {
        a.b2_wait_out[idx] = -1.0F;
        a.b2_danger_out[idx] = -1.0F;
        return;
    }
    const Sz go = idx / 34U;
    const unsigned int f = static_cast<unsigned int>(idx - go * 34U);
    a.b2_wait_out[idx] = (((a.b2_wait_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
    a.b2_danger_out[idx] = (((a.b2_danger_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
}

struct V72BcMaskPadArgs {
    const std::uint8_t* chosen_action_id = nullptr;
    float* b1_rows = nullptr;
    float* b1_cols = nullptr;
    float* b1_counts = nullptr;
    float* reading_opp = nullptr;
    float* reading_tile = nullptr;
    int batch = 0;
};

__global__ void __launch_bounds__(256, 4) v72_bc_mask_padded_aux_kernel(V72BcMaskPadArgs a) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= a.batch || a.chosen_action_id[b] < static_cast<std::uint8_t>(kMaxActV71)) {
        return;
    }
    const Sz bu = static_cast<Sz>(b);
    if (a.b1_rows != nullptr) {
        for (int k = 0; k < 4; ++k) {
            a.b1_rows[bu * 4U + static_cast<Sz>(k)] = 0.0F;
        }
    }
    if (a.b1_cols != nullptr) {
        for (int k = 0; k < 37; ++k) {
            a.b1_cols[bu * 37U + static_cast<Sz>(k)] = 0.0F;
        }
    }
    if (a.b1_counts != nullptr) {
        for (int k = 0; k < 148; ++k) {
            a.b1_counts[bu * 148U + static_cast<Sz>(k)] = 0.0F;
        }
    }
    if (a.reading_opp != nullptr) {
        for (int k = 0; k < 24; ++k) {
            a.reading_opp[bu * 24U + static_cast<Sz>(k)] = -1.0F;
        }
    }
    if (a.reading_tile != nullptr) {
        for (int k = 0; k < 102; ++k) {
            a.reading_tile[bu * 102U + static_cast<Sz>(k)] = -1.0F;
        }
    }
}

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

__global__ void __launch_bounds__(256, 4) v72_bc_critic_eval_metrics_kernel(V72BcCriticEvalArgs a) {
    __shared__ float s_red[8][4];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stride = static_cast<int>(gridDim.x) * 256;

    float q_ce = 0.0F;
    float q_cnt = 0.0F;
    float v_ce = 0.0F;
    float v_cnt = 0.0F;

    for (int b = static_cast<int>(blockIdx.x) * 256 + tid; b < a.batch; b += stride) {
        const Sz rbase = static_cast<Sz>(b) * 4U;
        if (a.q_rank4_logits != nullptr) {
            const int ch = static_cast<int>(a.chosen_idx[b]);
            const int cnt = static_cast<int>(a.lc[b]);
            const bool keep = (a.critic_keep == nullptr || a.critic_keep[b] != 0U);
            const int hero_rk = static_cast<int>(a.rank4_rel[rbase]);
            if (keep && ch >= 0 && ch < cnt && ch != 255 && hero_rk >= 0 && hero_rk < 4) {
                const U32 c = a.offsets[b] + static_cast<U32>(ch);
                q_ce += ce4_hard(a.q_rank4_logits + static_cast<Sz>(c) * 4U, hero_rk);
                q_cnt += 1.0F;
            }
        }
        if (a.rank4_logits != nullptr) {
            const float* vb = a.rank4_logits + static_cast<Sz>(b) * 16U;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int rk = static_cast<int>(a.rank4_rel[rbase + static_cast<Sz>(s)]);
                if (rk >= 0 && rk < 4) {
                    v_ce += ce4_hard(vb + s * 4, rk);
                    v_cnt += 1.0F;
                }
            }
        }
    }

    q_ce = bc_warp_sum_f32(q_ce);
    q_cnt = bc_warp_sum_f32(q_cnt);
    v_ce = bc_warp_sum_f32(v_ce);
    v_cnt = bc_warp_sum_f32(v_cnt);
    if (lane == 0) {
        s_red[warp][0] = q_ce;
        s_red[warp][1] = q_cnt;
        s_red[warp][2] = v_ce;
        s_red[warp][3] = v_cnt;
    }
    __syncthreads();
    if (warp == 0 && lane < 4) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_red[w][lane];
        }
        if (tot != 0.0F) {
            atomicAdd(&a.stats_out4[lane], tot);
        }
    }
}

U64 mix_u64_bc(U64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

float wsd_lr_bc(
    float base_lr,
    float min_ratio,
    float warmup_frac,
    float stable_frac,
    U64 step,
    U64 total_steps
) noexcept {
    const double tot = static_cast<double>(std::max<U64>(1ULL, total_steps));
    const double wf = std::clamp(static_cast<double>(warmup_frac), 0.0, 0.5);
    const double sf = std::clamp(static_cast<double>(stable_frac), 0.0, 1.0);
    const double warmup_steps = std::max(0.0, std::floor(wf * tot));
    const double s = static_cast<double>(step);
    if (warmup_steps >= 1.0 && s <= warmup_steps) {
        return base_lr * static_cast<float>(std::clamp(s / warmup_steps, 0.01, 1.0));
    }
    const double mr = std::clamp(static_cast<double>(min_ratio), 0.0, 1.0);
    if (mr >= 0.9999) {
        return base_lr;
    }
    const double post_warmup = std::max(1.0, tot - warmup_steps);
    const double decay_start = warmup_steps + sf * post_warmup;
    if (s <= decay_start) {
        return base_lr;
    }
    const double decay_len = std::max(1.0, tot - decay_start);
    const double tau = std::clamp((s - decay_start) / decay_len, 0.0, 1.0);
    const double mult = mr + (1.0 - mr) * 0.5 * (1.0 + std::cos(3.14159265358979323846 * tau));
    return base_lr * static_cast<float>(mult);
}

std::string infer_arch_name(const V72ModelConfig& c) {
    if (c.width == 256 && c.depth == 6 && c.swiglu_ff == 512) {
        return c.enable_attn_res ? "5m" : "5m_clean";
    }
    if (c.width == 256 && c.depth == 4 && c.rec_loops > 1) {
        return "5m_rec";
    }
    if (c.width == 256 && c.depth == 4) {
        return "4m";
    }
    if (c.width == 256 && c.depth == 6 && c.swiglu_ff == 768) {
        return "6m";
    }
    if (c.width == 256 && c.depth == 8) {
        return "5m_d8";
    }
    if (c.width == 384 && c.depth == 6 && c.swiglu_ff == 1024) {
        if (!c.enable_attn_res) {
            return "fast12m";
        }
        return (c.rec_loops > 1) ? "14m_rec" : "14m";
    }
    if (c.width == 384 && c.depth == 8) {
        return "18m";
    }
    if (c.width == 512 && c.depth == 6) {
        return "21m";
    }
    if (c.width == 512 && c.depth == 8) {
        return "27m";
    }
    if (c.width == 640 && c.depth == 10) {
        return "54m";
    }
    return "w" + std::to_string(c.width) + "_d" + std::to_string(c.depth);
}

struct ResolvedCorpusArgs {
    std::string root_dir;
    std::string allow_dirs_csv;
    std::string val_dirs_csv;
};

std::string join_csv(const std::vector<std::string>& items) {
    std::string out;
    for (Sz i = 0U; i < items.size(); ++i) {
        if (i > 0U) {
            out.push_back(',');
        }
        out += items[i];
    }
    return out;
}

std::filesystem::path common_parent_path(const std::vector<std::filesystem::path>& paths) {
    if (paths.empty()) {
        return {};
    }
    std::vector<std::filesystem::path> comps;
    for (const auto& part : paths[0]) {
        comps.push_back(part);
    }
    for (Sz i = 1U; i < paths.size(); ++i) {
        Sz k = 0U;
        for (const auto& part : paths[i]) {
            if (k >= comps.size() || comps[k] != part) {
                break;
            }
            ++k;
        }
        comps.resize(k);
    }
    std::filesystem::path out;
    for (const auto& part : comps) {
        out /= part;
    }
    return out;
}

ResolvedCorpusArgs resolve_corpus_dirs(const V72BcConfig& cfg) {
    if (cfg.dirs.empty()) {
        throw std::invalid_argument("run_v72_bc_ddp: cfg.dirs must contain at least one directory");
    }
    namespace fs = std::filesystem;
    if (cfg.dirs.size() == 1U && cfg.val_dirs.empty()) {
        return {cfg.dirs[0], {}, {}};
    }

    std::vector<fs::path> existing_train;
    existing_train.reserve(cfg.dirs.size());
    for (const auto& d : cfg.dirs) {
        existing_train.push_back(fs::weakly_canonical(fs::path(d)));
    }

    bool all_val_existing_dirs = !cfg.val_dirs.empty();
    std::vector<fs::path> existing_val;
    for (const auto& v : cfg.val_dirs) {
        const fs::path vp(v);
        if (vp.is_absolute() || fs::is_directory(vp)) {
            existing_val.push_back(fs::weakly_canonical(vp));
        } else {
            all_val_existing_dirs = false;
            break;
        }
    }

    if (cfg.dirs.size() == 1U && !all_val_existing_dirs) {
        return {cfg.dirs[0], {}, join_csv(cfg.val_dirs)};
    }

    std::vector<fs::path> all_paths = existing_train;
    if (all_val_existing_dirs) {
        all_paths.insert(all_paths.end(), existing_val.begin(), existing_val.end());
    }
    fs::path root = common_parent_path(all_paths);
    if (root.empty()) {
        root = existing_train[0].parent_path();
    }

    std::vector<std::string> allow_rels;
    bool root_is_train = false;
    for (const auto& tp : existing_train) {
        if (tp == root) {
            root_is_train = true;
            break;
        }
        allow_rels.push_back(fs::relative(tp, root).generic_string());
    }

    std::vector<std::string> val_rels;
    if (all_val_existing_dirs) {
        for (const auto& vp : existing_val) {
            val_rels.push_back(fs::relative(vp, root).generic_string());
        }
    } else {
        val_rels = cfg.val_dirs;
    }

    return {
        root.string(),
        root_is_train ? std::string{} : join_csv(allow_rels),
        join_csv(val_rels)
    };
}

struct ManifestGuard {
    H3BcManifest* ptr = nullptr;

    explicit ManifestGuard(H3BcManifest* p) noexcept : ptr(p) {}

    ~ManifestGuard() {
        if (ptr != nullptr) {
            h3_bc_manifest_free(ptr);
            ptr = nullptr;
        }
    }

    ManifestGuard(const ManifestGuard&) = delete;
    ManifestGuard& operator=(const ManifestGuard&) = delete;
};

// Reusable host worker pool for parallel H3BcV72RawDecision -> mahcu::State conversion.
class BcHostPool {
public:
    explicit BcHostPool(int num_threads) {
        const int n = std::max(1, num_threads);
        if (n <= 1) {
            return;
        }
        workers_.reserve(static_cast<Sz>(n - 1));
        for (int t = 1; t < n; ++t) {
            workers_.emplace_back([this, t]() {
                worker_loop(t);
            });
        }
    }

    ~BcHostPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
    }

    BcHostPool(const BcHostPool&) = delete;
    BcHostPool& operator=(const BcHostPool&) = delete;

    template <typename Fn>
    void parallel_for(int count, const Fn& fn) {
        if (count <= 0) {
            return;
        }
        const int n_threads = static_cast<int>(workers_.size()) + 1;
        const int active = std::min(n_threads, count / 64);
        if (active <= 1) {
            for (int i = 0; i < count; ++i) {
                fn(i);
            }
            return;
        }
        auto range_fn = [&fn, count, active](int tid) {
            const int beg = (count * tid) / active;
            const int end = (count * (tid + 1)) / active;
            for (int i = beg; i < end; ++i) {
                fn(i);
            }
        };

        std::exception_ptr err_main = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_workers_ = active - 1;
            done_workers_ = 0;
            worker_err_ = nullptr;
            task_ = [&range_fn](int tid) {
                range_fn(tid);
            };
            ++gen_;
        }
        cv_.notify_all();
        try {
            range_fn(0);
        } catch (...) {
            err_main = std::current_exception();
        }
        std::exception_ptr err_worker = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [this]() {
                return done_workers_ == active_workers_;
            });
            err_worker = worker_err_;
            task_ = nullptr;
        }
        if (err_main) {
            std::rethrow_exception(err_main);
        }
        if (err_worker) {
            std::rethrow_exception(err_worker);
        }
    }

private:
    void worker_loop(int tid) {
        U64 seen_gen = 0ULL;
        for (;;) {
            std::function<void(int)> local_task;
            bool run_this = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, seen_gen]() {
                    return stop_ || gen_ != seen_gen;
                });
                if (stop_) {
                    return;
                }
                seen_gen = gen_;
                if (tid <= active_workers_) {
                    local_task = task_;
                    run_this = true;
                }
            }
            if (!run_this) {
                continue;
            }
            std::exception_ptr err = nullptr;
            try {
                local_task(tid);
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (err && !worker_err_) {
                    worker_err_ = err;
                }
                ++done_workers_;
                if (done_workers_ == active_workers_) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::function<void(int)> task_;
    std::exception_ptr worker_err_ = nullptr;
    U64 gen_ = 0ULL;
    int active_workers_ = 0;
    int done_workers_ = 0;
    bool stop_ = false;
};

// Double-buffered pinned host chunk prefetcher wrapping h3_bc_v72_stream_next.
class BcChunkPrefetcher {
public:
    BcChunkPrefetcher(const H3BcManifest* manifest, const H3BcV72StreamOpts& opts)
        : cap_(std::max<Sz>(1U, opts.chunk_decisions)) {
        for (int i = 0; i < 2; ++i) {
            ck(cudaMallocHost(&bufs_[i], cap_ * sizeof(H3BcV72RawDecision)),
               "bc_v72 pin chunk buf");
        }
        stream_ = h3_bc_v72_stream_open(manifest, &opts);
        if (stream_ == nullptr) {
            free_bufs();
            throw std::runtime_error(
                std::string("h3_bc_v72_stream_open failed: ") + h3_bc_last_error()
            );
        }
        producer_ = std::thread([this]() {
            produce_loop();
        });
    }

    ~BcChunkPrefetcher() {
        stop_and_close();
    }

    BcChunkPrefetcher(const BcChunkPrefetcher&) = delete;
    BcChunkPrefetcher& operator=(const BcChunkPrefetcher&) = delete;

    // Acquires next filled chunk. Returns false on clean EOF or cancel.
    bool acquire(const H3BcV72RawDecision*& ptr_out, Sz& len_out) {
        if (held_slot_ >= 0) {
            release_held();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
            return cancel_ || ready_count_ > 0 || prod_done_;
        });
        if (cancel_) {
            return false;
        }
        if (ready_count_ == 0) {
            if (!err_msg_.empty()) {
                throw std::runtime_error(err_msg_);
            }
            return false;
        }
        const int slot = read_idx_;
        read_idx_ ^= 1;
        --ready_count_;
        held_slot_ = slot;
        ptr_out = bufs_[slot];
        len_out = lens_[slot];
        return true;
    }

    void release_held() {
        std::lock_guard<std::mutex> lk(mu_);
        if (held_slot_ >= 0) {
            slot_busy_[held_slot_] = false;
            held_slot_ = -1;
            cv_.notify_all();
        }
    }

    // Signals producer and any blocked acquire() caller to stop immediately.
    void cancel() noexcept {
        bool do_cancel = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!cancel_) {
                cancel_ = true;
                do_cancel = true;
            }
        }
        if (do_cancel && stream_ != nullptr) {
            h3_bc_v72_stream_cancel(stream_);
        }
        cv_.notify_all();
    }

private:
    void produce_loop() {
        int write_idx = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, write_idx]() {
                    return cancel_ || !slot_busy_[write_idx];
                });
                if (cancel_) {
                    prod_done_ = true;
                    cv_.notify_all();
                    return;
                }
            }
            H3BcV72ChunkDst dst{};
            dst.decisions = bufs_[write_idx];
            dst.decisions_cap = cap_;
            H3BcChunkMeta meta{};
            const int rc = h3_bc_v72_stream_next(stream_, &dst, &meta);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (cancel_) {
                    prod_done_ = true;
                    cv_.notify_all();
                    return;
                }
                if (rc == 1) {
                    lens_[write_idx] = meta.decisions;
                    slot_busy_[write_idx] = true;
                    ++ready_count_;
                    write_idx ^= 1;
                    cv_.notify_all();
                } else {
                    if (rc < 0) {
                        err_msg_ =
                            std::string("h3_bc_v72_stream_next failed: ") + h3_bc_last_error();
                    }
                    prod_done_ = true;
                    cv_.notify_all();
                    return;
                }
            }
        }
    }

    void free_bufs() noexcept {
        for (int i = 0; i < 2; ++i) {
            if (bufs_[i] != nullptr) {
                (void)cudaFreeHost(bufs_[i]);
                bufs_[i] = nullptr;
            }
        }
    }

    void stop_and_close() noexcept {
        cancel();
        if (producer_.joinable()) {
            producer_.join();
        }
        if (stream_ != nullptr) {
            h3_bc_v72_stream_close(stream_);
            stream_ = nullptr;
        }
        free_bufs();
    }

    Sz cap_ = 0U;
    H3BcV72RawDecision* bufs_[2] = {nullptr, nullptr};
    Sz lens_[2] = {0U, 0U};
    bool slot_busy_[2] = {false, false};
    int read_idx_ = 0;
    int ready_count_ = 0;
    int held_slot_ = -1;
    bool cancel_ = false;
    bool prod_done_ = false;
    std::string err_msg_;
    H3BcV72Stream* stream_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread producer_;
};

// Consumer cursor over BcChunkPrefetcher yielding exact-sized global microbatches (<= max_take).
class BcChunkCursor {
public:
    explicit BcChunkCursor(BcChunkPrefetcher& pf) : pf_(pf) {}

    BcChunkPrefetcher& prefetcher() noexcept {
        return pf_;
    }

    // Populates `out` with up to `want` decisions (stops early only on clean EOF).
    Sz next_batch(std::vector<H3BcV72RawDecision>& out, Sz want) {
        out.clear();
        out.reserve(want);
        while (out.size() < want) {
            if (cur_off_ >= cur_len_) {
                if (!pf_.acquire(cur_ptr_, cur_len_)) {
                    cur_ptr_ = nullptr;
                    cur_len_ = 0U;
                    cur_off_ = 0U;
                    break;
                }
                cur_off_ = 0U;
                if (cur_len_ == 0U) {
                    pf_.release_held();
                    cur_ptr_ = nullptr;
                    continue;
                }
            }
            const Sz take = std::min(want - out.size(), cur_len_ - cur_off_);
            out.insert(out.end(), cur_ptr_ + cur_off_, cur_ptr_ + cur_off_ + take);
            cur_off_ += take;
            if (cur_off_ >= cur_len_) {
                pf_.release_held();
                cur_ptr_ = nullptr;
                cur_len_ = 0U;
                cur_off_ = 0U;
            }
        }
        return out.size();
    }

private:
    BcChunkPrefetcher& pf_;
    const H3BcV72RawDecision* cur_ptr_ = nullptr;
    Sz cur_len_ = 0U;
    Sz cur_off_ = 0U;
};

// Asynchronous 3-slot microbatch prefetcher over BcChunkCursor so Rust chunk refills
// and raw-decision copies overlap GPU compute completely off the main launch thread.
class AsyncBcPrefetcher {
public:
    static constexpr int kQueueSlots = 3;

    AsyncBcPrefetcher(BcChunkCursor& cursor, Sz batch_want)
        : cursor_(cursor), batch_want_(batch_want) {
        for (int i = 0; i < kQueueSlots; ++i) {
            slots_[i].buf.reserve(batch_want_);
        }
        worker_ = std::thread([this]() {
            produce_loop();
        });
    }

    ~AsyncBcPrefetcher() noexcept {
        stop();
    }

    AsyncBcPrefetcher(const AsyncBcPrefetcher&) = delete;
    AsyncBcPrefetcher& operator=(const AsyncBcPrefetcher&) = delete;

    // Pops next sequential microbatch into `out` via O(1) swap. Returns 0 on clean EOF.
    Sz pop(std::vector<H3BcV72RawDecision>& out) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
            return count_ > 0 || done_;
        });
        if (count_ == 0) {
            out.clear();
            return 0U;
        }
        Slot& sl = slots_[head_];
        std::exception_ptr err = sl.err;
        const Sz got = sl.got;
        const bool is_eof = sl.eof;
        sl.err = nullptr;
        sl.got = 0U;
        sl.eof = false;
        if (!err && !is_eof) {
            out.swap(sl.buf);
        } else {
            out.clear();
        }
        head_ = (head_ + 1) % kQueueSlots;
        --count_;
        lk.unlock();
        cv_.notify_all();
        if (err) {
            std::rethrow_exception(err);
        }
        return is_eof ? 0U : got;
    }

    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cursor_.prefetcher().cancel();
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

private:
    struct Slot {
        std::vector<H3BcV72RawDecision> buf;
        Sz got = 0U;
        bool eof = false;
        std::exception_ptr err = nullptr;
    };

    void produce_loop() {
        for (;;) {
            int dst_idx = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() {
                    return stop_ || count_ < kQueueSlots;
                });
                if (stop_) {
                    done_ = true;
                    cv_.notify_all();
                    return;
                }
                dst_idx = tail_;
            }
            Sz got = 0U;
            std::exception_ptr err = nullptr;
            try {
                got = cursor_.next_batch(slots_[dst_idx].buf, batch_want_);
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stop_) {
                    done_ = true;
                    cv_.notify_all();
                    return;
                }
                if (err) {
                    slots_[dst_idx].got = 0U;
                    slots_[dst_idx].eof = true;
                    slots_[dst_idx].err = err;
                    tail_ = (tail_ + 1) % kQueueSlots;
                    ++count_;
                    done_ = true;
                    cv_.notify_all();
                    return;
                }
                if (got == 0U) {
                    slots_[dst_idx].got = 0U;
                    slots_[dst_idx].eof = true;
                    slots_[dst_idx].err = nullptr;
                    tail_ = (tail_ + 1) % kQueueSlots;
                    ++count_;
                    done_ = true;
                    cv_.notify_all();
                    return;
                }
                slots_[dst_idx].got = got;
                slots_[dst_idx].eof = false;
                slots_[dst_idx].err = nullptr;
                tail_ = (tail_ + 1) % kQueueSlots;
                ++count_;
                cv_.notify_all();
            }
        }
    }

    BcChunkCursor& cursor_;
    Sz batch_want_ = 0U;
    Slot slots_[kQueueSlots];
    int head_ = 0;
    int tail_ = 0;
    int count_ = 0;
    bool stop_ = false;
    bool done_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
};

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

struct BcRankMetaHost {
    std::uint8_t* chosen_aid = nullptr;
    std::uint8_t* forced = nullptr;
    std::uint8_t* critic_keep = nullptr;
    std::uint8_t* actor_seat = nullptr;
    std::uint8_t* term_ranks4 = nullptr;
    float* actor_weight = nullptr;
    float* kyoku_delta_pts = nullptr;
};

struct BcRankCtx {
    template <typename T>
    static void dalloc(T*& ptr, Sz count) {
        if (count == 0U) {
            return;
        }
        ck(cudaMalloc(&ptr, count * sizeof(T)), "bc_v72 cudaMalloc");
        ck(cudaMemset(ptr, 0, count * sizeof(T)), "bc_v72 cudaMemset");
    }

    template <typename T>
    static void halloc(T*& ptr, Sz count) {
        if (count == 0U) {
            return;
        }
        ck(cudaMallocHost(&ptr, count * sizeof(T)), "bc_v72 cudaMallocHost");
    }

    template <typename T>
    static void dfree(T*& ptr) noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }

    template <typename T>
    static void hfree(T*& ptr) noexcept {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
        }
    }

    static void ev_destroy(cudaEvent_t& ev) noexcept {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }

    // Per-microbatch double-buffered staging + encoded device buffers so enc_stream
    // prepares slot (cur ^ 1) concurrently with Actor + PrivQ FWD/BWD on rk.stream.
    struct BcEncodedSlot {
        // Pinned host staging
        mahcu::State* h_states_pin = nullptr;
        BcRankMetaHost h_meta{};
        U32* h_tc2_pin = nullptr;

        // Non-timing stream sync events + pending guards
        cudaEvent_t h2d_done_ev = nullptr;
        cudaEvent_t tc2_ready_ev = nullptr;
        cudaEvent_t encode_done_ev = nullptr;
        cudaEvent_t consume_done_ev = nullptr;
        bool h2d_pending = false;
        bool encode_pending = false;
        bool consume_pending = false;

        // Per-slot MahCu batch and device encoded tensors / supervision targets
        std::unique_ptr<mahcu::CudaBatch> batch;
        std::uint16_t* tok71_bf16 = nullptr;
        std::int8_t* desc_dense = nullptr;
        std::int8_t* desc_compact = nullptr;
        U32* offsets = nullptr;
        std::uint8_t* lc = nullptr;
        U32* d_tc2 = nullptr;
        std::uint16_t* tok72_pub = nullptr;
        std::uint16_t* tok72_priv = nullptr;
        std::uint16_t* tok_ext = nullptr;
        std::uint16_t* cand_feat_c = nullptr;
        U32* events_u32 = nullptr;
        std::int32_t* ev_lens = nullptr;
        float* b1_counts = nullptr;
        float* b1_rows = nullptr;
        float* b1_cols = nullptr;
        U64* b2_wait_u64 = nullptr;
        U64* b2_danger_u64 = nullptr;
        float* b2_wait = nullptr;
        float* b2_danger = nullptr;
        float* reading_opp = nullptr;
        float* reading_tile = nullptr;

        std::uint8_t* d_chosen_aid = nullptr;
        std::uint8_t* d_forced = nullptr;
        std::uint8_t* d_critic_keep = nullptr;
        std::uint8_t* d_actor_seat = nullptr;
        std::uint8_t* d_term_ranks4 = nullptr;
        float* d_actor_weight = nullptr;
        float* d_kyoku_delta_pts = nullptr;
        std::uint8_t* d_chosen_idx = nullptr;
        std::uint8_t* d_rank4_rel = nullptr;
        float* d_hlgauss_mask = nullptr;
        float* d_q_rk4_soft = nullptr;
        float* d_q_rk4_mask = nullptr;
        float* d_q_targets = nullptr;
        float* d_q_mask = nullptr;
        float* d_q_rk4_opp_soft = nullptr;
        float* d_q_rk4_opp_mask = nullptr;
        float* d_cand_target = nullptr;
        float* d_cand_target_mask = nullptr;

        void init(
            const BcRankCtx& parent,
            const mahcu::Tables& tables,
            U64 seed,
            bool need_events
        ) {
            ck(cudaEventCreateWithFlags(&h2d_done_ev, cudaEventDisableTiming), "bc slot h2d ev");
            ck(cudaEventCreateWithFlags(&tc2_ready_ev, cudaEventDisableTiming), "bc slot tc2 ev");
            ck(cudaEventCreateWithFlags(&encode_done_ev, cudaEventDisableTiming),
               "bc slot encode ev");
            ck(cudaEventCreateWithFlags(&consume_done_ev, cudaEventDisableTiming),
               "bc slot consume ev");
            h2d_pending = false;
            encode_pending = false;
            consume_pending = false;

            mahcu::EngineConfig ecfg{};
            ecfg.fused_riichi = true;
            batch = std::make_unique<mahcu::CudaBatch>(
                tables,
                ecfg,
                parent.batch_size,
                mix_u64_bc(seed ^ static_cast<U64>(parent.rank + 1)),
                false
            );

            const Sz b = static_cast<Sz>(parent.batch_size);
            const Sz cc = static_cast<Sz>(parent.cap_cands);

            halloc(h_states_pin, b);
            halloc(h_meta.chosen_aid, b);
            halloc(h_meta.forced, b);
            halloc(h_meta.critic_keep, b);
            halloc(h_meta.actor_seat, b);
            halloc(h_meta.term_ranks4, b * 4U);
            halloc(h_meta.actor_weight, b);
            halloc(h_meta.kyoku_delta_pts, b);
            halloc(h_tc2_pin, 2U);
            h_tc2_pin[0] = 0U;
            h_tc2_pin[1] = 0U;

            dalloc(tok71_bf16, b * static_cast<Sz>(mahcu::kTokenFloatsV71));
            dalloc(desc_dense, b * static_cast<Sz>(kMaxActV71) * 16U);
            dalloc(desc_compact, cc * 16U);
            dalloc(offsets, b);
            dalloc(lc, b);
            dalloc(d_tc2, 2U);
            dalloc(tok72_pub, b * static_cast<Sz>(kV72PublicWireFloats));
            if (parent.train_privq) {
                dalloc(tok72_priv, b * static_cast<Sz>(kV72PrivWireFloats));
            }
            if (parent.need_v73) {
                dalloc(tok_ext, b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
                dalloc(cand_feat_c, cc * static_cast<Sz>(kV73CandFeatCols));
            }
            if (need_events) {
                dalloc(events_u32, b * static_cast<Sz>(parent.ev_stride));
                dalloc(ev_lens, b);
            }
            if (parent.need_b1) {
                dalloc(b1_counts, b * 148U);
                dalloc(b1_rows, b * 4U);
                dalloc(b1_cols, b * 37U);
            }
            if (parent.need_b2) {
                dalloc(b2_wait_u64, b * 3U);
                dalloc(b2_danger_u64, b * 3U);
                dalloc(b2_wait, b * 102U);
                dalloc(b2_danger, b * 102U);
            }
            if (parent.need_reading) {
                dalloc(reading_opp, b * 3U * static_cast<Sz>(kV73ReadingOppDim));
                dalloc(reading_tile, b * 34U * static_cast<Sz>(kV73ReadingTileDim));
            }

            dalloc(d_chosen_aid, b);
            dalloc(d_forced, b);
            dalloc(d_critic_keep, b);
            dalloc(d_actor_seat, b);
            dalloc(d_term_ranks4, b * 4U);
            dalloc(d_actor_weight, b);
            dalloc(d_kyoku_delta_pts, b);
            dalloc(d_chosen_idx, b);
            dalloc(d_rank4_rel, b * 4U);
            dalloc(d_hlgauss_mask, b);
            if (parent.train_privq) {
                dalloc(d_q_rk4_soft, cc * 4U);
                dalloc(d_q_rk4_mask, cc);
                dalloc(d_q_targets, cc);
                dalloc(d_q_mask, cc);
                if (parent.qboost_4seat) {
                    dalloc(d_q_rk4_opp_soft, cc * 12U);
                    dalloc(d_q_rk4_opp_mask, cc);
                }
            }
            if (parent.need_cand_target) {
                dalloc(d_cand_target, cc * static_cast<Sz>(kV73CandTargetDim));
                dalloc(d_cand_target_mask, cc);
            }
        }

        void free_all() noexcept {
            batch.reset();

            hfree(h_states_pin);
            hfree(h_meta.chosen_aid);
            hfree(h_meta.forced);
            hfree(h_meta.critic_keep);
            hfree(h_meta.actor_seat);
            hfree(h_meta.term_ranks4);
            hfree(h_meta.actor_weight);
            hfree(h_meta.kyoku_delta_pts);
            hfree(h_tc2_pin);

            dfree(tok71_bf16);
            dfree(desc_dense);
            dfree(desc_compact);
            dfree(offsets);
            dfree(lc);
            dfree(d_tc2);
            dfree(tok72_pub);
            dfree(tok72_priv);
            dfree(tok_ext);
            dfree(cand_feat_c);
            dfree(events_u32);
            dfree(ev_lens);
            dfree(b1_counts);
            dfree(b1_rows);
            dfree(b1_cols);
            dfree(b2_wait_u64);
            dfree(b2_danger_u64);
            dfree(b2_wait);
            dfree(b2_danger);
            dfree(reading_opp);
            dfree(reading_tile);

            dfree(d_chosen_aid);
            dfree(d_forced);
            dfree(d_critic_keep);
            dfree(d_actor_seat);
            dfree(d_term_ranks4);
            dfree(d_actor_weight);
            dfree(d_kyoku_delta_pts);
            dfree(d_chosen_idx);
            dfree(d_rank4_rel);
            dfree(d_hlgauss_mask);
            dfree(d_q_rk4_soft);
            dfree(d_q_rk4_mask);
            dfree(d_q_targets);
            dfree(d_q_mask);
            dfree(d_q_rk4_opp_soft);
            dfree(d_q_rk4_opp_mask);
            dfree(d_cand_target);
            dfree(d_cand_target_mask);

            ev_destroy(h2d_done_ev);
            ev_destroy(tc2_ready_ev);
            ev_destroy(encode_done_ev);
            ev_destroy(consume_done_ev);
            h2d_pending = false;
            encode_pending = false;
            consume_pending = false;
        }
    };

    int rank = 0;
    int dev = 0;
    int batch_size = 0;
    U32 cap_cands = 0U;
    int ev_stride = kV72MaxEvents;
    bool initialized = false;
    bool train_privq = false;
    bool need_privq_q = false;
    bool use_muon = true;
    bool need_v73 = false;
    bool need_b1 = false;
    bool need_b2 = false;
    bool need_cand_target = false;
    bool need_reading = false;
    bool qboost_4seat = false;

    cudaStream_t stream = nullptr;
    cudaStream_t enc_stream = nullptr;

    BcEncodedSlot slots[2]{};

    V72ModelParams actor;
    V72ModelParams privq;
    V72ModelWorkspace ws_a;
    V72ModelWorkspace ws_q;
    V72OptState opt_a;
    V72OptState opt_q;

    // Non-Muon clean AdamW fallback buffers
    float* am = nullptr;
    float* av = nullptr;
    float* agn = nullptr;
    U32* anf = nullptr;
    std::uint8_t* a_wd_mask = nullptr;
    float* qm = nullptr;
    float* qv = nullptr;
    float* qgn = nullptr;
    U32* qnf = nullptr;
    std::uint8_t* q_wd_mask = nullptr;

    // Shared pinned scalar readback buffers
    float* h_ce_stats_pin = nullptr;
    float* h_al7_pin = nullptr;
    float* h_ql7_pin = nullptr;
    float* h_val4_pin = nullptr;
    U32* h_mismatch_pin = nullptr;
    float* h_gn_pin = nullptr;

    // Shared single-instance compute/accumulator buffers
    float* d_logits = nullptr;
    float* d_ce_stats7 = nullptr;
    float* d_al7 = nullptr;
    float* d_ql7 = nullptr;
    float* d_val4 = nullptr;
    U32* d_mismatch = nullptr;

    void init(
        int r,
        int d,
        const V72BcConfig& cfg,
        const V72ModelConfig& acfg,
        const V72ModelConfig& qcfg,
        const mahcu::Tables& tables
    ) {
        rank = r;
        dev = d;
        batch_size = cfg.batch_size;
        cap_cands = static_cast<U32>(batch_size) * 64U;
        train_privq = cfg.train_privq;
        need_privq_q = cfg.train_privq &&
            (cfg.q_rk4_weight > 0.0F || cfg.q_mse_weight > 0.0F || cfg.qboost_4seat);
        use_muon = cfg.use_muon;
        need_v73 = acfg.is_v73_wire() || (train_privq && qcfg.is_v73_wire());
        need_b1 = (cfg.b1_weight > 0.0F);
        need_b2 = (cfg.b2_weight > 0.0F);
        need_cand_target = (cfg.cand_target_weight > 0.0F && acfg.enable_cand_target);
        need_reading = (cfg.read_target_weight > 0.0F && acfg.enable_reading_heads);
        qboost_4seat = (train_privq && cfg.qboost_4seat);
        ev_stride = std::max(
            acfg.effective_max_events(),
            train_privq ? qcfg.effective_max_events() : kV72MaxEvents
        );

        ck(cudaSetDevice(dev), "bc init setDevice");
        initialized = true;
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "bc init stream");
        ck(cudaStreamCreateWithFlags(&enc_stream, cudaStreamNonBlocking), "bc init enc_stream");

        const bool need_events = acfg.enable_event_gru || (train_privq && qcfg.enable_event_gru);
        for (int s = 0; s < 2; ++s) {
            slots[s].init(*this, tables, cfg.seed, need_events);
        }

        actor.allocate_and_init(acfg, cfg.seed, true, false);
        ws_a.allocate(acfg, batch_size, static_cast<int>(cap_cands), false, false);
        if (train_privq) {
            privq.allocate_and_init(
                qcfg,
                mix_u64_bc(cfg.seed ^ 0x517CC1B727220A95ULL),
                true,
                qboost_4seat
            );
            ws_q.allocate(qcfg, batch_size, static_cast<int>(cap_cands), false, qboost_4seat);
        }

        if (use_muon) {
            opt_a.allocate(actor);
            if (train_privq) {
                opt_q.allocate(privq);
            }
        } else {
            dalloc(am, actor.total_numel);
            dalloc(av, actor.total_numel);
            dalloc(agn, 8U);
            dalloc(anf, 2U);
            const auto amask = v72_build_adam_wd_mask(actor);
            dalloc(a_wd_mask, amask.size());
            ck(cudaMemcpyAsync(
                   a_wd_mask,
                   amask.data(),
                   amask.size(),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "bc h2d a_wd_mask");
            if (train_privq) {
                dalloc(qm, privq.total_numel);
                dalloc(qv, privq.total_numel);
                dalloc(qgn, 8U);
                dalloc(qnf, 2U);
                const auto qmask = v72_build_adam_wd_mask(privq);
                dalloc(q_wd_mask, qmask.size());
                ck(cudaMemcpyAsync(
                       q_wd_mask,
                       qmask.data(),
                       qmask.size(),
                       cudaMemcpyHostToDevice,
                       stream
                   ),
                   "bc h2d q_wd_mask");
            }
        }

        const Sz cc = static_cast<Sz>(cap_cands);
        halloc(h_ce_stats_pin, 7U);
        halloc(h_al7_pin, 7U);
        halloc(h_ql7_pin, 7U);
        halloc(h_val4_pin, 4U);
        halloc(h_mismatch_pin, 1U);
        halloc(h_gn_pin, 2U);

        dalloc(d_logits, cc);
        dalloc(d_ce_stats7, 7U);
        dalloc(d_al7, 7U);
        dalloc(d_ql7, 7U);
        dalloc(d_val4, 4U);
        dalloc(d_mismatch, 1U);
    }

    void free_all() noexcept {
        if (initialized) {
            (void)cudaSetDevice(dev);
            if (enc_stream != nullptr) {
                (void)cudaStreamSynchronize(enc_stream);
            }
            if (stream != nullptr) {
                (void)cudaStreamSynchronize(stream);
            }
        }
        ws_q.free_all();
        ws_a.free_all();
        opt_q.free_all();
        opt_a.free_all();
        privq.free_all();
        actor.free_all();

        for (int s = 0; s < 2; ++s) {
            slots[s].free_all();
        }

        dfree(am);
        dfree(av);
        dfree(agn);
        dfree(anf);
        dfree(a_wd_mask);
        dfree(qm);
        dfree(qv);
        dfree(qgn);
        dfree(qnf);
        dfree(q_wd_mask);

        hfree(h_ce_stats_pin);
        hfree(h_al7_pin);
        hfree(h_ql7_pin);
        hfree(h_val4_pin);
        hfree(h_mismatch_pin);
        hfree(h_gn_pin);

        dfree(d_logits);
        dfree(d_ce_stats7);
        dfree(d_al7);
        dfree(d_ql7);
        dfree(d_val4);
        dfree(d_mismatch);

        if (enc_stream != nullptr) {
            (void)cudaStreamDestroy(enc_stream);
            enc_stream = nullptr;
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
        initialized = false;
    }

    ~BcRankCtx() noexcept {
        free_all();
    }

    BcRankCtx() = default;
    BcRankCtx(const BcRankCtx&) = delete;
    BcRankCtx& operator=(const BcRankCtx&) = delete;
};

void wait_slot_reusable(BcRankCtx& rk, BcRankCtx::BcEncodedSlot& sl) {
    ck(cudaSetDevice(rk.dev), "bc wait slot dev");
    if (sl.consume_pending) {
        ck(cudaEventSynchronize(sl.consume_done_ev), "bc wait slot consume");
        sl.consume_pending = false;
        sl.encode_pending = false;
        sl.h2d_pending = false;
    } else if (sl.encode_pending) {
        ck(cudaEventSynchronize(sl.encode_done_ev), "bc wait slot encode");
        sl.encode_pending = false;
        sl.h2d_pending = false;
    } else if (sl.h2d_pending) {
        ck(cudaEventSynchronize(sl.h2d_done_ev), "bc wait slot h2d");
        sl.h2d_pending = false;
    }
}

void pad_slot_tail(
    BcRankCtx::BcEncodedSlot& sl,
    int valid_n,
    int B,
    const mahcu::State& dummy_state
) {
    if (valid_n >= B) {
        return;
    }
    const mahcu::State& pad_ref = (valid_n > 0) ? sl.h_states_pin[0] : dummy_state;
    for (int i = valid_n; i < B; ++i) {
        const Sz iu = static_cast<Sz>(i);
        sl.h_states_pin[iu] = pad_ref;
        sl.h_meta.chosen_aid[iu] = 255U;
        sl.h_meta.forced[iu] = 1U;
        sl.h_meta.critic_keep[iu] = 0U;
        sl.h_meta.actor_seat[iu] = 0U;
        sl.h_meta.actor_weight[iu] = 0.0F;
        sl.h_meta.kyoku_delta_pts[iu] = 0.0F;
        const Sz b4 = iu * 4U;
        for (int p = 0; p < 4; ++p) {
            sl.h_meta.term_ranks4[b4 + static_cast<Sz>(p)] = 255U;
        }
    }
}

// Phase A (single-rank helper for validation): stage raw slice into sl pinned buffers.
void stage_slice_to_slot(
    BcRankCtx::BcEncodedSlot& sl,
    int B,
    const H3BcV72RawDecision* raw_slice,
    int valid_n,
    const mahcu::State& dummy_state,
    const mahcu::Tables& tables,
    bool for_eval,
    BcHostPool* pool_opt
) {
    auto fill_valid = [&](int i) {
        const Sz iu = static_cast<Sz>(i);
        const H3BcV72RawDecision& raw = raw_slice[iu];
        v72_bc_raw_to_mahcu_state(raw, sl.h_states_pin[iu], &tables);
        sl.h_meta.chosen_aid[iu] = raw.chosen_action_id;
        sl.h_meta.forced[iu] = raw.forced;
        sl.h_meta.critic_keep[iu] = raw.critic_keep;
        sl.h_meta.actor_seat[iu] = raw.pub.seat;
        sl.h_meta.actor_weight[iu] = for_eval ? 1.0F : raw.actor_weight;
        sl.h_meta.kyoku_delta_pts[iu] = static_cast<float>(raw.kyoku_delta_pts);
        const Sz b4 = iu * 4U;
        for (int p = 0; p < 4; ++p) {
            sl.h_meta.term_ranks4[b4 + static_cast<Sz>(p)] = raw.term_ranks4[p];
        }
    };

    if (pool_opt != nullptr) {
        pool_opt->parallel_for(valid_n, fill_valid);
    } else {
        for (int i = 0; i < valid_n; ++i) {
            fill_valid(i);
        }
    }
    pad_slot_tail(sl, valid_n, B, dummy_state);
}

// Phase A (training): wait for slot reuse across all W ranks, then convert all `got`
// raw decisions in one Grace-wide parallel_for into ranks[r]->slots[slot_idx].
void stage_global_to_slots(
    const std::vector<std::unique_ptr<BcRankCtx>>& ranks,
    int slot_idx,
    const H3BcV72RawDecision* raw_data,
    Sz got,
    const mahcu::State& dummy_state,
    const mahcu::Tables& tables,
    BcHostPool& host_pool,
    std::vector<int>& r_cnt_out
) {
    const int W = static_cast<int>(ranks.size());
    const Sz wu = static_cast<Sz>(W);
    for (int r = 0; r < W; ++r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        wait_slot_reusable(rk, rk.slots[slot_idx]);
    }

    const Sz base_n = got / wu;
    const Sz rem_n = got % wu;
    for (int r = 0; r < W; ++r) {
        r_cnt_out[static_cast<Sz>(r)] =
            static_cast<int>(base_n + (static_cast<Sz>(r) < rem_n ? 1U : 0U));
    }

    const Sz split = rem_n * (base_n + 1U);
    host_pool.parallel_for(static_cast<int>(got), [&](int idx_i) {
        const Sz idx = static_cast<Sz>(idx_i);
        Sz r_u = 0U;
        Sz loc_u = 0U;
        if (idx < split) {
            r_u = idx / (base_n + 1U);
            loc_u = idx - r_u * (base_n + 1U);
        } else {
            const Sz rem_idx = idx - split;
            r_u = rem_n + (rem_idx / base_n);
            loc_u = rem_idx % base_n;
        }
        auto& sl = ranks[r_u]->slots[slot_idx];
        const H3BcV72RawDecision& raw = raw_data[idx];
        v72_bc_raw_to_mahcu_state(raw, sl.h_states_pin[loc_u], &tables);
        sl.h_meta.chosen_aid[loc_u] = raw.chosen_action_id;
        sl.h_meta.forced[loc_u] = raw.forced;
        sl.h_meta.critic_keep[loc_u] = raw.critic_keep;
        sl.h_meta.actor_seat[loc_u] = raw.pub.seat;
        sl.h_meta.actor_weight[loc_u] = raw.actor_weight;
        sl.h_meta.kyoku_delta_pts[loc_u] = static_cast<float>(raw.kyoku_delta_pts);
        const Sz b4 = loc_u * 4U;
        for (int p = 0; p < 4; ++p) {
            sl.h_meta.term_ranks4[b4 + static_cast<Sz>(p)] = raw.term_ranks4[p];
        }
    });

    for (int r = 0; r < W; ++r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        pad_slot_tail(
            rk.slots[slot_idx],
            r_cnt_out[static_cast<Sz>(r)],
            rk.batch_size,
            dummy_state
        );
    }
}

// Phase B: enqueue all H2D copies, MahCu v7.2/v7.3 packet encoding, B2 unpack, padded-aux
// masking, chosen-action matching, and Q/cand target scatter asynchronously on `enc_s`.
void encode_slot_async(
    BcRankCtx& rk,
    BcRankCtx::BcEncodedSlot& sl,
    int valid_n,
    const V72ModelConfig& acfg,
    const V72ModelConfig& qcfg,
    const V72PayoffVec& payoff,
    bool for_eval,
    cudaStream_t enc_s
) {
    const int B = rk.batch_size;
    const Sz bu = static_cast<Sz>(B);

    sl.batch->upload_states_async(sl.h_states_pin, B, enc_s);
    ck(cudaMemcpyAsync(sl.d_chosen_aid, sl.h_meta.chosen_aid, bu, cudaMemcpyHostToDevice, enc_s),
       "bc h2d chosen_aid");
    ck(cudaMemcpyAsync(sl.d_forced, sl.h_meta.forced, bu, cudaMemcpyHostToDevice, enc_s),
       "bc h2d forced");
    ck(cudaMemcpyAsync(sl.d_critic_keep, sl.h_meta.critic_keep, bu, cudaMemcpyHostToDevice, enc_s),
       "bc h2d critic_keep");
    ck(cudaMemcpyAsync(sl.d_actor_seat, sl.h_meta.actor_seat, bu, cudaMemcpyHostToDevice, enc_s),
       "bc h2d actor_seat");
    ck(cudaMemcpyAsync(
           sl.d_term_ranks4,
           sl.h_meta.term_ranks4,
           bu * 4U,
           cudaMemcpyHostToDevice,
           enc_s
       ),
       "bc h2d term_ranks4");
    ck(cudaMemcpyAsync(
           sl.d_actor_weight,
           sl.h_meta.actor_weight,
           bu * sizeof(float),
           cudaMemcpyHostToDevice,
           enc_s
       ),
       "bc h2d actor_weight");
    ck(cudaMemcpyAsync(
           sl.d_kyoku_delta_pts,
           sl.h_meta.kyoku_delta_pts,
           bu * sizeof(float),
           cudaMemcpyHostToDevice,
           enc_s
       ),
       "bc h2d kyoku_delta");
    ck(cudaEventRecord(sl.h2d_done_ev, enc_s), "bc rec h2d done");
    sl.h2d_pending = true;

    const bool need_events = acfg.enable_event_gru || (rk.train_privq && qcfg.enable_event_gru);
    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = sl.tok71_bf16;
    pv.desc_i8 = sl.desc_dense;
    pv.tok_v72_pub_bf16 = sl.tok72_pub;
    pv.events_u32 = need_events ? sl.events_u32 : nullptr;
    pv.event_lens = need_events ? sl.ev_lens : nullptr;
    pv.tok_v72_priv_bf16 = rk.train_privq ? sl.tok72_priv : nullptr;
    pv.b1_cd1_4x37 = (!for_eval && rk.need_b1) ? sl.b1_counts : nullptr;
    pv.b1_row_sums_4 = (!for_eval && rk.need_b1) ? sl.b1_rows : nullptr;
    pv.b1_col_sums_37 = (!for_eval && rk.need_b1) ? sl.b1_cols : nullptr;
    pv.b2_wait_u64 = (!for_eval && rk.need_b2) ? sl.b2_wait_u64 : nullptr;
    pv.b2_danger_u64 = (!for_eval && rk.need_b2) ? sl.b2_danger_u64 : nullptr;
    pv.tok_ext_bf16 = rk.need_v73 ? sl.tok_ext : nullptr;
    pv.cand_feat_bf16 = rk.need_v73 ? sl.cand_feat_c : nullptr;
    pv.reading_opp_f32 = (!for_eval && rk.need_reading) ? sl.reading_opp : nullptr;
    pv.reading_tile_f32 = (!for_eval && rk.need_reading) ? sl.reading_tile : nullptr;
    pv.max_events = rk.ev_stride;
    pv.enable_s3_equiv = acfg.enable_s3_equiv || (rk.train_privq && qcfg.enable_s3_equiv);
    pv.compact_desc_i8 = sl.desc_compact;
    pv.compact_offsets = sl.offsets;
    pv.compact_lc = sl.lc;
    pv.d_tc2_out = sl.d_tc2;
    pv.h_tc2_pinned = sl.h_tc2_pin;
    pv.tc2_ready_event = sl.tc2_ready_ev;
    pv.compact_cap_cands = rk.cap_cands;

    {
        const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a_guard(true);
        sl.batch->encode_packet_v72_dense_async(pv, enc_s);
    }

    if (!for_eval && rk.need_b2) {
        const unsigned int blks_b2 = static_cast<unsigned int>((B * 102 + 255) / 256);
        v72_bc_unpack_b2_kernel<<<blks_b2, 256U, 0U, enc_s>>>(
            {sl.b2_wait_u64, sl.b2_danger_u64, sl.d_chosen_aid, sl.b2_wait, sl.b2_danger, B}
        );
        ck(cudaGetLastError(), "v72_bc_unpack_b2");
    }
    if (!for_eval && valid_n < B && (rk.need_b1 || rk.need_reading)) {
        const unsigned int blks_m = static_cast<unsigned int>((B + 255) / 256);
        v72_bc_mask_padded_aux_kernel<<<blks_m, 256U, 0U, enc_s>>>(
            {sl.d_chosen_aid,
             rk.need_b1 ? sl.b1_rows : nullptr,
             rk.need_b1 ? sl.b1_cols : nullptr,
             rk.need_b1 ? sl.b1_counts : nullptr,
             rk.need_reading ? sl.reading_opp : nullptr,
             rk.need_reading ? sl.reading_tile : nullptr,
             B}
        );
        ck(cudaGetLastError(), "v72_bc_mask_padded_aux");
    }

    launch_match_chosen_impl(
        {sl.desc_compact,
         sl.offsets,
         sl.lc,
         sl.d_chosen_aid,
         sl.d_term_ranks4,
         sl.d_actor_seat,
         sl.d_critic_keep,
         sl.d_chosen_idx,
         sl.d_rank4_rel,
         sl.d_hlgauss_mask,
         rk.d_mismatch,
         B},
        enc_s
    );

    if (!for_eval && (rk.need_privq_q || rk.need_cand_target)) {
        launch_scatter_q_targets_impl(
            {sl.offsets,
             sl.lc,
             sl.d_chosen_idx,
             sl.d_critic_keep,
             sl.d_rank4_rel,
             sl.d_kyoku_delta_pts,
             rk.need_privq_q ? sl.d_q_rk4_soft : nullptr,
             rk.need_privq_q ? sl.d_q_rk4_mask : nullptr,
             rk.need_privq_q ? sl.d_q_targets : nullptr,
             rk.need_privq_q ? sl.d_q_mask : nullptr,
             rk.qboost_4seat ? sl.d_q_rk4_opp_soft : nullptr,
             rk.qboost_4seat ? sl.d_q_rk4_opp_mask : nullptr,
             rk.need_cand_target ? sl.d_cand_target : nullptr,
             rk.need_cand_target ? sl.d_cand_target_mask : nullptr,
             payoff,
             B},
            enc_s
        );
    }

    ck(cudaEventRecord(sl.encode_done_ev, enc_s), "bc rec encode done");
    sl.encode_pending = true;
}

void step_adam_bc(
    V72ModelParams& mdl,
    float* m,
    float* v,
    float* gn,
    U32* nf,
    const std::uint8_t* wd_mask,
    float lr,
    float wd,
    float beta2,
    float max_grad_norm,
    U64 step_idx,
    cudaStream_t s
) {
    ck(cudaMemsetAsync(gn, 0, 4U * sizeof(float), s), "bc adam zero gn");
    ck(cudaMemsetAsync(nf, 0, sizeof(U32), s), "bc adam zero nf");
    hydra3::kernels::v8::launch_v8_component_gradnorm3(
        mdl.grad_f32,
        0U,
        mdl.muon_numel,
        mdl.total_numel,
        mdl.total_numel,
        gn,
        nf,
        s
    );
    v72_accum_opt_gen_stats(gn, nf, s);
    RlAdamWAnchorConfig ac{};
    ac.numel = mdl.total_numel;
    ac.lr = lr;
    ac.beta2 = beta2;
    ac.anchor_wd = wd;
    ac.max_grad_norm = max_grad_norm;
    const float st = static_cast<float>(std::max<U64>(1ULL, step_idx));
    ac.bc1_inv = 1.0F / (1.0F - std::pow(0.9F, st));
    ac.bc2_inv = 1.0F / (1.0F - std::pow(beta2, st));
    launch_v72_rl_cautious_adamw_anchor(
        ac,
        {mdl.master_f32, mdl.weight_bf16, nullptr, m, v, mdl.grad_f32, gn, nf, wd_mask},
        s
    );
    const int width = mdl.cfg.width;
    hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
        width,
        width,
        mdl.f32.w_sb1,
        mdl.bf16.w_sb1,
        1.0e-6F,
        s,
        nf
    );
    hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
        width,
        width,
        mdl.f32.w_sb2,
        mdl.bf16.w_sb2,
        1.0e-6F,
        s,
        nf
    );
    if (mdl.cfg.enable_s3_equiv) {
        v72_project_s3_equiv(mdl, s);
    }
}

V72CkptMetaInfo make_bc_ckpt_meta(
    const V72ModelConfig& mcfg,
    const std::string& arch_name,
    V72UtilityMode umode,
    U64 step,
    U64 total_decisions,
    bool is_ema,
    const char* ema_kind
) {
    V72CkptMetaInfo info{};
    info.arch = arch_name;
    info.utility_mode = v72_utility_mode_name(umode);
    info.gen = static_cast<int>(step);
    info.total_decisions = total_decisions;
    info.wire_cols = mcfg.wire_width;
    info.wire_version = mcfg.wire_version;
    info.max_events = mcfg.effective_max_events();
    info.is_ema = is_ema;
    info.privq_factorization_a = mcfg.is_priv_qcritic ? mcfg.privq_factorization_a : false;
    info.enable_event_gru = mcfg.enable_event_gru;
    info.enable_s3_equiv = mcfg.enable_s3_equiv;
    info.directed_graph_bias = mcfg.directed_graph_bias;
    info.enable_cand_direct = mcfg.enable_cand_direct;
    info.ema_kind = ema_kind;
    return info;
}

void save_bc_latest_and_ema(
    const BcRankCtx& r0,
    const V72BcConfig& cfg,
    const std::string& a_arch,
    const std::string& q_arch,
    U64 step,
    U64 decisions_seen
) {
    ck(cudaSetDevice(r0.dev), "bc save setDevice");
    ck(cudaStreamSynchronize(r0.stream), "bc save sync");

    const auto a_lat_meta = build_v72_ckpt_metadata(make_bc_ckpt_meta(
        r0.actor.cfg,
        a_arch,
        cfg.utility_mode,
        step,
        decisions_seen,
        false,
        "latest"
    ));
    const auto a_ema_meta = build_v72_ckpt_metadata(
        make_bc_ckpt_meta(r0.actor.cfg, a_arch, cfg.utility_mode, step, decisions_seen, true, "ema")
    );
    r0.actor.save_safetensors(cfg.out_dir + "/actor.latest.safetensors", false, &a_lat_meta);
    r0.actor.save_safetensors(cfg.out_dir + "/actor.ema.safetensors", true, &a_ema_meta);

    if (cfg.train_privq) {
        const auto q_lat_meta = build_v72_ckpt_metadata(make_bc_ckpt_meta(
            r0.privq.cfg,
            q_arch,
            cfg.utility_mode,
            step,
            decisions_seen,
            false,
            "latest"
        ));
        const auto q_ema_meta = build_v72_ckpt_metadata(make_bc_ckpt_meta(
            r0.privq.cfg,
            q_arch,
            cfg.utility_mode,
            step,
            decisions_seen,
            true,
            "ema"
        ));
        r0.privq.save_safetensors(cfg.out_dir + "/privq.latest.safetensors", false, &q_lat_meta);
        r0.privq.save_safetensors(cfg.out_dir + "/privq.ema.safetensors", true, &q_ema_meta);
    }
}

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

ValMetrics run_bc_val_eval(
    BcRankCtx& r0,
    const H3BcManifest* manifest,
    const V72BcConfig& cfg,
    const V72ModelConfig& acfg,
    const V72ModelConfig& qcfg,
    const mahcu::State& dummy_state,
    const mahcu::Tables& tables,
    BcHostPool& host_pool
) {
    ValMetrics vm{};
    if (cfg.val_max_decisions == 0ULL) {
        return vm;
    }
    ck(cudaSetDevice(r0.dev), "bc val setDevice");
    ck(cudaStreamSynchronize(r0.enc_stream), "bc val sync enc");
    ck(cudaStreamSynchronize(r0.stream), "bc val sync stream");
    for (int s = 0; s < 2; ++s) {
        r0.slots[s].h2d_pending = false;
        r0.slots[s].encode_pending = false;
        r0.slots[s].consume_pending = false;
    }

    r0.actor.sync_bf16_from_ema(r0.stream);
    if (cfg.train_privq) {
        r0.privq.sync_bf16_from_ema(r0.stream);
    }

    const int B = r0.batch_size;
    const V72PayoffVec payoff = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);
    auto& sl = r0.slots[0];

    H3BcV72StreamOpts vopts{};
    vopts.use_val = 1;
    vopts.chunk_decisions = std::min<Sz>(
        static_cast<Sz>(std::max(B, cfg.chunk_decisions)),
        static_cast<Sz>(std::max<U64>(static_cast<U64>(B), cfg.val_max_decisions))
    );
    vopts.num_workers = (cfg.num_workers > 0) ? static_cast<Sz>(cfg.num_workers) : 0U;
    vopts.has_shuffle_seed = 0;
    vopts.reservoir_decisions = 0U;
    vopts.player_weights_path_or_null = nullptr;
    vopts.actor_weight_min = 1.0F;
    vopts.actor_weight_max = 1.0F;
    vopts.critic_subsample_kyoku = 0;

    try {
        BcChunkPrefetcher pf(manifest, vopts);
        BcChunkCursor cur(pf);
        std::vector<H3BcV72RawDecision> batch_raw;

        ck(cudaMemsetAsync(r0.d_ce_stats7, 0, 7U * sizeof(float), r0.stream), "bc val zero ce");
        ck(cudaMemsetAsync(r0.d_val4, 0, 4U * sizeof(float), r0.stream), "bc val zero val4");

        U64 seen = 0ULL;
        while (seen < cfg.val_max_decisions) {
            const Sz want =
                static_cast<Sz>(std::min<U64>(static_cast<U64>(B), cfg.val_max_decisions - seen));
            const Sz got = cur.next_batch(batch_raw, want);
            if (got == 0U) {
                break;
            }
            seen += static_cast<U64>(got);

            // Previous val batch already synced tc2_ready_ev (after h2d_done_ev) on r0.stream,
            // so sl pinned buffers are safe to refill and r0.stream orders GPU buffer reuse.
            stage_slice_to_slot(
                sl,
                B,
                batch_raw.data(),
                static_cast<int>(got),
                dummy_state,
                tables,
                true,
                &host_pool
            );
            encode_slot_async(r0, sl, static_cast<int>(got), acfg, qcfg, payoff, true, r0.stream);
            ck(cudaEventSynchronize(sl.tc2_ready_ev), "bc val sync tc2");
            const int tc = static_cast<int>(std::min<U32>(sl.h_tc2_pin[0], r0.cap_cands));
            const int evlen = std::min<int>(r0.ev_stride, static_cast<int>(sl.h_tc2_pin[1]));
            if (tc <= 0) {
                continue;
            }

            V72ForwardInput ain{};
            ain.batch = B;
            ain.total_cands = tc;
            ain.tokens_bf16 = reinterpret_cast<const Bf16*>(sl.tok72_pub);
            ain.tok_ext_bf16 =
                acfg.is_v73_wire() ? reinterpret_cast<const Bf16*>(sl.tok_ext) : nullptr;
            ain.cand_feat_bf16 =
                acfg.is_v73_wire() ? reinterpret_cast<const Bf16*>(sl.cand_feat_c) : nullptr;
            ain.desc_i8 = sl.desc_compact;
            ain.offsets = sl.offsets;
            ain.legal_count = sl.lc;
            ain.events_u32 = (acfg.enable_event_gru && evlen > 0) ? sl.events_u32 : nullptr;
            ain.event_lens = (acfg.enable_event_gru && evlen > 0) ? sl.ev_lens : nullptr;
            ain.event_seq_len = acfg.enable_event_gru ? evlen : 0;
            ain.event_stride = acfg.enable_event_gru ? r0.ev_stride : 0;
            ain.skip_value_head = (cfg.train_privq || cfg.actor_rank4_weight <= 0.0F);
            ain.skip_belief_heads = true;
            ain.skip_q_pub_head = true;

            V72ForwardOutput aout{};
            v72_model_forward(r0.actor, r0.ws_a, ain, aout, false, r0.stream);

            launch_ce_loss_bwd_impl(
                {aout.action_logits,
                 sl.desc_compact,
                 sl.offsets,
                 sl.lc,
                 sl.d_chosen_idx,
                 sl.d_forced,
                 sl.d_actor_weight,
                 nullptr,
                 r0.d_ce_stats7,
                 B,
                 tc,
                 0.0F,
                 1.0F},
                r0.stream
            );

            const float* eval_q_rk4 = nullptr;
            const float* eval_v_rk4 =
                (!cfg.train_privq && cfg.actor_rank4_weight > 0.0F) ? aout.rank4_logits : nullptr;
            if (cfg.train_privq) {
                V72ForwardInput qin{};
                qin.batch = B;
                qin.total_cands = r0.need_privq_q ? tc : 0;
                qin.tokens_bf16 = reinterpret_cast<const Bf16*>(sl.tok72_priv);
                qin.tok_ext_bf16 =
                    qcfg.is_v73_wire() ? reinterpret_cast<const Bf16*>(sl.tok_ext) : nullptr;
                qin.cand_feat_bf16 = (r0.need_privq_q && qcfg.is_v73_wire())
                    ? reinterpret_cast<const Bf16*>(sl.cand_feat_c)
                    : nullptr;
                qin.desc_i8 = r0.need_privq_q ? sl.desc_compact : nullptr;
                qin.offsets = r0.need_privq_q ? sl.offsets : nullptr;
                qin.legal_count = r0.need_privq_q ? sl.lc : nullptr;
                qin.events_u32 = (qcfg.enable_event_gru && evlen > 0) ? sl.events_u32 : nullptr;
                qin.event_lens = (qcfg.enable_event_gru && evlen > 0) ? sl.ev_lens : nullptr;
                qin.event_seq_len = qcfg.enable_event_gru ? evlen : 0;
                qin.event_stride = qcfg.enable_event_gru ? r0.ev_stride : 0;
                qin.skip_value_head = (cfg.critic_rank4_weight <= 0.0F);
                qin.skip_belief_heads = true;
                qin.skip_q_pub_head = true;
                qin.q_payoff = payoff;
                qin.q_utility_mode = cfg.utility_mode;

                V72ForwardOutput qout{};
                v72_model_forward(r0.privq, r0.ws_q, qin, qout, false, r0.stream);
                eval_q_rk4 = qcfg.enable_dist_q_rank4 ? qout.q_rank4_logits : nullptr;
                eval_v_rk4 = (cfg.critic_rank4_weight > 0.0F) ? qout.rank4_logits : nullptr;
            }
            if (eval_q_rk4 != nullptr || eval_v_rk4 != nullptr) {
                const unsigned int raw_blk = static_cast<unsigned int>((B + 255) / 256);
                const unsigned int blks = (raw_blk < 64U) ? raw_blk : 64U;
                v72_bc_critic_eval_metrics_kernel<<<blks, 256U, 0U, r0.stream>>>(
                    {eval_q_rk4,
                     eval_v_rk4,
                     sl.offsets,
                     sl.lc,
                     sl.d_chosen_idx,
                     sl.d_critic_keep,
                     sl.d_rank4_rel,
                     r0.d_val4,
                     B}
                );
                ck(cudaGetLastError(), "v72_bc_critic_eval_metrics");
            }
        }

        ck(cudaMemcpyAsync(
               r0.h_ce_stats_pin,
               r0.d_ce_stats7,
               7U * sizeof(float),
               cudaMemcpyDeviceToHost,
               r0.stream
           ),
           "bc val d2h ce");
        ck(cudaMemcpyAsync(
               r0.h_val4_pin,
               r0.d_val4,
               4U * sizeof(float),
               cudaMemcpyDeviceToHost,
               r0.stream
           ),
           "bc val d2h val4");
        ck(cudaStreamSynchronize(r0.stream), "bc val sync");
        sl.h2d_pending = false;
        sl.encode_pending = false;
        sl.consume_pending = false;

        if (seen > 0ULL) {
            vm.ran = true;
            vm.decisions = seen;
            const double wsum = static_cast<double>(r0.h_ce_stats_pin[4]);
            if (wsum > 0.0) {
                vm.ce = static_cast<double>(r0.h_ce_stats_pin[0]) / wsum;
                vm.top1 = static_cast<double>(r0.h_ce_stats_pin[1]) / wsum;
                vm.top3 = static_cast<double>(r0.h_ce_stats_pin[2]) / wsum;
                vm.ent = static_cast<double>(r0.h_ce_stats_pin[3]) / wsum;
            }
            const double qcnt = static_cast<double>(r0.h_val4_pin[1]);
            const double vcnt = static_cast<double>(r0.h_val4_pin[3]);
            vm.q_ce = (qcnt > 0.0) ? (static_cast<double>(r0.h_val4_pin[0]) / qcnt) : 0.0;
            vm.v_ce = (vcnt > 0.0) ? (static_cast<double>(r0.h_val4_pin[2]) / vcnt) : 0.0;
        }
    } catch (...) {
        r0.actor.sync_bf16_from_f32(r0.stream);
        if (cfg.train_privq) {
            r0.privq.sync_bf16_from_f32(r0.stream);
        }
        (void)cudaStreamSynchronize(r0.stream);
        sl.h2d_pending = false;
        sl.encode_pending = false;
        sl.consume_pending = false;
        throw;
    }

    r0.actor.sync_bf16_from_f32(r0.stream);
    if (cfg.train_privq) {
        r0.privq.sync_bf16_from_f32(r0.stream);
    }
    return vm;
}

#endif  // HYDRA3_HAS_BC_RUST

}  // namespace

namespace bc_test {

void launch_ce_loss_bwd(const CeLossTestArgs& a, cudaStream_t stream) {
    V72BcCeArgs k{};
    k.logits = a.logits;
    k.desc_compact = a.desc_compact;
    k.offsets = a.offsets;
    k.lc = a.lc;
    k.chosen_idx = a.chosen_idx;
    k.forced = a.forced;
    k.actor_weight = a.actor_weight;
    k.d_logits_out = a.d_logits_out;
    k.stats_out7 = a.stats_out7;
    k.batch = a.batch;
    k.cand_cap = a.cand_cap;
    k.label_smoothing = a.label_smoothing;
    k.grad_scale = a.grad_scale;
    launch_ce_loss_bwd_impl(k, stream);
}

void launch_match_chosen(const MatchChosenTestArgs& a, cudaStream_t stream) {
    V72BcMatchArgs k{};
    k.desc_compact = a.desc_compact;
    k.offsets = a.offsets;
    k.lc = a.lc;
    k.chosen_action_id = a.chosen_action_id;
    k.term_ranks4_abs = a.term_ranks4_abs;
    k.actor_seat = a.actor_seat;
    k.critic_keep = a.critic_keep;
    k.chosen_idx_out = a.chosen_idx_out;
    k.rank4_rel_out = a.rank4_rel_out;
    k.hlgauss_mask_out = a.hlgauss_mask_out;
    k.mismatch_count = a.mismatch_count;
    k.batch = a.batch;
    launch_match_chosen_impl(k, stream);
}

void launch_scatter_q_targets(const ScatterQTestArgs& a, cudaStream_t stream) {
    V72BcQScatterArgs k{};
    k.offsets = a.offsets;
    k.lc = a.lc;
    k.chosen_idx = a.chosen_idx;
    k.critic_keep = a.critic_keep;
    k.rank4_rel = a.rank4_rel;
    k.kyoku_delta_pts = a.kyoku_delta_pts;
    k.q_rank4_soft_targets = a.q_rank4_soft_targets;
    k.q_rank4_mask = a.q_rank4_mask;
    k.q_targets = a.q_targets;
    k.q_mask = a.q_mask;
    k.q_rank4_opp_soft_targets = a.q_rank4_opp_soft_targets;
    k.q_rank4_opp_mask = a.q_rank4_opp_mask;
    k.cand_target_out = a.cand_target_out;
    k.cand_target_mask_out = a.cand_target_mask_out;
    k.payoff = a.payoff;
    k.batch = a.batch;
    launch_scatter_q_targets_impl(k, stream);
}

double last_ddp_max_abs_diff() noexcept {
    return g_last_ddp_max_abs_diff.load(std::memory_order_relaxed);
}

bool last_ddp_ranks_bit_identical() noexcept {
    return g_last_ddp_bit_identical.load(std::memory_order_relaxed);
}

}  // namespace bc_test

#ifndef HYDRA3_HAS_BC_RUST

V72BcSummary run_v72_bc_ddp(const V72BcConfig& cfg) {
    (void)cfg;
    throw std::runtime_error("bc-v72 requires HYDRA3_ENABLE_BC_RUST=ON");
}

#else

V72BcSummary run_v72_bc_ddp(const V72BcConfig& cfg) {
    if (cfg.batch_size <= 0) {
        throw std::invalid_argument("run_v72_bc_ddp: batch_size must be > 0");
    }
    if (cfg.grad_accum <= 0) {
        throw std::invalid_argument("run_v72_bc_ddp: grad_accum must be > 0");
    }
    if (cfg.out_dir.empty()) {
        throw std::invalid_argument("run_v72_bc_ddp: out_dir must be non-empty");
    }
    std::filesystem::create_directories(cfg.out_dir);

    mahcu::TableSet tables_owner{};
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_bc_ddp: load_tables failed: " + tbl_err);
    }

    const ResolvedCorpusArgs cargs = resolve_corpus_dirs(cfg);
    H3BcManifestSummary msum{};
    const ManifestGuard manifest(h3_bc_index_corpus_filtered(
        cargs.root_dir.c_str(),
        cfg.seed,
        0U,
        cfg.manifest_cache.empty() ? nullptr : cfg.manifest_cache.c_str(),
        cargs.allow_dirs_csv.empty() ? nullptr : cargs.allow_dirs_csv.c_str(),
        cargs.val_dirs_csv.empty() ? nullptr : cargs.val_dirs_csv.c_str(),
        cfg.tenhou_00a9_only ? 1 : 0,
        &msum
    ));
    if (manifest.ptr == nullptr) {
        throw std::runtime_error(
            std::string("run_v72_bc_ddp: h3_bc_index_corpus_filtered failed: ") + h3_bc_last_error()
        );
    }
    if (msum.train_count == 0U) {
        throw std::runtime_error("run_v72_bc_ddp: corpus manifest contains 0 training games");
    }

    const int W = std::max(1, cfg.gpus);
    std::vector<int> devs(static_cast<Sz>(W), 0);
    if (!cfg.test_same_gpu) {
        int visible = 0;
        ck(cudaGetDeviceCount(&visible), "bc getDeviceCount");
        if (W > visible) {
            throw std::invalid_argument(
                "run_v72_bc_ddp: requested gpus=" + std::to_string(W) +
                " exceeds visible CUDA devices=" + std::to_string(visible)
            );
        }
        for (int r = 0; r < W; ++r) {
            devs[static_cast<Sz>(r)] = r;
        }
    }

    const bool use_ddp = (W > 1) || cfg.test_same_gpu;
    hydra3::v71::V71DdpCollective ddp;
    if (use_ddp) {
        if (cfg.test_same_gpu) {
            ddp.init_test_host_only(devs);
        } else {
            ddp.init(devs, {}, 0);
        }
    }

    V72ModelConfig acfg = cfg.actor_cfg;
    acfg.is_priv_qcritic = false;
    acfg.wire_width = kV72PublicWireWidth;
    if (cfg.cand_target_weight > 0.0F) {
        acfg.enable_cand_target = true;
    }
    if (cfg.read_target_weight > 0.0F) {
        acfg.enable_reading_heads = true;
    }

    V72ModelConfig qcfg =
        cfg.privq_cfg.is_priv_qcritic ? cfg.privq_cfg : v72_make_priv_qcritic_for(acfg);
    qcfg.is_priv_qcritic = true;
    qcfg.wire_width = kV72PrivWireWidth;
    qcfg.privq_factorization_a = true;
    if (cfg.q_rk4_weight > 0.0F || cfg.qboost_4seat) {
        qcfg.enable_dist_q_rank4 = true;
    }

    const std::string a_arch_name = infer_arch_name(acfg);
    const std::string q_arch_name = infer_arch_name(qcfg);

    std::vector<std::unique_ptr<BcRankCtx>> ranks(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        ranks[static_cast<Sz>(r)] = std::make_unique<BcRankCtx>();
    }
    run_ranks(devs, cfg.test_same_gpu, [&](int r) {
        ranks[static_cast<Sz>(r)]
            ->init(r, devs[static_cast<Sz>(r)], cfg, acfg, qcfg, tables_owner.view);
    });

    // Rank-0 checkpoint warm-start (Actor + optional PrivQCritic).
    {
        auto& r0 = *ranks[0];
        ck(cudaSetDevice(r0.dev), "bc r0 init setDevice");
        if (!cfg.init_actor_ckpt.empty()) {
            r0.actor.load_safetensors(cfg.init_actor_ckpt, false);
        }
        if (cfg.train_privq) {
            if (!cfg.init_privq_ckpt.empty()) {
                r0.privq.load_safetensors(cfg.init_privq_ckpt, false);
            } else if (!cfg.init_actor_ckpt.empty()) {
                r0.privq.init_privq_from_actor(r0.actor, r0.stream);
            }
        }
        if (acfg.enable_s3_equiv) {
            v72_project_s3_equiv(r0.actor, r0.stream);
        }
        if (cfg.train_privq && qcfg.enable_s3_equiv) {
            v72_project_s3_equiv(r0.privq, r0.stream);
        }
        ck(cudaStreamSynchronize(r0.stream), "bc r0 init sync");
    }

    const Sz a_numel = ranks[0]->actor.total_numel;
    const Sz q_numel = cfg.train_privq ? ranks[0]->privq.total_numel : 0U;
    std::vector<void*> a_wbufs(static_cast<Sz>(W));
    std::vector<float*> a_gbufs(static_cast<Sz>(W));
    std::vector<void*> q_wbufs(static_cast<Sz>(W));
    std::vector<float*> q_gbufs(static_cast<Sz>(W));
    std::vector<cudaStream_t> streams(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        a_wbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.master_f32;
        a_gbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.grad_f32;
        if (cfg.train_privq) {
            q_wbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.master_f32;
            q_gbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.grad_f32;
        }
        streams[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->stream;
    }

    if (use_ddp && W > 1) {
        ddp.broadcast_bytes(a_wbufs, a_numel * sizeof(float), 0, streams);
        if (cfg.train_privq) {
            ddp.broadcast_bytes(q_wbufs, q_numel * sizeof(float), 0, streams);
        }
    }
    run_ranks(devs, cfg.test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        rk.actor.refresh_hyperball_radii(rk.stream);
        rk.actor.sync_bf16_from_f32(rk.stream);
        ck(cudaMemcpyAsync(
               rk.actor.ema_f32,
               rk.actor.master_f32,
               a_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               rk.stream
           ),
           "bc init actor ema");
        if (cfg.train_privq) {
            rk.privq.refresh_hyperball_radii(rk.stream);
            rk.privq.sync_bf16_from_f32(rk.stream);
            ck(cudaMemcpyAsync(
                   rk.privq.ema_f32,
                   rk.privq.master_f32,
                   q_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "bc init privq ema");
        }
        ck(cudaStreamSynchronize(rk.stream), "bc init sync");
    });

    // Valid dummy state for tail padding so upload_states_async always receives full B lanes.
    mahcu::State dummy_state{};
    {
        mahcu::u32 dummy_deal = 0U;
        mahcu::EngineConfig dcfg{};
        dcfg.fused_riichi = true;
        mahcu::reset_with_seed(
            tables_owner.view,
            dummy_state,
            cfg.seed ^ 0xD00DULL,
            dummy_deal,
            dcfg
        );
    }

    const int B = cfg.batch_size;
    const int ga = cfg.grad_accum;
    const Sz global_mb = static_cast<Sz>(W) * static_cast<Sz>(B);
    const float inv_ga_w = 1.0F / (static_cast<float>(ga) * static_cast<float>(W));
    const V72PayoffVec payoff = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);

    const int hw_cpus = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int host_pool_threads = cfg.test_same_gpu ? std::min(4, hw_cpus) : std::min(32, hw_cpus);
    BcHostPool host_pool(host_pool_threads);

    const int n_epochs = std::max(1, cfg.epochs);
    // Measured 2024-2026 Tenhou Houou + Majsoul Throne mean yield is ~620 raw decisions/game.
    const U64 est_epoch_decs = static_cast<U64>(msum.train_count) * 620ULL;
    const U64 est_total_steps = std::max<U64>(
        1ULL,
        (est_epoch_decs * static_cast<U64>(n_epochs)) /
            std::max<U64>(1ULL, static_cast<U64>(global_mb) * static_cast<U64>(ga))
    );
    const U64 sched_total_steps = (cfg.max_steps > 0ULL) ? cfg.max_steps : est_total_steps;

    const Sz eff_chunk_dec =
        std::max<Sz>(static_cast<Sz>(std::max(1, cfg.chunk_decisions)), global_mb);
    const Sz eff_reservoir = std::min<Sz>(
        static_cast<Sz>(std::max(0, cfg.reservoir_decisions)),
        static_cast<Sz>(msum.train_count) * 512U
    );

    std::ofstream logf(cfg.out_dir + "/metrics.jsonl", std::ios::app);
    std::printf(
        "[bc-v72-ddp] backend=%s gpus=%d actor=%s(%zu) privq=%s(%zu) B=%d ga=%d epochs=%d "
        "train_games=%zu val_games=%zu util=%s muon=%d\n",
        use_ddp ? ddp.backend_name() : "single-gpu",
        W,
        a_arch_name.c_str(),
        a_numel,
        cfg.train_privq ? q_arch_name.c_str() : "off",
        q_numel,
        B,
        ga,
        n_epochs,
        msum.train_count,
        msum.val_count,
        v72_utility_mode_name(cfg.utility_mode),
        cfg.use_muon ? 1 : 0
    );
    std::fflush(stdout);

    V72BcSummary summary{};
    summary.best_val_ce = std::numeric_limits<double>::infinity();
    summary.best_val_q_ce = std::numeric_limits<double>::infinity();
    bool has_val = false;
    bool has_best_q = false;

    const auto t_start = std::chrono::steady_clock::now();
    U64 step = 0ULL;
    U64 prev_cum_mm = 0ULL;
    U64 decs_since_log = 0ULL;
    bool stop_requested = false;

    std::vector<H3BcV72RawDecision> mb_raw;
    mb_raw.reserve(global_mb);
    std::vector<int> primed_r_cnt(static_cast<Sz>(W), 0);
    std::vector<int> tc_r(static_cast<Sz>(W), 0);
    std::vector<int> evlen_r(static_cast<Sz>(W), 0);

    for (int ep = 0; ep < n_epochs && !stop_requested; ++ep) {
        H3BcV72StreamOpts sopts{};
        sopts.use_val = 0;
        sopts.chunk_decisions = eff_chunk_dec;
        sopts.num_workers = (cfg.num_workers > 0) ? static_cast<Sz>(cfg.num_workers) : 0U;
        sopts.start_game = 0U;
        sopts.start_decision = 0U;
        sopts.has_shuffle_seed = 1;
        sopts.shuffle_seed = mix_u64_bc(cfg.seed ^ static_cast<U64>(ep + 1));
        sopts.reservoir_decisions = eff_reservoir;
        sopts.player_weights_path_or_null =
            cfg.player_weights_path.empty() ? nullptr : cfg.player_weights_path.c_str();
        sopts.actor_weight_min = cfg.actor_weight_min;
        sopts.actor_weight_max = cfg.actor_weight_max;
        sopts.critic_subsample_kyoku = cfg.critic_subsample_kyoku ? 1 : 0;

        BcChunkPrefetcher prefetcher(manifest.ptr, sopts);
        BcChunkCursor cursor(prefetcher);
        AsyncBcPrefetcher async_pf(cursor, global_mb);

        bool has_primed = false;
        bool epoch_eof = false;
        int primed_slot = 0;
        Sz primed_got = 0U;

        auto prime_next_batch = [&](int target_slot) -> bool {
            if (epoch_eof) {
                has_primed = false;
                primed_got = 0U;
                return false;
            }
            const Sz got = async_pf.pop(mb_raw);
            if (got == 0U) {
                epoch_eof = true;
                has_primed = false;
                primed_got = 0U;
                return false;
            }
            stage_global_to_slots(
                ranks,
                target_slot,
                mb_raw.data(),
                got,
                dummy_state,
                tables_owner.view,
                host_pool,
                primed_r_cnt
            );
            run_ranks(devs, cfg.test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                encode_slot_async(
                    rk,
                    rk.slots[target_slot],
                    primed_r_cnt[static_cast<Sz>(r)],
                    acfg,
                    qcfg,
                    payoff,
                    false,
                    rk.enc_stream
                );
            });
            has_primed = true;
            primed_slot = target_slot;
            primed_got = got;
            return true;
        };

        if (cfg.max_steps == 0ULL || step < cfg.max_steps) {
            (void)prime_next_batch(0);
        }

        for (;;) {
            if (cfg.max_steps > 0ULL && step >= cfg.max_steps) {
                stop_requested = true;
                break;
            }
            if (!has_primed) {
                if (!prime_next_batch(0)) {
                    break;
                }
            }

            // Prepare `ga` global microbatches; break cleanly at epoch EOF.
            int actual_mbs = 0;
            U64 step_decs = 0ULL;
            int last_consumed_slot = 0;

            run_ranks(devs, cfg.test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                rk.actor.zero_grad(rk.stream);
                if (cfg.train_privq) {
                    rk.privq.zero_grad(rk.stream);
                }
                ck(cudaMemsetAsync(rk.d_ce_stats7, 0, 7U * sizeof(float), rk.stream),
                   "bc zero ce_stats");
                ck(cudaMemsetAsync(rk.d_al7, 0, 7U * sizeof(float), rk.stream), "bc zero al7");
                ck(cudaMemsetAsync(rk.d_ql7, 0, 7U * sizeof(float), rk.stream), "bc zero ql7");
            });

            for (int mb = 0; mb < ga; ++mb) {
                if (!has_primed) {
                    break;
                }
                const int cur_slot = primed_slot;
                const Sz cur_got = primed_got;
                has_primed = false;
                last_consumed_slot = cur_slot;

                ++actual_mbs;
                step_decs += static_cast<U64>(cur_got);

                // Sync early [total_cands, max_evlen] from enc_stream (already completed in ~0ms
                // while rk.stream ran the prior microbatch!).
                for (int r = 0; r < W; ++r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    auto& sl = rk.slots[cur_slot];
                    ck(cudaSetDevice(rk.dev), "bc sync tc2 dev");
                    ck(cudaEventSynchronize(sl.tc2_ready_ev), "bc sync tc2");
                    tc_r[static_cast<Sz>(r)] =
                        static_cast<int>(std::min<U32>(sl.h_tc2_pin[0], rk.cap_cands));
                    evlen_r[static_cast<Sz>(r)] =
                        std::min<int>(rk.ev_stride, static_cast<int>(sl.h_tc2_pin[1]));
                }

                run_ranks(devs, cfg.test_same_gpu, [&](int r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    auto& sl = rk.slots[cur_slot];
                    ck(cudaStreamWaitEvent(rk.stream, sl.encode_done_ev, 0), "bc wait encode_done");

                    const int tc = tc_r[static_cast<Sz>(r)];
                    const int evlen = evlen_r[static_cast<Sz>(r)];
                    if (tc > 0) {
                        // 1. Actor Forward + BC CE Loss + Backward
                        V72ForwardInput ain{};
                        ain.batch = B;
                        ain.total_cands = tc;
                        ain.tokens_bf16 = reinterpret_cast<const Bf16*>(sl.tok72_pub);
                        ain.tok_ext_bf16 = acfg.is_v73_wire()
                            ? reinterpret_cast<const Bf16*>(sl.tok_ext)
                            : nullptr;
                        ain.cand_feat_bf16 = acfg.is_v73_wire()
                            ? reinterpret_cast<const Bf16*>(sl.cand_feat_c)
                            : nullptr;
                        ain.desc_i8 = sl.desc_compact;
                        ain.offsets = sl.offsets;
                        ain.legal_count = sl.lc;
                        ain.events_u32 =
                            (acfg.enable_event_gru && evlen > 0) ? sl.events_u32 : nullptr;
                        ain.event_lens =
                            (acfg.enable_event_gru && evlen > 0) ? sl.ev_lens : nullptr;
                        ain.event_seq_len = acfg.enable_event_gru ? evlen : 0;
                        ain.event_stride = acfg.enable_event_gru ? rk.ev_stride : 0;
                        ain.cd1_row_sums_4 = rk.need_b1 ? sl.b1_rows : nullptr;
                        ain.cd1_col_sums_37 = rk.need_b1 ? sl.b1_cols : nullptr;
                        ain.skip_value_head =
                            (cfg.actor_rank4_weight <= 0.0F && cfg.actor_hlgauss_weight <= 0.0F);
                        ain.skip_belief_heads = (!rk.need_b1 && !rk.need_b2 && !rk.need_reading);
                        ain.skip_q_pub_head = true;

                        V72ForwardOutput aout{};
                        v72_model_forward(rk.actor, rk.ws_a, ain, aout, true, rk.stream);

                        launch_ce_loss_bwd_impl(
                            {aout.action_logits,
                             sl.desc_compact,
                             sl.offsets,
                             sl.lc,
                             sl.d_chosen_idx,
                             sl.d_forced,
                             sl.d_actor_weight,
                             rk.d_logits,
                             rk.d_ce_stats7,
                             B,
                             tc,
                             cfg.label_smoothing,
                             inv_ga_w},
                            rk.stream
                        );

                        V72LossTargets atgt{};
                        atgt.external_d_logits_f32 = rk.d_logits;
                        atgt.distill_weight = 0.0F;
                        atgt.rank4_targets =
                            (cfg.actor_rank4_weight > 0.0F) ? sl.d_rank4_rel : nullptr;
                        atgt.rank4_weight = cfg.actor_rank4_weight * inv_ga_w;
                        atgt.hlgauss_targets =
                            (cfg.actor_hlgauss_weight > 0.0F) ? sl.d_kyoku_delta_pts : nullptr;
                        atgt.hlgauss_mask =
                            (cfg.actor_hlgauss_weight > 0.0F) ? sl.d_hlgauss_mask : nullptr;
                        atgt.hlgauss_weight = cfg.actor_hlgauss_weight * inv_ga_w;
                        atgt.b1_target_counts = rk.need_b1 ? sl.b1_counts : nullptr;
                        atgt.b1_weight = rk.need_b1 ? (cfg.b1_weight * inv_ga_w) : 0.0F;
                        atgt.b2_wait_targets = rk.need_b2 ? sl.b2_wait : nullptr;
                        atgt.b2_danger_targets = rk.need_b2 ? sl.b2_danger : nullptr;
                        atgt.b2_wait_weight = rk.need_b2 ? (cfg.b2_weight * inv_ga_w) : 0.0F;
                        atgt.b2_danger_weight = rk.need_b2 ? (cfg.b2_weight * inv_ga_w) : 0.0F;
                        atgt.b2_pos_weight = cfg.b2_pos_weight;
                        if (rk.need_cand_target) {
                            atgt.cand_target_targets = sl.d_cand_target;
                            atgt.cand_target_mask = sl.d_cand_target_mask;
                            atgt.cand_target_weight = cfg.cand_target_weight * inv_ga_w;
                            atgt.cand_target_stop_grad = cfg.cand_target_stop_grad;
                        }
                        if (rk.need_reading) {
                            atgt.read_opp_targets = sl.reading_opp;
                            atgt.read_tile_targets = sl.reading_tile;
                            atgt.read_target_weight = cfg.read_target_weight * inv_ga_w;
                        }
                        v72_model_backward_and_loss(
                            rk.actor,
                            rk.ws_a,
                            ain,
                            atgt,
                            rk.d_al7,
                            rk.stream
                        );

                        // 2. PrivQCritic Forward + Distributional Rank4 / Utility Q + ValueHead BWD
                        if (cfg.train_privq) {
                            V72ForwardInput qin{};
                            qin.batch = B;
                            qin.total_cands = rk.need_privq_q ? tc : 0;
                            qin.tokens_bf16 = reinterpret_cast<const Bf16*>(sl.tok72_priv);
                            qin.tok_ext_bf16 = qcfg.is_v73_wire()
                                ? reinterpret_cast<const Bf16*>(sl.tok_ext)
                                : nullptr;
                            qin.cand_feat_bf16 = (rk.need_privq_q && qcfg.is_v73_wire())
                                ? reinterpret_cast<const Bf16*>(sl.cand_feat_c)
                                : nullptr;
                            qin.desc_i8 = rk.need_privq_q ? sl.desc_compact : nullptr;
                            qin.offsets = rk.need_privq_q ? sl.offsets : nullptr;
                            qin.legal_count = rk.need_privq_q ? sl.lc : nullptr;
                            qin.events_u32 =
                                (qcfg.enable_event_gru && evlen > 0) ? sl.events_u32 : nullptr;
                            qin.event_lens =
                                (qcfg.enable_event_gru && evlen > 0) ? sl.ev_lens : nullptr;
                            qin.event_seq_len = qcfg.enable_event_gru ? evlen : 0;
                            qin.event_stride = qcfg.enable_event_gru ? rk.ev_stride : 0;
                            qin.skip_value_head =
                                (cfg.critic_rank4_weight <= 0.0F &&
                                 cfg.critic_hlgauss_weight <= 0.0F);
                            qin.skip_belief_heads = true;
                            qin.skip_q_pub_head = true;
                            qin.q_payoff = payoff;
                            qin.q_utility_mode = cfg.utility_mode;

                            V72ForwardOutput qout{};
                            v72_model_forward(rk.privq, rk.ws_q, qin, qout, true, rk.stream);

                            V72LossTargets qtgt{};
                            qtgt.distill_weight = 0.0F;
                            qtgt.b1_weight = 0.0F;
                            qtgt.b2_wait_weight = 0.0F;
                            qtgt.b2_danger_weight = 0.0F;
                            if (qcfg.enable_dist_q_rank4 && cfg.q_rk4_weight > 0.0F) {
                                qtgt.q_rank4_soft_targets = sl.d_q_rk4_soft;
                                qtgt.q_rank4_mask = sl.d_q_rk4_mask;
                                qtgt.q_rank4_weight = cfg.q_rk4_weight * inv_ga_w;
                                if (rk.qboost_4seat) {
                                    qtgt.q_rank4_opp_soft_targets = sl.d_q_rk4_opp_soft;
                                    qtgt.q_rank4_opp_mask = sl.d_q_rk4_opp_mask;
                                }
                            }
                            if (cfg.q_mse_weight > 0.0F) {
                                qtgt.q_targets = sl.d_q_targets;
                                qtgt.q_mask = sl.d_q_mask;
                                qtgt.q_weight = cfg.q_mse_weight * inv_ga_w;
                                qtgt.q_huber_delta = cfg.q_huber_delta;
                                qtgt.fix_qmse_jacobian = true;
                            }
                            qtgt.rank4_targets =
                                (cfg.critic_rank4_weight > 0.0F) ? sl.d_rank4_rel : nullptr;
                            qtgt.rank4_weight = cfg.critic_rank4_weight * inv_ga_w;
                            qtgt.hlgauss_targets =
                                (cfg.critic_hlgauss_weight > 0.0F) ? sl.d_kyoku_delta_pts : nullptr;
                            qtgt.hlgauss_mask =
                                (cfg.critic_hlgauss_weight > 0.0F) ? sl.d_hlgauss_mask : nullptr;
                            qtgt.hlgauss_weight = cfg.critic_hlgauss_weight * inv_ga_w;
                            qtgt.q_utility_mode = cfg.utility_mode;

                            v72_model_backward_and_loss(
                                rk.privq,
                                rk.ws_q,
                                qin,
                                qtgt,
                                rk.d_ql7,
                                rk.stream
                            );
                        }
                    }

                    ck(cudaEventRecord(sl.consume_done_ev, rk.stream), "bc rec consume_done");
                    sl.consume_pending = true;
                });

                // Overlap mb + 1 staging + encoding on enc_stream behind rk.stream compute.
                if (mb + 1 < ga) {
                    (void)prime_next_batch(cur_slot ^ 1);
                }
            }

            if (actual_mbs == 0) {
                break;
            }

            // 3. AllReduce summed FP32 gradients across all W ranks
            if (use_ddp && W > 1) {
                ddp.allreduce_sum_f32(a_gbufs, a_numel, streams);
                if (cfg.train_privq) {
                    ddp.allreduce_sum_f32(q_gbufs, q_numel, streams);
                }
            }

            ++step;
            const float cur_a_lr = wsd_lr_bc(
                cfg.actor_lr,
                cfg.lr_min_ratio,
                cfg.warmup_frac,
                cfg.wsd_stable_frac,
                step,
                sched_total_steps
            );
            const float cur_q_lr = wsd_lr_bc(
                cfg.critic_lr,
                cfg.lr_min_ratio,
                cfg.warmup_frac,
                cfg.wsd_stable_frac,
                step,
                sched_total_steps
            );

            // 4. Optimizer step (MuonV72 + AdamW + automatic S3-equiv projection) + EMA update
            run_ranks(devs, cfg.test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                if (cfg.use_muon) {
                    V72OptConfig a_ocfg{};
                    a_ocfg.lr_adamw = cur_a_lr;
                    a_ocfg.lr_muon = cur_a_lr * cfg.muon_lr_ratio;
                    a_ocfg.muon_wd = cfg.muon_wd;
                    a_ocfg.adam_wd = cfg.adam_wd;
                    a_ocfg.adam_beta2 = cfg.adam_beta2;
                    a_ocfg.max_grad_norm = cfg.max_grad_norm;
                    a_ocfg.bf16_ns = cfg.bf16_ns;
                    a_ocfg.ns_mode = cfg.ns_mode;
                    a_ocfg.step_idx = static_cast<int>(step);
                    v72_model_optimizer_step(rk.actor, rk.opt_a, rk.ws_a, a_ocfg, rk.stream);
                } else {
                    step_adam_bc(
                        rk.actor,
                        rk.am,
                        rk.av,
                        rk.agn,
                        rk.anf,
                        rk.a_wd_mask,
                        cur_a_lr,
                        cfg.adam_wd,
                        cfg.adam_beta2,
                        cfg.max_grad_norm,
                        step,
                        rk.stream
                    );
                }
                rk.actor.update_ema(cfg.ema_beta, rk.stream);

                if (cfg.train_privq) {
                    if (cfg.use_muon) {
                        V72OptConfig q_ocfg{};
                        q_ocfg.lr_adamw = cur_q_lr;
                        q_ocfg.lr_muon = cur_q_lr * cfg.muon_lr_ratio;
                        q_ocfg.muon_wd = cfg.critic_muon_wd;
                        q_ocfg.adam_wd = cfg.critic_wd;
                        q_ocfg.adam_beta2 = cfg.adam_beta2;
                        q_ocfg.max_grad_norm = cfg.max_grad_norm;
                        q_ocfg.bf16_ns = cfg.bf16_ns;
                        q_ocfg.ns_mode = cfg.ns_mode;
                        q_ocfg.step_idx = static_cast<int>(step);
                        v72_model_optimizer_step(rk.privq, rk.opt_q, rk.ws_q, q_ocfg, rk.stream);
                    } else {
                        step_adam_bc(
                            rk.privq,
                            rk.qm,
                            rk.qv,
                            rk.qgn,
                            rk.qnf,
                            rk.q_wd_mask,
                            cur_q_lr,
                            cfg.critic_wd,
                            cfg.adam_beta2,
                            cfg.max_grad_norm,
                            step,
                            rk.stream
                        );
                    }
                    rk.privq.update_ema(cfg.privq_ema_beta, rk.stream);
                }
            });

            summary.steps_done = step;
            summary.decisions_seen += step_decs;
            decs_since_log += step_decs;

            const bool is_last = (cfg.max_steps > 0ULL && step >= cfg.max_steps);
            const bool want_val =
                (msum.val_count > 0U && cfg.val_every > 0ULL &&
                 ((step % cfg.val_every) == 0ULL || is_last));
            const bool want_log =
                (step == 1ULL || is_last || want_val ||
                 (cfg.log_every > 0ULL && (step % cfg.log_every) == 0ULL));
            const bool want_save = (cfg.save_every > 0ULL && (step % cfg.save_every) == 0ULL);

            // Eliminate the step-boundary GPU bubble: on non-sync steps, immediately prime
            // step + 1, mb = 0 into (last_consumed_slot ^ 1) while rk.stream executes the
            // final microbatch, AllReduce, optimizer step, and EMA update. Skipping priming
            // on want_log/want_val/want_save/is_last guarantees d_mismatch is never written
            // concurrently with log readback and validation safely owns slots[0].
            if (actual_mbs == ga && !is_last && !want_log && !want_val && !want_save) {
                (void)prime_next_batch(last_consumed_slot ^ 1);
            }

            if (want_log || actual_mbs < ga) {
                for (int r = 0; r < W; ++r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    ck(cudaSetDevice(rk.dev), "bc log dev");
                    ck(cudaMemcpyAsync(
                           rk.h_ce_stats_pin,
                           rk.d_ce_stats7,
                           7U * sizeof(float),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "bc d2h ce");
                    ck(cudaMemcpyAsync(
                           rk.h_al7_pin,
                           rk.d_al7,
                           7U * sizeof(float),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "bc d2h al7");
                    ck(cudaMemcpyAsync(
                           rk.h_ql7_pin,
                           rk.d_ql7,
                           7U * sizeof(float),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "bc d2h ql7");
                    ck(cudaMemcpyAsync(
                           rk.h_mismatch_pin,
                           rk.d_mismatch,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "bc d2h mismatch");
                    const float* agn_src = cfg.use_muon ? rk.opt_a.grad_norm_sq_dev : rk.agn;
                    ck(cudaMemcpyAsync(
                           rk.h_gn_pin + 0,
                           agn_src,
                           sizeof(float),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "bc d2h agn");
                    if (cfg.train_privq) {
                        const float* qgn_src = cfg.use_muon ? rk.opt_q.grad_norm_sq_dev : rk.qgn;
                        ck(cudaMemcpyAsync(
                               rk.h_gn_pin + 1,
                               qgn_src,
                               sizeof(float),
                               cudaMemcpyDeviceToHost,
                               rk.stream
                           ),
                           "bc d2h qgn");
                    } else {
                        rk.h_gn_pin[1] = 0.0F;
                    }
                }

                double ce_sum = 0.0;
                double top1_sum = 0.0;
                double top3_sum = 0.0;
                double ent_sum = 0.0;
                double w_sum = 0.0;
                double al7_sum[7] = {};
                double ql7_sum[7] = {};
                U64 cum_mm = 0ULL;
                for (int r = 0; r < W; ++r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    ck(cudaSetDevice(rk.dev), "bc log sync dev");
                    ck(cudaStreamSynchronize(rk.stream), "bc log sync");
                    ce_sum += static_cast<double>(rk.h_ce_stats_pin[0]);
                    top1_sum += static_cast<double>(rk.h_ce_stats_pin[1]);
                    top3_sum += static_cast<double>(rk.h_ce_stats_pin[2]);
                    ent_sum += static_cast<double>(rk.h_ce_stats_pin[3]);
                    w_sum += static_cast<double>(rk.h_ce_stats_pin[4]);
                    for (int k = 0; k < 7; ++k) {
                        al7_sum[k] += static_cast<double>(rk.h_al7_pin[k]);
                        ql7_sum[k] += static_cast<double>(rk.h_ql7_pin[k]);
                    }
                    cum_mm += static_cast<U64>(rk.h_mismatch_pin[0]);
                }
                ck(cudaSetDevice(ranks[0]->dev), "bc log restore dev");

                const U64 delta_mm = (cum_mm >= prev_cum_mm) ? (cum_mm - prev_cum_mm) : 0ULL;
                prev_cum_mm = cum_mm;
                summary.action_mismatches = cum_mm;
                const double mb_scale = (actual_mbs < ga)
                    ? (static_cast<double>(ga) / static_cast<double>(actual_mbs))
                    : 1.0;
                const double train_ce = (w_sum > 0.0) ? (ce_sum / w_sum) : 0.0;
                const double train_top1 = (w_sum > 0.0) ? (top1_sum / w_sum) : 0.0;
                const double train_top3 = (w_sum > 0.0) ? (top3_sum / w_sum) : 0.0;
                const double train_ent = (w_sum > 0.0) ? (ent_sum / w_sum) : 0.0;
                const double train_q_ce =
                    (cfg.train_privq && qcfg.enable_dist_q_rank4 && cfg.q_rk4_weight > 0.0F)
                    ? (ql7_sum[4] * mb_scale / static_cast<double>(cfg.q_rk4_weight))
                    : 0.0;
                const double train_v_ce = (cfg.train_privq && cfg.critic_rank4_weight > 0.0F)
                    ? (ql7_sum[2] * mb_scale / static_cast<double>(cfg.critic_rank4_weight))
                    : ((cfg.actor_rank4_weight > 0.0F)
                           ? (al7_sum[2] * mb_scale / static_cast<double>(cfg.actor_rank4_weight))
                           : 0.0);
                const double train_b1 = (cfg.b1_weight > 0.0F)
                    ? (al7_sum[4] * mb_scale / static_cast<double>(cfg.b1_weight))
                    : 0.0;
                const double train_b2 = (cfg.b2_weight > 0.0F)
                    ? (0.5 * (al7_sum[5] + al7_sum[6]) * mb_scale /
                       static_cast<double>(cfg.b2_weight))
                    : 0.0;
                const double mm_rate = (decs_since_log > 0ULL)
                    ? (static_cast<double>(delta_mm) / static_cast<double>(decs_since_log))
                    : 0.0;
                decs_since_log = 0ULL;
                const double actor_gn =
                    std::sqrt(std::max(0.0, static_cast<double>(ranks[0]->h_gn_pin[0])));
                const double critic_gn =
                    std::sqrt(std::max(0.0, static_cast<double>(ranks[0]->h_gn_pin[1])));

                summary.last_train_ce = train_ce;
                summary.last_train_top1 = train_top1;
                summary.last_train_q_ce = train_q_ce;

                ValMetrics vm{};
                if (want_val) {
                    vm = run_bc_val_eval(
                        *ranks[0],
                        manifest.ptr,
                        cfg,
                        acfg,
                        qcfg,
                        dummy_state,
                        tables_owner.view,
                        host_pool
                    );
                    if (vm.ran) {
                        if (!has_val || vm.ce < summary.best_val_ce) {
                            has_val = true;
                            summary.best_val_ce = vm.ce;
                            summary.best_val_top1 = vm.top1;
                            const auto bmeta = build_v72_ckpt_metadata(make_bc_ckpt_meta(
                                acfg,
                                a_arch_name,
                                cfg.utility_mode,
                                step,
                                summary.decisions_seen,
                                true,
                                "best"
                            ));
                            const std::string p = cfg.out_dir + "/actor.best.safetensors";
                            ranks[0]->actor.save_safetensors(p, true, &bmeta);
                            summary.best_actor_ckpt = p;
                        }
                        const double critic_val_metric =
                            (qcfg.enable_dist_q_rank4 && cfg.q_rk4_weight > 0.0F) ? vm.q_ce
                                                                                  : vm.v_ce;
                        if (cfg.train_privq && critic_val_metric > 0.0 &&
                            (!has_best_q || critic_val_metric < summary.best_val_q_ce)) {
                            has_best_q = true;
                            summary.best_val_q_ce = critic_val_metric;
                            const auto qmeta = build_v72_ckpt_metadata(make_bc_ckpt_meta(
                                qcfg,
                                q_arch_name,
                                cfg.utility_mode,
                                step,
                                summary.decisions_seen,
                                true,
                                "best"
                            ));
                            const std::string qp = cfg.out_dir + "/privq.best.safetensors";
                            ranks[0]->privq.save_safetensors(qp, true, &qmeta);
                            summary.best_privq_ckpt = qp;
                        }
                    }
                }

                const double sec =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start)
                        .count();
                summary.decisions_per_sec =
                    (sec > 1.0e-6) ? (static_cast<double>(summary.decisions_seen) / sec) : 0.0;

                if (want_log) {
                    std::printf(
                        "[bc-v72 ep=%d step=%llu] dec=%llu (%.0f dec/s) ce=%.4f top1=%.3f "
                        "top3=%.3f ent=%.3f q_ce=%.4f v_ce=%.4f b1=%.4f b2=%.4f mm=%.5f "
                        "gn=%.2f/%.2f lr=%.2e",
                        ep,
                        static_cast<unsigned long long>(step),
                        static_cast<unsigned long long>(summary.decisions_seen),
                        summary.decisions_per_sec,
                        train_ce,
                        train_top1,
                        train_top3,
                        train_ent,
                        train_q_ce,
                        train_v_ce,
                        train_b1,
                        train_b2,
                        mm_rate,
                        actor_gn,
                        critic_gn,
                        static_cast<double>(cur_a_lr)
                    );
                    if (vm.ran) {
                        std::printf(
                            " | val_ce=%.4f val_top1=%.3f val_q_ce=%.4f val_v_ce=%.4f",
                            vm.ce,
                            vm.top1,
                            vm.q_ce,
                            vm.v_ce
                        );
                    }
                    std::printf("\n");
                    std::fflush(stdout);

                    if (logf) {
                        logf << "{\"step\":" << step << ",\"epoch\":" << ep
                             << ",\"decisions\":" << summary.decisions_seen
                             << ",\"decisions_per_sec\":" << summary.decisions_per_sec
                             << ",\"train_ce\":" << train_ce << ",\"train_top1\":" << train_top1
                             << ",\"train_top3\":" << train_top3 << ",\"train_ent\":" << train_ent
                             << ",\"train_q_ce\":" << train_q_ce << ",\"train_v_ce\":" << train_v_ce
                             << ",\"train_b1\":" << train_b1 << ",\"train_b2\":" << train_b2
                             << ",\"action_mismatch_rate\":" << mm_rate
                             << ",\"actor_grad_norm\":" << actor_gn
                             << ",\"critic_grad_norm\":" << critic_gn;
                        if (vm.ran) {
                            logf << ",\"val_ce\":" << vm.ce << ",\"val_top1\":" << vm.top1
                                 << ",\"val_q_ce\":" << vm.q_ce << ",\"val_v_ce\":" << vm.v_ce;
                        } else {
                            logf << ",\"val_ce\":null,\"val_top1\":null,\"val_q_ce\":null,"
                                    "\"val_v_ce\":null";
                        }
                        logf << "}\n";
                        logf.flush();
                    }
                }
            }

            if (want_save) {
                save_bc_latest_and_ema(
                    *ranks[0],
                    cfg,
                    a_arch_name,
                    q_arch_name,
                    step,
                    summary.decisions_seen
                );
            }
            if (actual_mbs < ga) {
                break;
            }
        }
    }

    run_ranks(devs, cfg.test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        ck(cudaStreamSynchronize(rk.enc_stream), "bc end enc sync");
        ck(cudaMemcpyAsync(
               rk.h_mismatch_pin,
               rk.d_mismatch,
               sizeof(U32),
               cudaMemcpyDeviceToHost,
               rk.stream
           ),
           "bc end d2h mm");
        ck(cudaStreamSynchronize(rk.stream), "bc end sync");
    });
    {
        U64 final_mm = 0ULL;
        for (int r = 0; r < W; ++r) {
            final_mm += static_cast<U64>(ranks[static_cast<Sz>(r)]->h_mismatch_pin[0]);
        }
        summary.action_mismatches = final_mm;
    }

    // Record exact multi-rank lockstep parity when testing DDP on 1 GPU.
    if (W > 1 && cfg.test_same_gpu) {
        auto compare_buf = [&](const float* b0, const float* br, Sz n, int d0, int dr) {
            std::vector<float> h0(n);
            std::vector<float> hr(n);
            ck(cudaSetDevice(d0), "bc cmp d0");
            ck(cudaMemcpy(h0.data(), b0, n * sizeof(float), cudaMemcpyDeviceToHost), "bc cmp h0");
            ck(cudaSetDevice(dr), "bc cmp dr");
            ck(cudaMemcpy(hr.data(), br, n * sizeof(float), cudaMemcpyDeviceToHost), "bc cmp hr");
            double mx = 0.0;
            for (Sz i = 0U; i < n; ++i) {
                const double diff =
                    std::fabs(static_cast<double>(h0[i]) - static_cast<double>(hr[i]));
                if (diff > mx) {
                    mx = diff;
                }
            }
            return std::pair<double, bool>{
                mx,
                std::memcmp(h0.data(), hr.data(), n * sizeof(float)) == 0
            };
        };

        double max_diff = 0.0;
        bool all_bit_eq = true;
        for (int r = 1; r < W; ++r) {
            const auto [da, ba] = compare_buf(
                ranks[0]->actor.master_f32,
                ranks[static_cast<Sz>(r)]->actor.master_f32,
                a_numel,
                ranks[0]->dev,
                ranks[static_cast<Sz>(r)]->dev
            );
            max_diff = std::max(max_diff, da);
            all_bit_eq = all_bit_eq && ba;
            const auto [dae, bae] = compare_buf(
                ranks[0]->actor.ema_f32,
                ranks[static_cast<Sz>(r)]->actor.ema_f32,
                a_numel,
                ranks[0]->dev,
                ranks[static_cast<Sz>(r)]->dev
            );
            max_diff = std::max(max_diff, dae);
            all_bit_eq = all_bit_eq && bae;
            if (cfg.train_privq) {
                const auto [dq, bq] = compare_buf(
                    ranks[0]->privq.master_f32,
                    ranks[static_cast<Sz>(r)]->privq.master_f32,
                    q_numel,
                    ranks[0]->dev,
                    ranks[static_cast<Sz>(r)]->dev
                );
                max_diff = std::max(max_diff, dq);
                all_bit_eq = all_bit_eq && bq;
                const auto [dqe, bqe] = compare_buf(
                    ranks[0]->privq.ema_f32,
                    ranks[static_cast<Sz>(r)]->privq.ema_f32,
                    q_numel,
                    ranks[0]->dev,
                    ranks[static_cast<Sz>(r)]->dev
                );
                max_diff = std::max(max_diff, dqe);
                all_bit_eq = all_bit_eq && bqe;
            }
        }
        g_last_ddp_max_abs_diff.store(max_diff, std::memory_order_relaxed);
        g_last_ddp_bit_identical.store(all_bit_eq, std::memory_order_relaxed);
    }

    if (!has_val) {
        summary.best_val_ce = 0.0;
    }
    if (!has_best_q) {
        summary.best_val_q_ce = 0.0;
    }

    const double total_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    summary.decisions_per_sec =
        (total_sec > 1.0e-6) ? (static_cast<double>(summary.decisions_seen) / total_sec) : 0.0;

    save_bc_latest_and_ema(
        *ranks[0],
        cfg,
        a_arch_name,
        q_arch_name,
        summary.steps_done,
        summary.decisions_seen
    );
    summary.final_actor_ckpt = cfg.out_dir + "/actor.ema.safetensors";
    if (cfg.train_privq) {
        summary.final_privq_ckpt = cfg.out_dir + "/privq.ema.safetensors";
    }
    return summary;
}

#endif  // HYDRA3_HAS_BC_RUST

}  // namespace hydra3::v72
