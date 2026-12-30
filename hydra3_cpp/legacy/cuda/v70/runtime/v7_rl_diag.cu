#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "hydra3/config.hpp"
#include "hydra3/kernels/v7_rl.cuh"

namespace hydra3::kernels {

namespace {

constexpr unsigned int kDiagFullMask = 0xFFFFFFFFU;
constexpr int kDiagDecWarps = 4;
constexpr int kDiagDecThreads = kDiagDecWarps * 32;
constexpr int kDecAccumCount = 80;
constexpr int kGameAccumCount = 8;
constexpr std::size_t kGameDoubleOff = static_cast<std::size_t>(kDecAccumCount);
constexpr std::size_t kMaxDoubleOff = kGameDoubleOff + static_cast<std::size_t>(kGameAccumCount);
constexpr std::size_t kDiagScratchUsedDoubles = kMaxDoubleOff + 2U;
static_assert(kDiagScratchUsedDoubles <= kAdvScratchDoubles);

__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return u ^ (((u & 0x80000000U) != 0U) ? 0xFFFFFFFFU : 0x80000000U);
}

double ordered_u32_to_double(std::uint32_t ord) noexcept {
    const std::uint32_t raw = ((ord & 0x80000000U) != 0U) ? (ord ^ 0x80000000U) : ~ord;
    float f = 0.0f;
    std::memcpy(&f, &raw, sizeof(f));
    return static_cast<double>(f);
}

__device__ __forceinline__ float diag_utility_from_rank(
    std::uint8_t rank,
    int critic_classes,
    float ppo_lambda
) {
    if (critic_classes != 4) {
        return 2.5f - static_cast<float>(rank);
    }
    const int cls = (rank < 1U) ? 0 : ((rank > 4U) ? 3 : static_cast<int>(rank) - 1);
    const float raw = (cls == 0) ? 6.0f : ((cls == 1) ? 3.0f : ((cls == 3) ? -ppo_lambda : 0.0f));
    return raw * (1.0f / 6.0f);
}

__global__ void __launch_bounds__(kDiagDecThreads) ppo_rollout_diag_dec_kernel(
    const std::int8_t* __restrict__ desc_i8,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const std::uint8_t* __restrict__ chosen_idx,
    const std::uint16_t* __restrict__ slot,
    const std::uint8_t* __restrict__ seat,
    const float* __restrict__ old_value,
    const float* __restrict__ old_logp,
    const float* __restrict__ anchor_logp,
    const float* __restrict__ adv,
    const float* __restrict__ actor_weight,
    const std::uint8_t* __restrict__ ranks4,
    const std::uint8_t* __restrict__ round_id,
    const std::uint8_t* __restrict__ step_flags,
    double* __restrict__ d_dec_diag,
    std::uint32_t* __restrict__ d_max_u32,
    int sp_games,
    int num_dec,
    int critic_classes,
    float ppo_lambda
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = static_cast<int>(blockIdx.x) * kDiagDecWarps + warp;

    __shared__ double sm[kDiagDecWarps][kDecAccumCount];
    __shared__ std::uint32_t sm_max_u32[kDiagDecWarps][4];
    for (int zi = lane; zi < kDecAccumCount; zi += 32) {
        sm[warp][zi] = 0.0;
    }
    if (lane < 4) {
        sm_max_u32[warp][lane] = 0U;
    }
    __syncwarp();

    if (d < num_dec) {
        const int lc = static_cast<int>(legal_count[d]);
        const int chosen = static_cast<int>(chosen_idx[d]);
        const bool is_actor = (lc > 1) && (chosen >= 0) && (chosen < lc) && (desc_i8 != nullptr) &&
            (offsets != nullptr);

        unsigned int legal_mask = 0U;
        int chosen_kind = -1;
        if (is_actor) {
            const std::uint32_t off = offsets[d];
            for (int k = lane; k < lc; k += 32) {
                const std::uint32_t row = off + static_cast<std::uint32_t>(k);
                const int kind = static_cast<int>(
                    desc_i8
                        [static_cast<std::size_t>(row) * static_cast<std::size_t>(kActionWidth) +
                         1U]
                );
                if (kind >= 0 && kind < 16) {
                    legal_mask |= (1U << static_cast<unsigned int>(kind));
                }
                if (k == chosen) {
                    chosen_kind = kind;
                }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                legal_mask |= __shfl_xor_sync(kDiagFullMask, legal_mask, s);
            }
            chosen_kind = __shfl_sync(kDiagFullMask, chosen_kind, chosen & 31);
        }

        if (lane == 0) {
            const int sl = (slot != nullptr) ? static_cast<int>(slot[d]) : 0;
            const int st = (seat != nullptr) ? static_cast<int>(seat[d]) : 0;
            const std::uint8_t rk =
                (ranks4 != nullptr) ? ranks4[static_cast<std::size_t>(sl) * 4U + st] : 2U;
            const float pred_u = (old_value != nullptr) ? old_value[d] : 0.0f;
            const float real_u = diag_utility_from_rank(rk, critic_classes, ppo_lambda);
            const double dp = static_cast<double>(pred_u);
            const double dr = static_cast<double>(real_u);
            const double err = dp - dr;

            const bool in_sp = (sl < sp_games);
            sm[warp][0] = in_sp ? 1.0 : 0.0;
            sm[warp][30] =
                (in_sp && step_flags != nullptr && (step_flags[d] & 1U) != 0U) ? 1.0 : 0.0;
            sm[warp][23] = dp;
            sm[warp][24] = dp * dp;
            sm[warp][25] = dr;
            sm[warp][26] = dr * dr;
            sm[warp][27] = err * err;
            sm[warp][28] = err;
            if (round_id != nullptr) {
                const int rid = static_cast<int>(round_id[d]);
                const int phase = (rid < 4) ? 0 : ((rid < 7) ? 1 : 2);
                const int pb = 56 + phase * 5;
                sm[warp][pb + 0] = dr;
                sm[warp][pb + 1] = dr * dr;
                sm[warp][pb + 2] = err * err;
                sm[warp][pb + 3] = err;
                sm[warp][pb + 4] = 1.0;
            }

            if (is_actor) {
                sm[warp][1] = 1.0;
                sm[warp][2] = static_cast<double>(lc);
                sm[warp][3] = (chosen_kind == 1) ? 1.0 : 0.0;
                sm[warp][4] = (chosen_kind == 2) ? 1.0 : 0.0;
                sm[warp][5] = (chosen_kind == 3) ? 1.0 : 0.0;
                sm[warp][6] = (chosen_kind == 4) ? 1.0 : 0.0;
                sm[warp][7] = (chosen_kind == 5) ? 1.0 : 0.0;
                const bool is_kan = (chosen_kind == 6 || chosen_kind == 7 || chosen_kind == 8);
                sm[warp][8] = is_kan ? 1.0 : 0.0;
                sm[warp][9] = (chosen_kind == 9) ? 1.0 : 0.0;
                sm[warp][10] = (chosen_kind == 10) ? 1.0 : 0.0;
                sm[warp][11] = (chosen_kind == 0) ? 1.0 : 0.0;
                sm[warp][31] = (in_sp && (chosen_kind == 9 || chosen_kind == 10)) ? 1.0 : 0.0;
                sm[warp][45] = (in_sp && chosen_kind == 9) ? 1.0 : 0.0;

                const unsigned int kCallMask = (1U << 4U) | (1U << 5U) | (1U << 6U);
                const unsigned int kKanMask = (1U << 6U) | (1U << 7U) | (1U << 8U);
                const bool call_opp =
                    ((legal_mask & kCallMask) != 0U) && ((legal_mask & (1U << 0U)) != 0U);
                const bool riichi_opp = ((legal_mask & (1U << 3U)) != 0U) &&
                    ((legal_mask & ((1U << 1U) | (1U << 2U))) != 0U);
                const bool disc_opp =
                    ((legal_mask & ((1U << 1U) | (1U << 2U))) != 0U) && !riichi_opp;
                const bool kan_opp = (legal_mask & kKanMask) != 0U;

                sm[warp][12] = call_opp ? 1.0 : 0.0;
                sm[warp][13] = (call_opp && (chosen_kind >= 4 && chosen_kind <= 6)) ? 1.0 : 0.0;
                sm[warp][14] = riichi_opp ? 1.0 : 0.0;
                sm[warp][15] = (riichi_opp && chosen_kind == 3) ? 1.0 : 0.0;
                sm[warp][16] = kan_opp ? 1.0 : 0.0;
                sm[warp][17] = (kan_opp && is_kan) ? 1.0 : 0.0;
                sm[warp][46] = (in_sp && riichi_opp && chosen_kind == 3) ? 1.0 : 0.0;
                sm[warp][32] = disc_opp ? 1.0 : 0.0;

                const bool has_old_lp = (old_logp != nullptr);
                const double neg_lp = has_old_lp ? static_cast<double>(-old_logp[d]) : 0.0;
                if (has_old_lp) {
                    if (disc_opp) {
                        sm[warp][33] = neg_lp;
                    }
                    if (call_opp) {
                        sm[warp][36] = neg_lp;
                    }
                    if (riichi_opp) {
                        sm[warp][39] = neg_lp;
                    }
                }

                if (adv != nullptr) {
                    const float a = adv[d];
                    const float abs_a = fabsf(a);
                    const double da = static_cast<double>(a);
                    sm[warp][18] = static_cast<double>(abs_a);
                    sm[warp][19] = (a > 0.0f) ? 1.0 : 0.0;
                    if (isfinite(a)) {
                        sm[warp][74] = da;
                        sm[warp][75] = da * da;
                        sm[warp][76] = da * da * da;
                        sm[warp][77] = 1.0;
                        const std::uint32_t ord = float_to_ordered_u32(a);
                        sm_max_u32[warp][0] = __float_as_uint(abs_a);
                        sm_max_u32[warp][2] = ord;
                        sm_max_u32[warp][3] = ~ord;
                    }
                    if (actor_weight == nullptr || actor_weight[d] > 0.0f) {
                        sm[warp][71] = da;
                        sm[warp][72] = da * da;
                        sm[warp][73] = 1.0;
                    }
                }

                const bool has_ak = (anchor_logp != nullptr && has_old_lp);
                float raw_kl = 0.0f;
                float abs_kl = 0.0f;
                if (has_ak) {
                    raw_kl = old_logp[d] - anchor_logp[d];
                    abs_kl = fabsf(raw_kl);
                    sm[warp][20] = static_cast<double>(abs_kl);
                    sm[warp][21] = (abs_kl >= 10.0f) ? 1.0 : 0.0;
                    sm[warp][22] = (raw_kl > 0.0f) ? 1.0 : 0.0;
                    sm[warp][29] = 1.0;
                    if (isfinite(abs_kl)) {
                        sm_max_u32[warp][1] = __float_as_uint(abs_kl);
                    }
                    if (disc_opp) {
                        sm[warp][34] = static_cast<double>(raw_kl);
                        sm[warp][35] = static_cast<double>(abs_kl);
                        sm[warp][42] = 1.0;
                    }
                    if (call_opp) {
                        sm[warp][37] = static_cast<double>(raw_kl);
                        sm[warp][38] = static_cast<double>(abs_kl);
                        sm[warp][43] = 1.0;
                    }
                    if (riichi_opp) {
                        sm[warp][40] = static_cast<double>(raw_kl);
                        sm[warp][41] = static_cast<double>(abs_kl);
                        sm[warp][44] = 1.0;
                    }
                }

                if (step_flags != nullptr && (step_flags[d] & 4U) != 0U) {
                    sm[warp][47] = 1.0;
                    sm[warp][48] = call_opp ? 1.0 : 0.0;
                    sm[warp][49] = (call_opp && chosen_kind >= 4 && chosen_kind <= 6) ? 1.0 : 0.0;
                    sm[warp][50] = riichi_opp ? 1.0 : 0.0;
                    sm[warp][51] = (riichi_opp && chosen_kind == 3) ? 1.0 : 0.0;
                    if (has_ak) {
                        sm[warp][52] = static_cast<double>(abs_kl);
                        sm[warp][53] = 1.0;
                    }
                    sm[warp][54] = (chosen_kind == 1) ? 1.0 : 0.0;
                    sm[warp][55] = (chosen_kind == 1 || chosen_kind == 2) ? 1.0 : 0.0;
                }
            }
        }
    }

    __syncthreads();
    if (tid < kDecAccumCount) {
        const double tot = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        if (tot != 0.0) {
            atomicAdd(&d_dec_diag[tid], tot);
        }
    }
    if (tid < 4) {
        const std::uint32_t m01 =
            (sm_max_u32[0][tid] > sm_max_u32[1][tid]) ? sm_max_u32[0][tid] : sm_max_u32[1][tid];
        const std::uint32_t m23 =
            (sm_max_u32[2][tid] > sm_max_u32[3][tid]) ? sm_max_u32[2][tid] : sm_max_u32[3][tid];
        const std::uint32_t blk_u = (m01 > m23) ? m01 : m23;
        if (blk_u > d_max_u32[tid]) {
            atomicMax(&d_max_u32[tid], blk_u);
        }
    }
}

__global__ void __launch_bounds__(256) ppo_rollout_diag_game_kernel(
    const std::int32_t* __restrict__ scores4,
    const std::uint8_t* __restrict__ ranks4,
    double* __restrict__ d_game_diag,
    int sp_seats
) {
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;
    double s4 = 0.0;
    double s5 = 0.0;
    double s6 = 0.0;
    double s7 = 0.0;

    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tid < sp_seats) {
        const double sc = static_cast<double>(scores4[tid]);
        const std::uint8_t rk = ranks4[tid];
        s0 = sc;
        s1 = sc * sc;
        s2 = (scores4[tid] < 0) ? 1.0 : 0.0;
        s3 = (rk == 1U) ? sc : 0.0;
        s4 = (rk == 4U) ? sc : 0.0;
        s5 = 1.0;
        s6 = (rk == 1U) ? 1.0 : 0.0;
        s7 = (rk == 4U) ? 1.0 : 0.0;
    }

    __shared__ double sm[8][kGameAccumCount];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_down_sync(kDiagFullMask, s0, off);
        s1 += __shfl_down_sync(kDiagFullMask, s1, off);
        s2 += __shfl_down_sync(kDiagFullMask, s2, off);
        s3 += __shfl_down_sync(kDiagFullMask, s3, off);
        s4 += __shfl_down_sync(kDiagFullMask, s4, off);
        s5 += __shfl_down_sync(kDiagFullMask, s5, off);
        s6 += __shfl_down_sync(kDiagFullMask, s6, off);
        s7 += __shfl_down_sync(kDiagFullMask, s7, off);
    }
    if (lane == 0) {
        sm[warp][0] = s0;
        sm[warp][1] = s1;
        sm[warp][2] = s2;
        sm[warp][3] = s3;
        sm[warp][4] = s4;
        sm[warp][5] = s5;
        sm[warp][6] = s6;
        sm[warp][7] = s7;
    }
    __syncthreads();
    if (warp == 0 && lane < kGameAccumCount) {
        double tot = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += sm[w][lane];
        }
        if (tot != 0.0) {
            atomicAdd(&d_game_diag[lane], tot);
        }
    }
}

void cuda_check_diag(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace

PpoRolloutDiagStats launch_collect_ppo_rollout_diag(
    const PpoRolloutDiagConfig& cfg,
    const PpoRolloutDiagViews& views,
    cudaStream_t stream
) {
    PpoRolloutDiagStats out{};
    if (cfg.num_dec <= 0 || views.scratch_doubles == nullptr) {
        return out;
    }

    cuda_check_diag(
        cudaMemsetAsync(views.scratch_doubles, 0, kDiagScratchUsedDoubles * sizeof(double), stream),
        "v7_rl_diag zero scratch"
    );

    auto* d_dec = views.scratch_doubles;
    auto* d_game = views.scratch_doubles + kGameDoubleOff;
    auto* d_max_u32 = reinterpret_cast<std::uint32_t*>(views.scratch_doubles + kMaxDoubleOff);

    const unsigned int dec_blocks =
        (static_cast<unsigned int>(cfg.num_dec) + static_cast<unsigned int>(kDiagDecWarps) - 1U) /
        static_cast<unsigned int>(kDiagDecWarps);
    ppo_rollout_diag_dec_kernel<<<dec_blocks, kDiagDecThreads, 0, stream>>>(
        views.desc_i8,
        views.offsets,
        views.legal_count,
        views.chosen_idx,
        views.slot,
        views.seat,
        views.old_value,
        views.old_logp,
        views.anchor_logp,
        views.adv,
        views.actor_weight,
        views.ranks4,
        views.round_id,
        views.step_flags,
        d_dec,
        d_max_u32,
        cfg.sp_games,
        cfg.num_dec,
        cfg.critic_classes,
        cfg.ppo_lambda
    );

    if (cfg.sp_games > 0 && views.scores4 != nullptr && views.ranks4 != nullptr) {
        const int sp_seats = cfg.sp_games * 4;
        const unsigned int game_blocks = static_cast<unsigned int>((sp_seats + 255) / 256);
        ppo_rollout_diag_game_kernel<<<game_blocks, 256U, 0, stream>>>(
            views.scores4,
            views.ranks4,
            d_game,
            sp_seats
        );
    }

    std::array<double, kDiagScratchUsedDoubles> h_stack{};
    double* h = (views.h_pinned_scratch != nullptr) ? views.h_pinned_scratch : h_stack.data();
    cuda_check_diag(
        cudaMemcpyAsync(
            h,
            views.scratch_doubles,
            kDiagScratchUsedDoubles * sizeof(double),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "v7_rl_diag copy scratch"
    );
    cuda_check_diag(cudaStreamSynchronize(stream), "v7_rl_diag sync");

    out.total_dec = static_cast<std::uint64_t>(cfg.num_dec);
    out.actor_dec = static_cast<std::uint64_t>(std::llround(h[1]));
    if (cfg.sp_games > 0) {
        out.sp_dec_per_game = h[0] / static_cast<double>(cfg.sp_games);
        out.mean_rounds_per_game = h[30] / static_cast<double>(cfg.sp_games);
    }
    if (h[30] > 0.0) {
        out.sp_draw_rate = std::clamp(1.0 - (h[31] / h[30]), 0.0, 1.0);
        const double inv_sr = 1.0 / (4.0 * h[30]);
        out.sp_win_rate = h[31] * inv_sr;
        out.sp_houjuu_rate = h[45] * inv_sr;
        out.sp_tsumo_rate = std::max(0.0, h[31] - h[45]) * inv_sr;
        out.sp_riichi_rate = h[46] * inv_sr;
    }
    const auto inv_tot = 1.0 / static_cast<double>(out.total_dec);
    out.pred_u_mean = h[23] * inv_tot;
    const double pred_var = std::max(0.0, (h[24] * inv_tot) - out.pred_u_mean * out.pred_u_mean);
    out.pred_u_std = std::sqrt(pred_var);
    out.real_u_mean = h[25] * inv_tot;
    const double real_var = std::max(0.0, (h[26] * inv_tot) - out.real_u_mean * out.real_u_mean);
    out.real_u_std = std::sqrt(real_var);
    out.critic_mse = h[27] * inv_tot;
    out.critic_bias = h[28] * inv_tot;

    if (out.actor_dec > 0U) {
        const double inv_a = 1.0 / static_cast<double>(out.actor_dec);
        out.mean_legal_actions = h[2] * inv_a;
        out.act_tedashi_rate = h[3] * inv_a;
        out.act_tsumogiri_rate = h[4] * inv_a;
        out.act_riichi_rate = h[5] * inv_a;
        out.act_chi_rate = h[6] * inv_a;
        out.act_pon_rate = h[7] * inv_a;
        out.act_kan_rate = h[8] * inv_a;
        out.act_ron_rate = h[9] * inv_a;
        out.act_tsumo_rate = h[10] * inv_a;
        out.act_pass_rate = h[11] * inv_a;
        out.adv_abs_mean = h[18] * inv_a;
        out.adv_frac_pos = h[19] * inv_a;
    }

    out.call_opps = static_cast<std::uint64_t>(std::llround(h[12]));
    out.riichi_opps = static_cast<std::uint64_t>(std::llround(h[14]));
    out.kan_opps = static_cast<std::uint64_t>(std::llround(h[16]));
    if (out.call_opps > 0U) {
        out.call_take_rate = h[13] / static_cast<double>(out.call_opps);
    }
    if (out.riichi_opps > 0U) {
        out.riichi_take_rate = h[15] / static_cast<double>(out.riichi_opps);
    }
    if (out.kan_opps > 0U) {
        out.kan_take_rate = h[17] / static_cast<double>(out.kan_opps);
    }

    if (h[29] > 0.0) {
        const double inv_kl = 1.0 / h[29];
        out.anchor_kl_abs_mean = h[20] * inv_kl;
        out.anchor_kl_clip_frac = h[21] * inv_kl;
        out.anchor_kl_pos_frac = h[22] * inv_kl;
    }

    std::uint32_t max_u32[4]{0U, 0U, 0U, 0U};
    std::memcpy(max_u32, &h[kMaxDoubleOff], sizeof(max_u32));
    float max_adv = 0.0f;
    float max_kl = 0.0f;
    std::memcpy(&max_adv, &max_u32[0], sizeof(max_adv));
    std::memcpy(&max_kl, &max_u32[1], sizeof(max_kl));
    out.adv_max_abs = static_cast<double>(max_adv);
    out.anchor_kl_max_abs = static_cast<double>(max_kl);
    if (max_u32[2] != 0U) {
        out.adv_max = ordered_u32_to_double(max_u32[2]);
    }
    if (max_u32[3] != 0U) {
        out.adv_min = ordered_u32_to_double(~max_u32[3]);
    }
    if (h[77] > 0.0) {
        const double inv_n = 1.0 / h[77];
        const double mu = h[74] * inv_n;
        const double m2 = h[75] * inv_n;
        const double m3 = h[76] * inv_n;
        const double var = std::max(0.0, m2 - mu * mu);
        if (var > 1e-12) {
            out.adv_skew = (m3 - 3.0 * mu * m2 + 2.0 * mu * mu * mu) / (var * std::sqrt(var));
        }
    }

    if (h[kGameDoubleOff + 5U] > 0.0) {
        const double inv_s = 1.0 / h[kGameDoubleOff + 5U];
        const double mean_sc = h[kGameDoubleOff + 0U] * inv_s;
        const double var_sc = std::max(0.0, (h[kGameDoubleOff + 1U] * inv_s) - mean_sc * mean_sc);
        out.sp_score_std = std::sqrt(var_sc);
        out.sp_bust_rate = h[kGameDoubleOff + 2U] * inv_s;
        out.sp_fourth_rate = h[kGameDoubleOff + 7U] * inv_s;
    }
    if (h[kGameDoubleOff + 6U] > 0.0) {
        out.sp_first_score_mean = h[kGameDoubleOff + 3U] / h[kGameDoubleOff + 6U];
    }
    if (h[kGameDoubleOff + 7U] > 0.0) {
        out.sp_fourth_score_mean = h[kGameDoubleOff + 4U] / h[kGameDoubleOff + 7U];
    }

    if (views.old_logp != nullptr) {
        if (h[32] > 0.0) {
            out.disc_entropy = h[33] / h[32];
        }
        if (h[12] > 0.0) {
            out.call_entropy = h[36] / h[12];
        }
        if (h[14] > 0.0) {
            out.riichi_entropy = h[39] / h[14];
        }
    }
    if (h[42] > 0.0) {
        out.disc_anchor_kl = h[34] / h[42];
        out.disc_anchor_kl_abs = h[35] / h[42];
    }
    if (h[43] > 0.0) {
        out.call_anchor_kl = h[37] / h[43];
        out.call_anchor_kl_abs = h[38] / h[43];
    }
    if (h[44] > 0.0) {
        out.riichi_anchor_kl = h[40] / h[44];
        out.riichi_anchor_kl_abs = h[41] / h[44];
    }

    out.opp_riichi_dec = static_cast<std::uint64_t>(std::llround(h[47]));
    if (h[48] > 0.0) {
        out.opp_riichi_call_take_rate = h[49] / h[48];
    }
    if (h[50] > 0.0) {
        out.opp_riichi_riichi_take_rate = h[51] / h[50];
    }
    if (h[55] > 0.0) {
        out.opp_riichi_tedashi_frac = h[54] / h[55];
    }
    if (h[53] > 0.0) {
        out.opp_riichi_anchor_kl_abs = h[52] / h[53];
    }

    auto calc_phase = [&](int pb, double& ev_out, double& bias_out) {
        const double cnt = h[pb + 4];
        if (cnt > 0.0) {
            const double inv = 1.0 / cnt;
            const double mu = h[pb + 0] * inv;
            const double var = std::max(0.0, (h[pb + 1] * inv) - mu * mu);
            const double mse = h[pb + 2] * inv;
            ev_out = 1.0 - mse / std::max(var, 1e-8);
            bias_out = h[pb + 3] * inv;
        }
    };
    calc_phase(56, out.critic_ev_east, out.critic_bias_east);
    calc_phase(61, out.critic_ev_south, out.critic_bias_south);
    calc_phase(66, out.critic_ev_s4, out.critic_bias_s4);

    if (h[73] > 0.0) {
        const double inv = 1.0 / h[73];
        out.adv_kept_mean = h[71] * inv;
        const double var_k = std::max(0.0, (h[72] * inv) - out.adv_kept_mean * out.adv_kept_mean);
        out.adv_kept_std = std::sqrt(var_k);
    }
    return out;
}

}  // namespace hydra3::kernels
