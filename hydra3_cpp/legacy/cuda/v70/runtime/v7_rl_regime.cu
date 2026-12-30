#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "hydra3/kernels/v7_rl.cuh"

namespace hydra3::kernels {

namespace {

constexpr unsigned int kRegimeFullMask = 0xFFFFFFFFU;

struct RegimeAdvStatsKernelArgs {
    RegimeAdvPtrs ptrs;
    int num_dec = 0;
    int sp_games = 0;
    int critic_classes = 4;
    float ppo_lambda = 12.0f;
};

struct RegimeAdvNormKernelArgs {
    const std::uint16_t* d_slot = nullptr;
    float* d_adv = nullptr;
    int num_dec = 0;
    int sp_games = 0;
    float sp_mean = 0.0f;
    float sp_std = 0.0f;
    float lg_mean = 0.0f;
    float lg_std = 0.0f;
    bool norm_sp = false;
    bool norm_lg = false;
};

__device__ __forceinline__ float utility_from_rank_regime(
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

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(kRegimeFullMask, v, off);
    }
    return v;
}

__global__ __launch_bounds__(256) void compute_regime_adv_stats_kernel(RegimeAdvStatsKernelArgs a) {
    double sp_act = 0.0;
    double sp_adv = 0.0;
    double sp_adv2 = 0.0;
    double sp_bias = 0.0;
    double sp_all = 0.0;
    double lg_act = 0.0;
    double lg_adv = 0.0;
    double lg_adv2 = 0.0;
    double lg_bias = 0.0;
    double lg_all = 0.0;
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (d < a.num_dec) {
        const std::uint16_t slot = a.ptrs.d_slot[d];
        const bool is_sp = (static_cast<int>(slot) < a.sp_games);
        const std::uint32_t tid =
            static_cast<std::uint32_t>(slot) * 4U + static_cast<std::uint32_t>(a.ptrs.d_seat[d]);
        const float u_real =
            utility_from_rank_regime(a.ptrs.d_ranks4[tid], a.critic_classes, a.ppo_lambda);
        const float v_cur = (a.ptrs.d_old_value != nullptr) ? a.ptrs.d_old_value[d] : 0.0f;
        const double bias = static_cast<double>(v_cur - u_real);
        const bool is_act = (a.ptrs.d_legal_count[d] > 1U);
        const double adv = is_act ? static_cast<double>(a.ptrs.d_adv[d]) : 0.0;
        if (is_sp) {
            sp_bias = bias;
            sp_all = 1.0;
            if (is_act) {
                sp_act = 1.0;
                sp_adv = adv;
                sp_adv2 = adv * adv;
            }
        } else {
            lg_bias = bias;
            lg_all = 1.0;
            if (is_act) {
                lg_act = 1.0;
                lg_adv = adv;
                lg_adv2 = adv * adv;
            }
        }
    }

    sp_act = warp_sum_f64(sp_act);
    sp_adv = warp_sum_f64(sp_adv);
    sp_adv2 = warp_sum_f64(sp_adv2);
    sp_bias = warp_sum_f64(sp_bias);
    sp_all = warp_sum_f64(sp_all);
    lg_act = warp_sum_f64(lg_act);
    lg_adv = warp_sum_f64(lg_adv);
    lg_adv2 = warp_sum_f64(lg_adv2);
    lg_bias = warp_sum_f64(lg_bias);
    lg_all = warp_sum_f64(lg_all);

    __shared__ double sm[8][10];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        sm[warp][0] = sp_act;
        sm[warp][1] = sp_adv;
        sm[warp][2] = sp_adv2;
        sm[warp][3] = sp_bias;
        sm[warp][4] = sp_all;
        sm[warp][5] = lg_act;
        sm[warp][6] = lg_adv;
        sm[warp][7] = lg_adv2;
        sm[warp][8] = lg_bias;
        sm[warp][9] = lg_all;
    }
    __syncthreads();
    if (warp == 0 && lane < 10) {
        double tot = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += sm[w][lane];
        }
        if (tot != 0.0) {
            atomicAdd(&a.ptrs.d_stats_out[lane], tot);
        }
    }
}

__global__ __launch_bounds__(256) void apply_regime_adv_norm_kernel(RegimeAdvNormKernelArgs a) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (d >= a.num_dec) {
        return;
    }
    if (static_cast<int>(a.d_slot[d]) < a.sp_games) {
        if (a.norm_sp) {
            a.d_adv[d] = (a.d_adv[d] - a.sp_mean) / (a.sp_std + 1e-6f);
        }
    } else if (a.norm_lg) {
        a.d_adv[d] = (a.d_adv[d] - a.lg_mean) / (a.lg_std + 1e-6f);
    }
}

}  // namespace

void launch_collect_regime_adv_stats(
    const PpoAdvConfig& cfg,
    const RegimeAdvPtrs& ptrs,
    cudaStream_t stream
) {
    if (cfg.num_dec <= 0 || ptrs.d_stats_out == nullptr) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.num_dec + 255) / 256);
    const RegimeAdvStatsKernelArgs
        args{ptrs, cfg.num_dec, cfg.sp_games, cfg.critic_classes, cfg.ppo_lambda};
    compute_regime_adv_stats_kernel<<<blocks, 256U, 0, stream>>>(args);
}

void populate_regime_adv_stats(const double* h10, PpoAdvStats& stats) noexcept {
    if (h10 == nullptr) {
        return;
    }
    stats.has_regime_stats = true;
    const double sp_act = h10[0];
    if (sp_act > 0.0) {
        stats.sp_adv_mean = h10[1] / sp_act;
        stats.sp_adv_std =
            std::sqrt(std::max(0.0, (h10[2] / sp_act) - stats.sp_adv_mean * stats.sp_adv_mean));
    }
    if (h10[4] > 0.0) {
        stats.sp_critic_bias = h10[3] / h10[4];
    }
    const double lg_act = h10[5];
    if (lg_act > 0.0) {
        stats.lg_adv_mean = h10[6] / lg_act;
        stats.lg_adv_std =
            std::sqrt(std::max(0.0, (h10[7] / lg_act) - stats.lg_adv_mean * stats.lg_adv_mean));
    }
    if (h10[9] > 0.0) {
        stats.lg_critic_bias = h10[8] / h10[9];
    }
}

void launch_apply_regime_adv_norm(
    const RegimeAdvPtrs& ptrs,
    const PpoAdvConfig& cfg,
    const PpoAdvStats& stats,
    const double* h_regime10,
    cudaStream_t stream
) {
    if (cfg.num_dec <= 0 || h_regime10 == nullptr) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.num_dec + 255) / 256);
    const RegimeAdvNormKernelArgs args{
        ptrs.d_slot,
        ptrs.d_adv,
        cfg.num_dec,
        cfg.sp_games,
        static_cast<float>(stats.sp_adv_mean),
        static_cast<float>(stats.sp_adv_std),
        static_cast<float>(stats.lg_adv_mean),
        static_cast<float>(stats.lg_adv_std),
        h_regime10[0] > 0.0,
        h_regime10[5] > 0.0
    };
    apply_regime_adv_norm_kernel<<<blocks, 256U, 0, stream>>>(args);
}

}  // namespace hydra3::kernels
