#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kOptThreads = 256;
constexpr int kOptWarps = kOptThreads / 32;
constexpr unsigned int kMaxOptBlocks = 256U;
constexpr unsigned int kMaxCastBlocks = 2048U;
constexpr std::size_t kMinElemsPerCta = 1024U;

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ std::uint32_t splitmix64_rand16(
    std::uint64_t seed,
    std::uint32_t step,
    std::size_t idx
) {
    std::uint64_t z = seed ^ (static_cast<std::uint64_t>(step) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<std::uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL);
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31U);
    return static_cast<std::uint32_t>(z & 0xFFFFU);
}

// Fair Cast Stochastic Rounding (arXiv:2610.41073): unbiased FP32 -> BF16 cast
// adding uniform 16-bit noise to the truncated mantissa bits, safely handling
// NaN, Inf, max-normal overflow, and subnormals.
__device__ __forceinline__ __nv_bfloat16 sr_cast_f32_to_bf16(float x, std::uint32_t rand16) {
    const std::uint32_t bits = __float_as_uint(x);
    const std::uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits >= 0x7F800000U) {
        return __float2bfloat16(x);
    }
    if (abs_bits >= 0x7F7F0000U) {
        const std::uint32_t sign_hi = (bits >> 16U) & 0x8000U;
        return __ushort_as_bfloat16(static_cast<unsigned short>(sign_hi | 0x7F7FU));
    }
    const std::uint32_t rounded = bits + (rand16 & 0xFFFFU);
    return __ushort_as_bfloat16(static_cast<unsigned short>(rounded >> 16U));
}

__device__ __forceinline__ float resolve_group_lr(
    const CautiousAdamWConfig& cfg,
    const std::uint8_t* lr_group_id,
    std::size_t idx
) {
    const std::uint8_t grp = (lr_group_id != nullptr) ? lr_group_id[idx] : 0U;
    return (grp == 0U) ? cfg.lr_enc : ((grp == 1U) ? cfg.lr_scorer : cfg.lr_critic);
}

}  // namespace

__global__ void __launch_bounds__(kOptThreads, 4) v71_grad_norm_sq_kernel(
    const float* __restrict__ grad_f32,
    std::size_t total_numel,
    float* __restrict__ d_norm_sq_out,
    std::uint32_t* __restrict__ d_nonfinite_out,
    float grad_scale
) {
    __shared__ double s_sq[kOptWarps];
    __shared__ std::uint32_t s_bad[kOptWarps];

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    double local_sq = 0.0;
    std::uint32_t bad = 0U;
    for (std::size_t i = tid; i < total_numel; i += stride) {
        const float g = grad_f32[i];
        if (!isfinite(g)) {
            bad = 1U;
        } else {
            const double gd = static_cast<double>(g);
            local_sq += gd * gd;
        }
    }

    local_sq = warp_sum_f64(local_sq);
    const std::uint32_t warp_bad = (__ballot_sync(kFullMask, bad != 0U) != 0U) ? 1U : 0U;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_sq[warp] = local_sq;
        s_bad[warp] = warp_bad;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        double tot_sq = 0.0;
        std::uint32_t any_bad = 0U;
#pragma unroll
        for (int w = 0; w < kOptWarps; ++w) {
            tot_sq += s_sq[w];
            any_bad |= s_bad[w];
        }
        const double gs = static_cast<double>(grad_scale);
        tot_sq *= gs * gs;
        const float tot_f32 = static_cast<float>(tot_sq);
        if (any_bad != 0U || !isfinite(grad_scale) || !isfinite(tot_f32)) {
            if (d_nonfinite_out != nullptr) {
                atomicOr(d_nonfinite_out, 1U);
            }
            if (d_norm_sq_out != nullptr) {
                atomicAdd(d_norm_sq_out, INFINITY);
            }
        } else if (d_norm_sq_out != nullptr && tot_f32 > 0.0F) {
            atomicAdd(d_norm_sq_out, tot_f32);
        }
    }
}

__global__ void __launch_bounds__(kOptThreads, 4) v71_cautious_adamw_step_kernel(
    CautiousAdamWConfig cfg,
    CautiousAdamWViews v,
    float bc1_inv,
    float bc2_inv
) {
    if (v.nonfinite_flag != nullptr && *v.nonfinite_flag != 0U) {
        return;
    }
    float clip_scale = 1.0F;
    if (v.grad_norm_sq != nullptr) {
        const float gn_sq = *v.grad_norm_sq;
        if (!isfinite(gn_sq)) {
            return;
        }
        if (cfg.max_grad_norm > 0.0F) {
            const float grad_norm = sqrtf(fmaxf(gn_sq, 0.0F));
            if (grad_norm > cfg.max_grad_norm) {
                clip_scale = cfg.max_grad_norm / grad_norm;
            }
        }
    }

    const float eff_scale = clip_scale * cfg.grad_scale;

    const std::size_t grid = static_cast<std::size_t>(gridDim.x);
    const std::size_t chunk = (cfg.total_numel + grid - 1U) / grid;
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * chunk;
    if (start >= cfg.total_numel) {
        return;
    }
    const std::size_t end = (start + chunk < cfg.total_numel) ? (start + chunk) : cfg.total_numel;
    const std::size_t tid = static_cast<std::size_t>(threadIdx.x);
    const std::size_t bdim = static_cast<std::size_t>(blockDim.x);
    const float one_m_b1 = 1.0F - cfg.beta1;
    const float one_m_b2 = 1.0F - cfg.beta2;
    const std::uint32_t eff_step = (cfg.step > 0U) ? cfg.step : 1U;

    __shared__ double s_align[kOptWarps];
    __shared__ double s_active[kOptWarps];
    __shared__ float s_cautious_scale;

    float cautious_scale = 1.0F;
    if (cfg.cautious) {
        double loc_aligned = 0.0;
        double loc_active = 0.0;
        for (std::size_t i = start + tid; i < end; i += bdim) {
            const float lr = resolve_group_lr(cfg, v.lr_group_id, i);
            const float g = v.grad_f32[i] * eff_scale;
            if (lr > 0.0F && g != 0.0F) {
                loc_active += 1.0;
                const float m_new = cfg.beta1 * v.m_f32[i] + one_m_b1 * g;
                if (m_new * g > 0.0F) {
                    loc_aligned += 1.0;
                }
            }
        }
        loc_aligned = warp_sum_f64(loc_aligned);
        loc_active = warp_sum_f64(loc_active);
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        if (lane == 0) {
            s_align[warp] = loc_aligned;
            s_active[warp] = loc_active;
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
            double tot_aligned = 0.0;
            double tot_active = 0.0;
#pragma unroll
            for (int w = 0; w < kOptWarps; ++w) {
                tot_aligned += s_align[w];
                tot_active += s_active[w];
            }
            const float phi =
                (tot_active > 0.0) ? static_cast<float>(tot_aligned / tot_active) : 1.0F;
            s_cautious_scale = 1.0F / fmaxf(phi, 1.0e-3F);
        }
        __syncthreads();
        cautious_scale = s_cautious_scale;
    }

    for (std::size_t i = start + tid; i < end; i += bdim) {
        const std::uint8_t grp = (v.lr_group_id != nullptr) ? v.lr_group_id[i] : 0U;
        const float lr = (grp == 0U) ? cfg.lr_enc : ((grp == 1U) ? cfg.lr_scorer : cfg.lr_critic);
        if (lr <= 0.0F) {
            continue;
        }

        const float g = v.grad_f32[i] * eff_scale;
        const float m_new = cfg.beta1 * v.m_f32[i] + one_m_b1 * g;
        const float v_new = cfg.beta2 * v.v_f32[i] + one_m_b2 * g * g;
        v.m_f32[i] = m_new;
        v.v_f32[i] = v_new;

        const float m_hat = m_new * bc1_inv;
        const float v_hat = v_new * bc2_inv;
        const float u_raw = m_hat / (sqrtf(fmaxf(v_hat, 0.0F)) + cfg.eps);
        float upd = u_raw;
        if (cfg.cautious) {
            upd = (m_new * g > 0.0F) ? (u_raw * cautious_scale) : 0.0F;
        }

        const std::uint8_t wd_mode = (v.apply_wd_mask != nullptr) ? v.apply_wd_mask[i] : 1U;
        const float wd_rate = (grp == 2U && cfg.weight_decay_critic >= 0.0F)
            ? cfg.weight_decay_critic
            : cfg.weight_decay;

        const float w_old = v.param_f32[i];
        float w_new = w_old;
        // Standard decoupled WD (cautious_wd == false) restores AdamW's 1/lambda box constraint
        // on outward-growing weights while keeping g != 0 gating when cautious == true so frozen
        // or zero-grad heads (even with residual momentum) stay bit-exact. Legacy sign-gated CWD
        // (arXiv:2510.12402) remains available via cautious_wd == true.
        const bool wd_active =
            !cfg.cautious || (cfg.cautious_wd ? (g != 0.0F && u_raw * w_old > 0.0F) : (g != 0.0F));
        if (wd_mode == 1U) {
            if (wd_rate > 0.0F && wd_active) {
                w_new -= lr * wd_rate * w_old;
            }
            if (v.anchor_f32 != nullptr && cfg.anchor_wd > 0.0F) {
                w_new -= lr * cfg.anchor_wd * (w_old - v.anchor_f32[i]);
            }
        } else if (wd_mode == 2U) {
            if (cfg.norm_wd > 0.0F && wd_active) {
                w_new -= lr * cfg.norm_wd * (w_old - 1.0F);
            }
        }
        w_new -= lr * upd;
        if (w_new != w_old) {
            v.param_f32[i] = w_new;
            if (v.param_bf16 != nullptr) {
                if (cfg.fair_cast_sr) {
                    const std::uint32_t r16 = splitmix64_rand16(cfg.sr_seed, eff_step, i);
                    v.param_bf16[i] = sr_cast_f32_to_bf16(w_new, r16);
                } else {
                    v.param_bf16[i] = __float2bfloat16(w_new);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(kOptThreads, 4) v71_cast_f32_to_bf16_kernel(
    const float* __restrict__ src_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    std::size_t numel,
    bool stochastic_round,
    std::uint64_t seed,
    std::uint32_t step
) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const bool aligned4 = !stochastic_round &&
        ((reinterpret_cast<std::uintptr_t>(src_f32) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(dst_bf16) & 7U) == 0U);
    if (aligned4) {
        const std::size_t n4 = numel >> 2U;
        const auto* src4 = reinterpret_cast<const float4*>(src_f32);
        auto* dst4 = reinterpret_cast<uint2*>(dst_bf16);
        for (std::size_t i = tid; i < n4; i += stride) {
            const float4 v = src4[i];
            const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
            const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
            uint2 packed{};
            packed.x = *reinterpret_cast<const unsigned int*>(&lo);
            packed.y = *reinterpret_cast<const unsigned int*>(&hi);
            dst4[i] = packed;
        }
        const std::size_t tail = n4 << 2U;
        if (tail + tid < numel) {
            dst_bf16[tail + tid] = __float2bfloat16(src_f32[tail + tid]);
        }
        return;
    }
    for (std::size_t i = tid; i < numel; i += stride) {
        const float x = src_f32[i];
        if (stochastic_round) {
            dst_bf16[i] = sr_cast_f32_to_bf16(x, splitmix64_rand16(seed, step, i));
        } else {
            dst_bf16[i] = __float2bfloat16(x);
        }
    }
}

__global__ void __launch_bounds__(kOptThreads, 4) v71_cast_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    std::size_t numel
) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < numel; i += stride) {
        dst_f32[i] = __bfloat162float(src_bf16[i]);
    }
}

void launch_v71_grad_norm_sq(
    const float* grad_f32,
    std::size_t total_numel,
    float* d_norm_sq_out,
    std::uint32_t* d_nonfinite_out,
    cudaStream_t s,
    float grad_scale
) {
    if (d_norm_sq_out != nullptr) {
        (void)cudaMemsetAsync(d_norm_sq_out, 0, sizeof(float), s);
    }
    if (d_nonfinite_out != nullptr) {
        (void)cudaMemsetAsync(d_nonfinite_out, 0, sizeof(std::uint32_t), s);
    }
    if (total_numel == 0U || grad_f32 == nullptr ||
        (d_norm_sq_out == nullptr && d_nonfinite_out == nullptr)) {
        return;
    }
    if (detail::query_cur_is_hopper() &&
        try_launch_v71_grad_norm_sq_h100(
            grad_f32,
            total_numel,
            d_norm_sq_out,
            d_nonfinite_out,
            s,
            grad_scale
        )) {
        return;
    }
    const std::size_t need = (total_numel + static_cast<std::size_t>(kOptThreads) - 1U) /
        static_cast<std::size_t>(kOptThreads);
    const unsigned int grid = static_cast<unsigned int>(
        (need < static_cast<std::size_t>(kMaxOptBlocks)) ? need : kMaxOptBlocks
    );
    v71_grad_norm_sq_kernel<<<grid, kOptThreads, 0, s>>>(
        grad_f32,
        total_numel,
        d_norm_sq_out,
        d_nonfinite_out,
        grad_scale
    );
}

void launch_v71_cautious_adamw_step(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    cudaStream_t s
) {
    if (cfg.total_numel == 0U || v.param_f32 == nullptr || v.grad_f32 == nullptr ||
        v.m_f32 == nullptr || v.v_f32 == nullptr) {
        return;
    }
    if (cfg.lr_enc <= 0.0F && cfg.lr_scorer <= 0.0F && cfg.lr_critic <= 0.0F) {
        return;
    }
    const std::uint32_t eff_step = (cfg.step > 0U) ? cfg.step : 1U;
    const double bc1 =
        1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(eff_step));
    const double bc2 =
        1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(eff_step));
    const float bc1_inv = static_cast<float>(1.0 / ((bc1 > 1.0e-12) ? bc1 : 1.0e-12));
    const float bc2_inv = static_cast<float>(1.0 / ((bc2 > 1.0e-12) ? bc2 : 1.0e-12));
    if (detail::query_cur_is_hopper() &&
        try_launch_v71_cautious_adamw_step_h100(cfg, v, bc1_inv, bc2_inv, s)) {
        return;
    }

    const std::size_t need = (cfg.total_numel + kMinElemsPerCta - 1U) / kMinElemsPerCta;
    const unsigned int grid = static_cast<unsigned int>(
        (need < static_cast<std::size_t>(kMaxOptBlocks)) ? need : kMaxOptBlocks
    );
    v71_cautious_adamw_step_kernel<<<grid, kOptThreads, 0, s>>>(cfg, v, bc1_inv, bc2_inv);
}

void launch_v71_cast_f32_to_bf16(
    const float* src_f32,
    __nv_bfloat16* dst_bf16,
    std::size_t numel,
    bool stochastic_round,
    std::uint64_t seed,
    std::uint32_t step,
    cudaStream_t s
) {
    if (numel == 0U || src_f32 == nullptr || dst_bf16 == nullptr) {
        return;
    }
    const std::size_t work = stochastic_round ? numel : ((numel + 3U) >> 2U);
    const std::size_t need =
        (work + static_cast<std::size_t>(kOptThreads) - 1U) / static_cast<std::size_t>(kOptThreads);
    const unsigned int grid = static_cast<unsigned int>(
        (need < static_cast<std::size_t>(kMaxCastBlocks)) ? need : kMaxCastBlocks
    );
    v71_cast_f32_to_bf16_kernel<<<grid, kOptThreads, 0, s>>>(
        src_f32,
        dst_bf16,
        numel,
        stochastic_round,
        seed,
        step
    );
}

void launch_v71_cast_bf16_to_f32(
    const __nv_bfloat16* src_bf16,
    float* dst_f32,
    std::size_t numel,
    cudaStream_t s
) {
    if (numel == 0U || src_bf16 == nullptr || dst_f32 == nullptr) {
        return;
    }
    const std::size_t need = (numel + static_cast<std::size_t>(kOptThreads) - 1U) /
        static_cast<std::size_t>(kOptThreads);
    const unsigned int grid = static_cast<unsigned int>(
        (need < static_cast<std::size_t>(kMaxCastBlocks)) ? need : kMaxCastBlocks
    );
    v71_cast_bf16_to_f32_kernel<<<grid, kOptThreads, 0, s>>>(src_bf16, dst_f32, numel);
}

}  // namespace hydra3::v71::kernels
