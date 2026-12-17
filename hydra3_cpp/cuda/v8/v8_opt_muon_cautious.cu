#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v8_opt_common.cuh"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"

namespace hydra3::kernels::v8 {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kOptBlockThreads = 256;
constexpr int kOptWarps = kOptBlockThreads / 32;
constexpr unsigned int kMaxGridBlocks = 256U;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float subwarp8_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 1));
    return v;
}

}  // namespace

// Two-phase zero-sync Muon Nesterov momentum prep + Frobenius normalization:
//   phase 0: m <- mu * m + g; x0 <- g + mu * m; atomicAdd(*d_frob_norm, ||x0||_F^2)
//   phase 1: x0 <- x0 * rsqrt(*d_frob_norm + 1e-12f) so ||X_0||_F == 1.0 for Polar Express / NS-5.
__global__ void __launch_bounds__(kOptBlockThreads, 4) v8_muon_momentum_prep_kernel(
    float* __restrict__ m_buf,
    const float* __restrict__ g_buf,
    __nv_bfloat16* __restrict__ x0_bf16,
    float* __restrict__ d_frob_norm,
    std::size_t numel,
    float mu,
    bool normalize_phase
) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    if (!normalize_phase) {
        float local_sq = 0.0f;
        for (std::size_t i = tid; i < numel; i += stride) {
            const float g = g_buf[i];
            const float m_new = mu * m_buf[i] + g;
            m_buf[i] = m_new;
            const float x0 = g + mu * m_new;
            if (x0_bf16 != nullptr) {
                x0_bf16[i] = __float2bfloat16(x0);
            }
            local_sq += x0 * x0;
        }
        const float w_sq = warp_sum_f32(local_sq);
        if ((static_cast<int>(threadIdx.x) & 31) == 0 && d_frob_norm != nullptr && w_sq > 0.0f) {
            atomicAdd(d_frob_norm, w_sq);
        }
    } else if (x0_bf16 != nullptr && d_frob_norm != nullptr) {
        const float inv_frob = rsqrtf(fmaxf(*d_frob_norm, 1.0e-12f));
        for (std::size_t i = tid; i < numel; i += stride) {
            const float x = __bfloat162float(x0_bf16[i]);
            x0_bf16[i] = __float2bfloat16(x * inv_frob);
        }
    }
}

// Applies orthogonalized Polar-Express / MuonClip / Pion update with RMS-matched
// scale 0.2*sqrt(max(rows, cols)), optional NorMuon row norm, 1-line Cautious
// Weight Decay (CWD), and optional inline 1x32 UE8M0 E4M3FN weight refresh.
__global__ void __launch_bounds__(kOptBlockThreads, 4) v8_muonclip_apply_vec4_kernel(
    float* __restrict__ weight_f32,
    __nv_bfloat16* __restrict__ weight_bf16_opt,
    std::uint8_t* __restrict__ weight_fp8_opt,
    std::uint8_t* __restrict__ weight_ue8m0_opt,
    const __nv_bfloat16* __restrict__ orth_update_bf16,
    const float* __restrict__ row_rms_opt,
    int rows,
    int cols,
    float lr,
    float weight_decay,
    float eff_rms_scale,
    bool cautious_wd,
    bool normuon_row_norm,
    bool refresh_mxfp8_1x32
) {
    const std::size_t numel = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t n4 = numel / 4U;
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const bool do_fp8 = refresh_mxfp8_1x32 && (weight_fp8_opt != nullptr) &&
        (weight_ue8m0_opt != nullptr) && ((cols & 31) == 0);

    auto* w4_ptr = reinterpret_cast<float4*>(weight_f32);
    const auto* u2_ptr = reinterpret_cast<const __nv_bfloat162*>(orth_update_bf16);
    auto* bf2_ptr =
        (weight_bf16_opt != nullptr) ? reinterpret_cast<__nv_bfloat162*>(weight_bf16_opt) : nullptr;
    auto* fp8_u32 = do_fp8 ? reinterpret_cast<std::uint32_t*>(weight_fp8_opt) : nullptr;

    const std::size_t cols_sz = static_cast<std::size_t>(cols);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t n4_ceil = ((n4 + 31U) / 32U) * 32U;

    for (std::size_t i = tid; i < n4_ceil; i += stride) {
        const bool valid = (i < n4);
        float nw0 = 0.0f;
        float nw1 = 0.0f;
        float nw2 = 0.0f;
        float nw3 = 0.0f;

        if (valid) {
            const float4 w = w4_ptr[i];
            const __nv_bfloat162 o01 = u2_ptr[i * 2U + 0U];
            const __nv_bfloat162 o23 = u2_ptr[i * 2U + 1U];
            float u0 = __bfloat162float(o01.x);
            float u1 = __bfloat162float(o01.y);
            float u2 = __bfloat162float(o23.x);
            float u3 = __bfloat162float(o23.y);

            if (normuon_row_norm && row_rms_opt != nullptr) {
                const std::size_t row = (i * 4U) / cols_sz;
                const float inv_r = 1.0f / fmaxf(row_rms_opt[row], 1.0e-6f);
                u0 *= inv_r;
                u1 *= inv_r;
                u2 *= inv_r;
                u3 *= inv_r;
            }

            nw0 = w.x - lr * eff_rms_scale * u0 -
                detail::cautious_wd_term(w.x, u0, lr, weight_decay, cautious_wd);
            nw1 = w.y - lr * eff_rms_scale * u1 -
                detail::cautious_wd_term(w.y, u1, lr, weight_decay, cautious_wd);
            nw2 = w.z - lr * eff_rms_scale * u2 -
                detail::cautious_wd_term(w.z, u2, lr, weight_decay, cautious_wd);
            nw3 = w.w - lr * eff_rms_scale * u3 -
                detail::cautious_wd_term(w.w, u3, lr, weight_decay, cautious_wd);

            w4_ptr[i] = make_float4(nw0, nw1, nw2, nw3);
            if (bf2_ptr != nullptr) {
                bf2_ptr[i * 2U + 0U] = __floats2bfloat162_rn(nw0, nw1);
                bf2_ptr[i * 2U + 1U] = __floats2bfloat162_rn(nw2, nw3);
            }
        }

        if (do_fp8) {
            // 8 contiguous threads x 4 floats = exact 32-element MXFP8 block;
            // all 32 warp lanes converge on subwarp8_max_f32 even on partial trailing warps.
            const float local_mx =
                valid ? fmaxf(fmaxf(fabsf(nw0), fabsf(nw1)), fmaxf(fabsf(nw2), fabsf(nw3))) : 0.0f;
            const float blk_mx = subwarp8_max_f32(local_mx);
            if (valid) {
                const std::uint8_t exp_u8 = detail::ue8m0_from_absmax_f32(blk_mx);
                const float inv_s = detail::ue8m0_inv_scale_f32(exp_u8);
                const std::uint32_t q0 =
                    static_cast<std::uint32_t>(detail::f32_to_e4m3fn_rn(nw0 * inv_s));
                const std::uint32_t q1 =
                    static_cast<std::uint32_t>(detail::f32_to_e4m3fn_rn(nw1 * inv_s));
                const std::uint32_t q2 =
                    static_cast<std::uint32_t>(detail::f32_to_e4m3fn_rn(nw2 * inv_s));
                const std::uint32_t q3 =
                    static_cast<std::uint32_t>(detail::f32_to_e4m3fn_rn(nw3 * inv_s));
                fp8_u32[i] = q0 | (q1 << 8U) | (q2 << 16U) | (q3 << 24U);
                if ((lane & 7) == 0) {
                    weight_ue8m0_opt[i >> 3U] = exp_u8;
                }
            }
        }
    }
}

struct CautiousAdamWLaunchArgs {
    CautiousAdamWConfig cfg{};
    CautiousAdamWViews v{};
    std::size_t n4 = 0U;
};

// Stage-3/4 RL default optimizer: Cautious-AdamW (beta2=0.95, arXiv:2411.16085)
// + Cautious Weight Decay (arXiv:2510.12402), zero host sync, float4 vectorized.
// Optional `live_mask4_opt` (bits 0..3 = live lanes) prevents kAlignElems padding
// from inflating `phi`, and `wd_mask4_opt` (bits 0..3 = WD-eligible lanes) keeps
// 1D RMSNorm gammas, biases, b_graph, attnres.q, alpha_sb, and pma_seeds decay-free.
__global__ void __launch_bounds__(kOptBlockThreads, 4) v8_cautious_adamw_vec4_kernel(
    CautiousAdamWLaunchArgs a
) {
    if (a.v.nonfinite_dev_opt != nullptr && *a.v.nonfinite_dev_opt != 0U) {
        return;
    }
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    float g_mult = a.cfg.grad_scale;
    if (a.v.grad_norm_dev_opt != nullptr && a.cfg.max_grad_norm > 0.0f) {
        const float gn = *a.v.grad_norm_dev_opt;
        if (!isfinite(gn)) {
            return;
        }
        if (gn > a.cfg.max_grad_norm) {
            g_mult *= (a.cfg.max_grad_norm / gn);
        }
    }

    auto* p4 = reinterpret_cast<float4*>(a.v.param_f32);
    auto* m4 = reinterpret_cast<float4*>(a.v.m_f32);
    auto* v4 = reinterpret_cast<float4*>(a.v.v_f32);
    const auto* g4 = reinterpret_cast<const float4*>(a.v.grad_f32);
    auto* bf2 = (a.v.param_bf16_opt != nullptr)
        ? reinterpret_cast<__nv_bfloat162*>(a.v.param_bf16_opt)
        : nullptr;
    const float lr = a.cfg.lr;
    const float beta1 = a.cfg.beta1;
    const float beta2 = a.cfg.beta2;
    const float eps = a.cfg.eps;
    const float weight_decay = a.cfg.weight_decay;
    const float bc1_inv = a.v.bc1_inv;
    const float bc2_inv = a.v.bc2_inv;
    const bool cautious_wd = a.cfg.cautious_wd;
    const bool cautious_mask = a.cfg.cautious_mask;
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;

    const std::size_t n4_ceil = ((a.n4 + 31U) / 32U) * 32U;

    for (std::size_t i = tid; i < n4_ceil; i += stride) {
        const bool valid = (i < a.n4);
        const unsigned int lmask = (valid && a.v.live_mask4_opt != nullptr)
            ? (static_cast<unsigned int>(a.v.live_mask4_opt[i]) & 0xFU)
            : (valid ? 0xFU : 0U);
        const unsigned int wdmask = (valid && a.v.wd_mask4_opt != nullptr)
            ? (static_cast<unsigned int>(a.v.wd_mask4_opt[i]) & 0xFU)
            : (valid ? 0xFU : 0U);
        float4 w{};
        float u0 = 0.0f;
        float u1 = 0.0f;
        float u2 = 0.0f;
        float u3 = 0.0f;
        unsigned int a_mask = 0U;

        if (valid && lmask != 0U) {
            w = p4[i];
            const float4 m = m4[i];
            const float4 v = v4[i];
            const float4 gr = g4[i];

            const float g0 = ((lmask & 1U) != 0U) ? (gr.x * g_mult) : 0.0f;
            const float g1 = ((lmask & 2U) != 0U) ? (gr.y * g_mult) : 0.0f;
            const float g2 = ((lmask & 4U) != 0U) ? (gr.z * g_mult) : 0.0f;
            const float g3 = ((lmask & 8U) != 0U) ? (gr.w * g_mult) : 0.0f;

            const float nm0 = ((lmask & 1U) != 0U) ? (beta1 * m.x + one_m_b1 * g0) : m.x;
            const float nm1 = ((lmask & 2U) != 0U) ? (beta1 * m.y + one_m_b1 * g1) : m.y;
            const float nm2 = ((lmask & 4U) != 0U) ? (beta1 * m.z + one_m_b1 * g2) : m.z;
            const float nm3 = ((lmask & 8U) != 0U) ? (beta1 * m.w + one_m_b1 * g3) : m.w;

            const float nv0 = ((lmask & 1U) != 0U) ? (beta2 * v.x + one_m_b2 * g0 * g0) : v.x;
            const float nv1 = ((lmask & 2U) != 0U) ? (beta2 * v.y + one_m_b2 * g1 * g1) : v.y;
            const float nv2 = ((lmask & 4U) != 0U) ? (beta2 * v.z + one_m_b2 * g2 * g2) : v.z;
            const float nv3 = ((lmask & 8U) != 0U) ? (beta2 * v.w + one_m_b2 * g3 * g3) : v.w;

            m4[i] = make_float4(nm0, nm1, nm2, nm3);
            v4[i] = make_float4(nv0, nv1, nv2, nv3);

            const float mh0 = nm0 * bc1_inv;
            const float mh1 = nm1 * bc1_inv;
            const float mh2 = nm2 * bc1_inv;
            const float mh3 = nm3 * bc1_inv;

            u0 = ((lmask & 1U) != 0U) ? (mh0 / (sqrtf(nv0 * bc2_inv) + eps)) : 0.0f;
            u1 = ((lmask & 2U) != 0U) ? (mh1 / (sqrtf(nv1 * bc2_inv) + eps)) : 0.0f;
            u2 = ((lmask & 4U) != 0U) ? (mh2 / (sqrtf(nv2 * bc2_inv) + eps)) : 0.0f;
            u3 = ((lmask & 8U) != 0U) ? (mh3 / (sqrtf(nv3 * bc2_inv) + eps)) : 0.0f;

            if (cautious_mask) {
                a_mask = ((((lmask & 1U) != 0U) && (mh0 * g0 > 0.0f)) ? 1U : 0U) |
                    ((((lmask & 2U) != 0U) && (mh1 * g1 > 0.0f)) ? 2U : 0U) |
                    ((((lmask & 4U) != 0U) && (mh2 * g2 > 0.0f)) ? 4U : 0U) |
                    ((((lmask & 8U) != 0U) && (mh3 * g3 > 0.0f)) ? 8U : 0U);
            }
        }

        if (cautious_mask) {
            a_mask &= lmask;
            const float lane_act = static_cast<float>(__popc(a_mask));
            const float lane_live = static_cast<float>(__popc(lmask));
            const float warp_act = warp_sum_f32(lane_act);
            const float warp_live = warp_sum_f32(lane_live);
            const float phi =
                (warp_live > 0.0f) ? fminf(4.0f, warp_live / fmaxf(warp_act, 1.0f)) : 1.0f;
            u0 = ((a_mask & 1U) != 0U) ? (phi * u0) : 0.0f;
            u1 = ((a_mask & 2U) != 0U) ? (phi * u1) : 0.0f;
            u2 = ((a_mask & 4U) != 0U) ? (phi * u2) : 0.0f;
            u3 = ((a_mask & 8U) != 0U) ? (phi * u3) : 0.0f;
        }

        if (valid && lmask != 0U) {
            const float wd0 = ((wdmask & 1U) != 0U) ? weight_decay : 0.0f;
            const float wd1 = ((wdmask & 2U) != 0U) ? weight_decay : 0.0f;
            const float wd2 = ((wdmask & 4U) != 0U) ? weight_decay : 0.0f;
            const float wd3 = ((wdmask & 8U) != 0U) ? weight_decay : 0.0f;
            const float nw0 = ((lmask & 1U) != 0U)
                ? (w.x - lr * u0 - detail::cautious_wd_term(w.x, u0, lr, wd0, cautious_wd))
                : w.x;
            const float nw1 = ((lmask & 2U) != 0U)
                ? (w.y - lr * u1 - detail::cautious_wd_term(w.y, u1, lr, wd1, cautious_wd))
                : w.y;
            const float nw2 = ((lmask & 4U) != 0U)
                ? (w.z - lr * u2 - detail::cautious_wd_term(w.z, u2, lr, wd2, cautious_wd))
                : w.z;
            const float nw3 = ((lmask & 8U) != 0U)
                ? (w.w - lr * u3 - detail::cautious_wd_term(w.w, u3, lr, wd3, cautious_wd))
                : w.w;

            p4[i] = make_float4(nw0, nw1, nw2, nw3);
            if (bf2 != nullptr) {
                bf2[i * 2U + 0U] = __floats2bfloat162_rn(nw0, nw1);
                bf2[i * 2U + 1U] = __floats2bfloat162_rn(nw2, nw3);
            }
        }
    }
}

// 1-in-32 optimizer-preconditioned Kantorovich-Wielandt PCGrad audit kernel:
// accumulates [<g_pol, P g_aux>, ||g_pol||_P^2, ||g_aux||_P^2] in FP64.
__global__ void __launch_bounds__(kOptBlockThreads, 4) v8_pcgrad_precond_dot_kernel(
    const float* __restrict__ g_pol,
    const float* __restrict__ g_aux,
    const float* __restrict__ precond_inv_v_opt,
    double* __restrict__ d_dot_and_norms3,
    std::size_t numel
) {
    __shared__ double s_red[kOptWarps][3];

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    double dot = 0.0;
    double np = 0.0;
    double na = 0.0;
    for (std::size_t i = tid; i < numel; i += stride) {
        const double gp = static_cast<double>(g_pol[i]);
        const double ga = static_cast<double>(g_aux[i]);
        const double p = (precond_inv_v_opt != nullptr)
            ? fmax(static_cast<double>(precond_inv_v_opt[i]), 0.0)
            : 1.0;
        dot += p * gp * ga;
        np += p * gp * gp;
        na += p * ga * ga;
    }

    dot = warp_sum_f64(dot);
    np = warp_sum_f64(np);
    na = warp_sum_f64(na);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_red[warp][0] = dot;
        s_red[warp][1] = np;
        s_red[warp][2] = na;
    }
    __syncthreads();

    if (warp == 0 && lane < 3) {
        double tot = 0.0;
#pragma unroll
        for (int w = 0; w < kOptWarps; ++w) {
            tot += s_red[w][lane];
        }
        if (tot != 0.0) {
            atomicAdd(&d_dot_and_norms3[lane], tot);
        }
    }
}

__global__ __launch_bounds__(kOptBlockThreads, 4) void v8_component_gradnorm3_kernel(
    const float* __restrict__ grad_f32,
    std::size_t start_n4,
    std::size_t actor_n4,
    std::size_t critic_n4,
    std::size_t n4,
    float* __restrict__ d_sum_sq4,
    std::uint32_t* __restrict__ d_nonfinite_flag
) {
    __shared__ float s_sum[kOptWarps][3];
    __shared__ std::uint32_t s_bad[kOptWarps];

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const auto* g4 = reinterpret_cast<const float4*>(grad_f32);

    float acc_enc = 0.0f;
    float acc_act = 0.0f;
    float acc_crit = 0.0f;
    std::uint32_t bad = 0U;
    for (std::size_t i = start_n4 + tid; i < n4; i += stride) {
        const float4 v = g4[i];
        const float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w) || !isfinite(sq)) {
            bad = 1U;
        }
        if (i < actor_n4) {
            acc_enc += sq;
        } else if (i < critic_n4) {
            acc_act += sq;
        } else {
            acc_crit += sq;
        }
    }

    acc_enc = warp_sum_f32(acc_enc);
    acc_act = warp_sum_f32(acc_act);
    acc_crit = warp_sum_f32(acc_crit);
    if (!isfinite(acc_enc) || !isfinite(acc_act) || !isfinite(acc_crit)) {
        bad = 1U;
    }
    const std::uint32_t warp_bad = (__ballot_sync(kFullMask, bad != 0U) != 0U) ? 1U : 0U;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_sum[warp][0] = acc_enc;
        s_sum[warp][1] = acc_act;
        s_sum[warp][2] = acc_crit;
        s_bad[warp] = warp_bad;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float te = 0.0f;
        float ta = 0.0f;
        float tc = 0.0f;
        std::uint32_t any_bad = 0U;
#pragma unroll
        for (int w = 0; w < kOptWarps; ++w) {
            te += s_sum[w][0];
            ta += s_sum[w][1];
            tc += s_sum[w][2];
            any_bad |= s_bad[w];
        }
        const float tot = te + ta + tc;
        if (!isfinite(tot) || !isfinite(te) || !isfinite(ta) || !isfinite(tc)) {
            any_bad = 1U;
        }
        if (tot != 0.0f) {
            const float prev = atomicAdd(&d_sum_sq4[0], tot);
            if (!isfinite(prev + tot)) {
                any_bad = 1U;
            }
        }
        if (te != 0.0f) {
            atomicAdd(&d_sum_sq4[1], te);
        }
        if (ta != 0.0f) {
            atomicAdd(&d_sum_sq4[2], ta);
        }
        if (tc != 0.0f) {
            atomicAdd(&d_sum_sq4[3], tc);
        }
        if (any_bad != 0U && d_nonfinite_flag != nullptr) {
            atomicOr(d_nonfinite_flag, 1U);
        }
    }
}

void launch_v8_muon_momentum_prep(
    int rows,
    int cols,
    float mu,
    float* m_buf,
    const float* g_buf,
    __nv_bfloat16* x0_bf16,
    float* d_frob_norm,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0 || m_buf == nullptr || g_buf == nullptr) {
        return;
    }
    const std::size_t numel = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const unsigned int blocks = static_cast<unsigned int>(
        (numel + static_cast<std::size_t>(kOptBlockThreads) - 1U) /
        static_cast<std::size_t>(kOptBlockThreads)
    );
    const unsigned int grid = (blocks < kMaxGridBlocks) ? blocks : kMaxGridBlocks;
    if (d_frob_norm != nullptr) {
        (void)cudaMemsetAsync(d_frob_norm, 0, sizeof(float), stream);
    }
    v8_muon_momentum_prep_kernel<<<grid, kOptBlockThreads, 0, stream>>>(
        m_buf,
        g_buf,
        x0_bf16,
        d_frob_norm,
        numel,
        mu,
        false
    );
    if (x0_bf16 != nullptr && d_frob_norm != nullptr) {
        v8_muon_momentum_prep_kernel<<<grid, kOptBlockThreads, 0, stream>>>(
            m_buf,
            g_buf,
            x0_bf16,
            d_frob_norm,
            numel,
            mu,
            true
        );
    }
}

void launch_v8_muonclip_apply_vec4(
    const MuonClipConfig& cfg,
    const MuonClipApplyViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.cols <= 0 || v.weight_f32 == nullptr ||
        v.orth_update_bf16 == nullptr) {
        return;
    }
    const std::size_t n4 =
        (static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.cols)) / 4U;
    if (n4 == 0U) {
        return;
    }
    const int max_dim = (cfg.rows > cfg.cols) ? cfg.rows : cfg.cols;
    const float eff_rms_scale = cfg.rms_match_scale * std::sqrt(static_cast<float>(max_dim));
    const unsigned int blocks = static_cast<unsigned int>(
        (n4 + static_cast<std::size_t>(kOptBlockThreads) - 1U) /
        static_cast<std::size_t>(kOptBlockThreads)
    );
    const unsigned int grid = (blocks < kMaxGridBlocks) ? blocks : kMaxGridBlocks;
    v8_muonclip_apply_vec4_kernel<<<grid, kOptBlockThreads, 0, stream>>>(
        v.weight_f32,
        v.weight_bf16_opt,
        v.weight_fp8_opt,
        v.weight_ue8m0_opt,
        v.orth_update_bf16,
        v.row_rms_opt,
        cfg.rows,
        cfg.cols,
        cfg.lr,
        cfg.weight_decay,
        eff_rms_scale,
        cfg.cautious_wd,
        cfg.normuon_row_norm,
        cfg.refresh_mxfp8_1x32
    );
}

void launch_v8_cautious_adamw_vec4(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    cudaStream_t stream
) {
    if (cfg.padded_numel == 0U || v.param_f32 == nullptr || v.m_f32 == nullptr ||
        v.v_f32 == nullptr || v.grad_f32 == nullptr) {
        return;
    }
    const std::size_t n4 = cfg.padded_numel / 4U;
    if (n4 == 0U) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(
        (n4 + static_cast<std::size_t>(kOptBlockThreads) - 1U) /
        static_cast<std::size_t>(kOptBlockThreads)
    );
    const unsigned int grid = (blocks < kMaxGridBlocks) ? blocks : kMaxGridBlocks;
    const CautiousAdamWLaunchArgs args{cfg, v, n4};
    v8_cautious_adamw_vec4_kernel<<<grid, kOptBlockThreads, 0, stream>>>(args);
}

void launch_v8_pcgrad_precond_dot(
    std::size_t numel,
    const float* g_pol,
    const float* g_aux,
    const float* precond_inv_v_opt,
    double* d_dot_and_norms3,
    cudaStream_t stream
) {
    if (numel == 0U || g_pol == nullptr || g_aux == nullptr || d_dot_and_norms3 == nullptr) {
        return;
    }
    (void)cudaMemsetAsync(d_dot_and_norms3, 0, 3U * sizeof(double), stream);
    const unsigned int blocks = static_cast<unsigned int>(
        (numel + static_cast<std::size_t>(kOptBlockThreads) - 1U) /
        static_cast<std::size_t>(kOptBlockThreads)
    );
    const unsigned int grid = (blocks < kMaxGridBlocks) ? blocks : kMaxGridBlocks;
    v8_pcgrad_precond_dot_kernel<<<grid, kOptBlockThreads, 0, stream>>>(
        g_pol,
        g_aux,
        precond_inv_v_opt,
        d_dot_and_norms3,
        numel
    );
}

void launch_v8_component_gradnorm3(
    const float* grad_f32,
    std::size_t start_elem,
    std::size_t actor_elem,
    std::size_t critic_elem,
    std::size_t padded_numel,
    float* d_sum_sq4,
    std::uint32_t* d_nonfinite_flag,
    cudaStream_t stream
) {
    if (padded_numel == 0U || grad_f32 == nullptr || d_sum_sq4 == nullptr) {
        return;
    }
    (void)cudaMemsetAsync(d_sum_sq4, 0, 4U * sizeof(float), stream);
    if (d_nonfinite_flag != nullptr) {
        (void)cudaMemsetAsync(d_nonfinite_flag, 0, sizeof(std::uint32_t), stream);
    }
    const std::size_t n4 = padded_numel / 4U;
    const std::size_t start_n4 = (start_elem / 4U <= n4) ? (start_elem / 4U) : n4;
    const std::size_t actor_n4 = (actor_elem / 4U <= n4) ? (actor_elem / 4U) : n4;
    const std::size_t critic_n4 = (critic_elem / 4U <= n4)
        ? ((critic_elem / 4U >= actor_n4) ? critic_elem / 4U : actor_n4)
        : n4;
    const std::size_t rem_n4 = (n4 > start_n4) ? (n4 - start_n4) : 0U;
    if (rem_n4 == 0U) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(
        (rem_n4 + static_cast<std::size_t>(kOptBlockThreads) - 1U) /
        static_cast<std::size_t>(kOptBlockThreads)
    );
    const unsigned int grid = (blocks < kMaxGridBlocks) ? blocks : kMaxGridBlocks;
    v8_component_gradnorm3_kernel<<<grid, kOptBlockThreads, 0, stream>>>(
        grad_f32,
        start_n4,
        actor_n4,
        critic_n4,
        n4,
        d_sum_sq4,
        d_nonfinite_flag
    );
}

}  // namespace hydra3::kernels::v8
