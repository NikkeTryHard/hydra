#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"
#include "v71/arch/h100/detail/h100_ptx.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using namespace h100_vec;
using Sz = std::size_t;

constexpr int kFastRmsW = 512;
constexpr int kRmsThreads = 128;
constexpr int kRmsWarps = kRmsThreads / 32;
constexpr int kHd64 = 64;
constexpr int kW512Heads = 8;
constexpr int kW512 = kW512Heads * kHd64;
constexpr int kQkThreads = 256;
constexpr int kQkRowsPerCta = kQkThreads / 64;
constexpr float kInvHd64 = 1.0F / static_cast<float>(kHd64);

__device__ __forceinline__ void f4_acc_dg_f32(float4& dg, float4 d, float4 x, float rs) {
    dg.x = fmaf(d.x * x.x, rs, dg.x);
    dg.y = fmaf(d.y * x.y, rs, dg.y);
    dg.z = fmaf(d.z * x.z, rs, dg.z);
    dg.w = fmaf(d.w * x.w, rs, dg.w);
}

// Hopper 8-CTA/SM vectorized FP32 RMSNorm forward (width <= 512, 16B aligned):
// Hoists gamma[4] into registers once per warp, single-pass float4 read/write, 0 SMEM.
__global__ __launch_bounds__(kRmsThreads, 8) void v71_rmsnorm_fwd_f32_h100_kernel(
    RmsNormConfig c,
    RmsNormFwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kRmsWarps + warp;
    const int r_str = static_cast<int>(gridDim.x) * kRmsWarps;
    const int w4 = c.width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const float inv_w = 1.0F / static_cast<float>(c.width);
    const auto* g4 = (v.gamma != nullptr) ? reinterpret_cast<const float4*>(v.gamma) : nullptr;

    float4 g[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i4 = lane + k * 32;
        g[k] = (g4 != nullptr && i4 < w4) ? __ldg(g4 + i4) : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
    }

    for (int row = row0; row < c.rows; row += r_str) {
        const Sz roff4 = static_cast<Sz>(row) * w4_sz;
        const auto* x4 = reinterpret_cast<const float4*>(v.x_in) + roff4;
        auto* y4 = reinterpret_cast<float4*>(v.y_out) + roff4;
        float4 x[4];
        float sq = 0.0F;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            if (i4 < w4) {
                x[k] = x4[i4];
                sq += dot4_f32(x[k], x[k]);
            } else {
                x[k] = f4_zero();
            }
        }
        const float rs = rsqrtf(warp_sum_f32(sq) * inv_w + c.eps);
        if (lane == 0 && v.rstd_out != nullptr) {
            v.rstd_out[row] = rs;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            if (i4 < w4) {
                y4[i4] = f4_scale(f4_mul(x[k], g[k]), rs);
            }
        }
    }
}

// Hopper vectorized FP32 GELU forward (float4 + fast A&S gelu_f_h100, optional bias & pre_out).
template <bool kPre>
__global__ __launch_bounds__(256, 6) void v71_gelu_erff_fwd_f32_h100_kernel(
    GeluErffConfig c,
    GeluErffViews v
) {
    const int w4 = c.width >> 2;
    const Sz w4s = static_cast<Sz>(w4);
    const Sz tot = static_cast<Sz>(c.rows) * w4s;
    const Sz i0 = static_cast<Sz>(blockIdx.x) * Sz{256} + static_cast<Sz>(threadIdx.x);
    const Sz str = static_cast<Sz>(gridDim.x) * Sz{256};
    const auto* x4 = reinterpret_cast<const float4*>(v.x_in);
    auto* y4 = reinterpret_cast<float4*>(v.y_out);
    auto* p4 = kPre ? reinterpret_cast<float4*>(v.pre_out) : nullptr;
    const auto* b4 =
        (c.has_bias && v.bias != nullptr) ? reinterpret_cast<const float4*>(v.bias) : nullptr;
    const int step = (b4 != nullptr) ? static_cast<int>(str % w4s) : 0;
    int col = (b4 != nullptr) ? static_cast<int>(i0 % w4s) : 0;
    for (Sz i = i0; i < tot; i += str) {
        const float4 xv = x4[i];
        const float4 bv = (b4 != nullptr) ? __ldg(b4 + col) : f4_zero();
        const float4 pv = f4_add(xv, bv);
        if constexpr (kPre) {
            p4[i] = pv;
        }
        y4[i] =
            make_float4(gelu_f_h100(pv.x), gelu_f_h100(pv.y), gelu_f_h100(pv.z), gelu_f_h100(pv.w));
        if (b4 != nullptr) {
            col += step;
            if (col >= w4) {
                col -= w4;
            }
        }
    }
}

// Hopper vectorized FP32 QK-RMSNorm forward (H=8, HD=64, W=512):
// 256 threads = 4 rows/CTA (8 lanes/head x 8 heads), 2x float4 loads/stores per lane, 0 SMEM.
__global__ __launch_bounds__(kQkThreads, 4) void v71_qk_rmsnorm_fwd_f32_h100_w512_hd64_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormFwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row_slot = tid >> 6;
    const int col8 = tid & 63;
    const int head = col8 >> 3;
    const int lane8 = col8 & 7;
    const int col4 = col8 << 1;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * kW512);
    const int stride4 = stride >> 2;
    const int row0 = static_cast<int>(blockIdx.x) * kQkRowsPerCta + row_slot;
    const int row_stride = static_cast<int>(gridDim.x) * kQkRowsPerCta;
    const float4 ones = make_float4(1.0F, 1.0F, 1.0F, 1.0F);
    auto ld_g = [&](const float* g, int off4) -> float4 {
        return (g != nullptr) ? __ldg(reinterpret_cast<const float4*>(g) + off4) : ones;
    };
    const float4 qg_lo = ld_g(v.q_gamma, col4);
    const float4 qg_hi = ld_g(v.q_gamma, col4 + 1);
    const float4 kg_lo = ld_g(v.k_gamma, col4);
    const float4 kg_hi = ld_g(v.k_gamma, col4 + 1);

    const auto* qgkv4 = reinterpret_cast<const float4*>(v.qgkv_in);
    auto* qn4 = reinterpret_cast<float4*>(v.q_norm_out);
    auto* kn4 = reinterpret_cast<float4*>(v.k_norm_out);
    const Sz s4 = static_cast<Sz>(stride4);
    const Sz w4 = static_cast<Sz>(kW512 >> 2);

    for (int row = row0; row < cfg.rows; row += row_stride) {
        const Sz r = static_cast<Sz>(row);
        const Sz x_off4 = r * s4 + static_cast<Sz>(col4);
        const Sz o_off4 = r * w4 + static_cast<Sz>(col4);
        const float4 ql = qgkv4[x_off4];
        const float4 qh = qgkv4[x_off4 + 1U];
        const float4 kl = qgkv4[x_off4 + 2U * w4];
        const float4 kh = qgkv4[x_off4 + 2U * w4 + 1U];
        const float q_rs =
            rsqrtf(shfl_sum<4>(dot4_f32(ql, ql) + dot4_f32(qh, qh)) * kInvHd64 + cfg.eps);
        const float k_rs =
            rsqrtf(shfl_sum<4>(dot4_f32(kl, kl) + dot4_f32(kh, kh)) * kInvHd64 + cfg.eps);
        if (lane8 == 0) {
            const Sz rh = r * static_cast<Sz>(kW512Heads) + static_cast<Sz>(head);
            if (v.q_rstd_out != nullptr) {
                v.q_rstd_out[rh] = q_rs;
            }
            if (v.k_rstd_out != nullptr) {
                v.k_rstd_out[rh] = k_rs;
            }
        }
        auto scale_mul = [](float4 a, float4 g, float rs) -> float4 {
            return make_float4(a.x * rs * g.x, a.y * rs * g.y, a.z * rs * g.z, a.w * rs * g.w);
        };
        qn4[o_off4] = scale_mul(ql, qg_lo, q_rs);
        qn4[o_off4 + 1U] = scale_mul(qh, qg_hi, q_rs);
        kn4[o_off4] = scale_mul(kl, kg_lo, k_rs);
        kn4[o_off4 + 1U] = scale_mul(kh, kg_hi, k_rs);
    }
}

// Hopper vectorized FP32 QK-RMSNorm backward (H=8, HD=64, W=512):
// Streaming ld.global.cs float4 loads, hoisted gamma in regs, CTA-epilogue red.global.v4.f32.add.
__global__ __launch_bounds__(kQkThreads, 4) void v71_qk_rmsnorm_bwd_f32_h100_w512_hd64_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormBwdViews v
) {
    __shared__ alignas(16) float s_red[kQkRowsPerCta][kW512];
    const int tid = static_cast<int>(threadIdx.x);
    const int row_slot = tid >> 6;
    const int col8 = tid & 63;
    const int head = col8 >> 3;
    const int col4 = col8 << 1;
    const int g_base = col8 << 3;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * kW512);
    const Sz s4 = static_cast<Sz>(stride >> 2);
    const Sz w4 = static_cast<Sz>(kW512 >> 2);
    const int row0 = static_cast<int>(blockIdx.x) * kQkRowsPerCta + row_slot;
    const int row_stride = static_cast<int>(gridDim.x) * kQkRowsPerCta;
    const auto* qgkv4 = reinterpret_cast<const float4*>(v.qgkv_in);
    auto* dqgkv4 = reinterpret_cast<float4*>(v.dqgkv_out);
    const float4 ones = make_float4(1.0F, 1.0F, 1.0F, 1.0F);

#pragma unroll 1
    for (int is_k = 0; is_k < 2; ++is_k) {
        const float* dy_ptr = (is_k != 0) ? v.dk_norm : v.dq_norm;
        if (dy_ptr == nullptr) {
            continue;
        }
        if (is_k != 0) {
            __syncthreads();
        }
        const float* g_ptr = (is_k != 0) ? v.k_gamma : v.q_gamma;
        const float* rstd_ptr = (is_k != 0) ? v.k_rstd : v.q_rstd;
        float* dg_ptr = (is_k != 0) ? v.dk_gamma : v.dq_gamma;
        const bool do_dg = (dg_ptr != nullptr);
        const Sz slice_off4 = (is_k != 0) ? (2U * w4) : 0U;
        const auto* dy4 = reinterpret_cast<const float4*>(dy_ptr);
        const float4 g_lo =
            (g_ptr != nullptr) ? __ldg(reinterpret_cast<const float4*>(g_ptr) + col4) : ones;
        const float4 g_hi =
            (g_ptr != nullptr) ? __ldg(reinterpret_cast<const float4*>(g_ptr) + col4 + 1) : ones;

        float4 dg_lo = f4_zero();
        float4 dg_hi = f4_zero();
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz r = static_cast<Sz>(row);
            const Sz x_off4 = r * s4 + slice_off4 + static_cast<Sz>(col4);
            const Sz n_off4 = r * w4 + static_cast<Sz>(col4);
            const float4 xl = ld_global_cs_f4(qgkv4 + x_off4);
            const float4 xh = ld_global_cs_f4(qgkv4 + x_off4 + 1U);
            const float4 dl = ld_global_cs_f4(dy4 + n_off4);
            const float4 dh = ld_global_cs_f4(dy4 + n_off4 + 1U);
            const float rs = (rstd_ptr != nullptr)
                ? __ldg(rstd_ptr + r * static_cast<Sz>(kW512Heads) + static_cast<Sz>(head))
                : rsqrtf(shfl_sum<4>(dot4_f32(xl, xl) + dot4_f32(xh, xh)) * kInvHd64 + cfg.eps);
            const float dot_gx = dot4_f32(f4_mul(dl, g_lo), xl) + dot4_f32(f4_mul(dh, g_hi), xh);
            if (do_dg) {
                f4_acc_dg_f32(dg_lo, dl, xl, rs);
                f4_acc_dg_f32(dg_hi, dh, xh, rs);
            }
            const float c = (shfl_sum<4>(dot_gx) * kInvHd64) * rs * rs;
            dqgkv4[x_off4] = f4_scale(f4_fma_s(-c, xl, f4_mul(dl, g_lo)), rs);
            dqgkv4[x_off4 + 1U] = f4_scale(f4_fma_s(-c, xh, f4_mul(dh, g_hi)), rs);
        }
        if (do_dg) {
            auto* s_row = reinterpret_cast<float4*>(s_red[row_slot] + g_base);
            s_row[0] = dg_lo;
            s_row[1] = dg_hi;
            __syncthreads();
            if (tid < (kW512 >> 2)) {
                const auto* r0 = reinterpret_cast<const float4*>(s_red[0]) + tid;
                const auto* r1 = reinterpret_cast<const float4*>(s_red[1]) + tid;
                const auto* r2 = reinterpret_cast<const float4*>(s_red[2]) + tid;
                const auto* r3 = reinterpret_cast<const float4*>(s_red[3]) + tid;
                const float4 sum = f4_add(f4_add(*r0, *r1), f4_add(*r2, *r3));
                red_v4_nz(
                    dg_ptr + (static_cast<Sz>(tid) << 2U),
                    is_al(dg_ptr, 15U),
                    sum.x,
                    sum.y,
                    sum.z,
                    sum.w
                );
            }
        }
    }
}

}  // namespace

bool try_launch_v71_rmsnorm_fwd_f32_h100(
    const RmsNormConfig& cfg,
    const RmsNormFwdViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastRmsW) &&
        ((cfg.width & 3) == 0) && (v.x_in != nullptr) && (v.y_out != nullptr) &&
        is_al(v.x_in, 15U) && is_al(v.y_out, 15U) && is_al(v.gamma, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kRmsWarps - 1) / kRmsWarps;
    const auto gx =
        static_cast<unsigned int>(std::min(rb, std::max(256, query_cur_sm_count() * 8)));
    v71_rmsnorm_fwd_f32_h100_kernel<<<gx, static_cast<unsigned int>(kRmsThreads), 0U, stream>>>(
        cfg,
        v
    );
    return true;
}

bool try_launch_v71_gelu_erff_fwd_f32_h100(
    const GeluErffConfig& cfg,
    const GeluErffViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && ((cfg.width & 3) == 0) &&
        (v.x_in != nullptr) && (v.y_out != nullptr) && is_al(v.x_in, 15U) && is_al(v.y_out, 15U) &&
        is_al(v.bias, 15U) && is_al(v.pre_out, 15U);
    if (!ok) {
        return false;
    }
    const Sz tot4 = static_cast<Sz>(cfg.rows) * static_cast<Sz>(cfg.width >> 2);
    const Sz need = (tot4 + 255U) / 256U;
    const auto gx = static_cast<unsigned int>(
        std::min<Sz>(need, static_cast<Sz>(std::max(256, query_cur_sm_count() * 8)))
    );
    if (v.pre_out != nullptr) {
        v71_gelu_erff_fwd_f32_h100_kernel<true><<<gx, 256U, 0U, stream>>>(cfg, v);
    } else {
        v71_gelu_erff_fwd_f32_h100_kernel<false><<<gx, 256U, 0U, stream>>>(cfg, v);
    }
    return true;
}

bool try_launch_v71_qk_rmsnorm_fwd_f32_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormFwdViews& v,
    cudaStream_t stream
) {
    const int w = cfg.heads * cfg.head_dim;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * w);
    const bool ok = (cfg.rows > 0) && (cfg.heads == kW512Heads) && (cfg.head_dim == kHd64) &&
        (stride >= 4 * w) && ((stride & 3) == 0) && (v.qgkv_in != nullptr) &&
        (v.q_norm_out != nullptr) && (v.k_norm_out != nullptr) && is_al(v.qgkv_in, 15U) &&
        is_al(v.q_norm_out, 15U) && is_al(v.k_norm_out, 15U) && is_al(v.q_gamma, 15U) &&
        is_al(v.k_gamma, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kQkRowsPerCta - 1) / kQkRowsPerCta;
    const auto gx =
        static_cast<unsigned int>(std::min(rb, std::max(256, query_cur_sm_count() * 8)));
    v71_qk_rmsnorm_fwd_f32_h100_w512_hd64_kernel<<<gx, kQkThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_qk_rmsnorm_bwd_f32_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBwdViews& v,
    cudaStream_t stream
) {
    const int w = cfg.heads * cfg.head_dim;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * w);
    const bool ok = (cfg.rows > 0) && (cfg.heads == kW512Heads) && (cfg.head_dim == kHd64) &&
        (stride >= 4 * w) && ((stride & 3) == 0) && (v.qgkv_in != nullptr) &&
        (v.dqgkv_out != nullptr) && is_al(v.qgkv_in, 15U) && is_al(v.dqgkv_out, 15U) &&
        is_al(v.dq_norm, 15U) && is_al(v.dk_norm, 15U) && is_al(v.q_gamma, 15U) &&
        is_al(v.k_gamma, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kQkRowsPerCta - 1) / kQkRowsPerCta;
    const auto gx =
        static_cast<unsigned int>(std::min(rb, std::max(256, query_cur_sm_count() * 6)));
    v71_qk_rmsnorm_bwd_f32_h100_w512_hd64_kernel<<<gx, kQkThreads, 0U, stream>>>(cfg, v);
    return true;
}

}  // namespace hydra3::v71::kernels
