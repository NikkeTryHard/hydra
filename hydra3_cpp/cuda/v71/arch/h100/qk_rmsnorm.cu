#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using namespace h100_vec;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr int kHd64 = 64;
constexpr int kW512Heads = 8;
constexpr int kW512 = kW512Heads * kHd64;
constexpr int kQkThreads = 256;
constexpr int kQkRowsPerCta = kQkThreads / 64;
constexpr float kInvHd64 = 1.0F / static_cast<float>(kHd64);

__device__ __forceinline__ void f4_acc_dg(float4& dg, float4 d, float4 x, float rs) {
    dg.x = fmaf(d.x * x.x, rs, dg.x);
    dg.y = fmaf(d.y * x.y, rs, dg.y);
    dg.z = fmaf(d.z * x.z, rs, dg.z);
    dg.w = fmaf(d.w * x.w, rs, dg.w);
}

// Standalone Hopper BF16 QK-RMSNorm forward (H=8, HD=64, W=512):
// 256 threads = 4 rows/CTA (8 lanes/head x 8 heads), 16B uint4 loads/stores, 0 SMEM.
__global__ __launch_bounds__(kQkThreads, 4) void v71_qk_rmsnorm_fwd_bf16_h100_w512_hd64_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormBf16G4FwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row_slot = tid >> 6, col8 = tid & 63, head = col8 >> 3, lane8 = col8 & 7;
    const int col4 = col8 << 1;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * kW512);
    const int row0 = static_cast<int>(blockIdx.x) * kQkRowsPerCta + row_slot;
    const int row_stride = static_cast<int>(gridDim.x) * kQkRowsPerCta;
    const float4 ones = make_float4(1.0F, 1.0F, 1.0F, 1.0F);
    const auto ld_g = [&](const float* g, int off) -> float4 {
        return (g != nullptr) ? __ldg(reinterpret_cast<const float4*>(g) + off) : ones;
    };
    const float4 qg_lo = ld_g(v.q_gamma, col4), qg_hi = ld_g(v.q_gamma, col4 + 1);
    const float4 kg_lo = ld_g(v.k_gamma, col4), kg_hi = ld_g(v.k_gamma, col4 + 1);

    for (int row = row0; row < cfg.rows; row += row_stride) {
        const Sz r = static_cast<Sz>(row), x_off = r * static_cast<Sz>(stride);
        const Sz o_off = r * static_cast<Sz>(kW512);
        const uint4 rq = reinterpret_cast<const uint4*>(v.qgkv_bf16 + x_off)[col8];
        const uint4 rk =
            reinterpret_cast<const uint4*>(v.qgkv_bf16 + x_off + static_cast<Sz>(2 * kW512))[col8];
        float4 ql{}, qh{}, kl{}, kh{};
        unpack_u4_f4x2(rq, ql, qh);
        unpack_u4_f4x2(rk, kl, kh);
        const float q_rs =
            rsqrtf(shfl_sum<4>(dot4_f32(ql, ql) + dot4_f32(qh, qh)) * kInvHd64 + cfg.eps);
        const float k_rs =
            rsqrtf(shfl_sum<4>(dot4_f32(kl, kl) + dot4_f32(kh, kh)) * kInvHd64 + cfg.eps);
        if (lane8 == 0) {
            const Sz rh = r * static_cast<Sz>(kW512Heads) + static_cast<Sz>(head);
            if (v.q_rstd != nullptr) {
                v.q_rstd[rh] = q_rs;
            }
            if (v.k_rstd != nullptr) {
                v.k_rstd[rh] = k_rs;
            }
        }
        auto scale_mul = [](float4 a, float4 g, float rs) -> float4 {
            return make_float4(a.x * rs * g.x, a.y * rs * g.y, a.z * rs * g.z, a.w * rs * g.w);
        };
        reinterpret_cast<uint4*>(v.q_norm_bf16 + o_off)[col8] =
            pack_f4x2_u4(scale_mul(ql, qg_lo, q_rs), scale_mul(qh, qg_hi, q_rs));
        reinterpret_cast<uint4*>(v.k_norm_bf16 + o_off)[col8] =
            pack_f4x2_u4(scale_mul(kl, kg_lo, k_rs), scale_mul(kh, kg_hi, k_rs));
    }
}

// Hopper single-unpack BF16 QK-RMSNorm backward (H=8, HD=64, W=512): unpacks rx/rd once per row,
// hoists gamma into registers, and launches sm*6 blocks for full wave fill on 114-SM H100.
__global__ __launch_bounds__(kQkThreads, 4) void v71_qk_rmsnorm_bwd_bf16_h100_w512_hd64_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormBf16G4BwdViews v
) {
    __shared__ alignas(16) float s_g[kW512];
    __shared__ alignas(16) float s_red[kQkRowsPerCta][kW512];
    const int tid = static_cast<int>(threadIdx.x);
    const int row_slot = tid >> 6;
    const int col8 = tid & 63;
    const int head = col8 >> 3;
    const int g_base = col8 << 3;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * kW512);
    const int row0 = static_cast<int>(blockIdx.x) * kQkRowsPerCta + row_slot;
    const int row_stride = static_cast<int>(gridDim.x) * kQkRowsPerCta;

#pragma unroll 1
    for (int is_k = 0; is_k < 2; ++is_k) {
        const Bf16* dy_ptr = (is_k != 0) ? v.dk_norm_bf16 : v.dq_norm_bf16;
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
        const Sz slice_off = (is_k != 0) ? static_cast<Sz>(2 * kW512) : 0U;

        if (tid < kW512 / 4) {
            reinterpret_cast<float4*>(s_g)[tid] = (g_ptr != nullptr)
                ? reinterpret_cast<const float4*>(g_ptr)[tid]
                : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
        }
        __syncthreads();

        const float4* s_g4 = reinterpret_cast<const float4*>(s_g + g_base);
        const float4 g_lo = s_g4[0];
        const float4 g_hi = s_g4[1];
        float4 dg_lo = f4_zero();
        float4 dg_hi = f4_zero();
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz r = static_cast<Sz>(row);
            const Sz x_off = r * static_cast<Sz>(stride) + slice_off;
            const Sz noff = r * static_cast<Sz>(kW512);
            const uint4 rx = reinterpret_cast<const uint4*>(v.qgkv_bf16 + x_off)[col8];
            const uint4 rd = reinterpret_cast<const uint4*>(dy_ptr + noff)[col8];
            const float2 x0 = u2f2(rx.x), x1 = u2f2(rx.y), x2 = u2f2(rx.z), x3 = u2f2(rx.w);
            const float2 d0 = u2f2(rd.x), d1 = u2f2(rd.y), d2 = u2f2(rd.z), d3 = u2f2(rd.w);
            const float rs = (rstd_ptr != nullptr)
                ? rstd_ptr[r * static_cast<Sz>(kW512Heads) + static_cast<Sz>(head)]
                : rsqrtf(
                      shfl_sum<4>(
                          fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, x1.y * x1.y))) +
                          fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, x3.y * x3.y)))
                      ) * kInvHd64 +
                      cfg.eps
                  );
            float dot_gx = fmaf(
                d0.x * g_lo.x,
                x0.x,
                fmaf(d0.y * g_lo.y, x0.y, fmaf(d1.x * g_lo.z, x1.x, (d1.y * g_lo.w) * x1.y))
            );
            dot_gx = fmaf(
                d2.x * g_hi.x,
                x2.x,
                fmaf(
                    d2.y * g_hi.y,
                    x2.y,
                    fmaf(d3.x * g_hi.z, x3.x, fmaf(d3.y * g_hi.w, x3.y, dot_gx))
                )
            );
            if (do_dg) {
                f4_acc_dg(dg_lo, {d0.x, d0.y, d1.x, d1.y}, {x0.x, x0.y, x1.x, x1.y}, rs);
                f4_acc_dg(dg_hi, {d2.x, d2.y, d3.x, d3.y}, {x2.x, x2.y, x3.x, x3.y}, rs);
            }
            const float c = (shfl_sum<4>(dot_gx) * kInvHd64) * rs * rs;
            reinterpret_cast<uint4*>(v.dqgkv_bf16_out + x_off)[col8] = make_uint4(
                f2u(rs * (d0.x * g_lo.x - x0.x * c), rs * (d0.y * g_lo.y - x0.y * c)),
                f2u(rs * (d1.x * g_lo.z - x1.x * c), rs * (d1.y * g_lo.w - x1.y * c)),
                f2u(rs * (d2.x * g_hi.x - x2.x * c), rs * (d2.y * g_hi.y - x2.y * c)),
                f2u(rs * (d3.x * g_hi.z - x3.x * c), rs * (d3.y * g_hi.w - x3.y * c))
            );
        }
        if (do_dg) {
            auto* s_row = reinterpret_cast<float4*>(s_red[row_slot] + g_base);
            s_row[0] = dg_lo;
            s_row[1] = dg_hi;
            __syncthreads();
            for (int c = tid; c < kW512; c += kQkThreads) {
                const float sum = s_red[0][c] + s_red[1][c] + s_red[2][c] + s_red[3][c];
                if (sum != 0.0F) {
                    atomicAdd(dg_ptr + c, sum);
                }
            }
        }
    }
}

}  // namespace

bool try_launch_v71_qk_rmsnorm_fwd_bf16_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4FwdViews& v,
    cudaStream_t stream
) {
    const int w = cfg.heads * cfg.head_dim;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * w);
    const bool ok = (cfg.rows > 0) && (cfg.heads == kW512Heads) && (cfg.head_dim == kHd64) &&
        (stride >= 4 * w) && ((stride & 7) == 0) && (v.qgkv_bf16 != nullptr) &&
        (v.q_norm_bf16 != nullptr) && (v.k_norm_bf16 != nullptr) && is_al(v.qgkv_bf16, 15U) &&
        is_al(v.q_norm_bf16, 15U) && is_al(v.k_norm_bf16, 15U) && is_al(v.q_gamma, 15U) &&
        is_al(v.k_gamma, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kQkRowsPerCta - 1) / kQkRowsPerCta;
    const auto gx =
        static_cast<unsigned int>(std::min(rb, std::max(256, query_cur_sm_count() * 8)));
    v71_qk_rmsnorm_fwd_bf16_h100_w512_hd64_kernel<<<gx, kQkThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_qk_rmsnorm_bwd_bf16_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4BwdViews& v,
    cudaStream_t stream
) {
    const int w = cfg.heads * cfg.head_dim;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * w);
    const bool ok = (cfg.rows > 0) && (cfg.heads == kW512Heads) && (cfg.head_dim == kHd64) &&
        ((stride & 7) == 0) && (v.qgkv_bf16 != nullptr) &&
        (v.dq_norm_bf16 != nullptr || v.dq_norm == nullptr) &&
        (v.dk_norm_bf16 != nullptr || v.dk_norm == nullptr) && (v.dqgkv_bf16_out != nullptr) &&
        (v.dqgkv_f32_out == nullptr) && (v.dqgkv_gv_in == nullptr) && is_al(v.qgkv_bf16, 15U) &&
        is_al(v.dq_norm_bf16, 15U) && is_al(v.dk_norm_bf16, 15U) && is_al(v.dqgkv_bf16_out, 15U) &&
        is_al(v.q_gamma, 15U) && is_al(v.k_gamma, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kQkRowsPerCta - 1) / kQkRowsPerCta;
    const auto gx =
        static_cast<unsigned int>(std::min(rb, std::max(256, query_cur_sm_count() * 6)));
    v71_qk_rmsnorm_bwd_bf16_h100_w512_hd64_kernel<<<gx, kQkThreads, 0U, stream>>>(cfg, v);
    return true;
}

}  // namespace hydra3::v71::kernels
