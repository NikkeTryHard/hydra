#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_block_ops.hpp"
#include "v72_block_ops_detail.cuh"

namespace hydra3::v72 {
using namespace block_ops_detail;

// 1 warp per row, vectorized uint4 (8 BF16s = 16B per load/store).
__global__ void __launch_bounds__(kBlkThreads, 4) v72_rmsnorm_fwd_kernel(
    RmsNormV72Config cfg,
    RmsNormV72FwdViews v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (row >= cfg.rows) {
        return;
    }

    const int n8 = cfg.width >> 3;
    const auto* x8 = reinterpret_cast<const uint4*>(
        v.x_in + static_cast<std::size_t>(row) * static_cast<std::size_t>(cfg.width)
    );
    const auto* g8 = reinterpret_cast<const uint4*>(v.gamma);
    auto* y8 = reinterpret_cast<uint4*>(
        v.y_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(cfg.width)
    );

    float ss = 0.0F;
    for (int i = lane; i < n8; i += 32) {
        const uint4 u = x8[i];
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        ss = fmaf(a.x, a.x, fmaf(a.y, a.y, ss));
        ss = fmaf(b.x, b.x, fmaf(b.y, b.y, ss));
        ss = fmaf(c.x, c.x, fmaf(c.y, c.y, ss));
        ss = fmaf(d.x, d.x, fmaf(d.y, d.y, ss));
    }
    ss = warp_sum(ss);
    const float rstd = rsqrtf(ss / static_cast<float>(cfg.width) + cfg.eps);
    if (v.rstd_out != nullptr && lane == 0) {
        v.rstd_out[row] = rstd;
    }

    for (int i = lane; i < n8; i += 32) {
        const uint4 ux = x8[i];
        const uint4 ug = g8[i];
        auto scale_pair = [&](std::uint32_t px, std::uint32_t pg) -> std::uint32_t {
            const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&px));
            const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
            const __nv_bfloat162 out =
                __floats2bfloat162_rn(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
            return *reinterpret_cast<const std::uint32_t*>(&out);
        };
        y8[i] = make_uint4(
            scale_pair(ux.x, ug.x),
            scale_pair(ux.y, ug.y),
            scale_pair(ux.z, ug.z),
            scale_pair(ux.w, ug.w)
        );
    }
}

// CTA-buffered RMSNorm backward: 8 warps/CTA accumulate d_gamma into SMEM -> 1 atomicAdd/CTA!
__global__ void __launch_bounds__(kBlkThreads, 4) v72_rmsnorm_bwd_kernel(
    RmsNormV72Config cfg,
    RmsNormV72BwdViews v
) {
    __shared__ float s_dg[kMaxWidth];
    const int tid = static_cast<int>(threadIdx.x);
    for (int col = tid; col < cfg.width; col += kBlkThreads) {
        s_dg[col] = 0.0F;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (row < cfg.rows) {
        const int n8 = cfg.width >> 3;
        const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(cfg.width);
        const auto* dy8 = reinterpret_cast<const uint4*>(v.d_y + off);
        const auto* x8 = reinterpret_cast<const uint4*>(v.x_in + off);
        const auto* g8 = reinterpret_cast<const uint4*>(v.gamma);
        auto* dx8 = reinterpret_cast<uint4*>(v.d_x_out + off);
        const float rstd = v.rstd[row];

        float dot = 0.0F;
        for (int i = lane; i < n8; i += 32) {
            const uint4 udy = dy8[i];
            const uint4 ux = x8[i];
            const uint4 ug = g8[i];
            auto acc_pair = [&](std::uint32_t pdy, std::uint32_t px, std::uint32_t pg) {
                const float2 fdy =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pdy));
                const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&px));
                const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
                dot = fmaf(fdy.x * fg.x, fx.x, fmaf(fdy.y * fg.y, fx.y, dot));
            };
            acc_pair(udy.x, ux.x, ug.x);
            acc_pair(udy.y, ux.y, ug.y);
            acc_pair(udy.z, ux.z, ug.z);
            acc_pair(udy.w, ux.w, ug.w);
        }
        dot = warp_sum(dot);
        const float coeff = dot * (rstd * rstd * rstd) / static_cast<float>(cfg.width);

        for (int i = lane; i < n8; i += 32) {
            const uint4 udy = dy8[i];
            const uint4 ux = x8[i];
            const uint4 ug = g8[i];
            const int c_base = i * 8;
            auto bwd_pair = [&](std::uint32_t pdy,
                                std::uint32_t px,
                                std::uint32_t pg,
                                int c0) -> std::uint32_t {
                const float2 fdy =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pdy));
                const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&px));
                const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
                atomicAdd(&s_dg[c0], fdy.x * fx.x * rstd);
                atomicAdd(&s_dg[c0 + 1], fdy.y * fx.y * rstd);
                const float dx0 = fdy.x * fg.x * rstd - fx.x * coeff;
                const float dx1 = fdy.y * fg.y * rstd - fx.y * coeff;
                const __nv_bfloat162 out = __floats2bfloat162_rn(dx0, dx1);
                return *reinterpret_cast<const std::uint32_t*>(&out);
            };
            dx8[i] = make_uint4(
                bwd_pair(udy.x, ux.x, ug.x, c_base + 0),
                bwd_pair(udy.y, ux.y, ug.y, c_base + 2),
                bwd_pair(udy.z, ux.z, ug.z, c_base + 4),
                bwd_pair(udy.w, ux.w, ug.w, c_base + 6)
            );
        }
    }
    __syncthreads();
    if (v.d_gamma_f32_acc != nullptr) {
        for (int col = tid; col < cfg.width; col += kBlkThreads) {
            const float dg = s_dg[col];
            if (dg != 0.0F) {
                atomicAdd(&v.d_gamma_f32_acc[col], dg);
            }
        }
    }
}

}  // namespace hydra3::v72
