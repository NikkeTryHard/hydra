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

// Vectorized 16B (8xBF16) 2-row/CTA SwiGLU forward specialized for F=512 (64 uint4/row).
// Keeps all 4 warps (128 threads) 100% active with zero dead warps and zero div/mod.
__global__ void __launch_bounds__(128, 8) v72_swiglu_fwd_f512_kernel(
    SwiGluV72Config cfg,
    SwiGluV72Views v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int r_sub = tid >> 6;  // 0..1 (2 rows per CTA)
    const int col8 = tid & 63;  // 0..63 (64 * 8 = 512 exact)
    const int stride = static_cast<int>(gridDim.x) * 2;
    for (int row = static_cast<int>(blockIdx.x) * 2 + r_sub; row < cfg.rows; row += stride) {
        const std::size_t rs = static_cast<std::size_t>(row);
        const auto* gu8 = reinterpret_cast<const uint4*>(v.gate_up + rs * 1024U);
        auto* out8 = reinterpret_cast<uint4*>(v.out + rs * 512U);
        const uint4 g = gu8[col8];
        const uint4 u = gu8[64 + col8];
        out8[col8] = make_uint4(
            swiglu_fwd_pair(g.x, u.x),
            swiglu_fwd_pair(g.y, u.y),
            swiglu_fwd_pair(g.z, u.z),
            swiglu_fwd_pair(g.w, u.w)
        );
    }
}

// Vectorized 16B (8xBF16) 2-row/CTA SwiGLU backward specialized for F=512 (64 uint4/row).
__global__ void __launch_bounds__(128, 8) v72_swiglu_bwd_f512_kernel(
    SwiGluV72Config cfg,
    SwiGluV72Views v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int r_sub = tid >> 6;  // 0..1 (2 rows per CTA)
    const int col8 = tid & 63;  // 0..63 (64 * 8 = 512 exact)
    const int stride = static_cast<int>(gridDim.x) * 2;
    for (int row = static_cast<int>(blockIdx.x) * 2 + r_sub; row < cfg.rows; row += stride) {
        const std::size_t rs = static_cast<std::size_t>(row);
        const auto* gu8 = reinterpret_cast<const uint4*>(v.gate_up + rs * 1024U);
        const auto* dy8 = reinterpret_cast<const uint4*>(v.d_out + rs * 512U);
        auto* dgu8 = reinterpret_cast<uint4*>(v.d_gate_up + rs * 1024U);
        const uint4 g = gu8[col8];
        const uint4 u = gu8[64 + col8];
        const uint4 dy = dy8[col8];
        uint4 dg{};
        uint4 du{};
        swiglu_bwd_pair(g.x, u.x, dy.x, dg.x, du.x);
        swiglu_bwd_pair(g.y, u.y, dy.y, dg.y, du.y);
        swiglu_bwd_pair(g.z, u.z, dy.z, dg.z, du.z);
        swiglu_bwd_pair(g.w, u.w, dy.w, dg.w, du.w);
        dgu8[col8] = dg;
        dgu8[64 + col8] = du;
    }
}

// Vectorized 16B (8xBF16) zero-division 2D SwiGLU forward (for ff % 8 == 0).
__global__ void __launch_bounds__(128, 8) v72_swiglu_fwd_vec8_kernel(
    SwiGluV72Config cfg,
    SwiGluV72Views v
) {
    const int ff8 = cfg.ff >> 3;
    const int col8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (col8 >= ff8) {
        return;
    }
    const std::size_t ffs = static_cast<std::size_t>(cfg.ff);
    for (int row = static_cast<int>(blockIdx.y); row < cfg.rows;
         row += static_cast<int>(gridDim.y)) {
        const std::size_t rs = static_cast<std::size_t>(row);
        const auto* gu8 = reinterpret_cast<const uint4*>(v.gate_up + rs * 2U * ffs);
        auto* out8 = reinterpret_cast<uint4*>(v.out + rs * ffs);
        const uint4 g = gu8[col8];
        const uint4 u = gu8[ff8 + col8];
        out8[col8] = make_uint4(
            swiglu_fwd_pair(g.x, u.x),
            swiglu_fwd_pair(g.y, u.y),
            swiglu_fwd_pair(g.z, u.z),
            swiglu_fwd_pair(g.w, u.w)
        );
    }
}

// Vectorized 16B (8xBF16) zero-division 2D SwiGLU backward (for ff % 8 == 0).
__global__ void __launch_bounds__(128, 8) v72_swiglu_bwd_vec8_kernel(
    SwiGluV72Config cfg,
    SwiGluV72Views v
) {
    const int ff8 = cfg.ff >> 3;
    const int col8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (col8 >= ff8) {
        return;
    }
    const std::size_t ffs = static_cast<std::size_t>(cfg.ff);
    for (int row = static_cast<int>(blockIdx.y); row < cfg.rows;
         row += static_cast<int>(gridDim.y)) {
        const std::size_t rs = static_cast<std::size_t>(row);
        const auto* gu8 = reinterpret_cast<const uint4*>(v.gate_up + rs * 2U * ffs);
        const auto* dy8 = reinterpret_cast<const uint4*>(v.d_out + rs * ffs);
        auto* dgu8 = reinterpret_cast<uint4*>(v.d_gate_up + rs * 2U * ffs);
        const uint4 g = gu8[col8];
        const uint4 u = gu8[ff8 + col8];
        const uint4 dy = dy8[col8];
        uint4 dg{};
        uint4 du{};
        swiglu_bwd_pair(g.x, u.x, dy.x, dg.x, du.x);
        swiglu_bwd_pair(g.y, u.y, dy.y, dg.y, du.y);
        swiglu_bwd_pair(g.z, u.z, dy.z, dg.z, du.z);
        swiglu_bwd_pair(g.w, u.w, dy.w, dg.w, du.w);
        dgu8[col8] = dg;
        dgu8[ff8 + col8] = du;
    }
}

__global__ void __launch_bounds__(kBlkThreads, 4) v72_swiglu_fwd_kernel(
    SwiGluV72Config cfg,
    SwiGluV72Views v
) {
    const std::size_t n2 =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.ff >> 1);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * kBlkThreads + static_cast<std::size_t>(threadIdx.x);
    if (idx >= n2) {
        return;
    }
    const std::size_t ff2 = static_cast<std::size_t>(cfg.ff >> 1);
    const std::size_t row = idx / ff2;
    const std::size_t col2 = idx - row * ff2;
    const auto* gu2 = reinterpret_cast<const __nv_bfloat162*>(
        v.gate_up + row * 2U * static_cast<std::size_t>(cfg.ff)
    );
    auto* out2 = reinterpret_cast<__nv_bfloat162*>(v.out + row * static_cast<std::size_t>(cfg.ff));

    const float2 g = __bfloat1622float2(gu2[col2]);
    const float2 u = __bfloat1622float2(gu2[ff2 + col2]);
    const float y0 = g.x * sigmoidf_fast(g.x) * u.x;
    const float y1 = g.y * sigmoidf_fast(g.y) * u.y;
    out2[col2] = __floats2bfloat162_rn(y0, y1);
}

__global__ void __launch_bounds__(kBlkThreads, 4) v72_swiglu_bwd_kernel(
    SwiGluV72Config cfg,
    SwiGluV72Views v
) {
    const std::size_t n2 =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.ff >> 1);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * kBlkThreads + static_cast<std::size_t>(threadIdx.x);
    if (idx >= n2) {
        return;
    }
    const std::size_t ff2 = static_cast<std::size_t>(cfg.ff >> 1);
    const std::size_t row = idx / ff2;
    const std::size_t col2 = idx - row * ff2;
    const auto* gu2 = reinterpret_cast<const __nv_bfloat162*>(
        v.gate_up + row * 2U * static_cast<std::size_t>(cfg.ff)
    );
    const auto* dy2 =
        reinterpret_cast<const __nv_bfloat162*>(v.d_out + row * static_cast<std::size_t>(cfg.ff));
    auto* dgu2 = reinterpret_cast<__nv_bfloat162*>(
        v.d_gate_up + row * 2U * static_cast<std::size_t>(cfg.ff)
    );

    const float2 g = __bfloat1622float2(gu2[col2]);
    const float2 u = __bfloat1622float2(gu2[ff2 + col2]);
    const float2 dy = __bfloat1622float2(dy2[col2]);

    const float s0 = sigmoidf_fast(g.x);
    const float s1 = sigmoidf_fast(g.y);
    const float silu0 = g.x * s0;
    const float silu1 = g.y * s1;
    const float dsilu0 = s0 * (1.0F + g.x * (1.0F - s0));
    const float dsilu1 = s1 * (1.0F + g.y * (1.0F - s1));

    dgu2[col2] = __floats2bfloat162_rn(dy.x * u.x * dsilu0, dy.y * u.y * dsilu1);
    dgu2[ff2 + col2] = __floats2bfloat162_rn(dy.x * silu0, dy.y * silu1);
}

}  // namespace hydra3::v72
