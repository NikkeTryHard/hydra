#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_block_ops.hpp"

namespace hydra3::v72 {
namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kWarpsPerBlk = 8;
constexpr int kBlkThreads = kWarpsPerBlk * 32;
constexpr int kMaxWidth = 1024;

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ float sigmoidf_fast(float x) noexcept {
    return __frcp_rn(1.0F + __expf(-x));
}

__device__ __forceinline__ std::uint32_t swiglu_fwd_pair(
    std::uint32_t pg,
    std::uint32_t pu
) noexcept {
    const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
    const float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pu));
    const __nv_bfloat162 y =
        __floats2bfloat162_rn(g.x * sigmoidf_fast(g.x) * u.x, g.y * sigmoidf_fast(g.y) * u.y);
    return *reinterpret_cast<const std::uint32_t*>(&y);
}

__device__ __forceinline__ void swiglu_bwd_pair(
    std::uint32_t pg,
    std::uint32_t pu,
    std::uint32_t pdy,
    std::uint32_t& dg_out,
    std::uint32_t& du_out
) noexcept {
    const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
    const float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pu));
    const float2 dy = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pdy));
    const float s0 = sigmoidf_fast(g.x);
    const float s1 = sigmoidf_fast(g.y);
    const float dsilu0 = s0 * (1.0F + g.x * (1.0F - s0));
    const float dsilu1 = s1 * (1.0F + g.y * (1.0F - s1));
    const __nv_bfloat162 dg = __floats2bfloat162_rn(dy.x * u.x * dsilu0, dy.y * u.y * dsilu1);
    const __nv_bfloat162 du = __floats2bfloat162_rn(dy.x * g.x * s0, dy.y * g.y * s1);
    dg_out = *reinterpret_cast<const std::uint32_t*>(&dg);
    du_out = *reinterpret_cast<const std::uint32_t*>(&du);
}

__device__ __forceinline__ std::uint32_t add2_bf16(std::uint32_t a, std::uint32_t b) noexcept {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    const __nv_bfloat162 o = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    return *reinterpret_cast<const std::uint32_t*>(&o);
}

__device__ __forceinline__ std::uint32_t add3_bf16(
    std::uint32_t a,
    std::uint32_t b,
    std::uint32_t c
) noexcept {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    const float2 fc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&c));
    const __nv_bfloat162 o = __floats2bfloat162_rn(fa.x + fb.x + fc.x, fa.y + fb.y + fc.y);
    return *reinterpret_cast<const std::uint32_t*>(&o);
}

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

// Vectorized 16B (8xBF16) zero-modulo 2D Stem Fuse Add (for width % 8 == 0).
__global__ void __launch_bounds__(256, 4) v72_stem_fuse_add_vec8_kernel(
    StemFuseV72Config cfg,
    StemFuseV72Views v
) {
    const std::size_t seq_w8 =
        static_cast<std::size_t>(cfg.seq_len) * static_cast<std::size_t>(cfg.width >> 3);
    const std::size_t c8 =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    if (c8 >= seq_w8) {
        return;
    }
    const auto* rl8 = reinterpret_cast<const uint4*>(v.role_emb);
    const uint4 r = rl8[c8];
    const auto* sp8 = reinterpret_cast<const uint4*>(v.spatial_proj);
    const auto* ev8 = reinterpret_cast<const uint4*>(v.event_proj);
    auto* out8 = reinterpret_cast<uint4*>(v.out);
    for (int b = static_cast<int>(blockIdx.y); b < cfg.batch; b += static_cast<int>(gridDim.y)) {
        const std::size_t idx = static_cast<std::size_t>(b) * seq_w8 + c8;
        const uint4 s = sp8[idx];
        if (ev8 != nullptr) {
            const uint4 e = ev8[idx];
            out8[idx] = make_uint4(
                add3_bf16(s.x, r.x, e.x),
                add3_bf16(s.y, r.y, e.y),
                add3_bf16(s.z, r.z, e.z),
                add3_bf16(s.w, r.w, e.w)
            );
        } else {
            out8[idx] = make_uint4(
                add2_bf16(s.x, r.x),
                add2_bf16(s.y, r.y),
                add2_bf16(s.z, r.z),
                add2_bf16(s.w, r.w)
            );
        }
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

__global__ void __launch_bounds__(kBlkThreads, 4) v72_stem_fuse_add_kernel(
    StemFuseV72Config cfg,
    StemFuseV72Views v
) {
    const std::size_t w2 = static_cast<std::size_t>(cfg.width >> 1);
    const std::size_t seq_w2 = static_cast<std::size_t>(cfg.seq_len) * w2;
    const std::size_t total2 = static_cast<std::size_t>(cfg.batch) * seq_w2;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * kBlkThreads + static_cast<std::size_t>(threadIdx.x);
    if (idx >= total2) {
        return;
    }
    const std::size_t tw2 = idx % seq_w2;
    const auto* sp2 = reinterpret_cast<const __nv_bfloat162*>(v.spatial_proj);
    const auto* rl2 = reinterpret_cast<const __nv_bfloat162*>(v.role_emb);
    auto* out2 = reinterpret_cast<__nv_bfloat162*>(v.out);

    float2 acc = __bfloat1622float2(sp2[idx]);
    const float2 r = __bfloat1622float2(rl2[tw2]);
    acc.x += r.x;
    acc.y += r.y;
    if (v.event_proj != nullptr) {
        const auto* ev2 = reinterpret_cast<const __nv_bfloat162*>(v.event_proj);
        const float2 e = __bfloat1622float2(ev2[idx]);
        acc.x += e.x;
        acc.y += e.y;
    }
    out2[idx] = __floats2bfloat162_rn(acc.x, acc.y);
}

// Exact Soft-KL distillation loss + analytical gradient over ragged legal actions (1 warp/decision).
__global__ void __launch_bounds__(kBlkThreads, 4) v72_distill_kl_loss_bwd_kernel(
    DistillKlV72Config cfg,
    DistillKlV72Views v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (b >= cfg.batch) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const std::size_t off = static_cast<std::size_t>(v.offsets[b]);
    const float inv_t = 1.0F / cfg.temperature;

    float max_t = -1.0e30F;
    float max_s = -1.0e30F;
    for (int a = lane; a < lc; a += 32) {
        max_t = fmaxf(max_t, v.teacher_logits[off + static_cast<std::size_t>(a)] * inv_t);
        max_s = fmaxf(max_s, v.student_logits[off + static_cast<std::size_t>(a)] * inv_t);
    }
    max_t = warp_max(max_t);
    max_s = warp_max(max_s);

    float sum_t = 0.0F;
    float sum_s = 0.0F;
    for (int a = lane; a < lc; a += 32) {
        sum_t += __expf(v.teacher_logits[off + static_cast<std::size_t>(a)] * inv_t - max_t);
        sum_s += __expf(v.student_logits[off + static_cast<std::size_t>(a)] * inv_t - max_s);
    }
    sum_t = warp_sum(sum_t);
    sum_s = warp_sum(sum_s);
    const float lse_t = max_t + logf(fmaxf(sum_t, 1.0e-30F));
    const float lse_s = max_s + logf(fmaxf(sum_s, 1.0e-30F));

    float kl_loc = 0.0F;
    int best_t_a = -1;
    float best_t_v = -1.0e30F;
    int best_s_a = -1;
    float best_s_v = -1.0e30F;

    const float grad_mult = cfg.loss_scale * cfg.temperature;
    for (int a = lane; a < lc; a += 32) {
        const float zt = v.teacher_logits[off + static_cast<std::size_t>(a)];
        const float zs = v.student_logits[off + static_cast<std::size_t>(a)];
        if (zt > best_t_v) {
            best_t_v = zt;
            best_t_a = a;
        }
        if (zs > best_s_v) {
            best_s_v = zs;
            best_s_a = a;
        }
        const float lpt = zt * inv_t - lse_t;
        const float lps = zs * inv_t - lse_s;
        const float pt = __expf(lpt);
        const float ps = __expf(lps);
        v.d_student_logits[off + static_cast<std::size_t>(a)] = grad_mult * (ps - pt);
        kl_loc += pt * (lpt - lps);
    }

    if (v.d_metrics_out != nullptr) {
        const float kl_sum = warp_sum(kl_loc) * (cfg.temperature * cfg.temperature);
        // Warp argmax for top-1 agreement telemetry.
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const float ot_v = __shfl_xor_sync(kFullMask, best_t_v, s);
            const int ot_a = __shfl_xor_sync(kFullMask, best_t_a, s);
            if (ot_v > best_t_v || (ot_v == best_t_v && ot_a < best_t_a)) {
                best_t_v = ot_v;
                best_t_a = ot_a;
            }
            const float os_v = __shfl_xor_sync(kFullMask, best_s_v, s);
            const int os_a = __shfl_xor_sync(kFullMask, best_s_a, s);
            if (os_v > best_s_v || (os_v == best_s_v && os_a < best_s_a)) {
                best_s_v = os_v;
                best_s_a = os_a;
            }
        }
        if (lane == 0) {
            atomicAdd(&v.d_metrics_out[0], kl_sum * cfg.loss_scale);
            if (best_t_a == best_s_a && best_t_a >= 0) {
                atomicAdd(&v.d_metrics_out[1], 1.0F);
            }
        }
    }
}

void check_cuda(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace

void launch_v72_rmsnorm_fwd(
    const RmsNormV72Config& cfg,
    const RmsNormV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if ((cfg.width & 7) != 0 || cfg.width <= 0 || cfg.width > kMaxWidth) {
        throw std::invalid_argument("v72_rmsnorm_fwd requires width in (0, 1024] multiple of 8");
    }
    const unsigned int blocks =
        static_cast<unsigned int>((cfg.rows + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_rmsnorm_fwd_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_rmsnorm_fwd");
}

void launch_v72_rmsnorm_bwd(
    const RmsNormV72Config& cfg,
    const RmsNormV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if ((cfg.width & 7) != 0 || cfg.width <= 0 || cfg.width > kMaxWidth) {
        throw std::invalid_argument("v72_rmsnorm_bwd requires width in (0, 1024] multiple of 8");
    }
    const unsigned int blocks =
        static_cast<unsigned int>((cfg.rows + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_rmsnorm_bwd_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_rmsnorm_bwd");
}

void launch_v72_swiglu_fwd(
    const SwiGluV72Config& cfg,
    const SwiGluV72Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if ((cfg.ff & 1) != 0 || cfg.ff <= 0) {
        throw std::invalid_argument("v72_swiglu_fwd requires even ff > 0");
    }
    if (cfg.ff == 512) {
        const int need = (cfg.rows + 1) / 2;
        const unsigned int blocks = static_cast<unsigned int>((need < 65535) ? need : 65535);
        v72_swiglu_fwd_f512_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
        check_cuda(cudaGetLastError(), "v72_swiglu_fwd_f512");
        return;
    }
    if ((cfg.ff & 7) == 0) {
        const int ff8 = cfg.ff >> 3;
        const unsigned int gx = static_cast<unsigned int>((ff8 + 127) / 128);
        const unsigned int gy = static_cast<unsigned int>((cfg.rows < 65535) ? cfg.rows : 65535);
        v72_swiglu_fwd_vec8_kernel<<<dim3(gx, gy), 128U, 0U, stream>>>(cfg, v);
        check_cuda(cudaGetLastError(), "v72_swiglu_fwd_vec8");
        return;
    }
    const std::size_t n2 =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.ff >> 1);
    const unsigned int blocks =
        static_cast<unsigned int>((n2 + kBlkThreads - 1U) / static_cast<std::size_t>(kBlkThreads));
    v72_swiglu_fwd_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_swiglu_fwd");
}

void launch_v72_swiglu_bwd(
    const SwiGluV72Config& cfg,
    const SwiGluV72Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if ((cfg.ff & 1) != 0 || cfg.ff <= 0) {
        throw std::invalid_argument("v72_swiglu_bwd requires even ff > 0");
    }
    if (cfg.ff == 512) {
        const int need = (cfg.rows + 1) / 2;
        const unsigned int blocks = static_cast<unsigned int>((need < 65535) ? need : 65535);
        v72_swiglu_bwd_f512_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
        check_cuda(cudaGetLastError(), "v72_swiglu_bwd_f512");
        return;
    }
    if ((cfg.ff & 7) == 0) {
        const int ff8 = cfg.ff >> 3;
        const unsigned int gx = static_cast<unsigned int>((ff8 + 127) / 128);
        const unsigned int gy = static_cast<unsigned int>((cfg.rows < 65535) ? cfg.rows : 65535);
        v72_swiglu_bwd_vec8_kernel<<<dim3(gx, gy), 128U, 0U, stream>>>(cfg, v);
        check_cuda(cudaGetLastError(), "v72_swiglu_bwd_vec8");
        return;
    }
    const std::size_t n2 =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.ff >> 1);
    const unsigned int blocks =
        static_cast<unsigned int>((n2 + kBlkThreads - 1U) / static_cast<std::size_t>(kBlkThreads));
    v72_swiglu_bwd_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_swiglu_bwd");
}

void launch_v72_stem_fuse_add(
    const StemFuseV72Config& cfg,
    const StemFuseV72Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if ((cfg.width & 7) == 0) {
        const std::size_t seq_w8 =
            static_cast<std::size_t>(cfg.seq_len) * static_cast<std::size_t>(cfg.width >> 3);
        const unsigned int gx = static_cast<unsigned int>((seq_w8 + 255U) / 256U);
        const unsigned int gy = static_cast<unsigned int>((cfg.batch < 65535) ? cfg.batch : 65535);
        v72_stem_fuse_add_vec8_kernel<<<dim3(gx, gy), 256U, 0U, stream>>>(cfg, v);
        check_cuda(cudaGetLastError(), "v72_stem_fuse_add_vec8");
        return;
    }
    const std::size_t total2 = static_cast<std::size_t>(cfg.batch) *
        static_cast<std::size_t>(cfg.seq_len) * static_cast<std::size_t>(cfg.width >> 1);
    const unsigned int blocks = static_cast<unsigned int>(
        (total2 + kBlkThreads - 1U) / static_cast<std::size_t>(kBlkThreads)
    );
    v72_stem_fuse_add_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_stem_fuse_add");
}

void launch_v72_distill_kl_loss_bwd(
    const DistillKlV72Config& cfg,
    const DistillKlV72Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((cfg.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_distill_kl_loss_bwd_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_distill_kl_loss_bwd");
}

}  // namespace hydra3::v72
