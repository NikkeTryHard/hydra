#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::v71::kernels::h100_attn_tf32 {

using Sz = std::size_t;
using U32 = std::uint32_t;

inline constexpr int kS = 39;
inline constexpr int kSmemRows = 40;
inline constexpr int kD = 64;
inline constexpr int kWarps = 3;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kNTiles = 5;  // ceil(39 / 8) = 5 -> 40 cols
inline constexpr int kKStepsD = 8;  // 64 / 8
inline constexpr int kKStepsS = 5;  // 40 / 8
inline constexpr int kOTiles = 8;  // 64 / 8
inline constexpr int kStrideK = 68;  // 16B aligned, 0 bank conflicts on K[nt*8+g][kk*8+t]
inline constexpr int kStrideV = 72;  // 16B aligned, 0 bank conflicts on V[kk*8+t][ot*8+g]
inline constexpr int kStrideP = 40;  // 0 bank conflicts on P^T[kk*8+t][k0]
inline constexpr float kScale = 0.125F;
inline constexpr U32 kFullMask = 0xFFFFFFFFU;

struct HeadLayout {
    int h;
    Sz w;
    Sz no;  // [b, 0, h*64] in [BT, W]
    Sz go;  // [b, 0, W + h*64] in [BT, 4W]
    Sz vo;  // [b, 0, 3W + h*64] in [BT, 4W]
    Sz lo;  // [b, h, 0] in [B, H, 39]
};

__host__ __device__ __forceinline__ constexpr Sz sz(int x) noexcept {
    return static_cast<Sz>(x);
}

__device__ __forceinline__ HeadLayout make_head_layout(int heads) noexcept {
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / heads;
    const int h = bh - b * heads;
    const Sz w = sz(heads) * sz(kD);
    const Sz qs = 4U * w;
    const Sz ho = sz(h) * sz(kD);
    const Sz bt = sz(b) * sz(kS);
    return {h, w, bt * w + ho, bt * qs + w + ho, bt * qs + 3U * w + ho, sz(bh) * sz(kS)};
}

__device__ __forceinline__ U32 cvt_tf32(float x) noexcept {
    U32 r = 0U;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    U32 a0,
    U32 a1,
    U32 a2,
    U32 a3,
    U32 b0,
    U32 b1
) noexcept {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void cp_async_cg_16_tf32(
    void* smem_dst,
    const void* gmem_src,
    bool ok
) noexcept {
    const U32 s_addr = static_cast<U32>(__cvta_generic_to_shared(smem_dst));
    const int src_bytes = ok ? 16 : 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :
                 : "r"(s_addr), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(s_addr), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
#endif
}

template <int kStride>
__device__ __forceinline__ void load_mat_f32_async(
    float* smem,
    const float* gmem,
    Sz base,
    Sz row_stride
) noexcept {
    constexpr int kChunksPerRow = kD / 4;  // 16 float4s per row
    constexpr int kTotalChunks = kSmemRows * kChunksPerRow;
    const int tid = static_cast<int>(threadIdx.x);
#pragma unroll 1
    for (int i = tid; i < kTotalChunks; i += kThreads) {
        const int r = i >> 4;
        const int c4 = i & 15;
        const bool ok = (r < kS);
        const float* const src = ok ? (gmem + base + sz(r) * row_stride + sz(c4 * 4)) : gmem;
        cp_async_cg_16_tf32(smem + r * kStride + c4 * 4, src, ok);
    }
}

__device__ __forceinline__ float fsig_f32(float z) noexcept {
    return __frcp_rn(1.0F + __expf(-z));
}

// Register-only repack of an m16n8k8 D-fragment (cols 2t, 2t+1 across t=0..3)
// into an m16n8k8 A-fragment (cols t, t+4 across t=0..3) with 0 SMEM traffic.
__device__ __forceinline__ void repack_d_to_a_tf32(
    float p0,
    float p1,
    float p2,
    float p3,
    int g,
    int t,
    U32& a0,
    U32& a1,
    U32& a2,
    U32& a3
) noexcept {
    const int base_lane = g << 2;
    const int src_lo = base_lane | (t >> 1);
    const int src_hi = base_lane | (2 + (t >> 1));
    const bool odd = ((t & 1) != 0);

    const float r0_lo_e = __shfl_sync(kFullMask, p0, src_lo);
    const float r0_lo_o = __shfl_sync(kFullMask, p1, src_lo);
    const float r0_hi_e = __shfl_sync(kFullMask, p0, src_hi);
    const float r0_hi_o = __shfl_sync(kFullMask, p1, src_hi);

    const float r1_lo_e = __shfl_sync(kFullMask, p2, src_lo);
    const float r1_lo_o = __shfl_sync(kFullMask, p3, src_lo);
    const float r1_hi_e = __shfl_sync(kFullMask, p2, src_hi);
    const float r1_hi_o = __shfl_sync(kFullMask, p3, src_hi);

    a0 = cvt_tf32(odd ? r0_lo_o : r0_lo_e);
    a1 = cvt_tf32(odd ? r1_lo_o : r1_lo_e);
    a2 = cvt_tf32(odd ? r0_hi_o : r0_hi_e);
    a3 = cvt_tf32(odd ? r1_hi_o : r1_hi_e);
}

__device__ __forceinline__ float quad_max_f32(float v) noexcept {
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 1));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 2));
    return v;
}

__device__ __forceinline__ float quad_sum_f32(float v) noexcept {
    v += __shfl_xor_sync(kFullMask, v, 1);
    v += __shfl_xor_sync(kFullMask, v, 2);
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) noexcept {
    v += __shfl_xor_sync(kFullMask, v, 16);
    v += __shfl_xor_sync(kFullMask, v, 8);
    v += __shfl_xor_sync(kFullMask, v, 4);
    v += __shfl_xor_sync(kFullMask, v, 2);
    v += __shfl_xor_sync(kFullMask, v, 1);
    return v;
}

}  // namespace hydra3::v71::kernels::h100_attn_tf32
