#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/attn_common.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels::h100_attn_tc {

using namespace hydra3::kernels::detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

inline constexpr int kS = 39;
inline constexpr int kD = 64;
inline constexpr int kWarps = 3;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kPad = 48;
inline constexpr int kSmemRows = 40;
inline constexpr int kNTiles = (kS + 7) / 8;
inline constexpr int kKSteps = kD / 16;
inline constexpr int kPSteps = kPad / 16;
inline constexpr int kOTiles = kD / 8;
inline constexpr float kScale = 0.125F;
inline constexpr float kLog2E = 1.4426950408889634074F;
inline constexpr float kLn2 = 0.69314718055994530942F;

using FragA = uint4[kKSteps];
using FragP = uint4[kPSteps];

struct HeadLayout {
    int h;
    Sz w, no, go, vo, lo;
};

union Bf16Alias {
    Bf16 mat[kSmemRows * kD];
    Bf16 pmat[kPad * kPad];
};

__host__ __device__ __forceinline__ constexpr Sz sz(int x) noexcept {
    return static_cast<Sz>(x);
}

__host__ __device__ __forceinline__ constexpr bool has_view(const void* a, const void* b) noexcept {
    return (a != nullptr) || (b != nullptr);
}

template <typename Dst, typename Val>
__device__ __forceinline__ void st_if(bool ok, Dst* base, Sz off, Val val) {
    if (ok) {
        *reinterpret_cast<Val*>(base + off) = val;
    }
}

__device__ __forceinline__ HeadLayout make_head_layout(int heads) {
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / heads;
    const int h = bh - b * heads;
    const Sz w = sz(heads) * sz(kD);
    const Sz qs = 4U * w;
    const Sz ho = sz(h) * sz(kD);
    const Sz bt = sz(b) * sz(kS);
    return {h, w, bt * w + ho, bt * qs + w + ho, bt * qs + 3U * w + ho, sz(bh) * kS};
}

__device__ __forceinline__ int swiz_d(int r, int c) {
    return c ^ (r & 7);
}

__device__ __forceinline__ float fast_rcpf(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <bool kFastRcp = false>
__device__ __forceinline__ float fsig(float z) {
    if constexpr (kFastRcp) {
        return fast_rcpf(1.0F + fast_exp2f(-z * kLog2E));
    } else {
        return __frcp_rn(1.0F + fast_exp2f(-z * kLog2E));
    }
}

__device__ __forceinline__ uint4 load_x8_bf16(const float* fp, const Bf16* bp, Sz off) {
    if (bp != nullptr) {
        return *reinterpret_cast<const uint4*>(bp + off);
    }
    const float4 a = *reinterpret_cast<const float4*>(fp + off);
    const float4 b = *reinterpret_cast<const float4*>(fp + off + 4);
    const U32 x = pack_bf16x2(a.x, a.y);
    const U32 y = pack_bf16x2(a.z, a.w);
    return {x, y, pack_bf16x2(b.x, b.y), pack_bf16x2(b.z, b.w)};
}

__device__ __forceinline__ float4 load_f32x4(const float* fp, const Bf16* bp, Sz off) {
    if (bp != nullptr) {
        const uint2 v = *reinterpret_cast<const uint2*>(bp + off);
        const float2 a = h100_vec::u2f2(v.x);
        const float2 b = h100_vec::u2f2(v.y);
        return make_float4(a.x, a.y, b.x, b.y);
    }
    return *reinterpret_cast<const float4*>(fp + off);
}

__device__ __forceinline__ void load_mat_smem(
    Bf16* dst,
    const float* fp,
    const Bf16* bp,
    Sz base,
    Sz st
) {
    auto* dv = reinterpret_cast<uint4*>(dst);
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < kSmemRows * kOTiles; i += kThreads) {
        const int r = i >> 3;
        const int c = i & 7;
        const Sz off = base + sz(r) * st + sz(c * 8);
        dv[r * kOTiles + swiz_d(r, c)] = (r < kS) ? load_x8_bf16(fp, bp, off) : uint4{};
    }
}

__device__ __forceinline__ void cp_async_cg_16_attn(void* smem_dst, const void* gmem_src, bool ok) {
    const U32 s_addr = static_cast<U32>(__cvta_generic_to_shared(smem_dst));
    const int src_bytes = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(s_addr), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

// Asynchronous BF16 tile copy straight into swizzled SMEM (bypasses L1, overlaps with Q/dG work).
__device__ __forceinline__ bool load_mat_smem_async(
    Bf16* dst,
    const float* fp,
    const Bf16* bp,
    Sz base,
    Sz st
) {
    if (bp == nullptr) {
        load_mat_smem(dst, fp, bp, base, st);
        return false;
    }
    auto* dv = reinterpret_cast<uint4*>(dst);
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < kSmemRows * kOTiles; i += kThreads) {
        const int r = i >> 3;
        const int c = i & 7;
        const Sz off = base + sz(r) * st + sz(c * 8);
        cp_async_cg_16_attn(dv + r * kOTiles + swiz_d(r, c), bp + off, r < kS);
    }
    return true;
}

__device__ __forceinline__ void load_a_global(
    FragA& a,
    const float* fp,
    const Bf16* bp,
    Sz base,
    Sz st,
    int3 rc
) {
#pragma unroll
    for (int half = 0; half < kD / 32; ++half) {
        const Sz qb = base + sz((half * 4 + rc.z) * 8);
        uint4 q0 = (rc.x < kS) ? load_x8_bf16(fp, bp, qb + sz(rc.x) * st) : uint4{};
        uint4 q1 = (rc.y < kS) ? load_x8_bf16(fp, bp, qb + sz(rc.y) * st) : uint4{};
        transpose_4x4_u32_quad(rc.z, q0.x, q0.y, q0.z, q0.w);
        transpose_4x4_u32_quad(rc.z, q1.x, q1.y, q1.z, q1.w);
        a[half * 2] = {q0.x, q1.x, q0.y, q1.y};
        a[half * 2 + 1] = {q0.z, q1.z, q0.w, q1.w};
    }
}

__device__ __forceinline__ void load_a_frags(FragA& a, const Bf16* sm) {
    const int tid = static_cast<int>(threadIdx.x);
    const int r = (tid >> 5) * 16 + (tid & 15);
    const int sr = (r < kSmemRows) ? r : (kSmemRows - 1);
    const int co = (tid & 31) >> 4;
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        const Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
        ldmatrix_x4(a[kk].x, a[kk].y, a[kk].z, a[kk].w, p);
    }
}

__device__ __forceinline__ void load_tr_p(FragP& a, const Bf16* sp) {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int tr_r = ((ln & 16) >> 1) + (ln & 7);
    const int tr_t = (tid >> 5) * 2 + ((ln & 8) >> 3);
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int sr = kk * 16 + tr_r;
        const Bf16* p = sp + sr * kPad + (tr_t ^ ((sr >> 2) & 1)) * 8;
        ldmatrix_x4_trans(a[kk].x, a[kk].y, a[kk].z, a[kk].w, p);
    }
}

__device__ __forceinline__ void store_p(Bf16* sp, const FragP& a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int r = (tid >> 5) * 16 + (tid & 15);
    const int to = (tid & 31) >> 4;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        Bf16* p = sp + r * kPad + ((kk * 2 + to) ^ ((r >> 2) & 1)) * 8;
        stmatrix_x4(p, a[kk].x, a[kk].y, a[kk].z, a[kk].w);
    }
}

__device__ __forceinline__ void gemm_nt(float* d, const FragA& a, const Bf16* sb, int t) {
    const int ln = static_cast<int>(threadIdx.x) & 31;
    const int kr = t * 8 + (ln & 7);
    const int co = (ln >> 3) & 1;
    d[0] = d[1] = d[2] = d[3] = 0.0F;
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        U32 b[2];
        ldmatrix_x2(b[0], b[1], sb + kr * kD + swiz_d(kr, kk * 2 + co) * 8);
        const uint4 ak = a[kk];
        mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], ak.x, ak.y, ak.z, ak.w, b[0], b[1]);
    }
}

__device__ __forceinline__ void gemm_pv(float* d, const FragP& a, const Bf16* sb, int tj) {
    const int lr = static_cast<int>(threadIdx.x) & 15;
    d[0] = d[1] = d[2] = d[3] = 0.0F;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        U32 b[2];
        const int br = kk * 16 + lr;
        const int sr = (br < kSmemRows) ? br : (kSmemRows - 1);
        ldmatrix_x2_trans(b[0], b[1], sb + sr * kD + swiz_d(sr, tj) * 8);
        const uint4 ak = a[kk];
        mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], ak.x, ak.y, ak.z, ak.w, b[0], b[1]);
    }
}

template <bool kFastRcp = false>
__device__ __forceinline__ float2 dg_f2(float2 d, float2 rw, float2 g, U32& dr, float& acc) {
    const float s0 = fsig<kFastRcp>(g.x);
    const float s1 = fsig<kFastRcp>(g.y);
    const float r0 = d.x * s0;
    const float r1 = d.y * s1;
    const float p0 = r0 * rw.x;
    const float p1 = r1 * rw.y;
    acc += p0 + p1;
    dr = pack_bf16x2(r0, r1);
    return {p0 * (1.0F - s0), p1 * (1.0F - s1)};
}

template <bool kFastRcp = false>
__device__ __forceinline__ void dg_bf2(U32 d, U32 rw, U32 g, U32& dr, U32& dg, float& acc) {
    const float2 o =
        dg_f2<kFastRcp>(h100_vec::u2f2(d), h100_vec::u2f2(rw), h100_vec::u2f2(g), dr, acc);
    dg = pack_bf16x2(o.x, o.y);
}

}  // namespace hydra3::v71::kernels::h100_attn_tc
