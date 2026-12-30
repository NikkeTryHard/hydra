#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "v72/arch/gh200/detail/gh200_attn_math.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200::attn_detail {

// Hopper B128 swizzle descriptor high bits (1024B-aligned SMEM base -> base_offset=0, sbo=64):
//   K-major  (Layout_K_SW128_Atom<bf16>):  lbo=1, sbo=64, type=1 (B128) -> 0x4000004000010000ULL
//   MN-major (Layout_MN_SW128_Atom<bf16>): lbo=0, sbo=64, type=1 (B128) -> 0x4000004000000000ULL
inline constexpr U64 kDescHiB128K = 0x4000004000010000ULL;
inline constexpr U64 kDescHiB128MN = 0x4000004000000000ULL;

__device__ __forceinline__ void fence_proxy_async_cta() noexcept {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_fence() noexcept {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() noexcept {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_wait_group_0() noexcept {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

template <int kN>
__device__ __forceinline__ void wgmma_fence_f32(float (&acc)[kN]) noexcept {
#pragma unroll
    for (int i = 0; i < kN; ++i) {
        asm volatile("" : "+f"(acc[i])::"memory");
    }
}

template <int kN>
__device__ __forceinline__ void wgmma_fence_u4(uint4 (&a)[kN]) noexcept {
#pragma unroll
    for (int i = 0; i < kN; ++i) {
        asm volatile("" : "+r"(a[i].x), "+r"(a[i].y), "+r"(a[i].z), "+r"(a[i].w)::"memory");
    }
}

__device__ __forceinline__ U64 make_wgmma_desc_k128b(const void* smem_ptr) noexcept {
    const U32 addr = static_cast<U32>(__cvta_generic_to_shared(smem_ptr));
    return kDescHiB128K | static_cast<U64>((addr & 0x3FFFFU) >> 4U);
}

__device__ __forceinline__ U64 make_wgmma_desc_mn128b(const void* smem_ptr) noexcept {
    const U32 addr = static_cast<U32>(__cvta_generic_to_shared(smem_ptr));
    return kDescHiB128MN | static_cast<U64>((addr & 0x3FFFFU) >> 4U);
}

template <int kScaleD>
__device__ __forceinline__ void wgmma_m64n40k16_rs_k_atom(
    float (&d)[20],
    uint4 a,
    U64 desc_b
) noexcept {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
        "{%20,%21,%22,%23}, %24, %25, 1, 1, 0;\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15]),
          "+f"(d[16]),
          "+f"(d[17]),
          "+f"(d[18]),
          "+f"(d[19])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc_b), "n"(kScaleD)
    );
}

template <int kScaleD>
__device__ __forceinline__ void wgmma_m64n64k16_rs_mn_atom(
    float (&d)[32],
    uint4 a,
    U64 desc_b
) noexcept {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, %37, 1, 1, 1;\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15]),
          "+f"(d[16]),
          "+f"(d[17]),
          "+f"(d[18]),
          "+f"(d[19]),
          "+f"(d[20]),
          "+f"(d[21]),
          "+f"(d[22]),
          "+f"(d[23]),
          "+f"(d[24]),
          "+f"(d[25]),
          "+f"(d[26]),
          "+f"(d[27]),
          "+f"(d[28]),
          "+f"(d[29]),
          "+f"(d[30]),
          "+f"(d[31])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc_b), "n"(kScaleD)
    );
}

template <int kScaleD>
__device__ __forceinline__ void wgmma_m64n64k16_ss_mn_atom(
    float (&d)[32],
    U64 desc_a,
    U64 desc_b
) noexcept {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, %34, 1, 1, 1, 1;\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15]),
          "+f"(d[16]),
          "+f"(d[17]),
          "+f"(d[18]),
          "+f"(d[19]),
          "+f"(d[20]),
          "+f"(d[21]),
          "+f"(d[22]),
          "+f"(d[23]),
          "+f"(d[24]),
          "+f"(d[25]),
          "+f"(d[26]),
          "+f"(d[27]),
          "+f"(d[28]),
          "+f"(d[29]),
          "+f"(d[30]),
          "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(kScaleD)
    );
}

// A[64,64] (regs) @ B[40,64]^T (128B-swizzled SMEM, K-major) -> D[64,40] (20 float regs).
__device__ __forceinline__ void wgmma_nt_64x40(float (&d)[20], FragA& a, const Bf16* sb) noexcept {
    const U64 db = make_wgmma_desc_k128b(sb);
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
    wgmma_fence();
    wgmma_m64n40k16_rs_k_atom<0>(d, a[0], db + 0ULL);
    wgmma_m64n40k16_rs_k_atom<1>(d, a[1], db + 2ULL);
    wgmma_m64n40k16_rs_k_atom<1>(d, a[2], db + 4ULL);
    wgmma_m64n40k16_rs_k_atom<1>(d, a[3], db + 6ULL);
    wgmma_commit_group();
    wgmma_wait_group_0();
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
}

// A[64,48] (regs) @ B[48,64] (128B-swizzled SMEM, MN-major) -> D[64,64] (32 float regs).
__device__ __forceinline__ void wgmma_pv_64x64(float (&d)[32], FragP& a, const Bf16* sb) noexcept {
    const U64 db = make_wgmma_desc_mn128b(sb);
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
    wgmma_fence();
    wgmma_m64n64k16_rs_mn_atom<0>(d, a[0], db + 0ULL);
    wgmma_m64n64k16_rs_mn_atom<1>(d, a[1], db + 128ULL);
    wgmma_m64n64k16_rs_mn_atom<1>(d, a[2], db + 256ULL);
    wgmma_commit_group();
    wgmma_wait_group_0();
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
}

// A^T[64,48] (A[48,64] SMEM, MN-major) @ B[48,64] (SMEM, MN-major) -> D[64,64] (32 float regs).
__device__ __forceinline__ void wgmma_tn_64x64(
    float (&d)[32],
    const Bf16* sa,
    const Bf16* sb
) noexcept {
    const U64 da = make_wgmma_desc_mn128b(sa);
    const U64 db = make_wgmma_desc_mn128b(sb);
    wgmma_fence_f32(d);
    wgmma_fence();
    wgmma_m64n64k16_ss_mn_atom<0>(d, da + 0ULL, db + 0ULL);
    wgmma_m64n64k16_ss_mn_atom<1>(d, da + 128ULL, db + 128ULL);
    wgmma_m64n64k16_ss_mn_atom<1>(d, da + 256ULL, db + 256ULL);
    wgmma_commit_group();
    wgmma_wait_group_0();
    wgmma_fence_f32(d);
}

// Stores FragP [48,48] into [48,64] B128-swizzled SMEM with cols 48..63 explicitly zeroed.
__device__ __forceinline__ void store_p_48x64(Bf16* sp, const FragP& a) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    if (warp < 3) {
        const int sr = warp * 16 + (tid & 15);
        const int co = (tid & 31) >> 4;
#pragma unroll
        for (int kk = 0; kk < kPSteps; ++kk) {
            Bf16* p = sp + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
            stmatrix_x4(p, a[kk].x, a[kk].y, a[kk].z, a[kk].w);
        }
        Bf16* pz = sp + sr * kD + swiz_d(sr, 6 + co) * 8;
        stmatrix_x4(pz, 0U, 0U, 0U, 0U);
    }
}

__device__ __forceinline__ void store_o32_bf16(
    const float (&o)[32],
    Bf16* bdst,
    Sz base,
    Sz st
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2);
    const int r1 = r0 + 8;
    Bf16* dst = bdst + base;
    const U32 st32 = static_cast<U32>(st);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        U32 bf0[4];
        U32 bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = (half * 4 + j) * 4;
            bf0[j] = pack_bf16x2(o[b + 0], o[b + 1]);
            bf1[j] = pack_bf16x2(o[b + 2], o[b + 3]);
        }
        const U32 col32 = static_cast<U32>((half * 4 + gc) * 8);
        st_quad(
            dst,
            static_cast<Sz>(static_cast<U32>(r0) * st32 + col32),
            static_cast<Sz>(static_cast<U32>(r1) * st32 + col32),
            make_int3(r0, r1, gc),
            bf0,
            bf1
        );
    }
}

// In-place fused QK-RMSNorm backward directly over WGMMA o[32] (STACK: 0, zero extra dg arrays).
template <bool kIsK>
__device__ __forceinline__ void bwd_qk_norm_from_o32(
    float (&o)[32],
    const QkNormBwdArgs& args,
    float& reg_dg0,
    float& reg_dg1
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int row_grp = ln >> 2;
    const int gc = ln & 3;
    const int r0 = warp * 16 + row_grp;
    const int r1 = r0 + 8;
    const bool has_r0 = (r0 < kS);
    const bool has_r1 = (r1 < kS);
    const float rs0 = has_r0 ? args.s_rs[r0] : 0.0F;
    const float rs1 = has_r1 ? args.s_rs[r1] : 0.0F;
    const U32 row_base = static_cast<U32>(__cvta_generic_to_shared(args.s_raw)) +
        static_cast<U32>((has_r0 ? r0 : 0) * 128 + gc * 4);
    const U32 g_base =
        static_cast<U32>(__cvta_generic_to_shared(args.s_g)) + static_cast<U32>(gc * 8);

    float dot0 = 0.0F;
    float dot1 = 0.0F;
#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
        const float2 x0 = has_r0 ? u2f2(lds_u32(x_addr)) : make_float2(0.0F, 0.0F);
        const float2 x1 = has_r1 ? u2f2(lds_u32(x_addr + 1024U)) : make_float2(0.0F, 0.0F);
        const float2 gv = lds_f2(g_base + static_cast<U32>(tj * 32));
        const int b = tj * 4;
        const float o0 = o[b + 0];
        const float o1 = o[b + 1];
        const float o2 = o[b + 2];
        const float o3 = o[b + 3];

        const float dg0x = o0 * gv.x;
        const float dg0y = o1 * gv.y;
        const float dg1x = o2 * gv.x;
        const float dg1y = o3 * gv.y;
        o[b + 0] = dg0x;
        o[b + 1] = dg0y;
        o[b + 2] = dg1x;
        o[b + 3] = dg1y;
        dot0 = fmaf(dg0x, x0.x, fmaf(dg0y, x0.y, dot0));
        dot1 = fmaf(dg1x, x1.x, fmaf(dg1y, x1.y, dot1));

        if (args.do_gamma) {
            float g0 = fmaf(rs0, o0 * x0.x, rs1 * o2 * x1.x);
            float g1 = fmaf(rs0, o1 * x0.y, rs1 * o3 * x1.y);
            g0 += __shfl_xor_sync(kFullMask, g0, 4);
            g0 += __shfl_xor_sync(kFullMask, g0, 8);
            g0 += __shfl_xor_sync(kFullMask, g0, 16);
            g1 += __shfl_xor_sync(kFullMask, g1, 4);
            g1 += __shfl_xor_sync(kFullMask, g1, 8);
            g1 += __shfl_xor_sync(kFullMask, g1, 16);
            if (row_grp == tj) {
                reg_dg0 += g0;
                reg_dg1 += g1;
            }
        }
    }

    dot0 = shfl_sum<2>(dot0);
    dot1 = shfl_sum<2>(dot1);
    const float cc0 = (dot0 * kInvD) * rs0 * rs0;
    const float cc1 = (dot1 * kInvD) * rs1 * rs1;

    const BatchLayout hl = make_layout(args.b, args.h, args.heads);
    Bf16* out_base = args.out + (kIsK ? hl.ko : hl.qo);
    const U32 qs32 = static_cast<U32>(hl.qs);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        U32 bf0[4];
        U32 bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
            const float2 x0 = has_r0 ? u2f2(lds_u32(x_addr)) : make_float2(0.0F, 0.0F);
            const float2 x1 = has_r1 ? u2f2(lds_u32(x_addr + 1024U)) : make_float2(0.0F, 0.0F);
            const int b = tj * 4;
            bf0[j] =
                pack_bf16x2(fmaf(-cc0, x0.x, o[b + 0]) * rs0, fmaf(-cc0, x0.y, o[b + 1]) * rs0);
            bf1[j] =
                pack_bf16x2(fmaf(-cc1, x1.x, o[b + 2]) * rs1, fmaf(-cc1, x1.y, o[b + 3]) * rs1);
        }
        const U32 col32 = static_cast<U32>((half * 4 + gc) * 8);
        st_quad(
            out_base,
            static_cast<Sz>(static_cast<U32>(r0) * qs32 + col32),
            static_cast<Sz>(static_cast<U32>(r1) * qs32 + col32),
            make_int3(r0, r1, gc),
            bf0,
            bf1
        );
    }
}

}  // namespace hydra3::v72::gh200::attn_detail
